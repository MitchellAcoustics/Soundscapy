"""The staged transaction: what a commit puts in place, and what a failure leaves untouched.

Also how a change that did not finish is met: the next change puts it back before it reads
the project, and readers report it until then.
"""

from __future__ import annotations

import errno
import os
import re
import tomllib
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import pytest

from soundscapy.errors import (
    DataIntegrityError,
    DataReferenceError,
    OutputFileLockedError,
    ProjectEntryExistsError,
    ProjectFormatError,
    RunExistsError,
)
from soundscapy.provenance import hash_bytes, hash_file
from soundscapy.survey.context import join_context
from soundscapy.survey.mapping import SurveyMapping
from soundscapy.workspace import (
    add_dataset,
    add_table,
    context_table,
    init_project,
    open_dataset,
    read_run,
    register_angle_set,
    register_circumplex,
    run,
    save_run,
)
from soundscapy.workspace._records import DatasetEntry, Manifest, RegisteredFile, RunEntry
from soundscapy.workspace._store import (
    read_checked,
    read_project,
    read_project_for_change,
    transaction,
)
from tests._helpers import COMPLETE, COMPLETE_B, LABELS, raw_mapping, write_csv

if TYPE_CHECKING:
    from collections.abc import Callable

_OLD_HASH = "h1-sha256:" + "a" * 64
_NEW_HASH = "h1-sha256:" + "b" * 64
_RUN = PurePosixPath("runs/r1")
_DATASET_FILE = PurePosixPath("datasets/isd/dataset.toml")
_OLD_CONTEXT = PurePosixPath("datasets/isd/context/location.csv")
_NEW_CONTEXT = PurePosixPath("datasets/isd/context/session.tsv")
# A file whose folder the project does not have yet, as registering a new angle set adds.
_REGISTERED = PurePosixPath("angle_sets/satp-local/1.5.toml")


@pytest.fixture
def project(tmp_path) -> Path:
    """A project holding the run ``r1`` and the dataset ``isd`` with one context table."""
    root = init_project(tmp_path / "study")
    manifest = read_project(root)
    with transaction(root) as txn:
        (txn.stage_folder(_RUN) / "table.csv").write_text("old run", encoding="utf-8")
        folder = txn.stage_folder(PurePosixPath("datasets/isd"))
        (folder / "dataset.toml").write_text("old record", encoding="utf-8")
        (folder / "context").mkdir()
        (folder / "context" / "location.csv").write_text("old context", encoding="utf-8")
        txn.commit(
            manifest.model_copy(
                update={
                    "runs": {"r1": RunEntry(frame_hash=_OLD_HASH)},
                    "datasets": {
                        "isd": DatasetEntry(raw_hash=_OLD_HASH, context={"location": _OLD_HASH})
                    },
                }
            )
        )
    return root


def _snapshot(root: Path) -> dict[str, bytes | None]:
    """Every file's bytes, and every folder as ``None``, outside the staging folder."""
    out: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        relpath = path.relative_to(root).as_posix()
        if relpath.split("/")[0] != ".staging":
            out[relpath] = path.read_bytes() if path.is_file() else None
    return out


def _contents(folder: Path) -> dict[str, bytes | None]:
    """Every file's bytes, and every folder as ``None``, inside ``folder``."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(folder.rglob("*"))
    }


def _manifest(root: Path) -> Manifest:
    return read_project(root)


def _next(manifest: Manifest) -> Manifest:
    """The manifest after the changes ``_stage_changes`` stages."""
    context = {"session": _NEW_HASH}
    return manifest.model_copy(
        update={
            "runs": {"r1": RunEntry(frame_hash=_NEW_HASH), "r2": RunEntry(frame_hash=_NEW_HASH)},
            "datasets": {"isd": DatasetEntry(raw_hash=_OLD_HASH, context=context)},
            "angle_sets": (RegisteredFile(name="satp-local", version="1.5", hash=_NEW_HASH),),
        }
    )


def _stage_changes(txn) -> None:
    """Stage one of each change: a replaced folder, a new folder, files, a removal."""
    txn.stage_file(_REGISTERED).write_text("registered", encoding="utf-8")
    (txn.stage_folder(_RUN) / "table.csv").write_text("new run", encoding="utf-8")
    (txn.stage_folder(PurePosixPath("runs/r2")) / "table.csv").write_text("r2", encoding="utf-8")
    txn.stage_file(_DATASET_FILE).write_text("new record", encoding="utf-8")
    txn.stage_file(_NEW_CONTEXT).write_text("new context", encoding="utf-8")
    txn.remove(_OLD_CONTEXT)


def _commit_changes(root: Path) -> None:
    """Make the changes ``_stage_changes`` stages, reading the project as every change does."""
    manifest = read_project_for_change(root)
    with transaction(root) as txn:
        _stage_changes(txn)
        txn.commit(_next(manifest))


def _stage_changes_then_fail(root: Path) -> None:
    with transaction(root) as txn:
        _stage_changes(txn)
        msg = "interrupted"
        raise RuntimeError(msg)


def _assert_changes_committed(root: Path, manifest: Manifest) -> None:
    assert (root / _RUN / "table.csv").read_text(encoding="utf-8") == "new run"
    assert (root / "runs/r2/table.csv").read_text(encoding="utf-8") == "r2"
    assert (root / _DATASET_FILE).read_text(encoding="utf-8") == "new record"
    assert (root / _NEW_CONTEXT).read_text(encoding="utf-8") == "new context"
    assert not (root / _OLD_CONTEXT).exists()
    assert (root / _REGISTERED).read_text(encoding="utf-8") == "registered"
    assert _manifest(root) == _next(manifest)
    assert not (root / ".staging").exists()


def test_a_commit_puts_every_staged_change_in_place_and_lists_it(project):
    manifest = _manifest(project)
    _commit_changes(project)
    _assert_changes_committed(project, manifest)


def test_an_error_after_staging_leaves_the_project_as_it_was(project):
    before = _snapshot(project)
    manifest = _manifest(project)
    with pytest.raises(RuntimeError, match="interrupted"):
        _stage_changes_then_fail(project)
    assert _snapshot(project) == before
    assert not (project / ".staging").exists()
    _commit_changes(project)
    _assert_changes_committed(project, manifest)


def test_a_failed_manifest_write_puts_back_everything_already_moved(project, monkeypatch):
    before = _snapshot(project)
    manifest = _manifest(project)
    replace = os.replace
    manifest_path = os.fspath(project / "manifest.json")

    def disk_full(source, destination):
        if os.fspath(destination) == manifest_path:
            raise OSError(errno.ENOSPC, "No space left on device")
        replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", disk_full)
        with pytest.raises(OSError, match="No space left"):
            _commit_changes(project)
    # Byte for byte: the old run, record and context table are back, the new folders and
    # files are gone (the folder made for the registered file too), and the manifest is
    # unchanged.
    assert _snapshot(project) == before
    assert not (project / ".staging").exists()
    _commit_changes(project)
    _assert_changes_committed(project, manifest)


@pytest.mark.parametrize("step", ["moving the old run aside", "moving the new run in"])
def test_an_overwrite_whose_move_is_refused_keeps_the_old_files(project, monkeypatch, step):
    before = _snapshot(project)
    replace = os.replace
    target = project / _RUN
    refused = []

    def locked(source, destination):
        # Moving the old run aside has the run as its source; moving the new one in has it
        # as its destination, the first time (putting the old one back is the second).
        moving = source if step == "moving the old run aside" else destination
        if os.fspath(moving) == os.fspath(target) and not refused:
            refused.append(moving)
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(moving))
        replace(source, destination)

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(OutputFileLockedError, match=re.escape(repr(str(target)))) as err:
        _commit_changes(project)
    assert refused
    assert "Excel" in err.value.hint
    assert _snapshot(project) == before
    assert not (project / ".staging").exists()


class _Killed(BaseException):
    """The process dying: no handler can stop it, and it moves nothing more."""


def _dying_at(path: Path) -> Callable[[object, object], None]:
    """``os.replace`` as it runs in a process killed as it moves something onto ``path``.

    A dead process moves nothing more, so every later move fails too, putting anything back
    included: the change's staging folder keeps its journal, as a real kill leaves it.
    """
    replace = os.replace
    killed: list[object] = []

    def dying(source, destination):
        if killed or os.fspath(destination) == os.fspath(path):
            killed.append(destination)
            raise _Killed
        replace(source, destination)

    return dying


def test_a_commit_killed_part_way_is_put_back_by_the_next_change(project, monkeypatch):
    before = _snapshot(project)
    manifest = _manifest(project)
    with monkeypatch.context() as patch:
        # The process dies as the new record goes in, after the old one was moved out of
        # its place.
        patch.setattr(os, "replace", _dying_at(project / _DATASET_FILE))
        with pytest.raises(_Killed):
            _commit_changes(project)
    assert _manifest(project) == manifest  # the commit never landed
    read_project_for_change(project)
    # Byte for byte: the old run, record and context table the manifest lists are back,
    # and the new folders and files are gone.
    assert _snapshot(project) == before
    assert not (project / ".staging").exists()
    _commit_changes(project)
    _assert_changes_committed(project, manifest)


def test_a_commit_interrupted_after_its_manifest_is_replaced_keeps_the_change(project, monkeypatch):
    manifest = _manifest(project)
    replace = os.replace
    manifest_path = os.fspath(project / "manifest.json")

    def interrupted_after_the_manifest(source, destination):
        replace(source, destination)
        if os.fspath(destination) == manifest_path:
            raise _Killed

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted_after_the_manifest)
        with pytest.raises(_Killed):
            _commit_changes(project)
    # The manifest lists the change, so its files stay and the old copies go.
    _assert_changes_committed(project, manifest)
    read_project_for_change(project)
    _assert_changes_committed(project, manifest)


def test_an_undo_step_that_fails_keeps_the_old_copy_for_the_next_change(project, monkeypatch):
    before = _snapshot(project)
    manifest = _manifest(project)
    replace = os.replace
    manifest_path = os.fspath(project / "manifest.json")
    context = os.fspath(project / _OLD_CONTEXT)

    def disk_full_and_context_locked(source, destination):
        if os.fspath(destination) == manifest_path:
            raise OSError(errno.ENOSPC, "No space left on device")
        if os.fspath(destination) == context:  # only putting the old table back moves onto it
            raise PermissionError(errno.EACCES, "Permission denied", context)
        replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", disk_full_and_context_locked)
        with pytest.raises(OutputFileLockedError) as err:
            _commit_changes(project)
    [leftover] = (project / ".staging").iterdir()
    assert repr(str(leftover)) in str(err.value)  # it names where the old copy is kept
    assert isinstance(err.value.__cause__, OSError)
    assert err.value.__cause__.errno == errno.ENOSPC  # chained to the error that started it
    # Every other step was undone; only the old context table is still out of its place.
    assert _snapshot(project) == {k: v for k, v in before.items() if k != str(_OLD_CONTEXT)}
    read_project_for_change(project)
    assert _snapshot(project) == before
    assert not (project / ".staging").exists()
    _commit_changes(project)
    _assert_changes_committed(project, manifest)


def test_an_interrupt_whose_undo_fails_is_raised_as_itself_noting_the_failure(project, monkeypatch):
    before = _snapshot(project)
    replace = os.replace
    manifest_path = os.fspath(project / "manifest.json")
    context = os.fspath(project / _OLD_CONTEXT)

    def interrupted_and_context_locked(source, destination):
        if os.fspath(destination) == manifest_path:
            raise KeyboardInterrupt
        if os.fspath(destination) == context:  # only putting the old table back moves onto it
            raise PermissionError(errno.EACCES, "Permission denied", context)
        replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted_and_context_locked)
        with pytest.raises(KeyboardInterrupt) as err:
            _commit_changes(project)
    # The program stops as the user asked; the note says where the old copy is kept.
    [leftover] = (project / ".staging").iterdir()
    [note] = err.value.__notes__
    assert repr(str(leftover)) in note
    read_project_for_change(project)
    assert _snapshot(project) == before
    assert not (project / ".staging").exists()


def test_a_landed_commit_whose_journal_cannot_be_deleted_returns_keeping_the_change(
    project, monkeypatch
):
    manifest = _manifest(project)
    unlink = Path.unlink

    def journal_locked(self, *, missing_ok=False):
        if self.name == "journal.json":
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(self))
        unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", journal_locked)
        _commit_changes(project)
    assert _manifest(project) == _next(manifest)  # the commit landed
    [leftover] = (project / ".staging").iterdir()
    assert (leftover / "journal.json").is_file()
    # The manifest is no longer the one the journal recorded, so the next change keeps the
    # change and deletes the folder with the old copies.
    read_project_for_change(project)
    _assert_changes_committed(project, manifest)


def test_a_change_puts_back_an_interrupted_one_before_it_reads_even_when_refused(
    project, monkeypatch
):
    before = _snapshot(project)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", _dying_at(project / _DATASET_FILE))
        with pytest.raises(_Killed):
            _commit_changes(project)
    assert _snapshot(project) != before
    # Refused only once it has read the project: the file it registers does not exist. The
    # interrupted change was put back first, leaving the project as its manifest lists it.
    with pytest.raises(DataReferenceError):
        register_angle_set(project, project / "missing.toml")
    assert _snapshot(project) == before
    assert not (project / ".staging").exists()


def test_a_commit_is_refused_while_another_change_holds_its_journal(project, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", _dying_at(project / "manifest.json"))
        with pytest.raises(_Killed):
            _commit_changes(project)
    interrupted = _snapshot(project)
    [leftover] = (project / ".staging").iterdir()
    kept = _contents(leftover)
    manifest = _manifest(project)
    # A change that did not first put the interrupted one back, as a second process writing
    # at the same time would not, is refused before it moves anything.
    with transaction(project) as txn:
        txn.stage_file(_REGISTERED).write_text("another", encoding="utf-8")
        with pytest.raises(ProjectFormatError, match=re.escape(repr(str(leftover)))) as err:
            txn.commit(manifest)
    assert "one process writes to a project at a time" in str(err.value)
    assert _snapshot(project) == interrupted
    assert list((project / ".staging").iterdir()) == [leftover]
    assert _contents(leftover) == kept


_ISD = PurePosixPath("datasets/isd")
_LOCATION = PurePosixPath("datasets/isd/context/location.csv")


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("stage_folder", _ISD), ("remove", _LOCATION)),
        (("remove", _ISD), ("remove", _LOCATION)),
        (("remove", _ISD), ("stage_file", _LOCATION)),
        (("stage_file", _LOCATION), ("stage_folder", _ISD)),
        (("stage_file", _LOCATION), ("remove", _LOCATION)),
    ],
    ids=[
        "folder-then-file-in-it",
        "removals",
        "removal-then-file-in-it",
        "file-then-its-folder",
        "same-path",
    ],
)
def test_a_path_inside_or_around_one_already_in_the_change_is_refused(project, first, second):
    before = _snapshot(project)
    with transaction(project) as txn:
        getattr(txn, first[0])(first[1])
        with pytest.raises(ValueError, match=re.escape(f"{str(first[1])!r}")):
            getattr(txn, second[0])(second[1])
    assert _snapshot(project) == before


def test_a_file_in_a_staged_folder_is_committed_and_one_outside_it_is_refused(project):
    manifest = _manifest(project)
    with transaction(project) as txn:
        txn.stage_folder(_RUN)
        txn.staged(_RUN / "table.csv").write_text("new run", encoding="utf-8")
        with pytest.raises(ValueError, match=re.escape(repr(str(_DATASET_FILE)))):
            txn.staged(_DATASET_FILE)
        txn.commit(manifest)
    assert [path.name for path in (project / _RUN).iterdir()] == ["table.csv"]
    assert (project / _RUN / "table.csv").read_text(encoding="utf-8") == "new run"


def test_a_staging_folder_left_by_an_interrupted_run_is_ignored_then_cleaned(project):
    manifest = _manifest(project)
    # What a process killed before its commit started can leave: its staging folder, with
    # nothing moved out of the project, beside a folder the manifest does not list.
    leftover = project / ".staging" / "0123456789abcdef"
    (leftover / "new" / "runs" / "r2").mkdir(parents=True)
    (leftover / "new" / "runs" / "r2" / "table.csv").write_text("half", encoding="utf-8")
    unlisted = project / "runs" / "r2"
    unlisted.mkdir()
    (unlisted / "stale.csv").write_text("stale", encoding="utf-8")
    assert _manifest(project) == manifest  # readers trust only the manifest
    _commit_changes(project)
    _assert_changes_committed(project, manifest)
    # The next write of that name replaced the unlisted folder whole.
    assert [path.name for path in unlisted.iterdir()] == ["table.csv"]


# --- Interrupted changes, as the workspace functions meet them -----------------------------------

_HEADER = "id,LocationID,SessionID," + ",".join(LABELS)
_VENICE = "LocationID,city\nA,Venice\nB,London\n"
_PARIS = "LocationID,city\nA,Paris\nB,Rome\n"
_WEATHER = "SessionID,weather\ns1,rain\ns2,sun\n"


def _study_mapping() -> SurveyMapping:
    ids = {"response": "id", "location": "LocationID", "session": "SessionID"}
    return SurveyMapping.model_validate(raw_mapping(ids))


@pytest.fixture
def study(tmp_path) -> Path:
    """A project holding the dataset ``small``, whose mapping names location and session ids."""
    root = init_project(tmp_path / "study")
    rows = (f"r1,A,s1,{COMPLETE}", f"r2,B,s2,{COMPLETE_B}")
    export = write_csv(tmp_path, _HEADER, *rows, name="small.csv")
    add_dataset(root, "small", export, _study_mapping())
    return root


def _table(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _interrupted(root: Path, change: Callable[[], object], *, at: str = "manifest.json") -> Path:
    """Make ``change`` in a process killed as it moves a file onto ``at``; return its staging.

    Killed at the manifest, everything the change moves is in place by then; nothing of it
    is put back.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "replace", _dying_at(root / at))
        with pytest.raises(_Killed):
            change()
    [folder] = (root / ".staging").iterdir()
    return folder


def _cities(root: Path) -> list[str]:
    table = context_table(root, "small", "location")
    return join_context(open_dataset(root, "small"), table, "location").frame["city"].tolist()


@pytest.mark.parametrize(
    "at",
    [
        # The new table and record are in place, but the manifest lists the old table.
        pytest.param("manifest.json", id="killed-at-the-manifest"),
        # The old record was moved aside and the new one never came in.
        pytest.param("datasets/small/dataset.toml", id="killed-at-the-record"),
    ],
)
def test_readers_report_a_table_overwrite_that_did_not_finish(study, tmp_path, at):
    venice = _table(tmp_path, "venice.csv", _VENICE)
    add_table(study, "small", "location", venice)
    paris = _table(tmp_path, "paris.csv", _PARIS)
    leftover = _interrupted(
        study, lambda: add_table(study, "small", "location", paris, overwrite=True), at=at
    )
    readers = (
        lambda: context_table(study, "small", "location"),
        lambda: open_dataset(study, "small"),
    )
    for read in readers:
        with pytest.raises(ProjectFormatError, match=re.escape(repr(str(leftover)))) as err:
            read()
        assert "did not finish" in str(err.value)
        assert "add_table" in err.value.hint
    # Any change puts the old table back first; it is then the one listed and served.
    save_run(study, "again", read_run(study, "small-status"))
    assert read_project(study).datasets["small"].context == {"location": hash_file(venice)}
    assert _cities(study) == ["Venice", "London"]


def test_read_run_reports_a_run_overwrite_that_did_not_finish(study):
    survey = open_dataset(study, "small")
    save_run(study, "kept", survey)
    first = survey.select([True, False])
    leftover = _interrupted(study, lambda: save_run(study, "kept", first, overwrite=True))
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(leftover)))) as err:
        read_run(study, "kept")
    assert "did not finish" in str(err.value)
    # Any change puts the old run back first.
    save_run(study, "other", first)
    assert read_run(study, "kept").frame["ssp_response_id"].tolist() == ["r1", "r2"]


def test_a_table_interrupted_for_one_level_is_put_back_before_another_level_is_added(
    study, tmp_path
):
    venice = _table(tmp_path, "venice.csv", _VENICE)
    weather = _table(tmp_path, "weather.csv", _WEATHER)
    _interrupted(study, lambda: add_table(study, "small", "location", venice))
    add_table(study, "small", "session", weather)
    record = tomllib.loads((study / "datasets/small/dataset.toml").read_text(encoding="utf-8"))
    assert list(record["context"]) == ["session"]
    assert read_project(study).datasets["small"].context == {"session": hash_file(weather)}
    assert not (study / "datasets/small/context/location.csv").exists()
    # The interrupted level was never added, so it can be added now.
    add_table(study, "small", "location", venice)
    assert context_table(study, "small", "location").read_bytes() == venice.read_bytes()
    assert _cities(study) == ["Venice", "London"]


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        pytest.param(
            lambda root, export: add_dataset(root, "small", export, _study_mapping()),
            ProjectEntryExistsError,
            id="add_dataset",
        ),
        pytest.param(
            lambda root, export: add_table(root, "other", "location", export),
            DataReferenceError,
            id="add_table",
        ),
        pytest.param(
            lambda root, export: register_angle_set(root, export.with_name("missing.toml")),
            DataReferenceError,
            id="register_angle_set",
        ),
        pytest.param(
            lambda root, export: register_circumplex(root, export.with_name("missing.toml")),
            DataReferenceError,
            id="register_circumplex",
        ),
        pytest.param(
            lambda root, _export: save_run(root, "small-status", read_run(root, "small-status")),
            RunExistsError,
            id="save_run",
        ),
        pytest.param(
            lambda root, _export: run(root, "project", "small", name="small-status"),
            RunExistsError,
            id="run",
        ),
    ],
)
def test_every_change_puts_back_an_interrupted_one_before_it_reads_the_project(
    study, tmp_path, change, refusal
):
    before = _snapshot(study)
    venice = _table(tmp_path, "venice.csv", _VENICE)
    _interrupted(study, lambda: add_table(study, "small", "location", venice))
    assert _snapshot(study) != before
    with pytest.raises(refusal):
        change(study, tmp_path / "small.csv")
    assert _snapshot(study) == before
    assert not (study / ".staging").exists()


# --- Hash checks --------------------------------------------------------------------------------


def test_a_file_whose_bytes_match_its_hash_is_read(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_bytes(b"id,PAQ1\n1,5\n")
    assert read_checked(path, hash_bytes(b"id,PAQ1\n1,5\n"), what="raw file") == b"id,PAQ1\n1,5\n"


def test_a_file_whose_bytes_changed_raises_naming_both_hashes(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_bytes(b"id,PAQ1\n1,4\n")
    expected = hash_bytes(b"id,PAQ1\n1,5\n")
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(path)))) as err:
        read_checked(path, expected, what="raw file")
    assert str(err.value).startswith("raw file ")
    assert expected in str(err.value)
    assert hash_bytes(b"id,PAQ1\n1,4\n") in str(err.value)


def test_a_missing_file_is_one_the_project_lacks_named_as_it_is_listed(tmp_path):
    path = tmp_path / "raw.csv"
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(path)))) as err:
        read_checked(path, hash_bytes(b"id,PAQ1\n1,5\n"), what="raw file")
    assert str(err.value).startswith("raw file ")
    assert "manifest lists" in str(err.value)
