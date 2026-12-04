"""The staged transaction: what a commit puts in place, and what a failure leaves untouched.

Also how a change that did not finish is met: the next change puts it back before it reads
the project, and readers report it until then; and how a reader that meets a change
committed while it reads reports it.
"""

from __future__ import annotations

import dataclasses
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
    _project,
    _runs,
    add_dataset,
    add_table,
    context_table,
    export_run,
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
from tests._helpers import (
    COMPLETE,
    COMPLETE_B,
    LABELS,
    after_call,
    assert_put_back,
    location_cities,
    one_revision_on,
    project_files,
    raw_mapping,
    write_csv,
    write_text,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from soundscapy.survey.read import Survey
    from soundscapy.tables import Table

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
                    "runs": {"r1": RunEntry(frame_hash=_OLD_HASH, sidecar_hash=_OLD_HASH)},
                    "datasets": {
                        "isd": DatasetEntry(raw_hash=_OLD_HASH, context={"location": _OLD_HASH})
                    },
                }
            )
        )
    return root


def _manifest(root: Path) -> Manifest:
    return read_project(root)


def _next(manifest: Manifest) -> Manifest:
    """The manifest after the changes ``_stage_changes`` stages."""
    context = {"session": _NEW_HASH}
    new_run = RunEntry(frame_hash=_NEW_HASH, sidecar_hash=_NEW_HASH)
    return manifest.model_copy(
        update={
            "runs": {"r1": new_run, "r2": new_run},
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
    """The changes ``_stage_changes`` stages are in place, in one commit after ``manifest``."""
    assert (root / _RUN / "table.csv").read_text(encoding="utf-8") == "new run"
    assert (root / "runs/r2/table.csv").read_text(encoding="utf-8") == "r2"
    assert (root / _DATASET_FILE).read_text(encoding="utf-8") == "new record"
    assert (root / _NEW_CONTEXT).read_text(encoding="utf-8") == "new context"
    assert not (root / _OLD_CONTEXT).exists()
    assert (root / _REGISTERED).read_text(encoding="utf-8") == "registered"
    # One commit: the manifest lists the changes, one revision on from ``manifest``.
    assert _manifest(root) == one_revision_on(_next(manifest))
    assert not (root / ".staging").exists()


def test_a_commit_puts_every_staged_change_in_place_and_lists_it(project):
    manifest = _manifest(project)
    _commit_changes(project)
    _assert_changes_committed(project, manifest)


def test_a_commit_numbers_its_manifest_one_on_from_the_one_it_replaces(project):
    manifest = read_project_for_change(project)
    # init_project wrote revision 0, and the fixture committed one change.
    assert manifest.revision == 1
    with transaction(project) as txn:
        txn.stage_file(_REGISTERED).write_text("registered", encoding="utf-8")
        txn.commit(manifest)
    assert _manifest(project).revision == 2


def test_a_commit_built_from_a_manifest_at_another_revision_is_refused(project):
    before = project_files(project)
    with transaction(project) as txn:
        txn.stage_file(_REGISTERED).write_text("registered", encoding="utf-8")
        # Built from revision 7, while the project's manifest is at 1: it changed since.
        with pytest.raises(ProjectFormatError, match="changed since this change read it") as err:
            txn.commit(_manifest(project).model_copy(update={"revision": 7}))
    assert "make the change again" in err.value.hint
    # Refused before its journal: nothing of the change moved, and its folder is gone.
    assert project_files(project) == before
    assert not (project / ".staging").exists()


def test_an_error_after_staging_leaves_the_project_as_it_was(project):
    before = project_files(project)
    manifest = _manifest(project)
    with pytest.raises(RuntimeError, match="interrupted"):
        _stage_changes_then_fail(project)
    assert project_files(project) == before
    assert not (project / ".staging").exists()
    _commit_changes(project)
    _assert_changes_committed(project, manifest)


def _disk_full() -> OSError:
    return OSError(errno.ENOSPC, "No space left on device")


def _manifest_refused(
    root: Path,
    error: Callable[[], BaseException] = _disk_full,
    *,
    locked: Path | None = None,
    once: bool = False,
) -> Callable[[object, object], None]:
    """``os.replace`` as it runs when replacing ``root``'s manifest raises ``error()``.

    By default the disk is full. With ``locked``, every move onto that path is refused too,
    as a file open in another program is on Windows. With ``once``, only the first replace
    of the manifest fails, so putting the change back can write it again.
    """
    replace = os.replace
    manifest = os.fspath(root / "manifest.json")
    refused: list[object] = []

    def refusing(source, destination):
        if os.fspath(destination) == manifest and not (once and refused):
            refused.append(destination)
            raise error()
        if locked is not None and os.fspath(destination) == os.fspath(locked):
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(locked))
        replace(source, destination)

    return refusing


def test_a_failed_manifest_write_puts_back_everything_moved_and_keeps_its_journal(
    project, monkeypatch
):
    before = project_files(project)
    manifest = _manifest(project)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", _manifest_refused(project))
        with pytest.raises(OutputFileLockedError, match="No space left") as err:
            _commit_changes(project)
    # Byte for byte: the old run, record and context table are back, the new folders and
    # files are gone (the folder made for the registered file too). The manifest could not
    # be written again either, so the journal stays for the next change to finish with.
    assert project_files(project) == before
    [leftover] = (project / ".staging").iterdir()
    assert (leftover / "journal.json").is_file()
    assert repr(str(leftover)) in str(err.value)
    assert isinstance(err.value.__cause__, OSError)
    assert err.value.__cause__.errno == errno.ENOSPC  # chained to the error that started it
    _commit_changes(project)
    _assert_changes_committed(project, one_revision_on(manifest))


@pytest.mark.parametrize("step", ["moving the old run aside", "moving the new run in"])
def test_an_overwrite_whose_move_is_refused_keeps_the_old_files(project, monkeypatch, step):
    before = project_files(project)
    manifest = _manifest(project)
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
    assert_put_back(project, before, manifest)


class _Killed(BaseException):
    """The process dying: no handler can stop it, and it moves nothing more."""


def _dying_at(path: Path, *, moving_out: bool = False) -> Callable[[object, object], None]:
    """``os.replace`` as it runs in a process killed as it moves something onto ``path``.

    With ``moving_out``, the process is killed as it moves ``path`` itself away instead. A
    dead process moves nothing more, so every later move fails too, putting anything back
    included: the change's staging folder keeps its journal, as a real kill leaves it.
    """
    replace = os.replace
    killed: list[object] = []

    def dying(source, destination):
        moved = source if moving_out else destination
        if killed or os.fspath(moved) == os.fspath(path):
            killed.append(moved)
            raise _Killed
        replace(source, destination)

    return dying


def _journal_locked(unlink: Callable[..., None]) -> Callable[..., None]:
    """``Path.unlink`` as it runs when a staging folder's journal cannot be deleted."""

    def locked(self, *, missing_ok=False):
        if self.name == "journal.json":
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(self))
        unlink(self, missing_ok=missing_ok)

    return locked


def _interrupted(
    root: Path,
    change: Callable[[], object],
    *,
    at: str | PurePosixPath = "manifest.json",
    moving_out: bool = False,
) -> Path:
    """Make ``change`` in a process killed as it moves a file onto ``at``; return its staging.

    With ``moving_out``, the process is killed as it moves ``at`` itself aside instead.
    Killed at the manifest, everything the change moves is in place by then; nothing of it
    is put back.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "replace", _dying_at(root / at, moving_out=moving_out))
        with pytest.raises(_Killed):
            change()
    [folder] = (root / ".staging").iterdir()
    return folder


def test_a_commit_killed_part_way_is_put_back_by_the_next_change(project):
    before = project_files(project)
    manifest = _manifest(project)
    # The process dies as the new record goes in, after the old one was moved out of its
    # place.
    _interrupted(project, lambda: _commit_changes(project), at=_DATASET_FILE)
    assert _manifest(project) == manifest  # the commit never landed
    read_project_for_change(project)
    # Byte for byte: the old run, record and context table the manifest lists are back,
    # and the new folders and files are gone.
    assert_put_back(project, before, manifest)
    _commit_changes(project)
    _assert_changes_committed(project, one_revision_on(manifest))


def test_a_change_reads_the_manifest_that_putting_back_a_killed_one_wrote(project):
    manifest = _manifest(project)
    _interrupted(project, lambda: _commit_changes(project), at=_DATASET_FILE)
    # Settling puts the killed change back and writes the manifest again, one revision on.
    # The change builds on that manifest, not on the one read before settling, which a
    # commit would refuse as no longer the project's.
    settled = read_project_for_change(project)
    assert settled == read_project(project)
    assert settled == one_revision_on(manifest)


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
    before = project_files(project)
    manifest = _manifest(project)
    with monkeypatch.context() as patch:
        # Only putting the old table back moves onto it.
        patch.setattr(os, "replace", _manifest_refused(project, locked=project / _OLD_CONTEXT))
        with pytest.raises(OutputFileLockedError) as err:
            _commit_changes(project)
    [leftover] = (project / ".staging").iterdir()
    assert repr(str(leftover)) in str(err.value)  # it names where the old copy is kept
    assert isinstance(err.value.__cause__, OSError)
    assert err.value.__cause__.errno == errno.ENOSPC  # chained to the error that started it
    # Every other step was undone; only the old context table is still out of its place.
    assert project_files(project) == {k: v for k, v in before.items() if k != str(_OLD_CONTEXT)}
    read_project_for_change(project)
    assert_put_back(project, before, manifest)
    _commit_changes(project)
    _assert_changes_committed(project, one_revision_on(manifest))


def test_an_interrupt_whose_undo_fails_is_raised_as_itself_noting_the_failure(project, monkeypatch):
    before = project_files(project)
    manifest = _manifest(project)
    # Only putting the old table back moves onto it.
    interrupted = _manifest_refused(project, KeyboardInterrupt, locked=project / _OLD_CONTEXT)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted)
        with pytest.raises(KeyboardInterrupt) as err:
            _commit_changes(project)
    # The program stops as the user asked; the note says where the old copy is kept.
    [leftover] = (project / ".staging").iterdir()
    [note] = err.value.__notes__
    assert repr(str(leftover)) in note
    read_project_for_change(project)
    assert_put_back(project, before, manifest)


def test_a_landed_commit_whose_journal_cannot_be_deleted_returns_keeping_the_change(
    project, monkeypatch
):
    manifest = _manifest(project)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", _journal_locked(Path.unlink))
        _commit_changes(project)
    assert _manifest(project) == one_revision_on(_next(manifest))
    [leftover] = (project / ".staging").iterdir()
    assert (leftover / "journal.json").is_file()
    # The manifest is no longer the one the journal recorded, so the next change keeps the
    # change and deletes the folder with the old copies.
    read_project_for_change(project)
    _assert_changes_committed(project, manifest)


def test_a_change_that_cannot_delete_a_landed_commits_journal_names_its_staging_folder(
    project, monkeypatch
):
    manifest = _manifest(project)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", _journal_locked(Path.unlink))
        _commit_changes(project)  # it lands, and its journal stays
        [leftover] = (project / ".staging").iterdir()
        # The next change finds the commit landed, but cannot delete its journal either.
        with pytest.raises(OutputFileLockedError, match=re.escape(repr(str(leftover)))) as err:
            read_project_for_change(project)
    assert isinstance(err.value.__cause__, PermissionError)
    assert "next change" in err.value.hint
    # The project lists the landed change, and the journal waits for the next change.
    assert _manifest(project) == one_revision_on(_next(manifest))
    assert (leftover / "journal.json").is_file()
    read_project_for_change(project)
    _assert_changes_committed(project, manifest)


@pytest.mark.parametrize(
    ("error", "raised"),
    [(_disk_full, OutputFileLockedError), (KeyboardInterrupt, KeyboardInterrupt)],
    ids=["disk-full", "interrupt"],
)
def test_a_put_back_whose_journal_cannot_be_deleted_names_its_staging_folder(
    project, monkeypatch, error, raised
):
    before = project_files(project)
    manifest = _manifest(project)
    with monkeypatch.context() as patch:
        # The commit is stopped at the manifest, and is put back in full: the manifest is
        # written again. Only its journal cannot be deleted, as when another program holds
        # it open on Windows.
        patch.setattr(os, "replace", _manifest_refused(project, error, once=True))
        patch.setattr(Path, "unlink", _journal_locked(Path.unlink))
        with pytest.raises(raised) as err:
            _commit_changes(project)
    [leftover] = (project / ".staging").iterdir()
    assert (leftover / "journal.json").is_file()
    if isinstance(err.value, OutputFileLockedError):
        assert repr(str(leftover)) in str(err.value)
        assert "next change" in err.value.hint
        assert isinstance(err.value.__cause__, OSError)
        assert err.value.__cause__.errno == errno.ENOSPC  # chained to the error that started it
    else:
        # The program stops as the user asked; the note says where the journal is kept.
        [note] = err.value.__notes__
        assert repr(str(leftover)) in note
    # Put back: the project lists what it listed, one revision on.
    assert _manifest(project) == one_revision_on(manifest)
    # That manifest no longer has the hash the journal recorded, so the next change only
    # deletes the journal, and the folder with it.
    read_project_for_change(project)
    assert_put_back(project, before, manifest)


def test_a_put_back_whose_journal_stays_is_not_reported_later_as_landed(project, monkeypatch):
    before = project_files(project)
    manifest = _manifest(project)
    with monkeypatch.context() as patch:
        # The commit is stopped at the manifest and put back in full, but its journal is
        # held open by another program, and still is when the next change settles it.
        patch.setattr(os, "replace", _manifest_refused(project, _disk_full, once=True))
        patch.setattr(Path, "unlink", _journal_locked(Path.unlink))
        with pytest.raises(OutputFileLockedError) as failed:
            _commit_changes(project)
        with pytest.raises(OutputFileLockedError) as later:
            read_project_for_change(project)
    assert "(it was put back)" in str(failed.value)
    # The put-back wrote the manifest one revision on, so the later change cannot tell this
    # journal from a landed commit's: it says only that the project is as its manifest lists
    # it, never that the change, which was not saved, landed.
    assert "landed" not in str(later.value)
    assert "(the project is as its manifest lists it)" in str(later.value)
    read_project_for_change(project)
    assert_put_back(project, before, manifest)


def test_an_interrupt_once_the_manifest_is_replaced_notes_that_the_commit_landed(
    project, monkeypatch
):
    manifest = _manifest(project)
    replace = os.replace
    manifest_path = os.fspath(project / "manifest.json")

    def interrupted_after_the_manifest(source, destination):
        replace(source, destination)
        if os.fspath(destination) == manifest_path:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupted_after_the_manifest)
        patch.setattr(Path, "unlink", _journal_locked(Path.unlink))
        with pytest.raises(KeyboardInterrupt) as err:
            _commit_changes(project)
    # The commit that stopped is the one settled, so the note can say it landed.
    [note] = err.value.__notes__
    assert "(its commit landed)" in note
    read_project_for_change(project)
    _assert_changes_committed(project, manifest)


def test_a_journal_another_process_deleted_first_counts_as_deleted(project, monkeypatch):
    before = project_files(project)
    manifest = _manifest(project)
    leftover = _interrupted(project, lambda: _commit_changes(project))
    unlink = Path.unlink

    def deleted_first(self, *, missing_ok=False):
        if self.name == "journal.json":
            # Another process settling the same change deletes the journal just before.
            unlink(self)
        unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", deleted_first)
        # Settled: nothing is kept, so there is no staging folder to name.
        settled = read_project_for_change(project)
    assert not leftover.exists()
    assert settled == one_revision_on(manifest)
    assert_put_back(project, before, manifest)


def test_a_change_that_only_removes_files_is_put_back_if_killed_part_way(project):
    before = project_files(project)
    manifest = _manifest(project)

    def remove_both() -> None:
        # Nothing is staged: the commit moves the two files aside, then writes the manifest.
        with transaction(project) as txn:
            txn.remove(_DATASET_FILE)
            txn.remove(_OLD_CONTEXT)
            txn.commit(_manifest(project))

    # Killed as it moves the second file aside, the first one already moved.
    _interrupted(project, remove_both, at=_OLD_CONTEXT, moving_out=True)
    assert not (project / _DATASET_FILE).exists()
    read_project_for_change(project)
    assert_put_back(project, before, manifest)


def test_a_change_puts_back_an_interrupted_one_before_it_reads_even_when_refused(project):
    before = project_files(project)
    manifest = _manifest(project)
    _interrupted(project, lambda: _commit_changes(project), at=_DATASET_FILE)
    assert project_files(project) != before
    # Refused only once it has read the project: the file it registers does not exist. The
    # interrupted change was put back first, leaving the project as its manifest lists it.
    with pytest.raises(DataReferenceError):
        register_angle_set(project, project / "missing.toml")
    assert_put_back(project, before, manifest)


def test_a_commit_is_refused_while_another_change_holds_its_journal(project):
    leftover = _interrupted(project, lambda: _commit_changes(project))
    interrupted = project_files(project)
    kept = project_files(leftover)
    manifest = _manifest(project)
    # A change that did not first put the interrupted one back, as a second process writing
    # at the same time would not, is refused before it moves anything.
    with transaction(project) as txn:
        txn.stage_file(_REGISTERED).write_text("another", encoding="utf-8")
        with pytest.raises(ProjectFormatError, match=re.escape(repr(str(leftover)))) as err:
            txn.commit(manifest)
    assert "one process writes to a project at a time" in str(err.value)
    assert project_files(project) == interrupted
    assert list((project / ".staging").iterdir()) == [leftover]
    assert project_files(leftover) == kept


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
    before = project_files(project)
    with transaction(project) as txn:
        getattr(txn, first[0])(first[1])
        with pytest.raises(ValueError, match=re.escape(f"{str(first[1])!r}")):
            getattr(txn, second[0])(second[1])
    assert project_files(project) == before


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
# The readers of the dataset ``small``'s record and location table, each given the project.
_DATASET_READERS: dict[str, Callable[[Path], object]] = {
    "context_table": lambda root: context_table(root, "small", "location"),
    "open_dataset": lambda root: open_dataset(root, "small"),
}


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


def _venice_then_paris(study: Path, tmp_path: Path) -> Callable[[], object]:
    """Add ``small``'s location table, of Venice; return its overwrite with one of Paris."""
    add_table(study, "small", "location", write_text(tmp_path, _VENICE, "venice.csv"))
    paris = write_text(tmp_path, _PARIS, "paris.csv")
    return lambda: add_table(study, "small", "location", paris, overwrite=True)


def _kept(study: Path) -> Survey:
    """Save the dataset ``small`` as the run ``kept``; return its first response alone."""
    survey = open_dataset(study, "small")
    save_run(study, "kept", survey)
    return survey.select([True, False])


def _assert_reported_alone(err: BaseException) -> None:
    """A traceback of ``err`` shows no other error with it.

    A reader that meets a change reports the change alone, not chained to the edit report
    it would otherwise have made, which a traceback would show first.
    """
    assert err.__cause__ is None
    assert err.__context__ is None or err.__suppress_context__


def _assert_unfinished(read: Callable[[], object], leftover: Path) -> None:
    """``read`` reports the change whose staging folder is ``leftover`` as one not finished.

    The hint names the changes to the project, any of which puts it back first.
    """
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(leftover)))) as err:
        read()
    assert "did not finish" in str(err.value)
    assert "add_table" in err.value.hint
    assert "save_run" in err.value.hint
    _assert_reported_alone(err.value)


@pytest.mark.parametrize(
    ("at", "moving_out", "opens"),
    [
        # The new table and record are in place, but the manifest lists the old table.
        pytest.param("manifest.json", False, False, id="killed-at-the-manifest"),
        # The old record was moved aside and the new one never came in.
        pytest.param("datasets/small/dataset.toml", False, False, id="killed-at-the-record"),
        # The old table was moved aside, and the old record, which the manifest agrees
        # with, is still in place: only the listed table is missing, so the dataset opens.
        pytest.param(
            "datasets/small/dataset.toml", True, True, id="killed-moving-the-old-record-aside"
        ),
    ],
)
def test_readers_report_a_table_overwrite_that_did_not_finish(
    study, tmp_path, at, moving_out, opens
):
    overwrite = _venice_then_paris(study, tmp_path)
    leftover = _interrupted(study, overwrite, at=at, moving_out=moving_out)
    _assert_unfinished(lambda: context_table(study, "small", "location"), leftover)
    if opens:
        assert open_dataset(study, "small").n() == 2
    else:
        _assert_unfinished(lambda: open_dataset(study, "small"), leftover)
    # Any change puts the old table back first; it is then the one listed and served.
    save_run(study, "again", read_run(study, "small-status"))
    venice = hash_file(tmp_path / "venice.csv")
    assert read_project(study).datasets["small"].context == {"location": venice}
    assert location_cities(study) == ["Venice", "London"]


@pytest.mark.parametrize("reader", list(_DATASET_READERS))
def test_readers_report_a_first_table_of_a_level_that_did_not_finish(study, tmp_path, reader):
    venice = write_text(tmp_path, _VENICE, "venice.csv")
    # Killed at the manifest: the table, and the record that holds it, are in place, but the
    # manifest lists no table for the level. A reader compares every level the record or the
    # manifest holds, so it reports the change rather than serve the unlisted table.
    leftover = _interrupted(study, lambda: add_table(study, "small", "location", venice))
    _assert_unfinished(lambda: _DATASET_READERS[reader](study), leftover)


@pytest.mark.parametrize(
    "at",
    [
        # The new run is in place, but the manifest lists the old run's table.
        pytest.param("manifest.json", id="killed-at-the-manifest"),
        # The old run was moved aside and the new one never came in.
        pytest.param("runs/kept", id="killed-moving-the-new-run-in"),
    ],
)
def test_read_run_reports_a_run_overwrite_that_did_not_finish(study, at):
    first = _kept(study)
    leftover = _interrupted(study, lambda: save_run(study, "kept", first, overwrite=True), at=at)
    _assert_unfinished(lambda: read_run(study, "kept"), leftover)
    # Any change puts the old run back first.
    save_run(study, "other", first)
    assert read_run(study, "kept").frame["ssp_response_id"].tolist() == ["r1", "r2"]


def _read_during_commit(
    monkeypatch,
    module: ModuleType,
    step: str,
    change: Callable[[], object],
    *,
    at: Path,
    moving_in: bool = False,
) -> None:
    """Have the reader's next ``step`` in ``module`` run in the middle of ``change``'s commit.

    It runs once the commit has moved ``at`` out of its place, as by another process, or
    with ``moving_in``, a new file or folder in at ``at``; the commit then finishes, or
    fails and is put back, before the reader goes on with what the step returned or raised.
    """
    real = getattr(module, step)

    def mid_commit(*args, **kwargs):
        monkeypatch.setattr(module, step, real)  # one change, during one read
        outcome: list[tuple[object, Exception | None]] = []
        replace = os.replace

        def then_read(source, destination):
            replace(source, destination)
            moved = destination if moving_in else source
            if os.fspath(moved) == os.fspath(at) and not outcome:
                try:
                    outcome.append((real(*args, **kwargs), None))
                except Exception as err:  # noqa: BLE001  # the reader meets it once the commit is done
                    outcome.append((None, err))

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "replace", then_read)
            change()
        [(read, failure)] = outcome
        if failure is not None:
            raise failure
        return read

    monkeypatch.setattr(module, step, mid_commit)


def _assert_changed_while_read(read: Callable[[], object], root: Path) -> None:
    """``read`` reports a change made while it read the project, not an edit."""
    with pytest.raises(ProjectFormatError, match="changed while it was being read") as err:
        read()
    assert repr(str(root)) in str(err.value)
    assert "read it again" in err.value.hint
    assert not (root / ".staging").exists()  # the change finished
    _assert_reported_alone(err.value)


@pytest.mark.parametrize("reader", list(_DATASET_READERS))
def test_a_reader_that_meets_its_dataset_record_moved_aside_by_a_change_says_so(
    study, tmp_path, monkeypatch, reader
):
    overwrite = _venice_then_paris(study, tmp_path)
    # The record is read in the middle of the overwrite, once the old one was moved aside.
    record = study / "datasets/small/dataset.toml"
    _read_during_commit(monkeypatch, _project, "read_toml", overwrite, at=record)
    _assert_changed_while_read(lambda: _DATASET_READERS[reader](study), study)
    assert location_cities(study) == ["Paris", "Rome"]


@pytest.mark.parametrize("step", ["read_checked", "read_parquet"], ids=["sidecar", "table"])
def test_read_run_that_meets_its_run_moved_aside_by_a_change_says_so(study, monkeypatch, step):
    first = _kept(study)
    overwrite = lambda: save_run(study, "kept", first, overwrite=True)  # noqa: E731
    # The run's folder held the file when the reader looked; it reads it in the middle of the
    # overwrite, once the old folder was moved aside.
    _read_during_commit(monkeypatch, _runs, step, overwrite, at=study / "runs/kept")
    _assert_changed_while_read(lambda: read_run(study, "kept"), study)
    assert read_run(study, "kept").frame["ssp_response_id"].tolist() == ["r1"]


def test_read_run_that_meets_a_table_of_other_columns_committed_while_it_reads_says_so(
    study, tmp_path, monkeypatch
):
    survey = open_dataset(study, "small")
    by_city = join_context(survey, write_text(tmp_path, _VENICE, "venice.csv"), "location")
    by_weather = join_context(survey, write_text(tmp_path, _WEATHER, "weather.csv"), "session")
    save_run(study, "kept", by_city)
    overwrite = lambda: save_run(study, "kept", by_weather, overwrite=True)  # noqa: E731
    # The sidecar it read lists the old table's columns; the table it reads is the new one,
    # committed in full, as by another process, once the sidecar was read.
    after_call(monkeypatch, _runs, "read_checked", overwrite)
    _assert_changed_while_read(lambda: read_run(study, "kept"), study)
    assert "weather" in read_run(study, "kept").frame.columns


def test_a_reader_that_meets_the_staging_folder_being_deleted_compares_the_manifest(
    study, monkeypatch
):
    first = _kept(study)
    iterdir = Path.iterdir

    def deleted_as_listed(self):
        if self.name == ".staging":
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", os.fspath(self))
        return iterdir(self)

    def overwrite() -> None:
        save_run(study, "kept", first, overwrite=True)
        # The reader finds the staging folder there, and the change deletes it as the
        # reader lists it.
        (study / ".staging").mkdir()
        monkeypatch.setattr(Path, "iterdir", deleted_as_listed)

    after_call(monkeypatch, _runs, "read_project", overwrite)
    with pytest.raises(ProjectFormatError, match="changed while it was being read"):
        read_run(study, "kept")


@pytest.mark.parametrize(
    ("reader", "step"),
    [
        # The record it reads is the new one, the manifest it read the old one.
        ("context_table", "read_project"),
        ("open_dataset", "read_project"),
        # The record agrees with the manifest it read, the table it reads is the new one.
        ("context_table", "_listed_record"),
    ],
)
def test_a_reader_that_meets_a_table_committed_while_it_reads_says_so(
    study, tmp_path, monkeypatch, reader, step
):
    overwrite = _venice_then_paris(study, tmp_path)
    # The overwrite is committed in full, as by another process, once the step has returned.
    after_call(monkeypatch, _project, step, overwrite)
    # What it read last is the new change's, so the project is not edited, only changed.
    _assert_changed_while_read(lambda: _DATASET_READERS[reader](study), study)
    assert location_cities(study) == ["Paris", "Rome"]


def test_read_run_that_meets_a_run_committed_while_it_reads_says_so(study, monkeypatch):
    first = _kept(study)
    overwrite = lambda: save_run(study, "kept", first, overwrite=True)  # noqa: E731
    after_call(monkeypatch, _runs, "read_project", overwrite)
    # The run it reads is the new one, the manifest it read lists the old one's table.
    _assert_changed_while_read(lambda: read_run(study, "kept"), study)
    assert read_run(study, "kept").frame["ssp_response_id"].tolist() == ["r1"]


# A run saved again with the same table and other notes: only its sidecar differs, so a
# reader tells the two runs apart by the sidecar's hash, which the manifest lists.


def _saved_again(study: Path) -> tuple[Table, Table]:
    """Save the status as the run ``kept``; return it, and the same table with other notes."""
    status = read_run(study, "small-status")
    save_run(study, "kept", status)
    return status, dataclasses.replace(status, notes=("saved again",))


def _listing_kept_as_saved(study: Path, manifest: Manifest) -> Manifest:
    """``manifest`` listing the run ``kept`` by the sidecar now in its folder, one revision on."""
    sidecar_hash = hash_file(study / "runs/kept/table.json")  # the status, read back as a Table
    entry = manifest.runs["kept"].model_copy(update={"sidecar_hash": sidecar_hash})
    return one_revision_on(manifest).model_copy(update={"runs": {**manifest.runs, "kept": entry}})


def test_a_run_saved_again_with_the_same_table_lists_its_new_sidecar_one_revision_on(study):
    _, renoted = _saved_again(study)
    manifest = read_project(study)
    assert manifest.revision == 2  # created, then the dataset added and the run saved
    save_run(study, "kept", renoted, overwrite=True)
    saved_again = read_project(study)
    assert saved_again == _listing_kept_as_saved(study, manifest)
    assert saved_again.revision == 3
    assert saved_again.runs["kept"].frame_hash == manifest.runs["kept"].frame_hash
    assert saved_again.runs["kept"].sidecar_hash != manifest.runs["kept"].sidecar_hash
    assert read_run(study, "kept").notes == ("saved again",)


def test_a_run_saved_again_with_the_same_table_commits_only_with_its_manifest(study, monkeypatch):
    status, renoted = _saved_again(study)
    manifest = read_project(study)
    listed = (study / "manifest.json").read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", _manifest_refused(study))
        # Replacing the manifest is the commit: when it fails, the old run is put back. The
        # manifest cannot be written again either, so the journal waits for the next change.
        with pytest.raises(OutputFileLockedError, match="No space left"):
            save_run(study, "kept", renoted, overwrite=True)
    assert (study / "manifest.json").read_bytes() == listed
    assert read_run(study, "kept").notes == status.notes
    read_project_for_change(study)
    assert read_project(study) == one_revision_on(manifest)
    assert read_run(study, "kept").notes == status.notes
    assert not (study / ".staging").exists()


def test_a_run_saved_again_with_the_same_table_is_kept_by_the_next_change_if_its_journal_stays(
    study, monkeypatch
):
    status, renoted = _saved_again(study)
    manifest = read_project(study)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", _journal_locked(Path.unlink))
        save_run(study, "kept", renoted, overwrite=True)
    [leftover] = (study / ".staging").iterdir()
    assert (leftover / "journal.json").is_file()
    # The manifest is one revision on, no longer the one the journal recorded: the commit
    # landed, so the next change keeps it.
    assert read_project(study) == _listing_kept_as_saved(study, manifest)
    save_run(study, "other", status)
    assert read_run(study, "kept").notes == ("saved again",)
    assert not (study / ".staging").exists()


def test_a_run_saved_again_with_the_same_table_is_put_back_if_killed_part_way(study):
    status, renoted = _saved_again(study)
    manifest = read_project(study)
    # The old run was moved aside and the new one never came in.
    _interrupted(study, lambda: save_run(study, "kept", renoted, overwrite=True), at="runs/kept")
    read_project_for_change(study)
    # Settling puts the old run back, and writes the manifest again, listing it as before.
    assert read_project(study) == one_revision_on(manifest)
    assert read_run(study, "kept").notes == status.notes
    assert not (study / ".staging").exists()


@pytest.mark.parametrize("reader", ["read_run", "export_run"])
def test_readers_report_a_run_saved_again_with_the_same_table_that_did_not_finish(
    study, tmp_path, reader
):
    status, renoted = _saved_again(study)
    # Killed at the manifest: the new run is in place, its table the old one's, while the
    # manifest lists the old run. Its notes were never committed, so no reader returns them.
    leftover = _interrupted(study, lambda: save_run(study, "kept", renoted, overwrite=True))
    exported = tmp_path / "kept.csv"
    read = {
        "read_run": lambda: read_run(study, "kept"),
        "export_run": lambda: export_run(study, "kept", exported),
    }[reader]
    _assert_unfinished(read, leftover)
    assert not exported.exists()
    # Any change puts the old run back first.
    save_run(study, "other", status)
    assert read_run(study, "kept").notes == status.notes


def test_read_run_that_meets_a_run_saved_again_with_the_same_table_says_so(study, monkeypatch):
    _, renoted = _saved_again(study)
    overwrite = lambda: save_run(study, "kept", renoted, overwrite=True)  # noqa: E731
    # The reader looks for the run's sidecar once the old folder was moved aside, and finds
    # none; the change has finished when it checks the manifest.
    _read_during_commit(monkeypatch, _runs, "_saved", overwrite, at=study / "runs/kept")
    _assert_changed_while_read(lambda: read_run(study, "kept"), study)
    assert read_run(study, "kept").notes == ("saved again",)


def test_read_run_that_meets_a_run_saved_again_whose_commit_fails_says_so(study, monkeypatch):
    status, renoted = _saved_again(study)

    def overwrite_on_a_full_disk() -> None:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "replace", _manifest_refused(study))
            with pytest.raises(OutputFileLockedError, match="No space left"):
                save_run(study, "kept", renoted, overwrite=True)

    # The reader reads the new run once it is in place. The commit then fails at the
    # manifest and puts the old run back, so the new notes are never committed; the manifest
    # cannot be written again either, so the change keeps its journal.
    kept = study / "runs/kept"
    _read_during_commit(
        monkeypatch, _runs, "_saved", overwrite_on_a_full_disk, at=kept, moving_in=True
    )
    with pytest.raises(ProjectFormatError, match="did not finish") as err:
        read_run(study, "kept")
    [leftover] = (study / ".staging").iterdir()
    assert repr(str(leftover)) in str(err.value)
    save_run(study, "other", status)
    assert read_run(study, "kept").notes == status.notes


# A change put back, after its commit failed or its process was killed, leaves the files as
# the manifest lists them: a reader that met one of its files while it was in place knows
# the project changed only because the manifest was written again, one revision on.


def test_a_reader_that_meets_a_table_put_back_after_its_commit_failed_says_so(
    study, tmp_path, monkeypatch
):
    overwrite = _venice_then_paris(study, tmp_path)
    record = study / "datasets/small/dataset.toml"

    def overwrite_refused() -> None:
        replace = os.replace
        refused: list[object] = []

        def record_locked(source, destination):
            # Moving the new record in is refused, as a file open in another program is on
            # Windows; putting the old one back, the second move onto it, is not.
            if os.fspath(destination) == os.fspath(record) and not refused:
                refused.append(destination)
                raise PermissionError(errno.EACCES, "Permission denied", os.fspath(destination))
            replace(source, destination)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "replace", record_locked)
            with pytest.raises(OutputFileLockedError, match=re.escape(repr(str(record)))):
                overwrite()

    # The reader checks the stored table once the new one is in place; the commit then
    # fails and puts the old one back before the reader goes on.
    table = study / "datasets/small/context/location.csv"
    _read_during_commit(
        monkeypatch, _project, "read_checked", overwrite_refused, at=table, moving_in=True
    )
    _assert_changed_while_read(lambda: context_table(study, "small", "location"), study)
    assert location_cities(study) == ["Venice", "London"]


@pytest.mark.parametrize("reader", list(_DATASET_READERS))
def test_a_reader_that_meets_a_killed_change_put_back_before_it_checks_says_so(
    study, tmp_path, monkeypatch, reader
):
    overwrite = _venice_then_paris(study, tmp_path)
    _interrupted(study, overwrite)
    # The reader reads the killed change's record, in place; the next change then puts the
    # killed one back before the reader compares the record with the manifest.
    after_call(monkeypatch, _project, "read_toml", lambda: read_project_for_change(study))
    _assert_changed_while_read(lambda: _DATASET_READERS[reader](study), study)
    assert location_cities(study) == ["Venice", "London"]


@pytest.mark.parametrize("reader", list(_DATASET_READERS))
@pytest.mark.parametrize(
    ("put_back", "reported"),
    [(False, "did not finish"), (True, "changed while it was being read")],
    ids=["not-finished", "put-back-as-it-reads"],
)
def test_a_record_that_disagrees_because_of_a_change_is_reported_as_the_change_alone(
    study, tmp_path, monkeypatch, reader, put_back, reported
):
    overwrite = _venice_then_paris(study, tmp_path)
    _interrupted(study, overwrite)
    if put_back:
        after_call(monkeypatch, _project, "read_toml", lambda: read_project_for_change(study))
    # The record the reader reads is the killed change's, which the manifest does not list.
    with pytest.raises(ProjectFormatError, match=reported) as err:
        _DATASET_READERS[reader](study)
    # Only the change is reported: a traceback does not show the record as edited first.
    _assert_reported_alone(err.value)


def test_a_table_interrupted_for_one_level_is_put_back_before_another_level_is_added(
    study, tmp_path
):
    venice = write_text(tmp_path, _VENICE, "venice.csv")
    weather = write_text(tmp_path, _WEATHER, "weather.csv")
    _interrupted(study, lambda: add_table(study, "small", "location", venice))
    add_table(study, "small", "session", weather)
    record = tomllib.loads((study / "datasets/small/dataset.toml").read_text(encoding="utf-8"))
    assert list(record["context"]) == ["session"]
    assert read_project(study).datasets["small"].context == {"session": hash_file(weather)}
    assert not (study / "datasets/small/context/location.csv").exists()
    # The interrupted level was never added, so it can be added now.
    add_table(study, "small", "location", venice)
    assert context_table(study, "small", "location").read_bytes() == venice.read_bytes()
    assert location_cities(study) == ["Venice", "London"]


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
    before = project_files(study)
    manifest = read_project(study)
    venice = write_text(tmp_path, _VENICE, "venice.csv")
    _interrupted(study, lambda: add_table(study, "small", "location", venice))
    assert project_files(study) != before
    with pytest.raises(refusal):
        change(study, tmp_path / "small.csv")
    assert_put_back(study, before, manifest)


# --- Another change since this one read the project ----------------------------------------------


@pytest.mark.parametrize("committed", [True, False], ids=["committed", "put-back"])
def test_a_change_is_refused_when_another_was_committed_or_put_back_since_it_read_the_project(
    study, monkeypatch, committed
):
    status = read_run(study, "small-status")
    manifest = read_project(study)
    meanwhile: dict[str, bytes | None] = {}

    def other_change() -> None:
        # Another process saves the run ``b`` in full once this change has read the project.
        if committed:
            save_run(study, "b", status)
        else:
            # Its commit fails at the manifest and is put back, writing the manifest again.
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "replace", _manifest_refused(study, once=True))
                with pytest.raises(OSError, match="No space left"):
                    save_run(study, "b", status)
        meanwhile.update(project_files(study))

    after_call(monkeypatch, _runs, "read_project_for_change", other_change)
    with pytest.raises(ProjectFormatError, match="changed since this change read it") as err:
        save_run(study, "a", status)
    assert repr(str(study)) in str(err.value)
    assert "make the change again" in err.value.hint
    # Refused before anything of it moved: the project is as the other change left it.
    assert project_files(study) == meanwhile
    assert not (study / ".staging").exists()
    refused = read_project(study)
    if committed:
        runs = {**manifest.runs, "b": refused.runs["b"]}
        assert refused == one_revision_on(manifest).model_copy(update={"runs": runs})
        assert read_run(study, "b").frame["ssp_response_id"].tolist() == ["r1", "r2"]
    else:
        assert refused == one_revision_on(manifest)
    # Made again, the change builds on the project as it now is.
    save_run(study, "a", status)
    assert set(read_project(study).runs) == {*refused.runs, "a"}


# --- Hash checks --------------------------------------------------------------------------------


# Each kind of frozen file is put right its own way, so the caller gives both hints.
_HINTS = {"missing_hint": "restore it", "changed_hint": "restore its bytes"}


def test_a_file_whose_bytes_match_its_hash_is_read(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_bytes(b"id,PAQ1\n1,5\n")
    expected = hash_bytes(b"id,PAQ1\n1,5\n")
    assert read_checked(path, expected, what="raw file", **_HINTS) == b"id,PAQ1\n1,5\n"


def test_a_file_whose_bytes_changed_raises_naming_both_hashes(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_bytes(b"id,PAQ1\n1,4\n")
    expected = hash_bytes(b"id,PAQ1\n1,5\n")
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(path)))) as err:
        read_checked(path, expected, what="raw file", **_HINTS)
    assert str(err.value).startswith("raw file ")
    assert expected in str(err.value)
    assert hash_bytes(b"id,PAQ1\n1,4\n") in str(err.value)
    assert err.value.hint == "restore its bytes"


def test_a_missing_file_is_one_the_project_lacks_named_as_it_is_listed(tmp_path):
    path = tmp_path / "raw.csv"
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(path)))) as err:
        read_checked(path, hash_bytes(b"id,PAQ1\n1,5\n"), what="raw file", **_HINTS)
    assert str(err.value).startswith("raw file ")
    assert "manifest lists" in str(err.value)
    assert err.value.hint == "restore it"
