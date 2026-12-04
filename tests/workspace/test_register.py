"""Registered instruments: ``register_angle_set`` and ``register_circumplex``, and their use."""

from __future__ import annotations

import copy
import os
import pickle
import re
import warnings
from typing import TYPE_CHECKING

import pytest

from soundscapy import _data
from soundscapy._model import COL_ANGLE_SET, COL_INCLUDED
from soundscapy.errors import (
    DataIntegrityError,
    DataReferenceError,
    MediumConfidenceLanguageWarning,
    ProjectEntryExistsError,
    ProjectFormatError,
    SettingsError,
)
from soundscapy.instrument import angle_set, circumplex, read_circumplex
from soundscapy.projection.project import project
from soundscapy.provenance import hash_file
from soundscapy.workspace import (
    _project,
    add_dataset,
    add_table,
    init_project,
    open_dataset,
    register_angle_set,
    register_circumplex,
)
from soundscapy.workspace._records import RegisteredFile
from soundscapy.workspace._store import read_project
from tests._helpers import (
    INDOOR,
    SYNTHETIC_TIERS,
    medium_warning,
    one_revision_on,
    project_files,
    write_csv,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

INDOOR_FILE = INDOOR / "circumplex.toml"
SYNTHETIC_FILE = SYNTHETIC_TIERS / "1.toml"
SYNTHETIC_LABEL = "synthetic-tiers@1"
# The two complete English responses behind the projection hand values.
HAND_VALUES = INDOOR.parents[1] / "projection" / "fixtures"

ANGLE_SET = pytest.param(register_angle_set, SYNTHETIC_FILE, id="angle-set")
CIRCUMPLEX = pytest.param(register_circumplex, INDOOR_FILE, id="circumplex")


@pytest.fixture
def root(tmp_path) -> Path:
    return init_project(tmp_path / "study")


def _relabelled(source: Path, folder: Path, name: str, version: str) -> Path:
    """A copy of ``source`` that declares another name and version, and is otherwise equal."""
    text = source.read_bytes().decode("utf-8")
    text, named = re.subn(r'^name = ".*"$', f'name = "{name}"', text, count=1, flags=re.MULTILINE)
    text, versioned = re.subn(
        r'^version = ".*"$', f'version = "{version}"', text, count=1, flags=re.MULTILINE
    )
    assert named == versioned == 1
    path = folder / f"relabelled-{source.name}"
    path.write_bytes(text.encode("utf-8"))
    return path


def _edited(source: Path, folder: Path) -> Path:
    """A copy of ``source`` with a comment added: the same label, other bytes."""
    path = folder / f"edited-{source.name}"
    path.write_bytes(source.read_bytes() + b"# edited\n")
    return path


def _add_tiers(root: Path) -> None:
    add_dataset(root, "tiers", SYNTHETIC_TIERS / "survey.csv", SYNTHETIC_TIERS / "mapping.toml")


def _add_indoor(root: Path):
    return add_dataset(root, "indoor", INDOOR / "survey.csv", INDOOR / "mapping.toml")


def _project_tiers(survey):
    """Project the synthetic survey with its set.

    qad and qae are uncovered and qac is Low, so they are excluded; the one Medium language,
    qab, warns once.
    """
    return project(
        survey, angles=SYNTHETIC_LABEL, on_uncovered="exclude", on_low_confidence="exclude"
    )


def _angle_set_refs(coords) -> list:
    refs = coords.provenance["data_refs"]
    assert isinstance(refs, list)
    return [ref for ref in refs if ref["kind"] == "angle_set"]


# --- Registering -----------------------------------------------------------------------------


def test_a_registered_circumplex_is_used_by_add_dataset_and_open_dataset(root):
    register_circumplex(root, INDOOR_FILE)
    stored = root / "circumplexes" / "indoor-test" / "1.toml"
    assert stored.read_bytes() == INDOOR_FILE.read_bytes()
    assert read_project(root).circumplexes == (
        RegisteredFile(name="indoor-test", version="1", hash=hash_file(INDOOR_FILE)),
    )
    indoor = read_circumplex(INDOOR_FILE)
    survey = _add_indoor(root)
    assert survey.circumplex == indoor
    assert survey.provenance["data_refs"][0] == {
        "kind": "circumplex",
        "name": "indoor-test",
        "version": "1",
        "hash": hash_file(INDOOR_FILE),
    }
    assert open_dataset(root, "indoor").circumplex == indoor


def test_a_registered_angle_set_is_recorded_with_its_file_hash(root):
    register_angle_set(root, SYNTHETIC_FILE)
    stored = root / "angle_sets" / "synthetic-tiers" / "1.toml"
    assert stored.read_bytes() == SYNTHETIC_FILE.read_bytes()
    assert read_project(root).angle_sets == (
        RegisteredFile(name="synthetic-tiers", version="1", hash=hash_file(SYNTHETIC_FILE)),
    )


@pytest.mark.parametrize(
    "duplicate",
    [
        lambda survey: survey,
        lambda survey: pickle.loads(pickle.dumps(survey)),  # noqa: S301  # bytes made by this test
        copy.deepcopy,
    ],
    ids=["as-opened", "pickle", "deepcopy"],
)
def test_a_registered_angle_set_projects_and_is_recorded_by_its_file_hash(root, duplicate):
    # A survey handed to a worker process arrives pickled, and still finds the project's set.
    register_angle_set(root, SYNTHETIC_FILE)
    _add_tiers(root)
    survey = duplicate(open_dataset(root, "tiers"))
    with medium_warning():
        coords = _project_tiers(survey)
    assert _angle_set_refs(coords) == [
        {
            "kind": "angle_set",
            "name": "synthetic-tiers",
            "version": "1",
            "hash": hash_file(SYNTHETIC_FILE),
        }
    ]


def test_a_survey_opened_through_a_relative_path_finds_its_set_from_another_folder(
    root, tmp_path, monkeypatch
):
    register_angle_set(root, SYNTHETIC_FILE)
    _add_tiers(root)
    monkeypatch.chdir(root.parent)
    survey = open_dataset(root.name, "tiers")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with medium_warning():
        coords = _project_tiers(survey)
    assert [ref["hash"] for ref in _angle_set_refs(coords)] == [hash_file(SYNTHETIC_FILE)]


def test_a_set_the_project_does_not_register_is_looked_up_among_the_shipped(root):
    register_angle_set(root, SYNTHETIC_FILE)
    add_dataset(root, "hand", HAND_VALUES / "hand_values.csv", HAND_VALUES / "mapping.toml")
    coords = project(open_dataset(root, "hand"), angles="satp@1.5")
    assert _angle_set_refs(coords) == [
        {
            "kind": "angle_set",
            "name": "satp",
            "version": "1.5",
            "hash": _data.pin("angle_sets/satp/1.5.toml"),
        }
    ]


def test_a_registered_angle_set_may_name_a_registered_circumplex(root, tmp_path):
    path = tmp_path / "indoor-angles.toml"
    path.write_bytes(
        b'schema = "soundscapy.angle_set"\n'
        b"schema_version = 1\n"
        b'name = "indoor-angles"\n'
        b'version = "1"\n'
        b'circumplex = "indoor-test"\n'
        b'circumplex_version = "1"\n'
        b"\n"
        b"[languages.eng]\n"
        b'tier = "high"\n'
        b"angles_deg = [0.0, 55.0, 125.0, 180.0, 235.0, 305.0]\n"
    )
    register_circumplex(root, INDOOR_FILE)
    register_angle_set(root, path)
    _add_indoor(root)
    coords = project(open_dataset(root, "indoor"), angles="indoor-angles@1")
    included = coords.labels[COL_INCLUDED]
    # r12 misses an attribute, so it is excluded and given no set.
    assert coords.labels[COL_ANGLE_SET][included].tolist() == ["indoor-angles@1"] * 11


@pytest.mark.parametrize(("register", "source"), [ANGLE_SET, CIRCUMPLEX])
def test_registering_the_same_bytes_again_changes_nothing(root, register, source):
    register(root, source)
    revision = read_project(root).revision
    before = project_files(root)
    register(root, source)
    assert project_files(root) == before
    assert read_project(root).revision == revision  # no change was committed


def _stored(register) -> str:
    """Where the project keeps the file each kind's test source registers."""
    if register is register_circumplex:
        return "circumplexes/indoor-test/1.toml"
    return "angle_sets/synthetic-tiers/1.toml"


def _used(root: Path, register) -> Callable[[], object]:
    """Add the dataset that uses ``register``'s file; return the call that looks it up.

    The circumplex is looked up as the dataset is opened, the angle set as the synthetic
    survey is projected with it. That projection warns about its Medium language, qab, which
    is not what these tests check, so the call silences it.
    """
    if register is register_circumplex:
        _add_indoor(root)
        return lambda: open_dataset(root, "indoor")
    _add_tiers(root)

    def project_tiers() -> object:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MediumConfidenceLanguageWarning)
            return _project_tiers(open_dataset(root, "tiers"))

    return project_tiers


@pytest.mark.parametrize(("register", "source"), [ANGLE_SET, CIRCUMPLEX])
def test_a_missing_registered_file_is_restored_by_registering_the_same_file_again(
    root, register, source
):
    register(root, source)
    look_up = _used(root, register)
    stored = root / _stored(register)
    stored.unlink()
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(stored)))) as err:
        look_up()
    assert "copy of the project" in err.value.hint
    assert f"register the same file again with {register.__name__}" in err.value.hint
    manifest = read_project(root)
    register(root, source)
    assert stored.read_bytes() == source.read_bytes()
    # Written again in one change, which lists what the project listed, one revision on.
    assert read_project(root) == one_revision_on(manifest)
    look_up()


@pytest.mark.parametrize(("register", "source"), [ANGLE_SET, CIRCUMPLEX])
def test_registering_the_same_file_again_over_an_edited_copy_is_refused_moving_nothing(
    root, monkeypatch, register, source
):
    register(root, source)
    look_up = _used(root, register)
    stored = root / _stored(register)
    with stored.open("ab") as handle:
        handle.write(b"# edited\n")
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(stored)))) as looked_up:
        look_up()
    before = project_files(root)
    moved: list[str] = []
    replace = os.replace

    def recording(src, dst):
        moved.append(os.fspath(src))
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", recording)
        with pytest.raises(DataIntegrityError, match=re.escape(repr(str(stored)))) as err:
            register(root, source)
    # Replacing the copy would first move it aside, where a lookup, which reads a registered
    # file without checking for a change, would meet it missing and report an edit. So
    # nothing moves, and nothing is written.
    assert moved == []
    assert project_files(root) == before
    assert not (root / ".staging").exists()
    assert hash_file(source) in str(err.value)
    assert hash_file(stored) in str(err.value)
    # The hint is the lookup's: what puts the copy right, which registering it again does not.
    assert err.value.hint == looked_up.value.hint
    assert "copy of the project" in err.value.hint
    assert f"new version and register it with {register.__name__}" in err.value.hint
    assert "same file again" not in err.value.hint


@pytest.mark.parametrize(("register", "source"), [ANGLE_SET, CIRCUMPLEX])
def test_other_bytes_under_a_registered_label_are_refused_naming_both_hashes(
    root, tmp_path, register, source
):
    register(root, source)
    edited = _edited(source, tmp_path)
    before = project_files(root)
    with pytest.raises(ProjectEntryExistsError, match=re.escape("@1'")) as err:
        register(root, edited)
    assert hash_file(source) in str(err.value)
    assert hash_file(edited) in str(err.value)
    assert project_files(root) == before


def test_a_label_equal_to_a_registered_one_after_case_folding_is_refused(root, tmp_path):
    # macOS and Windows would keep both in one folder, angle_sets/synthetic-tiers.
    register_angle_set(root, SYNTHETIC_FILE)
    path = _relabelled(SYNTHETIC_FILE, tmp_path, "Synthetic-Tiers", "1")
    before = project_files(root)
    with pytest.raises(ProjectEntryExistsError, match=re.escape(f"'{SYNTHETIC_LABEL}'")):
        register_angle_set(root, path)
    assert project_files(root) == before


def test_a_version_equal_to_a_registered_one_after_case_folding_is_refused(root, tmp_path):
    # Same name spelling, versions differing only in case: on macOS and Windows both would
    # be the one file angle_sets/synthetic-tiers/1a.toml, the second overwriting the first.
    (first_folder := tmp_path / "first").mkdir()
    (second_folder := tmp_path / "second").mkdir()
    first = _relabelled(SYNTHETIC_FILE, first_folder, "synthetic-tiers", "1a")
    register_angle_set(root, first)
    second = _relabelled(SYNTHETIC_FILE, second_folder, "synthetic-tiers", "1A")
    before = project_files(root)
    with pytest.raises(ProjectEntryExistsError, match=re.escape("'synthetic-tiers@1a'")) as err:
        register_angle_set(root, second)
    assert hash_file(first) in str(err.value)
    assert hash_file(second) in str(err.value)
    assert project_files(root) == before


def test_a_name_registered_in_another_spelling_is_refused_in_a_new_version(root, tmp_path):
    # Both versions would share the folder angle_sets/synthetic-tiers on macOS and Windows.
    register_angle_set(root, SYNTHETIC_FILE)
    path = _relabelled(SYNTHETIC_FILE, tmp_path, "Synthetic-Tiers", "2")
    before = project_files(root)
    with pytest.raises(ProjectEntryExistsError, match=re.escape("'Synthetic-Tiers'")) as err:
        register_angle_set(root, path)
    assert "'synthetic-tiers'" in str(err.value)
    assert "'synthetic-tiers'" in err.value.hint
    assert project_files(root) == before


def test_a_registered_name_in_its_registered_spelling_takes_a_new_version(root, tmp_path):
    register_angle_set(root, SYNTHETIC_FILE)
    path = _relabelled(SYNTHETIC_FILE, tmp_path, "synthetic-tiers", "2")
    register_angle_set(root, path)
    assert (root / "angle_sets" / "synthetic-tiers" / "2.toml").read_bytes() == path.read_bytes()
    assert read_project(root).angle_sets == (
        RegisteredFile(name="synthetic-tiers", version="1", hash=hash_file(SYNTHETIC_FILE)),
        RegisteredFile(name="synthetic-tiers", version="2", hash=hash_file(path)),
    )


@pytest.mark.parametrize(
    ("register", "source", "name", "version"),
    [
        pytest.param(register_angle_set, SYNTHETIC_FILE, "satp", "1.5", id="angle-set-label"),
        pytest.param(
            register_angle_set, SYNTHETIC_FILE, "satp", "1.6", id="angle-set-other-version"
        ),
        pytest.param(register_angle_set, SYNTHETIC_FILE, "SATP", "1.5", id="angle-set-other-case"),
        pytest.param(
            register_angle_set,
            SYNTHETIC_FILE,
            "iso-12913-outdoor",
            "1",
            id="circumplex-name-as-angle-set",
        ),
        pytest.param(
            register_circumplex,
            INDOOR_FILE,
            "iso-12913-outdoor",
            "2",
            id="circumplex-other-version",
        ),
        pytest.param(
            register_circumplex, INDOOR_FILE, "aletta-2024", "1", id="angle-set-name-as-circumplex"
        ),
    ],
)
def test_a_name_soundscapy_ships_is_refused_in_any_version(
    root, tmp_path, register, source, name, version
):
    path = _relabelled(source, tmp_path, name, version)
    before = project_files(root)
    with pytest.raises(ProjectEntryExistsError, match=re.escape(f"'{name}@{version}'")):
        register(root, path)
    assert project_files(root) == before


@pytest.mark.parametrize(
    ("register", "source", "name", "version", "refused"),
    [
        pytest.param(register_angle_set, SYNTHETIC_FILE, "my set", "1", "my set", id="name"),
        pytest.param(register_circumplex, INDOOR_FILE, "indoor-test", "../2", "../2", id="version"),
    ],
)
def test_a_name_or_version_breaking_the_name_rule_is_refused(
    root, tmp_path, register, source, name, version, refused
):
    path = _relabelled(source, tmp_path, name, version)
    before = project_files(root)
    with pytest.raises(ProjectFormatError, match=re.escape(repr(refused))):
        register(root, path)
    assert project_files(root) == before


@pytest.mark.parametrize(
    ("register", "source", "valid", "invalid"),
    [
        pytest.param(register_angle_set, SYNTHETIC_FILE, b"46.0", b"460.0", id="angle-set"),
        pytest.param(
            register_circumplex, INDOOR_FILE, b"angle_deg = 60.0", b"angle_deg = 400.0", id="circ"
        ),
    ],
)
def test_a_file_that_fails_validation_is_refused(root, tmp_path, register, source, valid, invalid):
    path = tmp_path / "invalid.toml"
    data = source.read_bytes()
    assert data.count(valid) == 1
    path.write_bytes(data.replace(valid, invalid))
    before = project_files(root)
    with pytest.raises(SettingsError, match=re.escape(repr(str(path)))):
        register(root, path)
    assert project_files(root) == before


@pytest.mark.parametrize(
    ("reader", "register", "source"),
    [
        pytest.param("read_angle_set", register_angle_set, SYNTHETIC_FILE, id="angle-set"),
        pytest.param("read_circumplex", register_circumplex, INDOOR_FILE, id="circumplex"),
    ],
)
def test_a_file_changed_while_being_registered_is_refused(
    root, tmp_path, monkeypatch, reader, register, source
):
    path = tmp_path / source.name
    path.write_bytes(source.read_bytes())
    checked = hash_file(path)
    read = getattr(_project, reader)  # the read the change must follow

    def read_then_edit(*args, **kwargs):
        found = read(*args, **kwargs)
        with path.open("ab") as handle:
            handle.write(b"# edited\n")
        return found

    monkeypatch.setattr(_project, reader, read_then_edit)
    before = project_files(root)
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(path)))) as err:
        register(root, path)
    assert checked in str(err.value)
    assert hash_file(path) in str(err.value)
    assert project_files(root) == before


def test_add_table_reads_the_mapping_with_the_registered_circumplex(root, tmp_path):
    register_circumplex(root, INDOOR_FILE)
    # The indoor survey and mapping, with a location column added: every response is at A.
    header, *rows = (INDOOR / "survey.csv").read_text("utf-8").splitlines()
    survey = write_csv(tmp_path, f"site,{header}", *(f"A,{row}" for row in rows), name="sited.csv")
    text = (INDOOR / "mapping.toml").read_text("utf-8")
    assert text.count('response = "ID"\n') == 1
    mapping = tmp_path / "sited-mapping.toml"
    mapping.write_bytes(
        text.replace('response = "ID"\n', 'response = "ID"\nlocation = "site"\n').encode("utf-8")
    )
    add_dataset(root, "indoor", survey, mapping)
    table = tmp_path / "sites.csv"
    table.write_bytes(b"site,room\nA,library\n")
    add_table(root, "indoor", "location", table)
    assert read_project(root).datasets["indoor"].context == {"location": hash_file(table)}


def test_registering_never_changes_what_the_shipped_loaders_return(root):
    register_circumplex(root, INDOOR_FILE)
    register_angle_set(root, SYNTHETIC_FILE)
    _add_indoor(root)
    with pytest.raises(DataReferenceError, match="indoor-test"):
        circumplex("indoor-test", "1")
    with pytest.raises(DataReferenceError, match="synthetic-tiers"):
        angle_set("synthetic-tiers", "1")


# --- Looking up ------------------------------------------------------------------------------


def test_an_edited_registered_circumplex_stops_open_dataset(root):
    register_circumplex(root, INDOOR_FILE)
    _add_indoor(root)
    stored = root / "circumplexes" / "indoor-test" / "1.toml"
    with stored.open("ab") as handle:
        handle.write(b"# edited\n")
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(stored)))) as err:
        open_dataset(root, "indoor")
    assert hash_file(INDOOR_FILE) in str(err.value)
    assert hash_file(stored) in str(err.value)
    assert "restore" in err.value.hint
    assert "new version" in err.value.hint
    assert "register_circumplex" in err.value.hint


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda root, _folder: open_dataset(root, "indoor"), id="open_dataset"),
        pytest.param(
            lambda root, _folder: add_dataset(
                root, "again", INDOOR / "survey.csv", INDOOR / "mapping.toml"
            ),
            id="add_dataset",
        ),
        pytest.param(
            lambda root, folder: add_table(
                root,
                "indoor",
                "location",
                write_csv(folder, "site,room", "A,library", name="sites.csv"),
            ),
            id="add_table",
        ),
    ],
)
def test_a_missing_registered_circumplex_the_mapping_names_is_reported_naming_it(
    root, tmp_path, call
):
    register_circumplex(root, INDOOR_FILE)
    _add_indoor(root)
    stored = root / "circumplexes" / "indoor-test" / "1.toml"
    stored.unlink()
    before = project_files(root)
    # Not a mapping error: the mapping is valid, and the project lacks a file it lists.
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(stored)))) as err:
        call(root, tmp_path)
    assert "manifest lists" in str(err.value)
    assert project_files(root) == before


def test_an_edited_angle_set_is_checked_only_when_a_projection_names_it(root):
    register_angle_set(root, SYNTHETIC_FILE)
    _add_tiers(root)
    stored = root / "angle_sets" / "synthetic-tiers" / "1.toml"
    with stored.open("ab") as handle:
        handle.write(b"# edited\n")
    survey = open_dataset(root, "tiers")
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(stored)))) as err:
        _project_tiers(survey)
    assert hash_file(SYNTHETIC_FILE) in str(err.value)
    assert hash_file(stored) in str(err.value)
    assert "register_angle_set" in err.value.hint


def test_a_registered_circumplex_that_soundscapy_now_ships_is_refused_at_lookup(root, monkeypatch):
    register_circumplex(root, INDOOR_FILE)
    _add_indoor(root)
    # A later soundscapy release ships the label the project registered.
    pins = {**_data.PINS, "circumplexes/indoor-test/1.toml": hash_file(INDOOR_FILE)}
    monkeypatch.setattr(_data, "PINS", pins)
    with pytest.raises(ProjectEntryExistsError, match=re.escape("'indoor-test@1'")):
        open_dataset(root, "indoor")


def test_a_registered_angle_set_that_soundscapy_now_ships_is_refused_at_lookup(root, monkeypatch):
    register_angle_set(root, SYNTHETIC_FILE)
    _add_tiers(root)
    survey = open_dataset(root, "tiers")
    pins = {**_data.PINS, "angle_sets/synthetic-tiers/1.toml": hash_file(SYNTHETIC_FILE)}
    monkeypatch.setattr(_data, "PINS", pins)
    with pytest.raises(ProjectEntryExistsError, match=re.escape(f"'{SYNTHETIC_LABEL}'")):
        _project_tiers(survey)
