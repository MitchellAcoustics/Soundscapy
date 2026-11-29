"""Context tables in a project: ``add_table`` stores one, ``context_table`` hands it back."""

from __future__ import annotations

import re
import tomllib
from typing import TYPE_CHECKING

import pytest

from soundscapy.errors import (
    DataIntegrityError,
    DataReferenceError,
    EncodingError,
    FileFormatError,
    MappingError,
    ProjectEntryExistsError,
)
from soundscapy.provenance import hash_file
from soundscapy.survey import context
from soundscapy.survey.context import join_context
from soundscapy.survey.mapping import SurveyMapping
from soundscapy.workspace import (
    add_dataset,
    add_table,
    context_table,
    init_project,
    open_dataset,
)
from soundscapy.workspace._store import read_project
from tests._helpers import COMPLETE, COMPLETE_B, LABELS, project_files, raw_mapping, write_csv

if TYPE_CHECKING:
    from pathlib import Path

HEADER = "id,LocationID," + ",".join(LABELS)
ROWS = (f"r1,A,{COMPLETE}", f"r2,B,{COMPLETE_B}", f"r3,A,{COMPLETE}")
LOCATIONS = "LocationID,city\nA,Venice\nB,London\n"


@pytest.fixture
def root(tmp_path) -> Path:
    """A project holding the dataset ``small``, whose mapping names a location column only."""
    project = init_project(tmp_path / "study")
    source = write_csv(tmp_path, HEADER, *ROWS, name="small.csv")
    mapping = SurveyMapping.model_validate(
        raw_mapping({"response": "id", "location": "LocationID"})
    )
    add_dataset(project, "small", source, mapping)
    return project


def _table(tmp_path: Path, text: str = LOCATIONS, *, name: str = "sites.csv") -> Path:
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return path


def _cities(root: Path) -> list[str]:
    table = context_table(root, "small", "location")
    return join_context(open_dataset(root, "small"), table, "location").frame["city"].tolist()


def test_add_table_stores_the_table_and_records_its_hash(root, tmp_path):
    source = _table(tmp_path)
    add_table(root, "small", "location", source)
    path = context_table(root, "small", "location")
    assert path == root / "datasets" / "small" / "context" / "location.csv"
    assert path.read_bytes() == source.read_bytes()
    record = tomllib.loads((root / "datasets" / "small" / "dataset.toml").read_text("utf-8"))
    assert record["context"] == {"location": {"suffix": ".csv", "hash": hash_file(source)}}
    assert read_project(root).datasets["small"].context == {"location": hash_file(source)}


def test_the_stored_table_joins_onto_the_reopened_survey(root, tmp_path):
    add_table(root, "small", "location", _table(tmp_path))
    assert _cities(root) == ["Venice", "London", "Venice"]


def test_a_changed_table_is_refused(root, tmp_path):
    source = _table(tmp_path)
    add_table(root, "small", "location", source)
    stored = root / "datasets" / "small" / "context" / "location.csv"
    stored.write_bytes(stored.read_bytes().replace(b"Venice", b"Verona"))
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(stored)))) as err:
        context_table(root, "small", "location")
    assert hash_file(stored) in str(err.value)
    assert hash_file(source) in str(err.value)


@pytest.mark.parametrize("name", ["sites.txt", "sites.xlsx"])
def test_a_table_that_is_neither_csv_nor_tsv_is_refused(root, tmp_path, name):
    before = project_files(root)
    with pytest.raises(FileFormatError, match=re.escape(repr(name))):
        add_table(root, "small", "location", _table(tmp_path, name=name))
    assert project_files(root) == before


def test_a_table_that_is_not_utf8_is_refused_with_a_hint_to_resave_it(root, tmp_path):
    source = tmp_path / "sites.csv"
    source.write_bytes("LocationID,city\nA,Zürich\n".encode("cp1252"))
    before = project_files(root)
    with pytest.raises(EncodingError, match=re.escape(repr(str(source)))) as err:
        add_table(root, "small", "location", source)
    assert "re-save" in err.value.hint
    assert "UTF-8" in err.value.hint
    assert project_files(root) == before


def test_a_level_already_present_is_refused_unless_overwrite(root, tmp_path):
    add_table(root, "small", "location", _table(tmp_path))
    again = _table(tmp_path, "LocationID,city\nA,Rome\nB,Paris\n", name="again.csv")
    before = project_files(root)
    with pytest.raises(ProjectEntryExistsError, match=re.escape("'location'")):
        add_table(root, "small", "location", again)
    assert project_files(root) == before


def test_overwrite_replaces_the_table_leaving_one_file_for_the_level(root, tmp_path):
    add_table(root, "small", "location", _table(tmp_path))
    tsv = _table(tmp_path, "LocationID\tcity\nA\tRome\nB\tParis\n", name="sites.tsv")
    add_table(root, "small", "location", tsv, overwrite=True)
    folder = root / "datasets" / "small" / "context"
    assert [path.name for path in folder.iterdir()] == ["location.tsv"]
    assert context_table(root, "small", "location") == folder / "location.tsv"
    assert read_project(root).datasets["small"].context == {"location": hash_file(tsv)}
    assert _cities(root) == ["Rome", "Paris", "Rome"]


def test_a_table_without_the_key_column_is_refused(root, tmp_path):
    source = _table(tmp_path, "Site,city\nA,Venice\n")
    before = project_files(root)
    with pytest.raises(MappingError, match=re.escape("'LocationID'")):
        add_table(root, "small", "location", source)
    assert project_files(root) == before


def test_a_level_the_mapping_names_no_column_for_is_refused(root, tmp_path):
    source = _table(tmp_path, "SessionID,weather\nS1,dry\n")
    before = project_files(root)
    with pytest.raises(MappingError, match="no session id column"):
        add_table(root, "small", "session", source)
    assert project_files(root) == before


def test_an_unknown_dataset_lists_the_datasets(root, tmp_path):
    with pytest.raises(DataReferenceError, match=re.escape("['small']")):
        add_table(root, "other", "location", _table(tmp_path))
    with pytest.raises(DataReferenceError, match=re.escape("['small']")):
        context_table(root, "other", "location")


def test_context_table_of_a_level_not_added_lists_the_levels(root, tmp_path):
    add_table(root, "small", "location", _table(tmp_path))
    with pytest.raises(DataReferenceError, match=re.escape("['location']")):
        context_table(root, "small", "session")


@pytest.mark.parametrize("settings", ["missing", "typo"])
def test_add_table_does_not_read_settings_toml(root, tmp_path, settings):
    path = root / "settings.toml"
    if settings == "missing":
        path.unlink()
    else:
        path.write_text('extends = "sal-2026@1\n', encoding="utf-8")
    source = _table(tmp_path)
    add_table(root, "small", "location", source)
    stored = context_table(root, "small", "location")
    assert stored.read_bytes() == source.read_bytes()


def test_a_table_changed_while_being_added_is_refused(root, tmp_path, monkeypatch):
    source = _table(tmp_path)
    checked = hash_file(source)
    read = context.read_text_table  # the read the change must follow

    def read_then_edit(*args, **kwargs):
        table = read(*args, **kwargs)
        with source.open("ab") as handle:
            handle.write(b"C,Paris\n")
        return table

    monkeypatch.setattr(context, "read_text_table", read_then_edit)
    before = project_files(root)
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(source)))) as err:
        add_table(root, "small", "location", source)
    assert checked in str(err.value)
    assert hash_file(source) in str(err.value)
    assert "no other program is writing to it" in err.value.hint
    assert project_files(root) == before


def test_a_table_edited_along_with_its_hash_in_dataset_toml_is_refused(root, tmp_path):
    add_table(root, "small", "location", _table(tmp_path))
    stored = root / "datasets" / "small" / "context" / "location.csv"
    record = root / "datasets" / "small" / "dataset.toml"
    listed = hash_file(stored)
    stored.write_bytes(stored.read_bytes().replace(b"Venice", b"Verona"))
    edited = hash_file(stored)
    record.write_text(record.read_text(encoding="utf-8").replace(listed, edited), encoding="utf-8")
    again = _table(tmp_path, "LocationID,city\nA,Rome\nB,Paris\n", name="again.csv")
    before = project_files(root)
    # The table matches dataset.toml, but not the manifest, which only soundscapy writes; a
    # change refuses to build on such a record too.
    for call in (
        lambda: context_table(root, "small", "location"),
        lambda: add_table(root, "small", "location", again, overwrite=True),
    ):
        with pytest.raises(DataIntegrityError, match=re.escape(repr(str(record)))) as err:
            call()
        assert listed in str(err.value)
        assert edited in str(err.value)
    assert project_files(root) == before
