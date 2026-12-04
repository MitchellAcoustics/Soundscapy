"""Datasets in a project: ``add_dataset`` copies a survey in, ``open_dataset`` reads it back."""

from __future__ import annotations

import json
import re
import shutil
import tomllib
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soundscapy.datasets import isd
from soundscapy.errors import (
    DataIntegrityError,
    DataReferenceError,
    FileFormatError,
    MappingError,
    ProjectEntryExistsError,
    ProjectFormatError,
    RunExistsError,
    ScaleViolationError,
    SettingsError,
)
from soundscapy.provenance import hash_bytes, hash_file, hash_json
from soundscapy.survey import read as survey_read
from soundscapy.survey.mapping import SurveyMapping, read_mapping, write_mapping
from soundscapy.survey.read import ReadOptions, read_survey
from soundscapy.workspace import (
    _project,
    add_dataset,
    init_project,
    open_dataset,
    read_run,
    save_run,
    save_settings,
)
from soundscapy.workspace._records import DatasetEntry
from soundscapy.workspace._store import read_project
from tests._helpers import (
    COMPLETE,
    COMPLETE_B,
    LABELS,
    after_call,
    project_files,
    raw_mapping,
    write_csv,
)

ISD_DIR = Path(isd.__file__).parent.parent / "_data" / "datasets" / "isd"
SUBSET_CSV = ISD_DIR / "subset-v1.0.csv"
ISD_MAPPING = ISD_DIR / "isd_mapping.toml"

HEADER = "id,LocationID,note," + ",".join(LABELS)
ROWS = (f"r1,A,first,{COMPLETE}", f"r2,B,second,{COMPLETE_B}", f"r3,A,third,{COMPLETE}")
# r1's calm item is 7, outside the 1 to 5 scale.
VIOLATING = (f"r1,A,first,{COMPLETE[:-1]}7", f"r2,B,second,{COMPLETE_B}")


def _mapping() -> SurveyMapping:
    raw = raw_mapping({"response": "id", "location": "LocationID"})
    return SurveyMapping.model_validate({**raw, "carry": ["note"]})


@pytest.fixture
def root(tmp_path) -> Path:
    return init_project(tmp_path / "study")


@pytest.fixture
def small(tmp_path) -> Path:
    return write_csv(tmp_path, HEADER, *ROWS, name="small.csv")


def _status(survey) -> dict[str, list]:
    return {name: values.tolist() for name, values in survey.status.label_arrays().items()}


def _profile_id(provenance) -> str:
    return provenance["profile"]["id"]


# --- Adding and opening --------------------------------------------------------------------------


def test_add_dataset_returns_the_survey_and_stores_its_files(root):
    expected = read_survey(SUBSET_CSV, ISD_MAPPING)
    survey = add_dataset(root, "isd", SUBSET_CSV, ISD_MAPPING)
    assert survey.n() == expected.n() == 1552
    assert survey.response_id.tolist() == expected.response_id.tolist()
    assert _status(survey) == _status(expected)
    assert survey.source == expected.source
    folder = root / "datasets" / "isd"
    assert (folder / "raw" / "subset-v1.0.csv").read_bytes() == SUBSET_CSV.read_bytes()
    assert read_mapping(folder / "mapping.toml") == read_mapping(ISD_MAPPING)
    assert tomllib.loads((folder / "dataset.toml").read_text(encoding="utf-8")) == {
        "source": "subset-v1.0.csv",
        "raw_hash": hash_file(SUBSET_CSV),
        "read_options": {"format": "csv", "encoding": "utf-8-sig", "delimiter": ","},
        "n_rows": 1552,
        "context": {},
    }
    manifest = read_project(root)
    assert manifest.datasets == {"isd": DatasetEntry(raw_hash=hash_file(SUBSET_CSV), context={})}
    assert list(manifest.runs) == ["isd-status"]
    status = read_run(root, "isd-status").frame
    assert status["ssp_response_id"].tolist() == expected.response_id.tolist()
    assert status["ssp_included"].tolist() == expected.status.included.tolist()
    assert status["ssp_reasons"].tolist() == _status(expected)["ssp_reasons"]


def test_open_dataset_reads_back_the_survey_add_dataset_returned(root):
    added = add_dataset(root, "isd", SUBSET_CSV, ISD_MAPPING)
    # Names equal after case-folding are the same name.
    opened = open_dataset(root, "ISD")
    for key in ("input_hash", "mapping_hash", "settings_hash", "profile", "read"):
        assert opened.provenance[key] == added.provenance[key], key
    assert opened.source == added.source
    assert opened.response_id.tolist() == added.response_id.tolist()
    assert _status(opened) == _status(added)
    np.testing.assert_array_equal(opened.scores["attributes"], added.scores["attributes"])


def test_open_dataset_rereads_with_the_read_options_of_the_add(root, tmp_path):
    # A .txt suffix tells no format, so only the recorded options can read the copy again.
    source = tmp_path / "export.txt"
    lines = [HEADER.replace(",", ";"), *(row.replace(",", ";") for row in ROWS)]
    source.write_bytes(("\n".join(lines).replace("first", "café") + "\n").encode("cp1252"))
    options = {"format": "csv", "encoding": "cp1252", "delimiter": ";"}
    add_dataset(root, "small", source, _mapping(), read_options=options)
    opened = open_dataset(root, "small")
    assert opened.source.read_options == ReadOptions(**options)
    assert opened.response_id.tolist() == ["r1", "r2", "r3"]
    assert opened.data["note"].tolist() == ["café", "second", "third"]


def test_a_survey_from_a_project_carries_the_settings_file_it_was_read_under(root, small):
    added = add_dataset(root, "small", small, _mapping())
    save_settings(root / "settings.toml", extends="iso-12913-3-2019", overrides={})
    opened = open_dataset(root, "small")
    assert added.project_context is not None
    assert opened.project_context is not None
    assert added.project_context.settings == ("sal-2026@1", {})
    assert opened.project_context.settings == ("iso-12913-3-2019@1", {})
    assert _profile_id(added.provenance) == "sal-2026"
    assert _profile_id(opened.provenance) == "iso-12913-3-2019"


def test_the_import_section_of_settings_toml_applies_when_adding(root, tmp_path):
    source = write_csv(tmp_path, HEADER, *VIOLATING)
    overrides = {"import.on_scale_violation": "exclude"}
    save_settings(root / "settings.toml", extends="sal-2026", overrides=overrides)
    survey = add_dataset(root, "small", source, _mapping())
    assert survey.settings.on_scale_violation == "exclude"
    assert survey.provenance["overrides"] == overrides
    # The violating cell is made missing, so r1's attributes are incomplete too.
    assert _status(survey)["ssp_reasons"] == ["scale_violation;incomplete_attributes", ""]


def test_an_edited_mapping_takes_effect_on_reopen(root, small):
    added = add_dataset(root, "small", small, _mapping())
    path = root / "datasets" / "small" / "mapping.toml"
    edited = read_mapping(path).model_copy(update={"carry": ()})
    write_mapping(edited, path)
    opened = open_dataset(root, "small")
    assert added.mapping.carry == ("note",)
    assert opened.mapping.carry == ()
    assert opened.provenance["mapping_hash"] == hash_json(edited)
    assert opened.provenance["mapping_hash"] != added.provenance["mapping_hash"]


# --- Refused adds leave the project as it was ----------------------------------------------------


def test_a_mapping_that_fails_validation_writes_nothing(root, small, tmp_path):
    # No [groups] table: the mapping maps no attribute items.
    mapping = tmp_path / "mapping.toml"
    mapping.write_text(
        'schema = "soundscapy.mapping"\nschema_version = 1\n\n[ids]\nresponse = "id"\n',
        encoding="utf-8",
    )
    before = project_files(root)
    with pytest.raises(MappingError, match="groups"):
        add_dataset(root, "small", small, mapping)
    assert project_files(root) == before


def test_a_scale_violation_writes_nothing_and_its_hint_names_settings_toml(root, tmp_path):
    source = write_csv(tmp_path, HEADER, *VIOLATING)
    with pytest.raises(ScaleViolationError) as outside:
        read_survey(source, _mapping())
    before = project_files(root)
    with pytest.raises(ScaleViolationError) as err:
        add_dataset(root, "small", source, _mapping())
    assert str(err.value) == str(outside.value)
    hint = err.value.hint
    assert "settings.toml" in hint
    assert "[import]" in hint
    assert "on_scale_violation" in hint
    assert "every dataset in the project" in hint
    assert "pass on_scale_violation" not in hint
    assert project_files(root) == before


def test_a_scale_violation_on_open_names_settings_toml(root, tmp_path):
    source = write_csv(tmp_path, HEADER, *VIOLATING)
    overrides = {"import.on_scale_violation": "exclude"}
    save_settings(root / "settings.toml", extends="sal-2026", overrides=overrides)
    add_dataset(root, "small", source, _mapping())
    save_settings(root / "settings.toml", extends="sal-2026", overrides={})
    with pytest.raises(ScaleViolationError) as err:
        open_dataset(root, "small")
    assert "settings.toml" in err.value.hint
    assert "[import]" in err.value.hint


@pytest.mark.parametrize("again", ["small", "SMALL"])
def test_a_dataset_name_already_in_the_project_is_refused(root, small, again):
    add_dataset(root, "small", small, _mapping())
    before = project_files(root)
    with pytest.raises(ProjectEntryExistsError, match=re.escape("'small'")):
        add_dataset(root, again, small, _mapping())
    assert project_files(root) == before


def test_a_dataset_name_breaking_the_name_rule_is_refused(root, small):
    before = project_files(root)
    with pytest.raises(ProjectFormatError, match=re.escape("'my survey'")):
        add_dataset(root, "my survey", small, _mapping())
    assert project_files(root) == before


def test_a_dataset_name_leaving_no_room_for_its_status_run_is_refused(root, small):
    # The status run "<name>-status" must keep to the 64 characters of every name.
    before = project_files(root)
    with pytest.raises(ProjectFormatError, match=re.escape(f"dataset name {'a' * 58!r}")) as err:
        add_dataset(root, "a" * 58, small, _mapping())
    assert "at most 57" in str(err.value)
    assert "run name" not in str(err.value)
    assert project_files(root) == before
    add_dataset(root, "a" * 57, small, _mapping())
    assert list(read_project(root).runs) == ["a" * 57 + "-status"]


@pytest.mark.parametrize("file_name", ["survey 10:30.csv", "survey?.csv"])
def test_an_export_whose_file_name_windows_cannot_hold_is_refused(root, tmp_path, file_name):
    # Never written: the name is refused before the export is read.
    source = tmp_path / file_name
    before = project_files(root)
    with pytest.raises(FileFormatError, match=re.escape(repr(file_name))) as err:
        add_dataset(root, "survey", source, _mapping())
    assert "rename" in err.value.hint
    assert project_files(root) == before


@pytest.mark.parametrize("lost", ["sidecar", "folder"])
def test_a_lost_status_run_is_saved_again_as_its_hint_says(root, small, lost):
    added = add_dataset(root, "small", small, _mapping())
    folder = root / "runs" / "small-status"
    if lost == "folder":
        shutil.rmtree(folder)
    else:
        (folder / "status.json").unlink()
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(folder)))) as err:
        read_run(root, "small-status")
    # run() runs no operation that makes a status run, so the hint gives the survey to save.
    assert "save_run(..., overwrite=True)" in err.value.hint
    assert "open_dataset" in err.value.hint
    save_run(root, "small-status", open_dataset(root, "small"), overwrite=True)
    assert (
        read_run(root, "small-status").frame["ssp_reasons"].tolist()
        == (_status(added)["ssp_reasons"])
    )


def test_a_run_holding_the_status_run_name_is_not_replaced(root, small):
    save_run(root, "small-status", read_survey(small, _mapping()))
    before = project_files(root)
    with pytest.raises(RunExistsError, match=re.escape("'small-status'")):
        add_dataset(root, "small", small, _mapping())
    assert project_files(root) == before


def test_a_frame_source_is_refused(root):
    frame = pd.DataFrame({"id": ["r1"]})
    with pytest.raises(TypeError, match="path"):
        add_dataset(root, "small", frame, _mapping())  # ty: ignore[invalid-argument-type]  # deliberate: a frame is refused


def test_a_mapping_that_is_neither_a_mapping_nor_a_path_is_refused(root, small):
    with pytest.raises(TypeError, match="SurveyMapping or a path"):
        add_dataset(root, "small", small, {"ids": {"response": "id"}})  # ty: ignore[invalid-argument-type]  # deliberate: a dict is refused


def test_a_source_changed_while_being_added_is_refused(root, small, monkeypatch):
    read = _project._read_survey  # noqa: SLF001  # the read the change must follow

    def read_then_edit(*args, **kwargs):
        survey = read(*args, **kwargs)
        with small.open("ab") as handle:
            handle.write(b"\n")
        return survey

    monkeypatch.setattr(_project, "_read_survey", read_then_edit)
    before = project_files(root)
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(small)))):
        add_dataset(root, "small", small, _mapping())
    assert project_files(root) == before


# --- Opening checks ------------------------------------------------------------------------------


def test_open_dataset_of_an_unknown_name_lists_the_datasets(root, small):
    add_dataset(root, "small", small, _mapping())
    with pytest.raises(DataReferenceError, match=re.escape("['small']")):
        open_dataset(root, "other")


def test_a_dataset_record_that_is_not_one_is_refused(root, small):
    add_dataset(root, "small", small, _mapping())
    record = root / "datasets" / "small" / "dataset.toml"
    record.write_text('source = "small.csv"\n', encoding="utf-8")
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(record)))):
        open_dataset(root, "small")


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("", id="empty"),
        pytest.param(".", id="dot"),
        pytest.param("..", id="dot-dot"),
        pytest.param("/abs/small.csv", id="absolute"),
        pytest.param("../../small.csv", id="parent"),
        pytest.param("raw\\small.csv", id="backslash"),
        pytest.param("survey 10:30.csv", id="colon"),
        pytest.param('small".csv', id="quote"),
        pytest.param("tab\tsmall.csv", id="control"),
        pytest.param("small.csv ", id="trailing-space"),
        pytest.param("small.csv.", id="trailing-dot"),
        pytest.param("nul.csv", id="device"),
    ],
)
def test_a_record_whose_source_is_no_portable_file_name_is_refused(root, small, source):
    add_dataset(root, "small", small, _mapping())
    record = root / "datasets" / "small" / "dataset.toml"
    text = record.read_text(encoding="utf-8")
    # A JSON string of these characters is the same TOML basic string.
    edited = text.replace('source = "small.csv"', f"source = {json.dumps(source)}")
    record.write_text(edited, encoding="utf-8")
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(record)))) as err:
        open_dataset(root, "small")
    assert "source" in str(err.value)


def test_a_changed_raw_file_is_refused(root, small):
    add_dataset(root, "small", small, _mapping())
    raw = root / "datasets" / "small" / "raw" / "small.csv"
    # A blank line still reads, so only the hash check can catch it.
    with raw.open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(raw)))) as err:
        open_dataset(root, "small")
    assert hash_file(raw) in str(err.value)
    assert hash_file(small) in str(err.value)


def test_a_raw_file_edited_along_with_its_hash_in_dataset_toml_is_refused(root, small):
    add_dataset(root, "small", small, _mapping())
    raw = root / "datasets" / "small" / "raw" / "small.csv"
    record = root / "datasets" / "small" / "dataset.toml"
    listed = hash_file(raw)
    with raw.open("ab") as handle:
        handle.write(b"\n")
    edited = hash_file(raw)
    record.write_text(record.read_text(encoding="utf-8").replace(listed, edited), encoding="utf-8")
    # The raw file matches dataset.toml, but not the manifest, which only soundscapy writes.
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(record)))) as err:
        open_dataset(root, "small")
    assert listed in str(err.value)
    assert edited in str(err.value)


@pytest.mark.parametrize("file", ["raw/small.csv", "dataset.toml"])
def test_a_missing_file_the_manifest_lists_is_refused_naming_it(root, small, file):
    add_dataset(root, "small", small, _mapping())
    missing = root / "datasets" / "small" / file
    missing.unlink()
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(missing)))) as err:
        open_dataset(root, "small")
    assert "the project lacks a file its manifest lists" in str(err.value)


@pytest.mark.parametrize(
    ("damage", "error"),
    [("missing", ProjectFormatError), ("edited", DataIntegrityError)],
    ids=["missing", "edited"],
)
def test_a_damaged_raw_files_hint_gives_only_what_the_project_allows(root, small, damage, error):
    add_dataset(root, "small", small, _mapping())
    raw = root / "datasets" / "small" / "raw" / "small.csv"
    if damage == "missing":
        raw.unlink()
    else:
        with raw.open("ab") as handle:
            handle.write(b"\n")
    with pytest.raises(error, match=re.escape(repr(str(raw)))) as err:
        open_dataset(root, "small")
    assert "copy of the project" in err.value.hint
    assert "another name" in err.value.hint
    # Adding the dataset again under its name is refused, so the hint does not offer it;
    # adding the export under another name, which it offers, works.
    with pytest.raises(ProjectEntryExistsError):
        add_dataset(root, "small", small, _mapping())
    add_dataset(root, "again", small, _mapping())
    assert open_dataset(root, "again").n() == 3


def test_an_export_named_in_decomposed_unicode_is_kept_under_the_composed_name(root, tmp_path):
    # The file name "Ano.csv" with a tilde on the n, decomposed (NFD) as macOS can name a
    # file; git stores the composed form (NFC), which a Linux or Windows clone then holds.
    decomposed = "An\u0303o.csv"
    composed = unicodedata.normalize("NFC", decomposed)
    assert composed == "A\u00f1o.csv"
    export = write_csv(tmp_path, HEADER, *ROWS, name=decomposed)
    added = add_dataset(root, "small", export, _mapping())
    record = tomllib.loads((root / "datasets/small/dataset.toml").read_text(encoding="utf-8"))
    assert record["source"] == composed
    # Compared as the names the folder lists: macOS file systems may treat both forms as one
    # file, so a lookup by either name would find it.
    assert [path.name for path in (root / "datasets/small/raw").iterdir()] == [composed]
    opened = open_dataset(root, "small")
    assert opened.source.name == added.source.name == composed
    assert opened.response_id.tolist() == ["r1", "r2", "r3"]


def test_a_raw_file_changed_while_it_is_read_is_refused(root, small, monkeypatch):
    add_dataset(root, "small", small, _mapping())
    raw = root / "datasets" / "small" / "raw" / "small.csv"
    listed = hash_file(raw)

    def edit() -> None:
        with raw.open("ab") as handle:
            handle.write(b"\n")

    # The file is edited once the parse has read it.
    after_call(monkeypatch, survey_read, "read_text_table", edit)
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(raw)))) as err:
        open_dataset(root, "small")
    assert listed in str(err.value)
    assert hash_file(raw) in str(err.value)


@pytest.mark.parametrize("restored", [False, True], ids=["rewritten", "rewritten-then-restored"])
def test_an_export_rewritten_while_it_is_parsed_is_refused(root, small, monkeypatch, restored):
    exported = small.read_bytes()
    rewritten = exported + f"r4,B,fourth,{COMPLETE_B}\n".encode()
    # Another program finishes writing the export while the first version is parsed; when
    # ``restored``, it writes the first version back once the read is done.
    after_call(monkeypatch, survey_read, "read_text_table", lambda: small.write_bytes(rewritten))
    if restored:
        after_call(monkeypatch, _project, "_read_survey", lambda: small.write_bytes(exported))
    before = project_files(root)
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(small)))) as err:
        add_dataset(root, "small", small, _mapping())
    assert hash_bytes(exported) in str(err.value)  # the hash it was read with, before parsing
    assert "no other program is writing to it" in err.value.hint
    assert project_files(root) == before


# --- Hand-edited files that cannot be read --------------------------------------------------------


def _delete(path: Path) -> None:
    path.unlink()


def _write_latin1(path: Path) -> None:
    # A text editor saving as Latin-1: é is the single byte 0xE9, which is not UTF-8.
    path.write_bytes(path.read_bytes() + b"# caf\xe9\n")


@pytest.mark.parametrize(
    ("file", "error"),
    [("mapping.toml", MappingError), ("settings.toml", SettingsError)],
)
@pytest.mark.parametrize("damage", [_delete, _write_latin1], ids=["deleted", "not-utf8"])
def test_an_editable_file_that_cannot_be_read_is_named_on_open(root, small, file, error, damage):
    add_dataset(root, "small", small, _mapping())
    path = root / file if file == "settings.toml" else root / "datasets" / "small" / file
    damage(path)
    with pytest.raises(error, match=re.escape(repr(str(path)))) as err:
        open_dataset(root, "small")
    assert err.value.hint


def test_add_dataset_with_a_missing_mapping_file_writes_nothing(root, small, tmp_path):
    before = project_files(root)
    missing = tmp_path / "mapping.toml"
    with pytest.raises(MappingError, match=re.escape(repr(str(missing)))):
        add_dataset(root, "small", small, missing)
    assert project_files(root) == before
