"""``export``: any result to CSV, Excel, or parquet with its JSON sidecar, by the target suffix."""

from __future__ import annotations

import codecs
import json
import os
import re

import numpy as np
import openpyxl
import pandas as pd
import pytest

import soundscapy
from soundscapy._frames import frame_hash, read_parquet
from soundscapy._model import COL_FLAGS, COL_INCLUDED, COL_REASONS, COL_RESPONSE_ID
from soundscapy.errors import FileFormatError, OutputFileExistsError, OutputFileLockedError
from soundscapy.instrument.angles import AngleSelection, AngleSetRef
from soundscapy.projection.project import ProjectionSettings
from soundscapy.survey.read import ImportSettings
from soundscapy.tables import Table
from soundscapy.workspace import export
from soundscapy.workspace._records import RunSidecar

X, Y = "ssp_ISOPleasant", "ssp_ISOEventful"


def _table(
    frame: pd.DataFrame | None = None, *, name: str = "summary", extra: dict | None = None
) -> Table:
    return Table(
        frame=pd.DataFrame({"text": ["=1+1", "#N/A"], "value": [1.5, np.nan]})
        if frame is None
        else frame,
        name=name,
        settings=ProjectionSettings(
            formulation="iso2019",
            angles=AngleSelection(default=AngleSetRef(name="satp", version="1.5")),
        ),
        provenance={
            "operation": "describe",
            "read": {"format": "csv"},
            "data_refs": [{"kind": "circumplex", "name": "iso-12913-outdoor"}],
        },
        notes=("a note",),
        extra=extra or {},
    )


def _sidecar(path) -> RunSidecar:
    return RunSidecar.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _contents(folder) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


# --- CSV ----------------------------------------------------------------------------------------


def test_csv_of_coordinates_reads_back_to_the_same_values(tmp_path, isd_coords):
    path = tmp_path / "coords.csv"
    export(isd_coords, path)
    data = path.read_bytes()
    assert data.startswith(codecs.BOM_UTF8)
    assert b"\r" not in data
    expected = isd_coords.to_frame()
    texts = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(texts.columns) == list(expected.columns)
    for axis, values in ((X, isd_coords.xy[:, 0]), (Y, isd_coords.xy[:, 1])):
        # Exact: each float is written as text that Python's float() reads back to the same
        # value; a missing coordinate is an empty cell.
        back = np.array([float(text) if text else np.nan for text in texts[axis]])
        np.testing.assert_array_equal(back, values)
    included = isd_coords.labels[COL_INCLUDED].tolist()
    assert texts[COL_INCLUDED].tolist() == [str(flag) for flag in included]
    for name in isd_coords.labels:
        if name != COL_INCLUDED:
            assert texts[name].tolist() == expected[name].tolist(), name


def test_a_survey_exports_its_response_ids_and_status_only(tmp_path, isd_survey):
    path = tmp_path / "status.csv"
    export(isd_survey, path)
    back = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(back.columns) == [COL_RESPONSE_ID, COL_INCLUDED, COL_REASONS, COL_FLAGS]
    assert back[COL_RESPONSE_ID].tolist() == isd_survey.response_id.tolist()
    labels = isd_survey.status.label_arrays()
    assert back[COL_REASONS].tolist() == labels[COL_REASONS].tolist()
    assert back[COL_FLAGS].tolist() == labels[COL_FLAGS].tolist()
    included = isd_survey.status.included.tolist()
    assert back[COL_INCLUDED].tolist() == [str(flag) for flag in included]


# --- Excel --------------------------------------------------------------------------------------


def test_xlsx_writes_the_data_extra_settings_and_provenance_sheets(tmp_path):
    counts = _table(pd.DataFrame({"n": [3]}), name="counts")
    path = tmp_path / "x.xlsx"
    export(_table(extra={"counts": counts}), path)
    book = openpyxl.load_workbook(path)
    assert book.sheetnames == ["data", "counts", "settings", "provenance"]
    data = book["data"]
    assert list(data.iter_rows(values_only=True)) == [
        ("text", "value"),
        ("=1+1", 1.5),
        ("#N/A", None),
    ]
    # Stored as text, not as a formula or an Excel error value.
    assert (data["A2"].data_type, data["A3"].data_type) == ("s", "s")
    assert list(book["counts"].iter_rows(values_only=True)) == [("n",), (3,)]
    settings = list(book["settings"].iter_rows(values_only=True))
    assert settings[0] == ("key", "value")
    values = dict(settings[1:])
    assert values["formulation"] == "iso2019"
    # Under the keys and in the form of a settings file.
    assert values["angles.default"] == "satp@1.5"
    assert values["angles.on_uncovered"] == "error"
    # A setting that is not a single value is written as its JSON text.
    assert json.loads(values["angles.per_language"]) == {}
    provenance = list(book["provenance"].iter_rows(values_only=True))
    assert provenance[0] == ("key", "value")
    assert {key: json.loads(value) for key, value in provenance[1:]} == {
        "operation": "describe",
        "read.format": "csv",
        "data_refs": [{"kind": "circumplex", "name": "iso-12913-outdoor"}],
    }


@pytest.mark.parametrize(
    ("table", "named"),
    [
        (_table(pd.DataFrame({"text": ["ok", "bell\x07"]})), "cell A3 of sheet 'data'"),
        (_table(pd.DataFrame({"text": ["ok", "x\uffff"]})), "cell A3 of sheet 'data'"),
        # An object column: pandas 3's default text dtype refuses a lone surrogate itself.
        (
            _table(pd.DataFrame({"text": pd.Series(["ok", "x\ud800"], dtype=object)})),
            "cell A3 of sheet 'data'",
        ),
        (_table(pd.DataFrame({"x\uffff": [1.0]})), "cell A1 of sheet 'data'"),
        # Bytes are not text: openpyxl would decode them and skip both checks above.
        (
            _table(pd.DataFrame({"b": pd.Series([b"ok", b"=1+1"], dtype=object)})),
            "cell A2 of sheet 'data'",
        ),
        (_table(pd.DataFrame({"a": [1.0], "b": [np.inf]})), "cell B2 of sheet 'data'"),
        (_table(extra={"x" * 40: _table(name="long")}), repr("x" * 40)),
        (_table(extra={"Settings": _table(name="clash")}), repr("Settings")),
    ],
    ids=[
        "control-character",
        "noncharacter",
        "lone-surrogate",
        "noncharacter-in-header",
        "bytes",
        "infinity",
        "long-sheet-name",
        "repeated-sheet-name",
    ],
)
def test_xlsx_refuses_what_excel_cannot_store(tmp_path, table, named):
    with pytest.raises(FileFormatError, match=re.escape(named)):
        export(table, tmp_path / "x.xlsx")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may write a read-only file"
)
@pytest.mark.parametrize("suffix", [".csv", ".xlsx", ".parquet"])
def test_a_read_only_target_is_refused_and_left_as_it_was(tmp_path, suffix):
    target = tmp_path / f"x{suffix}"
    export(_table(), target)
    target.chmod(0o444)  # read-only; on Windows this sets the read-only attribute
    try:
        before = _contents(tmp_path)
        with pytest.raises(OutputFileLockedError, match=re.escape(repr(str(target)))):
            export(_table(pd.DataFrame({"n": [9.0]}), name="other"), target, overwrite=True)
        assert _contents(tmp_path) == before
    finally:
        target.chmod(0o644)


@pytest.mark.parametrize(
    "name", ["a/b", "a\\b", "a?b", "a*b", "a:b", "a[b", "a]b", "'a", "a'", "a\x07", "a\uffff"]
)
def test_xlsx_refuses_a_sheet_name_excel_forbids(tmp_path, name):
    with pytest.raises(FileFormatError, match=re.escape(repr(name))):
        export(_table(extra={name: _table(name="extra")}), tmp_path / "x.xlsx")
    assert list(tmp_path.iterdir()) == []


# --- Parquet ------------------------------------------------------------------------------------


def test_parquet_of_coordinates_holds_what_rebuilds_them(tmp_path, isd_coords):
    path = tmp_path / "coords.parquet"
    export(isd_coords, path)
    assert b"\r" not in (tmp_path / "coords.json").read_bytes()
    sidecar = _sidecar(tmp_path / "coords.json")
    assert (sidecar.format, sidecar.kind, sidecar.operation) == (1, "coordinates", "project")
    assert sidecar.name == "coords"
    expected = isd_coords.to_frame()
    frame = read_parquet(path, sidecar.columns)
    assert list(frame.columns) == list(expected.columns)
    assert frame_hash(frame) == sidecar.frame_hash == frame_hash(expected)
    assert ProjectionSettings.model_validate(sidecar.settings) == isd_coords.settings
    assert sidecar.provenance == isd_coords.provenance
    assert sidecar.notes == ()
    record = sidecar.coordinates
    assert record is not None
    assert record.circumplex == isd_coords.circumplex
    assert record.origin == isd_coords.origin
    assert record.labels == tuple(isd_coords.labels)
    assert record.axes == (X, Y)


def test_parquet_of_a_survey_is_a_status_table(tmp_path, isd_survey):
    path = tmp_path / "status.parquet"
    export(isd_survey, path)
    sidecar = _sidecar(tmp_path / "status.json")
    assert (sidecar.kind, sidecar.operation, sidecar.coordinates) == ("status", "read_survey", None)
    assert ImportSettings.model_validate(sidecar.settings) == isd_survey.settings
    frame = read_parquet(path, sidecar.columns)
    assert list(frame.columns) == [COL_RESPONSE_ID, COL_INCLUDED, COL_REASONS, COL_FLAGS]
    assert frame_hash(frame) == sidecar.frame_hash


def test_parquet_of_a_table_records_its_name_and_notes(tmp_path):
    table = _table()
    path = tmp_path / "x.parquet"
    export(table, path)
    sidecar = _sidecar(tmp_path / "x.json")
    assert (sidecar.kind, sidecar.operation, sidecar.name) == ("table", "describe", "summary")
    assert sidecar.notes == ("a note",)
    assert sidecar.provenance == table.provenance
    assert ProjectionSettings.model_validate(sidecar.settings) == table.settings
    assert frame_hash(read_parquet(path, sidecar.columns)) == frame_hash(table.frame)


def test_parquet_needs_the_operation_the_provenance_records(tmp_path):
    table = _table()
    unnamed = Table(
        frame=table.frame, name=table.name, settings=table.settings, provenance={"read": {}}
    )
    with pytest.raises(ValueError, match=re.escape('provenance["operation"]')):
        export(unnamed, tmp_path / "x.parquet")
    assert list(tmp_path.iterdir()) == []


# --- Existing and locked targets ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("existing", "target"),
    [
        ("x.csv", "x.csv"),
        ("x.xlsx", "x.xlsx"),
        ("x.parquet", "x.parquet"),
        ("x.json", "x.parquet"),
    ],
)
def test_an_existing_target_is_kept(tmp_path, existing, target):
    (tmp_path / existing).write_bytes(b"old")
    with pytest.raises(OutputFileExistsError, match=re.escape(repr(str(tmp_path / existing)))):
        export(_table(), tmp_path / target)
    assert _contents(tmp_path) == {existing: b"old"}


def test_overwrite_replaces_the_parquet_and_its_sidecar(tmp_path):
    (tmp_path / "x.parquet").write_bytes(b"old")
    (tmp_path / "x.json").write_bytes(b"old")
    table = _table()
    export(table, tmp_path / "x.parquet", overwrite=True)
    sidecar = _sidecar(tmp_path / "x.json")
    assert sidecar.name == "summary"
    frame = read_parquet(tmp_path / "x.parquet", sidecar.columns)
    assert frame_hash(frame) == frame_hash(table.frame)
    assert sorted(_contents(tmp_path)) == ["x.json", "x.parquet"]


@pytest.mark.parametrize("name", ["x.csv", "x.xlsx", "x.parquet"])
def test_a_locked_target_is_left_as_it_was(tmp_path, monkeypatch, name):
    target = tmp_path / name
    export(_table(), target)
    before = _contents(tmp_path)

    def locked(_source, destination):
        raise PermissionError(13, "Permission denied", os.fspath(destination))

    monkeypatch.setattr(os, "replace", locked)
    # Other values, so a replaced file would not compare equal to the old one.
    other = _table(pd.DataFrame({"text": ["new"], "value": [9.5]}), name="other")
    with pytest.raises(OutputFileLockedError, match=re.escape(repr(str(target)))) as err:
        export(other, target, overwrite=True)
    assert "Excel" in err.value.hint
    assert _contents(tmp_path) == before


@pytest.mark.parametrize("existing", [True, False], ids=["old-pair", "nothing-before"])
def test_a_locked_sidecar_leaves_the_parquet_and_sidecar_as_they_were(
    tmp_path, monkeypatch, existing
):
    target = tmp_path / "x.parquet"
    if existing:
        export(_table(), target)
    before = _contents(tmp_path)
    replace = os.replace

    def sidecar_locked(source, destination):
        if os.fspath(destination).endswith(".json"):
            raise PermissionError(13, "Permission denied", os.fspath(destination))
        replace(source, destination)

    monkeypatch.setattr(os, "replace", sidecar_locked)
    other = _table(pd.DataFrame({"text": ["new"], "value": [9.5]}), name="other")
    with pytest.raises(OutputFileLockedError, match=re.escape(repr(str(tmp_path / "x.json")))):
        export(other, target, overwrite=True)
    # Byte for byte, and no temporary or backup file is left behind.
    assert _contents(tmp_path) == before


# --- What export takes --------------------------------------------------------------------------


def test_an_unknown_suffix_is_refused(tmp_path):
    with pytest.raises(FileFormatError, match=re.escape("'.txt'")):
        export(_table(), tmp_path / "x.txt")
    assert list(tmp_path.iterdir()) == []


def test_only_a_result_is_exported(tmp_path):
    with pytest.raises(TypeError, match="DataFrame"):
        export(pd.DataFrame({"a": [1]}), tmp_path / "x.csv")  # ty: ignore[invalid-argument-type]  # deliberate: a bare frame is refused
    assert list(tmp_path.iterdir()) == []


def test_export_and_table_are_top_level_names():
    assert soundscapy.export is export
    assert soundscapy.Table is Table
