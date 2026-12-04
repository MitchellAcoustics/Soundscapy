"""Saved runs: ``save_run``, then ``read_run``, ``read_coordinates`` and ``export_run``."""

from __future__ import annotations

import dataclasses
import errno
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from soundscapy._frames import frame_hash
from soundscapy._model import COL_ANGLE_SET, COL_FLAGS, COL_INCLUDED, COL_RESPONSE_ID
from soundscapy.errors import (
    DataIntegrityError,
    DataReferenceError,
    FileFormatError,
    OutputFileExistsError,
    OutputFileLockedError,
    ProjectFormatError,
    RunExistsError,
)
from soundscapy.projection.project import ProjectionSettings
from soundscapy.provenance import hash_file
from soundscapy.survey.context import ContextJoinSettings, join_context
from soundscapy.survey.read import ImportSettings
from soundscapy.tables import Table
from soundscapy.workspace import (
    _runs,
    export,
    export_run,
    init_project,
    read_coordinates,
    read_run,
    save_run,
)
from soundscapy.workspace._records import RunEntry, RunSidecar
from soundscapy.workspace._store import read_project, write_manifest
from tests._helpers import assert_coordinates_equal, assert_put_back, assert_table_equal

# A run saved by save_run under pandas 3.1 and pyarrow 26: the ISD rows 6, 109 and 1215
# (one each from CamdenTown, EustonTap and CampoPrincipe) joined with a location table that
# lacks EustonTap, so that row's city is null. Only the table and its sidecar are kept.
RUN_FIXTURE = Path(__file__).parents[1] / "fixtures" / "runs" / "isd-location"


@pytest.fixture
def root(tmp_path) -> Path:
    return init_project(tmp_path / "study")


def _snapshot(root: Path) -> dict[str, bytes | None]:
    """Every file's bytes, and every folder as ``None``, outside the staging folder."""
    out: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        relpath = path.relative_to(root).as_posix()
        if relpath.split("/")[0] != ".staging":
            out[relpath] = path.read_bytes() if path.is_file() else None
    return out


def _status_frame(survey) -> pd.DataFrame:
    """A survey's status as a saved run holds it, numpy booleans read back as nullable."""
    frame = pd.DataFrame({COL_RESPONSE_ID: survey.response_id, **survey.status.label_arrays()})
    return frame.astype({COL_INCLUDED: "boolean"})


def _first(coords, n_rows: int):
    return coords.select(np.arange(coords.n()) < n_rows)


# --- Coordinates read back equal ----------------------------------------------------------------


def test_saved_coordinates_read_back_equal(root, isd_coords, tmp_path):
    save_run(root, "isd-project", isd_coords)
    back = read_coordinates(root, "isd-project")
    assert_coordinates_equal(back, isd_coords)
    assert isinstance(back.settings, ProjectionSettings)
    folder = root / "runs" / "isd-project"
    names = sorted(path.name for path in folder.iterdir())
    assert names == ["coordinates.csv", "coordinates.json", "coordinates.parquet"]
    # The manifest lists the run by its table's hash and its sidecar's bytes.
    expected = RunEntry(
        frame_hash=frame_hash(isd_coords.to_frame()),
        sidecar_hash=hash_file(folder / "coordinates.json"),
    )
    assert read_project(root).runs == {"isd-project": expected}
    # The run's CSV copy is what export writes for the same result.
    export(isd_coords, tmp_path / "export.csv")
    assert (folder / "coordinates.csv").read_bytes() == (tmp_path / "export.csv").read_bytes()


def test_coordinates_of_excluded_rows_read_back_equal(root, isd_coords):
    excluded = isd_coords.select(~isd_coords.labels[COL_INCLUDED])
    # Every coordinate NaN and every angle set label empty: columns with no value to keep.
    assert excluded.n() == 16
    assert np.isnan(excluded.xy).all()
    assert excluded.labels[COL_ANGLE_SET].tolist() == [""] * 16
    save_run(root, "excluded", excluded)
    assert_coordinates_equal(read_coordinates(root, "excluded"), excluded)


def test_a_float_label_reads_back_with_its_nan(root, isd_coords):
    share = np.linspace(0.0, 1.0, isd_coords.n())
    share[3] = np.nan
    with_share = dataclasses.replace(isd_coords, labels={**isd_coords.labels, "share": share})
    save_run(root, "share", with_share)
    back = read_coordinates(root, "share")
    assert_coordinates_equal(back, with_share)
    assert back.labels["share"].dtype == np.float64


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.arange, id="integer"),
        pytest.param(
            lambda n: np.full(n, np.datetime64("2020-06-01T08:00:00", "s")), id="datetime"
        ),
    ],
)
def test_a_label_that_would_not_read_back_is_refused_on_saving(root, isd_coords, values):
    # An integer label is saved as Int64 and a datetime one as datetime64, neither of which
    # reads back as the numpy array it was, so read_coordinates could not rebuild the run.
    visits = dataclasses.replace(
        isd_coords, labels={**isd_coords.labels, "visits": values(isd_coords.n())}
    )
    before = _snapshot(root)
    with pytest.raises(TypeError, match=re.escape("label 'visits'")):
        save_run(root, "visits", visits)
    assert _snapshot(root) == before


@pytest.mark.parametrize(
    ("refused", "message"),
    [("not-a-result", "expected a Table, Coordinates or Survey"), ("integer-label", "'visits'")],
)
def test_a_refused_result_still_clears_what_an_interrupted_change_left(
    root, isd_coords, refused, message
):
    # What a change interrupted before its commit leaves: a staging folder without a
    # journal, which moved nothing. Every change clears it before it reads the project, so
    # a result refused after that has cleared it too, and changed nothing else.
    leftover = root / ".staging" / "0123456789abcdef"
    (leftover / "old").mkdir(parents=True)
    (leftover / "old" / "kept.txt").write_bytes(b"old copy")
    before = _snapshot(root)
    result = object()
    if refused == "integer-label":
        labels = {**isd_coords.labels, "visits": np.arange(isd_coords.n())}
        result = dataclasses.replace(isd_coords, labels=labels)
    with pytest.raises(TypeError, match=re.escape(message)):
        save_run(root, "refused", result)  # ty: ignore[invalid-argument-type]  # deliberate: refused
    assert not (root / ".staging").exists()
    assert _snapshot(root) == before


# --- read_run -----------------------------------------------------------------------------------


def _with_fixture_run(tmp_path) -> tuple[Path, dict]:
    """A new project whose manifest lists the committed run as ``isd-location``."""
    root = init_project(tmp_path / "study")
    shutil.copytree(RUN_FIXTURE, root / "runs" / "isd-location")
    sidecar = json.loads((RUN_FIXTURE / "table.json").read_text(encoding="utf-8"))
    entry = RunEntry(
        frame_hash=sidecar["frame_hash"], sidecar_hash=hash_file(RUN_FIXTURE / "table.json")
    )
    write_manifest(root, read_project(root).model_copy(update={"runs": {"isd-location": entry}}))
    return root, sidecar


def test_a_run_saved_under_pandas_3_reads_back_with_its_null(tmp_path):
    root, sidecar = _with_fixture_run(tmp_path)
    assert sidecar["provenance"]["libraries"]["pandas"].startswith("3.")
    table = read_run(root, "isd-location")
    expected = pd.DataFrame(
        {
            "response_id": [
                "CamdenTown/CamdenTown1/CT101/525",
                "EustonTap/EustonTap1/ET101/1284",
                "CampoPrincipe/CampoPrincipe1/CP0/10102",
            ],
            "LocationID": ["CamdenTown", "EustonTap", "CampoPrincipe"],
            "city": ["London", None, "Granada"],
            "green_share": [0.1, np.nan, 0.35],
            "benches": pd.array([4, pd.NA, 12], dtype="Int64"),
        }
    )
    # In this pandas' own text dtype: object on 2.2, str on 3, a null kept as a null. Exact,
    # since parquet stores float64 bit for bit.
    pd.testing.assert_frame_equal(table.frame, expected, check_exact=True)
    assert table.frame["city"].isna().tolist() == [False, True, False]
    assert frame_hash(table.frame) == sidecar["frame_hash"]
    assert table.name == "location"
    assert type(table.settings) is ContextJoinSettings
    assert table.settings == ContextJoinSettings(level="location")
    note = "1 location key not in the table ('EustonTap'): 1 row hold nulls in its columns"
    assert table.notes == (note,)


def test_read_run_of_coordinates_gives_their_frame_with_its_dtypes(root, isd_coords):
    save_run(root, "isd-project", isd_coords)
    table = read_run(root, "isd-project")
    # The saved table keeps every column's dtype but one: numpy booleans read back as
    # pandas' nullable boolean. Exact, since parquet stores float64 bit for bit.
    expected = isd_coords.to_frame().astype({COL_INCLUDED: "boolean"})
    pd.testing.assert_frame_equal(table.frame, expected, check_exact=True)
    assert table.name == "isd-project"
    assert type(table.settings) is ProjectionSettings
    assert table.settings == isd_coords.settings
    assert table.provenance == isd_coords.provenance
    assert table.notes == ()


def test_read_run_of_a_survey_gives_its_status_with_import_settings(root, isd_survey):
    save_run(root, "isd-status", isd_survey)
    table = read_run(root, "isd-status")
    pd.testing.assert_frame_equal(table.frame, _status_frame(isd_survey))
    assert type(table.settings) is ImportSettings
    assert table.settings == isd_survey.settings
    assert table.provenance == isd_survey.provenance
    assert sorted(path.name for path in (root / "runs" / "isd-status").iterdir()) == [
        "status.csv",
        "status.json",
        "status.parquet",
    ]


def test_a_saved_table_reads_back_equal(root, isd_survey):
    location = pd.DataFrame({"LocationID": ["CamdenTown", "SanMarco"], "city": ["London", None]})
    joined = join_context(isd_survey, location, "location")
    save_run(root, "joined", joined)
    assert_table_equal(read_run(root, "joined"), joined)


# --- Existing runs ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["isd", "ISD"])
def test_a_second_save_of_a_run_name_is_refused(root, isd_survey, isd_coords, name):
    save_run(root, "isd", isd_survey)
    before = _snapshot(root)
    with pytest.raises(RunExistsError, match=re.escape("'isd'")) as err:
        save_run(root, name, isd_coords)
    assert "overwrite=True" in err.value.hint
    assert _snapshot(root) == before


@pytest.mark.parametrize("name", ["isd", "ISD"])
def test_overwrite_replaces_the_whole_run(root, isd_survey, isd_coords, name):
    save_run(root, "isd", isd_survey)
    save_run(root, name, isd_coords, overwrite=True)
    # The run keeps the name it was first saved under; no file of the old run is left.
    folder = root / "runs" / "isd"
    names = sorted(path.name for path in folder.iterdir())
    assert names == ["coordinates.csv", "coordinates.json", "coordinates.parquet"]
    assert [path.name for path in (root / "runs").iterdir()] == ["isd"]
    expected = RunEntry(
        frame_hash=frame_hash(isd_coords.to_frame()),
        sidecar_hash=hash_file(folder / "coordinates.json"),
    )
    assert read_project(root).runs == {"isd": expected}
    assert_coordinates_equal(read_coordinates(root, name), isd_coords)


def test_an_overwrite_whose_old_files_are_locked_keeps_the_old_run(
    root, isd_survey, isd_coords, monkeypatch
):
    save_run(root, "isd", isd_survey)
    before = _snapshot(root)
    manifest = read_project(root)
    folder = root / "runs" / "isd"
    replace = os.replace

    def locked(source, destination):
        # Moving the old run aside is the move a file open in Excel refuses on Windows.
        if os.fspath(source) == os.fspath(folder):
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(source))
        replace(source, destination)

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(OutputFileLockedError, match=re.escape(repr(str(folder)))):
        save_run(root, "isd", isd_coords, overwrite=True)
    # The old run's files are as they were. The change, put back, wrote the manifest again,
    # listing what it listed, one revision on.
    assert_put_back(root, before, manifest)


# --- What reading checks ------------------------------------------------------------------------


def test_an_edited_table_is_refused_naming_both_hashes(root, isd_survey):
    save_run(root, "isd-status", isd_survey)
    path = root / "runs" / "isd-status" / "status.parquet"
    edited = pq.read_table(path).to_pandas()
    edited.loc[0, COL_FLAGS] = "edited"
    pq.write_table(pa.Table.from_pandas(edited, preserve_index=False), path)
    recorded = read_project(root).runs["isd-status"].frame_hash
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(path)))) as err:
        read_run(root, "isd-status")
    assert recorded in str(err.value)
    assert frame_hash(edited) in str(err.value)


def test_a_run_whose_files_are_another_runs_is_refused(root, isd_survey):
    save_run(root, "all", isd_survey)
    save_run(root, "first", isd_survey.select(np.arange(isd_survey.n()) < 10))
    for name in ("status.parquet", "status.json"):
        shutil.copyfile(root / "runs" / "first" / name, root / "runs" / "all" / name)
    manifest = read_project(root)
    # The sidecar is checked first: its bytes are the other run's.
    sidecar = root / "runs" / "all" / "status.json"
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(sidecar)))) as err:
        read_run(root, "all")
    assert manifest.runs["all"].sidecar_hash in str(err.value)
    assert manifest.runs["first"].sidecar_hash in str(err.value)


def test_an_edited_sidecar_is_refused_naming_both_hashes(root, isd_survey):
    save_run(root, "isd-status", isd_survey)
    path = root / "runs" / "isd-status" / "status.json"
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    # Other notes: the table and the frame hash its sidecar records are as saved.
    path.write_text(json.dumps({**sidecar, "notes": ["edited"]}), encoding="utf-8")
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(path)))) as err:
        read_run(root, "isd-status")
    assert read_project(root).runs["isd-status"].sidecar_hash in str(err.value)
    assert hash_file(path) in str(err.value)
    assert "save the result again" in err.value.hint


def test_a_sidecar_whose_frame_hash_was_rewritten_is_refused(root, isd_survey):
    location = pd.DataFrame({"LocationID": ["CamdenTown"], "city": ["London"]})
    save_run(root, "joined", join_context(isd_survey, location, "location"))
    path = root / "runs" / "joined" / "table.json"
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    recorded = sidecar["frame_hash"]
    # Another table's hash, so that only the sidecar disagrees: the table still matches the
    # manifest, which is rewritten to list the edited sidecar's bytes.
    rewritten = frame_hash(read_run(root, "joined").frame.head(1))
    path.write_text(json.dumps({**sidecar, "frame_hash": rewritten}), encoding="utf-8")
    manifest = read_project(root)
    entry = manifest.runs["joined"].model_copy(update={"sidecar_hash": hash_file(path)})
    write_manifest(root, manifest.model_copy(update={"runs": {"joined": entry}}))
    assert read_project(root).runs["joined"].frame_hash == recorded
    table = root / "runs" / "joined" / "table.parquet"
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(table)))) as err:
        read_run(root, "joined")
    assert "its sidecar" in str(err.value)
    assert recorded in str(err.value)
    assert rewritten in str(err.value)


def test_read_coordinates_of_a_status_run_names_its_kind(root, isd_survey):
    save_run(root, "isd-status", isd_survey)
    with pytest.raises(ProjectFormatError, match=re.escape("'status'")):
        read_coordinates(root, "isd-status")


def test_an_unknown_run_is_refused_listing_the_runs(root, isd_survey):
    save_run(root, "isd-status", isd_survey)
    save_run(root, "first", isd_survey.select(np.arange(isd_survey.n()) < 10))
    for read in (read_run, read_coordinates):
        with pytest.raises(DataReferenceError, match=re.escape("['first', 'isd-status']")):
            read(root, "isd-project")


def test_a_run_folder_the_manifest_does_not_list_is_not_read(root, isd_survey):
    save_run(root, "isd-status", isd_survey)
    shutil.copytree(root / "runs" / "isd-status", root / "runs" / "unlisted")
    with pytest.raises(DataReferenceError, match=re.escape("'unlisted'")):
        read_run(root, "unlisted")


@pytest.mark.parametrize("lost", ["sidecar", "folder"])
def test_a_run_without_its_sidecar_is_refused_and_saved_again_as_its_hint_says(
    root, isd_survey, lost
):
    save_run(root, "isd-status", isd_survey)
    folder = root / "runs" / "isd-status"
    if lost == "folder":
        shutil.rmtree(folder)
    else:
        (folder / "status.json").unlink()
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(folder)))) as err:
        read_run(root, "isd-status")
    # The run is still listed, so saving it again without overwrite=True is refused.
    assert "save_run(..., overwrite=True)" in err.value.hint
    with pytest.raises(RunExistsError):
        save_run(root, "isd-status", isd_survey)
    save_run(root, "isd-status", isd_survey, overwrite=True)
    assert read_run(root, "isd-status").frame.shape[0] == isd_survey.n()


def test_a_sidecar_lost_once_it_was_found_is_refused_with_the_same_hint(
    root, isd_survey, monkeypatch
):
    save_run(root, "isd-status", isd_survey)
    sidecar = root / "runs" / "isd-status" / "status.json"
    real = _runs.read_checked

    def lost_first(path, *args, **kwargs):
        path.unlink()  # as another program deletes it, once the reader found it there
        return real(path, *args, **kwargs)

    monkeypatch.setattr(_runs, "read_checked", lost_first)
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(sidecar)))) as err:
        read_run(root, "isd-status")
    assert "manifest lists" in str(err.value)
    assert "save the result again" in err.value.hint


def _readers(tmp_path):
    """Every reader of a saved run, each called with the project and the run's name."""
    return (
        read_run,
        read_coordinates,
        lambda project, name: export_run(project, name, tmp_path / "run.csv"),
    )


def test_a_run_without_its_table_is_refused_naming_it(root, isd_coords, tmp_path):
    save_run(root, "isd-project", isd_coords)
    path = root / "runs" / "isd-project" / "coordinates.parquet"
    path.unlink()
    for read in _readers(tmp_path):
        with pytest.raises(ProjectFormatError, match=re.escape(repr(str(path)))) as err:
            read(root, "isd-project")
        assert "save the result again" in err.value.hint


def test_a_damaged_table_is_refused_naming_it(root, isd_coords, tmp_path):
    save_run(root, "isd-project", isd_coords)
    path = root / "runs" / "isd-project" / "coordinates.parquet"
    # One byte after the closing b"PAR1" is enough for pyarrow to find no parquet footer.
    with path.open("ab") as file:
        file.write(b"\x00")
    for read in _readers(tmp_path):
        with pytest.raises(FileFormatError, match=re.escape(repr(str(path)))) as err:
            read(root, "isd-project")
        assert "changed or damaged" in err.value.hint


def test_a_result_whose_operation_has_no_settings_model_is_not_saved(root):
    counts = Table(
        frame=pd.DataFrame({"n": [3]}),
        name="counts",
        settings=ContextJoinSettings(level="location"),
        provenance={"operation": "describe"},
    )
    before = _snapshot(root)
    with pytest.raises(DataReferenceError, match=re.escape("'describe'")) as err:
        save_run(root, "counts", counts)
    assert "'join_context', 'project', 'read_survey'" in str(err.value)
    assert _snapshot(root) == before


# --- export_run ---------------------------------------------------------------------------------


def test_export_run_to_xlsx_writes_the_data_sheet_of_the_read_run(root, isd_coords, tmp_path):
    save_run(root, "isd-project", _first(isd_coords, 20))
    export_run(root, "isd-project", tmp_path / "run.xlsx")
    export(read_run(root, "isd-project"), tmp_path / "read.xlsx")
    sheets = [openpyxl.load_workbook(tmp_path / name)["data"] for name in ("run.xlsx", "read.xlsx")]
    run_rows, read_rows = (list(sheet.iter_rows(values_only=True)) for sheet in sheets)
    assert len(run_rows) == 21
    assert run_rows == read_rows


def test_export_run_to_parquet_keeps_what_rebuilds_the_coordinates(root, isd_coords, tmp_path):
    coords = _first(isd_coords, 20)
    save_run(root, "isd-project", coords)
    export_run(root, "isd-project", tmp_path / "x.parquet")
    sidecar = RunSidecar.model_validate_json((tmp_path / "x.json").read_text(encoding="utf-8"))
    assert sidecar.kind == "coordinates"
    assert sidecar.coordinates is not None
    assert sidecar.coordinates.circumplex == coords.circumplex
    assert sidecar.coordinates.origin == coords.origin


def test_export_run_replaces_an_existing_file_only_with_overwrite(root, isd_survey, tmp_path):
    save_run(root, "isd-status", isd_survey)
    target = tmp_path / "status.csv"
    target.write_bytes(b"old")
    with pytest.raises(OutputFileExistsError, match=re.escape(repr(str(target)))):
        export_run(root, "isd-status", target)
    assert target.read_bytes() == b"old"
    export_run(root, "isd-status", target, overwrite=True)
    export(read_run(root, "isd-status"), tmp_path / "read.csv")
    assert target.read_bytes() == (tmp_path / "read.csv").read_bytes()
