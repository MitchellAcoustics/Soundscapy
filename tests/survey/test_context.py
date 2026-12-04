"""join_context: a location or session table left-joined onto a survey's or coordinates' rows."""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
import pytest

from soundscapy._frames import frame_hash
from soundscapy.errors import (
    ColumnCollisionError,
    DuplicateResponseIdError,
    EncodingError,
    FileFormatError,
    MappingError,
    MissingResponseIdError,
    SettingsError,
)
from soundscapy.projection.project import project
from soundscapy.provenance import hash_file
from soundscapy.survey.context import ContextJoinSettings, join_context
from soundscapy.survey.mapping import SurveyMapping
from soundscapy.survey.read import read_survey
from soundscapy.tables import Table
from soundscapy.workspace import export
from tests._helpers import COMPLETE, COMPLETE_B, LABELS, raw_mapping, write_csv

# Two of the subset's fifteen locations, with their response counts in the subset.
CITIES = {"SanMarco": "Venice", "TateModern": "London"}
N_SAN_MARCO, N_TATE_MODERN, N_SUBSET = 99, 153, 1552
# The provenance keys a survey-derived result carries from its survey (spec 6.3.6).
CARRIED_KEYS = (
    "response_id_source",
    "read",
    "id_columns",
    "response_id_columns",
    "response_key_blank_ok",
    "quality_skipped",
)


def _mapping(ids: dict) -> SurveyMapping:
    # English for every row: projecting needs each response's language.
    return SurveyMapping.model_validate({**raw_mapping(ids), "language": {"value": "eng"}})


def _location_table(survey) -> pd.DataFrame:
    """Every location of the survey, sorted, with a text and a float column."""
    locations = sorted(set(survey.ids["location"].tolist()))
    return pd.DataFrame(
        {
            "LocationID": locations,
            "city": [f"city of {name}" for name in locations],
            "green_share": [i / 100 for i in range(len(locations))],
        }
    )


def _join_log(caplog: pytest.LogCaptureFixture) -> str:
    records = [r for r in caplog.records if r.name == "soundscapy" and "join_context" in r.message]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO
    return records[0].getMessage()


def test_location_table_joins_one_row_per_response_in_order(isd_survey, caplog):
    table = _location_table(isd_survey)
    with caplog.at_level(logging.INFO, logger="soundscapy"):
        joined = join_context(isd_survey, table, "location")
    assert isinstance(joined, Table)
    frame = joined.frame
    assert list(frame.columns) == ["response_id", "LocationID", "city", "green_share"]
    assert len(frame) == isd_survey.n() == N_SUBSET
    assert frame["response_id"].tolist() == isd_survey.response_id.tolist()
    locations = isd_survey.ids["location"].tolist()
    assert frame["LocationID"].tolist() == locations
    by_location = dict(zip(table["LocationID"], table["city"], strict=True))
    assert frame["city"].tolist() == [by_location[name] for name in locations]
    share = dict(zip(table["LocationID"], table["green_share"], strict=True))
    # Exact: the values are copied, not computed.
    np.testing.assert_array_equal(frame["green_share"].to_numpy(), [share[n] for n in locations])
    assert joined.notes == ()
    message = _join_log(caplog)
    assert "location" in message
    assert f"{N_SUBSET} of {N_SUBSET} rows matched" in message


def test_the_join_on_coordinates_gives_the_same_frame(isd_survey, isd_coords):
    table = _location_table(isd_survey)
    from_coords = join_context(isd_coords, table, "location")
    from_survey = join_context(isd_survey, table, "location")
    pd.testing.assert_frame_equal(from_coords.frame, from_survey.frame)
    for key in CARRIED_KEYS:
        assert from_coords.provenance[key] == isd_coords.provenance[key], key


def test_a_key_absent_from_the_table_gives_nulls_and_a_note(isd_survey, caplog):
    table = pd.DataFrame({"LocationID": list(CITIES), "city": list(CITIES.values())})
    with caplog.at_level(logging.INFO, logger="soundscapy"):
        joined = join_context(isd_survey, table, "location")
    frame = joined.frame
    assert len(frame) == N_SUBSET
    locations = isd_survey.ids["location"].tolist()
    assert frame["LocationID"].tolist() == locations
    assert frame["city"].isna().tolist() == [name not in CITIES for name in locations]
    assert frame["city"].dropna().tolist() == [CITIES[n] for n in locations if n in CITIES]
    n_matched = N_SAN_MARCO + N_TATE_MODERN
    n_unmatched = N_SUBSET - n_matched
    (note,) = joined.notes
    assert "13 location keys" in note
    assert f"{n_unmatched} rows" in note
    assert "'CamdenTown'" in note
    message = _join_log(caplog)
    assert f"{n_matched} of {N_SUBSET} rows matched" in message
    assert f"{n_unmatched} unmatched" in message
    assert "13 location keys" in message


def test_a_text_column_holds_one_kind_of_null(isd_survey):
    # TateModern's city is the user's own null; the 13 locations not in the table get the
    # join's null. Parquet stores one null, so the column must hold one kind of null for
    # a saved table to read back equal: None on pandas 2.2, NaN in pandas 3's str dtype.
    table = pd.DataFrame({"LocationID": list(CITIES), "city": ["Venice", None]})
    city = join_context(isd_survey, table, "location").frame["city"]
    nulls = [value for value in city.tolist() if pd.isna(value)]
    assert len(nulls) == N_SUBSET - N_SAN_MARCO
    assert len({type(value) for value in nulls}) == 1


def test_bool_and_int_columns_hold_na_for_an_unmatched_key_and_export(isd_survey, tmp_path):
    # Left to a numpy reindex, the unmatched rows would make "busy" an object column of
    # True, False and NaN, which a parquet export refuses, and "n_benches" float64.
    table = pd.DataFrame({"LocationID": list(CITIES), "busy": [True, False], "n_benches": [3, 7]})
    joined = join_context(isd_survey, table, "location")
    frame = joined.frame
    assert str(frame["busy"].dtype) == "boolean"
    assert str(frame["n_benches"].dtype) == "Int64"
    locations = isd_survey.ids["location"].tolist()
    unmatched = [name not in CITIES for name in locations]
    assert frame["busy"].isna().tolist() == unmatched
    assert frame["n_benches"].isna().tolist() == unmatched
    busy, benches = {"SanMarco": True, "TateModern": False}, {"SanMarco": 3, "TateModern": 7}
    assert frame["busy"].dropna().tolist() == [busy[n] for n in locations if n in CITIES]
    assert frame["n_benches"].dropna().tolist() == [benches[n] for n in locations if n in CITIES]
    path = tmp_path / "joined.parquet"
    export(joined, path)
    assert path.is_file()


def test_a_duplicate_key_in_the_table_raises(isd_survey):
    table = pd.DataFrame({"LocationID": ["SanMarco", "TateModern", "SanMarco"], "x": [1, 2, 3]})
    with pytest.raises(DuplicateResponseIdError, match="'SanMarco'"):
        join_context(isd_survey, table, "location")


@pytest.fixture
def location_only_survey(tmp_path):
    header = ",".join(("ID", "site", *LABELS))
    path = write_csv(tmp_path, header, f"a,1,{COMPLETE}", f"b,2,{COMPLETE_B}", f"c,1,{COMPLETE}")
    return read_survey(path, _mapping({"response": "ID", "location": "site"}))


@pytest.mark.parametrize("record", ["survey", "coordinates"])
def test_a_role_the_mapping_does_not_name_raises(location_only_survey, record):
    data = location_only_survey if record == "survey" else project(location_only_survey)
    sessions = pd.DataFrame({"SessionID": ["s1"], "weather": ["rain"]})
    with pytest.raises(MappingError, match="session"):
        join_context(data, sessions, "session")


@pytest.mark.parametrize("column", ["ssp_x", "response_id"])
def test_a_table_column_that_would_collide_raises(isd_survey, column):
    table = pd.DataFrame({"LocationID": list(CITIES), column: [1.0, 2.0]})
    with pytest.raises(ColumnCollisionError, match=re.escape(repr(column))):
        join_context(isd_survey, table, "location")


def test_a_table_holding_the_key_twice_raises(isd_survey):
    table = pd.DataFrame([["SanMarco", "SanMarco"]], columns=["LocationID", "LocationID"])
    with pytest.raises(ColumnCollisionError, match="'LocationID'"):
        join_context(isd_survey, table, "location")


def test_integer_keys_stored_as_float_match_text_ids(location_only_survey, frame_lib):
    # pandas stores an integer column that held a null as float64 (1 -> 1.0), and keeps it
    # so once the null's row is dropped; the survey's CSV cells read "1" and "2".
    table = frame_lib({"site": [2.0, 1.0], "area_m2": [20.0, 10.0]})
    joined = join_context(location_only_survey, table, "location")
    assert joined.frame["site"].tolist() == ["1", "2", "1"]
    assert joined.frame["area_m2"].tolist() == [10.0, 20.0, 10.0]
    assert joined.notes == ()


@pytest.mark.parametrize("sites", [["1", ""], ["1", "  "], ["1", None], [1.0, np.nan]])
def test_a_table_row_without_a_key_raises_naming_its_index_label(location_only_survey, sites):
    # Labels 7 and 8, so the message must give the frame's index label, not a position.
    table = pd.DataFrame({"site": sites, "area_m2": [5.0, 7.0]}, index=[7, 8])
    with pytest.raises(
        MissingResponseIdError, match=re.escape("key column 'site' is blank at index label 8")
    ):
        join_context(location_only_survey, table, "location")


def test_a_table_file_row_without_a_key_raises_naming_its_row(location_only_survey, tmp_path):
    # The header is row 1, so the keyless record ",7" is row 3, as read_survey counts.
    path = write_csv(tmp_path, "site,area_m2", "1,5", ",7", name="sites.csv")
    with pytest.raises(
        MissingResponseIdError, match=re.escape("key column 'site' is blank at row 3")
    ):
        join_context(location_only_survey, path, "location")


@pytest.mark.parametrize("record", ["survey", "coordinates"])
def test_a_response_without_a_key_is_unmatched_and_counted_apart(tmp_path, record, caplog):
    header = ",".join(("ID", "site", *LABELS))
    path = write_csv(tmp_path, header, f"a,1,{COMPLETE}", f"b,,{COMPLETE_B}", f"c,3,{COMPLETE}")
    survey = read_survey(path, _mapping({"response": "ID", "location": "site"}))
    data = survey if record == "survey" else project(survey)
    table = pd.DataFrame({"site": ["1", "2"], "area_m2": [5.0, 7.0]})
    with caplog.at_level(logging.INFO, logger="soundscapy"):
        joined = join_context(data, table, "location")
    assert joined.frame["site"].tolist() == ["1", "", "3"]
    assert joined.frame["area_m2"].isna().tolist() == [False, True, True]
    not_in_table, no_key = joined.notes
    assert "1 location key not in the table ('3'): 1 row" in not_in_table
    assert "1 row has no location key" in no_key
    message = _join_log(caplog)
    assert "1 of 3 rows matched, 2 unmatched" in message
    assert "1 location key not in the table" in message
    assert "1 row has no location key" in message


def test_a_record_that_carries_no_id_roles_raises(isd_survey):
    with pytest.raises(TypeError, match=re.escape("a Survey or a Coordinates, got DataFrame")):
        join_context(isd_survey.data, _location_table(isd_survey), "location")


def test_settings_and_the_table_hash_are_recorded_for_a_frame(isd_survey):
    table = _location_table(isd_survey)
    joined = join_context(isd_survey, table, "location")
    assert joined.settings == ContextJoinSettings(level="location")
    assert joined.provenance["operation"] == "join_context"
    assert joined.provenance["input_hashes"] == {"table": frame_hash(table)}
    assert joined.provenance["input_hash"] == isd_survey.provenance["input_hash"]
    for key in CARRIED_KEYS:
        assert joined.provenance[key] == isd_survey.provenance[key], key


@pytest.mark.parametrize(("name", "delimiter"), [("sites.csv", ","), ("sites.TSV", "\t")])
def test_a_table_file_is_read_as_text_by_its_suffix(
    location_only_survey, tmp_path, name, delimiter
):
    rows = (delimiter.join(row) for row in (("site", "area_m2"), ("1", "5"), ("2", "7")))
    path = write_csv(tmp_path, *rows, name=name)
    joined = join_context(location_only_survey, path, "location")
    # Every cell of a file is text, so "5" is not coerced to a number.
    assert joined.frame["area_m2"].tolist() == ["5", "7", "5"]
    assert joined.provenance["input_hashes"] == {"table": hash_file(path)}


def test_a_table_file_with_a_byte_order_mark_is_read(location_only_survey, tmp_path):
    path = tmp_path / "sites.csv"
    path.write_bytes("site,area_m2\n1,5\n2,7\n".encode("utf-8-sig"))
    joined = join_context(location_only_survey, path, "location")
    assert joined.frame["area_m2"].tolist() == ["5", "7", "5"]


def test_a_table_file_that_is_not_utf8_raises_with_a_resave_hint(location_only_survey, tmp_path):
    path = tmp_path / "sites.csv"
    path.write_bytes("site,name\n1,Café\n".encode("cp1252"))
    with pytest.raises(EncodingError, match=re.escape(repr(str(path)))) as info:
        join_context(location_only_survey, path, "location")
    assert "UTF-8" in info.value.hint
    assert "encoding=" not in info.value.hint


def test_a_table_file_of_an_unknown_suffix_raises_without_a_read_options_hint(
    location_only_survey, tmp_path
):
    path = write_csv(tmp_path, "site,area_m2", "1,5", name="sites.txt")
    with pytest.raises(FileFormatError, match=re.escape("'.txt'")) as info:
        join_context(location_only_survey, path, "location")
    assert "read_options" not in info.value.hint
    assert ".csv" in info.value.hint


def test_a_level_other_than_location_or_session_raises(location_only_survey):
    table = pd.DataFrame({"site": ["1"]})
    with pytest.raises(SettingsError, match="level"):
        join_context(location_only_survey, table, "group")  # ty: ignore[invalid-argument-type]  # the invalid level is the point
