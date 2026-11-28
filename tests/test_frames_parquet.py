"""Tests for the parquet writer and reader of the frame boundary and their column kinds."""

from __future__ import annotations

import datetime as dt
import os
import re

import numpy as np
import pandas as pd
import pytest
from packaging.version import Version
from pandas.testing import assert_frame_equal
from pydantic import TypeAdapter

from soundscapy._frames import (
    CategoryColumn,
    ColumnKind,
    DatetimeColumn,
    PlainColumn,
    frame_hash,
    numpy_column,
    read_parquet,
    write_parquet,
)
from soundscapy.errors import FileFormatError

# The installed pandas' own dtype for text, which a restored text column takes: object on
# pandas 2.2, the str dtype on pandas 3. Asked of pandas, not of soundscapy.
TEXT = pd.Series(["a"]).dtype


def _round_trip(frame, tmp_path):
    path = tmp_path / "table.parquet"
    columns = write_parquet(frame, path)
    return columns, read_parquet(path, columns)


def _mixed() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "f": np.array([1.5, np.nan, -2.0]),
            "i": pd.array([1, None, 3], dtype="Int64"),
            "b": pd.array([True, None, False], dtype="boolean"),
            "o": pd.Series(["a", None, "é"], dtype=object),
            "s": pd.Series(["x", None, ""], dtype="str"),
        }
    )


def test_the_kinds_name_each_column_in_order(tmp_path):
    columns = write_parquet(_mixed(), tmp_path / "table.parquet")
    assert columns == (
        PlainColumn(name="f", kind="float64"),
        PlainColumn(name="i", kind="Int64"),
        PlainColumn(name="b", kind="boolean"),
        PlainColumn(name="o", kind="text"),
        PlainColumn(name="s", kind="text"),
    )


def test_the_kinds_survive_json_told_apart_by_kind():
    kinds = (
        PlainColumn(name="f", kind="float64"),
        CategoryColumn(name="c", kind="category", categories=("a",), ordered=False),
        DatetimeColumn(name="d", kind="datetime64", unit="us", zone=""),
    )
    adapter = TypeAdapter(tuple[ColumnKind, ...])
    assert adapter.validate_json(adapter.dump_json(kinds)) == kinds


def test_a_mixed_frame_reads_back_equal_with_its_nulls(tmp_path):
    _, back = _round_trip(_mixed(), tmp_path)
    expected = pd.DataFrame(
        {
            "f": np.array([1.5, np.nan, -2.0]),
            "i": pd.array([1, None, 3], dtype="Int64"),
            "b": pd.array([True, None, False], dtype="boolean"),
            "o": pd.Series(["a", None, "é"], dtype=TEXT),
            "s": pd.Series(["x", None, ""], dtype=TEXT),
        }
    )
    assert_frame_equal(back, expected, check_dtype=True)
    # A null text cell stays a null, never the text "None" (what astype(str) gives on 2.2).
    assert back["o"].isna().tolist() == [False, True, False]
    assert back["s"].isna().tolist() == [False, True, False]


def test_the_frame_hash_survives_writing_and_reading(tmp_path):
    frame = _mixed()
    _, back = _round_trip(frame, tmp_path)
    assert frame_hash(back) == frame_hash(frame)


_STR_DTYPE = pytest.mark.skipif(
    Version(pd.__version__) < Version("2.3"),
    reason="StringDtype takes na_value, the str dtype of pandas 3, from pandas 2.3",
)


@pytest.mark.parametrize(
    "storage",
    [
        pytest.param("python", marks=_STR_DTYPE, id="python-str"),
        pytest.param("pyarrow", marks=_STR_DTYPE, id="pyarrow-str"),
    ],
)
def test_the_frame_hash_of_text_does_not_depend_on_its_storage(storage):
    values = ["a", None, "é"]
    as_object = frame_hash(pd.DataFrame({"t": pd.Series(values, dtype=object)}))
    stored = pd.Series(values, dtype=pd.StringDtype(storage, na_value=np.nan))
    assert frame_hash(pd.DataFrame({"t": stored})) == as_object


def test_an_ordered_categorical_keeps_its_categories_and_order(tmp_path):
    # "mid" is never used, so only the recorded categories can bring it back.
    values = pd.Categorical(
        ["high", None, "low", "high"], categories=["low", "mid", "high"], ordered=True
    )
    frame = pd.DataFrame({"c": values})
    columns, back = _round_trip(frame, tmp_path)
    assert columns == (
        CategoryColumn(name="c", kind="category", categories=("low", "mid", "high"), ordered=True),
    )
    assert_frame_equal(back, frame, check_dtype=True)


def test_datetimes_keep_their_unit_and_zone(tmp_path):
    naive = pd.Series(["2020-01-01 12:30:00.250", None], dtype="datetime64[ms]")
    zoned = pd.Series(["2020-06-01 08:00:00", None], dtype="datetime64[s]")
    frame = pd.DataFrame(
        {
            "naive": naive,
            "zoned": zoned.dt.tz_localize("Europe/London"),
            "utc": zoned.dt.tz_localize(dt.UTC),
        }
    )
    columns, back = _round_trip(frame, tmp_path)
    assert columns == (
        DatetimeColumn(name="naive", kind="datetime64", unit="ms", zone=""),
        DatetimeColumn(name="zoned", kind="datetime64", unit="s", zone="Europe/London"),
        DatetimeColumn(name="utc", kind="datetime64", unit="s", zone="UTC"),
    )
    assert_frame_equal(back, frame, check_dtype=True)


def test_numpy_integers_and_booleans_read_back_as_nullable_kinds(tmp_path):
    frame = pd.DataFrame(
        {
            "i": np.array([1, -2], dtype=np.int64),
            "u": np.array([3, 4], dtype=np.uint8),
            "b": np.array([True, False]),
        }
    )
    columns, back = _round_trip(frame, tmp_path)
    assert [column.kind for column in columns] == ["Int64", "Int64", "boolean"]
    expected = pd.DataFrame(
        {
            "i": pd.array([1, -2], dtype="Int64"),
            "u": pd.array([3, 4], dtype="Int64"),
            "b": pd.array([True, False], dtype="boolean"),
        }
    )
    assert_frame_equal(back, expected, check_dtype=True)
    assert frame_hash(back) == frame_hash(frame)


@pytest.mark.parametrize(
    ("stored", "values", "kind", "expected"),
    [
        ("int32", [1, None, 3], "Int64", [1, None, 3]),
        ("float64", [1.0, None, 3.0], "Int64", [1, None, 3]),
        ("null", [None, None], "Int64", [None, None]),
        ("null", [None, None], "boolean", [None, None]),
        ("int8", [0, 1, None], "boolean", [False, True, None]),
    ],
)
def test_a_column_another_tool_stored_in_another_type_reads_back_as_its_kind(
    tmp_path, stored, values, kind, expected
):
    # A run table rewritten by another tool (R's arrow writes int32; pandas without its
    # metadata writes a nullable integer as double) still reads back in its saved kind.
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "table.parquet"
    pq.write_table(pa.table({"a": pa.array(values, type=getattr(pa, stored)())}), path)
    back = read_parquet(path, (PlainColumn(name="a", kind=kind),))
    assert_frame_equal(back, pd.DataFrame({"a": pd.array(expected, dtype=kind)}))


@pytest.mark.parametrize(
    "values",
    [pd.Series([1, None, 2], dtype=object), pd.Series(["1", None, "2"], dtype="string")],
    ids=["object values", "string dtype"],
)
def test_a_text_column_reads_back_as_numpy_text_whatever_its_values(values):
    # pandas 2.2 restores a text column as object values, as stored: a label column another
    # tool rewrote as integers still reads back as text.
    out = numpy_column(pd.DataFrame({"a": values}), PlainColumn(name="a", kind="text"))
    assert out.dtype == object
    assert out.tolist() == ["1", None, "2"]


def test_pyarrow_backed_text_reads_back_as_text(tmp_path):
    pa = pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"t": pd.Series(["a", None], dtype=pd.ArrowDtype(pa.string()))})
    columns, back = _round_trip(frame, tmp_path)
    assert columns == (PlainColumn(name="t", kind="text"),)
    assert back["t"].tolist()[0] == "a"
    assert back["t"].isna().tolist() == [False, True]
    assert frame_hash(back) == frame_hash(frame)


@pytest.mark.skipif(os.name == "nt", reason="':' cannot appear in a Windows file name")
def test_a_relative_path_with_a_colon_is_a_file_not_a_uri(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    columns = write_parquet(pd.DataFrame({"a": [1.0]}), "run:1.parquet")
    assert (tmp_path / "run:1.parquet").is_file()
    assert read_parquet("run:1.parquet", columns)["a"].tolist() == [1.0]


# A fixed offset whose name is no time zone pandas can look up again.
_UNNAMED_ZONE = dt.timezone(dt.timedelta(hours=1), "Somewhere")


@pytest.mark.parametrize(
    "values",
    [
        pd.Series([pd.Timedelta("1s"), None]),
        pd.Series([1, "a"], dtype=object),
        pd.Series(pd.Categorical([1, 2])),
        pd.Series(pd.to_datetime(["2020-01-01"])).dt.tz_localize(_UNNAMED_ZONE),
    ],
    ids=["timedelta", "object-not-text", "category-not-text", "unnamed-zone"],
)
def test_a_column_no_kind_describes_is_refused_before_writing(tmp_path, values):
    path = tmp_path / "table.parquet"
    with pytest.raises(TypeError, match=re.escape(f"column 'x' holds {values.dtype} values")):
        write_parquet(pd.DataFrame({"x": values}), path)
    assert not path.exists()


def test_a_column_name_that_is_not_text_is_refused(tmp_path):
    path = tmp_path / "table.parquet"
    with pytest.raises(TypeError, match=re.escape("column name 0 is not text")):
        write_parquet(pd.DataFrame({0: [1.0]}), path)
    assert not path.exists()


def _append_a_byte(data: bytes) -> bytes:
    # The file no longer ends with b"PAR1", so pyarrow finds no footer (ArrowInvalid).
    return data + b"\x00"


def _overwrite_the_footer(data: bytes) -> bytes:
    # A parquet file ends with its footer, the footer's length in 4 bytes and b"PAR1".
    # Garbling the footer's start keeps the end intact, so pyarrow finds the footer but
    # cannot decode it (OSError).
    start = len(data) - 8 - int.from_bytes(data[-8:-4], "little")
    return data[:start] + b"\xff" * 16 + data[start + 16 :]


def test_a_text_value_damaged_into_bytes_that_are_not_utf8_raises_naming_the_file(tmp_path):
    # pyarrow writes no page checksums, so the file still reads; decoding the value fails.
    path = tmp_path / "table.parquet"
    columns = write_parquet(pd.DataFrame({"t": ["soundscape-marker"]}), path)
    data = path.read_bytes()
    assert b"soundscape-marker" in data  # stored as written, not compressed away
    # The first copy is the stored value; later copies are the column statistics.
    path.write_bytes(data.replace(b"soundscape-marker", b"soundscape\xffmarker", 1))
    with pytest.raises(FileFormatError, match=re.escape(repr(str(path)))) as err:
        read_parquet(path, columns)
    assert "changed or damaged" in err.value.hint


@pytest.mark.parametrize("damage", [_append_a_byte, _overwrite_the_footer])
def test_reading_a_damaged_file_raises_a_file_format_error_naming_it(tmp_path, damage):
    path = tmp_path / "table.parquet"
    columns = write_parquet(pd.DataFrame({"a": [1.0, 2.0]}), path)
    path.write_bytes(damage(path.read_bytes()))
    with pytest.raises(FileFormatError, match=re.escape(repr(str(path)))) as err:
        read_parquet(path, columns)
    assert "changed or damaged" in err.value.hint


def test_reading_refuses_a_file_whose_columns_differ_from_the_kinds(tmp_path):
    path = tmp_path / "table.parquet"
    write_parquet(pd.DataFrame({"a": [1.0]}), path)
    with pytest.raises(FileFormatError, match=re.escape(repr(str(path)))):
        read_parquet(path, (PlainColumn(name="b", kind="float64"),))
