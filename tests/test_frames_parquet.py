"""Tests for the parquet writer and reader of the frame boundary and their column kinds."""

from __future__ import annotations

import datetime as dt
import gc
import math
import os
import re
import tempfile
import threading
import weakref
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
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
    # Exact, with no tolerance: parquet stores float64 bit for bit.
    assert_frame_equal(back, expected, check_dtype=True, check_exact=True)
    # A null text cell stays a null, never the text "None" (what astype(str) gives on 2.2).
    assert back["o"].isna().tolist() == [False, True, False]
    assert back["s"].isna().tolist() == [False, True, False]


def test_the_frame_hash_survives_writing_and_reading(tmp_path):
    frame = _mixed()
    _, back = _round_trip(frame, tmp_path)
    assert frame_hash(back) == frame_hash(frame)


_FLOAT64 = np.finfo(np.float64)
_SMALLEST_SUBNORMAL = 5e-324  # 2**-1074, the float64 next above zero


# st.floats() draws every float64, NaN, infinities, subnormals and -0.0 among them; the
# example holds each of those edges at once, with the smallest normal value and the largest
# and most negative finite ones.
@given(st.lists(st.floats(), max_size=30))
@example(
    [
        math.nan,
        -0.0,
        0.0,
        _SMALLEST_SUBNORMAL,
        -_SMALLEST_SUBNORMAL,
        float(_FLOAT64.tiny),
        float(_FLOAT64.max),
        float(_FLOAT64.min),
        math.inf,
        -math.inf,
    ]
)
@settings(deadline=None)  # per-example file I/O
def test_float64_values_read_back_bit_for_bit(values):
    frame = pd.DataFrame({"f": np.array(values, dtype=np.float64)})
    # A temporary directory per example: hypothesis cannot share a function-scoped tmp_path.
    with tempfile.TemporaryDirectory() as folder:
        _, back = _round_trip(frame, Path(folder))
    written = frame["f"].to_numpy()
    read = back["f"].to_numpy()
    assert read.dtype == np.float64
    # pyarrow writes a NaN as a null, which reads back as NaN in the same place but not with
    # the NaN's own sign and payload bits; every other value keeps its bits.
    nan = np.isnan(written)
    assert np.isnan(read).tolist() == nan.tolist()
    assert read[~nan].tobytes() == written[~nan].tobytes()
    assert frame_hash(back) == frame_hash(frame)


@given(st.lists(st.one_of(st.none(), st.integers(-(2**63), 2**63 - 1)), max_size=30))
@example([2**53 + 1, None, -(2**53) - 1, -(2**63), 2**63 - 1])
@settings(deadline=None)  # per-example file I/O
def test_int64_values_and_nulls_read_back_exactly(values):
    # Beyond 2**53 not every integer is a float64, so a path through float64 would change it.
    frame = pd.DataFrame({"i": pd.array(values, dtype="Int64")})
    with tempfile.TemporaryDirectory() as folder:
        _, back = _round_trip(frame, Path(folder))
    assert back["i"].dtype == pd.Int64Dtype()
    assert [None if value is pd.NA else int(value) for value in back["i"].array] == values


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
    # Exact, with no tolerance: parquet stores int64 and booleans as written.
    assert_frame_equal(back, expected, check_dtype=True, check_exact=True)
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


_ZONED = DatetimeColumn(name="a", kind="datetime64", unit="us", zone="Europe/London")
_NAIVE = DatetimeColumn(name="a", kind="datetime64", unit="us", zone="")
# 2020-06-01 07:00 UTC in nanoseconds since the epoch: read in the kind's microseconds
# instead, it lands in the year 52386.
_EPOCH_NANOSECONDS = 1_590_994_800_000_000_000


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        pytest.param(["x", None, "y"], PlainColumn(name="a", kind="float64"), id="text-as-float64"),
        pytest.param(["x", None, "y"], PlainColumn(name="a", kind="Int64"), id="text-as-Int64"),
        pytest.param(["x", None, "y"], PlainColumn(name="a", kind="boolean"), id="text-as-boolean"),
        pytest.param([math.inf, None], PlainColumn(name="a", kind="Int64"), id="infinity-as-Int64"),
        pytest.param(
            [[True], [False]], PlainColumn(name="a", kind="boolean"), id="lists-as-boolean"
        ),
        # Integers and text carry no unit or zone of their own, so a datetime kind cannot
        # take them, with or without a null among them.
        pytest.param([_EPOCH_NANOSECONDS, None], _ZONED, id="epoch-integers-as-zoned-datetime64"),
        pytest.param([_EPOCH_NANOSECONDS // 1000, 1], _NAIVE, id="epoch-integers-as-datetime64"),
        pytest.param(["2020-06-01 08:00", None], _NAIVE, id="text-as-datetime64"),
    ],
)
def test_a_column_whose_values_cannot_take_its_kind_raises_naming_the_file(tmp_path, values, kind):
    # Another tool rewrote the table in types its recorded kinds no longer describe: the
    # values cannot be restored, which reads as a changed file, never as a bare error.
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "table.parquet"
    pq.write_table(pa.table({"a": pa.array(values)}), path)
    with pytest.raises(FileFormatError, match=re.escape(repr(str(path)))) as err:
        read_parquet(path, (kind,))
    assert "changed or damaged" in err.value.hint


def test_timestamps_in_a_zone_no_tz_database_holds_raise_naming_the_file(tmp_path):
    # The zone is stored with the column, so a rewritten or damaged file can name one that
    # does not exist. pyarrow 16 fails on it as a KeyError (pytz's UnknownTimeZoneError),
    # later pyarrow as ArrowInvalid; either way it reads as a changed file.
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "table.parquet"
    when = pa.array([_EPOCH_NANOSECONDS // 1000, None], type=pa.timestamp("us", tz="Europe/Londoz"))
    pq.write_table(pa.table({"a": when}), path)
    with pytest.raises(FileFormatError, match=re.escape(repr(str(path)))) as err:
        read_parquet(path, (_ZONED,))
    assert "changed or damaged" in err.value.hint


def test_a_datetime_column_stored_in_another_unit_or_as_nulls_reads_back_in_its_kind(tmp_path):
    # Timestamps in another unit or zone convert to the kind's, and a column of only nulls
    # (which a tool may store without a type) is all NaT.
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "table.parquet"
    when = pa.array([_EPOCH_NANOSECONDS, None], type=pa.timestamp("ns", tz="UTC"))
    pq.write_table(pa.table({"when": when, "none": pa.nulls(2)}), path)
    kinds = (
        DatetimeColumn(name="when", kind="datetime64", unit="us", zone="Europe/London"),
        DatetimeColumn(name="none", kind="datetime64", unit="us", zone=""),
    )
    expected = pd.DataFrame(
        {
            "when": pd.Series(
                [pd.Timestamp("2020-06-01 08:00", tz="Europe/London"), None],
                dtype="datetime64[us, Europe/London]",
            ),
            "none": pd.Series([None, None], dtype="datetime64[us]"),
        }
    )
    assert_frame_equal(read_parquet(path, kinds), expected, check_dtype=True)


def test_a_missing_file_is_not_found_rather_than_damaged(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_parquet(tmp_path / "missing.parquet", (PlainColumn(name="a", kind="float64"),))


def test_running_out_of_memory_while_reading_is_not_reported_as_a_damaged_file(
    tmp_path, monkeypatch
):
    # The file is good and writing it again would not help, so the memory error reaches
    # the caller as pyarrow raised it. pyarrow's is a MemoryError and an ArrowException.
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "table.parquet"
    columns = write_parquet(pd.DataFrame({"a": [1.0]}), path)

    def out_of_memory(_parquet_file, *_args, **_kwargs):
        msg = "malloc of size 1073741824 failed"
        raise pa.ArrowMemoryError(msg)

    monkeypatch.setattr(pq.ParquetFile, "read", out_of_memory)
    with pytest.raises(pa.ArrowMemoryError, match="malloc of size 1073741824 failed"):
        read_parquet(path, columns)


def test_the_file_and_what_is_read_from_it_are_released_on_the_reading_thread(
    tmp_path, monkeypatch
):
    # pyarrow holds the opened file, and each buffer it reads through it, until it is done
    # with them. One it releases on an Arrow worker thread must take the GIL there, and an
    # interpreter that exits first never gives it: exit waits for the worker and hangs. So
    # pyarrow uses the file only on the thread that read, where a worker cannot be left
    # holding it (pyarrow 26 pre-buffers column chunks through it on its I/O pool unless
    # told not to), and every one is released there, before read_parquet returns or raises.
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    names = [f"c{i}" for i in range(30)]  # many column chunks, so many buffers per read
    good = tmp_path / "good.parquet"
    columns = write_parquet(pd.DataFrame({name: [1.0, None] for name in names}), good)
    mistyped = tmp_path / "mistyped.parquet"  # text where float64 was recorded
    pq.write_table(pa.table({name: pa.array(["x", None]) for name in names}), mistyped)
    used: list[tuple[str, int]] = []  # each attribute of the file pyarrow used, and the thread
    released: list[int] = []  # the thread that released each one
    unreleased: list[weakref.finalize] = []
    open_path = Path.open

    def on_release() -> None:
        released.append(threading.get_ident())

    def watched(thing: object) -> None:
        unreleased.append(weakref.finalize(thing, on_release))

    class Recording:
        """The opened file, recording the thread of each use of it and of each release.

        A release is of the file or of a buffer read through it. ``read`` records its own
        use; ``__getattr__`` records ``seek``, ``tell`` and every other attribute pyarrow
        looks up as it hands them over.
        """

        def __init__(self, handle):
            self._handle = handle
            watched(self)

        def read(self, *args):
            used.append(("read", threading.get_ident()))
            view = memoryview(self._handle.read(*args))
            watched(view)
            return view

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc):
            return self._handle.__exit__(*exc)

        def __getattr__(self, name):
            used.append((name, threading.get_ident()))
            return getattr(self._handle, name)

    monkeypatch.setattr(Path, "open", lambda self, *a, **k: Recording(open_path(self, *a, **k)))
    reader = threading.get_ident()
    for _ in range(20):
        read_parquet(good, columns)
        with pytest.raises(FileFormatError):
            read_parquet(mistyped, columns)
    gc.collect()
    assert {"read", "seek"} <= {name for name, _ in used}
    assert {thread for _, thread in used} == {reader}
    assert len(released) > 40  # the reads went through the recording file, buffers too
    assert not [finalizer for finalizer in unreleased if finalizer.alive]
    assert set(released) == {reader}


def test_reading_refuses_a_file_whose_columns_differ_from_the_kinds(tmp_path):
    path = tmp_path / "table.parquet"
    write_parquet(pd.DataFrame({"a": [1.0]}), path)
    with pytest.raises(FileFormatError, match=re.escape(repr(str(path)))):
        read_parquet(path, (PlainColumn(name="b", kind="float64"),))


@pytest.mark.parametrize("times", [1, 2], ids=["kinds-name-it-once", "kinds-repeat-it"])
def test_a_file_that_repeats_a_column_name_raises_naming_the_file(tmp_path, times):
    # write_parquet refuses a frame that repeats a column name, so a file that does was
    # rewritten by another tool, even when its recorded kinds were edited to repeat it too.
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "table.parquet"
    pq.write_table(pa.Table.from_arrays([pa.array([1.0]), pa.array([2.0])], names=["a", "a"]), path)
    with pytest.raises(FileFormatError, match=re.escape(repr(str(path)))):
        read_parquet(path, (PlainColumn(name="a", kind="float64"),) * times)
