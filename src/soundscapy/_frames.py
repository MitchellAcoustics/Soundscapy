"""The frame boundary: the only module that touches pandas and pyarrow.

pandas is the only frame library soundscapy accepts or returns (plan §4.10). A user's frame
enters through ``require_frame()``, which refuses anything else; columns leave as read-only
numpy arrays through ``columns_float()`` and ``column_text()``, and frames are built by
``with_columns()`` and ``new_frame()``. The column rules here decide what counts as a number,
a boolean or text, and so decide ``frame_hash``. ``column_kinds()`` names each column's saved
kind, ``write_parquet()`` and ``read_parquet()`` save a frame with those kinds and restore them
in the reader's own pandas; pyarrow is imported only inside the two.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_string_dtype,
)
from pydantic import Field, StrictBool, StrictStr

from soundscapy._model import FrozenModel
from soundscapy.errors import (
    CodingError,
    ColumnCollisionError,
    EncodingError,
    FileFormatError,
    MappingError,
)
from soundscapy.provenance import canonical_json, hash_bytes

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence

    import pyarrow as pa
    from numpy.typing import ArrayLike, DTypeLike, NDArray

__all__ = [
    "NUMPY_KINDS",
    "CategoryColumn",
    "ColumnKind",
    "DatetimeColumn",
    "PlainColumn",
    "TextTable",
    "array_kind",
    "bool_mask",
    "check_new_columns",
    "column_kinds",
    "column_text",
    "column_values",
    "columns_float",
    "float_column",
    "frame_hash",
    "gather_rows",
    "new_frame",
    "numpy_column",
    "read_parquet",
    "read_text_table",
    "readonly_copy",
    "require_frame",
    "take_rows",
    "with_columns",
    "write_parquet",
]

_CONVERT_MESSAGE: Final = "only pandas DataFrames are accepted; convert with .to_pandas() first"
_LAZY_MESSAGE: Final = "lazy frames are not accepted; call .collect().to_pandas() first"
_CONVERTIBLE: Final = frozenset({"polars", "pyarrow"})
_QUIET_NAN: Final = np.uint64(0x7FF8000000000000)
_NULL_TEXT: Final = struct.pack("<Q", 0xFFFFFFFFFFFFFFFF)


def readonly_copy(values: ArrayLike, dtype: DTypeLike | None = None) -> NDArray[Any]:
    """Return a read-only copy of an array.

    Parameters
    ----------
    values : array-like
        The values to copy.
    dtype : numpy dtype, optional
        The dtype of the copy; that of ``values`` when omitted.

    Returns
    -------
    numpy.ndarray
        A new array that does not share memory with ``values``, with writing disabled.
    """
    out = np.array(values, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def require_frame(obj: object) -> pd.DataFrame:
    """Return ``obj`` if it is a pandas ``DataFrame`` soundscapy can read.

    Parameters
    ----------
    obj : object
        The frame to check.

    Returns
    -------
    pandas.DataFrame
        ``obj`` itself; it is not copied.

    Raises
    ------
    TypeError
        If ``obj`` is not a pandas ``DataFrame``. A polars or Arrow table gets a message
        naming ``.to_pandas()``, and a polars ``LazyFrame`` one naming ``.collect()`` first.
    ColumnCollisionError
        If two columns of ``obj`` share a name.
    """
    if not isinstance(obj, pd.DataFrame):
        # Detected by the type's module, so neither library is imported.
        module = type(obj).__module__
        if module.startswith("polars.lazyframe"):
            raise TypeError(_LAZY_MESSAGE)
        if module.partition(".")[0] in _CONVERTIBLE:
            raise TypeError(_CONVERT_MESSAGE)
        msg = f"expected a pandas DataFrame, got {type(obj).__name__}"
        raise TypeError(msg)
    if obj.columns.has_duplicates:
        names = sorted({str(n) for n, k in Counter(obj.columns).items() if k > 1})
        msg = f"the frame has duplicate column names: {', '.join(map(repr, names))}"
        raise ColumnCollisionError(msg)
    return obj


def _column(frame: pd.DataFrame, name: Hashable) -> pd.Series:
    """Return a column, raising a soundscapy error when it is missing."""
    if name not in frame.columns:
        msg = f"column {name!r} is not in the frame; it has {list(frame.columns)}"
        raise MappingError(msg)
    return frame[name]


def _is_number(series: pd.Series) -> bool:
    """Whether a column holds numbers: integer or float, numpy or nullable, never boolean.

    pandas' own dtype predicates decide, so nullable and Arrow-backed integer and float
    dtypes count as numbers too.
    """
    dtype = series.dtype
    return not is_bool_dtype(dtype) and (is_integer_dtype(dtype) or is_float_dtype(dtype))


def _float_values(series: pd.Series) -> NDArray[np.float64]:
    """Return a numeric column as a fresh float64 array, every null and NaN as NaN."""
    return series.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)


def columns_float(frame: pd.DataFrame, names: Sequence[str]) -> NDArray[np.float64]:
    """Read numeric columns as a float64 matrix.

    Parameters
    ----------
    frame : pandas.DataFrame
        A frame from ``require_frame()`` or read by soundscapy.
    names : sequence of str
        The columns to read, in order.

    Returns
    -------
    numpy.ndarray
        A read-only copy of shape ``(n_rows, len(names))``; null and NaN are both NaN.

    Raises
    ------
    CodingError
        If a column is boolean, text or of any other non-numeric type; text must be coded.
    MappingError
        If a column is not in the frame.
    """
    out = np.empty((len(frame), len(names)), dtype=np.float64)
    for index, name in enumerate(names):
        series = _column(frame, name)
        if not _is_number(series):
            msg = (
                f"column {name!r} holds {series.dtype} values, not numbers; "
                "text and boolean columns must be coded first"
            )
            raise CodingError(msg)
        out[:, index] = _float_values(series)
    out.setflags(write=False)
    return out


def float_column(frame: pd.DataFrame, name: str) -> NDArray[np.float64] | None:
    """Read a column as float64 if its dtype is a float dtype, else return ``None``.

    Parameters
    ----------
    frame : pandas.DataFrame
        A frame from ``require_frame()`` or read by soundscapy.
    name : str
        The column to read.

    Returns
    -------
    numpy.ndarray or None
        A read-only float64 copy, null as NaN, for a numpy or nullable float column;
        ``None`` for any other dtype, integer included.

    Raises
    ------
    MappingError
        If the column is not in the frame.
    """
    series = _column(frame, name)
    if not is_float_dtype(series.dtype):
        return None
    out = _float_values(series)
    out.setflags(write=False)
    return out


def _value_text(value: object) -> str:
    """Return the text of one non-null value."""
    if isinstance(value, str):
        return value
    if isinstance(value, pd.Timestamp):
        return value.replace(nanosecond=0).isoformat()
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    return str(value)


def _values(series: pd.Series) -> list[object | None]:
    """Return each value in its Python form, with ``None`` for a null."""
    null = series.isna().to_list()
    return [
        None if is_null else value for value, is_null in zip(series.to_list(), null, strict=True)
    ]


def _objects(series: pd.Series) -> NDArray[np.object_]:
    """Return a column as a new object array of its own values, with ``None`` for a null.

    For a column of ``str`` and nulls, these are the texts ``_texts()`` gives, found at once.
    """
    out = series.to_numpy(dtype=object, copy=True)
    out[series.isna().to_numpy(dtype=np.bool_)] = None
    return out


def column_values(frame: pd.DataFrame, name: Hashable) -> list[object | None]:
    """Read one column as Python values.

    Parameters
    ----------
    frame : pandas.DataFrame
        A frame from ``require_frame()`` or read by soundscapy.
    name : hashable
        The column's name, as the frame holds it; it need not be text.

    Returns
    -------
    list
        One value per row, each in the Python form ``Series.to_list()`` gives it, with
        ``None`` for every null (``None``, NaN, ``pd.NA`` or ``NaT``).

    Raises
    ------
    MappingError
        If the column is not in the frame.
    """
    return _values(_column(frame, name))


def _texts(series: pd.Series) -> list[str | None]:
    """Return each value's text, with ``None`` for a null."""
    return [None if value is None else _value_text(value) for value in _values(series)]


def column_text(frame: pd.DataFrame, name: str) -> NDArray[np.object_]:
    """Read one column as text.

    Text comes from each value's Python form: ``str`` as is, datetimes, dates and times
    truncated to whole microseconds and written by ``isoformat()``, anything else by
    ``str()``.

    Parameters
    ----------
    frame : pandas.DataFrame
        A frame from ``require_frame()`` or read by soundscapy.
    name : str
        The column to read.

    Returns
    -------
    numpy.ndarray
        A read-only object array of Python ``str``, with nulls as ``""``.

    Raises
    ------
    MappingError
        If the column is not in the frame.
    """
    texts = _texts(_column(frame, name))
    out = np.empty(len(texts), dtype=object)
    out[:] = ["" if text is None else text for text in texts]
    out.setflags(write=False)
    return out


def _added_column(
    values: NDArray[Any], valid: NDArray[np.bool_] | None, index: pd.Index
) -> pd.Series:
    """Build one added column, null where ``valid`` is False.

    A float column holds NaN for a null and an integer column becomes ``float64`` with NaN.
    A boolean column is always the nullable ``"boolean"`` dtype, with ``pd.NA`` for a null,
    so it filters rows whether or not any is null. Any other column is text in pandas'
    default text dtype, NaN for a null.
    """
    kind = values.dtype.kind
    if kind == "b":
        flags = pd.Series(pd.array(values, dtype="boolean"), index=index)
        return flags if valid is None else flags.mask(~valid)
    if kind == "f":
        column = pd.Series(values, index=index, dtype=np.float64, copy=True)
    elif kind in "iu":
        column = pd.Series(values, index=index, dtype=np.int64, copy=True)
    else:
        column = pd.Series(values, index=index, dtype=str, copy=True)
    return column if valid is None or valid.all() else column.where(valid)


def with_columns(
    frame: pd.DataFrame,
    columns: Mapping[str, NDArray[Any]],
    *,
    valid: NDArray[np.bool_] | None = None,
) -> pd.DataFrame:
    """Return a copy of a frame with columns added.

    Parameters
    ----------
    frame : pandas.DataFrame
        The user's frame; it is not changed.
    columns : mapping of str to numpy.ndarray
        The new columns, each with one value per row.
    valid : numpy.ndarray of bool, optional
        Rows where this is False are null in every added column: NaN in a float or text
        column, and a masked integer column becomes ``float64``. Added boolean columns
        always use the nullable ``"boolean"`` dtype, with ``pd.NA`` for a null, so they
        serve as filter masks and their dtype does not depend on the data.

    Returns
    -------
    pandas.DataFrame
        A new frame with the added columns last; it keeps ``frame``'s index.

    Raises
    ------
    TypeError
        If ``frame`` is not a pandas ``DataFrame``.
    ColumnCollisionError
        If a new column's name is already in the frame.
    ValueError
        If a column or ``valid`` does not have one value per row.
    """
    frame = require_frame(frame)
    n_rows = len(frame)
    check_new_columns(frame, columns)
    sized = {f"column {name!r}": values for name, values in columns.items()}
    if valid is not None:
        sized["valid"] = valid
    for label, values in sized.items():
        if len(values) != n_rows:
            msg = f"{label} has {len(values)} values; the frame has {n_rows} rows"
            raise ValueError(msg)
    added = {name: _added_column(values, valid, frame.index) for name, values in columns.items()}
    return frame.assign(**added)


def check_new_columns(frame: pd.DataFrame, names: Iterable[str]) -> None:
    """Refuse to add a column whose name is already in a frame.

    Parameters
    ----------
    frame : pandas.DataFrame
        The frame the columns would be added to.
    names : iterable of str
        The names of the columns to add.

    Raises
    ------
    ColumnCollisionError
        If any of ``names`` is already a column of ``frame``; the message lists them.
    """
    clashes = [name for name in names if name in frame.columns]
    if clashes:
        msg = f"columns {clashes} are already in the frame; rename or drop them first"
        raise ColumnCollisionError(msg)


def gather_rows(
    frame: pd.DataFrame, rows: NDArray[np.intp], *, one_null: bool = False
) -> pd.DataFrame:
    """Return the rows of a frame at the given positions, a null row for each ``-1``.

    The frame's numpy boolean and integer columns come out as pandas' nullable
    ``"boolean"`` and ``"Int64"`` dtypes, whether or not any row is null, so their dtype
    does not depend on the data: gathering a null row would otherwise turn a numpy boolean
    column into object (``True``, ``False`` and NaN), which ``write_parquet()`` refuses,
    and an integer column into float64, which cannot hold every integer exactly. Every
    other column keeps its dtype, with NaN in a float64 column.

    Parameters
    ----------
    frame : pandas.DataFrame
        The frame; it is not changed, and its index is ignored.
    rows : numpy.ndarray of intp
        For each output row, the position of the frame row it takes, or ``-1`` for a null
        row; a position may repeat.
    one_null : bool, optional
        Whether every null of an object column becomes ``None``; false by default. On
        pandas 2.2 a text column is of object dtype, and a null row holds NaN beside any
        ``None`` of the frame's own. Parquet stores one null, read back as ``None``, so with
        ``one_null`` the gathered frame holds that one null too, and equals itself saved
        and read back.

    Returns
    -------
    pandas.DataFrame
        A new frame with one row per entry of ``rows`` and a ``RangeIndex``.
    """
    nullable = {
        name: "boolean" if dtype.kind == "b" else "Int64"
        for name, dtype in frame.dtypes.items()
        if isinstance(dtype, np.dtype) and dtype.kind in "biu"
    }
    # -1 is not a label of the fresh RangeIndex, so reindexing gives a null row.
    out = frame.astype(nullable).reset_index(drop=True).reindex(rows)
    if one_null:
        for name, dtype in out.dtypes.items():
            if isinstance(dtype, np.dtype) and dtype.kind == "O":
                out[name] = out[name].where(out[name].notna(), None)
    return out.reset_index(drop=True)


def bool_mask(mask: ArrayLike, n: int) -> NDArray[np.bool_]:
    """Check that ``mask`` is a boolean array with ``n`` entries and return it as one.

    Parameters
    ----------
    mask : array-like of bool
        One entry per row.
    n : int
        The number of rows.

    Returns
    -------
    numpy.ndarray of bool
        ``mask`` as a boolean array; an empty mask of any dtype is accepted.

    Raises
    ------
    ValueError
        If ``mask`` does not have shape ``(n,)`` or is not boolean.
    """
    array = np.asarray(mask)
    if array.shape != (n,) or (array.size and array.dtype != np.bool_):
        msg = f"mask must be a boolean array of shape ({n},), got {array.dtype} {array.shape}"
        raise ValueError(msg)
    return array.astype(np.bool_)


def take_rows(frame: pd.DataFrame, mask: ArrayLike) -> pd.DataFrame:
    """Return the rows of a frame where ``mask`` is true, in order, with a fresh index.

    Parameters
    ----------
    frame : pandas.DataFrame
        The frame; it is not changed.
    mask : array-like of bool
        One entry per row.

    Returns
    -------
    pandas.DataFrame
        A copy of the chosen rows with a ``RangeIndex``, so a selected survey's data looks
        like a fresh read.

    Raises
    ------
    TypeError
        If ``frame`` is not a pandas ``DataFrame``.
    ValueError
        If ``mask`` is not a boolean array with one entry per row.
    """
    frame = require_frame(frame)
    return frame.loc[bool_mask(mask, len(frame))].reset_index(drop=True)


def new_frame(columns: Mapping[str, NDArray[Any]]) -> pd.DataFrame:
    """Build a pandas frame from columns.

    Parameters
    ----------
    columns : mapping of str to numpy.ndarray
        The columns, each of the same length.

    Returns
    -------
    pandas.DataFrame
        A new frame; it owns copies of the arrays.
    """
    return pd.DataFrame({name: np.array(values, copy=True) for name, values in columns.items()})


@dataclass(frozen=True)
class TextTable:
    """A delimited text file read with every cell as text.

    Parameters
    ----------
    frame : pandas.DataFrame
        One row per non-blank record; every cell is a Python ``str``.
    row_numbers : numpy.ndarray of int64
        Each row's physical record number in the file, the header being record 1;
        read-only. Skipped blank records keep their numbers out of use.
    n_blank : int
        How many blank records were skipped.
    delimiter : str
        The delimiter the file was read with.
    encoding : str
        The encoding the file was decoded with.
    """

    frame: pd.DataFrame
    row_numbers: NDArray[np.int64]
    n_blank: int
    delimiter: str
    encoding: str


def read_text_table(path: str | os.PathLike[str], *, encoding: str, delimiter: str) -> TextTable:
    """Read a delimited text file with every cell as text.

    The first record is the header. A record whose cells are all empty after stripping is
    skipped and counted. A record with fewer cells than the header is padded with ``""``.

    Parameters
    ----------
    path : str or os.PathLike
        The file to read.
    encoding : str
        The text encoding, for example ``"utf-8-sig"`` or ``"cp1252"``.
    delimiter : str
        The single-character field delimiter.

    Returns
    -------
    TextTable
        The records with their record numbers.

    Raises
    ------
    EncodingError
        If the file cannot be decoded with ``encoding``.
    FileFormatError
        If the file has no header, the header repeats a name, a record has more cells
        than the header, or the CSV parser rejects a record (for example a field longer
        than ``csv.field_size_limit()``).
    """
    records: list[list[str]] = []
    try:
        with Path(path).open(encoding=encoding, newline="") as handle:
            records.extend(csv.reader(handle, delimiter=delimiter))
    except csv.Error as err:
        # The failing record is the one after the last record read; the header is 1.
        msg = f"record {len(records) + 1} of {os.fspath(path)!r} cannot be parsed: {err}"
        raise FileFormatError(msg) from err
    except UnicodeDecodeError as err:
        msg = f"{os.fspath(path)!r} cannot be decoded as {encoding}: {err.reason}"
        raise EncodingError(
            msg, hint='pass an explicit encoding, such as encoding="cp1252"'
        ) from err
    if not records or _is_blank(records[0]):
        msg = f"{os.fspath(path)!r} has no header record"
        raise FileFormatError(msg)
    header = records[0]
    repeated = sorted(name for name, count in Counter(header).items() if count > 1)
    if repeated:
        msg = f"the header of {os.fspath(path)!r} repeats {', '.join(map(repr, repeated))}"
        raise FileFormatError(msg)
    rows, numbers = [], []
    for number, record in enumerate(records[1:], start=2):
        if _is_blank(record):
            continue
        if len(record) > len(header):
            msg = (
                f"record {number} of {os.fspath(path)!r} has {len(record)} cells; "
                f"the header has {len(header)}"
            )
            raise FileFormatError(msg)
        rows.append(record + [""] * (len(header) - len(record)))
        numbers.append(number)
    return TextTable(
        frame=pd.DataFrame(rows, columns=header, dtype=object),
        row_numbers=readonly_copy(numbers, np.int64),
        n_blank=len(records) - 1 - len(rows),
        delimiter=delimiter,
        encoding=encoding,
    )


def _is_blank(record: Sequence[str]) -> bool:
    return all(not cell.strip() for cell in record)


# --- Parquet with column kinds ------------------------------------------------------------------
# A parquet file does not bring text and datetime dtypes back the same way on pandas 2.2 and
# pandas 3, so each saved column records its kind, and the reader rebuilds the column from the
# kind in its own pandas. A kind names one dtype per sort of value; ``str(dtype)`` would not do,
# because it differs between pandas versions.

PlainKind = Literal["float64", "Int64", "boolean", "text"]
"""The kinds of ``PlainColumn``."""


class PlainColumn(FrozenModel):
    """A saved column whose kind alone says how to read it back.

    Attributes
    ----------
    name : str
        The column's name.
    kind : {"float64", "Int64", "boolean", "text"}
        ``"float64"``: any float column, read back as numpy ``float64`` with NaN for a null.
        ``"Int64"``: any integer column, numpy or nullable, read back as pandas ``Int64``.
        ``"boolean"``: a numpy or nullable boolean column, read back as pandas ``boolean``.
        ``"text"``: a column of ``str`` values, of object or a pandas string dtype, read back
        in the reader's pandas' own text dtype (object on pandas 2.2, ``str`` on pandas 3),
        nulls kept as nulls.
    """

    name: StrictStr
    kind: PlainKind


class CategoryColumn(FrozenModel):
    """A saved categorical column of text categories.

    Attributes
    ----------
    name : str
        The column's name.
    kind : {"category"}
        The tag of this kind.
    categories : tuple of str
        Every category, in order, including any no row uses.
    ordered : bool
        Whether the categories are ordered.
    """

    name: StrictStr
    kind: Literal["category"]
    categories: tuple[StrictStr, ...]
    ordered: StrictBool


class DatetimeColumn(FrozenModel):
    """A saved datetime column.

    Attributes
    ----------
    name : str
        The column's name.
    kind : {"datetime64"}
        The tag of this kind.
    unit : {"s", "ms", "us", "ns"}
        The resolution of the column's dtype.
    zone : str
        The time zone, for example ``"Europe/London"`` or ``"UTC"``; ``""`` for a column
        without one.
    """

    name: StrictStr
    kind: Literal["datetime64"]
    unit: Literal["s", "ms", "us", "ns"]
    zone: StrictStr


ColumnKind = Annotated[PlainColumn | CategoryColumn | DatetimeColumn, Field(discriminator="kind")]
"""A saved column's name and kind, told apart by ``kind`` when read from a file."""

_DTYPE_KINDS: Final = frozenset({"float64", "Int64", "boolean"})
"""The kinds whose name is also the pandas dtype a column of that kind is written in."""
NUMPY_KINDS: Final = frozenset({"boolean", "float64", "text"})
"""The kinds of a bool, float64 or text numpy array, which ``numpy_column`` reads back as it was."""
_DAMAGED_HINT: Final = "the file was changed or damaged after it was written; write it again"


def _holds_text(series: pd.Series) -> bool:
    """Whether every non-null value of a column is a ``str``."""
    if isinstance(series.dtype, pd.StringDtype):
        return True
    # pandas' own scan answers at once for the usual columns; "mixed" is not a refusal,
    # since it is also the answer for str beside NaT, which counts as a null here.
    if pd.api.types.infer_dtype(series, skipna=True) in {"string", "empty"}:
        return True
    return all(isinstance(value, str) for value in series.dropna().to_list())


def _plain_kind(series: pd.Series) -> PlainKind | None:
    """Return the plain kind of a column, or ``None`` if it has none."""
    dtype = series.dtype
    if is_bool_dtype(dtype):
        return "boolean"
    if is_integer_dtype(dtype):
        return "Int64"
    if is_float_dtype(dtype):
        return "float64"
    # Object columns of str, both StringDtype storages and pyarrow-backed strings.
    if is_string_dtype(dtype) and _holds_text(series):
        return "text"
    return None


def _zone_reads_back(dtype: pd.DatetimeTZDtype) -> bool:
    """Whether the text of a dtype's time zone names that zone again in this pandas."""
    try:
        return pd.DatetimeTZDtype(unit=dtype.unit, tz=str(dtype.tz)) == dtype
    except (KeyError, ValueError):  # pytz and zoneinfo's errors for a zone they do not know
        return False


def _column_kind(name: object, series: pd.Series) -> ColumnKind:
    """Return the kind of one column, or raise ``TypeError`` if no kind describes it."""
    if not isinstance(name, str):
        msg = f"column name {name!r} is not text; a saved table's column names must be text"
        raise TypeError(msg)
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        categories = dtype.categories.to_list()
        if all(isinstance(category, str) for category in categories):
            return CategoryColumn(
                name=name,
                kind="category",
                categories=tuple(categories),
                ordered=bool(dtype.ordered),
            )
    elif isinstance(dtype, pd.DatetimeTZDtype):
        if _zone_reads_back(dtype):
            return DatetimeColumn(
                name=name, kind="datetime64", unit=series.dt.unit, zone=str(dtype.tz)
            )
    elif isinstance(dtype, np.dtype) and dtype.kind == "M":  # numpy datetime64, no zone
        return DatetimeColumn(name=name, kind="datetime64", unit=series.dt.unit, zone="")
    else:
        kind = _plain_kind(series)
        if kind is not None:
            return PlainColumn(name=name, kind=kind)
    msg = (
        f"column {name!r} holds {dtype} values, which no saved column kind describes; "
        "a saved column holds numbers, booleans, text, text categories or datetimes, "
        "naive or in a time zone pandas can look up by name"
    )
    raise TypeError(msg)


def column_kinds(frame: pd.DataFrame) -> tuple[ColumnKind, ...]:
    """Return the kind ``write_parquet`` saves each column of a frame as.

    For example a numpy or nullable boolean column is ``"boolean"``, any float column
    ``"float64"``, any integer column ``"Int64"`` and a column of ``str`` ``"text"``. Only a
    column built from a numpy array whose kind is one of ``NUMPY_KINDS`` reads back as that
    array (see ``numpy_column``).

    Parameters
    ----------
    frame : pandas.DataFrame
        The frame; it is not changed.

    Returns
    -------
    tuple of PlainColumn, CategoryColumn or DatetimeColumn
        One kind per column, in column order; ``write_parquet`` and ``read_parquet`` take
        them.

    Raises
    ------
    TypeError
        If ``frame`` is not a pandas ``DataFrame``, a column name is not text, or a column
        is of a dtype no kind describes: for example timedelta, period, an object column
        holding anything but ``str``, categories that are not text, or a time zone whose
        name pandas cannot look up again.
    ColumnCollisionError
        If two columns share a name.
    """
    frame = require_frame(frame)
    return tuple(_column_kind(name, frame[name]) for name in frame.columns)


def write_parquet(
    frame: pd.DataFrame,
    path: str | os.PathLike[str],
    kinds: Sequence[ColumnKind] | None = None,
) -> tuple[ColumnKind, ...]:
    """Write a frame to a parquet file and return each column's kind.

    Every column's kind is decided before anything is written. Numeric and boolean columns
    are written in the dtype their kind reads back as, so a numpy integer column comes back
    as ``Int64`` and a numpy boolean column as ``boolean``; ``frame_hash`` does not change.
    The index is not written: the frame read back has a ``RangeIndex``.

    Parameters
    ----------
    frame : pandas.DataFrame
        The frame to write; it is not changed.
    path : str or os.PathLike
        The file to write; an existing file is replaced.
    kinds : sequence of PlainColumn, CategoryColumn or DatetimeColumn, optional
        The kinds ``column_kinds(frame)`` returned, when the caller already holds them;
        left out, they are decided here.

    Returns
    -------
    tuple of PlainColumn, CategoryColumn or DatetimeColumn
        One kind per column, in column order; ``read_parquet`` needs them.

    Raises
    ------
    TypeError, ColumnCollisionError
        As ``column_kinds`` raises them, when ``kinds`` is left out.
    """
    columns = column_kinds(frame) if kinds is None else tuple(kinds)
    import pyarrow as pa
    import pyarrow.parquet as pq

    written = frame.astype(
        {column.name: column.kind for column in columns if column.kind in _DTYPE_KINDS}
    )
    table = pa.Table.from_pandas(written, preserve_index=False)
    # A file object, not a path string: pyarrow reads "a:b.parquet" as a URI, and the
    # handle is closed before returning, which a later replace on Windows needs.
    with Path(path).open("wb") as sink:
        pq.write_table(table, sink)
    return columns


def array_kind(name: str, values: NDArray[Any]) -> ColumnKind:
    """Return the kind ``write_parquet`` saves a numpy array as, put in a frame by ``new_frame``.

    For example a bool array is ``"boolean"``, a float array ``"float64"`` and an object
    array of ``str`` ``"text"``, the three kinds that read back as the array they were
    (see ``numpy_column``); an integer array is ``"Int64"`` and a datetime64 array
    ``"datetime64"``.

    Parameters
    ----------
    name : str
        The column's name.
    values : numpy.ndarray
        The column's values.

    Returns
    -------
    PlainColumn, CategoryColumn or DatetimeColumn
        The kind ``write_parquet`` returns for the column.

    Raises
    ------
    TypeError
        If no saved column kind describes the array, as ``write_parquet`` raises it.
    """
    return _column_kind(name, new_frame({name: values})[name])


def _restored(column: pa.ChunkedArray, kind: ColumnKind) -> ArrayLike:
    """Rebuild one column from its parquet values and its kind."""
    import pyarrow as pa

    # Text and categories are built from Python values: a value damaged into bytes that are
    # not UTF-8 then fails to decode (UnicodeDecodeError), which read_parquet reports as a
    # damaged file.
    if isinstance(kind, CategoryColumn):
        return pd.Categorical(
            column.to_pylist(), categories=list(kind.categories), ordered=kind.ordered
        )
    if isinstance(kind, DatetimeColumn):
        # Only timestamps carry a unit and a zone to convert from; anything else would be
        # guessed at. Integers would be read in the kind's unit (epoch nanoseconds read as
        # microseconds land in the year 52386, which frame_hash cannot take) and text
        # parsed as dates.
        if not (pa.types.is_timestamp(column.type) or pa.types.is_null(column.type)):
            msg = f"column {kind.name!r} holds {column.type} values, not timestamps"
            raise TypeError(msg)
        dtype = (
            pd.DatetimeTZDtype(unit=kind.unit, tz=kind.zone)
            if kind.zone
            else np.dtype(f"datetime64[{kind.unit}]")
        )
        return column.to_pandas().astype(dtype)
    if kind.kind == "float64":
        return np.array(column.to_numpy(), dtype=np.float64)
    if kind.kind == "text":
        # The dtype this pandas gives a list of str: object on 2.2, str on 3. Built from
        # Python values, so a null stays a null on 2.2 too, where astype(str) gives "None".
        return pd.Series(column.to_pylist(), dtype=pd.Series([""]).dtype)
    # Through pandas' nullable dtypes, never numpy: an integer above 2**53 is not exact in
    # float64. A column stored in the kind's own arrow type converts at once; one stored in
    # another (a file another tool rewrote: int32, whole floats, only nulls) value by value.
    nullable = pd.Int64Dtype() if kind.kind == "Int64" else pd.BooleanDtype()
    stored = pa.int64() if kind.kind == "Int64" else pa.bool_()
    if column.type != stored:
        return pd.array(column.to_pylist(), dtype=nullable)
    return column.to_pandas(types_mapper={stored: nullable}.get).array


def read_parquet(path: str | os.PathLike[str], columns: Sequence[ColumnKind]) -> pd.DataFrame:
    """Read a parquet file written by ``write_parquet``, restoring each column's kind.

    Parameters
    ----------
    path : str or os.PathLike
        The file to read.
    columns : sequence of PlainColumn, CategoryColumn or DatetimeColumn
        The kinds ``write_parquet`` returned for the file, in column order.

    Returns
    -------
    pandas.DataFrame
        A new frame with a ``RangeIndex``, each column in the dtype its kind names in the
        installed pandas.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    FileFormatError
        If the file is not parquet pyarrow can read, as when it was changed or damaged
        after it was written; if a column's values cannot be restored as its kind, as when
        another tool rewrote it in a type the kind does not describe; or if its columns are
        not those of ``columns``, in that order, or two of them share a name.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    names = [column.name for column in columns]
    # Any failure to read the file or to restore a column from its values means the file
    # changed after it was written. pyarrow raises ArrowInvalid when it finds no parquet
    # footer, OSError when it cannot decode the footer it finds, and other ArrowExceptions
    # as it reads. It writes no page checksums, so a damaged value may read and only fail as
    # text, when a name or a value is decoded (UnicodeDecodeError, a ValueError). A column
    # rewritten in a type its kind does not describe fails as numpy and pandas restore it:
    # text read as float64 or Int64 (ValueError) or as boolean (TypeError), an infinity read
    # as Int64 (OverflowError), lists read as boolean (IndexError), anything but timestamps
    # read as datetime64 (TypeError, from _restored). A column name the file repeats fails
    # as a KeyError when the column is looked up by name, and on pyarrow 16 so does a stored
    # zone no tz database holds (later pyarrow raises ArrowInvalid). The open stays outside
    # the try, so a missing file is FileNotFoundError, never a damaged file. Running out of
    # memory says nothing about the file, so pyarrow's ArrowMemoryError (a MemoryError as
    # well as an ArrowException) goes to the caller as it was raised.
    with Path(path).open("rb") as source:  # a file object, as in write_parquet
        try:
            # One file's reader, reading and decoding on this thread. pyarrow holds the file
            # object and each buffer read through it until it is done with them, and one
            # released on an Arrow worker thread must take the GIL there: an interpreter
            # that exits first never gives it, and exit hangs waiting for the worker.
            # read_table's dataset scanner and a threaded read both release them on worker
            # threads. Pre-buffering (pyarrow 26's default, not 16's) reads the column
            # chunks through the file on Arrow's I/O pool, whose task can be the last to
            # drop it, so use_threads=False keeps the decoding here and pre_buffer=False
            # the reads.
            table = pq.ParquetFile(source, pre_buffer=False).read(use_threads=False)
            found = table.column_names
            if found == names:
                restored = {
                    column.name: _restored(table.column(column.name), column) for column in columns
                }
        except MemoryError:
            raise
        except (
            pa.ArrowException,
            OSError,
            ValueError,
            TypeError,
            OverflowError,
            IndexError,
            KeyError,
        ) as err:
            msg = f"{os.fspath(path)!r} is not a parquet file pyarrow can read: {err}"
            raise FileFormatError(msg, hint=_DAMAGED_HINT) from err
    if found != names:
        msg = f"{os.fspath(path)!r} holds the columns {found}, not {names}"
        raise FileFormatError(msg)
    return pd.DataFrame(restored, index=pd.RangeIndex(table.num_rows))


def numpy_column(frame: pd.DataFrame, column: ColumnKind) -> NDArray[Any]:
    """Read a column of a frame ``read_parquet`` returned as the numpy array it was saved from.

    A numpy array of bool, float64 or text is saved as one of three kinds, and reads back
    as such an array again: ``"boolean"`` as numpy ``bool``, ``"float64"`` as ``float64``
    with NaN for a null, and ``"text"`` as an object array of Python ``str`` with ``None``
    for a null.

    Parameters
    ----------
    frame : pandas.DataFrame
        A frame ``read_parquet`` returned.
    column : PlainColumn, CategoryColumn or DatetimeColumn
        The column's saved kind, as ``read_parquet`` was given it.

    Returns
    -------
    numpy.ndarray
        A new array with one entry per row.

    Raises
    ------
    TypeError
        If the column is of another kind: ``"Int64"`` (any integer array is saved so, and
        its own dtype is not recorded), ``"category"`` or ``"datetime64"``. The message
        names the column and its kind.
    MappingError
        If the column is not in the frame.
    """
    series = _column(frame, column.name)
    if column.kind not in NUMPY_KINDS:
        msg = f"column {column.name!r} was saved as {column.kind!r} values, which do not read "
        msg += "back as the numpy array they were saved from; only bool, float64 and text "
        msg += "arrays do"
        raise TypeError(msg)
    if column.kind == "boolean":
        return series.to_numpy(dtype=np.bool_)
    if column.kind == "float64":
        return _float_values(series)
    if isinstance(series.dtype, pd.StringDtype):
        return _objects(series)  # str and nulls only, so each value is its own text
    # pandas 2.2 restores text as object values, kept as they were stored.
    return np.array(_texts(series), dtype=object)


def _hash_chunks(frame: pd.DataFrame) -> Iterator[bytes]:
    """Yield the normalised byte stream of a frame (header, then column by column)."""
    dtypes: list[str] = []
    bodies: list[bytes] = []
    for name in frame.columns:
        series = frame[name]
        if _is_number(series):
            values = _float_values(series).astype("<f8")
            bits = values.view("<u8")
            bits[np.isnan(values)] = _QUIET_NAN
            dtypes.append("float64")
            bodies.append(bits.tobytes())
        elif is_bool_dtype(series.dtype) and not series.isna().any():
            dtypes.append("bool")
            bodies.append(series.to_numpy(dtype=bool).astype(np.uint8).tobytes())
        else:
            dtypes.append("string")
            # A StringDtype column holds str and nulls only, so its values are its texts.
            stored_text = isinstance(series.dtype, pd.StringDtype)
            texts = _objects(series).tolist() if stored_text else _texts(series)
            bodies.append(b"".join(_text_bytes(texts)))
    header = {"columns": list(frame.columns), "dtypes": dtypes, "n_rows": len(frame)}
    yield canonical_json(header)
    yield b"\x00"
    yield from bodies


def _text_bytes(texts: Iterable[str | None]) -> Iterator[bytes]:
    """Yield each text as a uint64 byte length and its UTF-8 bytes, a null as all ones."""
    for text in texts:
        if text is None:
            yield _NULL_TEXT
        else:
            data = text.encode("utf-8")
            yield struct.pack("<Q", len(data))
            yield data


def frame_hash(frame: object) -> str:
    """Hash a frame's content, independent of its integer and null representation.

    Numeric columns (integer or float, numpy or nullable) become float64 with null as NaN;
    boolean columns without nulls stay boolean; every other column becomes text from each
    value's Python form. The hashed stream is the canonical JSON of ``{"columns", "dtypes",
    "n_rows"}``, a 0x00 byte, then each column: float64 little-endian with every NaN as the
    quiet NaN ``0x7FF8000000000000``, booleans as ``uint8``, and text value by value as a
    little-endian ``uint64`` UTF-8 byte length followed by the bytes, a null as the
    ``uint64`` ``0xFFFFFFFFFFFFFFFF`` alone.

    Parameters
    ----------
    frame : pandas.DataFrame
        The frame to hash.

    Returns
    -------
    str
        The ``h1`` hash.

    Raises
    ------
    TypeError
        If ``frame`` is not a pandas ``DataFrame``.
    ColumnCollisionError
        If two columns of ``frame`` share a name.
    """
    return hash_bytes(_hash_chunks(require_frame(frame)))
