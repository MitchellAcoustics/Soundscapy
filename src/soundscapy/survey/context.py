"""Joining a location or session table onto the responses of a survey or its coordinates.

``join_context()`` left-joins a table keyed by an id role onto one row per response, so a
site's or a session's own variables (a green-space share, the weather) sit beside each
response that belongs to it. The row count never changes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from soundscapy._frames import frame_hash, new_frame, read_text_table, require_frame
from soundscapy._log import logger
from soundscapy._model import COL_RESPONSE_ID, SSP_PREFIX, FrozenModel, validate
from soundscapy.distribution.coordinates import Coordinates, _id_columns
from soundscapy.errors import (
    ColumnCollisionError,
    DuplicateResponseIdError,
    EncodingError,
    FileFormatError,
    MappingError,
    MissingResponseIdError,
    _plural,
    _shown,
)
from soundscapy.provenance import envelope, hash_file
from soundscapy.survey._ids import _id_text, check_unique
from soundscapy.survey.read import ReadOptions, Survey, _resolve
from soundscapy.tables import Table

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import NDArray

__all__ = ["RESPONSE_ID", "ContextJoinSettings", "join_context"]

RESPONSE_ID: Final = "response_id"
"""The column of a per-response ``Table`` that holds each row's response id."""

# The provenance keys copied from the joined record, which every survey-derived result
# carries: the response id rule ``attach()`` aligns a result by, the resolved read options
# and the quality rules skipped.
_CARRIED: Final = (
    "response_id_source",
    "read",
    "id_columns",
    "response_id_columns",
    "response_key_blank_ok",
    "quality_skipped",
)
_UTF8_HINT: Final = (
    "re-save the table as UTF-8 text (in Excel: Save As, CSV UTF-8); join_context reads UTF-8 only"
)
_SUFFIX_HINT: Final = "save the table as a .csv or .tsv file, or pass it as a pandas DataFrame"


class ContextJoinSettings(FrozenModel):
    """Settings of ``join_context()``.

    Attributes
    ----------
    level : {"location", "session"}
        The id role the joined table is keyed by.
    """

    level: Literal["location", "session"]


def join_context(
    data: Survey | Coordinates,
    table: pd.DataFrame | str | os.PathLike[str],
    level: Literal["location", "session"],
) -> Table:
    """Left-join a location or session table onto one row per response.

    The table's key column is the column the mapping gives the id role ``level``, under
    the same name (for the ISD, ``LocationID``). A key is matched as text: each cell
    stripped of surrounding whitespace, and in a float column a whole number read as the
    integer's text (``1.0`` as ``"1"``), since pandas stores an integer column holding a
    null as float. The result has one row per response of ``data``, in ``data``'s order:
    ``response_id``, the response's key under the key column's name, then the table's
    other columns. A response whose key is not in the table, or is blank, gets nulls in
    those columns. The table's numpy boolean and integer columns come out as pandas'
    nullable ``"boolean"`` and ``"Int64"`` dtypes whether or not any response is
    unmatched, so a null is ``pd.NA``, integers stay exact and the result can be saved to
    parquet; every other column keeps its dtype, with NaN in a float64 column and
    ``None`` for every null of an object column (text on pandas 2.2). Notes on
    the result count the keys not in the table with their rows, and apart from them the
    rows with a blank key. One INFO line on the ``soundscapy`` logger gives the level and
    the matched and unmatched counts.

    The result records ``ContextJoinSettings(level=level)`` as its settings and the
    table's hash under ``provenance["input_hashes"]["table"]``: the file's hash for a
    path, ``frame_hash()`` for a frame. It carries ``data``'s response id rule, so
    ``attach()`` can add its columns to the user's frame, and its read options and skipped
    quality rules (``provenance["read"]`` and ``provenance["quality_skipped"]``).

    Parameters
    ----------
    data : Survey or Coordinates
        The responses; only these two records carry id roles.
    table : pandas.DataFrame, str or os.PathLike
        The table, one row per key: a pandas frame, or a ``.csv`` (comma-separated) or
        ``.tsv`` (tab-separated) UTF-8 file, read with every cell as text, as
        ``read_survey()`` reads a survey file.
    level : {"location", "session"}
        The id role the table is keyed by.

    Returns
    -------
    Table
        The joined rows, named after ``level``; ``data`` is unchanged.

    Raises
    ------
    TypeError
        If ``data`` is neither a ``Survey`` nor a ``Coordinates``, or ``table`` is neither a
        pandas ``DataFrame`` nor a path; a polars or Arrow table gets a message naming
        ``.to_pandas()``.
    SettingsError
        If ``level`` is neither ``"location"`` nor ``"session"``.
    MappingError
        If the mapping names no column for ``level``; the message names the role. Also if
        the table has no key column.
    FileFormatError
        If a file's suffix is neither ``.csv`` nor ``.tsv``, or the file is malformed.
    EncodingError
        If a file is not UTF-8 text; the hint says to re-save it as UTF-8.
    ColumnCollisionError
        If a table column other than the key is named ``response_id`` or starts with
        ``ssp_``, which soundscapy reserves for the columns it derives, or two of a
        frame's columns share a name.
    DuplicateResponseIdError
        If a key names more than one row of the table; the message names the key.
    MissingResponseIdError
        If a row of the table has a blank or null key; the message names the row: in a
        file by its record number, the header being row 1, and in a frame by its index
        label.

    References
    ----------
    Spec 6.5.1: a dataset may carry location and session tables, keyed by the mapping's id
    columns and joined only on request, without changing the row count.
    """
    settings = validate(ContextJoinSettings, {"level": level}, context="invalid join_context")
    role = settings.level
    response_ids, keys, key_column = _data_keys(data, role)
    frame, row_names, table_hash = _read_table(table)
    _check_columns(frame, key_column, role)
    rows = _table_rows(frame, key_column, keys, role, row_names)
    # -1 is not a label of the table's fresh RangeIndex, so reindexing gives a null row.
    others = _nullable_dtypes(frame.drop(columns=key_column)).reset_index(drop=True).reindex(rows)
    others = _one_null(others)
    joined = new_frame({RESPONSE_ID: response_ids, key_column: keys})
    joined = joined.join(others.reset_index(drop=True))
    notes, summary = _unmatched(keys, rows, role)
    logger.info("join_context: %s table; %s", role, summary)
    carried: dict[str, Any] = {key: data.provenance[key] for key in _CARRIED}
    provenance = envelope(
        operation="join_context",
        settings=settings,
        input_hash=str(data.provenance["input_hash"]),
        mapping_hash=str(data.provenance["mapping_hash"]),
        input_hashes={"table": table_hash},
        **carried,
    )
    return Table(frame=joined, name=role, settings=settings, provenance=provenance, notes=notes)


def _data_keys(
    data: Survey | Coordinates, role: str
) -> tuple[NDArray[np.object_], NDArray[np.object_], str]:
    """Return the response ids, each response's key for ``role`` and the key column's name."""
    if isinstance(data, Survey):
        column = getattr(data.mapping.ids, role)
        named, response_ids = list(data.ids), data.response_id
        keys = data.ids.get(role)
    elif isinstance(data, Coordinates):
        columns = _id_columns(data)
        column, named = columns.get(role, ""), list(columns)
        response_ids = data.labels[COL_RESPONSE_ID]
        keys = data.labels.get(column)
    else:
        msg = f"join_context joins onto a Survey or a Coordinates, got {type(data).__name__}"
        raise TypeError(msg)
    if not column or keys is None:
        msg = f"cannot join a {role} table: the mapping names no {role} id column "
        msg += f"(its id roles are {named})"
        raise MappingError(msg, hint=f"map the {role} column under [ids] in the mapping")
    return response_ids, keys, column


def _read_table(table: object) -> tuple[pd.DataFrame, list[str], str]:
    """Return the table as a frame, each row's name for messages, and the table's hash.

    A file's row is named by its record number, the header being row 1, as ``read_survey()``
    counts, and its hash is the file's; a frame's row by its index label, and its hash is
    ``frame_hash()``.
    """
    if not isinstance(table, str | os.PathLike):
        frame = require_frame(table)
        names = [f"index label {label!r}" for label in frame.index.tolist()]
        return frame, names, frame_hash(frame)
    path = Path(table)
    try:
        options = _resolve(ReadOptions(), path)
    except FileFormatError as err:
        raise FileFormatError(str(err), hint=_SUFFIX_HINT) from err
    try:
        text = read_text_table(path, encoding=options.encoding, delimiter=options.delimiter)
    except EncodingError as err:
        raise EncodingError(str(err), hint=_UTF8_HINT) from err
    names = [f"row {number}" for number in text.row_numbers.tolist()]
    return text.frame, names, hash_file(path)


def _check_columns(frame: pd.DataFrame, key_column: str, role: str) -> None:
    """Refuse table columns the joined table or ``attach()`` reserve."""
    clashes = [
        name
        for name in frame.columns
        if name != key_column and (name == RESPONSE_ID or str(name).startswith(SSP_PREFIX))
    ]
    if clashes:
        msg = f"the {role} table's columns {clashes} collide with the joined table's: "
        msg += f"{RESPONSE_ID!r} holds the response ids, and names starting with "
        msg += f"{SSP_PREFIX!r} are reserved for the columns soundscapy derives"
        raise ColumnCollisionError(msg, hint="rename them in the table")


def _nullable_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` with its numpy boolean and integer columns in nullable dtypes.

    Reindexing with a row that is not there turns a numpy boolean column into object
    (``True``, ``False`` and NaN), which ``write_parquet()`` refuses, and an integer column
    into float64, which cannot hold every integer exactly. pandas' ``"boolean"`` and
    ``"Int64"`` hold ``pd.NA`` instead. The columns are cast whether or not a row turns out
    to be missing, so their dtype does not depend on the data.
    """
    nullable = {
        name: "boolean" if dtype.kind == "b" else "Int64"
        for name, dtype in frame.dtypes.items()
        if isinstance(dtype, np.dtype) and dtype.kind in "biu"
    }
    return frame.astype(nullable)


def _one_null(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` with every null of an object column as ``None``.

    On pandas 2.2 a text column is of object dtype, and reindexing gives an unmatched row
    NaN beside any ``None`` of the user's own. Parquet stores one null, read back as
    ``None``, so the joined table holds that one null too and a saved run equals it.
    """
    out = frame.copy()
    for name, dtype in frame.dtypes.items():
        if isinstance(dtype, np.dtype) and dtype.kind == "O":
            out[name] = frame[name].where(frame[name].notna(), None)
    return out


def _table_rows(
    frame: pd.DataFrame,
    key_column: str,
    keys: NDArray[np.object_],
    role: str,
    row_names: list[str],
) -> NDArray[np.intp]:
    """Return, per response, the table row holding its key, or -1 when none does.

    A table row with a blank or null key is refused, so a response whose key is blank
    matches no row.
    """
    table_keys = _id_text(frame, key_column).tolist()
    keyless = [name for name, key in zip(row_names, table_keys, strict=True) if not key]
    if keyless:
        msg = f"the {role} table's key column {key_column!r} is blank at {_shown(keyless)}"
        hint = f"fill in each row's {role}, or drop the rows that have none"
        raise MissingResponseIdError(msg, hint=hint)

    def describe(repeated: list[tuple[str, list[int]]]) -> str:
        shown = _shown([repr(key) for key, _ in repeated])
        return (
            f"the {role} table repeats {_plural(len(repeated), 'key')} in {key_column!r}: {shown}"
        )

    check_unique(
        table_keys,
        range(len(table_keys)),
        error=DuplicateResponseIdError,
        describe=describe,
        hint=f"keep one row per {role} in the table",
    )
    where = {key: row for row, key in enumerate(table_keys)}
    return np.array([where.get(key, -1) for key in keys.tolist()], dtype=np.intp)


def _unmatched(
    keys: NDArray[np.object_], rows: NDArray[np.intp], role: str
) -> tuple[tuple[str, ...], str]:
    """Return the notes on the responses left unmatched, and the log line's counts.

    A response whose key is not in the table and one with no key at all are counted apart:
    the first is a gap in the table, the second a gap in the survey.
    """
    no_key = np.array([not key for key in keys.tolist()], dtype=np.bool_)
    absent = (rows < 0) & ~no_key
    n_rows, n_no_key, n_absent = len(rows), int(no_key.sum()), int(absent.sum())
    n_unmatched = n_no_key + n_absent
    summary = f"{n_rows - n_unmatched} of {n_rows} rows matched"
    notes: list[str] = []
    reasons: list[str] = []
    if n_absent:
        missing = sorted(set(keys[absent].tolist()))
        lost = f"{len(missing)} {role} {_plural(len(missing), 'key')}"
        shown = _shown([repr(key) for key in missing])
        rows_text = f"{n_absent} {_plural(n_absent, 'row')}"
        notes.append(f"{lost} not in the table ({shown}): {rows_text} hold nulls in its columns")
        reasons.append(f"{lost} not in the table")
    if n_no_key:
        verb = "has" if n_no_key == 1 else "have"
        keyless = f"{n_no_key} {_plural(n_no_key, 'row')} {verb} no {role} key"
        notes.append(f"{keyless}, so the table's columns are null there")
        reasons.append(keyless)
    if reasons:
        summary += f", {n_unmatched} unmatched ({'; '.join(reasons)})"
    return tuple(notes), summary
