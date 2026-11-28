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

# The provenance keys ``attach()`` aligns a result by, copied from the joined record.
_ID_PROVENANCE: Final = (
    "response_id_source",
    "id_columns",
    "response_id_columns",
    "response_key_blank_ok",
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
    other columns. A response whose key is not in the table gets nulls in those columns,
    as a pandas left merge gives them: a nullable column holds ``pd.NA``, an integer
    column becomes float64 with NaN and a boolean column object with NaN. A note on the
    result counts the keys and rows left unmatched. One INFO line on the
    ``soundscapy`` logger gives the level and the matched and unmatched counts.

    The result records ``ContextJoinSettings(level=level)`` as its settings and the
    table's hash under ``provenance["input_hashes"]["table"]``: the file's hash for a
    path, ``frame_hash()`` for a frame. It carries ``data``'s response id rule, so
    ``attach()`` can add its columns to the user's frame.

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

    References
    ----------
    Spec 6.5.1: a dataset may carry location and session tables, keyed by the mapping's id
    columns and joined only on request, without changing the row count.
    """
    settings = validate(ContextJoinSettings, {"level": level}, context="invalid join_context")
    role = settings.level
    response_ids, keys, key_column = _data_keys(data, role)
    frame, table_hash = _read_table(table)
    _check_columns(frame, key_column, role)
    rows = _table_rows(frame, key_column, keys, role)
    # -1 is not a label of the table's fresh RangeIndex, so reindexing gives a null row.
    others = frame.drop(columns=key_column).reset_index(drop=True).reindex(rows)
    joined = new_frame({RESPONSE_ID: response_ids, key_column: keys})
    joined = joined.join(others.reset_index(drop=True))
    unmatched = rows < 0
    n_rows, n_unmatched = len(rows), int(unmatched.sum())
    missing = sorted(set(keys[unmatched].tolist()))
    summary = f"join_context: {role} table; {n_rows - n_unmatched} of {n_rows} rows matched"
    notes: tuple[str, ...] = ()
    if missing:
        lost = f"{len(missing)} {role} {_plural(len(missing), 'key')}"
        shown = _shown([repr(key) for key in missing])
        rows_text = f"{n_unmatched} {_plural(n_unmatched, 'row')}"
        notes = (f"{lost} not in the table ({shown}): {rows_text} hold nulls in its columns",)
        summary += f", {n_unmatched} unmatched ({lost} not in the table)"
    logger.info("%s", summary)
    carried: dict[str, Any] = {key: data.provenance[key] for key in _ID_PROVENANCE}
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


def _read_table(table: object) -> tuple[pd.DataFrame, str]:
    """Return the table as a frame, with its hash: the file's for a path, else the frame's."""
    if not isinstance(table, str | os.PathLike):
        frame = require_frame(table)
        return frame, frame_hash(frame)
    path = Path(table)
    try:
        options = _resolve(ReadOptions(), path)
    except FileFormatError as err:
        raise FileFormatError(str(err), hint=_SUFFIX_HINT) from err
    try:
        text = read_text_table(path, encoding=options.encoding, delimiter=options.delimiter)
    except EncodingError as err:
        raise EncodingError(str(err), hint=_UTF8_HINT) from err
    return text.frame, hash_file(path)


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


def _table_rows(
    frame: pd.DataFrame, key_column: str, keys: NDArray[np.object_], role: str
) -> NDArray[np.intp]:
    """Return, per response, the table row holding its key, or -1 when none does."""
    table_keys = _id_text(frame, key_column).tolist()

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
