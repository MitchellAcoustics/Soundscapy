"""Response-id helpers shared by reading a survey, attaching results and joining context."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from soundscapy._frames import column_text, float_column

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    import pandas as pd
    from numpy.typing import NDArray

    from soundscapy.errors import SoundscapyError


def stripped_text(frame: pd.DataFrame, name: str) -> NDArray[np.object_]:
    """Read an id column as text, each cell stripped of surrounding whitespace.

    Parameters
    ----------
    frame : pandas.DataFrame
        The frame.
    name : str
        The column.

    Returns
    -------
    numpy.ndarray of str
        One stripped text per row, ``""`` for a null.
    """
    out = np.empty(len(frame), dtype=object)
    out[:] = [text.strip() for text in column_text(frame, name).tolist()]
    return out


def join_id_parts(
    parts: Mapping[str, NDArray[np.object_]], blank_ok: Collection[str]
) -> tuple[NDArray[np.object_], NDArray[np.bool_]]:
    """Join response-key parts into response ids, the way ``read_survey()`` builds them.

    Parameters
    ----------
    parts : mapping of str to numpy.ndarray of str
        Per key column, in key order, its stripped texts; every array has one entry per
        row.
    blank_ok : collection of str
        The key columns that may be blank.

    Returns
    -------
    ids : numpy.ndarray of str
        Each row's parts joined with ``/``.
    blank : numpy.ndarray of bool
        Whether the row has a blank part in a column not in ``blank_ok``.
    """
    texts = [part.tolist() for part in parts.values()]
    n_rows = len(texts[0]) if texts else 0
    blank = np.zeros(n_rows, dtype=np.bool_)
    for column, part in parts.items():
        if column not in blank_ok:
            blank |= np.array([not text for text in part.tolist()], dtype=np.bool_)
    ids = np.empty(n_rows, dtype=object)
    ids[:] = ["/".join(key) for key in zip(*texts, strict=True)]
    return ids, blank


def check_unique(
    values: Sequence[str],
    rows: Sequence[int],
    *,
    error: type[SoundscapyError],
    describe: Callable[[list[tuple[str, list[int]]]], str],
    hint: str = "",
) -> None:
    """Raise when a response id repeats.

    Parameters
    ----------
    values : sequence of str
        The ids.
    rows : sequence of int
        Each id's row number, as the message should show it.
    error : type[SoundscapyError]
        The error raised.
    describe : callable
        Turns the repeats, ``(id, rows)`` pairs in first-occurrence order, into the
        error message.
    hint : str, optional
        The error's hint.

    Raises
    ------
    SoundscapyError
        ``error``, if any id repeats.
    """
    where: dict[str, list[int]] = {}
    for value, row in zip(values, rows, strict=True):
        where.setdefault(value, []).append(row)
    repeated = [(value, numbers) for value, numbers in where.items() if len(numbers) > 1]
    if repeated:
        raise error(describe(repeated), hint=hint)


def row_positions(wanted: Iterable[str], ids: Iterable[str]) -> NDArray[np.intp]:
    """Return where each wanted id is among some ids.

    Parameters
    ----------
    wanted : iterable of str
        The ids to look up.
    ids : iterable of str
        The ids to find them among, one per row; check them with ``check_unique()`` first
        when a repeat matters, since a repeated id is found at its last row.

    Returns
    -------
    numpy.ndarray of intp
        Per wanted id, the position of its row among ``ids``, or ``-1`` when it is not
        there.
    """
    where = {rid: row for row, rid in enumerate(ids)}
    return np.array([where.get(rid, -1) for rid in wanted], dtype=np.intp)


def _id_text(frame: pd.DataFrame, column: str) -> NDArray[np.object_]:
    """Read a frame's id column as ``stripped_text()`` does, whole floats as integers.

    pandas stores an integer column that holds a null as float64, so ``1`` comes back as
    ``1.0``; the survey's CSV cell read ``"1"``.
    """
    values = float_column(frame, column)
    if values is None:
        return stripped_text(frame, column)
    out = np.empty(len(values), dtype=object)
    out[:] = [
        "" if math.isnan(value) else str(int(value)) if value.is_integer() else str(value)
        for value in values.tolist()
    ]
    return out
