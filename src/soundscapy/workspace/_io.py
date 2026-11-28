"""Moving results in and out of the user's workspace.

``attach`` appends a result's columns to the user's own frame; ``export`` writes a result to
a CSV, Excel or parquet file. Every file is written through ``replacing``, which moves a
finished temporary file into place.
"""

from __future__ import annotations

import contextlib
import errno
import math
import os
import re
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from soundscapy._frames import (
    check_new_columns,
    column_text,
    column_values,
    gather_rows,
    require_frame,
    with_columns,
    write_parquet,
)
from soundscapy._log import logger
from soundscapy._model import (
    COL_ANGLE_SET,
    COL_FLAGS,
    COL_INCLUDED,
    COL_LANGUAGE,
    COL_REASONS,
    COL_RESPONSE_ID,
    SSP_PREFIX,
    dump_json,
)
from soundscapy.distribution.coordinates import Coordinates, _axis_columns
from soundscapy.errors import (
    AlignmentError,
    FileFormatError,
    OutputFileExistsError,
    OutputFileLockedError,
    _plural,
    _shown,
)
from soundscapy.provenance import canonical_json
from soundscapy.survey._ids import _id_text, check_unique, join_id_parts, row_positions
from soundscapy.survey.context import RESPONSE_ID
from soundscapy.tables import Table
from soundscapy.workspace._records import json_text, plain_json, result_frame, run_sidecar

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator, Sequence

    import pandas as pd
    from numpy.typing import NDArray
    from openpyxl import Workbook

    from soundscapy.survey.read import Survey
    from soundscapy.workspace._records import Result, RunSidecar

__all__ = ["attach", "export", "locked_as", "write_csv", "write_table"]

_LABELS: Final = (COL_INCLUDED, COL_REASONS, COL_FLAGS, COL_LANGUAGE, COL_ANGLE_SET)
# The columns of a per-response table that attach leaves out: the response id it aligns by,
# and the status columns, which attaching the coordinates adds.
_NOT_ATTACHED: Final = frozenset({RESPONSE_ID, COL_INCLUDED, COL_REASONS, COL_FLAGS})
_REREAD_REMEDY: Final = (
    "if the frame was re-read from the survey file, its ids may have lost their text "
    '(leading zeros, as when "007" reads as 7): re-read the file with every column as '
    "text, e.g. pd.read_csv(path, dtype=str)"
)


def attach(frame: pd.DataFrame, result: Coordinates | Table) -> pd.DataFrame:
    """Append a result's ``ssp_`` columns to the user's own frame.

    For a ``Coordinates``, appends ``ssp_<axis id>`` for the x and the y axis (for example
    ``ssp_ISOPleasant`` and ``ssp_ISOEventful``, dimensionless), then ``ssp_included``,
    ``ssp_reasons``, ``ssp_flags``, ``ssp_language`` and ``ssp_angle_set``. For a
    per-response ``Table``, one that holds each row's response id in a ``response_id``
    column, such as ``join_context()`` returns, appends each of its columns other than
    ``response_id`` and the status columns (``ssp_included``, ``ssp_reasons`` and
    ``ssp_flags``), in its order, named with the ``ssp_`` prefix: a joined location
    table's ``city`` becomes ``ssp_city``. Rows are aligned by the rule that built the
    result's response ids, ``provenance["response_id_source"]``:

    - ``"column"`` or ``"key"``: each frame row's id is rebuilt from the columns in
      ``provenance["response_id_columns"]``, in that order, as the survey was read: each
      cell's text, stripped, the parts joined with ``/``. A float cell holding a whole
      number reads as the integer's text (``1.0`` as ``"1"``), since pandas stores an
      integer id column with a null as float. The frame's row order is kept. A row whose
      id is not in the result, or whose id has a blank part other than in a column
      listed in ``provenance["response_key_blank_ok"]``, gets nulls in every added
      column.
    - ``"row"``: rows are aligned by position.

    One line on the ``soundscapy`` logger records the alignment (``"id"`` or
    ``"position"``) and the number of matched rows. It is an INFO line when every survey
    response found a frame row, and otherwise a WARNING that gives the number of
    responses left out and names a common cause: a frame re-read from the survey file
    with inferred types loses ids' text, such as leading zeros (``"007"`` reads as 7),
    which cannot be recovered; re-read it with every column as text, for example
    ``pd.read_csv(path, dtype=str)``. Attaching to ``survey.data`` always aligns.

    Parameters
    ----------
    frame : pandas.DataFrame
        The user's frame; it is not changed. Convert a polars or Arrow frame with
        ``.to_pandas()`` first.
    result : Coordinates or Table
        Projected responses from a survey, or a per-response table derived from one.

    Returns
    -------
    pandas.DataFrame
        A new frame, with the added columns last and ``frame``'s index. Rows that match no
        response are null in every added column. From a ``Coordinates``: NaN in the
        coordinate and text columns, and ``pd.NA`` in ``ssp_included``, a nullable
        ``"boolean"`` column, so ``frame[frame["ssp_included"]]`` still selects the
        included responses. From a ``Table``, a numpy boolean or integer column is added as
        pandas' nullable ``"boolean"`` or ``"Int64"`` dtype whether or not every frame row
        matches, so a null is ``pd.NA`` and integers stay exact; every other column keeps
        its dtype, with NaN in a float64 column.

    Raises
    ------
    TypeError
        If ``frame`` is not a pandas ``DataFrame``, or ``result`` is neither a
        ``Coordinates`` nor a ``Table``.
    AlignmentError
        If ``result`` is a ``Table`` without a ``response_id`` column, since ``attach``
        needs a per-response table. Also if an id column is missing from the frame, the
        frame's ids are not unique, no frame row matches (the hint names the re-reading
        remedy above), the frame's row count differs from the survey's when aligning by
        position, or the result records no known id source.
    ColumnCollisionError
        If an added column's name is already in the frame; ``attach`` never overwrites.

    References
    ----------
    Spec 6.16: ``attach`` appends ``ssp_`` columns for a ``Coordinates`` or a per-response
    ``Table``, aligned on the response id by the rule the result's provenance records.
    """
    frame = require_frame(frame)
    n_rows = len(frame)
    if isinstance(result, Table):
        if RESPONSE_ID not in result.frame.columns:
            msg = f"attach needs a per-response Table, one with a {RESPONSE_ID!r} column; "
            msg += f"the Table {result.name!r} has the columns {list(result.frame.columns)}"
            raise AlignmentError(msg)
        response_ids = column_text(result.frame, RESPONSE_ID)
    elif isinstance(result, Coordinates):
        response_ids = result.labels[COL_RESPONSE_ID]
    else:
        msg = "attach adds the columns of a Coordinates or a per-response Table, "
        msg += f"got {type(result).__name__}"
        raise TypeError(msg)
    n_result = len(response_ids)
    source = result.provenance.get("response_id_source")
    if source == "row":
        if n_rows != n_result:
            msg = "aligning by position needs the survey's row count: the frame has "
            msg += f"{n_rows} {_plural(n_rows, 'row')}; the survey has {n_result}"
            raise AlignmentError(msg, hint="attach to survey.data, which always aligns")
        alignment, index, matched = "position", np.arange(n_rows), np.ones(n_rows, dtype=bool)
    elif source in ("column", "key"):
        alignment = "id"
        index, matched = _match_ids(frame, result.provenance, response_ids)
    else:
        msg = f"the result records no known response id source: {source!r}"
        raise AlignmentError(msg)
    if isinstance(result, Table):
        out = _with_table_columns(frame, result.frame, np.where(matched, index, -1))
    else:
        columns = _coordinate_columns(result)
        gathered = {name: values[index] for name, values in columns.items()}
        out = with_columns(frame, gathered, valid=matched)
    n_matched = int(matched.sum())
    message = f"attach: aligned by {alignment}; {n_matched} of {n_rows} frame rows matched"
    # Frame ids are unique, so each matched frame row is a distinct survey response.
    left_out = n_result - n_matched
    if left_out:
        message += f"; {left_out} survey {_plural(left_out, 'response')} matched no frame row"
        logger.warning("%s; %s", message, _REREAD_REMEDY)
    else:
        logger.info("%s", message)
    return out


def _coordinate_columns(result: Coordinates) -> dict[str, NDArray[Any]]:
    """Return the columns ``attach`` adds for a ``Coordinates``, by added name."""
    x_column, y_column = _axis_columns(result)
    return {
        x_column: result.xy[:, 0],
        y_column: result.xy[:, 1],
        **{name: result.labels[name] for name in _LABELS},
    }


def _with_table_columns(
    frame: pd.DataFrame, table: pd.DataFrame, rows: NDArray[np.intp]
) -> pd.DataFrame:
    """Return ``frame`` with a table's columns added, prefixed; row ``-1`` gives nulls."""
    names = {f"{SSP_PREFIX}{name}": name for name in table.columns if name not in _NOT_ATTACHED}
    check_new_columns(frame, names)
    gathered = gather_rows(table[list(names.values())], rows)
    # Arrays, not series, so nothing aligns on an index: the rows are already in order.
    return frame.assign(**{added: gathered[name].array for added, name in names.items()})


def _str_list(provenance: Mapping[str, object], key: str) -> list[str]:
    """Return a provenance entry that must be a list of column names."""
    value = provenance.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        msg = f"the result's provenance[{key!r}] is not a list of column names: {value!r}"
        raise AlignmentError(msg)
    return list(value)


def _match_ids(
    frame: pd.DataFrame, provenance: Mapping[str, object], response_ids: NDArray[np.object_]
) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    """Return, per frame row, its row in the result (0 if none) and whether it matched."""
    id_columns = _str_list(provenance, "response_id_columns")
    blank_ok = set(_str_list(provenance, "response_key_blank_ok"))
    missing = [column for column in id_columns if column not in frame.columns]
    if missing or not id_columns:
        msg = f"the frame lacks the response id columns {missing or id_columns}; "
        msg += f"the result's ids were built from {id_columns}"
        raise AlignmentError(msg, hint="attach to survey.data, which always aligns")
    parts = {column: _id_text(frame, column) for column in id_columns}
    ids, blank = join_id_parts(parts, blank_ok)
    usable = ~blank
    usable_ids, rows = ids[usable].tolist(), np.flatnonzero(usable).tolist()
    check_unique(usable_ids, rows, error=AlignmentError, describe=_describe_repeats)
    found = np.full(len(frame), -1, dtype=np.intp)
    found[usable] = row_positions(usable_ids, response_ids.tolist())
    matched = found >= 0
    index = np.where(matched, found, 0)
    if not matched.any():
        msg = f"no frame row matches a response id of the result, built from {id_columns}"
        hint = f"check the id columns hold the survey's values; {_REREAD_REMEDY}"
        raise AlignmentError(msg, hint=hint)
    return index, matched


def _describe_repeats(repeated: list[tuple[str, list[int]]]) -> str:
    shown = _shown([repr(rid) for rid in sorted(rid for rid, _ in repeated)])
    return f"the frame's response ids are not unique: {shown} repeat"


# --- Export -------------------------------------------------------------------------------------

_SUFFIXES: Final = (".csv", ".xlsx", ".parquet")
_SHEET_NAME_MAX: Final = 31  # Excel's limit on the length of a sheet name
_FIXED_SHEETS: Final = ("data", "settings", "provenance")
# The characters XML 1.0 excludes, so no workbook part can hold them: the C0 controls but
# tab, line feed and carriage return; the surrogates; and the noncharacters U+FFFE, U+FFFF.
_NOT_XML: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_NOT_IN_SHEET_NAME: Final = re.compile(r"[\\/?*:\[\]]")  # characters Excel refuses in a name


def export(
    result: Table | Coordinates | Survey, path: str | os.PathLike[str], *, overwrite: bool = False
) -> None:
    """Write a result to a CSV, Excel or parquet file, chosen by the file's suffix.

    A ``Table`` writes its frame, a ``Coordinates`` its ``to_frame()``, and a ``Survey`` its
    status: ``ssp_response_id``, ``ssp_included``, ``ssp_reasons`` and ``ssp_flags``. The
    frame's index is not written. By suffix, in any letter case:

    - ``.csv``: UTF-8 with a byte-order mark, so Excel opens it without garbled text, and
      LF line ends on every platform. Each float is written as the shortest text that
      reads back to the same value.
    - ``.xlsx``: the sheet ``data``, then one sheet per ``extra`` table under its name,
      then ``settings`` (each setting's dotted key and its value) and ``provenance`` (each
      dotted key and its value as JSON text). Text is always stored as text, so a value
      such as ``"=1+1"`` never becomes a formula; a missing value is an empty cell.
    - ``.parquet``: the table, and beside it ``<stem>.json``, the sidecar holding the
      settings, provenance, notes, each column's kind and the table's hash, which reading
      the table back needs. A ``Coordinates`` sidecar also holds the circumplex, the
      origin and the label and axis column names.

    Only the Excel file holds a ``Table``'s ``extra`` tables. Each file is written to a
    temporary file in the same folder and then moved into place, so an export that fails
    leaves an existing file as it was; a parquet export replaces the table and its sidecar
    together or not at all.

    Parameters
    ----------
    result : Table, Coordinates or Survey
        The result to write.
    path : str or os.PathLike
        The file to write; its folder must exist.
    overwrite : bool, optional
        Whether to replace an existing file (and, for parquet, an existing
        ``<stem>.json``); false by default.

    Raises
    ------
    TypeError
        If ``result`` is not a ``Table``, ``Coordinates`` or ``Survey``. For parquet and
        Excel, also if the provenance holds a value that is not JSON. For parquet, also if
        a column holds values no saved column kind describes (see ``write_parquet``); for
        Excel, if a cell holds a date and time with a time zone, which Excel cannot store
        (openpyxl raises it; remove the zone first, for example with
        ``Series.dt.tz_convert(None)``).
    ValueError
        For parquet and Excel, if the provenance holds a non-finite float; for parquet,
        also if it records no operation as text.
    FileFormatError
        If the suffix is not ``.csv``, ``.xlsx`` or ``.parquet``. For Excel, also if a text
        cell, a column name included, holds a character Excel cannot store (a control
        character other than tab, line feed and carriage return, a lone surrogate, U+FFFE
        or U+FFFF), a cell holds bytes or an infinite number, or an ``extra`` table's name cannot
        name a sheet: Excel allows 1 to 31 characters, none of them a backslash, slash,
        question mark, asterisk, colon, square bracket or a character a cell cannot store,
        no apostrophe at either end, and compares sheet names ignoring case, so the name
        must differ from every other sheet's. The message names the cell or the sheet.
    OutputFileExistsError
        If the file, or for parquet its ``<stem>.json``, exists and ``overwrite`` is false.
    OutputFileLockedError
        If a file cannot be written or replaced because of its permissions: it is read-only
        (refused on every system, before anything is moved), or open in Excel on Windows.
        The hint suggests closing it or making it writable.

    References
    ----------
    Spec 6.16: ``export`` chooses what to write by the target's suffix, and a target held
    open elsewhere raises ``OutputFileLockedError``.
    """
    frame = result_frame(result)
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in _SUFFIXES:
        msg = f"cannot tell what to write to {target.name!r} from its suffix {suffix!r}; "
        msg += "export writes .csv, .xlsx and .parquet files"
        raise FileFormatError(msg)
    sidecar = target.with_suffix(".json")
    if not overwrite:
        _refuse_existing(target, sidecar if suffix == ".parquet" else None)
    if suffix == ".csv":
        write_csv(frame, target)
    elif suffix == ".xlsx":
        _write_xlsx(result, frame, target)
    else:
        name = result.name if isinstance(result, Table) else target.stem
        with replacing_pair(target, sidecar) as (table_temp, sidecar_temp):
            write_table(result, frame, table_temp, sidecar_temp, name=name)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a frame as the CSV file ``export`` writes, through ``replacing``.

    The file is UTF-8 with a byte-order mark and LF line ends; the index is not written.

    Parameters
    ----------
    frame : pandas.DataFrame
        The table to write.
    path : pathlib.Path
        The file; an existing file is replaced, or left as it was if the write fails.

    Raises
    ------
    OutputFileLockedError
        If the file is read-only or open in another program; the message names it.
    """
    with replacing(path) as temp, temp.open("w", encoding="utf-8-sig", newline="") as out:
        frame.to_csv(out, index=False, lineterminator="\n")


def write_table(
    result: Result, frame: pd.DataFrame, table: Path, sidecar: Path, *, name: str
) -> RunSidecar:
    """Write a result's table as parquet and its sidecar as JSON, as ``export`` writes them.

    Parameters
    ----------
    result : Table, Coordinates or Survey
        The result.
    frame : pandas.DataFrame
        Its table, ``result_frame(result)``.
    table : pathlib.Path
        The parquet file to write.
    sidecar : pathlib.Path
        The sidecar file to write, as UTF-8 with LF line ends.
    name : str
        The name the sidecar records.

    Returns
    -------
    RunSidecar
        The sidecar written.

    Raises
    ------
    TypeError
        If a column holds values no saved column kind describes (see ``write_parquet``), or
        the provenance holds a value that is not JSON.
    ValueError
        If the provenance records no operation as text, or holds a non-finite float.
    """
    columns = write_parquet(frame, table)
    record = run_sidecar(result, frame, columns, name=name)
    sidecar.write_text(json_text(record), encoding="utf-8", newline="\n")
    return record


def _refuse_existing(target: Path, sidecar: Path | None) -> None:
    """Raise ``OutputFileExistsError`` if the target or its sidecar exists."""
    for existing in (target, sidecar):
        if existing is not None and existing.exists():
            msg = f"{os.fspath(existing)!r} already exists"
            if existing is sidecar:
                msg += f"; exporting to {target.name!r} also writes its sidecar there"
            raise OutputFileExistsError(msg, hint="pass overwrite=True to replace it")


@contextlib.contextmanager
def replacing(path: Path) -> Generator[Path, None, None]:
    """Give a temporary path beside ``path``; when the block succeeds, move it onto ``path``.

    The temporary file is in ``path``'s folder, so one ``os.replace`` either puts the
    whole new file in place or leaves ``path`` as it was. It is removed when the block
    fails.

    Parameters
    ----------
    path : pathlib.Path
        The file to write; an existing file is replaced.

    Yields
    ------
    pathlib.Path
        A path in the same folder that does not exist yet, for the block to write the new
        file to.

    Raises
    ------
    OutputFileLockedError
        If writing or moving the file raises ``PermissionError``, as replacing a file open
        in Excel does on Windows; the message names ``path``.
    """
    temp = _beside(path, "tmp")
    try:
        with locked_as(path):
            _refuse_read_only(path)
            yield temp
            temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@contextlib.contextmanager
def replacing_pair(table: Path, sidecar: Path) -> Generator[tuple[Path, Path], None, None]:
    """Give temporary paths beside a table and its sidecar; on success, move both into place.

    Both files are replaced, or neither is. An existing table is first moved aside to a
    backup in its folder; then the new table and the new sidecar are moved in. If either
    move fails, the backup is put back, or the new table removed when there was none
    before, so the old pair is left as it was. The backup is deleted once both are in
    place, and the temporary files are removed when the block fails.

    Parameters
    ----------
    table : pathlib.Path
        The table file to write; an existing file is replaced.
    sidecar : pathlib.Path
        Its sidecar file; an existing file is replaced.

    Yields
    ------
    tuple of pathlib.Path
        The paths, beside ``table`` and ``sidecar`` and not existing yet, for the block to
        write the new table and the new sidecar to.

    Raises
    ------
    OutputFileLockedError
        If writing or moving a file raises ``PermissionError``; the message names the
        sidecar when moving it in failed, and the table otherwise.
    """
    table_temp, sidecar_temp, backup = _beside(table, "tmp"), _beside(sidecar, "tmp"), None
    try:
        with locked_as(sidecar):
            _refuse_read_only(sidecar)
        with locked_as(table):
            _refuse_read_only(table)
            yield table_temp, sidecar_temp
            if table.exists():
                backup = _beside(table, "bak")
                table.replace(backup)
        try:
            with locked_as(table):
                table_temp.replace(table)
            with locked_as(sidecar):
                sidecar_temp.replace(sidecar)
        except BaseException:
            if backup is None:
                table.unlink(missing_ok=True)
            else:
                backup.replace(table)
            raise
        if backup is not None:
            backup.unlink()
    finally:
        table_temp.unlink(missing_ok=True)
        sidecar_temp.unlink(missing_ok=True)


def _beside(path: Path, kind: str) -> Path:
    """Return a new hidden path in ``path``'s folder for a temporary or backup copy of it."""
    return path.with_name(f".{path.name}.{secrets.token_hex(8)}.{kind}")


def _refuse_read_only(path: Path) -> None:
    """Raise ``PermissionError`` if ``path`` exists and is read-only.

    Windows refuses to replace a read-only file but lets it be renamed, which would let a
    pair replacement move the old table aside and then fail; POSIX replaces it silently.
    Refusing first gives the same answer on every system, before anything is moved.
    """
    if path.exists() and not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, "the file is read-only", os.fspath(path))


@contextlib.contextmanager
def locked_as(
    path: Path,
    *,
    action: str = "written: it is read-only, open in another program",
    remedy: str = "make it writable",
) -> Generator[None, None, None]:
    """Raise a ``PermissionError`` in the block as ``OutputFileLockedError`` naming ``path``.

    Parameters
    ----------
    path : pathlib.Path
        The file or folder the message names.
    action : str, optional
        What cannot be done to it and why, completing ``"<path> cannot be "``; by default
        ``"written: it is read-only, open in another program"``. The message ends
        ``", or its folder is not writable"``.
    remedy : str, optional
        What the hint suggests besides closing the file, ``"make it writable"`` by
        default.

    Yields
    ------
    None
        Control, for the block that writes or moves ``path``.

    Raises
    ------
    OutputFileLockedError
        If the block raises ``PermissionError``, which it is chained to.
    """
    try:
        yield
    except PermissionError as err:
        msg = f"{os.fspath(path)!r} cannot be {action}, or its folder is not writable"
        hint = f"close the file, for example in Excel, or {remedy}, and try again"
        raise OutputFileLockedError(msg, hint=hint) from err


def _write_xlsx(result: Result, frame: pd.DataFrame, target: Path) -> None:
    """Write the data, extra, settings and provenance sheets of an Excel export."""
    from openpyxl import Workbook

    extra = result.extra if isinstance(result, Table) else {}
    _check_sheet_names(list(extra))
    sheets: list[tuple[str, Iterable[Sequence[object]]]] = [("data", _frame_rows(frame))]
    sheets += [(name, _frame_rows(table.frame)) for name, table in extra.items()]
    sheets.append(("settings", _setting_rows(dump_json(result.settings))))
    sheets.append(("provenance", _provenance_rows(plain_json(result.provenance))))
    # Built in memory, not in openpyxl's write-only mode, which streams each sheet to a
    # temporary file of its own that a refused cell would leave open.
    book = Workbook()
    book.remove(book.worksheets[0])  # the empty sheet a new workbook starts with
    for title, rows in sheets:
        _add_sheet(book, title, rows)
    with replacing(target) as temp:
        book.save(temp)


def _check_sheet_names(names: Sequence[str]) -> None:
    """Raise ``FileFormatError`` for an extra table whose name cannot name its own sheet."""
    taken: dict[str, str] = {name.casefold(): name for name in _FIXED_SHEETS}
    for name in names:
        prefix = f"the extra table {name!r} cannot name an Excel sheet: "
        if not 0 < len(name) <= _SHEET_NAME_MAX:
            msg = f"{prefix}Excel allows 1 to {_SHEET_NAME_MAX} characters, and it has {len(name)}"
            raise FileFormatError(msg)
        forbidden = _NOT_IN_SHEET_NAME.search(name) or _NOT_XML.search(name)
        if forbidden is not None:
            msg = f"{prefix}it holds {_char_name(forbidden.group())}, which Excel does not allow "
            msg += "in a sheet name"
            raise FileFormatError(msg)
        if name.startswith("'") or name.endswith("'"):
            msg = f"{prefix}Excel does not allow a sheet name to start or end with an apostrophe"
            raise FileFormatError(msg)
        # Excel compares sheet names ignoring case; openpyxl would rename a repeat silently.
        clash = taken.get(name.casefold())
        if clash is not None:
            msg = f"{prefix}the sheet {clash!r} has that name, and Excel compares sheet names "
            msg += "ignoring case"
            raise FileFormatError(msg)
        taken[name.casefold()] = name


def _frame_rows(frame: pd.DataFrame) -> Iterator[list[object]]:
    """Yield a frame's column names, then each row's values with ``None`` for a missing one."""
    names: list[object] = list(frame.columns)
    yield names
    columns = [column_values(frame, name) for name in names]
    yield from (list(row) for row in zip(*columns, strict=True))


def _dotted(table: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Yield each leaf of nested tables under its dotted key; an empty table is a leaf."""
    for key, value in table.items():
        if isinstance(value, Mapping) and value:
            yield from _dotted(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", value


def _setting_rows(settings: Mapping[str, Any]) -> Iterator[list[object]]:
    """Yield the settings sheet: a scalar setting as its value, any other as JSON text."""
    yield ["key", "value"]
    for key, value in _dotted(settings):
        scalar = value is None or isinstance(value, (str, int, float))
        yield [key, value if scalar else canonical_json(value).decode("utf-8")]


def _provenance_rows(provenance: Mapping[str, Any]) -> Iterator[list[object]]:
    """Yield the provenance sheet: each dotted key with its value as JSON text."""
    yield ["key", "value"]
    for key, value in _dotted(provenance):
        yield [key, canonical_json(value).decode("utf-8")]


def _add_sheet(book: Workbook, title: str, rows: Iterable[Sequence[object]]) -> None:
    """Add a sheet of rows, the first being the header; text cells are stored as text."""
    sheet = book.create_sheet(title)
    header: Sequence[object] = ()
    for row, values in enumerate(rows, start=1):
        if row == 1:
            header = values
        for column, value in enumerate(values, start=1):
            problem = _cell_problem(value)
            if problem is not None:
                what, hint = problem
                msg = f"{_cell_name(title, header, row, column)} holds {what}"
                raise FileFormatError(msg, hint=hint)
            cell = sheet.cell(row=row, column=column)
            cell.value = value
            if isinstance(value, str):
                cell.data_type = "s"  # text, never a formula ("=1+1") or an error ("#N/A")


def _cell_problem(value: object) -> tuple[str, str] | None:
    """Return what a cell holds that Excel cannot store, and the hint; ``None`` if nothing."""
    if isinstance(value, float) and not math.isfinite(value):
        return f"{value!r}; Excel cannot store an infinite number", ""
    if isinstance(value, bytes | bytearray):
        return "bytes; Excel stores text", "decode the column to text first"
    # openpyxl refuses only some of these, and writes the rest into a file that cannot be
    # opened.
    forbidden = _NOT_XML.search(value) if isinstance(value, str) else None
    if forbidden is not None:
        what = f"{_char_name(forbidden.group())}, which Excel cannot store"
        return what, "remove it from the text first"
    return None


def _char_name(char: str) -> str:
    """Name a character for a message: itself if printable, else its code point (``U+FFFF``)."""
    return f"the character {char!r}" if char.isprintable() else f"the character U+{ord(char):04X}"


def _cell_name(title: str, header: Sequence[object], row: int, column: int) -> str:
    """Name a cell for a message: its reference, its sheet and its column's header."""
    from openpyxl.utils import get_column_letter

    reference = f"{get_column_letter(column)}{row}"
    return f"cell {reference} of sheet {title!r} (column {header[column - 1]!r})"
