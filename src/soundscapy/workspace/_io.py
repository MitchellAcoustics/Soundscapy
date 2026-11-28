"""Moving results in and out of the user's workspace.

``attach`` appends a result's columns to the user's own frame; ``export`` writes a result to
a CSV, Excel or parquet file. Every file is written through ``replacing``, which moves a
finished temporary file into place.
"""

from __future__ import annotations

import contextlib
import math
import os
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from soundscapy._frames import require_frame, with_columns, write_parquet
from soundscapy._log import logger
from soundscapy._model import (
    COL_ANGLE_SET,
    COL_FLAGS,
    COL_INCLUDED,
    COL_LANGUAGE,
    COL_REASONS,
    COL_RESPONSE_ID,
    axis_column,
    dump_json,
)
from soundscapy.distribution.coordinates import Coordinates, n
from soundscapy.errors import (
    AlignmentError,
    FileFormatError,
    OutputFileExistsError,
    OutputFileLockedError,
    _plural,
    _shown,
)
from soundscapy.provenance import canonical_json
from soundscapy.survey._ids import _id_text, check_unique, join_id_parts
from soundscapy.tables import Table
from soundscapy.workspace._records import plain_json, result_frame, run_sidecar, sidecar_text

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator, Sequence

    import pandas as pd
    from numpy.typing import NDArray
    from openpyxl import Workbook

    from soundscapy.survey.read import Survey
    from soundscapy.workspace._records import Result

__all__ = ["attach", "export"]

_LABELS: Final = (COL_INCLUDED, COL_REASONS, COL_FLAGS, COL_LANGUAGE, COL_ANGLE_SET)
_REREAD_REMEDY: Final = (
    "if the frame was re-read from the survey file, its ids may have lost their text "
    '(leading zeros, as when "007" reads as 7): re-read the file with every column as '
    "text, e.g. pd.read_csv(path, dtype=str)"
)


def attach(frame: pd.DataFrame, result: Coordinates) -> pd.DataFrame:
    """Append a result's ``ssp_`` columns to the user's own frame.

    Appends ``ssp_<axis id>`` for the x and the y axis (for example ``ssp_ISOPleasant``
    and ``ssp_ISOEventful``, dimensionless), then ``ssp_included``, ``ssp_reasons``,
    ``ssp_flags``, ``ssp_language`` and ``ssp_angle_set``. Rows are aligned by the rule
    that built the result's response ids, ``provenance["response_id_source"]``:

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
    result : Coordinates
        Projected responses from a survey.

    Returns
    -------
    pandas.DataFrame
        A new frame, with the added columns last and ``frame``'s index. Rows that match no
        response are null in every added column: NaN in the coordinate and text columns,
        and ``pd.NA`` in ``ssp_included``, a nullable ``"boolean"`` column, so
        ``frame[frame["ssp_included"]]`` still selects the included responses.

    Raises
    ------
    TypeError
        If ``frame`` is not a pandas ``DataFrame``.
    AlignmentError
        If an id column is missing from the frame, the frame's ids are not unique, no
        frame row matches (the hint names the re-reading remedy above), the frame's row
        count differs from the survey's when aligning by position, or the result records
        no known id source.
    ColumnCollisionError
        If an added column's name is already in the frame; ``attach`` never overwrites.
    """
    frame = require_frame(frame)
    n_rows = len(frame)
    x_axis, y_axis = result.circumplex.axes
    columns: dict[str, NDArray[Any]] = {
        axis_column(x_axis.id): result.xy[:, 0],
        axis_column(y_axis.id): result.xy[:, 1],
        **{name: result.labels[name] for name in _LABELS},
    }
    source = result.provenance.get("response_id_source")
    if source == "row":
        if n_rows != n(result):
            msg = "aligning by position needs the survey's row count: the frame has "
            msg += f"{n_rows} {_plural(n_rows, 'row')}; the survey has {n(result)}"
            raise AlignmentError(msg, hint="attach to survey.data, which always aligns")
        alignment, index, matched = "position", np.arange(n_rows), np.ones(n_rows, dtype=bool)
    elif source in ("column", "key"):
        alignment = "id"
        index, matched = _match_ids(frame, result)
    else:
        msg = f"the result records no known response id source: {source!r}"
        raise AlignmentError(msg)
    gathered = {name: values[index] for name, values in columns.items()}
    out = with_columns(frame, gathered, valid=matched)
    n_matched = int(matched.sum())
    message = f"attach: aligned by {alignment}; {n_matched} of {n_rows} frame rows matched"
    # Frame ids are unique, so each matched frame row is a distinct survey response.
    left_out = n(result) - n_matched
    if left_out:
        message += f"; {left_out} survey {_plural(left_out, 'response')} matched no frame row"
        logger.warning("%s; %s", message, _REREAD_REMEDY)
    else:
        logger.info("%s", message)
    return out


def _str_list(result: Coordinates, key: str) -> list[str]:
    """Return a provenance entry that must be a list of column names."""
    value = result.provenance.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        msg = f"the result's provenance[{key!r}] is not a list of column names: {value!r}"
        raise AlignmentError(msg)
    return list(value)


def _match_ids(
    frame: pd.DataFrame, result: Coordinates
) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    """Return, per frame row, its row in the result (0 if none) and whether it matched."""
    id_columns = _str_list(result, "response_id_columns")
    blank_ok = set(_str_list(result, "response_key_blank_ok"))
    missing = [column for column in id_columns if column not in frame.columns]
    if missing or not id_columns:
        msg = f"the frame lacks the response id columns {missing or id_columns}; "
        msg += f"the result's ids were built from {id_columns}"
        raise AlignmentError(msg, hint="attach to survey.data, which always aligns")
    n_rows = len(frame)
    parts = {column: _id_text(frame, column) for column in id_columns}
    ids, blank = join_id_parts(parts, blank_ok)
    usable = ~blank
    rows = np.flatnonzero(usable).tolist()
    check_unique(ids[usable].tolist(), rows, error=AlignmentError, describe=_describe_repeats)
    position = {rid: i for i, rid in enumerate(result.labels[COL_RESPONSE_ID].tolist())}
    index = np.zeros(n_rows, dtype=np.intp)
    matched = np.zeros(n_rows, dtype=bool)
    for row in rows:
        hit = position.get(ids[row])
        if hit is not None:
            index[row], matched[row] = hit, True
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
    leaves an existing file as it was.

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
        If ``result`` is not a ``Table``, ``Coordinates`` or ``Survey``; or, for parquet, a
        column holds values no saved column kind describes (see ``write_parquet``) or the
        provenance holds a value that is not JSON.
    ValueError
        For parquet, if the provenance records no operation as text or holds a non-finite
        float.
    FileFormatError
        If the suffix is not ``.csv``, ``.xlsx`` or ``.parquet``. For Excel, also if a text
        cell holds a control character Excel cannot store (any but tab, line feed and
        carriage return), a cell holds an infinite number, or an ``extra`` table's name
        cannot name a sheet: Excel allows 1 to 31 characters and compares sheet names
        ignoring case, so the name must differ from every other sheet's. The message
        names the cell or the sheet.
    OutputFileExistsError
        If the file, or for parquet its ``<stem>.json``, exists and ``overwrite`` is false.
    OutputFileLockedError
        If a file cannot be written or replaced because of its permissions, as when it is
        open in Excel on Windows; the hint suggests closing it.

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
        with replacing(target) as temp, temp.open("w", encoding="utf-8-sig", newline="") as out:
            frame.to_csv(out, index=False, lineterminator="\n")
    elif suffix == ".xlsx":
        _write_xlsx(result, frame, target)
    else:
        name = result.name if isinstance(result, Table) else target.stem
        # Entered in this order, the table is moved into place first and its sidecar second.
        with replacing(sidecar) as sidecar_temp, replacing(target) as table_temp:
            columns = write_parquet(frame, table_temp)
            text = sidecar_text(run_sidecar(result, frame, columns, name=name))
            sidecar_temp.write_text(text, encoding="utf-8", newline="\n")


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
    temp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    try:
        yield temp
        temp.replace(path)
    except OutputFileLockedError:
        raise  # already names its own file
    except PermissionError as err:
        msg = f"{os.fspath(path)!r} cannot be written: it is open in another program, "
        msg += "or its folder is not writable"
        hint = "close the file, for example in Excel, and try again"
        raise OutputFileLockedError(msg, hint=hint) from err
    finally:
        temp.unlink(missing_ok=True)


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
    columns = []
    for name in names:
        series = frame[name]
        missing = series.isna().to_list()
        columns.append(
            [None if gap else value for value, gap in zip(series.to_list(), missing, strict=True)]
        )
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
    from openpyxl.utils.exceptions import IllegalCharacterError

    sheet = book.create_sheet(title)
    header: Sequence[object] = ()
    for row, values in enumerate(rows, start=1):
        if row == 1:
            header = values
        for column, value in enumerate(values, start=1):
            if isinstance(value, float) and not math.isfinite(value):
                where = _cell_name(title, header, row, column)
                msg = f"{where} holds {value!r}; Excel cannot store an infinite number"
                raise FileFormatError(msg)
            cell = sheet.cell(row=row, column=column)
            try:
                cell.value = value
            except IllegalCharacterError as err:
                where = _cell_name(title, header, row, column)
                msg = f"{where} holds a control character, which Excel cannot store"
                raise FileFormatError(msg, hint="remove it from the text first") from err
            if isinstance(value, str):
                cell.data_type = "s"  # text, never a formula ("=1+1") or an error ("#N/A")


def _cell_name(title: str, header: Sequence[object], row: int, column: int) -> str:
    """Name a cell for a message: its reference, its sheet and its column's header."""
    from openpyxl.utils import get_column_letter

    reference = f"{get_column_letter(column)}{row}"
    return f"cell {reference} of sheet {title!r} (column {header[column - 1]!r})"
