"""The records the workspace writes: a project's file and manifest, dataset records, sidecars.

A project folder is recognised by its project file (``ProjectFile``), and what it holds is
listed by its manifest (``Manifest``). Each dataset keeps a record (``DatasetRecord``) of how
its raw file is read and the hashes of its frozen files. A saved result is one table
(``result_frame``) and one sidecar (``RunSidecar``). The sidecar is the authoritative record:
it holds the settings, provenance and notes, each column's kind, the frame's hash and, for
coordinates, everything else ``Coordinates`` needs to be rebuilt.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias, cast

from pydantic import Field, JsonValue, StrictInt, StrictStr, field_validator

from soundscapy._frames import ColumnKind, frame_hash, new_frame
from soundscapy._model import COL_RESPONSE_ID, FrozenModel, dump_json
from soundscapy.distribution.coordinates import Coordinates, OriginSegment, _axis_columns
from soundscapy.instrument import Circumplex
from soundscapy.provenance import canonical_json
from soundscapy.survey.read import ReadOptions, Survey
from soundscapy.tables import Table
from soundscapy.workspace._layout import file_name_problem

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from soundscapy.provenance import JSONValue

__all__ = [
    "PROJECT_FORMAT",
    "SIDECAR_FORMAT",
    "ContextTableRecord",
    "CoordinatesRecord",
    "DatasetEntry",
    "DatasetRecord",
    "Manifest",
    "ProjectFile",
    "RegisteredFile",
    "Result",
    "ResultKind",
    "RunEntry",
    "RunSidecar",
    "json_text",
    "plain_json",
    "result_frame",
    "result_kind",
    "run_sidecar",
]

Result: TypeAlias = Table | Coordinates | Survey
"""A result that can be saved or exported."""

ResultKind = Literal["coordinates", "table", "status"]
"""What a saved table holds: projected coordinates, a ``Table``, or a survey's status."""

SIDECAR_FORMAT: Final = 1
"""The version of the sidecar layout that ``RunSidecar`` describes."""

PROJECT_FORMAT: Final = 1
"""The version of the project folder layout that ``ProjectFile`` records."""


class ProjectFile(FrozenModel):
    """The project file, ``soundscapy-project.toml``: what marks a folder as a project.

    Attributes
    ----------
    format : {1}
        The version of the project folder layout.
    created_utc : str
        When the project was created, in UTC, as ``YYYY-MM-DDTHH:MM:SSZ``.
    soundscapy_version : str
        The soundscapy version that created it.
    """

    format: Literal[1]
    created_utc: StrictStr
    soundscapy_version: StrictStr


class DatasetEntry(FrozenModel):
    """A dataset as the manifest lists it: the hashes of its frozen files.

    Attributes
    ----------
    raw_hash : str
        The ``h1`` hash of the raw file's bytes.
    context : dict of str to str
        Each context table's level, mapped to the ``h1`` hash of its file's bytes.
    """

    raw_hash: StrictStr
    context: dict[StrictStr, StrictStr]


class ContextTableRecord(FrozenModel):
    """A context table as its dataset's record lists it.

    Attributes
    ----------
    suffix : {".csv", ".tsv"}
        The suffix of the stored file, ``context/<level><suffix>``, which tells its delimiter.
    hash : str
        The ``h1`` hash of the file's bytes.
    """

    suffix: Literal[".csv", ".tsv"]
    hash: StrictStr


class DatasetRecord(FrozenModel):
    """A dataset's record, ``datasets/<name>/dataset.toml``: how its raw file is read.

    Only the workspace writes it. Opening the dataset reads the raw file again with these
    options, after checking it against the recorded hash; a context table is checked
    against its hash whenever it is handed out.

    Attributes
    ----------
    source : str
        The name of the file the raw data was copied from, which the raw file keeps: a
        file name macOS, Linux and Windows all accept, with no folder in it (see
        ``file_name_problem``), so the raw file stays inside the dataset's ``raw`` folder.
    raw_hash : str
        The ``h1`` hash of the raw file's bytes.
    read_options : ReadOptions
        The options the raw file is read with, ``format`` and ``delimiter`` resolved.
    n_rows : int
        The number of responses read when the dataset was added, blank rows excluded.
    context : dict of str to ContextTableRecord
        Each context table's level, such as ``"location"``, mapped to its record.
    """

    source: StrictStr
    raw_hash: StrictStr
    read_options: ReadOptions
    n_rows: StrictInt = Field(ge=0)
    context: dict[StrictStr, ContextTableRecord]

    @field_validator("source")
    @classmethod
    def _portable_file_name(cls, source: str) -> str:
        problem = file_name_problem(source)
        if problem is not None:
            msg = f"the raw file name {source!r} is not allowed: {problem}"
            raise ValueError(msg)
        return source


class RunEntry(FrozenModel):
    """A saved run as the manifest lists it: the hashes of its table and its sidecar.

    Attributes
    ----------
    frame_hash : str
        The ``h1`` hash of the run's table, as ``frame_hash`` computes it and its sidecar
        records it.
    sidecar_hash : str
        The ``h1`` hash of the bytes of the run's sidecar, ``<table>.json``, so that a run
        saved again with the same table but other settings, provenance or notes is told
        apart from the one it replaced.
    """

    frame_hash: StrictStr
    sidecar_hash: StrictStr


class RegisteredFile(FrozenModel):
    """A registered angle set or circumplex file as the manifest lists it.

    Attributes
    ----------
    name : str
        The name the file declares.
    version : str
        The version the file declares.
    hash : str
        The ``h1`` hash of the file's bytes.
    """

    name: StrictStr
    version: StrictStr
    hash: StrictStr


class Manifest(FrozenModel):
    """The manifest, ``manifest.json``: everything a project holds.

    Every change to a project is committed by replacing the manifest, once each file the
    change moves is in place, with one that lists the project as the change leaves it, its
    revision one more. Replacing it is the commit point: a file or folder the manifest does
    not list is not part of the project. A change that fails or is killed after its commit
    began is put back, and the manifest is then written again, listing what it listed, its
    revision one more.

    Attributes
    ----------
    revision : int
        How many times the manifest has been written since the project was created: 0 in a
        new project, and one more for each change committed and each one put back. A reader
        that read one revision and meets another knows the project changed while it read,
        even when both list the same files and hashes.
    datasets : dict of str to DatasetEntry
        Each dataset's name, mapped to its entry.
    runs : dict of str to RunEntry
        Each saved run's name, mapped to its entry.
    angle_sets : tuple of RegisteredFile
        The registered angle set files.
    circumplexes : tuple of RegisteredFile
        The registered circumplex files.
    """

    revision: StrictInt = Field(ge=0)
    datasets: dict[StrictStr, DatasetEntry]
    runs: dict[StrictStr, RunEntry]
    angle_sets: tuple[RegisteredFile, ...]
    circumplexes: tuple[RegisteredFile, ...]


class CoordinatesRecord(FrozenModel):
    """What a coordinates sidecar adds to the saved table, so ``Coordinates`` can be rebuilt.

    Attributes
    ----------
    circumplex : Circumplex
        The instrument the coordinates were projected onto, in full.
    origin : tuple of OriginSegment
        Where the rows came from, in row order.
    labels : tuple of str
        The label columns of the saved table, in the order of ``Coordinates.labels``.
    axes : tuple of (str, str)
        The columns holding the x and the y coordinate, for example
        ``("ssp_ISOPleasant", "ssp_ISOEventful")``.
    """

    circumplex: Circumplex
    origin: tuple[OriginSegment, ...]
    labels: tuple[StrictStr, ...]
    axes: tuple[StrictStr, StrictStr]


class RunSidecar(FrozenModel):
    """The JSON sidecar of a saved table: everything needed to read the table back.

    Attributes
    ----------
    format : {1}
        The sidecar layout's version.
    kind : {"coordinates", "table", "status"}
        What the table holds.
    operation : str
        The operation that made the result, as ``provenance["operation"]`` names it.
    name : str
        The result's name.
    settings : dict
        The operation's settings in their file form; the operation's settings model
        validates them back.
    provenance : dict
        The provenance envelope as JSON values.
    notes : tuple of str
        The result's notes; empty for coordinates and a survey's status.
    columns : tuple of PlainColumn, CategoryColumn or DatetimeColumn
        Each column's name and kind, in column order.
    frame_hash : str
        The ``h1`` hash of the table, as ``frame_hash`` computes it.
    coordinates : CoordinatesRecord or None
        For ``kind = "coordinates"``, the circumplex, origin, label and axis columns;
        ``None`` for any other kind.
    """

    format: Literal[1]
    kind: ResultKind
    operation: StrictStr
    name: StrictStr
    settings: dict[str, JsonValue]
    provenance: dict[str, JsonValue]
    notes: tuple[StrictStr, ...]
    columns: tuple[ColumnKind, ...]
    frame_hash: StrictStr
    coordinates: CoordinatesRecord | None


def result_kind(result: object) -> ResultKind:
    """Return what a result's saved table holds.

    Parameters
    ----------
    result : Table, Coordinates or Survey
        The result.

    Returns
    -------
    {"coordinates", "table", "status"}
        ``"status"`` for a ``Survey``, whose saved table is its status.

    Raises
    ------
    TypeError
        If ``result`` is none of these.
    """
    if isinstance(result, Coordinates):
        return "coordinates"
    if isinstance(result, Survey):
        return "status"
    if isinstance(result, Table):
        return "table"
    raise _not_a_result(result)


def _not_a_result(value: object) -> TypeError:
    return TypeError(f"expected a Table, Coordinates or Survey, got {type(value).__name__}")


def result_frame(result: Result) -> pd.DataFrame:
    """Return the table a result is saved and exported as.

    Parameters
    ----------
    result : Table, Coordinates or Survey
        The result.

    Returns
    -------
    pandas.DataFrame
        A ``Table``'s frame itself (not a copy); a ``Coordinates``' ``to_frame()``; for a
        ``Survey``, its status: ``ssp_response_id``, ``ssp_included``, ``ssp_reasons`` and
        ``ssp_flags``.

    Raises
    ------
    TypeError
        If ``result`` is not a ``Table``, ``Coordinates`` or ``Survey``.
    """
    if isinstance(result, Coordinates):
        return result.to_frame()
    if isinstance(result, Survey):
        return new_frame({COL_RESPONSE_ID: result.response_id, **result.status.label_arrays()})
    if isinstance(result, Table):
        return result.frame
    raise _not_a_result(result)


def plain_json(value: object) -> Any:  # noqa: ANN401  # any JSON value, as json.loads returns it
    """Return a JSON value with every sequence as a list, checked as ``canonical_json`` does.

    Parameters
    ----------
    value : object
        A JSON value; tuples count as lists.

    Returns
    -------
    object
        The same value built from ``dict``, ``list``, ``str``, ``int``, ``float``, ``bool``
        and ``None``.

    Raises
    ------
    ValueError
        If a float is not finite; the message names its path.
    TypeError
        If a mapping key is not text or a value is not a JSON value; the message names its
        path.
    """
    # canonical_json checks the value at run time, which is what the cast relies on.
    return json.loads(canonical_json(cast("JSONValue", value)))


def run_sidecar(
    result: Result, frame: pd.DataFrame, columns: Sequence[ColumnKind], *, name: str
) -> RunSidecar:
    """Build the sidecar of a result's saved table.

    Parameters
    ----------
    result : Table, Coordinates or Survey
        The result.
    frame : pandas.DataFrame
        The table written, ``result_frame(result)``; its hash is recorded.
    columns : sequence of PlainColumn, CategoryColumn or DatetimeColumn
        The column kinds ``column_kinds(frame)`` returned.
    name : str
        The name to record.

    Returns
    -------
    RunSidecar
        The sidecar; ``json_text`` gives its file text.

    Raises
    ------
    TypeError
        If ``result`` is not a ``Table``, ``Coordinates`` or ``Survey``, or its provenance
        holds a value that is not JSON.
    ValueError
        If the provenance records no operation as text, or holds a non-finite float.
    """
    kind = result_kind(result)
    provenance = plain_json(result.provenance)
    operation = provenance.get("operation")
    if not isinstance(operation, str):
        msg = f'the result\'s provenance["operation"] is not text: {operation!r}'
        raise ValueError(msg)  # noqa: TRY004  # a malformed record, not a wrong argument type
    record = None
    if isinstance(result, Coordinates):
        record = CoordinatesRecord(
            circumplex=result.circumplex,
            origin=result.origin,
            labels=tuple(result.labels),
            axes=_axis_columns(result),
        )
    return RunSidecar(
        format=SIDECAR_FORMAT,
        kind=kind,
        operation=operation,
        name=name,
        settings=dump_json(result.settings),
        provenance=provenance,
        notes=result.notes if isinstance(result, Table) else (),
        columns=tuple(columns),
        frame_hash=frame_hash(frame),
        coordinates=record,
    )


def json_text(model: FrozenModel) -> str:
    """Return a JSON file's text, such as a sidecar's or the manifest's.

    The text is the model's file form as indented JSON, non-ASCII text kept, with one final
    newline.

    Parameters
    ----------
    model : FrozenModel
        The record, such as a ``RunSidecar`` or the ``Manifest``.

    Returns
    -------
    str
        The text; write it as UTF-8 with LF line ends on every platform.

    Raises
    ------
    ValueError
        If the record holds a non-finite float, which JSON cannot hold.
    """
    return json.dumps(dump_json(model), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
