"""Saving a result to a project as a run, reading the run back, and running an operation.

A run is one result saved under a name, in its own folder ``runs/<run>/``: the table as
``<table>.parquet``, its sidecar ``<table>.json`` and a copy ``<table>.csv`` to open in a
spreadsheet, where ``<table>`` says what the result is (``coordinates``, ``table`` or
``status``). The sidecar is the authoritative record of the settings, provenance and notes;
the manifest lists the run with the hash of its table. A reader restores each column's
kind, then checks the table's hash against both before trusting it. ``run`` opens a
dataset again, runs an operation on it under the project's settings and saves the result.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, get_args

from soundscapy._frames import array_kind, columns_float, frame_hash, numpy_column, read_parquet
from soundscapy._model import _UNSET, FrozenModel, _Unset, validate
from soundscapy.distribution.coordinates import Coordinates
from soundscapy.errors import (
    DataIntegrityError,
    DataReferenceError,
    ProjectFormatError,
    RunExistsError,
)
from soundscapy.projection.project import (
    ProjectionSettings,
    _project,
    _resolve_projection_settings,
)
from soundscapy.survey.context import ContextJoinSettings
from soundscapy.survey.read import ImportSettings
from soundscapy.tables import Table
from soundscapy.workspace._io import export, write_csv, write_table
from soundscapy.workspace._layout import (
    MAX_NAME_LENGTH,
    check_name,
    existing_name,
    run_dir,
    run_file,
)
from soundscapy.workspace._records import (
    ResultKind,
    RunEntry,
    RunSidecar,
    result_frame,
    result_kind,
)
from soundscapy.workspace._store import read_json, read_project, transaction

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import pandas as pd

    from soundscapy.profiles import ResolvedSettings
    from soundscapy.survey.read import Survey
    from soundscapy.workspace._records import Manifest
    from soundscapy.workspace._store import Transaction

__all__ = [
    "export_run",
    "prepare_run",
    "read_coordinates",
    "read_run",
    "run",
    "save_run",
    "stage_run",
]

# The settings model of each operation whose result a run can hold, by the name its
# provenance records: a sidecar's settings validate back into it.
_OPERATION_SETTINGS: Final[dict[str, type[FrozenModel]]] = {
    "read_survey": ImportSettings,
    "project": ProjectionSettings,
    "join_context": ContextJoinSettings,
}
_KINDS: Final[tuple[ResultKind, ...]] = get_args(ResultKind)
# The column kinds a label can be saved as and read back as the array it was.
_LABEL_KINDS: Final = frozenset({"boolean", "float64", "text"})
_CHANGED_HINT: Final = (
    "the run's files were changed after it was saved; save the result again, or run the "
    "operation again"
)


@dataclasses.dataclass(frozen=True)
class _Operation:
    """How ``run`` drives an operation, as the two private halves of its public function.

    ``resolve`` takes the survey, the keywords ``settings_keywords`` names and the project's
    ``settings.toml`` pair, and resolves the operation's settings; ``body`` takes the survey,
    that resolution, the keywords ``keywords`` names, the project's instruments and the
    dataset's name, and returns the result. The public function calls the same two, so a
    run and a call of it on a survey ``open_dataset`` returned cannot differ. A keyword the
    caller leaves out is passed unset.
    """

    resolve: Callable[..., ResolvedSettings[Any]]
    settings_keywords: tuple[str, ...]
    body: Callable[..., Coordinates]
    keywords: tuple[str, ...]


# The operations run drives, by name.
_OPERATIONS: Final[Mapping[str, _Operation]] = {
    "project": _Operation(
        resolve=_resolve_projection_settings,
        settings_keywords=(
            "formulation",
            "angles",
            "on_uncovered",
            "on_low_confidence",
            "settings",
            "profile",
        ),
        body=_project,
        keywords=("angle_sets", "carry"),
    ),
}


def save_run(
    project: str | os.PathLike[str],
    name: str,
    result: Table | Coordinates | Survey,
    *,
    overwrite: bool = False,
) -> None:
    """Save a result to a project as a run, to read back later with ``read_run``.

    The run's folder, ``runs/<name>/``, holds the result's table as parquet, its sidecar as
    JSON and a CSV copy, each named for what the result is: ``coordinates`` for a
    ``Coordinates``, ``table`` for a ``Table`` and ``status`` for a ``Survey``, whose table
    is its status (``ssp_response_id``, ``ssp_included``, ``ssp_reasons`` and
    ``ssp_flags``). The sidecar holds the settings, provenance and notes, each column's kind
    and the table's hash, and for coordinates their circumplex, origin and label and axis
    columns; the CSV is the file ``export`` writes. The manifest then lists the run with
    its table's hash. A ``Table``'s ``extra`` tables are not saved.

    The run is written in one change to the project: if anything fails, the project is
    left as it was, an old run of the name included.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    name : str
        The run's name: 1 to 64 ASCII letters, digits, ``.``, ``_`` or ``-``, starting with
        a letter or digit. Names equal after case-folding are the same name.
    result : Table, Coordinates or Survey
        The result to save.
    overwrite : bool, optional
        Whether to replace a run of the same name; false by default. The new run replaces
        the old one whole and keeps the name the old one was saved under.

    Raises
    ------
    ProjectFormatError
        If ``project`` is not a project, or ``name`` breaks the name rule.
    RunExistsError
        If the project holds a run of that name and ``overwrite`` is false.
    TypeError
        If ``result`` is not a ``Table``, ``Coordinates`` or ``Survey``, a column holds
        values no saved column kind describes, a ``Coordinates`` label is not a bool,
        float64 or text array, which would not read back as the array it was (the
        message names the label), or the provenance holds a value that is not JSON.
    ValueError
        If the provenance records no operation as text, or holds a non-finite float.
    DataReferenceError
        If the operation the provenance records has no settings model a run can be read
        back with; the message lists the operations that have one.
    OutputFileLockedError
        If the old run cannot be moved aside because one of its files is open in another
        program, as Excel holds a file on Windows; the old run is kept.

    References
    ----------
    Spec 6.18: a run's folder holds the table as parquet, its authoritative JSON sidecar
    and a CSV copy, and ``save_run`` without ``overwrite=True`` refuses an existing run.
    """
    root = Path(project)
    manifest = read_project(root)[1]
    stored = _run_name(manifest, name, overwrite=overwrite)
    kind, frame = prepare_run(result)
    runs = dict(manifest.runs)
    with transaction(root) as txn:
        runs[stored] = stage_run(txn, stored, result, kind, frame)
        txn.commit(manifest.model_copy(update={"runs": runs}))


def _run_name(manifest: Manifest, name: str, *, overwrite: bool) -> str:
    """Return the name a run is saved under, once the name rule and ``overwrite`` allow it.

    A run of the same name after case-folding is replaced under the name it was saved under.
    """
    check_name(name, what="run")
    existing = existing_name(name, manifest.runs)
    if existing is not None and not overwrite:
        msg = f"the project already holds the run {existing!r}"
        if existing != name:
            msg += f", which is the same name as {name!r}"
        raise RunExistsError(msg, hint="pass overwrite=True to replace it")
    return name if existing is None else existing


def prepare_run(result: Table | Coordinates | Survey) -> tuple[ResultKind, pd.DataFrame]:
    """Check a result can be saved as a run, and return what its saved table holds and is.

    Call it before opening the change that saves the run, so a result refused here leaves
    the project, and any change an interrupted call left in it, as they were.

    Parameters
    ----------
    result : Table, Coordinates or Survey
        The result to save.

    Returns
    -------
    tuple of (str, pandas.DataFrame)
        ``result_kind(result)`` and ``result_frame(result)``, for ``stage_run``.

    Raises
    ------
    TypeError
        If ``result`` is not a ``Table``, ``Coordinates`` or ``Survey``, or a
        ``Coordinates`` label is not a bool, float64 or text array (the message names the
        label).
    """
    kind = result_kind(result)
    frame = result_frame(result)
    if isinstance(result, Coordinates):
        _check_labels(result)
    return kind, frame


def stage_run(
    txn: Transaction,
    run: str,
    result: Table | Coordinates | Survey,
    kind: ResultKind,
    frame: pd.DataFrame,
) -> RunEntry:
    """Write a run's folder into a change to a project, as ``save_run`` saves it.

    Parameters
    ----------
    txn : Transaction
        The change; committing it puts the folder at ``runs/<run>/``, replacing any there.
    run : str
        The run's name, already checked against the name rule and the runs the project
        holds.
    result : Table, Coordinates or Survey
        The result to save.
    kind : {"coordinates", "table", "status"}
        What its saved table holds, as ``prepare_run`` returned it.
    frame : pandas.DataFrame
        Its saved table, as ``prepare_run`` returned it.

    Returns
    -------
    RunEntry
        The run's manifest entry, for the manifest the change commits.

    Raises
    ------
    TypeError, ValueError, DataReferenceError
        As ``save_run`` raises them for a column, the provenance or the operation.
    """
    folder = txn.stage_folder(run_dir(run))
    sidecar = write_table(
        result,
        frame,
        folder / run_file(run, kind, ".parquet").name,
        folder / run_file(run, kind, ".json").name,
        name=result.name if isinstance(result, Table) else run,
    )
    _settings_model(sidecar.operation)
    write_csv(frame, folder / run_file(run, kind, ".csv").name)
    return RunEntry(frame_hash=sidecar.frame_hash)


def read_run(project: str | os.PathLike[str], name: str) -> Table:
    """Read a saved run back as a ``Table``, after checking its table's hash.

    Any run reads back as a ``Table``: its frame, with each column restored in this
    pandas (text in its own text dtype, nulls kept; a numpy boolean or integer column as
    pandas' nullable ``"boolean"`` or ``"Int64"``), the settings validated into the model
    of the operation that made the result, the provenance and the notes. The name is the
    saved ``Table``'s name, or else the run's. Use ``read_coordinates`` to rebuild a saved
    ``Coordinates``.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    name : str
        The run's name; names equal after case-folding are the same name.

    Returns
    -------
    Table
        The saved table and its records.

    Raises
    ------
    ProjectFormatError
        If ``project`` is not a project; if the run's folder does not hold exactly one
        sidecar, or its parquet file is missing (the message names it); or if the sidecar
        is not UTF-8 JSON describing the table, or its settings do not validate.
    DataReferenceError
        If the manifest lists no run of that name (the message lists the runs), or the
        sidecar names an operation with no settings model.
    DataIntegrityError
        If the table's hash is not the one its sidecar and the manifest record; the
        message names the file and both hashes.
    FileFormatError
        If the parquet file was changed or damaged so that it is no parquet file pyarrow
        can read, or its columns are not those its sidecar lists; the message names it.

    References
    ----------
    Spec 6.18: ``read_run`` returns a saved run as a ``Table``.
    """
    run, sidecar, frame = _read_saved(Path(project), name)
    return _table(run, sidecar, frame)


def read_coordinates(project: str | os.PathLike[str], name: str) -> Coordinates:
    """Rebuild a saved ``Coordinates``, equal to the one ``save_run`` saved.

    The coordinates are rebuilt from the run's table and sidecar alone: ``xy`` from the
    two axis columns, NaN where a row was not projected; each label in its saved order, a
    boolean label as numpy ``bool`` and a text label as an object array of ``str``; the
    circumplex, origin and provenance as saved; and the settings validated into
    ``ProjectionSettings``. No registered or shipped file is read, so a run still reads
    back after an instrument it used has changed.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    name : str
        The run's name; names equal after case-folding are the same name.

    Returns
    -------
    Coordinates
        The saved coordinates.

    Raises
    ------
    ProjectFormatError
        If the run holds another kind of result; the message names its kind. Also for
        every reason ``read_run`` raises it.
    TypeError
        If the sidecar records a label of a kind other than ``"boolean"``, ``"float64"``
        or ``"text"``, which does not read back as the array it was and ``save_run``
        never saves; the message names the label.
    DataReferenceError, DataIntegrityError, FileFormatError
        As ``read_run`` raises them.

    References
    ----------
    Spec 6.18 and 6.10: coordinates sidecars store the circumplex and origin, so
    ``read_coordinates`` rebuilds an equal object, its settings validated into
    ``ProjectionSettings``.
    """
    run, sidecar, frame = _read_saved(Path(project), name)
    return _coordinates(run, sidecar, frame)


def export_run(
    project: str | os.PathLike[str],
    run: str,
    path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> None:
    """Write a saved run to a CSV, Excel or parquet file, as ``export`` writes a result.

    The run is read back first, its table's hash checked. A coordinates run is rebuilt as
    ``read_coordinates`` rebuilds it, so a parquet export keeps the sidecar that rebuilds
    the coordinates; any other run is exported as the ``Table`` ``read_run`` returns.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    run : str
        The run's name; names equal after case-folding are the same name.
    path : str or os.PathLike
        The file to write, its suffix ``.csv``, ``.xlsx`` or ``.parquet``; its folder
        must exist.
    overwrite : bool, optional
        Whether to replace an existing file (and, for parquet, an existing
        ``<stem>.json``); false by default.

    Raises
    ------
    ProjectFormatError, DataReferenceError, DataIntegrityError, FileFormatError
        As ``read_run`` and ``read_coordinates`` raise them.
    TypeError
        As ``read_coordinates`` raises it for a coordinates run.
    FileFormatError, OutputFileExistsError, OutputFileLockedError
        As ``export`` raises them for the target.

    References
    ----------
    Spec 6.18: ``export_run`` copies a saved run to a CSV, xlsx or parquet path, by suffix.
    """
    stored, sidecar, frame = _read_saved(Path(project), run)
    result: Table | Coordinates
    if sidecar.kind == "coordinates":
        result = _coordinates(stored, sidecar, frame)
    else:
        result = _table(stored, sidecar, frame)
    export(result, path, overwrite=overwrite)


def run(
    project: str | os.PathLike[str],
    operation: str,
    dataset: str,
    *,
    name: str | _Unset = _UNSET,
    overwrite: bool = False,
    **kwargs: Any,  # the operation's own keywords, forwarded to it
) -> Coordinates:
    """Run an operation on a project's dataset under the project's settings, and save it.

    The dataset is opened again on every run, as ``open_dataset`` opens it: its raw file
    checked against its hash and read under ``mapping.toml`` and ``settings.toml`` as they
    now stand. The operation then runs as its public function runs on the survey
    ``open_dataset`` returns, ``settings.toml`` ranked just above the profile and the
    project's registered instruments looked up before the shipped ones: the coordinates of
    ``run(p, "project", d)`` equal those of ``project(open_dataset(p, d))`` but for when
    they were made and the origin's dataset, which is here the dataset's name in the
    project. The result is saved as ``save_run`` saves it. No earlier run's file is read: a
    run is a record, never an input.

    The one operation is ``"project"``, which projects the survey as ``project()`` does.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    operation : {"project"}
        The operation to run.
    dataset : str
        The dataset's name; names equal after case-folding are the same name.
    name : str, optional
        The run's name, by ``save_run``'s name rule; left unset, ``"<dataset>-<operation>"``
        with the dataset's name as the project holds it, such as ``"isd-project"``.
    overwrite : bool, optional
        Whether to replace a run of the same name; false by default.
    **kwargs
        The operation's own keywords: for ``"project"``, those of ``project()``
        (``formulation``, ``angles``, ``on_uncovered``, ``on_low_confidence``,
        ``angle_sets``, ``settings``, ``carry`` and ``profile``), which win over
        ``settings.toml`` as they do there.

    Returns
    -------
    Coordinates
        The result, as saved; ``read_coordinates(project, name)`` rebuilds it.

    Raises
    ------
    DataReferenceError
        If ``operation`` is not one ``run`` runs (the message lists them), or the project
        holds no dataset of that name (the message lists the datasets). Also as
        ``project()`` raises it.
    ProjectFormatError
        If ``project`` is not a project, or the run's name breaks the name rule; with
        ``name`` unset, also if ``"<dataset>-<operation>"`` is longer than the rule's 64
        characters. Also as ``open_dataset`` raises it.
    RunExistsError
        If the project holds a run of that name and ``overwrite`` is false.
    TypeError
        If a keyword is not one of the operation's (the message lists them), or as
        ``project()`` raises it.
    DataIntegrityError
        As ``open_dataset`` raises it, or if a registered angle set the projection uses no
        longer has its registered bytes.
    ProjectEntryExistsError
        As ``open_dataset`` raises it, or if a registered angle set the projection uses has
        a label the installed soundscapy now ships.
    ScaleViolationError, CodingError
        As ``open_dataset`` raises them.
    DuplicateResponseIdError, MissingResponseIdError
        As ``open_dataset`` raises them.
    SettingsError, MappingError
        As ``open_dataset`` and ``project()`` raise them.
    ProfileConstraintError, FormulationError, UncoveredLanguageError, LowConfidenceLanguageError
        As ``project()`` raises them.
    OutputFileLockedError
        As ``save_run`` raises it.

    Warns
    -----
    MediumConfidenceLanguageWarning, EqualAnglesFallbackWarning
        As ``project()`` warns them.

    Notes
    -----
    The operation, its keywords, the dataset, the run's name and ``overwrite`` are checked
    before the dataset is opened, and nothing is written unless the result is saved.

    References
    ----------
    Spec 6.18: ``run`` resolves the project's settings, calls the operation and saves the
    result, under ``<dataset>-<operation>`` unless named; re-running uses the current
    inputs and settings, an existing run's sidecar being a record, never an input. Spec
    6.3.4: the project's ``settings.toml`` ranks just above the profile. Spec 6.10: an
    origin segment's dataset is the project's dataset name.
    """
    driven = _OPERATIONS.get(operation)
    if driven is None:
        known = ", ".join(repr(known) for known in sorted(_OPERATIONS))
        msg = f"run has no operation {operation!r}; it runs {known}"
        raise DataReferenceError(msg)
    taken = sorted({*driven.settings_keywords, *driven.keywords})
    unknown = sorted(kwargs.keys() - set(taken))
    if unknown:
        msg = f"run's operation {operation!r} takes no keyword {', '.join(map(repr, unknown))}; "
        msg += f"it takes {', '.join(map(repr, taken))}"
        raise TypeError(msg)
    # _project saves each dataset's status through this module, so it is imported on use.
    from soundscapy.workspace._project import _dataset, open_dataset  # noqa: PLC0415

    root = Path(project)
    manifest = read_project(root)[1]
    stored = _dataset(root, manifest, dataset)
    wanted = f"{stored}-{operation}" if name is _UNSET else name
    # Checked before the name rule, so that a default too long is refused as the default,
    # a name the user never chose, with the remedy.
    if name is _UNSET and len(wanted) > MAX_NAME_LENGTH:
        msg = f"the default run name '<dataset>-<operation>', {wanted!r}, would be "
        msg += f"{len(wanted)} characters, over the {MAX_NAME_LENGTH} of every name"
        raise ProjectFormatError(msg, hint="pass name= to choose the run's name")
    saved_as = _run_name(manifest, wanted, overwrite=overwrite)
    survey = open_dataset(root, stored)
    # Applied as the public function applies the context the opened survey carries.
    context = survey.project_context
    settings = {keyword: kwargs.pop(keyword, _UNSET) for keyword in driven.settings_keywords}
    resolution = driven.resolve(
        survey, **settings, project=None if context is None else context.settings
    )
    # The body is called here, not through a helper, so its warnings point at the caller.
    result = driven.body(
        survey,
        resolution,
        **dict.fromkeys(driven.keywords, _UNSET) | kwargs,
        instruments=None if context is None else context.instruments,
        dataset=stored,
    )
    save_run(root, saved_as, result, overwrite=overwrite)
    return result


def _check_labels(coordinates: Coordinates) -> None:
    """Refuse a label that would not read back as the numpy array it was saved from."""
    for label, values in coordinates.labels.items():
        kind = array_kind(label, values).kind
        if kind not in _LABEL_KINDS:
            msg = f"label {label!r} would be saved as {kind!r} values, which do not read back "
            msg += "as the numpy array they were saved from; a saved label is a bool, float64 "
            msg += "or text array"
            raise TypeError(msg)


def _settings_model(operation: str) -> type[FrozenModel]:
    """Return the settings model of an operation whose result a run can hold."""
    model = _OPERATION_SETTINGS.get(operation)
    if model is None:
        known = ", ".join(repr(known) for known in sorted(_OPERATION_SETTINGS))
        msg = f"no settings model for the operation {operation!r}, so no run can hold its "
        msg += f"result; a run holds the result of {known}"
        raise DataReferenceError(msg)
    return model


def _read_saved(root: Path, name: str) -> tuple[str, RunSidecar, pd.DataFrame]:
    """Return a listed run's stored name, sidecar and table, once the table's hash checks."""
    manifest = read_project(root)[1]
    run = existing_name(name, manifest.runs)
    if run is None:
        msg = f"the project {os.fspath(root)!r} has no run {name!r}; its runs: "
        msg += f"{sorted(manifest.runs)}"
        raise DataReferenceError(msg)
    kinds = [kind for kind in _KINDS if (root / run_file(run, kind, ".json")).is_file()]
    if len(kinds) != 1:
        folder = root / run_dir(run)
        names = ", ".join(run_file(run, kind, ".json").name for kind in _KINDS)
        msg = f"the folder {os.fspath(folder)!r} of run {run!r} holds {len(kinds)} "
        msg += f"sidecars; a run's folder holds exactly one of {names}"
        raise ProjectFormatError(msg)
    sidecar_path = root / run_file(run, kinds[0], ".json")
    sidecar = read_json(sidecar_path, RunSidecar, what=f"sidecar {os.fspath(sidecar_path)!r}")
    table_path = root / run_file(run, kinds[0], ".parquet")
    if not table_path.is_file():
        msg = f"the table {os.fspath(table_path)!r} of run {run!r} is missing"
        raise ProjectFormatError(msg, hint=_CHANGED_HINT)
    frame = read_parquet(table_path, sidecar.columns)
    actual = frame_hash(frame)
    recorded = (
        ("its sidecar", sidecar.frame_hash),
        ("the manifest", manifest.runs[run].frame_hash),
    )
    for source, expected in recorded:
        if actual != expected:
            msg = f"table {os.fspath(table_path)!r} of run {run!r} has hash {actual}, "
            msg += f"expected {expected}, which {source} records"
            raise DataIntegrityError(msg, hint=_CHANGED_HINT)
    return run, sidecar, frame


def _settings(run: str, sidecar: RunSidecar, model: type[FrozenModel]) -> FrozenModel:
    """Validate a sidecar's settings into the model of the operation that made the result."""
    context = f"the settings in the sidecar of run {run!r}"
    return validate(model, sidecar.settings, error=ProjectFormatError, context=context)


def _provenance(sidecar: RunSidecar) -> dict[str, object]:
    """Return a sidecar's provenance as the envelope a result holds."""
    return {**sidecar.provenance}


def _table(run: str, sidecar: RunSidecar, frame: pd.DataFrame) -> Table:
    """Return a run as a ``Table``, its settings validated by its operation."""
    return Table(
        frame=frame,
        name=sidecar.name,
        settings=_settings(run, sidecar, _settings_model(sidecar.operation)),
        provenance=_provenance(sidecar),
        notes=sidecar.notes,
    )


def _coordinates(run: str, sidecar: RunSidecar, frame: pd.DataFrame) -> Coordinates:
    """Rebuild a coordinates run from its table and sidecar."""
    record = sidecar.coordinates
    if sidecar.kind != "coordinates" or record is None:
        msg = f"run {run!r} holds a {sidecar.kind!r} table, not coordinates"
        raise ProjectFormatError(msg, hint="read it with read_run, which reads any run")
    kinds = {column.name: column for column in sidecar.columns}
    return Coordinates(
        xy=columns_float(frame, record.axes),
        circumplex=record.circumplex,
        labels={label: numpy_column(frame, kinds[label]) for label in record.labels},
        origin=record.origin,
        settings=_settings(run, sidecar, ProjectionSettings),
        provenance=_provenance(sidecar),
    )
