"""Saving a result as a run: checking it can be saved, then writing its folder into a change.

``prepare_run`` checks a result and builds what its run's folder holds, before the change
that saves it opens; ``stage_run`` writes the folder into that change. ``save_run`` and
``add_dataset``, which saves a dataset's status as a run, both go through the two.
``settings_model`` names the settings model of each operation whose result a run holds,
which a run's settings validate back into.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from soundscapy._frames import NUMPY_KINDS, array_kind, column_kinds, write_parquet
from soundscapy.distribution.coordinates import Coordinates
from soundscapy.errors import DataReferenceError
from soundscapy.projection.project import ProjectionSettings
from soundscapy.provenance import hash_file
from soundscapy.survey.context import ContextJoinSettings
from soundscapy.survey.read import ImportSettings
from soundscapy.tables import Table
from soundscapy.workspace._io import write_csv, write_sidecar
from soundscapy.workspace._layout import run_dir, run_file
from soundscapy.workspace._records import RunEntry, result_frame, run_sidecar

if TYPE_CHECKING:
    import pandas as pd

    from soundscapy._model import FrozenModel
    from soundscapy.survey.read import Survey
    from soundscapy.workspace._records import RunSidecar
    from soundscapy.workspace._store import Transaction

__all__ = ["prepare_run", "settings_model", "stage_run"]

# The settings model of each operation whose result a run can hold, by the name its
# provenance records: a sidecar's settings validate back into it.
_OPERATION_SETTINGS: Final[dict[str, type[FrozenModel]]] = {
    "read_survey": ImportSettings,
    "project": ProjectionSettings,
    "join_context": ContextJoinSettings,
}


def prepare_run(result: Table | Coordinates | Survey, run: str) -> tuple[pd.DataFrame, RunSidecar]:
    """Check a result can be saved as a run, and return its saved table and sidecar.

    Call it before opening the change that saves the run, so a result refused here is
    refused before anything is staged.

    Parameters
    ----------
    result : Table, Coordinates or Survey
        The result to save.
    run : str
        The run's name, which the sidecar records unless ``result`` is a ``Table``, whose
        own name it records.

    Returns
    -------
    tuple of (pandas.DataFrame, RunSidecar)
        ``result_frame(result)`` and its sidecar, for ``stage_run``.

    Raises
    ------
    TypeError
        If ``result`` is not a ``Table``, ``Coordinates`` or ``Survey``, a column holds
        values no saved column kind describes, a ``Coordinates`` label is not a bool,
        float64 or text array (the message names the label), or the provenance holds a
        value that is not JSON.
    ValueError
        If the provenance records no operation as text, or holds a non-finite float.
    DataReferenceError
        If the operation the provenance records has no settings model a run can be read
        back with; the message lists the operations that have one.
    """
    frame = result_frame(result)
    if isinstance(result, Coordinates):
        _check_labels(result)
    kinds = column_kinds(frame)
    name = result.name if isinstance(result, Table) else run
    sidecar = run_sidecar(result, frame, kinds, name=name)
    settings_model(sidecar.operation)
    return frame, sidecar


def stage_run(txn: Transaction, run: str, frame: pd.DataFrame, sidecar: RunSidecar) -> RunEntry:
    """Write a run's folder into a change to a project, as ``save_run`` saves it.

    Parameters
    ----------
    txn : Transaction
        The change; committing it puts the folder at ``runs/<run>/``, replacing any there.
    run : str
        The run's name, already checked against the name rule and the runs the project
        holds.
    frame : pandas.DataFrame
        The saved table, as ``prepare_run`` returned it.
    sidecar : RunSidecar
        Its sidecar, as ``prepare_run`` returned it.

    Returns
    -------
    RunEntry
        The run's manifest entry, for the manifest the change commits: the table's hash
        and the hash of the sidecar's bytes as written.
    """
    txn.stage_folder(run_dir(run))
    write_parquet(frame, txn.staged(run_file(run, sidecar.kind, ".parquet")), sidecar.columns)
    sidecar_path = txn.staged(run_file(run, sidecar.kind, ".json"))
    write_sidecar(sidecar, sidecar_path)
    write_csv(frame, txn.staged(run_file(run, sidecar.kind, ".csv")))
    return RunEntry(frame_hash=sidecar.frame_hash, sidecar_hash=hash_file(sidecar_path))


def settings_model(operation: str) -> type[FrozenModel]:
    """Return the settings model of an operation whose result a run can hold.

    Parameters
    ----------
    operation : str
        The operation, as a result's ``provenance["operation"]`` names it.

    Returns
    -------
    type of FrozenModel
        The model the run's settings validate back into.

    Raises
    ------
    DataReferenceError
        If the operation has none; the message lists the operations that have one.
    """
    model = _OPERATION_SETTINGS.get(operation)
    if model is None:
        known = ", ".join(repr(known) for known in sorted(_OPERATION_SETTINGS))
        msg = f"no settings model for the operation {operation!r}, so no run can hold its "
        msg += f"result; a run holds the result of {known}"
        raise DataReferenceError(msg)
    return model


def _check_labels(coordinates: Coordinates) -> None:
    """Refuse a label that would not read back as the numpy array it was saved from.

    Each label is checked as its own array, in order, before the saved table's kinds are
    decided: ``to_frame()`` puts an axis column in place of a label of the same name, so
    those kinds do not always describe the labels.
    """
    for label, values in coordinates.labels.items():
        kind = array_kind(label, values).kind
        if kind not in NUMPY_KINDS:
            msg = f"label {label!r} would be saved as {kind!r} values, which do not read back "
            msg += "as the numpy array they were saved from; a saved label is a bool, float64 "
            msg += "or text array"
            raise TypeError(msg)
