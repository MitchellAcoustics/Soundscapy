r"""The names of a project folder's files and folders, and the rule every project name follows.

This module alone spells a project file or folder name. Every path it builds is relative to
the project folder, in POSIX form, so the same path names a file in the project, in a
staging folder and in a message; join it to the project's path to reach the file.

A project name (of a dataset, a run or a context table's level, and the name and version a
registered file declares) becomes a folder or file name on macOS, Linux and Windows, so the
rule is what all three accept: 1 to 64 ASCII letters, digits, ``.``, ``_`` or ``-``,
starting with a letter or digit, not ending in ``.``, and not a Windows device name such as
``con`` or ``com1``, alone or before a dot. Names equal after case-folding are the same
name, since macOS and Windows file systems ignore case by default.

A file the project keeps under its own name, as a dataset's raw file keeps the export's,
must be a file name all three accept too (``file_name_problem``): not empty, ``.`` or
``..``; no ``/``, ``\``, ``:``, ``*``, ``?``, ``"``, ``<``, ``>``, ``|`` or control
character; not ending in a space or ``.``; and not a Windows device name before a dot.
"""

from __future__ import annotations

import os
import re
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final

from soundscapy.errors import DataReferenceError, ProjectFormatError

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable
    from pathlib import Path

__all__ = [
    "ANGLE_SETS",
    "CIRCUMPLEXES",
    "DATASETS",
    "FIGURES",
    "FOLDERS",
    "FROZEN_FOLDERS",
    "GITATTRIBUTES",
    "MANIFEST_FILE",
    "MAX_NAME_LENGTH",
    "OS_METADATA_FILES",
    "PROJECT_FILE",
    "RUNS",
    "SETTINGS_FILE",
    "STAGING",
    "already_holds",
    "check_name",
    "context_file",
    "dataset_dir",
    "dataset_file",
    "existing_name",
    "file_name_problem",
    "listed_name",
    "mapping_file",
    "raw_file",
    "registered_file",
    "run_dir",
    "run_file",
]

PROJECT_FILE: Final = PurePosixPath("soundscapy-project.toml")
"""The project file, whose presence and format mark a folder as a project."""
SETTINGS_FILE: Final = PurePosixPath("settings.toml")
"""The project's settings file, which the user may edit."""
MANIFEST_FILE: Final = PurePosixPath("manifest.json")
"""The manifest, the list of everything the project holds."""
GITATTRIBUTES: Final = PurePosixPath(".gitattributes")
"""The git attributes file that keeps git from rewriting the files compared with hashes."""
STAGING: Final = PurePosixPath(".staging")
"""The folder where a change is written before it is moved into place."""

ANGLE_SETS: Final = PurePosixPath("angle_sets")
"""The folder of registered angle set files."""
CIRCUMPLEXES: Final = PurePosixPath("circumplexes")
"""The folder of registered circumplex files."""
DATASETS: Final = PurePosixPath("datasets")
"""The folder of datasets, one folder each."""
FIGURES: Final = PurePosixPath("figures")
"""The folder of saved figures."""
RUNS: Final = PurePosixPath("runs")
"""The folder of saved runs, one folder each."""

FOLDERS: Final = (ANGLE_SETS, CIRCUMPLEXES, DATASETS, FIGURES, RUNS)
"""The folders a new project starts with, empty."""
FROZEN_FOLDERS: Final = (DATASETS, ANGLE_SETS, CIRCUMPLEXES, RUNS)
"""The folders holding files checked against the hashes of their bytes.

The copies of the user's files, and each run's sidecar, so git must not convert their line
ends. ``.gitattributes`` also covers ``MANIFEST_FILE`` and ``STAGING``, whose bytes settling
an interrupted change compares with its journal's hash or puts back.
"""

OS_METADATA_FILES: Final = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
"""The files macOS Finder and Windows Explorer write into a folder a user opens.

A folder holding only these is empty enough to become a project; they are left in it.
"""

MAX_NAME_LENGTH: Final = 64
"""The most characters a project name may have."""

_NAME: Final = re.compile(rf"[A-Za-z0-9][A-Za-z0-9._-]{{0,{MAX_NAME_LENGTH - 1}}}")
# Windows reserves these names for devices, alone or followed by an extension.
_DEVICES: Final = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"{port}{digit}" for port in ("com", "lpt") for digit in "0123456789"),
    }
)
# Windows refuses these in a file name: nine marks and the control characters 0 to 31.
_WINDOWS_FORBIDDEN: Final = frozenset('/\\:*?"<>|') | {chr(code) for code in range(32)}


def _is_device(name: str) -> bool:
    """Return whether Windows reserves ``name`` for a device, alone or before a dot."""
    return name.split(".", 1)[0].casefold() in _DEVICES


def check_name(name: str, *, what: str) -> str:
    """Return a project name if it follows the name rule.

    Parameters
    ----------
    name : str
        The name.
    what : str
        What the name names, such as ``"dataset"``; it starts the message.

    Returns
    -------
    str
        ``name``, unchanged.

    Raises
    ------
    ProjectFormatError
        If ``name`` is not 1 to 64 ASCII letters, digits, ``.``, ``_`` or ``-`` starting
        with a letter or digit, ends in ``.``, or is a Windows device name such as ``con``
        or ``com1``, alone or before a dot (``nul.csv``).
    """
    if _NAME.fullmatch(name) is None:
        reason = (
            "a name is 1 to 64 ASCII letters, digits, '.', '_' or '-', starting with a "
            "letter or digit"
        )
    elif name.endswith("."):
        reason = "a name cannot end in '.', which Windows drops"
    elif _is_device(name):
        reason = "Windows reserves it for a device"
    else:
        return name
    msg = f"{what} name {name!r} is not allowed: {reason}"
    raise ProjectFormatError(msg)


def file_name_problem(name: str) -> str | None:
    r"""Return why a file name cannot be kept in a project, or ``None`` if it can.

    A project is copied between macOS, Linux and Windows, so a file it keeps under the name
    it came with needs a name all three accept, and one that stays inside its folder.

    Parameters
    ----------
    name : str
        The file name, without any folder.

    Returns
    -------
    str or None
        Why the name is refused, for a message: it is empty, ``.`` or ``..``; it holds
        ``/``, ``\``, ``:``, ``*``, ``?``, ``"``, ``<``, ``>``, ``|`` or a control
        character (code points 0 to 31), which Windows refuses and of which ``/`` and
        ``\`` would name another folder; it ends in a space or ``.``, which Windows
        drops; or it is a Windows device name such as ``nul``, alone or before a dot
        (``nul.csv``). ``None`` if it is none of these.
    """
    if name in {"", ".", ".."}:
        return "it names no file"
    forbidden = sorted({char for char in name if char in _WINDOWS_FORBIDDEN})
    if forbidden:
        shown = ", ".join(repr(char) for char in forbidden)
        return f"it holds {shown}, which a file name on Windows cannot hold"
    if name.endswith((" ", ".")):
        return "it ends in a space or '.', which Windows drops"
    if _is_device(name):
        return "Windows reserves it for a device"
    return None


def existing_name(name: str, names: Iterable[str]) -> str | None:
    """Return the name among ``names`` that is the same name as ``name``, if any.

    Parameters
    ----------
    name : str
        The name looked for.
    names : iterable of str
        The names already in use.

    Returns
    -------
    str or None
        The first of ``names`` equal to ``name`` after case-folding (so ``"ISD"`` finds
        ``"isd"``), or ``None``.
    """
    key = name.casefold()
    return next((known for known in names if known.casefold() == key), None)


def listed_name(
    project: Path, name: str, names: Collection[str], *, what: str, hint: str = ""
) -> str:
    """Return the name among a project's ``names`` that is the same name as ``name``.

    Parameters
    ----------
    project : pathlib.Path
        The project folder, which the message names.
    name : str
        The name looked for.
    names : collection of str
        The names the project lists, such as its datasets.
    what : str
        What the names name, such as ``"dataset"``.
    hint : str, optional
        What to try next if there is none, such as how to add one.

    Returns
    -------
    str
        The name as the project lists it, as ``existing_name`` finds it.

    Raises
    ------
    DataReferenceError
        If ``names`` holds none; the message names the project and lists ``names``.
    """
    listed = existing_name(name, names)
    if listed is None:
        msg = f"the project {os.fspath(project)!r} has no {what} {name!r}; its {what}s: "
        msg += f"{sorted(names)}"
        raise DataReferenceError(msg, hint=hint)
    return listed


def already_holds(what: str, existing: str, name: str) -> str:
    """Return the message that the project already holds a name, for a refusal to add it.

    Parameters
    ----------
    what : str
        What the name names, such as ``"run"``.
    existing : str
        The name the project holds, as ``existing_name`` found it.
    name : str
        The name asked for, which may be ``existing`` spelled otherwise.

    Returns
    -------
    str
        ``"the project already holds the <what> <existing>"``, followed by ``", which is the
        same name as <name>"`` when the two are spelled differently.
    """
    msg = f"the project already holds the {what} {existing!r}"
    if existing != name:
        msg += f", which is the same name as {name!r}"
    return msg


def dataset_dir(dataset: str) -> PurePosixPath:
    """Return a dataset's folder: ``datasets/<dataset>``.

    Parameters
    ----------
    dataset : str
        The dataset's name.

    Returns
    -------
    pathlib.PurePosixPath
        The folder, relative to the project folder.
    """
    return DATASETS / dataset


def raw_file(dataset: str, file_name: str) -> PurePosixPath:
    """Return a dataset's raw file: ``datasets/<dataset>/raw/<file_name>``.

    Parameters
    ----------
    dataset : str
        The dataset's name.
    file_name : str
        The name of the file the raw data was copied from.

    Returns
    -------
    pathlib.PurePosixPath
        The file, relative to the project folder.
    """
    return dataset_dir(dataset) / "raw" / file_name


def dataset_file(dataset: str) -> PurePosixPath:
    """Return a dataset's record: ``datasets/<dataset>/dataset.toml``.

    Parameters
    ----------
    dataset : str
        The dataset's name.

    Returns
    -------
    pathlib.PurePosixPath
        The file, relative to the project folder.
    """
    return dataset_dir(dataset) / "dataset.toml"


def mapping_file(dataset: str) -> PurePosixPath:
    """Return a dataset's mapping: ``datasets/<dataset>/mapping.toml``.

    Parameters
    ----------
    dataset : str
        The dataset's name.

    Returns
    -------
    pathlib.PurePosixPath
        The file, relative to the project folder.
    """
    return dataset_dir(dataset) / "mapping.toml"


def context_file(dataset: str, level: str, suffix: str) -> PurePosixPath:
    """Return a dataset's context table: ``datasets/<dataset>/context/<level><suffix>``.

    Parameters
    ----------
    dataset : str
        The dataset's name.
    level : str
        The table's level, such as ``"location"``.
    suffix : str
        The suffix of the file it was copied from, such as ``".csv"``.

    Returns
    -------
    pathlib.PurePosixPath
        The file, relative to the project folder.
    """
    return dataset_dir(dataset) / "context" / f"{level}{suffix}"


def run_dir(run: str) -> PurePosixPath:
    """Return a run's folder: ``runs/<run>``.

    Parameters
    ----------
    run : str
        The run's name.

    Returns
    -------
    pathlib.PurePosixPath
        The folder, relative to the project folder.
    """
    return RUNS / run


def run_file(run: str, table: str, suffix: str) -> PurePosixPath:
    """Return a file of a run: ``runs/<run>/<table><suffix>``.

    Parameters
    ----------
    run : str
        The run's name.
    table : str
        What the table holds, such as ``"coordinates"``.
    suffix : str
        The file's suffix: ``".parquet"``, ``".json"`` or ``".csv"``.

    Returns
    -------
    pathlib.PurePosixPath
        The file, relative to the project folder.
    """
    return run_dir(run) / f"{table}{suffix}"


def registered_file(folder: PurePosixPath, name: str, version: str) -> PurePosixPath:
    """Return a registered file: ``<folder>/<name>/<version>.toml``.

    Parameters
    ----------
    folder : pathlib.PurePosixPath
        The folder of its kind, ``ANGLE_SETS`` or ``CIRCUMPLEXES``.
    name : str
        The name the file declares.
    version : str
        The version the file declares.

    Returns
    -------
    pathlib.PurePosixPath
        The file, relative to the project folder.
    """
    return folder / name / f"{version}.toml"
