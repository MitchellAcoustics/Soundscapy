"""Creating a project folder: the project file, its settings, an empty manifest and folders."""

from __future__ import annotations

import datetime as dt
import importlib.metadata
import os
from pathlib import Path

from soundscapy._model import to_toml
from soundscapy.errors import ProjectFormatError
from soundscapy.profiles import DEFAULT_PROFILE
from soundscapy.workspace._io import replacing
from soundscapy.workspace._layout import (
    FOLDERS,
    FROZEN_FOLDERS,
    GITATTRIBUTES,
    OS_METADATA_FILES,
    PROJECT_FILE,
    SETTINGS_FILE,
)
from soundscapy.workspace._records import PROJECT_FORMAT, Manifest, ProjectFile
from soundscapy.workspace._settings import save_settings
from soundscapy.workspace._store import write_manifest, write_text

__all__ = ["init_project"]


def init_project(path: str | os.PathLike[str]) -> Path:
    """Create a project folder, where a survey, its settings and its results are kept together.

    The new project holds:

    - ``soundscapy-project.toml``, which marks the folder as a project: its format (1), when
      it was created (UTC) and the soundscapy version that created it;
    - ``settings.toml``, the project's settings, which you may edit: it extends the
      ``sal-2026`` profile, pinned to its current version, with no overrides;
    - ``manifest.json``, the list of what the project holds, empty;
    - ``.gitattributes``, which keeps git from changing the line ends of the files the
      project checks against their hashes, should you keep the project in git;
    - the empty folders ``angle_sets``, ``circumplexes``, ``datasets``, ``figures`` and
      ``runs``.

    Each file is written as UTF-8 with LF line ends on every platform.

    Parameters
    ----------
    path : str or os.PathLike
        The folder to create. It may already exist if it is empty, or holds only the files
        macOS Finder and Windows Explorer write (``.DS_Store``, ``Thumbs.db``,
        ``desktop.ini``), which are left as they are; missing folders above it are created.

    Returns
    -------
    pathlib.Path
        ``path``, which the other workspace functions take as their project.

    Raises
    ------
    ProjectFormatError
        If ``path`` is a folder that holds anything else, an existing project included; the
        message names what it holds, and nothing in it is changed.

    References
    ----------
    Spec 6.18: the layout of a project directory.
    """
    root = Path(path)
    if root.is_dir():
        found = sorted({entry.name for entry in root.iterdir()} - OS_METADATA_FILES)
        if found:
            more = f" and {len(found) - 1} more" if len(found) > 1 else ""
            msg = f"{os.fspath(root)!r} is not empty: it holds {found[0]!r}{more}; a project "
            msg += "is created in a new or empty folder"
            raise ProjectFormatError(msg, hint="choose a new folder, or empty this one")
    root.mkdir(parents=True, exist_ok=True)
    for folder in FOLDERS:
        (root / folder).mkdir()
    with replacing(root / SETTINGS_FILE) as temp:
        save_settings(temp, extends=DEFAULT_PROFILE, overrides={})
    write_manifest(root, Manifest(datasets={}, runs={}, angle_sets=(), circumplexes=()))
    write_text(root / GITATTRIBUTES, _gitattributes())
    # The project file goes last, so a folder whose creation failed part-way is not a project.
    created = dt.datetime.now(dt.UTC).replace(microsecond=0)
    project = ProjectFile(
        format=PROJECT_FORMAT,
        created_utc=created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        soundscapy_version=importlib.metadata.version("soundscapy"),
    )
    write_text(root / PROJECT_FILE, to_toml(project))
    return root


def _gitattributes() -> str:
    """Return the ``.gitattributes`` text that turns off line-end conversion where it matters."""
    lines = [
        "# Written by soundscapy. The project checks these files against the hashes of their",
        "# bytes, so git must not convert their line ends.",
        *(f"{folder}/** -text" for folder in FROZEN_FOLDERS),
    ]
    return "\n".join(lines) + "\n"
