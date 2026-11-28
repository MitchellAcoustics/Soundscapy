"""Reading a project, and changing it in one staged transaction that the manifest commits.

Every change to a project is first written into a fresh folder under ``.staging/``.
Committing moves whatever each staged file or folder replaces (or each removed file) into
that staging folder, moves the staged ones into place, and then replaces ``manifest.json``.
That last ``os.replace`` is the commit: a failure before it moves everything back, so the
project is left as it was. The staging folder, with the replaced files in it, is deleted
either way.

Readers trust only what the manifest lists. A process killed mid-commit can leave its
staging folder, or a file or folder the manifest does not list; readers ignore both, the
next transaction deletes the staging folder, and the next change of that name replaces the
unlisted one. One process writes to a project at a time.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import secrets
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from soundscapy._model import dump_json, parse_toml, validate
from soundscapy.errors import DataIntegrityError, OutputFileLockedError, ProjectFormatError
from soundscapy.provenance import hash_bytes
from soundscapy.workspace._io import replacing
from soundscapy.workspace._layout import MANIFEST_FILE, PROJECT_FILE, STAGING
from soundscapy.workspace._records import PROJECT_FORMAT, Manifest, ProjectFile

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import PurePosixPath

__all__ = [
    "Transaction",
    "read_checked",
    "read_project",
    "transaction",
    "write_manifest",
    "write_text",
]


def read_project(project: str | os.PathLike[str]) -> tuple[ProjectFile, Manifest]:
    """Read a project's file and manifest, checking that the folder is a project.

    Every workspace function that takes a project starts here.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.

    Returns
    -------
    tuple of (ProjectFile, Manifest)
        The project file and the manifest, the list of everything the project holds.

    Raises
    ------
    ProjectFormatError
        If the folder has no ``soundscapy-project.toml``, or it is not UTF-8 TOML holding
        exactly ``format``, ``created_utc`` and ``soundscapy_version``; if its ``format`` is
        not the integer 1; or if ``manifest.json`` is missing, not UTF-8 JSON, or not a
        manifest. The message names the file.

    References
    ----------
    Spec 6.18: a project of a format other than 1 raises ``ProjectFormatError``.
    """
    root = Path(project)
    path = root / PROJECT_FILE
    if not path.is_file():
        msg = f"{os.fspath(root)!r} is not a soundscapy project: it has no {PROJECT_FILE}"
        raise ProjectFormatError(msg, hint="create a project with init_project(path)")
    what = f"project file {os.fspath(path)!r}"
    table = parse_toml(_text(path, what), error=ProjectFormatError, source=what)
    found = table.get("format")
    # Only the integer: TOML's true and 1.0 are other values, which pydantic would accept.
    if type(found) is not int or found != PROJECT_FORMAT:
        shown = "records no format" if found is None else f"has format {found!r}"
        msg = f"{what} {shown}; this soundscapy reads format {PROJECT_FORMAT} only"
        hint = "the project was made by another soundscapy version; create a new one"
        raise ProjectFormatError(msg, hint=hint)
    return validate(ProjectFile, table, error=ProjectFormatError, context=what), _manifest(root)


def _manifest(root: Path) -> Manifest:
    path = root / MANIFEST_FILE
    what = f"manifest {os.fspath(path)!r}"
    if not path.is_file():
        msg = f"the project has no manifest: {what} does not exist"
        raise ProjectFormatError(msg)
    text = _text(path, what)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as err:
        msg = f"{what} is not valid JSON: {err}"
        raise ProjectFormatError(msg) from err
    return validate(Manifest, data, error=ProjectFormatError, context=what)


def _text(path: Path, what: str) -> str:
    """Return a project file's text, raising ``ProjectFormatError`` if it is not UTF-8."""
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as err:
        msg = f"{what} is not UTF-8 text: {err}"
        raise ProjectFormatError(msg) from err


def write_text(path: Path, text: str) -> None:
    """Write a file as UTF-8 with LF line ends, through a temporary file moved into place.

    Parameters
    ----------
    path : pathlib.Path
        The file; an existing file is replaced, or left as it was if the write fails.
    text : str
        The file's text.

    Raises
    ------
    OutputFileLockedError
        If the file is read-only or open in another program; the message names it.
    """
    with replacing(path) as temp:
        temp.write_text(text, encoding="utf-8", newline="\n")


def write_manifest(root: Path, manifest: Manifest) -> None:
    """Replace a project's manifest, in one ``os.replace``.

    Parameters
    ----------
    root : pathlib.Path
        The project folder.
    manifest : Manifest
        The manifest to write, as indented JSON.

    Raises
    ------
    OutputFileLockedError
        If the manifest is read-only or open in another program.
    """
    text = json.dumps(dump_json(manifest), indent=2, ensure_ascii=False) + "\n"
    write_text(root / MANIFEST_FILE, text)


def read_checked(path: Path, expected: str, *, what: str) -> bytes:
    """Read a frozen file and check its bytes against the hash recorded for it.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    expected : str
        The ``h1`` hash recorded when the file was added.
    what : str
        What the file is, such as ``"raw file"``; it starts the message.

    Returns
    -------
    bytes
        The file's bytes.

    Raises
    ------
    DataIntegrityError
        If the bytes' hash is not ``expected``; the message names the file and both hashes.
    """
    data = path.read_bytes()
    actual = hash_bytes(data)
    if actual != expected:
        msg = f"{what} {os.fspath(path)!r} has hash {actual}, expected {expected}"
        raise DataIntegrityError(msg)
    return data


class Transaction:
    """A change to a project, staged in a folder of its own until it is committed.

    ``transaction`` makes one. Each path given to it is relative to the project folder, as
    the ``soundscapy.workspace._layout`` builders return them. Write the new files and
    folders where ``stage_file`` and ``stage_folder`` say, name the files to delete with
    ``remove``, then call ``commit`` once with the new manifest. Nothing in the project
    changes before ``commit``, and leaving the block without it changes nothing.
    """

    def __init__(self, root: Path, folder: Path) -> None:
        self._root = root
        self._new = folder / "new"
        self._old = folder / "old"
        # Dicts, as ordered sets: each path is moved once, in the order it was staged.
        self._staged: dict[PurePosixPath, None] = {}
        self._removed: dict[PurePosixPath, None] = {}

    def stage_file(self, relpath: PurePosixPath) -> Path:
        """Return where to write a new file that ``commit`` puts at ``relpath``.

        Parameters
        ----------
        relpath : pathlib.PurePosixPath
            The file's place in the project. A file already there is replaced; missing
            folders above it are created.

        Returns
        -------
        pathlib.Path
            A path in the staging folder, whose folder exists, for the caller to write.
        """
        staged = self._new / relpath
        staged.parent.mkdir(parents=True, exist_ok=True)
        self._staged[relpath] = None
        return staged

    def stage_folder(self, relpath: PurePosixPath) -> Path:
        """Create and return a new folder that ``commit`` puts at ``relpath``.

        Parameters
        ----------
        relpath : pathlib.PurePosixPath
            The folder's place in the project. A folder already there is replaced whole,
            so none of its old files remain.

        Returns
        -------
        pathlib.Path
            The new, empty folder in the staging folder, for the caller to fill.
        """
        staged = self._new / relpath
        staged.mkdir(parents=True)
        self._staged[relpath] = None
        return staged

    def remove(self, relpath: PurePosixPath) -> None:
        """Have ``commit`` delete the file or folder at ``relpath``, if there is one.

        Parameters
        ----------
        relpath : pathlib.PurePosixPath
            Its place in the project.
        """
        self._removed[relpath] = None

    def commit(self, manifest: Manifest) -> None:
        """Move the staged changes into place, then replace the manifest: the commit.

        Each file or folder being replaced or removed is first moved into the staging
        folder; then each staged one is moved to its place; then ``manifest.json`` is
        replaced. If any step fails, the steps already done are undone in reverse, so the
        project's files and manifest are as they were, and the error is raised.

        Parameters
        ----------
        manifest : Manifest
            The manifest listing the project as it is after this change.

        Raises
        ------
        OutputFileLockedError
            If a file or folder cannot be moved, or the manifest replaced, because of its
            permissions, as when a file in it is open in Excel on Windows; the message names
            the path in the project. Nothing has changed.
        """
        undo: list[Callable[[], object]] = []
        try:
            for relpath in (*self._staged, *self._removed):
                target = self._root / relpath
                if target.exists():
                    aside = self._old / relpath
                    aside.parent.mkdir(parents=True, exist_ok=True)
                    _move(target, aside, named=target)
                    undo.append(functools.partial(_move, aside, target, named=target))
            for relpath in self._staged:
                target = self._root / relpath
                for folder in _missing_folders(target.parent):
                    folder.mkdir()
                    undo.append(folder.rmdir)
                staged = self._new / relpath
                _move(staged, target, named=target)
                undo.append(functools.partial(_move, target, staged, named=target))
            write_manifest(self._root, manifest)
        except BaseException:
            for step in reversed(undo):
                step()
            raise


@contextlib.contextmanager
def transaction(root: Path) -> Generator[Transaction, None, None]:
    """Open a staged change to a project; its staging folder is deleted when the block ends.

    Any staging folder an interrupted change left behind is deleted first. Validate
    everything in memory before opening the block, then stage the change and call
    ``Transaction.commit``.

    Parameters
    ----------
    root : pathlib.Path
        The project folder, already read with ``read_project``.

    Yields
    ------
    Transaction
        The change, for the block to stage and commit.
    """
    staging = root / STAGING
    # Nothing lists a staging folder's files, so a leftover one holds nothing of the
    # project's; a part that cannot be deleted now is deleted by a later change.
    shutil.rmtree(staging, ignore_errors=True)
    folder = staging / secrets.token_hex(8)
    folder.mkdir(parents=True)
    try:
        yield Transaction(root, folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        with contextlib.suppress(OSError):  # not empty: a leftover a later change deletes
            staging.rmdir()


def _missing_folders(folder: Path) -> list[Path]:
    """Return ``folder`` and its missing ancestors, outermost first."""
    missing: list[Path] = []
    while not folder.exists():
        missing.append(folder)
        folder = folder.parent
    return missing[::-1]


def _move(source: Path, destination: Path, *, named: Path) -> None:
    """Move a file or folder; a ``PermissionError`` becomes ``OutputFileLockedError``."""
    try:
        source.replace(destination)
    except PermissionError as err:
        msg = f"{os.fspath(named)!r} cannot be moved or replaced: it, or a file in it, is "
        msg += "open in another program, or its folder is not writable"
        hint = "close the file, for example in Excel, or make the folder writable, and try again"
        raise OutputFileLockedError(msg, hint=hint) from err
