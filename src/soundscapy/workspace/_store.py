"""Reading a project, and changing it in one staged transaction that the manifest commits.

Every change to a project is first written into a fresh folder under ``.staging/``.
Committing first settles what an interrupted change left behind (see below), then writes a
journal into its own folder: what it moves into the project, what it moves out
of the way, the folders it creates, and the hash of the manifest it replaces. It then moves
whatever each staged file or folder replaces (or each removed file) into that staging
folder, moves the staged ones into place, and replaces ``manifest.json``. That last
``os.replace`` is the commit: a failure before it moves everything back, so the project is
left as it was. The staging folder, with the replaced files in it, is deleted only once
nothing is left to put back.

Readers trust only what the manifest lists. A process killed mid-commit leaves its staging
folder, and the next commit settles it before it moves anything: if the manifest still has
the hash the journal recorded, the commit never landed, so what was moved in goes back out
and the old copies go back in; otherwise the commit landed and the old copies are deleted.
A staging folder without a journal moved nothing, and is deleted. Settling never changes
the manifest, so a change staged against the manifest read before it stays valid. A file
or folder the manifest does not list is ignored by readers and replaced by the next change
of that name. One process writes to a project at a time.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final

from soundscapy._model import M, from_toml, parse_toml, validate
from soundscapy.errors import OutputFileLockedError, ProjectFormatError
from soundscapy.provenance import check_digest, hash_bytes, hash_file
from soundscapy.workspace._io import locked_as, replacing
from soundscapy.workspace._layout import MANIFEST_FILE, PROJECT_FILE, STAGING
from soundscapy.workspace._records import PROJECT_FORMAT, Manifest, ProjectFile, json_text

if TYPE_CHECKING:
    from collections.abc import Generator

__all__ = [
    "Transaction",
    "read_checked",
    "read_json",
    "read_project",
    "read_toml",
    "transaction",
    "write_manifest",
    "write_text",
]

# Written into a staging folder before a commit moves anything, and deleted once nothing in
# the folder needs putting back.
_JOURNAL: Final = "journal.json"


def read_project(project: str | os.PathLike[str]) -> Manifest:
    """Read a project's manifest, once its project file shows that the folder is a project.

    Every workspace function that takes a project starts here.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.

    Returns
    -------
    Manifest
        The manifest, the list of everything the project holds.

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
    validate(ProjectFile, table, error=ProjectFormatError, context=what)
    return _manifest(root)


def _manifest(root: Path) -> Manifest:
    path = root / MANIFEST_FILE
    what = f"manifest {os.fspath(path)!r}"
    if not path.is_file():
        msg = f"the project has no manifest: {what} does not exist"
        raise ProjectFormatError(msg)
    return read_json(path, Manifest, what=what)


def read_json(path: Path, model: type[M], *, what: str) -> M:
    """Read a JSON file the workspace wrote, such as the manifest, into its model.

    Parameters
    ----------
    path : pathlib.Path
        The file, which must exist.
    model : type[FrozenModel]
        The model its contents validate into.
    what : str
        What the file is, naming it, such as ``"manifest '/study/manifest.json'"``; it
        starts the message.

    Returns
    -------
    FrozenModel
        An instance of ``model``.

    Raises
    ------
    ProjectFormatError
        If the file is not UTF-8 text, not valid JSON, or not a valid ``model``.
    """
    text = _text(path, what)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as err:
        msg = f"{what} is not valid JSON: {err}"
        raise ProjectFormatError(msg) from err
    return validate(model, data, error=ProjectFormatError, context=what)


def read_toml(path: Path, model: type[M], *, what: str) -> M:
    """Read a TOML file the workspace wrote, such as a dataset's record, into its model.

    Parameters
    ----------
    path : pathlib.Path
        The file, which must exist.
    model : type[FrozenModel]
        The model its contents validate into.
    what : str
        What the file is, naming it, such as ``"record '/study/datasets/isd/dataset.toml'"``;
        it starts the message.

    Returns
    -------
    FrozenModel
        An instance of ``model``.

    Raises
    ------
    ProjectFormatError
        If the file is not UTF-8 text, not valid TOML, or not a valid ``model``.
    """
    return from_toml(model, _text(path, what), error=ProjectFormatError, context=what)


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
    write_text(root / MANIFEST_FILE, json_text(manifest))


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
    check_digest(hash_bytes(data), expected, what=f"{what} {os.fspath(path)!r}")
    return data


class Transaction:
    """A change to a project, staged in a folder of its own until it is committed.

    ``transaction`` makes one. Each path given to it is relative to the project folder, as
    the ``soundscapy.workspace._layout`` builders return them. Write the new files and
    folders where ``stage_file`` and ``stage_folder`` say (and a file inside a staged
    folder where ``staged`` says), name the files to delete with ``remove``, then call
    ``commit`` once with the new manifest. Nothing in the project changes before
    ``commit``, and leaving the block without it changes nothing: a refusal raised in the
    block leaves the project, and any change an interrupted one left in it, as they were.
    """

    def __init__(self, root: Path, folder: Path) -> None:
        self._root = root
        self._folder = folder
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

        Raises
        ------
        ValueError
            If ``relpath`` is, is inside, or holds a path already staged or removed.
        """
        self._claim(relpath)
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

        Raises
        ------
        ValueError
            If ``relpath`` is, is inside, or holds a path already staged or removed.
        """
        self._claim(relpath)
        staged = self._new / relpath
        staged.mkdir(parents=True)
        self._staged[relpath] = None
        return staged

    def staged(self, relpath: PurePosixPath) -> Path:
        """Return where to write a file that ``commit`` puts at ``relpath``, in a staged folder.

        Parameters
        ----------
        relpath : pathlib.PurePosixPath
            The file's place in the project, inside a folder staged with ``stage_folder``.

        Returns
        -------
        pathlib.Path
            Its path in the staging folder, for the caller to write; a folder between it
            and the staged folder is the caller's to create.

        Raises
        ------
        ValueError
            If ``relpath`` is not inside a staged folder.
        """
        if not any(folder in relpath.parents for folder in self._staged):
            msg = f"{str(relpath)!r} is not inside a folder staged in this change"
            raise ValueError(msg)
        return self._new / relpath

    def remove(self, relpath: PurePosixPath) -> None:
        """Have ``commit`` delete the file or folder at ``relpath``, if there is one.

        Parameters
        ----------
        relpath : pathlib.PurePosixPath
            Its place in the project.

        Raises
        ------
        ValueError
            If ``relpath`` is, is inside, or holds a path already staged or removed.
        """
        self._claim(relpath)
        self._removed[relpath] = None

    def _claim(self, relpath: PurePosixPath) -> None:
        """Raise ``ValueError`` if ``relpath`` is, is inside, or holds a path already in.

        ``commit`` moves each path aside and back on its own, so two that overlap would
        move one inside the other twice; a change names each place in the project once.
        """
        for taken in (*self._staged, *self._removed):
            if relpath == taken or taken in relpath.parents or relpath in taken.parents:
                msg = (
                    f"{str(relpath)!r} overlaps {str(taken)!r}, already in this change; "
                    "a change names each file or folder once, and nothing inside another"
                )
                raise ValueError(msg)

    def commit(self, manifest: Manifest) -> None:
        """Move the staged changes into place, then replace the manifest: the commit.

        Any staging folder an interrupted change left behind is settled first: if its
        commit never landed, everything it moved is put back; then the folder is deleted.
        A journal of the moves to come is then written into this change's staging folder.
        Each file or folder being replaced or removed is moved into the staging folder;
        then each staged one is moved to its place; then ``manifest.json`` is replaced. If
        any step fails, every step already done is undone, so the project's files and
        manifest are as they were, and the error is raised.

        Parameters
        ----------
        manifest : Manifest
            The manifest listing the project as it is after this change.

        Raises
        ------
        OutputFileLockedError
            If a file or folder cannot be moved, or the manifest replaced, because of its
            permissions, as when a file in it is open in Excel on Windows; the message names
            the path in the project. Nothing has changed. Also if a step fails and putting
            something back fails too: the message names the staging folder that keeps the
            old copies, which the next commit puts back, and the error is chained to the
            one that stopped the commit. Also if an interrupted change cannot be put back,
            because a file it moved is open in another program or a folder is not
            writable: the message names the staging folder that keeps its old copies, and
            nothing of this change has moved.
        """
        root = self._root
        for leftover in list(self._folder.parent.iterdir()):
            if leftover == self._folder:
                continue
            if (leftover / _JOURNAL).is_file():
                _settle(root, leftover)
            # A part that cannot be deleted now has no journal, so a later commit deletes it.
            shutil.rmtree(leftover, ignore_errors=True)
        replaced = dict.fromkeys((*self._staged, *self._removed))
        moved_aside = [relpath for relpath in replaced if (root / relpath).exists()]
        created = dict.fromkeys(
            folder for relpath in self._staged for folder in _missing_folders(root, relpath)
        )
        journal = {
            "manifest_hash": _manifest_hash(root),
            "moved_in": [str(relpath) for relpath in self._staged],
            "moved_aside": [str(relpath) for relpath in moved_aside],
            "created": [str(folder) for folder in created],
        }
        write_text(self._folder / _JOURNAL, json.dumps(journal, indent=2) + "\n")
        try:
            for relpath in moved_aside:
                aside = self._old / relpath
                aside.parent.mkdir(parents=True, exist_ok=True)
                _move(root / relpath, aside, named=root / relpath)
            for folder in created:
                (root / folder).mkdir()
            for relpath in self._staged:
                _move(self._new / relpath, root / relpath, named=root / relpath)
            write_manifest(root, manifest)
        except BaseException as err:
            _settle(root, self._folder, cause=err)
            raise
        # Committed: without its journal, the folder holds only old copies that may go.
        (self._folder / _JOURNAL).unlink()


@contextlib.contextmanager
def transaction(root: Path) -> Generator[Transaction, None, None]:
    """Open a staged change to a project; its staging folder is deleted when the block ends.

    Opening it only makes a fresh staging folder. A staging folder an interrupted change
    left behind is settled by ``Transaction.commit``, before it moves anything, so a block
    that raises before committing leaves it as it is. Stage the change in the block, then
    call ``Transaction.commit``.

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
    folder = staging / secrets.token_hex(8)
    folder.mkdir(parents=True)
    try:
        yield Transaction(root, folder)
    finally:
        # A journal still there means old copies wait in the folder for the next commit.
        if not (folder / _JOURNAL).exists():
            shutil.rmtree(folder, ignore_errors=True)
            with contextlib.suppress(OSError):  # not empty: a leftover a later commit deletes
                staging.rmdir()


def _settle(root: Path, folder: Path, *, cause: BaseException | None = None) -> None:
    """Undo the commit that ``folder``'s journal describes unless it landed; drop the journal.

    The commit never landed if the manifest still has the hash the journal recorded. Then
    each staged file or folder that reached the project goes back into the staging folder,
    each folder the commit created is removed, and each old copy goes back to its place,
    every step tried even when one fails. A commit that landed needs nothing moved.

    Raises
    ------
    OutputFileLockedError
        If a step fails. The journal stays, so the next commit tries again; the message
        names ``folder``, which keeps the old copies, and the error is chained to ``cause``,
        or else to the first failure.
    """
    journal_path = folder / _JOURNAL
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    if _manifest_hash(root) == journal["manifest_hash"]:
        new, old = folder / "new", folder / "old"
        moved_aside = [PurePosixPath(relpath) for relpath in journal["moved_aside"]]
        failures: list[OSError] = []

        def put(source: Path, destination: Path, relpath: PurePosixPath) -> None:
            try:
                _move(source, destination, named=root / relpath)
            except OSError as err:  # every step is tried; the failures are raised together
                failures.append(err)

        for relpath in map(PurePosixPath, reversed(journal["moved_in"])):
            # It reached its place if it is there once its old copy, if any, was moved aside.
            reached = relpath not in moved_aside or (old / relpath).exists()
            if reached and (root / relpath).exists():
                put(root / relpath, new / relpath, relpath)
        for relpath in reversed(journal["created"]):
            with contextlib.suppress(OSError):  # never made, or not empty: readers ignore it
                (root / relpath).rmdir()
        for relpath in reversed(moved_aside):
            if (old / relpath).exists():
                put(old / relpath, root / relpath, relpath)
        if failures:
            details = "; ".join(str(err) for err in failures)
            msg = f"a change to {os.fspath(root)!r} that did not finish could not be undone: "
            msg += f"{details}; its old copies are kept in {os.fspath(folder)!r}"
            hint = "close the project's files open in another program, for example in Excel, "
            hint += "or make its folders writable; the next change puts the old copies back"
            first = failures[0] if cause is None else cause
            raise OutputFileLockedError(msg, hint=hint) from first
    journal_path.unlink()


def _manifest_hash(root: Path) -> str:
    """Return the ``h1`` hash of the project's ``manifest.json`` as it now is."""
    return hash_file(root / MANIFEST_FILE)


def _missing_folders(root: Path, relpath: PurePosixPath) -> list[PurePosixPath]:
    """Return the folders above ``relpath`` that ``root`` does not have yet, outermost first."""
    return [parent for parent in reversed(relpath.parents) if not (root / parent).exists()]


def _move(source: Path, destination: Path, *, named: Path) -> None:
    """Move a file or folder; a ``PermissionError`` becomes ``OutputFileLockedError``."""
    moved = "moved or replaced: it, or a file in it, is open in another program"
    with locked_as(named, action=moved, remedy="make the folder writable"):
        source.replace(destination)
