"""Reading a project, and changing it in one staged transaction that the manifest commits.

Every change to a project is first written into a fresh folder under ``.staging/``.
Committing writes a journal into that folder: what it moves into the project, what it
moves out of the way, the folders it creates and the hash of the manifest it replaces. It
then moves whatever each staged file or folder replaces (or each removed file) into the
staging folder, moves the staged ones into place, and replaces ``manifest.json`` with the
new manifest, its revision one more than the replaced one's, so that every commit changes
the manifest's bytes. That last ``os.replace`` is the commit: a failure before it moves
everything back, so the project's files are left as they were. The staging folder, with
the replaced files in it, is deleted only once nothing is left to put back.

A process killed mid-commit leaves its staging folder with its journal. The next change
settles it before it reads anything else of the project (``read_project_for_change``). The
commit landed if and only if the manifest no longer has the hash the journal recorded; then
the old copies are deleted. Otherwise what was moved in goes back out and the old copies go
back in. A staging folder without a journal moved nothing, and is deleted. Putting a change
back, after a failure or a kill, changes nothing the manifest lists: it puts the project
back as its manifest lists it, then writes that manifest again one revision on, before the
journal goes, so that a reader that met one of the change's files sees the project changed.
A commit refuses to start while another staging folder holds a journal, or once the
manifest is no longer at the revision of the one the change was built from, as when another
change was committed or put back since this one read the project: one process writes to a
project at a time. M1 has no lock, so two writers whose commits overlap in time are not
always caught.

Readers never settle, since a reader may run while another process commits. They trust
only what the manifest lists, and check a file that records hashes of its own, such as a
dataset's ``dataset.toml`` or a run's sidecar, against it. A disagreement, or a listed file
that is missing or replaced while it is read, is not reported as an edit when it comes from
a change (``check_not_changing``): one that did not finish, its journal waiting in
``.staging/``, or one another process committed or put back while the reader read. A file or
folder the manifest does not list is ignored by readers and replaced by the next change of
that name.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Final

from soundscapy._model import M, from_toml, parse_toml, validate
from soundscapy.errors import (
    DataIntegrityError,
    FileFormatError,
    OutputFileLockedError,
    ProjectFormatError,
)
from soundscapy.provenance import check_digest, hash_bytes, hash_file
from soundscapy.workspace._io import locked_as, replacing
from soundscapy.workspace._layout import MANIFEST_FILE, PROJECT_FILE, STAGING
from soundscapy.workspace._records import PROJECT_FORMAT, Manifest, ProjectFile, json_text

if TYPE_CHECKING:
    from collections.abc import Generator

__all__ = [
    "Transaction",
    "check_not_changing",
    "parse_json",
    "read_checked",
    "read_project",
    "read_project_for_change",
    "read_toml",
    "reading_listed",
    "transaction",
    "write_manifest",
    "write_text",
]

# Written into a staging folder before a commit moves anything, and deleted once nothing in
# the folder needs putting back.
_JOURNAL: Final = "journal.json"
# The workspace functions that change a project, each of which first settles a change that
# did not finish.
_CHANGES: Final = "add_dataset, add_table, register_angle_set, register_circumplex, save_run or run"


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


def read_project_for_change(project: str | os.PathLike[str]) -> Manifest:
    """Read a project's manifest for a change, after settling any change that did not finish.

    Every workspace function that changes a project starts here, before it reads any other
    file of the project, so that it builds on the project as its manifest lists it. Each
    staging folder holding a journal is settled: unless its commit landed, what its change
    moved is put back and the manifest is written again one revision on; a landed commit's
    journal is only deleted. Then every staging folder is deleted, one without a journal
    having moved nothing. A change refused after this has still settled the one that did not
    finish, which only puts the project back as its manifest lists it.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.

    Returns
    -------
    Manifest
        The manifest, the list of everything the project holds, as it is once settled: the
        one the change builds on, whose revision ``Transaction.commit`` checks.

    Raises
    ------
    ProjectFormatError
        As ``read_project`` raises it.
    OutputFileLockedError
        If a change that did not finish cannot be put back in full, because a file it moved
        is open in another program, a folder is not writable or the manifest cannot be
        written again, or if its journal cannot be deleted once it is settled: the message
        names the staging folder that keeps its journal and any old copies, and the next
        change tries again.
    """
    root = Path(project)
    manifest = read_project(root)
    for leftover in _staging_folders(root):
        if (leftover / _JOURNAL).is_file():
            _settle(root, leftover)
            manifest = _manifest(root)  # one revision on, if it was put back
        # A part that cannot be deleted now has no journal, so a later change deletes it.
        shutil.rmtree(leftover, ignore_errors=True)
    with contextlib.suppress(OSError):  # gone, or not empty: a part a later change deletes
        (root / STAGING).rmdir()
    return manifest


def _staging_folders(root: Path) -> list[Path]:
    """Return the project's staging folders, by name; none when ``.staging`` is not there.

    A change that finishes deletes its staging folder, and ``.staging`` with it once it is
    empty, so a reader may find it gone as it lists it.
    """
    try:
        return sorted((root / STAGING).iterdir())
    except (FileNotFoundError, NotADirectoryError):  # none, or the last change just deleted it
        return []


def _interrupted_change(root: Path) -> Path | None:
    """Return the staging folder of a change to the project that did not finish, if any.

    A staging folder holding a journal belongs to a change that began its commit and has
    not finished it: one a killed process left, or one another process is committing now.
    One deleted as it is looked at holds no journal. ``None`` when there is none; otherwise
    the first such folder, by name.
    """
    # is_file is False for a folder deleted since it was listed.
    journaled = (folder for folder in _staging_folders(root) if (folder / _JOURNAL).is_file())
    return next(journaled, None)


def check_not_changing(root: Path, manifest: Manifest, *, found: str) -> None:
    """Raise ``ProjectFormatError`` if what a reader found comes from a change, not an edit.

    A reader calls it when a file disagrees with the manifest it read, or a file that
    manifest lists is missing or cannot be read as it was written, before it reports that
    as an edit. While a change has not finished, its files can be in place, or the old ones
    moved aside, while the manifest still lists the old ones; and a reader that read the
    manifest before another process committed a change, or put back one that failed or
    was killed, goes on to read that change's files, or finds a file the change moved as the
    reader read it. Either way the manifest was written again, one revision on.

    Parameters
    ----------
    root : pathlib.Path
        The project folder.
    manifest : Manifest
        The manifest the reader read.
    found : str
        What the reader found, naming the file, such as
        ``"dataset record '/study/datasets/isd/dataset.toml' is missing"``; it starts the
        message.

    Raises
    ------
    ProjectFormatError
        If a staging folder holds a journal: the message names that folder, and the hint
        says the project's next change first puts the project back as its manifest lists
        it. Also if the manifest is no longer ``manifest``: the message says the project
        changed while it was being read, and the hint says to read it again. Either is
        raised alone, without the error a reader was handling: ``found`` already starts
        its message, and a traceback that showed that error first would report an edit.
    """
    folder = _interrupted_change(root)
    if folder is not None:
        msg = f"{found}; a change to the project {os.fspath(root)!r} did not finish, or "
        msg += "another process is still writing it, and its staging folder "
        msg += f"{os.fspath(folder)!r} holds its journal"
        hint = f"if no other program is changing the project, its next change ({_CHANGES}) "
        hint += "first puts it back as its manifest lists it; then read it again"
        raise ProjectFormatError(msg, hint=hint) from None
    if _manifest(root) != manifest:
        msg = f"{found}; the project {os.fspath(root)!r} changed while it was being read, "
        msg += "as another process committed a change to it or put one back"
        raise ProjectFormatError(msg, hint="read it again") from None


@contextlib.contextmanager
def reading_listed(root: Path, manifest: Manifest) -> Generator[None, None, None]:
    """Report what a reader meets reading the files ``manifest`` lists as a change, if it is one.

    A reader reads the files the manifest lists, and checks them against it, in this
    block. A ``ProjectFormatError``, ``DataIntegrityError`` or ``FileFormatError`` raised in
    it goes through ``check_not_changing`` first, with its message as ``found``, and is
    raised as itself only when no change explains it.

    Parameters
    ----------
    root : pathlib.Path
        The project folder.
    manifest : Manifest
        The manifest the reader read.

    Raises
    ------
    ProjectFormatError
        As ``check_not_changing`` raises it, when a change explains the error raised in the
        block; otherwise that error is raised.
    """
    try:
        yield
    except (DataIntegrityError, FileFormatError, ProjectFormatError) as err:
        check_not_changing(root, manifest, found=str(err))
        raise


def _manifest(root: Path) -> Manifest:
    return _read_manifest(root)[0]


def _read_manifest(root: Path) -> tuple[Manifest, bytes]:
    """Return the manifest and the bytes it was read from; ``ProjectFormatError`` if not one."""
    path = root / MANIFEST_FILE
    what = f"manifest {os.fspath(path)!r}"
    if not path.is_file():
        msg = f"the project has no manifest: {what} does not exist"
        raise ProjectFormatError(msg)
    data = _bytes(path, what)
    return parse_json(data, Manifest, what=what), data


def parse_json(data: bytes, model: type[M], *, what: str) -> M:
    """Parse the bytes of a JSON file the workspace wrote into its model.

    For bytes already read and checked, such as a run's sidecar against the hash the
    manifest records, so that what is parsed is what was checked.

    Parameters
    ----------
    data : bytes
        The file's bytes.
    model : type[FrozenModel]
        The model its contents validate into.
    what : str
        What the file is, naming it, such as ``"sidecar '/study/runs/isd/table.json'"``; it
        starts the message.

    Returns
    -------
    FrozenModel
        An instance of ``model``.

    Raises
    ------
    ProjectFormatError
        If the bytes are not UTF-8 text, not valid JSON, or not a valid ``model``.
    """
    try:
        value = json.loads(_decoded(data, what))
    except json.JSONDecodeError as err:
        msg = f"{what} is not valid JSON: {err}"
        raise ProjectFormatError(msg) from err
    return validate(model, value, error=ProjectFormatError, context=what)


def read_toml(path: Path, model: type[M], *, what: str) -> M:
    """Read a TOML file the workspace wrote, such as a dataset's record, into its model.

    Parameters
    ----------
    path : pathlib.Path
        The file.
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
        If the file is missing (the message says the project lacks a file its manifest
        lists), not UTF-8 text, not valid TOML, or not a valid ``model``.
    """
    return from_toml(model, _text(path, what), error=ProjectFormatError, context=what)


def _text(path: Path, what: str) -> str:
    """Return a project file's text; ``ProjectFormatError`` if it is missing or not UTF-8."""
    return _decoded(_bytes(path, what), what)


def _bytes(
    path: Path, what: str, *, hint: str = "restore the file from a copy of the project"
) -> bytes:
    """Return a project file's bytes; ``ProjectFormatError``, carrying ``hint``, if it is missing.

    A missing file is reported as one the manifest lists, so a reader that meets a file a
    change moved hands ``check_not_changing`` a ``ProjectFormatError``, never an ``OSError``.
    """
    try:
        return path.read_bytes()
    except FileNotFoundError as err:
        msg = f"{what} is missing: the project lacks a file its manifest lists"
        raise ProjectFormatError(msg, hint=hint) from err


def _decoded(data: bytes, what: str) -> str:
    """Return a project file's bytes as text; ``ProjectFormatError`` if they are not UTF-8."""
    try:
        return data.decode("utf-8")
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


def read_checked(
    path: Path, expected: str, *, what: str, missing_hint: str, changed_hint: str
) -> bytes:
    """Read a frozen file and check its bytes against the hash recorded for it.

    What puts such a file right depends on its kind, so the caller gives each hint: a
    missing registered file is registered again, but a raw file's dataset cannot be added
    again under its name.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    expected : str
        The ``h1`` hash recorded when the file was added.
    what : str
        What the file is, such as ``"raw file"``; it starts the message.
    missing_hint : str
        What to try next when the file does not exist, carried by the error.
    changed_hint : str
        What to try next when the bytes' hash is not ``expected``, carried by the error.

    Returns
    -------
    bytes
        The file's bytes.

    Raises
    ------
    ProjectFormatError
        If the file does not exist: the project lacks a file its manifest lists. The message
        names it, and the error carries ``missing_hint``.
    DataIntegrityError
        If the bytes' hash is not ``expected``; the message names the file and both hashes,
        and the error carries ``changed_hint``.
    """
    named = f"{what} {os.fspath(path)!r}"
    data = _bytes(path, named, hint=missing_hint)
    check_digest(hash_bytes(data), expected, what=named, hint=changed_hint)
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

        It first refuses if another staging folder holds a journal: that change did not
        finish, or another process is committing it, and one process writes to a project
        at a time. ``read_project_for_change`` settles such a change before a change reads
        the project. It also refuses if the project's manifest is no longer at the revision
        of ``manifest``: another change was committed or put back since this one read the
        project, so ``manifest`` would drop what that change listed, or this change may have
        read that change's files. M1 has no lock, so two writers whose commits overlap in
        time are not always caught. A journal of the moves to come is then written into
        this change's staging folder. Each file or folder being replaced or removed is moved
        into the staging folder; then each staged one is moved to its place; then
        ``manifest.json`` is replaced by ``manifest`` one revision on: the commit. If any
        step fails, every step already done is undone, so the project's files are as they
        were, and the manifest, listing what it listed, is written again one revision on,
        so that a reader that met a file this change moved sees that the project changed;
        then the error is raised.

        Parameters
        ----------
        manifest : Manifest
            The manifest listing the project as it is after this change, built from the one
            ``read_project_for_change`` returned and at its revision.

        Raises
        ------
        ProjectFormatError
            If another staging folder holds a journal; the message names it. Also if the
            project's manifest is not at ``manifest``'s revision; the message gives both
            revisions, and the hint says to make the change again. Either way nothing of
            this change has moved. Also if ``manifest.json`` is missing or not a manifest.
        OutputFileLockedError
            If a file or folder cannot be moved because of its permissions, as when a file
            in it is open in Excel on Windows; the message names the path in the project.
            Nothing the manifest lists has changed. Also if a step fails and putting
            everything back fails too, as when the manifest can be neither replaced nor
            written again, or the journal cannot be deleted once everything is back: the
            message names the staging folder that keeps the journal and any old copies,
            which the next change finishes putting back, and the error is chained to the one
            that stopped the commit. When what stopped the commit is not an ``Exception``,
            such as ``KeyboardInterrupt``, that is raised instead, with the failure to put
            things back added to it as a note.
        """
        root = self._root
        other = _interrupted_change(root)
        if other is not None:
            msg = f"cannot commit a change to {os.fspath(root)!r}: another change to it did "
            msg += "not finish, or is being committed, and its staging folder "
            msg += f"{os.fspath(other)!r} holds its journal; one process writes to a project at "
            msg += "a time"
            hint = "if no other program is changing the project, make the change again: it "
            hint += "first puts back the one that did not finish"
            raise ProjectFormatError(msg, hint=hint)
        # The manifest this commit replaces: it must be at the revision the change was built
        # from, and the journal records the hash of its bytes.
        current, replaced_bytes = _read_manifest(root)
        if current.revision != manifest.revision:
            msg = f"cannot commit a change to {os.fspath(root)!r}: the project changed since "
            msg += "this change read it, as another process committed a change to it or put "
            msg += f"one back; its manifest is at revision {current.revision}, and the change "
            msg += f"was built on revision {manifest.revision}"
            raise ProjectFormatError(msg, hint="make the change again")
        replaced = dict.fromkeys((*self._staged, *self._removed))
        moved_aside = [relpath for relpath in replaced if (root / relpath).exists()]
        created = dict.fromkeys(
            folder for relpath in self._staged for folder in _missing_folders(root, relpath)
        )
        # One revision on, so the manifest this commit writes differs from the one it
        # replaces even when both list the same files: that is how settling tells it landed.
        numbered = _one_revision_on(manifest)
        journal = {
            "manifest_hash": hash_bytes(replaced_bytes),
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
            write_manifest(root, numbered)
        except BaseException as err:
            try:
                _settle(root, self._folder, cause=err)
            except OutputFileLockedError as failed:
                if isinstance(err, Exception):
                    raise
                # An interrupt stays the interrupt, so the program stops as it was asked to.
                err.add_note(f"{failed} ({failed.hint})")
            raise
        # Committed: without its journal, the folder holds only old copies that may go. A
        # journal that cannot be deleted stays, and the next change settles it as landed.
        with contextlib.suppress(OSError):
            (self._folder / _JOURNAL).unlink()


@contextlib.contextmanager
def transaction(root: Path) -> Generator[Transaction, None, None]:
    """Open a staged change to a project; its staging folder is deleted when the block ends.

    Opening it only makes a fresh staging folder; it settles nothing, so a block that
    raises before committing leaves a staging folder an interrupted change left as it is.
    Read the project with ``read_project_for_change`` first, which settles such a folder,
    then stage the change in the block and call ``Transaction.commit`` with a manifest built
    from the one it returned; the commit refuses while another staging folder holds a
    journal, or once the project's manifest is at another revision.

    Parameters
    ----------
    root : pathlib.Path
        The project folder, already read with ``read_project_for_change``.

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
        # A journal still there means old copies wait in the folder for the next change.
        if not (folder / _JOURNAL).exists():
            shutil.rmtree(folder, ignore_errors=True)
            with contextlib.suppress(OSError):  # not empty: a leftover a later change deletes
                staging.rmdir()


def _settle(root: Path, folder: Path, *, cause: BaseException | None = None) -> None:
    """Put back the commit that ``folder``'s journal describes unless it landed; drop the journal.

    The commit landed if and only if the manifest no longer has the hash the journal
    recorded. Unless it landed, ``_put_back`` moves everything back; then the manifest is
    written again, listing what it listed, one revision on, before the journal goes (see
    the module docstring). A commit that landed needs nothing moved, nor does a journal an
    earlier settle put back in full but could not delete: its manifest is one revision on
    too, so it is judged the same way. A journal that is already gone when it is deleted,
    as when another process settling the same change deleted it first, counts as deleted.

    Raises
    ------
    OutputFileLockedError
        If a step fails, or the manifest cannot be written again. The journal stays, so the
        next change tries again; the message names ``folder``, which keeps the journal and
        any old copies not yet back, and the error is chained to ``cause``, or else to the
        first failure. Also if the journal cannot be deleted once the change is settled:
        the message names ``folder``, which keeps it for the next change to delete, and the
        error is chained to ``cause``, or else to the failure to delete it. The message
        says the change was put back, or that its commit landed, only when this call put
        it back or ``cause`` stopped its commit; otherwise it says only that the project
        is as its manifest lists it.
    """
    journal_path = folder / _JOURNAL
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    landed = hash_file(root / MANIFEST_FILE) != journal["manifest_hash"]
    if not landed:
        failures = _put_back(root, folder, journal)
        if not failures:
            try:
                write_manifest(root, _one_revision_on(_manifest(root)))
            except OSError as err:  # disk full, or the manifest open in another program
                failures.append(err)
        if failures:
            details = "; ".join(str(err) for err in failures)
            msg = f"a change to {os.fspath(root)!r} that did not finish could not be put back "
            msg += f"in full: {details}; its staging folder {os.fspath(folder)!r} keeps its "
            msg += "journal and any old copies not yet back"
            hint = "close the project's files open in another program, for example in Excel, "
            hint += "make its folders writable, or free disk space; the next change finishes "
            hint += "putting it back"
            first = failures[0] if cause is None else cause
            raise OutputFileLockedError(msg, hint=hint) from first
    try:
        # Gone already, as when another process settling the same change deleted it first.
        journal_path.unlink(missing_ok=True)
    except OSError as err:  # open in another program, or the folder not writable
        # The project is as its manifest lists it, and that manifest no longer has the hash
        # the journal recorded, so the next change settles the journal as landed. A put-back
        # also leaves its manifest one revision on, so only the call that ran the commit or
        # the put-back can say which happened: a settle that finds the commit landed and has
        # no cause may be meeting a journal an earlier put-back failed to delete.
        if not landed:
            settled = "it was put back"
        elif cause is not None:
            settled = "its commit landed"
        else:
            settled = "the project is as its manifest lists it"
        msg = f"a change to {os.fspath(root)!r} is settled ({settled}), but its journal "
        msg += f"could not be deleted: {err}; its staging folder {os.fspath(folder)!r} "
        msg += "keeps it"
        hint = "close the journal if another program holds it open, such as a backup or sync "
        hint += "program, or make the staging folder writable; the next change deletes it"
        raise OutputFileLockedError(msg, hint=hint) from (err if cause is None else cause)


def _put_back(root: Path, folder: Path, journal: dict[str, Any]) -> list[OSError]:
    """Move back what the commit ``journal`` describes moved; return the moves that failed.

    Each staged file or folder that reached the project goes back into ``folder``, each
    folder the commit created is removed, and each old copy goes back to its place. Every
    step is tried, even when one fails, and a step already done is skipped, so a change
    put back in part is put back in full by trying again.
    """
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
    return failures


def _one_revision_on(manifest: Manifest) -> Manifest:
    """Return ``manifest`` numbered one revision on, to replace the manifest at its revision."""
    return manifest.model_copy(update={"revision": manifest.revision + 1})


def _missing_folders(root: Path, relpath: PurePosixPath) -> list[PurePosixPath]:
    """Return the folders above ``relpath`` that ``root`` does not have yet, outermost first."""
    return [parent for parent in reversed(relpath.parents) if not (root / parent).exists()]


def _move(source: Path, destination: Path, *, named: Path) -> None:
    """Move a file or folder; a ``PermissionError`` becomes ``OutputFileLockedError``."""
    moved = "moved or replaced: it, or a file in it, is open in another program"
    with locked_as(named, action=moved, remedy="make the folder writable"):
        source.replace(destination)
