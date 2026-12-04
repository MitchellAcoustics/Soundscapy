"""Creating a project folder, and keeping datasets, context tables and instruments in it.

``init_project`` creates the folder. ``add_dataset`` copies a survey's raw export and its
mapping in, and ``open_dataset`` reads them back; ``add_table`` keeps a location or session
table beside a dataset, and ``context_table`` hands it to ``join_context`` once its bytes
check. ``register_angle_set`` and ``register_circumplex`` copy a user's angle set or
circumplex file in, so that everything read or projected in the project can name it. A
survey is always read under the project's ``settings.toml`` as it stands at that moment,
and carries that file and the project's registered instruments as its project context.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib.metadata
import os
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from soundscapy._model import _UNSET, M, _Unset, from_toml, to_toml, validate, versioned_label
from soundscapy.errors import (
    DataIntegrityError,
    DataReferenceError,
    FileFormatError,
    MappingError,
    ProjectEntryExistsError,
    ProjectFormatError,
    RunExistsError,
    ScaleViolationError,
)
from soundscapy.instrument.angles import AngleSet, read_angle_set, shipped_angle_sets
from soundscapy.instrument.circumplex import Circumplex, shipped_circumplexes
from soundscapy.instrument.lookup import Instruments, ProjectContext, read_circumplex
from soundscapy.profiles import DEFAULT_PROFILE, read_settings_file
from soundscapy.provenance import check_digest, hash_bytes, hash_file
from soundscapy.survey.context import ContextJoinSettings, read_table_file
from soundscapy.survey.mapping import SurveyMapping, _read_mapping, _write_mapping
from soundscapy.survey.read import (
    ReadOptions,
    _read_options,
    _read_survey,
    resolve_import_settings,
)
from soundscapy.workspace._io import replacing
from soundscapy.workspace._layout import (
    ANGLE_SETS,
    CIRCUMPLEXES,
    FOLDERS,
    FROZEN_FOLDERS,
    GITATTRIBUTES,
    MANIFEST_FILE,
    MAX_NAME_LENGTH,
    OS_METADATA_FILES,
    PROJECT_FILE,
    SETTINGS_FILE,
    STAGING,
    already_holds,
    check_name,
    context_file,
    dataset_dir,
    dataset_file,
    existing_name,
    file_name_problem,
    listed_name,
    mapping_file,
    raw_file,
    registered_file,
)
from soundscapy.workspace._records import (
    PROJECT_FORMAT,
    ContextTableRecord,
    DatasetEntry,
    DatasetRecord,
    Manifest,
    ProjectFile,
    RegisteredFile,
)
from soundscapy.workspace._saving import prepare_run, stage_run
from soundscapy.workspace._settings import save_settings
from soundscapy.workspace._store import (
    check_not_changing,
    read_checked,
    read_project,
    read_project_for_change,
    read_toml,
    reading_listed,
    transaction,
    write_manifest,
    write_text,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import PurePosixPath

    from soundscapy.survey.read import Survey

__all__ = [
    "add_dataset",
    "add_table",
    "context_table",
    "init_project",
    "open_dataset",
    "register_angle_set",
    "register_circumplex",
]

# A dataset keeps its status as the run "<dataset>-status".
_STATUS_RUN: Final = "{dataset}-status"
# The longest dataset name whose status run's name keeps to the name rule's length.
_MAX_DATASET_NAME: Final = MAX_NAME_LENGTH - len(_STATUS_RUN.format(dataset=""))
_FILE_NAME_HINT: Final = (
    "rename the export to a file name macOS, Linux and Windows all accept, for example "
    "with '-' in place of ':', then add it again"
)
_CHANGED_HINT: Final = "add it again once no other program is writing to it"
# What puts a stored file right, when it is missing or its bytes changed. A dataset's name
# stays taken, so its raw file cannot be added again under it.
_RAW_HINT: Final = (
    "no program may change a project's raw files: restore the file from a copy of the "
    "project; the dataset cannot be added again under its name, but its export can be added "
    "under another name"
)
_TABLE_HINT: Final = (
    "restore the file from a copy of the project, or add the table again with "
    "add_table(..., overwrite=True)"
)
# Inside a project no read takes settings keywords: on_scale_violation comes from settings.toml.
_SCALE_HINT: Final = (
    "add a missing_values code for a value that means no answer, or set coding.offset to "
    "shift the scale (a 0..4 export needs offset = 1.0), in the mapping; or set "
    'on_scale_violation = "exclude" under [import] in the project\'s settings.toml, which '
    "applies to every dataset in the project, to make each violating cell missing"
)
_TABLE_SUFFIX_HINT: Final = (
    "save the table as a .csv (comma-separated) or .tsv (tab-separated) file"
)
_UTF8_HINT: Final = (
    "re-save the table as UTF-8 text (in Excel: Save As, CSV UTF-8); a project keeps UTF-8 "
    "tables only"
)


@dataclasses.dataclass(frozen=True)
class _Kind:
    """What registering and looking up differ in, between angle sets and circumplexes."""

    what: str
    # The project folder of the registered files, whose name is the manifest's list of them.
    folder: PurePosixPath
    # The (name, version) pairs soundscapy ships.
    shipped: Callable[[], tuple[tuple[str, str], ...]]
    register: str

    @property
    def field(self) -> str:
        """The manifest's list of the registered files, named as their folder is."""
        return self.folder.name


_ANGLE_SET: Final = _Kind("angle set", ANGLE_SETS, shipped_angle_sets, "register_angle_set")
_CIRCUMPLEX: Final = _Kind("circumplex", CIRCUMPLEXES, shipped_circumplexes, "register_circumplex")


def init_project(path: str | os.PathLike[str]) -> Path:
    """Create a project folder, where a survey, its settings and its results are kept together.

    The new project holds:

    - ``soundscapy-project.toml``, which marks the folder as a project: its format (1), when
      it was created (UTC) and the soundscapy version that created it;
    - ``settings.toml``, the project's settings, which you may edit: it extends the
      ``sal-2026`` profile, pinned to its current version, with no overrides;
    - ``manifest.json``, the list of what the project holds, empty and at revision 0;
    - ``.gitattributes``, which keeps git from changing the line ends of the files the
      project compares with the hashes of their bytes, should you keep the project in
      git: everything under ``angle_sets``, ``circumplexes``, ``datasets`` and ``runs``,
      ``manifest.json``, and everything under ``.staging``, where a change that did not
      finish keeps the files its next change puts back;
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
    empty = Manifest(revision=0, datasets={}, runs={}, angle_sets=(), circumplexes=())
    write_manifest(root, empty)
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
    """Return the ``.gitattributes`` text that turns off line-end conversion where it matters.

    The frozen folders' files are checked against the hashes of their bytes. Settling a
    change that did not finish decides whether its commit landed by the hash of
    ``manifest.json``'s bytes, and puts back the copies kept under ``.staging``, which are
    then checked; so git must not convert those either.
    """
    lines = [
        "# Written by soundscapy. The project compares these files with the hashes of their",
        "# bytes, so git must not convert their line ends.",
        *(f"{folder}/** -text" for folder in FROZEN_FOLDERS),
        f"{MANIFEST_FILE} -text",
        f"{STAGING}/** -text",
    ]
    return "\n".join(lines) + "\n"


def add_dataset(
    project: str | os.PathLike[str],
    name: str,
    source: str | os.PathLike[str],
    mapping: SurveyMapping | str | os.PathLike[str],
    *,
    read_options: ReadOptions | Mapping[str, object] | _Unset = _UNSET,
) -> Survey:
    r"""Add a survey export and its mapping to a project, and return the survey read from it.

    The export is read as ``read_survey()`` reads it, under the project's ``settings.toml``
    as it now stands: its ``[import]`` section ranks just above the profile's, and its
    ``extends`` is the profile. Only then is anything written, in one change to the
    project: ``datasets/<name>/raw/<file name>``, a byte-for-byte copy of the export under
    its file name in composed Unicode (NFC), the form git stores, so that a clone on any
    system finds the copy under the name ``dataset.toml`` records;
    ``datasets/<name>/mapping.toml``, the mapping as ``write_mapping()`` writes it, which
    you may edit; ``datasets/<name>/dataset.toml``, the record of the export's name and
    hash, the read options with the format and delimiter resolved, and the number of
    responses; and the run ``<name>-status``, the survey's status as ``save_run`` saves
    it. If anything fails, the project holds and lists what it did before.

    The survey carries the project's settings file as its project context, so
    ``project()`` applies it as running the projection inside the project does.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    name : str
        The dataset's name: 1 to 57 ASCII letters, digits, ``.``, ``_`` or ``-``, starting
        with a letter or digit. Names equal after case-folding are the same name. Other
        project names may have 64 characters, but the dataset keeps its status as the run
        ``<name>-status``, whose name must keep to those 64.
    source : str or os.PathLike
        The survey export, a ``.csv`` or ``.tsv`` file, read at the path as given. Data
        frames are not accepted. The project keeps the export under its file name, composed
        to NFC, so the name must be one macOS, Linux and Windows all accept: none of
        ``/``, ``\``, ``:``, ``*``, ``?``, ``"``, ``<``, ``>``, ``|`` or a control
        character, no space or ``.`` at its end, and not a Windows device name such as
        ``nul.csv``.
    mapping : SurveyMapping, str or os.PathLike
        The mapping, or a mapping TOML file.
    read_options : ReadOptions or mapping, optional
        How the export is read; a mapping is validated into ``ReadOptions``. They are
        recorded, and the dataset is read with them every time it is opened.

    Returns
    -------
    Survey
        The survey, as ``open_dataset`` reads it back while its files and the settings stay
        as they are: its source names the file as the project keeps it.

    Raises
    ------
    ProjectFormatError
        If ``project`` is not a project, or ``name`` is longer than 57 characters or breaks
        the name rule. Also if the registered circumplex file the mapping names is missing
        (the message names it). Also if, as it commits, another change's journal waits in
        the project's ``.staging`` folder, or a change was committed or put back since this
        one read the project; nothing of this change is written. One process writes to a
        project at a time, and M1 has no lock: two writers whose commits overlap in time
        are not always caught.
    ProjectEntryExistsError
        If the project holds a dataset of that name, or registers the circumplex the
        mapping names under a label this soundscapy also ships.
    RunExistsError
        If the project holds a run named ``<name>-status``, which the status would replace.
    TypeError
        If ``source`` is not a path, or ``mapping`` is neither a mapping nor a path.
    SettingsError
        If ``read_options`` fails validation, or ``settings.toml`` is missing, not UTF-8 text
        or invalid; the message names the file.
    ScaleViolationError
        If a coded value lies outside its group's scale and ``settings.toml`` sets no
        ``on_scale_violation = "exclude"`` under ``[import]``; the hint names that setting,
        which applies to every dataset in the project.
    DataIntegrityError
        If the export changed while it was being added: it is hashed before it is read, and
        its hash after the read, or its copy's, differs. Also if the registered circumplex
        the mapping names no longer has its registered bytes. The message names the file
        and both hashes.
    OutputFileLockedError
        If a file in the project cannot be replaced because it is open in another program,
        including one that a change which did not finish left to be put back first. Also
        if the change cannot be put back in full once it failed, as when the manifest
        cannot be written for lack of disk space, or if its journal, or that of a change
        which did not finish, cannot be deleted once the change is settled: the message
        names the staging folder that keeps the journal, which the next change finishes
        putting back, or deletes.
    FileFormatError
        If the export's file name is one Windows cannot hold; the hint says to rename it.
    MappingError, FileFormatError, EncodingError, ColumnCollisionError
        As ``read_survey()`` raises them.
    MissingResponseIdError, DuplicateResponseIdError, CodingError
        As ``read_survey()`` raises them.
    DataReferenceError, ProfileConstraintError
        As ``read_survey()`` raises them for the profile ``settings.toml`` extends.

    References
    ----------
    Spec 6.18: ``add_dataset`` copies the raw export, writes ``dataset.toml`` and
    ``mapping.toml``, reads the survey and saves its status run; spec 6.3.4: the project's
    ``settings.toml`` ranks just above the profile.
    """
    root = Path(project)
    manifest = read_project_for_change(root)
    _check_dataset_name(name)
    existing = existing_name(name, manifest.datasets)
    if existing is not None:
        hint = "add the export under another name, or open the dataset with open_dataset"
        raise ProjectEntryExistsError(already_holds("dataset", existing, name), hint=hint)
    status = _STATUS_RUN.format(dataset=name)
    taken = existing_name(status, manifest.runs)
    if taken is not None:
        msg = f"the project already holds the run {taken!r}, where the dataset {name!r} "
        msg += "would keep its status"
        raise RunExistsError(msg, hint="add the export under another dataset name")
    if not isinstance(source, str | os.PathLike):
        msg = "add_dataset copies a survey from a file path (str or os.PathLike); in-memory "
        msg += f"data frames are not supported, got {type(source).__name__}"
        raise TypeError(msg)
    export_path = Path(source)
    kept = _kept_name(export_path)
    context = _project_context(root, manifest)
    resolved = _mapping(mapping, context.instruments)
    # Hashed before it is parsed, so a change during the parse shows in the copy's hash and
    # in the hash the survey records, which is taken after the parse.
    checked = _hash_before_read(export_path)
    survey = _read(export_path, resolved, _read_options(read_options), context)
    _same_hash(export_path, survey.source.hash, checked, what="export")
    data = export_path.read_bytes()
    actual = _unchanged(export_path, data, checked, what="export")
    if survey.source.name != kept:  # named as open_dataset will name it, from the copy
        survey = dataclasses.replace(survey, source=survey.source.model_copy(update={"name": kept}))
    status_frame, status_sidecar = prepare_run(survey, status)
    record = DatasetRecord(
        source=kept,
        raw_hash=actual,
        read_options=survey.source.read_options,
        n_rows=survey.n(),
        context={},
    )
    datasets = {**manifest.datasets, name: DatasetEntry(raw_hash=actual, context={})}
    runs = dict(manifest.runs)
    with transaction(root) as txn:
        txn.stage_folder(dataset_dir(name))
        raw = txn.staged(raw_file(name, record.source))
        raw.parent.mkdir()
        raw.write_bytes(data)
        _write_mapping(resolved, txn.staged(mapping_file(name)), instruments=context.instruments)
        write_text(txn.staged(dataset_file(name)), to_toml(record))
        runs[status] = stage_run(txn, status, status_frame, status_sidecar)
        txn.commit(manifest.model_copy(update={"datasets": datasets, "runs": runs}))
    return survey


def open_dataset(project: str | os.PathLike[str], name: str) -> Survey:
    """Read a project's dataset again, from its raw file, as it was added.

    The raw file is checked against the hash recorded when it was added, then read with
    the recorded read options, under ``mapping.toml`` and ``settings.toml`` as they now
    stand: an edit to either takes effect here, and is recorded in the survey's
    ``provenance["mapping_hash"]``, ``["profile"]`` and ``["overrides"]``. The survey
    carries the settings file as its project context, so ``project()`` applies it as
    running the projection inside the project does.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    name : str
        The dataset's name; names equal after case-folding are the same name.

    Returns
    -------
    Survey
        The survey read from the raw file.

    Raises
    ------
    ProjectFormatError
        If ``project`` is not a project; if the dataset's ``dataset.toml`` or raw file, or
        the registered circumplex file its mapping names, is missing, or ``dataset.toml`` is
        not a valid record (the message names the file); or if ``dataset.toml`` is missing
        or does not match the manifest because of a change to the project: one that has not
        finished (the message names the staging folder holding its journal, and the hint
        says the project's next change puts the project back as its manifest lists it), or
        one another process committed while the dataset was read (the hint says to read it
        again).
    DataReferenceError
        If the project holds no dataset of that name; the message lists the datasets.
    DataIntegrityError
        If the raw file's bytes changed since the dataset was added, or while it was read;
        if ``dataset.toml`` records a hash the manifest does not; or if the registered
        circumplex the mapping names no longer has its registered bytes. The message names
        the file and both hashes. This error for a changed file, and ``ProjectFormatError``
        for a missing one, carry a hint: for the raw file, to restore it from a copy of the
        project, or to add the export under another dataset name, since the dataset cannot
        be added again under its own; for the registered circumplex, to restore it, or to
        register the same file again when it is missing, or the edited file under a new
        version when its bytes changed.
    ProjectEntryExistsError
        If the project registers the circumplex the mapping names under a label this
        soundscapy also ships.
    SettingsError
        If ``settings.toml`` is missing, not UTF-8 text or invalid; the message names the
        file.
    ScaleViolationError
        If a coded value lies outside its group's scale and ``settings.toml`` sets no
        ``on_scale_violation = "exclude"`` under ``[import]``; the hint names that setting,
        which applies to every dataset in the project.
    MappingError, CodingError, DuplicateResponseIdError, MissingResponseIdError
        As ``read_survey()`` raises them, for instance after an edit to ``mapping.toml``;
        ``MappingError`` also if ``mapping.toml`` is missing or not UTF-8 text, naming it.

    References
    ----------
    Spec 6.18: ``open_dataset`` re-reads the raw file, checking its hash, and re-applies the
    mapping; spec 6.3.4: the project's ``settings.toml`` ranks just above the profile.
    """
    root = Path(project)
    manifest = read_project(root)
    dataset = _dataset(root, manifest, name)
    record = _listed_record(root, manifest, dataset)
    raw = root / raw_file(dataset, record.source)
    read_checked(
        raw, record.raw_hash, what="raw file", missing_hint=_RAW_HINT, changed_hint=_RAW_HINT
    )
    context = _project_context(root, manifest)
    mapping = _read_mapping(root / mapping_file(dataset), instruments=context.instruments)
    survey = _read(raw, mapping, record.read_options, context)
    # The parse reads the file again; the hash the survey records is taken after it.
    what = f"raw file {os.fspath(raw)!r}"
    check_digest(
        survey.source.hash, record.raw_hash, what=what, source="the manifest", hint=_RAW_HINT
    )
    return survey


def add_table(
    project: str | os.PathLike[str],
    dataset: str,
    level: Literal["location", "session"],
    path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> None:
    """Keep a location or session table beside a project's dataset, to join onto it later.

    The table's key column must be the column the dataset's ``mapping.toml`` gives the id
    role ``level``, under the same name. The file is copied byte for byte to
    ``datasets/<dataset>/context/<level>.csv`` (or ``.tsv``), and its hash recorded in the
    dataset's record and the manifest, in one change to the project: if anything fails, the
    project holds and lists what it did before. ``context_table`` returns the stored file for
    ``join_context()``.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    dataset : str
        The dataset's name; names equal after case-folding are the same name.
    level : {"location", "session"}
        The id role the table is keyed by.
    path : str or os.PathLike
        The table: a UTF-8 ``.csv`` (comma-separated) or ``.tsv`` (tab-separated) file, one
        row per key.
    overwrite : bool, optional
        Whether to replace a table the dataset holds for ``level``; false by default. The
        old file is removed.

    Raises
    ------
    ProjectFormatError
        If ``project`` is not a project; if the dataset's ``dataset.toml`` is missing or not
        a valid record; or if the registered circumplex file the mapping names is missing
        (the message names the file). Also if, as it commits, another change's journal
        waits in the project's ``.staging`` folder, or a change was committed or put back
        since this one read the project; nothing of this change is written. One process
        writes to a project at a time, and M1 has no lock: two writers whose commits overlap
        in time are not always caught.
    SettingsError
        If ``level`` is neither ``"location"`` nor ``"session"``.
    DataReferenceError
        If the project holds no dataset of that name; the message lists the datasets.
    ProjectEntryExistsError
        If the dataset holds a table for ``level`` and ``overwrite`` is false, or the
        project registers the circumplex the mapping names under a label this soundscapy
        also ships.
    MappingError
        If the dataset's mapping names no column for ``level``, or the table has no such
        column; the message names the role or the column. Also if ``mapping.toml`` is
        missing, not UTF-8 text or invalid; the message names the file.
    FileFormatError
        If the file's suffix is neither ``.csv`` nor ``.tsv`` (``.txt`` and ``.xlsx``
        included), or the file is malformed.
    EncodingError
        If the file is not UTF-8 text; the hint says to re-save it as UTF-8.
    DataIntegrityError
        If the file changed between its key column being checked and its being copied; if
        the dataset's ``dataset.toml`` records a hash the manifest does not; or if the
        registered circumplex the mapping names no longer has its registered bytes. The
        message names the file and both hashes.
    OutputFileLockedError
        If a file in the project cannot be replaced because it is open in another program,
        including one that a change which did not finish left to be put back first. Also
        if the change cannot be put back in full once it failed, as when the manifest
        cannot be written for lack of disk space, or if its journal, or that of a change
        which did not finish, cannot be deleted once the change is settled: the message
        names the staging folder that keeps the journal, which the next change finishes
        putting back, or deletes.

    References
    ----------
    Spec 6.5.1: ``add_table`` copies the file byte for byte to
    ``datasets/<name>/context/<level>.<suffix>``, records its hash in ``dataset.toml`` and
    the manifest, and validates the key column against the dataset's mapping.
    """
    root = Path(project)
    manifest = read_project_for_change(root)
    role = validate(ContextJoinSettings, {"level": level}, context="invalid add_table").level
    stored = _dataset(root, manifest, dataset)
    record = _listed_record(root, manifest, stored)
    old = record.context.get(role)
    if old is not None and not overwrite:
        msg = f"the dataset {stored!r} already holds a {role!r} table"
        raise ProjectEntryExistsError(msg, hint="pass overwrite=True to replace it")
    mapping_path = root / mapping_file(stored)
    mapping = _read_mapping(mapping_path, instruments=_RegisteredInstruments(root, manifest))
    key = getattr(mapping.ids, role)
    if not key:
        msg = f"cannot add a {role} table to the dataset {stored!r}: its mapping names no "
        msg += f"{role} id column"
        hint = f"map the {role} column under [ids] in {os.fspath(mapping_path)!r}"
        raise MappingError(msg, hint=hint)
    source = Path(path)
    # Hashed before it is read, so a change during the read shows in the copy's hash.
    text, checked = read_table_file(source, suffix_hint=_TABLE_SUFFIX_HINT, utf8_hint=_UTF8_HINT)
    header = [str(column) for column in text.frame.columns]
    if key not in header:
        msg = f"the {role} table {os.fspath(source)!r} has no column {key!r}, the {role} id "
        msg += f"column of the dataset's mapping; its columns: {header}"
        raise MappingError(msg, hint=f"name the table's {role} column {key!r}")
    data = source.read_bytes()
    suffix = source.suffix.lower()  # ".csv" or ".tsv", the suffixes read_table_file reads
    table = ContextTableRecord.model_validate(
        {"suffix": suffix, "hash": _unchanged(source, data, checked, what=f"{role} table")}
    )
    entry = manifest.datasets[stored]
    listed = entry.model_copy(update={"context": {**entry.context, role: table.hash}})
    updated = record.model_copy(update={"context": {**record.context, role: table}})
    with transaction(root) as txn:
        if old is not None and old.suffix != suffix:
            txn.remove(context_file(stored, role, old.suffix))
        txn.stage_file(context_file(stored, role, suffix)).write_bytes(data)
        write_text(txn.stage_file(dataset_file(stored)), to_toml(updated))
        txn.commit(manifest.model_copy(update={"datasets": {**manifest.datasets, stored: listed}}))


def context_table(
    project: str | os.PathLike[str], dataset: str, level: Literal["location", "session"]
) -> Path:
    """Return a dataset's stored context table, once its bytes match the recorded hash.

    Pass it to ``join_context()`` with the survey ``open_dataset`` returns:
    ``join_context(open_dataset(p, d), context_table(p, d, "location"), "location")``.
    The table is checked against the manifest as this returns, and only its path is
    returned: a change to the table made after that, by another process changing the
    project, is not detected by the read that follows, which reads the path again.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    dataset : str
        The dataset's name; names equal after case-folding are the same name.
    level : {"location", "session"}
        The id role the table is keyed by.

    Returns
    -------
    pathlib.Path
        The stored file, ``datasets/<dataset>/context/<level>.csv`` (or ``.tsv``), in the
        project folder.

    Raises
    ------
    ProjectFormatError
        If ``project`` is not a project; if the dataset's ``dataset.toml`` or the stored
        table is missing, or ``dataset.toml`` is not a valid record (the message names the
        file); or if ``dataset.toml`` or the stored table is missing, or does not match the
        manifest, because of a change to the project: one that has not finished (the
        message names the staging folder holding its journal, and the hint says the
        project's next change puts the project back as its manifest lists it), or one
        another process committed while the table was read (the hint says to read it
        again).
    DataReferenceError
        If the project holds no dataset of that name, or the dataset no table for
        ``level``; the message lists the datasets, or the dataset's tables.
    DataIntegrityError
        Otherwise, if the file's bytes changed since it was added, or ``dataset.toml``
        records a hash the manifest does not; the message names the file and both hashes.
        This error for a changed table, and ``ProjectFormatError`` for a missing one, carry
        the hint to restore it from a copy of the project, or to add the table again with
        ``add_table(..., overwrite=True)``.

    References
    ----------
    Spec 6.5.1: a dataset may carry location and session tables, joined only on request.
    """
    root = Path(project)
    manifest = read_project(root)
    stored = _dataset(root, manifest, dataset)
    record = _listed_record(root, manifest, stored)
    table = record.context.get(level)
    if table is None:
        msg = f"the dataset {stored!r} has no {level!r} table; its tables: "
        msg += f"{sorted(record.context)}"
        raise DataReferenceError(msg, hint="add one with add_table")
    path = root / context_file(stored, level, table.suffix)
    # A change moves a table before its record: one that did not finish can leave the table
    # aside, and one committed after the record was read can replace it.
    with reading_listed(root, manifest):
        read_checked(
            path,
            table.hash,
            what=f"{level} table",
            missing_hint=_TABLE_HINT,
            changed_hint=_TABLE_HINT,
        )
    return path


def register_angle_set(project: str | os.PathLike[str], path: str | os.PathLike[str]) -> None:
    """Copy a user's angle set file into a project, so its datasets can be projected with it.

    The file is validated as ``read_angle_set()`` reads it, then copied byte for byte to
    ``angle_sets/<name>/<version>.toml``, under the name and version it declares, and its
    hash recorded in the manifest, in one change to the project: if anything fails, the
    project holds and lists what it did before. A projection of a survey opened from the
    project can then name the set as ``"<name>@<version>"``: a set passed in
    ``angle_sets=`` comes first, then the project's registered sets, then the shipped ones.
    Each time a projection names it, the stored file is checked against the recorded hash.
    ``angle_set()`` never sees it. The set may be for a circumplex the project registers;
    whether it matches the survey's circumplex and its number of positions is checked when
    it is used.

    Registering the same file again changes nothing while the stored file has the
    registered bytes. If the stored file is missing, registering the same file again writes
    it again, in one change to the project, which lists what it listed: that restores it.
    If the stored file's bytes changed, registering the same file again is refused and
    writes nothing, since a change never replaces a registered file: restore it from a copy
    of the project, or give the edited file a new version and register it.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    path : str or os.PathLike
        The angle set file, UTF-8 TOML in the shipped format. Its ``name`` and ``version``
        must each be 1 to 64 ASCII letters, digits, ``.``, ``_`` or ``-``, starting with a
        letter or digit, since they name its folder and file in the project.

    Raises
    ------
    ProjectFormatError
        If ``project`` is not a project, or the set's name or version breaks the name rule.
        Also if, as it commits, another change's journal waits in the project's ``.staging``
        folder, or a change was committed or put back since this one read the project;
        nothing of this change is written. One process writes to a project at a time, and M1
        has no lock: two writers whose commits overlap in time are not always caught.
    DataReferenceError
        If the file does not exist.
    SettingsError
        If the file is not UTF-8 text, is not valid TOML or fails validation; the message
        names the file.
    ProjectEntryExistsError
        If soundscapy ships an angle set or a circumplex of the set's name, in any version
        (the message names the shipped label); if the project registers an angle set of
        the same name after case-folding in another spelling (the message names both
        spellings); or if the project registers the same label, the same after
        case-folding, from a file with other bytes (the message names both hashes).
    DataIntegrityError
        If the file changed between being read and being copied; the message names it and
        both hashes. Also if the project registers the same file but the stored file's
        bytes changed: the message names the stored file and both hashes, the hint says to
        restore it or to register the edited file under a new version, and nothing is
        written.
    OutputFileLockedError
        If a file in the project cannot be replaced because it is open in another program,
        including one that a change which did not finish left to be put back first. Also
        if the change cannot be put back in full once it failed, as when the manifest
        cannot be written for lack of disk space, or if its journal, or that of a change
        which did not finish, cannot be deleted once the change is settled: the message
        names the staging folder that keeps the journal, which the next change finishes
        putting back, or deletes.

    References
    ----------
    Spec 6.18: ``register_angle_set`` validates the file and copies it to
    ``angle_sets/<name>/<version>.toml``.
    """
    root = Path(project)
    manifest = read_project_for_change(root)
    source = Path(path)
    checked = _hash_before_read(source)
    _register(root, manifest, _ANGLE_SET, read_angle_set(source), source, checked)


def register_circumplex(project: str | os.PathLike[str], path: str | os.PathLike[str]) -> None:
    """Copy a user's circumplex file into a project, so its datasets' mappings can name it.

    The file is validated as ``read_circumplex()`` reads it, then copied byte for byte to
    ``circumplexes/<name>/<version>.toml``, under the name and version it declares, and its
    hash recorded in the manifest, in one change to the project: if anything fails, the
    project holds and lists what it did before. A mapping read in the project (by ``add_dataset`` or
    ``open_dataset``) can then name it as its ``instrument`` and ``instrument_version``: the
    project's registered circumplexes come first, then the shipped ones. Each time a
    mapping names it, the stored file is checked against the recorded hash.
    ``circumplex()`` never sees it.

    Registering the same file again changes nothing while the stored file has the
    registered bytes. If the stored file is missing, registering the same file again writes
    it again, in one change to the project, which lists what it listed: that restores it.
    If the stored file's bytes changed, registering the same file again is refused and
    writes nothing, since a change never replaces a registered file: restore it from a copy
    of the project, or give the edited file a new version and register it.

    Parameters
    ----------
    project : str or os.PathLike
        The project folder.
    path : str or os.PathLike
        The circumplex file, UTF-8 TOML in the shipped format. Its ``name`` and ``version``
        must each be 1 to 64 ASCII letters, digits, ``.``, ``_`` or ``-``, starting with a
        letter or digit, since they name its folder and file in the project.

    Raises
    ------
    ProjectFormatError
        If ``project`` is not a project, or the circumplex's name or version breaks the
        name rule. Also if, as it commits, another change's journal waits in the project's
        ``.staging`` folder, or a change was committed or put back since this one read the
        project; nothing of this change is written. One process writes to a project at a
        time, and M1 has no lock: two writers whose commits overlap in time are not always
        caught.
    DataReferenceError
        If the file does not exist.
    SettingsError
        If the file is not UTF-8 text, is not valid TOML or fails validation; the message
        names the file.
    ProjectEntryExistsError
        If soundscapy ships a circumplex or an angle set of the circumplex's name, in any
        version (the message names the shipped label); if the project registers a
        circumplex of the same name after case-folding in another spelling (the message
        names both spellings); or if the project registers the same label, the same after
        case-folding, from a file with other bytes (the message names both hashes).
    DataIntegrityError
        If the file changed between being read and being copied; the message names it and
        both hashes. Also if the project registers the same file but the stored file's
        bytes changed: the message names the stored file and both hashes, the hint says to
        restore it or to register the edited file under a new version, and nothing is
        written.
    OutputFileLockedError
        If a file in the project cannot be replaced because it is open in another program,
        including one that a change which did not finish left to be put back first. Also
        if the change cannot be put back in full once it failed, as when the manifest
        cannot be written for lack of disk space, or if its journal, or that of a change
        which did not finish, cannot be deleted once the change is settled: the message
        names the staging folder that keeps the journal, which the next change finishes
        putting back, or deletes.

    References
    ----------
    Spec 6.18: a project's ``circumplexes/<name>/<version>.toml`` are looked up before the
    shipped circumplexes.
    """
    root = Path(project)
    manifest = read_project_for_change(root)
    source = Path(path)
    checked = _hash_before_read(source)
    _register(root, manifest, _CIRCUMPLEX, read_circumplex(source), source, checked)


def _hash_before_read(source: Path) -> str:
    """Return a file's hash before it is read, so a change during the read shows in its copy.

    A path that is not a file has none; the reader then raises its own error, naming it.
    """
    return hash_file(source) if source.is_file() else ""


def _register(
    root: Path,
    manifest: Manifest,
    kind: _Kind,
    found: AngleSet | Circumplex,
    source: Path,
    checked: str,
) -> None:
    """Copy a validated file into the project under its label, unless the label is refused.

    A label already registered from the same bytes is written again only when its copy is
    missing. A copy whose bytes changed is refused (``_read_registered``) rather than
    replaced, and otherwise nothing is written.
    """
    check_name(found.name, what=kind.what)
    check_name(found.version, what=f"{kind.what} version")
    label = versioned_label(found.name, found.version)
    shipped = _shipped_named(found.name)
    if shipped:
        msg = f"the {kind.what} {label!r} cannot be registered: soundscapy ships "
        msg += f"{', '.join(shipped)}, and a registered name may not be a shipped one, in "
        msg += "any version"
        raise ProjectEntryExistsError(
            msg, hint="change the name the file declares to one soundscapy does not ship"
        )
    registered: tuple[RegisteredFile, ...] = getattr(manifest, kind.field)
    # Names equal after case-folding are one name, kept in one folder, so it has one spelling.
    spelled = existing_name(found.name, [entry.name for entry in registered])
    if spelled is not None and spelled != found.name:
        first = next(entry for entry in registered if entry.name == spelled)
        msg = f"the {kind.what} {label!r} cannot be registered: the project registers the "
        msg += f"{kind.what} {versioned_label(spelled, first.version)!r}, and "
        msg += f"{found.name!r} is the name {spelled!r} spelled otherwise; names equal after "
        msg += "case-folding are the same name"
        hint = f"declare the name as {spelled!r}, the registered spelling, in the file"
        raise ProjectEntryExistsError(msg, hint=hint)
    data = source.read_bytes()
    digest = _unchanged(source, data, checked, what=f"{kind.what} file")
    stored = registered_file(kind.folder, found.name, found.version)
    versions = {entry.version: entry for entry in registered if entry.name == found.name}
    version = existing_name(found.version, versions)
    if version is None:
        listed = (*registered, RegisteredFile(name=found.name, version=found.version, hash=digest))
    elif versions[version].hash != digest:
        existing = versioned_label(found.name, version)
        msg = f"the project already registers the {kind.what} {existing!r} from a file with "
        msg += f"hash {versions[version].hash}; {os.fspath(source)!r}, which declares "
        msg += f"{label!r}, has hash {digest}"
        hint = "give the file a new version to register it beside the registered one"
        raise ProjectEntryExistsError(msg, hint=hint)
    elif not (root / stored).exists():
        # Registered with these bytes, but the copy is missing: the change writes it again,
        # moving nothing aside, and the manifest lists what it listed.
        listed = registered
    else:
        # Registered with these bytes and kept: nothing to change once the copy has them. A
        # copy whose bytes changed is refused, not replaced, which would move it aside.
        _read_registered(root / stored, digest, kind)
        return
    with transaction(root) as txn:
        txn.stage_file(stored).write_bytes(data)
        txn.commit(manifest.model_copy(update={kind.field: listed}))


def _shipped_named(name: str) -> list[str]:
    """Each shipped angle set or circumplex whose name is ``name`` after case-folding."""
    named: list[str] = []
    for kind in (_ANGLE_SET, _CIRCUMPLEX):
        shipped = kind.shipped()
        spelled = existing_name(name, [shipped_name for shipped_name, _ in shipped])
        named += [
            f"the {kind.what} {versioned_label(shipped_name, version)!r}"
            for shipped_name, version in shipped
            if shipped_name == spelled
        ]
    return named


def _check_dataset_name(name: str) -> None:
    """Refuse a dataset name that breaks the name rule, or leaves its status run none."""
    if len(name) > _MAX_DATASET_NAME:
        status_run = _STATUS_RUN.format(dataset="<name>")
        msg = f"dataset name {name!r} is not allowed: it has {len(name)} characters, and a "
        msg += f"dataset name has at most {_MAX_DATASET_NAME}, so that its status run, "
        msg += f"{status_run!r}, keeps to the {MAX_NAME_LENGTH} characters of every name"
        hint = f"choose a dataset name of at most {_MAX_DATASET_NAME} characters"
        raise ProjectFormatError(msg, hint=hint)
    check_name(name, what="dataset")


def _kept_name(source: Path) -> str:
    """Return the name the export's raw copy keeps, refusing one Windows cannot hold."""
    # Composed (NFC) as git stores a file name: a name macOS gives decomposed would
    # otherwise be recorded in a form a clone on Linux or Windows lacks.
    kept = unicodedata.normalize("NFC", source.name)
    problem = file_name_problem(kept)
    if problem is not None:
        msg = f"the export {os.fspath(source)!r} cannot be added: the project keeps it under "
        msg += f"its file name, and {kept!r} is not allowed: {problem}"
        raise FileFormatError(msg, hint=_FILE_NAME_HINT)
    return kept


def _project_context(root: Path, manifest: Manifest) -> ProjectContext:
    """Return what a survey read in the project carries: its settings file and instruments."""
    return ProjectContext(
        settings=read_settings_file(root / SETTINGS_FILE),
        instruments=_RegisteredInstruments(root, manifest),
    )


class _RegisteredInstruments(Instruments):
    """The circumplexes and angle sets a project registers, each read when it is looked up.

    Only the project folder and each registered file's hash are held, so the value pickles
    and deep-copies as its base does, and a survey carrying it can go to another process.
    A lookup that resolves to a registered file reads it and checks its bytes against the
    registered hash every time.
    """

    __slots__ = ("_angle_set_hashes", "_circumplex_hashes", "_root")

    def __init__(self, root: Path, manifest: Manifest) -> None:
        super().__init__()
        # Absolute, so a lookup still finds the files after the working folder changes, or
        # in a worker process started in another one.
        self._root = root.absolute()
        self._angle_set_hashes = {(f.name, f.version): f.hash for f in manifest.angle_sets}
        self._circumplex_hashes = {(f.name, f.version): f.hash for f in manifest.circumplexes}

    def get_circumplex(self, name: str, version: str) -> tuple[Circumplex, str] | None:
        """Return a registered circumplex, read from its checked file, and the file's hash.

        Parameters
        ----------
        name, version : str
            Identity of the circumplex.

        Returns
        -------
        tuple of (Circumplex, str) or None
            The circumplex and the ``h1`` hash of its file; ``None`` when the project
            registers none under that name and version.

        Raises
        ------
        ProjectEntryExistsError
            If the installed soundscapy also ships a circumplex under that label.
        ProjectFormatError
            If the registered file is missing; the message names it, and the hint says to
            restore it or to register the same file again.
        DataIntegrityError
            If the file's bytes no longer match the registered hash; the message names the
            file and both hashes, and the hint says to restore it, or to give the edited
            file a new version and register it.
        """
        return self._registered(_CIRCUMPLEX, Circumplex, self._circumplex_hashes, name, version)

    def get_angle_set(self, name: str, version: str) -> tuple[AngleSet, str] | None:
        """Return a registered angle set, read from its checked file, and the file's hash.

        Parameters
        ----------
        name, version : str
            Identity of the set.

        Returns
        -------
        tuple of (AngleSet, str) or None
            The set and the ``h1`` hash of its file; ``None`` when the project registers
            none under that name and version.

        Raises
        ------
        ProjectEntryExistsError
            If the installed soundscapy also ships an angle set under that label.
        ProjectFormatError
            If the registered file is missing; the message names it, and the hint says to
            restore it or to register the same file again.
        DataIntegrityError
            If the file's bytes no longer match the registered hash; the message names the
            file and both hashes, and the hint says to restore it, or to give the edited
            file a new version and register it.
        """
        return self._registered(_ANGLE_SET, AngleSet, self._angle_set_hashes, name, version)

    def _registered(
        self,
        kind: _Kind,
        model: type[M],
        hashes: Mapping[tuple[str, str], str],
        name: str,
        version: str,
    ) -> tuple[M, str] | None:
        """Return a registered file's object, read once its bytes check, and its hash.

        ``None`` when ``hashes`` holds no file under that name and version. A label that
        soundscapy now ships too is refused, since the registered file would silently stand
        in for the published one.
        """
        digest = hashes.get((name, version))
        if digest is None:
            return None
        if (name, version) in kind.shipped():
            label = versioned_label(name, version)
            msg = f"the project {os.fspath(self._root)!r} registers the {kind.what} {label!r}, "
            msg += "which this soundscapy also ships; a registered label may not be a shipped one"
            hint = f"change the name the project's file declares, register it with {kind.register}"
            hint += ", and use that name"
            raise ProjectEntryExistsError(msg, hint=hint)
        path = self._root / registered_file(kind.folder, name, version)
        data = _read_registered(path, digest, kind)
        context = f"registered {kind.what} file {os.fspath(path)!r}"
        return from_toml(model, data.decode("utf-8"), context=context), digest


def _read_registered(path: Path, digest: str, kind: _Kind) -> bytes:
    """Read a registered file's copy in the project, once its bytes have the registered hash.

    It is read without ``reading_listed``: no change moves aside a registered file that the
    manifest lists, since registering the same file again writes only a missing copy and
    refuses a changed one, so a copy found missing or changed is an edit, never a change
    met part way. A missing copy is written again by registering the same file again; a
    changed one is restored from a copy of the project, or its edit registered under a new
    version.
    """
    missing = "restore the file from a copy of the project, or register the same file again "
    missing += f"with {kind.register}"
    changed = "restore the file from a copy of the project; to keep the edit, give the edited "
    changed += f"file a new version and register it with {kind.register}"
    return read_checked(
        path,
        digest,
        what=f"registered {kind.what} file",
        missing_hint=missing,
        changed_hint=changed,
    )


def _unchanged(source: Path, data: bytes, checked: str, *, what: str) -> str:
    """Return the hash of the bytes copied from ``source``, if it is the hash it was read with."""
    actual = hash_bytes(data)
    _same_hash(source, actual, checked, what=what)
    return actual


def _same_hash(source: Path, actual: str, checked: str, *, what: str) -> None:
    """Refuse a file being added whose hash ``actual`` is not the one it was read with.

    A file that changed between being checked and being copied would put bytes nobody
    checked into the project, pinned by their hash.
    """
    if actual != checked:
        msg = f"the {what} {os.fspath(source)!r} changed while it was being added: it has "
        msg += f"hash {actual}, but was read with hash {checked}"
        raise DataIntegrityError(msg, hint=_CHANGED_HINT)


def _mapping(
    mapping: SurveyMapping | str | os.PathLike[str], instruments: Instruments
) -> SurveyMapping:
    """Return the mapping itself, or the mapping file read with the project's instruments."""
    if isinstance(mapping, SurveyMapping):
        return mapping
    if isinstance(mapping, str | os.PathLike):
        return _read_mapping(mapping, instruments=instruments)
    msg = f"mapping must be a SurveyMapping or a path, got {type(mapping).__name__}"
    raise TypeError(msg)


def _read(
    source: Path, mapping: SurveyMapping, options: ReadOptions, context: ProjectContext
) -> Survey:
    """Read a survey under the project's settings file; a scale violation's hint names it."""
    resolution = resolve_import_settings(project=context.settings)
    try:
        return _read_survey(
            source,
            mapping,
            read_options=options,
            resolution=resolution,
            instruments=context.instruments,
            project_context=context,
        )
    except ScaleViolationError as err:
        raise ScaleViolationError(str(err), hint=_SCALE_HINT) from err


def _dataset(root: Path, manifest: Manifest, name: str) -> str:
    """Return the name a listed dataset is stored under, the same name as ``name``."""
    hint = "add the export with add_dataset"
    return listed_name(root, name, manifest.datasets, what="dataset", hint=hint)


def _listed_record(root: Path, manifest: Manifest, dataset: str) -> DatasetRecord:
    """Read a listed dataset's record, ``dataset.toml``, once it agrees with the manifest.

    The record must give the raw file the hash the manifest lists, and hold the context
    tables the manifest lists, each with its listed hash: a reader trusts only the manifest.
    A record that is missing, unreadable or disagrees because of a change, one that did not
    finish or one committed while it was read, raises ``ProjectFormatError``
    (``check_not_changing``); otherwise a missing or malformed record raises
    ``ProjectFormatError`` naming it, and one that disagrees was edited
    (``DataIntegrityError``, naming it and both hashes).
    """
    path = root / dataset_file(dataset)
    what = f"dataset record {os.fspath(path)!r}"
    # A change moves the record aside before it moves the new one in, so a reader can find
    # it missing while the change has not finished, or as it commits.
    with reading_listed(root, manifest):
        record = read_toml(path, DatasetRecord, what=what)
    entry = manifest.datasets[dataset]
    tables = {level: table.hash for level, table in record.context.items()}
    compared: list[tuple[str, str | None, str | None]] = [
        ("the raw file", record.raw_hash, entry.raw_hash)
    ]
    compared += [
        (f"the {level!r} table", tables.get(level), entry.context.get(level))
        for level in sorted(tables.keys() | entry.context.keys())
    ]
    for named, recorded, listed in compared:
        if recorded != listed:
            msg = f"{what} records {_hash_or_none(recorded)} for {named}, but the manifest "
            msg += f"records {_hash_or_none(listed)}"
            # Outside any handler, so a change is reported with no edit report chained to it.
            check_not_changing(root, manifest, found=msg)
            hint = "soundscapy alone writes dataset.toml; restore the dataset's files as they "
            hint += "were added, or add the dataset again under another name"
            raise DataIntegrityError(msg, hint=hint)
    return record


def _hash_or_none(digest: str | None) -> str:
    """Name a hash a record or the manifest gives, or say it gives none."""
    return "no hash" if digest is None else f"the hash {digest}"
