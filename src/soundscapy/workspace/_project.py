"""Creating a project folder, and keeping datasets and their context tables in it.

``init_project`` creates the folder. ``add_dataset`` copies a survey's raw export and its
mapping in, and ``open_dataset`` reads them back; ``add_table`` keeps a location or session
table beside a dataset, and ``context_table`` hands it to ``join_context`` once its bytes
check. A survey is always read under the project's ``settings.toml`` as it stands at that
moment, and carries that file as its project context.
"""

from __future__ import annotations

import datetime as dt
import importlib.metadata
import os
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from soundscapy._frames import read_text_table
from soundscapy._model import _UNSET, _Unset, to_toml, validate
from soundscapy.errors import (
    DataIntegrityError,
    DataReferenceError,
    EncodingError,
    FileFormatError,
    MappingError,
    ProjectEntryExistsError,
    ProjectFormatError,
    RunExistsError,
    ScaleViolationError,
)
from soundscapy.instrument.lookup import Instruments, ProjectContext
from soundscapy.profiles import DEFAULT_PROFILE, read_settings_file
from soundscapy.provenance import hash_bytes, hash_file
from soundscapy.survey.context import ContextJoinSettings
from soundscapy.survey.mapping import SurveyMapping, _read_mapping, _write_mapping
from soundscapy.survey.read import (
    ReadOptions,
    _read_options,
    _read_survey,
    _resolve,
    resolve_import_settings,
)
from soundscapy.workspace._io import replacing
from soundscapy.workspace._layout import (
    FOLDERS,
    FROZEN_FOLDERS,
    GITATTRIBUTES,
    MAX_NAME_LENGTH,
    OS_METADATA_FILES,
    PROJECT_FILE,
    SETTINGS_FILE,
    check_name,
    context_file,
    dataset_dir,
    dataset_file,
    existing_name,
    file_name_problem,
    mapping_file,
    raw_file,
)
from soundscapy.workspace._records import (
    PROJECT_FORMAT,
    ContextTableRecord,
    DatasetEntry,
    DatasetRecord,
    Manifest,
    ProjectFile,
)
from soundscapy.workspace._runs import prepare_run, stage_run
from soundscapy.workspace._settings import save_settings
from soundscapy.workspace._store import (
    read_checked,
    read_project,
    read_toml,
    transaction,
    write_manifest,
    write_text,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import PurePosixPath

    from soundscapy.survey.read import Survey

__all__ = ["add_dataset", "add_table", "context_table", "init_project", "open_dataset"]

# A dataset keeps its status as the run "<dataset>-status".
_STATUS_RUN: Final = "{dataset}-status"
# The longest dataset name whose status run's name keeps to the name rule's length.
_MAX_DATASET_NAME: Final = MAX_NAME_LENGTH - len(_STATUS_RUN.format(dataset=""))
_FILE_NAME_HINT: Final = (
    "rename the export to a file name macOS, Linux and Windows all accept, for example "
    "with '-' in place of ':', then add it again"
)
_CHANGED_HINT: Final = "add it again once no other program is writing to it"
# The stored suffix of a context table, by the format its suffix gave it.
_TABLE_SUFFIXES: Final[Mapping[str, Literal[".csv", ".tsv"]]] = {"csv": ".csv", "tsv": ".tsv"}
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
    project: ``datasets/<name>/raw/<file name>``, a byte-for-byte copy of the export;
    ``datasets/<name>/mapping.toml``, the mapping as ``write_mapping()`` writes it, which
    you may edit; ``datasets/<name>/dataset.toml``, the record of the export's name and
    hash, the read options with the format and delimiter resolved, and the number of
    responses; and the run ``<name>-status``, the survey's status as ``save_run`` saves
    it. If anything fails, the project is left as it was.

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
        The survey export, a ``.csv`` or ``.tsv`` file. Data frames are not accepted. The
        project keeps the export under its file name, so the name must be one macOS,
        Linux and Windows all accept: none of ``/``, ``\``, ``:``, ``*``, ``?``, ``"``,
        ``<``, ``>``, ``|`` or a control character, no space or ``.`` at its end, and not
        a Windows device name such as ``nul.csv``.
    mapping : SurveyMapping, str or os.PathLike
        The mapping, or a mapping TOML file.
    read_options : ReadOptions or mapping, optional
        How the export is read; a mapping is validated into ``ReadOptions``. They are
        recorded, and the dataset is read with them every time it is opened.

    Returns
    -------
    Survey
        The survey, as ``open_dataset`` reads it back while its files and the settings stay
        as they are.

    Raises
    ------
    ProjectFormatError
        If ``project`` is not a project, or ``name`` is longer than 57 characters or breaks
        the name rule.
    ProjectEntryExistsError
        If the project holds a dataset of that name.
    RunExistsError
        If the project holds a run named ``<name>-status``, which the status would replace.
    TypeError
        If ``source`` is not a path, or ``mapping`` is neither a mapping nor a path.
    SettingsError
        If ``read_options`` fails validation, or ``settings.toml`` is invalid.
    ScaleViolationError
        If a coded value lies outside its group's scale and ``settings.toml`` sets no
        ``on_scale_violation = "exclude"`` under ``[import]``; the hint names that setting,
        which applies to every dataset in the project.
    DataIntegrityError
        If the export changed between being read and being copied; the message names it
        and both hashes.
    OutputFileLockedError
        If a file in the project cannot be replaced because it is open in another program.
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
    manifest = read_project(root)[1]
    _check_dataset_name(name)
    existing = existing_name(name, manifest.datasets)
    if existing is not None:
        msg = f"the project already holds the dataset {existing!r}"
        if existing != name:
            msg += f", which is the same name as {name!r}"
        hint = "add the export under another name, or open the dataset with open_dataset"
        raise ProjectEntryExistsError(msg, hint=hint)
    status = check_name(_STATUS_RUN.format(dataset=name), what="run")
    taken = existing_name(status, manifest.runs)
    if taken is not None:
        msg = f"the project already holds the run {taken!r}, where the dataset {name!r} "
        msg += "would keep its status"
        raise RunExistsError(msg, hint="add the export under another dataset name")
    if not isinstance(source, str | os.PathLike):
        msg = "add_dataset copies a survey from a file path (str or os.PathLike); in-memory "
        msg += f"data frames are not supported, got {type(source).__name__}"
        raise TypeError(msg)
    _check_export_name(Path(source))
    context = _project_context(root)
    resolved = _mapping(mapping, context.instruments)
    survey = _read(Path(source), resolved, _read_options(read_options), context)
    data = Path(source).read_bytes()
    actual = _unchanged(Path(source), data, survey.source.hash, what="export")
    status_kind, status_frame = prepare_run(survey)
    record = DatasetRecord(
        source=survey.source.name,
        raw_hash=actual,
        read_options=survey.source.read_options,
        n_rows=survey.n(),
        context={},
    )
    datasets = {**manifest.datasets, name: DatasetEntry(raw_hash=actual, context={})}
    runs = dict(manifest.runs)
    with transaction(root) as txn:
        folder = txn.stage_folder(dataset_dir(name))

        def staged(relpath: PurePosixPath) -> Path:
            return folder / relpath.relative_to(dataset_dir(name))

        raw = staged(raw_file(name, record.source))
        raw.parent.mkdir()
        raw.write_bytes(data)
        _write_mapping(resolved, staged(mapping_file(name)), instruments=context.instruments)
        write_text(staged(dataset_file(name)), to_toml(record))
        runs[status] = stage_run(txn, status, survey, status_kind, status_frame)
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
        If ``project`` is not a project, or the dataset's ``dataset.toml`` is not a valid
        record.
    DataReferenceError
        If the project holds no dataset of that name; the message lists the datasets.
    DataIntegrityError
        If the raw file's bytes changed since the dataset was added; the message names the
        file and both hashes.
    SettingsError
        If ``settings.toml`` is invalid.
    ScaleViolationError
        If a coded value lies outside its group's scale and ``settings.toml`` sets no
        ``on_scale_violation = "exclude"`` under ``[import]``; the hint names that setting,
        which applies to every dataset in the project.
    MappingError, CodingError, DuplicateResponseIdError, MissingResponseIdError
        As ``read_survey()`` raises them, for instance after an edit to ``mapping.toml``.

    References
    ----------
    Spec 6.18: ``open_dataset`` re-reads the raw file, checking its hash, and re-applies the
    mapping; spec 6.3.4: the project's ``settings.toml`` ranks just above the profile.
    """
    root = Path(project)
    manifest = read_project(root)[1]
    dataset = _dataset(root, manifest, name)
    record = _record(root, dataset)
    raw = root / raw_file(dataset, record.source)
    read_checked(raw, record.raw_hash, what="raw file")
    context = _project_context(root)
    mapping = _read_mapping(root / mapping_file(dataset), instruments=context.instruments)
    return _read(raw, mapping, record.read_options, context)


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
    project is left as it was. ``context_table`` returns the stored file for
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
        If ``project`` is not a project, or the dataset's ``dataset.toml`` is not a valid
        record.
    SettingsError
        If ``level`` is neither ``"location"`` nor ``"session"``.
    DataReferenceError
        If the project holds no dataset of that name; the message lists the datasets.
    ProjectEntryExistsError
        If the dataset holds a table for ``level`` and ``overwrite`` is false.
    MappingError
        If the dataset's mapping names no column for ``level``, or the table has no such
        column; the message names the role or the column. Also if ``mapping.toml`` is
        invalid.
    FileFormatError
        If the file's suffix is neither ``.csv`` nor ``.tsv`` (``.txt`` and ``.xlsx``
        included), or the file is malformed.
    EncodingError
        If the file is not UTF-8 text; the hint says to re-save it as UTF-8.
    DataIntegrityError
        If the file changed between its key column being checked and its being copied; the
        message names it and both hashes.
    OutputFileLockedError
        If a file in the project cannot be replaced because it is open in another program.

    References
    ----------
    Spec 6.5.1: ``add_table`` copies the file byte for byte to
    ``datasets/<name>/context/<level>.<suffix>``, records its hash in ``dataset.toml`` and
    the manifest, and validates the key column against the dataset's mapping.
    """
    root = Path(project)
    manifest = read_project(root)[1]
    role = validate(ContextJoinSettings, {"level": level}, context="invalid add_table").level
    stored = _dataset(root, manifest, dataset)
    record = _record(root, stored)
    old = record.context.get(role)
    if old is not None and not overwrite:
        msg = f"the dataset {stored!r} already holds a {role!r} table"
        raise ProjectEntryExistsError(msg, hint="pass overwrite=True to replace it")
    mapping_path = root / mapping_file(stored)
    mapping = _read_mapping(mapping_path, instruments=_project_instruments(root))
    key = getattr(mapping.ids, role)
    if not key:
        msg = f"cannot add a {role} table to the dataset {stored!r}: its mapping names no "
        msg += f"{role} id column"
        hint = f"map the {role} column under [ids] in {os.fspath(mapping_path)!r}"
        raise MappingError(msg, hint=hint)
    source = Path(path)
    header, suffix, checked = _table_header(source)
    if key not in header:
        msg = f"the {role} table {os.fspath(source)!r} has no column {key!r}, the {role} id "
        msg += f"column of the dataset's mapping; its columns: {header}"
        raise MappingError(msg, hint=f"name the table's {role} column {key!r}")
    data = source.read_bytes()
    table = ContextTableRecord(
        suffix=suffix, hash=_unchanged(source, data, checked, what=f"{role} table")
    )
    entry = manifest.datasets[stored]
    listed = DatasetEntry(raw_hash=entry.raw_hash, context={**entry.context, role: table.hash})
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
        If ``project`` is not a project, or the dataset's ``dataset.toml`` is not a valid
        record.
    DataReferenceError
        If the project holds no dataset of that name, or the dataset no table for
        ``level``; the message lists the datasets, or the dataset's tables.
    DataIntegrityError
        If the file's bytes changed since it was added; the message names the file and both
        hashes.

    References
    ----------
    Spec 6.5.1: a dataset may carry location and session tables, joined only on request.
    """
    root = Path(project)
    manifest = read_project(root)[1]
    stored = _dataset(root, manifest, dataset)
    record = _record(root, stored)
    table = record.context.get(level)
    if table is None:
        msg = f"the dataset {stored!r} has no {level!r} table; its tables: "
        msg += f"{sorted(record.context)}"
        raise DataReferenceError(msg, hint="add one with add_table")
    path = root / context_file(stored, level, table.suffix)
    read_checked(path, table.hash, what=f"{level} table")
    return path


def _check_dataset_name(name: str) -> None:
    """Refuse a dataset name that breaks the name rule, or leaves its status run none."""
    # Checked first, so that a long name is refused as a dataset name, not as a run name
    # the user never chose.
    if len(name) > _MAX_DATASET_NAME:
        status_run = _STATUS_RUN.format(dataset="<name>")
        msg = f"dataset name {name!r} is not allowed: it has {len(name)} characters, and a "
        msg += f"dataset name has at most {_MAX_DATASET_NAME}, so that its status run, "
        msg += f"{status_run!r}, keeps to the {MAX_NAME_LENGTH} characters of every name"
        hint = f"choose a dataset name of at most {_MAX_DATASET_NAME} characters"
        raise ProjectFormatError(msg, hint=hint)
    check_name(name, what="dataset")


def _check_export_name(source: Path) -> None:
    """Refuse an export whose file name, which its raw copy keeps, Windows cannot hold."""
    problem = file_name_problem(source.name)
    if problem is not None:
        msg = f"the export {os.fspath(source)!r} cannot be added: the project keeps it under "
        msg += f"its file name, and {source.name!r} is not allowed: {problem}"
        raise FileFormatError(msg, hint=_FILE_NAME_HINT)


def _project_context(root: Path) -> ProjectContext:
    """Return what a survey read in the project carries: its settings file and instruments."""
    return ProjectContext(
        settings=read_settings_file(root / SETTINGS_FILE), instruments=_project_instruments(root)
    )


def _project_instruments(root: Path) -> Instruments:  # noqa: ARG001  # read once files register
    """Return the circumplexes and angle sets registered in the project."""
    # A project cannot register a circumplex or an angle set yet, so none is held here.
    return Instruments()


def _unchanged(source: Path, data: bytes, checked: str, *, what: str) -> str:
    """Return the hash of the bytes copied from ``source``, if it is the hash it was read with.

    A file that changed between being checked and being copied would put bytes nobody
    checked into the project, pinned by their hash.
    """
    actual = hash_bytes(data)
    if actual != checked:
        msg = f"the {what} {os.fspath(source)!r} changed while it was being added: it has "
        msg += f"hash {actual}, but was read with hash {checked}"
        raise DataIntegrityError(msg, hint=_CHANGED_HINT)
    return actual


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
    stored = existing_name(name, manifest.datasets)
    if stored is None:
        msg = f"the project {os.fspath(root)!r} has no dataset {name!r}; its datasets: "
        msg += f"{sorted(manifest.datasets)}"
        raise DataReferenceError(msg, hint="add the export with add_dataset")
    return stored


def _record(root: Path, dataset: str) -> DatasetRecord:
    """Read a listed dataset's record, ``dataset.toml``."""
    path = root / dataset_file(dataset)
    return read_toml(path, DatasetRecord, what=f"dataset record {os.fspath(path)!r}")


def _table_header(source: Path) -> tuple[list[str], Literal[".csv", ".tsv"], str]:
    """Return a context table's header, the suffix it is stored with and the hash it was read at.

    The file is read as ``join_context()`` reads one: UTF-8, its delimiter told by its suffix.
    Its hash is taken before the read, so a change during the read shows in the copy's hash.
    """
    try:
        options = _resolve(ReadOptions(), source)
    except FileFormatError as err:
        raise FileFormatError(str(err), hint=_TABLE_SUFFIX_HINT) from err
    checked = hash_file(source)
    try:
        table = read_text_table(source, encoding=options.encoding, delimiter=options.delimiter)
    except EncodingError as err:
        raise EncodingError(str(err), hint=_UTF8_HINT) from err
    header = [str(column) for column in table.frame.columns]
    return header, _TABLE_SUFFIXES[options.format], checked
