---
title: M1 Slice S4 (Workspace) - Plan
type: feat
date: 2026-11-28
artifact_contract: ce-unified-plan/v1
product_contract_source: ce-plan-bootstrap
execution: code
---

# M1 Slice S4 (Workspace) - Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan unit by unit. Read each spec section a unit cites before starting it. Steps inside a unit use checkbox (`- [ ]`) syntax for tracking.

**Spec:** `design/specs/2026-10-31-phase0-m1-design.md` (draft 0.6), §9 row "S4 Workspace", with §6.3.4, §6.3.6, §6.3.10, §6.5.1, §6.10, §6.16, §6.18, §6.19, §6.21 and §12. Also `design/plans/2026-11-28-m1-s3-angle-sets-profiles.md` (its Implementation constraints still hold; its Appendix "Notes for later slices" S4 items are all placed below), `design/PRD.md` 1.0 (FR-1.4, FR-9.1, FR-14.2, FR-14.4) and `design/greenfield_architecture_plan.md` §4.11.

**Branch and PR (owner instruction, 2026-11-28).** The build happens on `m1-s4-workspace`, created from the S3 tip (`aca753a`, PR #175, itself stacked on #174 and #173). Every unit commits there. After U1's commit the controller pushes the branch and opens a **draft** PR with base `m1-s3-angle-sets-profiles`, so ci.yml runs the full matrix on every later push; the PR is retargeted to `soundscapy-rewrite` once #175 merges. Implementers commit and never push; the controller pushes after each unit. U14 makes the branch ready, and the controller marks the PR ready after the AGENTS.md review sequence.

---

## Goal Capsule

- **Objective:** A user keeps a survey, its mapping, their settings and their results together in one project folder, closes it, reopens it on another day or machine and reads back exactly the numbers they saved; a changed raw export or registered instrument is caught, not silently used; any result goes to CSV, Excel or parquet in one call; and site-level tables join onto responses without changing the row count.
- **Means:** a plain directory owned by `workspace` with the manifest as its single commit point (KTD5), parquet plus an authoritative JSON sidecar per run (KTD8), instruments and angle sets passed down as data rather than looked up globally (KTD2, KTD3), and the project's `settings.toml` as rank 3 of the one precedence rule (KTD4).
- **Authority:** the spec sections above win on product behaviour; this plan's Key Decisions and labelled KTDs are the owner's and are not re-opened by implementers; the KTDs win on mechanism within the spec; where this plan amends the spec, the amendment lands in U13.
- **Execution profile:** one PR, fourteen units in dependency order, each unit one commit; test-first for every behaviour; the controller pushes and the owner reviews.
- **Stop conditions:** a saved run cannot be rebuilt equal on the CI `lowest` floors (U8, report with the failing dtype rather than loosening the comparison); threading the instrument source through mapping validation needs hidden state (U5, report, do not add a global); a settled decision proves unworkable (report, do not substitute).
- **Finish and ship:** U14, the AGENTS.md review sequence, then the controller's push and ready-for-review.

---

## Product Contract

### Summary

S4 adds the project directory of spec §6.18: create a project, add a dataset by copying its raw export and mapping, register angle sets and instruments, run `project` under the project's settings, save and read runs, export any result, and join location or session tables. Every write is staged and committed through the manifest. A reopened run rebuilds an equal `Coordinates`; tampered raw data raises `DataIntegrityError`.

### Problem Frame

After S3 every result lives only in memory. A course participant cannot close a notebook and come back to the same numbers, a consultant cannot hand a colleague a folder that reproduces their figures, and nothing stops a raw export from being edited after the analysis ran. PRD FR-14.4 makes a minimal project directory a Must at M1, FR-14.2 and FR-9.1 require every table to be readable without soundscapy and exportable to CSV and Excel, and FR-1.4 requires location and session tables to join onto responses. The GUI planned after M1 depends on this folder as its contract (architecture §4.11).

### Key Decisions

- **One draft PR stacked on #175** (session-settled: user-directed — chosen over waiting for the S2 and S3 PRs to merge: the slice builds on S3's code now). Governs R30.
- **`register_angle_set` is S4's, with `register_circumplex` beside it** (session-settled: user-approved — chosen over a lookup-only `circumplexes/` folder filled by hand: registration validates and hash-pins the file, and the indoor test instrument can then go through a real project). Governs R18, R19, R20, R27.
- **`add_dataset` requires a mapping** (session-settled: user-approved — chosen over the spec's suggestion-or-draft default: `suggest_mapping` left M1, spec §12). Governs R7.
- **pyarrow and openpyxl join the runtime dependencies in S4** (session-settled: user-approved — chosen over deferring Excel export to S7: §6.16 is S4's). Governs R1.
- **`run` drives only the operations that exist** (session-settled: user-approved — chosen over a generic dispatcher for operations not yet built: S5 and S6 add theirs). Governs R21.
- **`add_dataset` and `open_dataset` read under the project's `settings.toml`** (session-settled: user-directed — chosen over applying it inside `run` only, as §6.3.4 reads: a survey's recorded profile outranks `extends`, so an `extends` edit would otherwise be ignored on re-run). Governs R6, R8, R9.
- **A `Survey` carries the `Circumplex` it was read under** (session-settled: user-directed — chosen over registered instruments working only through `run`: `sspy.project(open_dataset(p, name))` must work in a notebook). Governs R17.
- **A survey opened from a project carries that project's settings and angle sets** (session-settled: user-directed — chosen over applying `settings.toml`'s `[projection]` and the registered sets through `run` only: `sspy.project(open_dataset(p, d))` must give the same numbers as `run(p, "project", d)`, never silently different ones). Governs R17, R21.
- **A registered label may not be a shipped label** (session-settled: user-directed — chosen over shadowing as `angle_sets=` does: a persistent silent shadow of a published set is worse than a refusal). Governs R18.
- **`export` and `export_run` refuse an existing target unless `overwrite=True`** (session-settled: user-directed — chosen over replacing silently: a parquet export also writes `<stem>.json`, which can belong to the user). Governs R3.

### Requirements

**Dependencies and frames (§6.19, §6.3.8)**

- R1. `pyarrow>=16` and `openpyxl>=3.1.3` are runtime dependencies. Both floors rise from §6.19's: pandas 3.1 refuses parquet with pyarrow below 16, and openpyxl 3.1.0 to 3.1.2 warn on Python 3.12 and later. soundscapy imports both only inside the functions that write parquet or xlsx, so `import soundscapy` and `project` still work with pyarrow absent.

**Tables and export (§6.16)**

- R2. `Table` (frozen dataclass: `frame`, `name`, `settings`, `provenance`, `notes`, `extra`) lives in `soundscapy/tables.py` and is a top-level name.
- R3. `export(result, path, *, overwrite=False)` writes a `Table`, `Coordinates` (its `to_frame`) or `Survey` (its status frame: `ssp_response_id` and the status columns) by suffix: `.csv` UTF-8 with BOM and `\n` line ends; `.xlsx` with sheets `data`, one per `extra` table, `settings` (dotted key, value) and `provenance` (dotted key, JSON value); `.parquet` plus `<stem>.json` holding the sidecar of KTD8. An existing target (or its `<stem>.json`) raises `OutputFileExistsError` unless `overwrite=True`; a target open elsewhere raises `OutputFileLockedError`; any other suffix raises `FileFormatError`.
- R4. Excel text cells are always stored as text, so a value starting with `=` never becomes a formula; a missing value is an empty cell; a character Excel cannot store, a non-finite float other than NaN, or a sheet name over Excel's limit raises `FileFormatError` naming the cell or sheet.

**Project directory (§6.18)**

- R5. `init_project(path)` creates the §6.18 layout plus `circumplexes/` and a `.gitattributes` that keeps git from rewriting raw and registered files: `soundscapy-project.toml` (`format = 1`, `created_utc`, `soundscapy_version`), `settings.toml` (`extends = "sal-2026@1"`, no overrides) and an empty `manifest.json`; it returns the path. An existing non-empty directory raises `ProjectFormatError`; every other function given a folder without a valid project file, or one of another `format`, raises `ProjectFormatError`.
- R6. Every workspace function that reads a survey or runs an operation reads the current `settings.toml` and applies it at rank 3 of §6.3.4, with its `extends` as base-profile step 3 (below an explicit `profile=`, a `settings=` file's `extends` and the input's recorded profile).
- R7. `add_dataset(project, name, source, mapping, *, read_options=_UNSET)` takes a source path and a mapping (path or `SurveyMapping`), reads the survey under `settings.toml`, then writes `datasets/<name>/raw/<file name>` byte for byte, `mapping.toml`, `dataset.toml` (source name, raw hash, resolved read options, `n_rows`, context entries) and the `<name>-status` run, and returns the `Survey`. It takes no settings keywords, so a `ScaleViolationError` from `add_dataset` or `open_dataset` carries a hint naming `settings.toml`'s `[import] on_scale_violation` (which applies to every dataset in the project) instead of the `read_survey` keyword. A name already present raises `ProjectEntryExistsError`; a source that is not a path raises `TypeError`.
- R8. `open_dataset(project, name)` checks the raw file's hash against `dataset.toml` (`DataIntegrityError` naming both hashes), reads `mapping.toml` as it now stands, and re-reads the raw file under the recorded read options and the current `settings.toml`; an unknown name raises `DataReferenceError` listing the datasets.
- R9. `settings.toml` and `mapping.toml` are the user's editable inputs: edits take effect on the next open or run and are recorded through each result's `profile`, `overrides` and `mapping_hash`. Raw files, context tables, registered files and saved runs are frozen and hash-checked on use.
- R10. A failed or interrupted call leaves the project as it was: every mutation is staged inside the project and committed by replacing `manifest.json` last; a folder the manifest does not list is ignored by every reader and replaced by the next write of that name.
- R11. Dataset, run and context-level names, and the `name` and `version` of registered files, match one grammar (KTD7) checked before any write; two names equal after case-folding are the same name.

**Runs (§6.18, §6.10)**

- R12. `save_run(project, name, result, *, overwrite=False)` saves a `Table`, `Coordinates` or `Survey` as `runs/<name>/<table>.parquet`, `<table>.json` and `<table>.csv`; an existing run raises `RunExistsError` unless `overwrite=True`, and an overwrite whose old files are locked leaves the old run intact and raises `OutputFileLockedError`.
- R13. `read_run(project, name)` returns a `Table` whose frame, settings (validated into the operation's model), provenance and notes equal what was saved; a frame whose hash differs from the sidecar's raises `DataIntegrityError`; an unknown run raises `DataReferenceError` listing the runs.
- R14. `read_coordinates(project, name)` rebuilds a `Coordinates` equal to the saved one: `xy` equal with NaNs in place, the same label keys in order with equal values and dtype kinds, and equal circumplex, origin, settings (validated into `ProjectionSettings`) and provenance; a run of another kind raises `ProjectFormatError` naming its kind. It needs no registered file, so it still works after a registered instrument changes.
- R15. Inside `run`, `OriginSegment.dataset` is the project dataset name; outside a project it stays the file name or `"frame"` (§6.10).
- R16. `export_run(project, run, path, *, overwrite=False)` reads the run (hash-checked) and exports it as R3 does.

**Instruments and angle sets**

- R17. A `Survey` carries `circumplex`, the instrument it was read under, and `project` uses it with no lookup. A survey from `add_dataset` or `open_dataset` also carries its project context: the `settings.toml` read at that moment and the project's registered angle sets. The public `project` applies that context exactly as `run` does (rank 3, and a lookup source below `angle_sets=`), so `sspy.project(open_dataset(p, d))` gives coordinates equal to `run(p, "project", d)`. A survey read outside a project carries no context.
- R18. `register_angle_set(project, path)` and `register_circumplex(project, path)` validate the file (`read_angle_set`, a new `read_circumplex`), copy it byte for byte to `angle_sets/<name>/<version>.toml` or `circumplexes/<name>/<version>.toml`, and record its hash in the manifest. A name that any shipped angle set or circumplex uses, in any version, or a registered label with different bytes, raises `ProjectEntryExistsError` naming the label (and both hashes); identical bytes are a no-op.
- R19. Inside the workspace, circumplexes resolve from the project's registered files, then the shipped registry; angle sets from `angle_sets=`, then the project's registered sets, then the shipped registry. A registered file is hash-checked only when a lookup resolves to it: bytes that no longer match the manifest raise `DataIntegrityError` naming the file's project path, both hashes and the remedy (restore the registered bytes, or register the edited file under a new version). A registered label that the installed soundscapy also ships (a later release added it) raises `ProjectEntryExistsError` at lookup. Provenance records a registered file as `{kind, name, version, hash}` with its file hash.
- R20. `circumplex()` and `angle_set()` still see only shipped data: registering never changes what they return.

**`run` (§6.18, §6.3.4)**

- R21. `run(project, operation, dataset, *, name=_UNSET, overwrite=False, ...)` supports the operation `"project"`: it re-opens the dataset (R8), resolves the projection settings with `settings.toml` at rank 3 and the project's angle sets as a lookup source (R19), calls the projection, saves the result under `name` (default `<dataset>-<operation>`) and returns it. Its other keywords are `project`'s. An unknown operation raises `DataReferenceError` listing the operations.
- R22. Re-running uses the current raw file, mapping and `settings.toml`; an existing run's sidecar is never read as an input.

**Context tables (§6.5.1)**

- R23. `join_context(data, table, level)` follows §6.5.1's table exactly (inputs, `Table` output in `data`'s row order, `MappingError`, `DuplicateResponseIdError`, nulls and notes for unmatched keys, `ColumnCollisionError`, one log line), with `ContextJoinSettings(level)` as the result's settings and the table's hash under `provenance["input_hashes"]["table"]`; it is a top-level name.
- R24. `add_table(project, dataset, level, path, *, overwrite=False)` copies a UTF-8 `.csv` or `.tsv` file (the suffixes and delimiters §6.5's reader uses) byte for byte to `datasets/<name>/context/<level>.<suffix>`, records its hash in `dataset.toml` and the manifest, and checks its key column against the mapping; another suffix (`.txt` and `.xlsx` included) raises `FileFormatError`, and a file that is not UTF-8 raises an error whose hint says to re-save it as UTF-8; a level already present raises `ProjectEntryExistsError` unless `overwrite=True`, which removes the old file.
- R25. `context_table(project, dataset, level)` returns the stored table's path after checking its hash, so `join_context(open_dataset(p, d), context_table(p, d, "location"), "location")` joins the project's own table.
- R26. `attach(frame, result)` also accepts a per-response `Table` (§6.16): each column except `response_id` and the status columns is added with the `ssp_` prefix, aligned by the table's `provenance["response_id_source"]`.

**Process**

- R27. The S3 test-only indoor registry override is replaced by project registration in every test that can use a project; the tests that existed only to check the override go.
- R28. `survey/read.py` loses the age and flag readers and the scale-violation message builder to private modules, with no behaviour change.
- R29. The top-level `__all__` gains `Table`, `export` and `join_context` (31 names).
- R30. The slice lands as one PR per the branch instruction above, with `task check` green on every unit, the AGENTS.md review sequence run on the final change, and ci.yml green on all three operating systems.

### Success Criteria

- The §9 S4 done-when holds: init, add, project, save, then reopening and reading the run gives identical coordinates; re-running uses current settings and never the old sidecar; tampered raw raises; each sidecar validates back into its settings model; a location table joins without changing the row count.
- Also proven: a failed `add_dataset` leaves the project unchanged; an `extends` edit changes the re-run's recorded profile; a changed registered circumplex raises on `open_dataset` while `read_coordinates` still rebuilds the saved run.
- `tests/science/test_s4_done.py` is the one command that shows the slice is done.

### Scope Boundaries

- Not built, by the spec's slicing: `save_figure`, `read_density`, `read_contours` and per-group parquet (S5); xlsx and other input formats for surveys and context tables (S7); the CLI and its `--xlsx` copy (M3).
- Considered and not built: a lock against two processes writing one project (M1 assumes one writer; the docs say so; revisit for the M3 CLI and the GUI); a `Project` object holding state (functions take the path each call, so no hidden state); equality methods on `Survey` and `Coordinates` (a test helper compares them; `eq=False` stays, since array fields make `==` ambiguous); recording a registered set's full content in provenance as `angle_sets=` does (§6.3.6 records shipped and registered data by `{kind, name, version, hash}`, and only an object passed through `angle_sets=` gets `content`; an exported result therefore names its registered set by hash, and the project folder holds the file).

#### Deferred to Follow-Up Work

- S5: figures and their sidecars (`save_figure`, `<figure>.json` with the source run's sidecar hash); per-run file lists for multi-file runs and removing stale group files on overwrite; `run` operations that take a saved run as input, and whether downstream runs are marked stale.
- S6: `run` gains the statistics operations; `attach` on `who5` tables uses R26.
- S7: xlsx context tables and surveys; openpyxl's read path; read options (encoding, delimiter, sniffing) for context tables in `add_table` and `join_context`, as `read_survey` gains them.
- M2: pooled origin segments in sidecars (the sidecar already stores `origin` as a list).

### Sources

- Repo research dossier (2026-11-28, at `aca753a`): `SurveyMapping._normalise` calls `circumplex()` during validation (`src/soundscapy/survey/mapping.py:351-373`); `write_mapping` (`mapping.py:657`), `_read_survey` (`src/soundscapy/survey/read.py:546-551`) and `project` (`src/soundscapy/projection/project.py:472`) each look the circumplex up again; `resolve_settings` layers at `src/soundscapy/profiles.py:396-470`; `circumplex()`/`angle_set()` are `functools.cache`d (`src/soundscapy/instrument/circumplex.py:277-309`, `instrument/angles.py:246-281`); every §6.3.10 error S4 needs exists except the two KTD11 adds (`src/soundscapy/errors.py`); `tests/licences.toml` already lists pyarrow and openpyxl.
- Framework research (2026-11-28, run at pandas 2.2.1 + pyarrow 15 and pandas 3.1.1 + pyarrow 26 under `-W error`): float64, `Int64`, `boolean` and categorical round-trip through parquet; pandas `StringDtype` storage, object-of-str columns and datetimes do not on pandas 3; parquet embeds `created_by`, so bytes differ across library versions; openpyxl 3.1.0–3.1.2 call `datetime.utcnow()`; a file open in Excel fails writes only on Windows.

---

## Planning Contract

### Key Technical Decisions

- KTD1. **Module layout.** `soundscapy/tables.py` (bottom layer, already in the import-linter string) holds `Table`. `survey/context.py` holds `join_context` and `ContextJoinSettings`. `instrument/lookup.py` holds the instrument source of KTD2 and `read_circumplex`. In `workspace/`: `_layout.py` alone knows file and folder names (§6.18) and the name grammar; `_store.py` stages, commits and hash-checks; `_records.py` holds `ProjectFile`, `DatasetRecord`, `Manifest` and `RunSidecar`; `_project.py` holds `init_project`, `add_dataset`, `open_dataset`, `register_*`, `add_table` and `context_table`; `_runs.py` holds `save_run`, `read_run`, `read_coordinates`, `export_run` and `run`; `_io.py` keeps `attach` and gains `export`. Parquet reading and writing live in `_frames`, the only module that imports pandas. The split follows the import contracts: `join_context` must sit below `workspace` because `attach` and `correlate` use its `Table`, and `_layout` is the single owner of names that spec §6.18 requires.
- KTD2. **Instruments travel as data.** A frozen `Instruments` value (registered `Circumplex` and `AngleSet` objects by label, each with its file hash) is built by the workspace from the manifest and passed down explicitly: to mapping validation through pydantic's validation context, to the private `read_mapping`/`write_mapping` variants the workspace calls, to `_read_survey` and to the private projection body. Lookup goes registered first, then the shipped cached loaders, which are never given project files (R20). No module-level registry or context variable is added (AGENTS.md: no hidden global state). (session-settled: user-approved — chosen over a lookup-only folder: see Key Decisions.) Covers R17, R19, R20.
- KTD3. **`Survey.circumplex` and `Survey.project_context`.** `_read_survey` stores the resolved `Circumplex` on the survey, `select` keeps it, and `project` reads `survey.circumplex` instead of looking up `mapping.instrument`. The survey's `data_refs` record the circumplex with its shipped pin or registered file hash. The workspace also sets `project_context`, a frozen value holding the `settings.toml` pair and the project's `Instruments`, or `None` outside a project. `project` passes it to the same private body `run` uses, so the two paths cannot drift. (session-settled: user-directed, twice — chosen over registered instruments only through `run`, and over applying the project's `[projection]` and angle sets through `run` only.) Covers R17, R21.
- KTD4. **Rank 3 is a layer below the `settings=` file and a base step below the inherited profile.** `resolve_settings` gains an optional project argument, the `(extends, sections)` pair `read_settings_file` already returns. Its section becomes the lowest user layer, directly above the profile section and below the rank-2 file section (§6.3.4 ranks a `settings=` model, mapping and file together at rank 2, so the S3 appendix's "between the file and `settings=`" was wrong). Its `extends` is base step 3, so the order is `profile=` > `settings=` file `extends` > inherited > project `extends` > `sal-2026`, and the project's `extends` never sets `profile_inherited`. `read_survey` already splits into `resolve_import_settings` plus `_read_survey`; `project` gets the same split. The project layer reaches the projection through `survey.project_context` (KTD3), so neither `read_survey` nor `project` gains a public keyword. Covers R6, R17, R21.
- KTD5. **The manifest is the commit point.** Every mutating function validates everything in memory first, writes its files into `<project>/.staging/<random>/`, moves them into place with `os.replace`, and rewrites `manifest.json` last, also by temp file plus `os.replace`. An overwrite moves the old folder into staging before the new one goes in, and deletes it only after the manifest commits. Readers trust only what the manifest lists. One process writes at a time. Covers R10, R12.
- KTD6. **Frozen and editable files.** Frozen, hash-checked on use with `DataIntegrityError` naming both hashes (the `_data.read_bytes` message shape): raw files, context tables, registered files (h1 of the bytes, recorded in `dataset.toml` and the manifest) and run frames (h1 `frame_hash`, recorded in the sidecar and the manifest). Editable and unchecked: `settings.toml`, `mapping.toml`. `dataset.toml` is written only by the workspace and validated on read (`ProjectFormatError` if malformed). Covers R8, R9, R13, R19.
- KTD7. **Name grammar.** `^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`, not ending in `.`, not a Windows reserved device name, compared after `casefold()` for uniqueness; a violating name raises `ProjectFormatError` before any write. Registered files' `name` and `version` are checked by the same rule. Names become folder names on three operating systems, so the rule is the intersection of what macOS, Linux and Windows accept, and case-folding stops `ISD` and `isd` from sharing one folder on case-insensitive file systems. It admits every shipped label (`iso-12913-outdoor`, `satp`, `1.5`). Covers R11.
- KTD8. **Run files and the sidecar.** `<table>` is the result kind: `coordinates`, `table` or `status`. The JSON sidecar is a `RunSidecar` model: `format`, `kind`, `operation`, `name`, the settings (`dump_json`), the provenance, the notes, the column list with each column's kind in soundscapy's own vocabulary (`float64`, `Int64`, `boolean`, `text`, `category` with its categories and order, `datetime64` with unit and zone), never `str(dtype)`, which differs between pandas 2.2 and 3, the frame hash, and for `coordinates` also the circumplex, the origin list, the label column names and the axis column names. Run metadata stays out of `provenance`. A table of operation to settings model (`read_survey` → `ImportSettings`, `project` → `ProjectionSettings`, `join_context` → `ContextJoinSettings`) validates the settings back, as `workspace/_settings.py`'s `_SECTION_MODELS` does for sections. The same sidecar is written by `export(..., "x.parquet")`. Covers R3, R12, R13, R14.
- KTD9. **Restore column kinds, then compare.** Parquet does not round-trip text and datetime dtypes on pandas 3, so `_frames` restores each column from the sidecar's kind in the reader's own pandas: `text` becomes that pandas' default text dtype with nulls kept as nulls (re-applying pandas 3's `str` on pandas 2.2 would turn a null into the text `"None"`), and `read_coordinates` converts text labels to object arrays of `str` explicitly. The frame hash is checked after the restore, so a project saved on pandas 3 reopens on a pandas 2.2 course laptop. Equality in tests is a helper in `tests/_helpers.py` (`assert_coordinates_equal`, `assert_table_equal`), never a dtype-blind comparison. Covers R13, R14.
- KTD10. **`run` re-opens, never reuses.** `run` calls `open_dataset` every time and passes the survey to the private projection body with the project layer and the instruments; the old run's sidecar is never read. Its forwarded keywords use ty's documented pattern for forwarded `**kwargs`. (session-settled: user-approved — chosen over a generic dispatcher.) Covers R21, R22.
- KTD11. **Two new errors.** `ProjectEntryExistsError(FileExistsError)` for a dataset name, a context level or a registered label already present; `OutputFileExistsError(FileExistsError)` for an export target. `RunExistsError` stays for runs. Both join `errors.py`, its table test and §6.3.10. Covers R3, R7, R18, R24.
- KTD12. **Writes and locks.** Every file the workspace or `export` writes goes to a temp file in the target's folder and is moved in with `os.replace`; a `PermissionError` from the write or the replace becomes `OutputFileLockedError` naming the path and suggesting closing it in Excel. CSV uses `encoding="utf-8-sig"` and `lineterminator="\n"`; TOML and JSON are written with `newline="\n"` (which `save_settings` gains, since it now writes CRLF on Windows). Tests simulate a lock by monkeypatching, since only Windows refuses the write. Covers R3, R12.
- KTD13. **Excel through openpyxl directly.** No `pandas.to_excel`. Cells are written with an explicit type, text as text; `pd.NA` and NaN become `None`; the `settings` and `provenance` sheets flatten to dotted keys. Covers R3, R4.
- KTD14. **The indoor instrument goes through a project.** A session-scoped conftest fixture builds one temporary project with `tests/fixtures/indoor/circumplex.toml` registered and the indoor dataset added, and returns its `Survey` and `Coordinates`, for S5 and S6 to reuse too. The registry-override fixture and its two self-tests go; `test_without_the_fixture_only_the_shipped_instrument_resolves` stays as R20's test. Covers R27.
- KTD15. **The `read.py` extraction.** `_age`, `_flag` and `_scale_violation_message` move to `survey/_quality_inputs.py`. `stripped_text`, `join_id_parts`, `check_unique` and `workspace/_io.py`'s `_id_text` move to `survey/_ids.py`, so `join_context` can use `_id_text` without importing `workspace`. Callers and the one test import are updated; no assertion changes. Covers R28.
- KTD16. **Floors and lazy imports.** `pyarrow` and `openpyxl` join ruff's `banned-module-level-imports` (the documented option already used for matplotlib and seaborn), and `soundscapy._frames -> pyarrow` joins the import-linter ignore list. `tests/test_package.py`'s run with `sys.modules["pyarrow"] = None` stays green. Covers R1.

### High-Level Technical Design

Where settings come from inside a project (R6, KTD4):

```mermaid
flowchart TB
  P{profile= given?} -->|yes| B1[base = profile=]
  P -->|no| F{settings= file with extends?}
  F -->|yes| B2[base = file extends]
  F -->|no| I{input records a profile?}
  I -->|yes| B3[base = inherited]
  I -->|no| T{inside a project?}
  T -->|yes| B4[base = settings.toml extends]
  T -->|no| B5[base = sal-2026]
  B1 & B2 & B3 & B4 & B5 --> L["layers, lowest first: profile section, settings.toml section, settings= (file, model or mapping), keywords"]
  L --> V[one validate, lock check, overrides]
```

The write path every mutating function shares (R10, KTD5):

```mermaid
sequenceDiagram
  participant U as caller
  participant W as workspace function
  participant S as .staging/<random>
  participant D as project folder
  participant M as manifest.json
  U->>W: add_dataset / save_run / register_* / add_table
  W->>W: validate names, read and check everything in memory
  W->>S: write new files (temp + replace)
  W->>D: os.replace staged files into place (old folder to staging first on overwrite)
  W->>M: write manifest via temp + os.replace (the commit)
  W->>S: delete staging
  Note over W,M: any error before the manifest write leaves the manifest unchanged, so readers never see the half-written entry
```

What `run(project, "project", dataset)` does (R21, KTD10):

```mermaid
flowchart LR
  A[read project file, manifest, settings.toml] --> B[build Instruments from registered files, hash-checked]
  B --> C[open_dataset: raw hash check, mapping.toml, import settings at rank 3]
  C --> D[resolve projection settings at rank 3]
  D --> E[private projection body: angle sets passed > registered > shipped; dataset name in origin]
  E --> F[save_run under name, overwrite rule]
  F --> G[return Coordinates]
```

File status in a project (R9, KTD6):

| File | Written by | User may edit | Checked on use |
|---|---|---|---|
| `soundscapy-project.toml` | `init_project` | no | format must be 1 |
| `settings.toml` | `init_project`, the user | yes | parsed as a settings file |
| `manifest.json` | every mutation, last | no | parsed; the list of what exists |
| `datasets/<n>/raw/*`, `context/*` | `add_dataset`, `add_table` | no | h1 of the bytes |
| `datasets/<n>/dataset.toml` | `add_dataset`, `add_table` | no | validated as `DatasetRecord` |
| `datasets/<n>/mapping.toml` | `add_dataset`, the user | yes | validated as a mapping |
| `angle_sets/**`, `circumplexes/**` | `register_*` | no | h1 of the bytes |
| `runs/<r>/<table>.parquet` + `.json` | `save_run` | no | frame hash after dtype restore |
| `runs/<r>/<table>.csv` | `save_run` | it is a copy | never read |

### Output Structure

```
src/soundscapy/
  tables.py                         # Table (KTD1)
  instrument/lookup.py              # Instruments, read_circumplex (KTD2)
  survey/context.py                 # join_context, ContextJoinSettings
  survey/_ids.py                    # moved id helpers (KTD15)
  survey/_quality_inputs.py         # moved age/flag readers (KTD15)
  workspace/_layout.py              # names and paths (KTD7)
  workspace/_store.py               # staging and commit (KTD5)
  workspace/_records.py             # ProjectFile, DatasetRecord, Manifest, RunSidecar
  workspace/_project.py             # init, datasets, registration, context tables
  workspace/_runs.py                # runs, run, export_run
tests/
  test_frames_parquet.py
  test_tables.py
  workspace/test_export.py, test_layout.py, test_store.py, test_init.py,
    test_runs.py, test_datasets.py, test_register.py, test_run.py
  survey/test_context.py
  instrument/test_lookup.py
  science/test_s4_done.py
```

### Implementation constraints

- Every S1, S2 and S3 constraint holds (uv only; `task check` is done; `_UNSET` defaults; numpy docstrings with `References`; explicit tolerances with a source comment; `pytest.warns` for every warning; `re.escape` in `match=`; the ty-ignore convention; no reformatting of untouched files).
- Every new FrozenModel gets a non-default instance in `tests/test_toml_round_trip.py` in the unit that creates it: `ContextJoinSettings`, `ProjectFile`, `DatasetRecord`, `Manifest`, `RunSidecar`, and the widened `Survey`-adjacent models if any.
- Every test that writes uses `tmp_path`; fixture files under `tests/fixtures/` that a test hashes are marked `-text` in `.gitattributes`.
- Paths in error messages use `os.fspath(path)!r`, the `_frames` convention; tests match them with `re.escape(repr(str(path)))` (the Windows lesson of `aca753a`).
- The dependency commit (U1) gives the reason for each package and floor in its message and commits `uv.lock`.

---

## Implementation Units

| U-ID | Title | Key files | Depends on |
|---|---|---|---|
| U1 | Dependencies and parquet in `_frames` | `pyproject.toml`, `uv.lock`, `_frames.py` | – |
| U2 | `Table`, the sidecar model and `export` | `tables.py`, `workspace/_io.py`, `workspace/_records.py`, `errors.py` | U1 |
| U3 | The `read.py` extraction | `survey/read.py`, `survey/_ids.py`, `survey/_quality_inputs.py` | – |
| U4 | `join_context` and `attach` on a `Table` | `survey/context.py`, `workspace/_io.py` | U2, U3 |
| U5 | Instruments as data; `Survey.circumplex` | `instrument/lookup.py`, `survey/mapping.py`, `survey/read.py`, `projection/project.py` | – |
| U6 | Rank 3 in `resolve_settings` | `profiles.py`, `workspace/_settings.py` | – |
| U7 | Layout, store and `init_project` | `workspace/_layout.py`, `_store.py`, `_records.py`, `_project.py` | U2 |
| U8 | `save_run`, `read_run`, `read_coordinates`, `export_run` | `workspace/_runs.py` | U2, U7 |
| U9 | Datasets and context tables | `workspace/_project.py` | U4, U5, U6, U8 |
| U10 | Registration | `workspace/_project.py`, `instrument/lookup.py` | U5, U9 |
| U11 | `run` | `workspace/_runs.py` | U9, U10 |
| U12 | The indoor tests through a project | `tests/conftest.py`, `tests/instrument/test_indoor_circumplex.py` | U10 |
| U13 | Done-when, spec amendments, status | `tests/science/test_s4_done.py`, the spec, `AGENTS.md` | U11, U12 |
| U14 | PR-ready finish | whatever review changes | U13 |

### U1. Dependencies and parquet in `_frames`

- **Goal:** pyarrow and openpyxl are installed at their floors and `_frames` can write and read a parquet file with a recorded dtype list.
- **Requirements:** R1; KTD9, KTD16.
- **Dependencies:** none.
- **Files:** `pyproject.toml`, `uv.lock`, `src/soundscapy/_frames.py`, `tests/test_frames_parquet.py`, `tests/test_package.py`.
- **Approach:**
  1. `uv add "pyarrow>=16" "openpyxl>=3.1.3"`; add both to `banned-module-level-imports`; add `soundscapy._frames -> pyarrow` to the import-linter ignore list.
  2. `_frames` gains a parquet writer returning the column kinds (KTD8) and a reader that restores them (KTD9); pyarrow is imported inside them.
- **Patterns to follow:** `_frames.new_frame`, `_frames.frame_hash`; the lazy seaborn import in `plot`.
- **Test scenarios:**
  - A frame with float64 (with NaN), `Int64` (with NA), `boolean`, object-of-str and `str` columns (each text column with a null) written and read back equals the original by `assert_frame_equal(check_dtype=True)` after the kinds are restored, and the nulls are still nulls.
  - The frame hash before writing equals the frame hash after reading and restoring.
  - The frame hash of a text column is the same whether its storage is object, python `str` or pyarrow `str` (the storage change of System-Wide Impact).
  - An ordered categorical keeps its categories and order.
  - `import soundscapy` and a `project` call still succeed with `sys.modules["pyarrow"] = None`.
  - A licences test still passes (pyarrow and openpyxl are already listed).
- **Verification:** `task check` green; the parquet test passes locally on the floor run of the Verification Contract.

### U2. `Table`, the sidecar model and `export`

- **Goal:** any result can be written to CSV, Excel or parquet plus sidecar in one call.
- **Requirements:** R2, R3, R4, R29 (`Table`, `export`); KTD1, KTD8, KTD11, KTD12, KTD13; Key Decisions "export refuses an existing target".
- **Dependencies:** U1.
- **Files:** `src/soundscapy/tables.py`, `src/soundscapy/workspace/_records.py` (`RunSidecar`), `src/soundscapy/workspace/_io.py`, `src/soundscapy/errors.py`, `src/soundscapy/__init__.py`, `tests/test_tables.py`, `tests/workspace/test_export.py`, `tests/test_errors.py`, `tests/test_toml_round_trip.py`, `tests/test_package.py`.
- **Approach:**
  1. `Table` copies its frame on construction and deep-copies provenance (the `Survey` pattern).
  2. `RunSidecar` and its builders from a `Table`, `Coordinates` or `Survey` live in `_records.py`, so U8 reuses them.
  3. `export` dispatches by suffix; every write goes through one temp-and-replace helper (moved to `_store.py` in U7).
- **Patterns to follow:** `workspace/_io.attach` for accepted types and messages; `provenance.envelope`.
- **Test scenarios:**
  - CSV of a `Coordinates` starts with the UTF-8 BOM, uses `\n`, and reads back (with `float_precision="round_trip"`) to the same `to_frame()` values.
  - xlsx has sheets `data`, `settings`, `provenance` and one per `extra`; a text value `"=1+1"` reads back as the string, a NaN as an empty cell.
  - A control character in a text cell, an `inf` value and a 40-character `extra` name each raise `FileFormatError` naming the cell or sheet.
  - Parquet writes `x.parquet` and `x.json`; the sidecar validates as `RunSidecar` with the right kind.
  - Exporting a `Survey` writes `ssp_response_id` and the status columns only.
  - An existing target, or an existing `x.json` beside `x.parquet`, raises `OutputFileExistsError`; `overwrite=True` replaces both.
  - A monkeypatched `PermissionError` on replace raises `OutputFileLockedError` naming the path, and the old target is unchanged.
  - `.txt`, and a non-result object, raise `FileFormatError` and `TypeError`.
  - `soundscapy.__all__` includes `Table` and `export`.
- **Verification:** `task check` green.

### U3. The `read.py` extraction

- **Goal:** `survey/read.py` shrinks with no behaviour change, and the id helpers sit where `survey/context.py` can reach them.
- **Requirements:** R28; KTD15.
- **Dependencies:** none.
- **Files:** `src/soundscapy/survey/read.py`, `src/soundscapy/survey/_ids.py`, `src/soundscapy/survey/_quality_inputs.py`, `src/soundscapy/workspace/_io.py`, `tests/survey/test_read.py` (import line only).
- **Approach:** move the functions verbatim; update imports; keep private names private.
- **Test expectation:** none -- behaviour-preserving move; the existing `read_survey` tests (`tests/survey/test_read_quality.py`, `tests/survey/test_read.py`) pin it unchanged.
- **Verification:** `task check` green with no test assertion edited.

### U4. `join_context` and `attach` on a `Table`

- **Goal:** a location or session table joins onto a `Survey` or `Coordinates`, and the joined columns can be attached to the user's frame.
- **Requirements:** R23, R26, R29 (`join_context`); KTD1, KTD15.
- **Dependencies:** U2, U3.
- **Files:** `src/soundscapy/survey/context.py`, `src/soundscapy/workspace/_io.py`, `src/soundscapy/__init__.py`, `tests/survey/test_context.py`, `tests/workspace/test_attach.py`, `tests/test_toml_round_trip.py`.
- **Approach:** ids for a `Survey` come from `survey.ids[role]` and the mapping's column name; for a `Coordinates`, from `provenance["id_columns"]` and the label under that column; a path source is read with `_frames.read_text_table`. The returned `Table` copies `response_id_source` and the id provenance keys from `data`, so `attach` can align it.
- **Patterns to follow:** `attach`'s alignment and log line; `check_unique` with `DuplicateResponseIdError`.
- **Test scenarios:**
  - A location table joined to the subset `Survey` gives one row per response in row order, with the table's columns, and `n` unchanged.
  - The same join on `isd_coords` gives the same frame.
  - A key present in the data but not the table gives nulls, and `notes` count the unmatched keys and rows.
  - A duplicate key raises `DuplicateResponseIdError` naming it.
  - A session table on a survey whose mapping names only location raises `MappingError` naming the role.
  - A table column already present (`ssp_x`, or the key twice) raises `ColumnCollisionError`.
  - Integer keys in a user frame with nulls (float dtype) match text ids (`frame_lib` fixture).
  - A non-`Survey`, non-`Coordinates` input raises `TypeError`.
  - `attach(survey.data, joined)` adds `ssp_<column>` for each table column, aligned by id, and refuses an existing column.
  - The result's settings is `ContextJoinSettings(level="location")` and `provenance["input_hashes"]["table"]` is the table's hash (file hash for a path, frame hash for a frame).
- **Verification:** `task check` green; one INFO log line asserted per join.

### U5. Instruments as data; `Survey.circumplex`

- **Goal:** a registered instrument can validate a mapping, read a survey and project it without any global lookup, and a `Survey` knows its instrument.
- **Requirements:** R17, R19, R20; KTD2, KTD3; Key Decisions "a Survey carries its Circumplex".
- **Dependencies:** none.
- **Files:** `src/soundscapy/instrument/lookup.py`, `src/soundscapy/survey/mapping.py`, `src/soundscapy/survey/read.py`, `src/soundscapy/projection/project.py`, `src/soundscapy/projection/_angles.py` (if the set lookup moves), `tests/instrument/test_lookup.py`, `tests/survey/test_read.py`, `tests/projection/test_project.py`.
- **Approach:**
  1. `Instruments` holds registered objects with their file hashes; `find_circumplex` and `find_angle_set` check it, then the shipped loaders. `read_circumplex(path)` mirrors `read_angle_set`.
  2. `SurveyMapping._normalise` reads the instruments from the pydantic validation context when present; `_model.validate` gains a differently named keyword for it (its `context` already means the message prefix).
  3. `_read_survey` takes the instruments and an optional project context, resolves the circumplex once, records its data ref (shipped pin or registered hash), and stores both on `Survey` (KTD3).
  4. `project` splits into its resolver and a private body taking the survey, the resolution, the instruments and the dataset name; the public `project` takes the instruments and the project layer from `survey.project_context` when present, and the file name as the dataset name.
- **Patterns to follow:** `resolve_import_settings` plus `_read_survey` (`read.py:423`, `:496`) and its use in `datasets/_bundled.py`; `_named_sets` in `projection/project.py`.
- **Test scenarios:**
  - A mapping naming the indoor instrument validates with an `Instruments` holding it and raises `DataReferenceError` without.
  - `_read_survey` with the indoor `Instruments` returns a survey whose `circumplex` is the indoor one and whose `data_refs` carry its file hash.
  - The public `project` on that survey projects with no instruments passed (R17).
  - A survey built with a project context whose settings section sets `on_uncovered = "exclude"` and whose instruments hold a registered angle set: the public `project` applies both and records the override and the set's file hash; the same survey with `project_context=None` does not.
  - A registered angle set resolves after a passed one and before a shipped one; a passed set with the same label wins.
  - `circumplex("indoor-test", "1")` still raises after an `Instruments` value was used (R20).
  - `read_circumplex` on a missing file and on an invalid file raise `DataReferenceError` and `SettingsError`.
  - Every existing projection and read test passes unchanged (the shipped path).
- **Execution note:** if pydantic's context cannot reach `_normalise` without a global, stop and report (Goal Capsule stop condition).
- **Verification:** `task check` green.

### U6. Rank 3 in `resolve_settings`

- **Goal:** the project's settings file is a layer and a base-profile step of the one precedence rule.
- **Requirements:** R6; KTD4, KTD12 (LF in `save_settings`).
- **Dependencies:** none.
- **Files:** `src/soundscapy/profiles.py`, `src/soundscapy/survey/read.py` (`resolve_import_settings` passes it through), `src/soundscapy/workspace/_settings.py`, `tests/test_profiles.py`, `tests/test_settings_precedence.py`, `tests/workspace/test_save_settings.py`.
- **Approach:** add the optional project pair to `resolve_settings` and `_base_label`; the overrides diff needs no change.
- **Test scenarios:**
  - Rank by rank: a field set only in the project section applies; the same field in a `settings=` file, a `settings=` mapping and a keyword each beats it.
  - The project's `extends` is the base when nothing else names one; an inherited profile beats it; a `settings=` file's `extends` beats both; `profile=` beats all.
  - The project's `extends` never produces `profile_inherited`.
  - A project section overriding a locked field of an ISO base raises `ProfileConstraintError`.
  - A project-section value appears in `overrides` as a dotted key.
  - `save_settings` writes LF line ends (bytes checked).
- **Verification:** `task check` green.

### U7. Layout, store and `init_project`

- **Goal:** a project folder can be created, recognised and written safely.
- **Requirements:** R5, R10, R11; KTD1, KTD5, KTD6, KTD7, KTD11, KTD12.
- **Dependencies:** U2.
- **Files:** `src/soundscapy/workspace/_layout.py`, `_store.py`, `_records.py`, `_project.py`, `src/soundscapy/workspace/__init__.py`, `tests/workspace/test_layout.py`, `test_store.py`, `test_init.py`, `tests/test_toml_round_trip.py`.
- **Approach:**
  1. `_layout` exposes path builders and the name check; nothing else spells a project file name.
  2. `_store` exposes a staged-transaction helper (stage, move, commit the manifest, clean up) and the hash check.
  3. `init_project` writes the project file, `settings.toml` through `save_settings`, the empty manifest and `.gitattributes` (`-text` for `datasets/**`, `angle_sets/**`, `circumplexes/**`).
- **Test scenarios:**
  - `init_project` on a new path creates the files and empty folders; on an empty existing folder it succeeds; on a non-empty folder it raises `ProjectFormatError`.
  - `settings.toml` reads back with `extends = "sal-2026@1"` and no sections.
  - A folder with no project file, a malformed one, or `format = 2` raises `ProjectFormatError` from a reader.
  - Names: `"a"`, `"isd-2024.v1"` pass; `""`, `"../x"`, `"a/b"`, `"con"`, `"x."`, a 65-character name fail; `"ISD"` collides with `"isd"`.
  - A transaction that raises after staging leaves the manifest and the target folders byte-identical to before, and the next transaction succeeds.
  - An overwrite whose replace raises `PermissionError` keeps the old files and raises `OutputFileLockedError`.
- **Verification:** `task check` green.

### U8. `save_run`, `read_run`, `read_coordinates`, `export_run`

- **Goal:** a result saved to a project reads back equal.
- **Requirements:** R12, R13, R14, R16; KTD5, KTD6, KTD8, KTD9.
- **Dependencies:** U2, U7.
- **Files:** `src/soundscapy/workspace/_runs.py`, `src/soundscapy/workspace/__init__.py`, `tests/workspace/test_runs.py`, `tests/_helpers.py` (equality helpers).
- **Approach:** `save_run` builds the sidecar (U2), writes parquet, sidecar and CSV through one transaction, and records the run in the manifest; the readers check the manifest, restore dtypes, check the frame hash, and validate settings by operation.
- **Execution note:** run this unit's tests on the floor run (Verification Contract) before committing; this is where the done-when is most likely to break.
- **Test scenarios:**
  - `save_run` then `read_coordinates` on `isd_coords` gives an equal `Coordinates` by `assert_coordinates_equal`, with `settings` a `ProjectionSettings`.
  - The same on a `Coordinates` with excluded rows (NaN `xy`, `""` labels).
  - A committed run fixture (`tests/fixtures/runs/`, parquet plus sidecar, written under pandas 3 with a null in a text column, marked `-text`) reads back on every environment, the floor run included, with an equal frame hash and the null intact.
  - `read_run` on that run returns a `Table` whose frame equals `to_frame()` with dtypes; on a saved `Survey` it returns the status frame with `ImportSettings`.
  - A second `save_run` of the same name raises `RunExistsError`; `overwrite=True` replaces it.
  - Editing one value in the parquet file makes `read_run` raise `DataIntegrityError` naming both hashes.
  - `read_coordinates` on a status run raises `ProjectFormatError` naming the kind; an unknown name raises `DataReferenceError` listing the runs.
  - A run folder not in the manifest is invisible to `read_run`.
  - `export_run` to `.xlsx` writes the same data sheet as `export` of the read result.
- **Verification:** `task check` green; floor run green for `tests/workspace/test_runs.py`.

### U9. Datasets and context tables

- **Goal:** a raw export and its mapping enter a project and come back out as the same survey, and context tables are stored and checked.
- **Requirements:** R6, R7, R8, R9, R10, R24, R25; KTD4, KTD5, KTD6; Key Decisions "add_dataset requires a mapping", "add/open read under settings.toml".
- **Dependencies:** U4, U5, U6, U8.
- **Files:** `src/soundscapy/workspace/_project.py`, `src/soundscapy/workspace/_records.py`, `src/soundscapy/workspace/__init__.py`, `tests/workspace/test_datasets.py`, `tests/workspace/test_context_tables.py`.
- **Approach:** `add_dataset` reads in memory first (so a `MappingError` or `ScaleViolationError` writes nothing), then stages the raw copy (its hash checked against the read's), `mapping.toml` through `write_mapping`, `dataset.toml` and the status run, and commits. `open_dataset` checks the raw hash before reading. Both set the returned survey's `project_context` (KTD3) from the `settings.toml` they read and the project's `Instruments`. `add_table` validates the key column against the stored mapping before copying.
- **Test scenarios:**
  - `add_dataset` with the subset CSV and its mapping returns a survey equal in counts to `read_survey`'s; the raw copy's bytes equal the source's; `<name>-status` is readable.
  - `open_dataset` returns a survey with the same `input_hash`, `mapping_hash` and status counts.
  - A mapping that fails validation, and a source with a scale violation, leave the project unchanged (manifest bytes and folder listing compared); the scale violation's hint names `settings.toml`'s `[import] on_scale_violation`, not the keyword.
  - A duplicate name (also differing only in case) raises `ProjectEntryExistsError`; a frame source raises `TypeError`; an unknown name in `open_dataset` raises `DataReferenceError`.
  - Appending a byte to the raw copy makes `open_dataset` raise `DataIntegrityError`.
  - Editing `settings.toml` to `extends = "iso-12913-3-2019"` makes the reopened survey record that profile.
  - Editing `mapping.toml` (dropping a carried column) takes effect on reopen and changes `mapping_hash`.
  - `add_table` of a location CSV records its hash and `context_table` returns its path; a tampered table raises `DataIntegrityError`; `.txt` and `.xlsx` raise `FileFormatError`; a cp1252 table raises with the re-save-as-UTF-8 hint; a second add raises `ProjectEntryExistsError` and `overwrite=True` replaces the file, leaving one file for the level; a key column missing from the table raises `MappingError`.
- **Verification:** `task check` green.

### U10. Registration

- **Goal:** a user's angle set or instrument becomes part of the project and is used, hash-checked, by everything the workspace reads or runs.
- **Requirements:** R18, R19, R20; KTD2, KTD6, KTD7; Key Decisions "register_* is S4's", "a registered label may not be a shipped label".
- **Dependencies:** U5, U9.
- **Files:** `src/soundscapy/workspace/_project.py`, `src/soundscapy/workspace/__init__.py`, `tests/workspace/test_register.py`.
- **Approach:** registration validates, checks the label, copies and commits; a private builder returns an `Instruments` value over the manifest's registered entries that reads and hash-checks a file only when a lookup resolves to it (R19), used by `add_dataset`, `open_dataset` and `run`.
- **Test scenarios:**
  - `register_circumplex` with the indoor fixture, then `add_dataset` with the indoor mapping, succeeds and the survey's `circumplex` is the indoor one.
  - `register_angle_set` with the synthetic-tiers set records it; registering the same bytes again is a no-op; different bytes under the same label raise `ProjectEntryExistsError` naming both hashes.
  - Registering a file labelled `satp@1.5`, `satp@1.6` or `iso-12913-outdoor@2` (a shipped name in any version) raises `ProjectEntryExistsError`.
  - With the shipped registry monkeypatched to add a registered label, a lookup of that label raises `ProjectEntryExistsError`.
  - A file whose `name` breaks the grammar raises `ProjectFormatError` and writes nothing.
  - Changing a byte of the registered circumplex makes `open_dataset` of a dataset that uses it raise `DataIntegrityError` naming the file, both hashes and the remedy; a tampered angle set that no dataset uses leaves `open_dataset` working.
  - After registration, `circumplex("indoor-test", "1")` still raises (R20).
- **Verification:** `task check` green.

### U11. `run`

- **Goal:** one call re-runs `project` on a dataset under the project's current state and saves it.
- **Requirements:** R15, R21, R22; KTD4, KTD10; Key Decisions "run drives only the operations that exist".
- **Dependencies:** U9, U10.
- **Files:** `src/soundscapy/workspace/_runs.py`, `src/soundscapy/workspace/__init__.py`, `tests/workspace/test_run.py`.
- **Approach:**
  1. An operation table maps `"project"` to its resolver and private body (U5's split); S5 and S6 add rows.
  2. `run` validates the name and the overwrite rule before any work, re-opens the dataset (U9), builds the instruments (U10), resolves with the project layer (U6), projects with the dataset name, and saves through `save_run` (U8).
- **Patterns to follow:** `datasets/_bundled.py`, which already calls `resolve_import_settings` and `_read_survey` from a higher layer.
- **Test scenarios:**
  - `run(p, "project", "isd")` saves `isd-project` and returns `Coordinates` equal to `read_coordinates(p, "isd-project")`, with `origin[0].dataset == "isd"`.
  - Adding `[projection.angles] on_uncovered = "exclude"` to `settings.toml` and re-running with `overwrite=True` changes the result and records the override; the old sidecar is not opened (asserted by deleting it before the re-run, under `overwrite=True`).
  - A keyword (`angles="equal"`) beats `settings.toml`.
  - A registered angle set named in `settings.toml` is used and recorded with its file hash.
  - A run of an indoor dataset with `angles="equal"` succeeds.
  - With a `[projection]` override and a registered angle set in use, `sspy.project(open_dataset(p, "isd"))` gives coordinates equal to `run(p, "project", "isd")` (xy, labels, settings, overrides and data refs), apart from `origin[0].dataset` and `created_utc`.
  - An unknown operation raises `DataReferenceError` listing `"project"`; an existing run name without `overwrite` raises `RunExistsError`.
- **Verification:** `task check` green.

### U12. The indoor tests through a project

- **Goal:** the test-only registry override is gone, and the indoor instrument reaches every test through a real project.
- **Requirements:** R27; KTD14.
- **Dependencies:** U10.
- **Files:** `tests/conftest.py`, `tests/instrument/test_indoor_circumplex.py`, `.gitattributes` (if a fixture needs `-text`).
- **Approach:** add the session-scoped `indoor_project` fixture; move the six tests named in KTD14's source to it; delete the override fixture and its two self-tests; switch `test_fixture_file_validates_as_a_circumplex`'s last line to `read_circumplex`.
- **Test expectation:** the moved tests keep their assertions; the hash assertion becomes the manifest's file hash.
- **Verification:** `task check` green; `grep` finds no remaining use of the override in `tests/`.

### U13. Done-when, spec amendments, status

- **Goal:** one command shows the slice is done, the spec says what was built, and AGENTS.md's status is current.
- **Requirements:** Success Criteria; R29.
- **Dependencies:** U11, U12.
- **Files:** `tests/science/test_s4_done.py`, `tests/test_package.py`, `design/specs/2026-10-31-phase0-m1-design.md`, `AGENTS.md`.
- **Approach:** `test_s4_done.py` follows `tests/science/test_s3_done.py`: public names only, one test per done-when item plus the three extra Success Criteria. The spec amendments are those listed in Definition of Done, each marked "Amended at S4 plan review (applied YYYY-MM-DD)".
- **Test scenarios:**
  - Each §9 S4 done-when item, and each extra Success Criteria item, as one test.
  - `soundscapy.__all__` is the 31-name S4 surface.
- **Verification:** `uv run pytest tests/science/test_s4_done.py` green; `task check` green.

### U14. PR-ready finish

- **Goal:** the branch passes the full gate, the floors and the docs build, the review sequence has run on the final change, and the controller can mark the PR ready.
- **Requirements:** R30.
- **Dependencies:** U13.
- **Files:** whatever the review passes change; `docs/_freeze/` if `task docs` changes it.
- **Approach:**
  1. `task check`; the floor run on Python 3.11 (`git restore uv.lock` after); `task docs` renders offline and the API reference lists `Table`, `export`, `join_context` and the workspace functions; commit any `docs/_freeze/` change.
  2. `/simplify` on the branch's change, `task check`, commit `refactor: S4 simplify pass`.
  3. `/code-review` on the same range, address the findings, `task check`, commit `fix: S4 code-review findings`; one more simplify pass if those changes are large.
  4. Ready for review: the controller pushes, waits for green ci.yml on all three operating systems (and the Nightly jobs if S4 touches their paths), and marks the draft ready. The PR body lists the units and commits, the Key Decisions, the new dependencies and floors, the spec amendments, the behaviour changes (`Survey.circumplex`; `save_settings` writes LF; pandas now imports pyarrow, so pandas 3's `str` columns use pyarrow storage) and the done-when evidence.
- **Test expectation:** none -- this unit runs the gates and the review passes; it adds code only through their findings.
- **Verification:** both review passes have run on the final changes (AGENTS.md); CI is green on the head commit.

---

## System-Wide Impact

- **Public records.** `Survey` gains `circumplex` and `project_context` (KTD3); code that builds a `Survey` by hand (tests, `select`) passes them. `project`'s public signature does not change; its body moves behind a private function that `run` also calls (KTD4).
- **Mapping validation.** Every path that validates a `SurveyMapping` (`read_mapping`, `write_mapping`, `model_validate`, the TOML round trip) keeps working without instruments; only workspace callers pass them (KTD2).
- **Settings rule.** `resolve_settings` gains a parameter that every existing caller leaves unset, so every S3 precedence test keeps its result (KTD4).
- **Import cost and text storage.** soundscapy imports pyarrow and openpyxl only inside `_frames` and `export` (KTD16), but pandas imports pyarrow at its own import once pyarrow is installed. So `import soundscapy` now loads pyarrow, and pandas 3's default `str` columns switch to pyarrow storage across the S1 to S3 code paths. Frame hashing does not depend on that storage; U1 checks it, and U14's PR body lists the change. `import soundscapy` stays silent.
- **Later front ends.** The project folder is the GUI's contract (architecture §4.11); this slice fixes its M1 layout, its commit rule and its file statuses, which the M3 CLI and the GUI inherit.

---

## Risks

- **Windows file semantics.** `os.replace` onto a directory and onto a file another process holds both behave differently on Windows; CI's Windows jobs are the only place this runs for real. Mitigation: KTD5 moves the old folder aside before replacing, and every lock path has a monkeypatched test; a Windows-only CI failure is fixed, never skipped.
- **Frame hash across dtypes.** If `_frames.frame_hash` hashes an object-of-str column differently from a `str` column, the frame-hash check could fail after a restore on another pandas version. U1's round-trip test and U8's committed pandas-3 fixture check hash equality after restoring; if either fails, stop and report (Goal Capsule) rather than dropping the check.
- **Transient Windows locks.** Antivirus and sync clients (OneDrive, Dropbox) briefly hold new files on Windows, so a replace can raise `PermissionError` that KTD12 reports as a lock. Accepted for M1: the error is loud and retrying the call works; a flaky Windows CI failure from it is investigated, not skipped.
- **Mapping validation context.** Threading a pydantic context through every `SurveyMapping` validation path is the change most likely to miss a caller. U5's tests cover the four call sites the research found; a missed one shows as a `DataReferenceError` in U9 or U12.

---

## Verification Contract

| Gate | Command | Proves |
|---|---|---|
| Full gate, every unit | `task check` | lint, `lint-imports`, ty, the default test run with coverage ≥ 95% branch |
| Done-when | `uv run pytest tests/science/test_s4_done.py` | the §9 S4 row and the extra Success Criteria |
| Floors | `UV_RESOLUTION=lowest-direct UV_PROJECT_ENVIRONMENT=$SCRATCH/lowest-venv uv run --python 3.11 pytest -p no:cacheprovider`, then `git restore uv.lock` | CI's `lowest` job, with pyarrow 16 and openpyxl 3.1.3 (U8, U14) |
| Platforms | ci.yml on the PR head | Windows file replacement and paths (U14) |
| Docs | `task docs` | the API reference renders the new names; no unaccounted `docs/_freeze/` drift (U14) |
| Review | `/simplify`, `/code-review` on `git diff m1-s3-angle-sets-profiles...HEAD` | AGENTS.md's review sequence (U14) |

Named invariants that S4 adds tests for: save-then-read equality of every run kind; a failed mutation leaves the project unchanged; the precedence rule rank by rank with rank 3; the row count never changes under `join_context`; registration never leaks into `circumplex()`; TOML round trip of every new model.

---

## Definition of Done

- Every unit's verification holds and its commit is on `m1-s4-workspace`; no unit is skipped or merged into another without saying so in the PR body.
- The §9 S4 done-when and the extra Success Criteria are green locally, and ci.yml is green on all three operating systems on the PR head.
- Every new public name has a numpy docstring and appears in `__all__` or `workspace.__all__` as R29 and KTD1 say.
- Spec amendments applied to `design/specs/2026-10-31-phase0-m1-design.md`, each marked "Amended at S4 plan review (applied YYYY-MM-DD)":
  - §6.18: the `circumplexes/` folder, `.gitattributes`, `register_circumplex`, `context_table`, `add_dataset` with a required `mapping` and no `accept_suggestion` or `mapping.draft.toml`, `overwrite` on `add_table` and `export_run`, the staging-and-manifest commit rule, the frozen and editable files, the name grammar, `extends = "sal-2026@1"`;
  - §6.3.4: rank 3 also applies in `add_dataset`, `open_dataset` and `project` on a survey carrying a project context, and base step 3 sits below the inherited profile (KTD4);
  - §6.5 or §6.10: `Survey.circumplex` and `Survey.project_context`; `OriginSegment.dataset` is the dataset name inside `run`;
  - §6.5.1: `ContextJoinSettings`; context-table suffixes in S4;
  - §6.16: `export`'s `overwrite`, `OutputFileExistsError`, Excel text cells, the `\n` CSV line end, the Survey status frame's columns;
  - §6.3.10: `ProjectEntryExistsError`, `OutputFileExistsError`;
  - §6.19: pyarrow floor 16 and openpyxl floor 3.1.3, each with its reason;
  - §9 S4 row: `attach` on a per-response `Table`.
- AGENTS.md's Status paragraph names S1 to S4 as in place and S5 as next.
- `uv.lock` changes only for pyarrow and openpyxl, with the reason in the commit message.
- Abandoned attempts are removed from the diff; both review passes have run on the final change; the working tree is clean; the controller has pushed.

---

## Appendix

### Spec defects found while planning

1. §6.18 names `circumplexes/` nowhere, though the S4 row makes it a lookup source. Resolved by Key Decisions (`register_circumplex`) and R18.
2. §6.18's `add_dataset` keeps the suggestion path that §12 removed. Resolved by Key Decisions and R7.
3. §6.3.4 applies rank 3 only inside `run`, but a survey's recorded profile outranks the project's `extends`, so `extends` edits would be ignored on re-run. Resolved by Key Decisions and R6.
4. The S3 plan's appendix places rank 3 between the `settings=` file and `settings=`; §6.3.4 ranks both at 2. Resolved by KTD4.
5. A `Survey` holds no circumplex, so a survey on a registered instrument cannot reach `project`. Resolved by Key Decisions and KTD3.
6. §6.5.1's `join_context` returns a `Table` but names no settings model. Resolved by R23 (`ContextJoinSettings`).
7. §6.16 makes `attach` accept a per-response `Table` and §6.5.1 relies on it, but no slice row lists it. Resolved by R26 (S4).
8. §6.18 shows `extends = "sal-2026"`; `save_settings` writes `id@version`. Resolved by R5.
9. No spec text says what a failed or interrupted project write leaves behind, which files are frozen, or what a name may contain. Resolved by R9, R10, R11.
10. §6.3.10 has no error for an existing dataset, context level, registered label or export target. Resolved by KTD11.
11. §6.19's openpyxl floor 3.1 warns on Python 3.12 and later under `filterwarnings = error`, and its pyarrow floor 15 is below the 16 that pandas 3.1 requires for parquet. Resolved by R1.

### Notes for later slices

- S5: `save_figure` records the source run's sidecar hash; multi-file runs (`Densities`) need a file list in the sidecar and stale-file removal on overwrite, through KTD5's transaction; `run` gains `density` and `contours` with a saved run as input, which raises the question of downstream staleness; the `indoor_project` fixture (KTD14) is the FR-2.0 instrument for every new analysis and plot test.
- S6: `run` gains the statistics operations; `who5` tables attach through R26; the operation-to-model table of KTD8 grows.
- S7: context tables and surveys from xlsx through openpyxl's read path; `extra_libraries=("openpyxl",)` in provenance when an xlsx was read.
- M3 and the GUI: two writers on one project need a lock; the CLI's `--xlsx` copy maps to `export_run`.
