# AGENTS.md

Instructions for any coding agent working in this repository. CLAUDE.md imports this
file. Keep it short; detailed procedures live in skills under `.claude/skills/`.

## Project

`soundscapy` is being rewritten from scratch on the `soundscapy-rewrite` branch. It is an
open-source scientific Python package for soundscape engineering: ISO 12913 survey
analysis, psychoacoustic analysis of calibrated recordings, predictive modelling of
soundscape perception, and scoring and design with the Soundscape Perception Index
(SPI). It must work as a library, in teaching material, and as the engine of a GUI
for acoustic engineers, architects and urban designers.

`design/PRD.md` (draft 1.0; §10.7 lists the changes the owner confirmed on 2026-11-27) states the
requirements; read it before designing anything, and check every design decision against
it.
`design/greenfield_architecture_plan.md` (draft 0.6, amended by the M1 spec) is the architecture: it was
written from the PRD and its §9 registers the owner's decisions. Specs and plans are
derived from both. Nothing from the previous soundscapy codebase carries over.
Before implementing or changing a scientific procedure, read its source in
`design/literature/` (or the PRD §2 citation if no file is there) and cite it.

**Status:** Phase 0 is in place: the toolchain (`pyproject.toml`, `uv.lock`,
`Taskfile.yml`, prek hooks), CI and the docs skeleton exist, on an empty package with a
small test suite. M1 slice S1 (contracts and the thin path `load_isd` → `project` →
`plot.scatter`/`attach`, plan `design/plans/2026-10-31-m1-s1-thin-slice.md`) is in place, on a
pandas-only frame boundary (spec §12). M1 slice S2 (status, quality, full mapping, the course
dataset; plan `design/plans/2026-10-31-m1-s2-status-quality.md`) is in place. M1 slice S3 (angle
sets, profiles, settings, labels; plan `design/plans/2026-11-28-m1-s3-angle-sets-profiles.md`) is
in place. M1 slice S4 (the project directory, runs, export and context tables; plan
`design/plans/2026-11-28-m1-s4-workspace.md`) is in place; slice S5 is next.
`task check` passing is the definition of done.

## Repo map (target layout)

- `design/`: PRD, architecture plan, specs (`design/specs/`), implementation plans
  (`design/plans/`), ADRs (`design/adr/`), document reviews (`design/reviews/`), dated
  research notes (`design/research/`) and reference literature (`design/literature/`, indexed
  in its README). Never part of the published docs.
- `src/soundscapy/`: the package (src layout).
- `tests/`: the pytest suite.
- `docs/`: the great-docs site (`docs/great-docs.yml`). API reference comes from
  docstrings; tutorials are `.qmd` documents in `docs/tutorials/`.
- `.claude/`: agent settings, hooks and skills. Vendored skills are listed in
  `.claude/skills/VENDORED.md`.

## Commands

Run everything as `task <name>`. go-task is installed outside the project (`uv tool install
go-task-bin`, see CONTRIBUTING.md), and every task runs its commands through `uv run`.
`task --list` shows the entry points. Key tasks: `setup`,
`fmt`, `lint`, `typecheck`, `test`, `test:cov`, `test:reference`, `test:network`,
`check:fast` (lint and typecheck, run by the Stop hook), `check`, `docs`, `docs:papers`,
`docs:preview`, `build`, `clean`, `repo-review`.

**Done means `task check` passes.**

## Environment

- uv only. Never run bare `pip` or `python`; use `uv run` and `uvx`. The agent hooks
  start with `uv run --no-config --script`, so no project setting
  can stop the agent's tools (see CLAUDE.md).
- Runtime dependency: `uv add <pkg>`. Developer-only dependency: `uv add --group
  <group> <pkg>`, where the group is `dev` (tooling), `test` or `docs`.
- Commit `uv.lock` with every dependency change, and give the reason in the commit
  message.
- Type checker: `ty`. Linter and formatter: `ruff`. Git hooks: `prek`.

## Code conventions

- Public APIs are fully typed and pass `ty`.
- Every public object has a numpy-style docstring.
- No hidden global state.
- Units and physical quantities are explicit in names, signatures or docstrings.
- No silent dtype or unit coercion.
- Fail loudly with specific exceptions.

## Testing

- Tests accompany every behaviour change.
- Use property-based tests (`hypothesis`) for numerical invariants.
- Numerical tolerances are explicit and justified in a comment.

## Docs and tutorials

- API docs are generated from docstrings by great-docs.
- A tutorial is a plain-text Quarto document, `docs/tutorials/NN-<topic>.qmd`, with
  executable `{python}` cells. No `.ipynb` or marimo notebooks.
- `task docs` builds the site and executes every tutorial; a tutorial is done when it
  renders with every cell run and no errors. Commit `docs/_freeze/` with it.
- Tutorials use the bundled ISD subset so they run offline and in CI.

## Design workflow

- Any feature that spans more than one module or changes a public API goes through
  the superpowers plugin skills: `brainstorming`, then a spec, then `writing-plans`,
  then `executing-plans` or `subagent-driven-development`.
- Write specs to `design/specs/YYYY-MM-DD-<topic>.md`, plans to
  `design/plans/YYYY-MM-DD-<topic>.md` and decisions to `design/adr/NNNN-<title>.md`. This overrides superpowers' default of `docs/superpowers/`, which
  would leak into the published site.

## Review

Finish each unit of work (a feature, a fix, or one milestone of a plan) in this order:

1. Make it work, with tests; `task check` passes.
2. Run a simplify pass (`/simplify` in Claude Code) on the change, then run
   `task check` again. Simplify is the refactor step, so it needs passing tests
   first, and it is not worth running on every commit while code is still moving.
3. Run `/code-review` and address the findings, so review sees the final code. If
   that leads to substantial changes, run one more simplify pass on just those.

Before declaring a PR ready, both passes must have run on its final changes.
PRs target `soundscapy-rewrite`.

## Don't

- Weaken lint or type rules to make errors go away. Fix the code. Where the tool has a
  documented option for the pattern (a module that must be imported lazily, forwarded
  `**kwargs`), use the option; otherwise add a narrowly scoped ignore with a comment giving
  the reason.
- Reformat files you did not otherwise change.
- Add a dependency without saying why.
