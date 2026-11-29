"""Constants and small builders shared by several test modules."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import numpy as np
import pandas as pd
import pytest
from hypothesis import strategies as st

from soundscapy._model import COL_FLAGS
from soundscapy.errors import MediumConfidenceLanguageWarning
from soundscapy.instrument.lookup import Instruments, read_circumplex
from soundscapy.instrument.scale import Scale
from soundscapy.projection.project import ProjectionSettings
from soundscapy.provenance import hash_file
from soundscapy.survey.context import join_context
from soundscapy.survey.mapping import _read_mapping
from soundscapy.survey.quality import QualitySettings
from soundscapy.survey.read import ReadOptions, _read_survey, resolve_import_settings
from soundscapy.workspace import context_table, open_dataset
from soundscapy.workspace._store import read_project

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

    from soundscapy.distribution.coordinates import Coordinates
    from soundscapy.survey.read import Survey
    from soundscapy.tables import Table
    from soundscapy.workspace._records import Manifest

# The synthetic indoor circumplex (PRD FR-2.0) and the survey and mapping that use it.
INDOOR = Path(__file__).parent / "fixtures" / "indoor"
# The synthetic three-tier angle set and the small survey that exercises every resolver
# branch: qaa High, qab Medium, qac Low with angles, qad absent, qae Low tier-only.
SYNTHETIC_TIERS = Path(__file__).parent / "fixtures" / "synthetic_tiers"

# The eight attribute labels of iso-12913-outdoor, in position order (PAQ1..PAQ8).
LABELS = ("pleasant", "vibrant", "eventful", "chaotic", "annoying", "monotonous", "uneventful")
LABELS += ("calm",)
# The ISD's CSV order, which is not position order.
CSV_ORDER = ("pleasant", "chaotic", "vibrant", "uneventful", "calm", "annoying", "eventful")
CSV_ORDER += ("monotonous",)
ONES = ",".join(["1"] * 8)
COMPLETE = "1,2,3,4,5,4,3,2"  # complete and not constant
COMPLETE_B = "5,4,3,2,1,2,3,4"
# The ISD subset's carried columns: the mapping's five, then the sidecar's ten features.
ISD_MAPPING_CARRY = ("start_time", "Survey_Version", "sss03", "sss04", "sss05")
ISD_FEATURES = ("LCeq_L(C)", "LAeq_L(A)", "LAeq_L10(A)", "LAeq_L90(A)", "N_N5", "S_S", "R_R")
ISD_FEATURES += ("T_TonalityHMS", "FS_F", "I_I")
NOMINAL_ANGLES_DEG = np.arange(0.0, 360.0, 45.0)
SCALE_1_5 = Scale(minimum=1.0, maximum=5.0)


def quality_settings() -> st.SearchStrategy[QualitySettings]:
    """Draw a valid ``QualitySettings``: actions from their allowed sets, thresholds in range."""
    actions = {
        name: st.sampled_from(get_args(field.annotation))
        for name, field in QualitySettings.model_fields.items()
        if name not in ("excessive_missing_share", "min_age")
    }
    return st.builds(
        QualitySettings,
        excessive_missing_share=st.floats(0.0, 1.0),
        min_age=st.floats(0.0, 120.0),
        **actions,
    )


def medium_warning() -> pytest.WarningsRecorder:
    """The context a projection with a medium-confidence language runs in.

    The suite turns warnings into errors, so a call that warns once about such a language
    is wrapped in this; the recorder lets a test assert that exactly one warning fired.
    """
    return pytest.warns(MediumConfidenceLanguageWarning)


def csv_rows(text: str) -> list[dict[str, str]]:
    """Read CSV text as one dict per row, every cell as text."""
    return list(csv.DictReader(io.StringIO(text, newline="")))


def fake_frame(module: str) -> object:
    """An object whose type claims to come from ``module``, without that library installed."""
    return type("DataFrame", (), {"__module__": module})()


def raw_mapping(ids: dict, *, columns: Sequence[str] = LABELS) -> dict:
    """A minimal raw mapping dict: the given ids, each column mapped by its own label."""
    return {
        "schema": "soundscapy.mapping",
        "schema_version": 1,
        "ids": ids,
        "groups": {"attributes": {"columns": {label: label for label in columns}}},
    }


def write_csv(tmp_path: Path, header: str, *rows: str, name: str = "survey.csv") -> Path:
    """Write a header and rows as a UTF-8 file with LF line endings; return its path."""
    path = tmp_path / name
    path.write_text("\n".join((header, *rows)) + "\n", encoding="utf-8")
    return path


def write_text(tmp_path: Path, text: str, name: str = "settings.toml") -> Path:
    """Write text as a UTF-8 file; return its path."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def project_files(root: Path) -> dict[str, bytes | None]:
    """Every file's bytes, and every folder as ``None``, of a project outside its staging folder.

    Two snapshots compare equal only if no file or folder was added, removed or changed, so
    a test can show that a refused change left the project as it was.
    """
    out: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        relpath = path.relative_to(root).as_posix()
        if relpath.split("/")[0] != ".staging":
            out[relpath] = path.read_bytes() if path.is_file() else None
    return out


def one_revision_on(manifest: Manifest) -> Manifest:
    """``manifest`` as the next write of it numbers it: the same lists, one revision on."""
    return manifest.model_copy(update={"revision": manifest.revision + 1})


def assert_put_back(root: Path, before: dict[str, bytes | None], manifest: Manifest) -> None:
    """A change was put back: the files are ``before``'s, the manifest ``manifest`` one on.

    ``before`` is ``project_files`` as the change found the project, and ``manifest`` its
    manifest then. Putting a change back writes the manifest again, listing what it listed,
    so that a reader that met a file while the change had it out of place sees the project
    changed.
    """
    after, files = project_files(root), dict(before)
    assert after.pop("manifest.json") != files.pop("manifest.json")
    assert after == files
    assert read_project(root) == one_revision_on(manifest)
    assert not (root / ".staging").exists()


def after_call(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, step: str, action: Callable[[], object]
) -> None:
    """Run ``action`` once, when the next call of ``module.step`` has returned.

    ``step`` is a function ``module`` calls, patched for one call: ``action`` runs once the
    real one has returned, before its caller goes on with what it returned, as when another
    program writes a file, or another process commits a change, in between.
    """
    real = getattr(module, step)

    def then_act(*args, **kwargs):
        returned = real(*args, **kwargs)
        monkeypatch.setattr(module, step, real)  # one call only
        action()
        return returned

    monkeypatch.setattr(module, step, then_act)


def location_cities(root: Path) -> list[str]:
    """The ``city`` of each response of the dataset ``small``, joined from its location table."""
    table = context_table(root, "small", "location")
    return join_context(open_dataset(root, "small"), table, "location").frame["city"].tolist()


def projection_settings(coords: Coordinates) -> ProjectionSettings:
    """The settings a projection recorded, narrowed to ``ProjectionSettings``."""
    assert isinstance(coords.settings, ProjectionSettings)
    return coords.settings


def flag_mask(coords: Coordinates, flag: str) -> np.ndarray:
    """Which rows carry ``flag`` in their ``ssp_flags`` label."""
    return np.array([flag in cell.split(";") for cell in coords.labels[COL_FLAGS].tolist()])


def indoor_instruments() -> Instruments:
    """The synthetic indoor circumplex as a project registers it: the object and its file hash."""
    path = INDOOR / "circumplex.toml"
    return Instruments(circumplexes=[(read_circumplex(path), hash_file(path))])


def read_indoor(instruments: Instruments) -> Survey:
    """Read the indoor survey and mapping with ``instruments`` as the workspace reads them."""
    mapping = _read_mapping(INDOOR / "mapping.toml", instruments=instruments)
    return _read_survey(
        INDOOR / "survey.csv",
        mapping,
        read_options=ReadOptions(),
        resolution=resolve_import_settings(),
        instruments=instruments,
    )


def assert_coordinates_equal(actual: Coordinates, expected: Coordinates) -> None:
    """Assert two ``Coordinates`` are equal value for value, dtype for dtype.

    ``xy`` must match exactly, NaN where ``expected`` has NaN; the labels must have the
    same names in the same order, each with the same dtype and values, and an object label
    the same Python type in every cell, so text read back as numpy ``str_`` or a pandas
    string fails; the circumplex, origin, settings (of the same model) and provenance
    must be equal.
    """
    assert actual.xy.dtype == expected.xy.dtype
    np.testing.assert_array_equal(actual.xy, expected.xy)
    assert list(actual.labels) == list(expected.labels)
    for name, values in expected.labels.items():
        got = actual.labels[name]
        assert got.dtype == values.dtype, name
        np.testing.assert_array_equal(got, values, err_msg=name)
        if values.dtype == object:
            assert [type(cell) for cell in got.tolist()] == [type(cell) for cell in values], name
    assert actual.circumplex == expected.circumplex
    assert actual.origin == expected.origin
    assert type(actual.settings) is type(expected.settings)
    assert actual.settings == expected.settings
    assert actual.provenance == expected.provenance


def assert_table_equal(actual: Table, expected: Table) -> None:
    """Assert two ``Table`` objects hold the same frame, dtypes included, and records.

    The frames must have the same columns in order, each of the same dtype, the same
    index, and exactly equal values with a null wherever ``expected`` has one; the
    names, the settings (of the same model), the provenance and the notes must be equal.
    """
    pd.testing.assert_frame_equal(actual.frame, expected.frame, check_exact=True)
    assert actual.name == expected.name
    assert type(actual.settings) is type(expected.settings)
    assert actual.settings == expected.settings
    assert actual.provenance == expected.provenance
    assert actual.notes == expected.notes
