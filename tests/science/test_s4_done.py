"""The S4 done-when (spec 9, row S4): the project directory, its runs and context tables.

It repeats assertions made elsewhere on purpose: ``uv run pytest tests/science/test_s4_done.py``
is the one command that shows the slice is done, as ``test_s3_done.py`` does for S3.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from soundscapy import AngleSetRef, ProjectionSettings, join_context, project
from soundscapy.errors import DataIntegrityError, OutputFileLockedError, ScaleViolationError
from soundscapy.instrument import read_circumplex
from soundscapy.provenance import hash_file
from soundscapy.survey.context import ContextJoinSettings
from soundscapy.survey.read import ImportSettings
from soundscapy.workspace import (
    add_dataset,
    add_table,
    context_table,
    init_project,
    open_dataset,
    read_coordinates,
    read_run,
    register_circumplex,
    run,
    save_run,
    save_settings,
)
from tests._helpers import INDOOR, assert_coordinates_equal, medium_warning, project_files

if TYPE_CHECKING:
    from pathlib import Path

    from soundscapy import Survey, SurveyMapping

pytestmark = pytest.mark.science

INDOOR_FILE = INDOOR / "circumplex.toml"
# The location left out of the location table, so some responses have no row in it.
LEFT_OUT = "TateModern"


@pytest.fixture(scope="module")
def isd_export(tmp_path_factory, isd_survey) -> tuple[Path, SurveyMapping]:
    """The bundled ISD subset as a survey export on disk, with the mapping it was read with.

    ``survey.data`` holds every column of the file as text, so writing it out gives an
    export that reads back to the same 1552 responses. Its line ends are LF on every system.
    """
    path = tmp_path_factory.mktemp("export") / "isd.csv"
    isd_survey.data.to_csv(path, index=False, lineterminator="\n")
    return path, isd_survey.mapping


@pytest.fixture
def root(tmp_path) -> Path:
    return init_project(tmp_path / "study")


def _add_isd(root: Path, isd_export: tuple[Path, SurveyMapping]) -> Survey:
    source, mapping = isd_export
    return add_dataset(root, "isd", source, mapping)


def _profile_id(provenance) -> str:
    return provenance["profile"]["id"]


def _site_numbers(survey: Survey) -> dict[str, str]:
    """Number every location of ``survey`` but ``LEFT_OUT``, as the table's text cells."""
    locations = sorted(set(survey.ids["location"].tolist()) - {LEFT_OUT})
    return {location: str(i) for i, location in enumerate(locations)}


def _sites(tmp_path: Path, survey: Survey) -> Path:
    """Write the location table of ``_site_numbers``, keyed by the ISD's location column."""
    path = tmp_path / "sites.csv"
    rows = (f"{location},{number}" for location, number in _site_numbers(survey).items())
    path.write_text("\n".join(["LocationID,site_number", *rows]) + "\n", encoding="utf-8")
    return path


def test_reading_a_saved_run_back_gives_identical_coordinates(root, isd_export):
    # Init, add, project, save, then reopening and reading the run gives identical
    # coordinates.
    survey = _add_isd(root, isd_export)
    with medium_warning():  # the default angle set flags the subset's Mandarin rows
        coords = project(survey)
    save_run(root, "isd-coordinates", coords)
    assert np.isnan(coords.xy).any()  # the excluded rows, which must come back as NaN
    assert_coordinates_equal(read_coordinates(root, "isd-coordinates"), coords)


def test_a_rerun_uses_the_current_settings_and_never_the_old_sidecar(root, isd_export):
    # Re-running uses current settings and never the old sidecar.
    _add_isd(root, isd_export)
    with medium_warning():
        first = run(root, "project", "isd")
    overrides = {"projection.angles.default": "equal"}
    save_settings(root / "settings.toml", extends="sal-2026", overrides=overrides)
    # A re-run that read the old sidecar as an input would fail on this.
    (root / "runs" / "isd-project" / "coordinates.json").write_text("not a sidecar", "utf-8")
    rerun = run(root, "project", "isd", overwrite=True)
    assert first.settings == ProjectionSettings(
        angles={"default": AngleSetRef(name="satp", version="1.5")}
    )
    assert rerun.settings == ProjectionSettings(angles={"default": "equal"})
    assert rerun.provenance["overrides"] == overrides
    assert not np.array_equal(rerun.xy, first.xy, equal_nan=True)
    assert_coordinates_equal(read_coordinates(root, "isd-project"), rerun)


def test_a_tampered_raw_file_raises(root, isd_export):
    # Tampered raw raises.
    source, _ = isd_export
    _add_isd(root, isd_export)
    raw = root / "datasets" / "isd" / "raw" / "isd.csv"
    # CRLF line ends, as a git checkout without the project's .gitattributes would write:
    # the file still reads to the same responses, so only its hash shows the change.
    raw.write_bytes(raw.read_bytes().replace(b"\n", b"\r\n"))
    for reopen in (lambda: open_dataset(root, "isd"), lambda: run(root, "project", "isd")):
        with pytest.raises(DataIntegrityError, match=re.escape(repr(str(raw)))) as err:
            reopen()
        assert hash_file(raw) in str(err.value)
        assert hash_file(source) in str(err.value)


def test_each_sidecar_validates_back_into_its_settings_model(root, isd_export, tmp_path):
    # Each sidecar validates back into its settings model (read_coordinates into
    # ProjectionSettings).
    survey = _add_isd(root, isd_export)
    with medium_warning():
        coords = run(root, "project", "isd")
    joined = join_context(survey, _sites(tmp_path, survey), "location")
    save_run(root, "isd-location", joined)
    saved = {
        "isd-status": (ImportSettings, survey.settings),
        "isd-project": (ProjectionSettings, coords.settings),
        "isd-location": (ContextJoinSettings, ContextJoinSettings(level="location")),
    }
    for name, (model, settings) in saved.items():
        back = read_run(root, name).settings
        assert type(back) is model, name
        assert back == settings, name
    rebuilt = read_coordinates(root, "isd-project").settings
    assert type(rebuilt) is ProjectionSettings
    assert rebuilt == coords.settings


def test_a_location_table_joins_without_changing_the_row_count(root, isd_export, tmp_path):
    # A location table joins without changing the row count.
    survey = _add_isd(root, isd_export)
    add_table(root, "isd", "location", _sites(tmp_path, survey))
    sites = context_table(root, "isd", "location")
    reopened = open_dataset(root, "isd")
    with medium_warning():
        coords = project(reopened)
    locations = survey.ids["location"].tolist()
    assert LEFT_OUT in locations  # so some responses have no row in the table
    numbers = _site_numbers(survey)
    expected = [numbers.get(location) for location in locations]
    for data in (reopened, coords):
        joined = join_context(data, sites, "location").frame
        assert len(joined) == survey.n() == 1552
        assert joined["response_id"].tolist() == survey.response_id.tolist()
        assert joined["LocationID"].tolist() == locations
        got = [None if pd.isna(cell) else cell for cell in joined["site_number"].tolist()]
        assert got == expected


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param("scale_violation", id="refused-before-writing"),
        pytest.param(
            "manifest_read_only",
            id="refused-at-the-commit",
            marks=pytest.mark.skipif(
                hasattr(os, "geteuid") and os.geteuid() == 0,
                reason="root may write a read-only file",
            ),
        ),
    ],
)
def test_a_failed_add_dataset_leaves_the_project_unchanged(
    root, isd_export, isd_survey, tmp_path, failure
):
    # A failed add_dataset leaves the project unchanged.
    _add_isd(root, isd_export)
    source, mapping = isd_export
    manifest = root / "manifest.json"
    error: type[Exception] = OutputFileLockedError
    if failure == "scale_violation":
        # One calm score of 7 on the 1 to 5 scale, which settings.toml does not exclude.
        data = isd_survey.data.copy()
        data.loc[data.index[0], "calm"] = "7"
        source = tmp_path / "violating.csv"
        data.to_csv(source, index=False, lineterminator="\n")
        error = ScaleViolationError
    before = project_files(root)
    if failure == "manifest_read_only":
        # The raw copy, mapping, record and status run are moved in before the manifest is
        # replaced, so this failure comes after the project's files have changed.
        manifest.chmod(0o444)  # read-only; on Windows this sets the read-only attribute
    try:
        with pytest.raises(error):
            add_dataset(root, "second", source, mapping)
    finally:
        manifest.chmod(0o644)
    assert project_files(root) == before


def test_an_extends_edit_changes_the_reruns_recorded_profile(root, isd_export):
    # An extends edit changes the re-run's recorded profile.
    _add_isd(root, isd_export)
    with medium_warning():
        first = run(root, "project", "isd")
    save_settings(root / "settings.toml", extends="iso-12913-3-2019", overrides={})
    rerun = run(root, "project", "isd", overwrite=True)
    assert _profile_id(first.provenance) == "sal-2026"
    assert _profile_id(rerun.provenance) == "iso-12913-3-2019"
    assert "profile_inherited" not in rerun.provenance
    assert rerun.provenance["overrides"] == {}
    assert rerun.settings == ProjectionSettings(formulation="iso2019", angles={"default": "equal"})


def test_a_changed_registered_circumplex_stops_open_dataset_not_read_coordinates(root):
    # A changed registered circumplex raises on open_dataset while read_coordinates still
    # rebuilds the saved run.
    register_circumplex(root, INDOOR_FILE)
    add_dataset(root, "indoor", INDOOR / "survey.csv", INDOOR / "mapping.toml")
    coords = run(root, "project", "indoor", angles="equal")
    assert coords.circumplex == read_circumplex(INDOOR_FILE)
    registered = root / "circumplexes" / "indoor-test" / "1.toml"
    with registered.open("ab") as handle:
        handle.write(b"# edited after registering\n")
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(registered)))) as err:
        open_dataset(root, "indoor")
    assert hash_file(registered) in str(err.value)
    assert hash_file(INDOOR_FILE) in str(err.value)
    assert_coordinates_equal(read_coordinates(root, "indoor-project"), coords)
