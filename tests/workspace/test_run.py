"""Running an operation in a project: ``run`` re-opens a dataset, projects it and saves it."""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from soundscapy._model import COL_ANGLE_SET, COL_INCLUDED
from soundscapy.datasets import isd
from soundscapy.errors import (
    DataIntegrityError,
    DataReferenceError,
    ProjectFormatError,
    RunExistsError,
)
from soundscapy.instrument import read_circumplex
from soundscapy.projection.project import _project, project
from soundscapy.provenance import hash_file
from soundscapy.workspace import (
    add_dataset,
    init_project,
    open_dataset,
    read_coordinates,
    register_angle_set,
    register_circumplex,
    run,
    save_settings,
)
from soundscapy.workspace._store import read_project
from tests._helpers import (
    INDOOR,
    SYNTHETIC_TIERS,
    assert_coordinates_equal,
    csv_rows,
    medium_warning,
    project_files,
    projection_settings,
)

ISD_DIR = Path(isd.__file__).parent.parent / "_data" / "datasets" / "isd"
SUBSET_CSV = ISD_DIR / "subset-v1.0.csv"
ISD_MAPPING = ISD_DIR / "isd_mapping.toml"
INDOOR_FILE = INDOOR / "circumplex.toml"
SYNTHETIC_FILE = SYNTHETIC_TIERS / "1.toml"
TIERS_CSV = SYNTHETIC_TIERS / "survey.csv"
# settings.toml naming the registered synthetic set. Under it qaa (High) and qab (Medium)
# project with the set, qac (Low) and the uncovered qad and qae are excluded, and qab warns.
SYNTHETIC_OVERRIDES = {
    "projection.angles.default": "synthetic-tiers@1",
    "projection.angles.on_uncovered": "exclude",
    "projection.angles.on_low_confidence": "exclude",
}


@pytest.fixture
def root(tmp_path) -> Path:
    return init_project(tmp_path / "study")


def _add_isd(root: Path) -> None:
    add_dataset(root, "isd", SUBSET_CSV, ISD_MAPPING)


def _add_tiers_under_the_synthetic_set(root: Path) -> None:
    register_angle_set(root, SYNTHETIC_FILE)
    add_dataset(root, "tiers", TIERS_CSV, SYNTHETIC_TIERS / "mapping.toml")
    save_settings(root / "settings.toml", extends="sal-2026", overrides=SYNTHETIC_OVERRIDES)


def _edit_the_isd_raw_file(root: Path) -> None:
    """Change the isd dataset's raw file, so that opening the dataset raises DataIntegrityError."""
    with (root / "datasets" / "isd" / "raw" / SUBSET_CSV.name).open("ab") as handle:
        handle.write(b"\n")


def _angle_set_refs(coords) -> list:
    refs = coords.provenance["data_refs"]
    assert isinstance(refs, list)
    return [ref for ref in refs if ref["kind"] == "angle_set"]


# --- Running and saving --------------------------------------------------------------------------


def test_run_saves_the_projection_as_dataset_dash_operation(root):
    _add_isd(root)
    # The ISD subset's Mandarin rows project with medium-confidence angles.
    with medium_warning() as record:
        coords = run(root, "project", "isd")
    assert len(record) == 1
    assert record[0].filename == __file__  # the warning points at the caller's line
    assert sorted(read_project(root).runs) == ["isd-project", "isd-status"]
    assert_coordinates_equal(read_coordinates(root, "isd-project"), coords)
    assert coords.origin[0].dataset == "isd"


def test_a_rerun_uses_settings_toml_as_it_now_stands_and_never_reads_the_old_run(root):
    _add_isd(root)
    with medium_warning():
        first = run(root, "project", "isd")
    overrides = {"projection.angles.on_uncovered": "exclude"}
    save_settings(root / "settings.toml", extends="sal-2026", overrides=overrides)
    # The old run's sidecar is a record, never an input: the re-run does not need it.
    (root / "runs" / "isd-project" / "coordinates.json").unlink()
    with medium_warning():
        rerun = run(root, "project", "isd", overwrite=True)
    assert projection_settings(first).angles.on_uncovered == "error"
    assert first.provenance["overrides"] == {}
    assert projection_settings(rerun).angles.on_uncovered == "exclude"
    assert rerun.provenance["overrides"] == overrides
    assert_coordinates_equal(read_coordinates(root, "isd-project"), rerun)


def test_keywords_reach_the_projection_and_beat_settings_toml(root):
    _add_tiers_under_the_synthetic_set(root)
    # With the nominal angles no language is read, so nothing warns and nothing is excluded
    # for its language: every complete response projects, labelled "equal".
    coords = run(root, "project", "tiers", angles="equal", carry=["lang"])
    settings = projection_settings(coords)
    assert settings.angles.default == "equal"
    assert settings.angles.on_uncovered == "exclude"  # settings.toml's, which no keyword sets
    included = coords.labels[COL_INCLUDED]
    assert included.sum() == 9  # one of the ten responses is incomplete
    assert coords.labels[COL_ANGLE_SET][included].tolist() == ["equal"] * 9
    assert coords.labels["lang"].tolist() == [
        row["lang"] for row in csv_rows(TIERS_CSV.read_text("utf-8"))
    ]


def test_a_registered_set_named_in_settings_toml_is_used_and_recorded_by_its_file_hash(root):
    _add_tiers_under_the_synthetic_set(root)
    with medium_warning():
        coords = run(root, "project", "tiers")
    included = coords.labels[COL_INCLUDED]
    assert coords.labels[COL_ANGLE_SET][included].tolist() == ["synthetic-tiers@1"] * 3
    assert _angle_set_refs(coords) == [
        {
            "kind": "angle_set",
            "name": "synthetic-tiers",
            "version": "1",
            "hash": hash_file(SYNTHETIC_FILE),
        }
    ]


def test_an_indoor_dataset_runs_with_the_nominal_angles(root):
    register_circumplex(root, INDOOR_FILE)
    add_dataset(root, "indoor", INDOOR / "survey.csv", INDOOR / "mapping.toml")
    coords = run(root, "project", "indoor", angles="equal")
    assert coords.circumplex == read_circumplex(INDOOR_FILE)
    included = coords.labels[COL_INCLUDED]
    # r12 misses an attribute, so it is excluded and not projected.
    assert included.sum() == 11
    assert np.isfinite(coords.xy[included]).all()
    assert coords.origin[0].dataset == "indoor"
    assert_coordinates_equal(read_coordinates(root, "indoor-project"), coords)


def test_project_on_an_opened_dataset_equals_run_but_for_the_dataset_name_and_time(root):
    _add_tiers_under_the_synthetic_set(root)
    with medium_warning():
        expected = project(open_dataset(root, "tiers"))
    with medium_warning():
        actual = run(root, "project", "tiers")
    # Both apply settings.toml's [projection] section and the registered set.
    assert actual.provenance["overrides"] == SYNTHETIC_OVERRIDES
    assert [ref["hash"] for ref in _angle_set_refs(actual)] == [hash_file(SYNTHETIC_FILE)]
    # Outside run the origin names the raw file; inside it, the project's dataset.
    assert expected.origin[0].dataset == TIERS_CSV.name
    assert actual.origin[0].dataset == "tiers"
    segment = expected.origin[0].model_copy(update={"dataset": "tiers"})
    provenance = {**expected.provenance, "created_utc": actual.provenance["created_utc"]}
    renamed = dataclasses.replace(expected, origin=(segment,), provenance=provenance)
    assert_coordinates_equal(actual, renamed)


# --- Refused runs leave the project as it was ----------------------------------------------------


def test_an_unknown_operation_is_refused_listing_the_operations(root):
    _add_isd(root)
    before = project_files(root)
    with pytest.raises(DataReferenceError, match=re.escape("'density'")) as err:
        run(root, "density", "isd")
    assert "'project'" in str(err.value)
    assert project_files(root) == before


@pytest.mark.parametrize(
    ("keywords", "error", "named"),
    [
        pytest.param({}, RunExistsError, "'isd-project'", id="existing-run"),
        pytest.param({"name": "my run"}, ProjectFormatError, "'my run'", id="name-rule"),
    ],
)
def test_a_run_name_is_refused_before_the_dataset_is_opened(root, keywords, error, named):
    _add_isd(root)
    with medium_warning():
        run(root, "project", "isd")
    # Opening the dataset would now raise DataIntegrityError, so the refusal comes first.
    _edit_the_isd_raw_file(root)
    before = project_files(root)
    with pytest.raises(error, match=re.escape(named)):
        run(root, "project", "isd", **keywords)
    assert project_files(root) == before


def test_a_default_run_name_over_the_name_rules_length_asks_for_a_name(root):
    # add_dataset takes a dataset name of up to 57 characters, so that "<name>-status" keeps
    # to the 64 of every name; "<name>-project" is one character longer, 65.
    dataset = "a" * 57
    add_dataset(root, dataset, SUBSET_CSV, ISD_MAPPING)
    before = project_files(root)
    with pytest.raises(ProjectFormatError, match=re.escape("'<dataset>-<operation>'")) as err:
        run(root, "project", dataset)
    assert "would be 65 characters, over the 64 of every name" in str(err.value)
    assert err.value.hint == "pass name= to choose the run's name"
    assert project_files(root) == before
    with medium_warning():
        run(root, "project", dataset, name="long-project")
    assert sorted(read_project(root).runs) == [f"{dataset}-status", "long-project"]


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        pytest.param("angle", "equal", id="typo-of-angles"),
        pytest.param("on_scale_violation", "exclude", id="read-survey-keyword"),
    ],
)
def test_a_keyword_the_operation_does_not_take_is_refused_before_the_dataset_is_opened(
    root, keyword, value
):
    _add_isd(root)
    # Opening the dataset would now raise DataIntegrityError, so the refusal comes first.
    _edit_the_isd_raw_file(root)
    before = project_files(root)
    expected = f"run's operation 'project' takes no keyword {keyword!r}"
    with pytest.raises(TypeError, match=re.escape(expected)) as err:
        run(root, "project", "isd", **{keyword: value})
    # The message lists the keywords it takes: those of project().
    for taken in (
        "formulation",
        "angles",
        "on_uncovered",
        "on_low_confidence",
        "angle_sets",
        "settings",
        "carry",
        "profile",
    ):
        assert repr(taken) in str(err.value)
    assert project_files(root) == before


def test_an_edited_registered_set_named_in_settings_toml_stops_run_not_open_dataset(root):
    _add_tiers_under_the_synthetic_set(root)
    stored = root / "angle_sets" / "synthetic-tiers" / "1.toml"
    with stored.open("ab") as handle:
        handle.write(b"# edited\n")
    # The set is checked when the projection looks it up, not when the dataset is opened.
    open_dataset(root, "tiers")
    before = project_files(root)
    with pytest.raises(DataIntegrityError, match=re.escape(repr(str(stored)))):
        run(root, "project", "tiers")
    assert project_files(root) == before


def _keyword_only(function) -> set[str]:
    parameters = inspect.signature(function).parameters.values()
    return {param.name for param in parameters if param.kind is inspect.Parameter.KEYWORD_ONLY}


def test_run_takes_exactly_the_keywords_of_project(tmp_path):
    keywords = _keyword_only(project)
    # project()'s body, which run calls, takes the same keywords and the dataset's name.
    assert _keyword_only(_project) - {"dataset"} == keywords
    # run takes each one: it goes on to read the project, which this folder is not.
    for keyword in sorted(keywords):
        given: dict[str, Any] = {keyword: "unchecked"}  # no value is checked before the read
        with pytest.raises(ProjectFormatError, match="is not a soundscapy project"):
            run(tmp_path, "project", "isd", **given)
    # And no other: the refusal of another lists the ones it takes.
    with pytest.raises(TypeError, match=re.escape("takes no keyword 'other'")) as err:
        run(tmp_path, "project", "isd", other="unchecked")
    taken = str(err.value).rpartition("it takes ")[2]
    assert set(re.findall(r"'(\w+)'", taken)) == keywords
