"""project: a survey projected into Coordinates; named angle sets are in test_project_languages."""

from __future__ import annotations

import dataclasses
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from soundscapy._model import COL_ANGLE_SET, COL_INCLUDED, COL_REASONS, COL_RESPONSE_ID
from soundscapy.distribution.coordinates import n, n_valid, valid_mask
from soundscapy.errors import DataReferenceError, FormulationError, MappingError, SettingsError
from soundscapy.instrument import circumplex
from soundscapy.instrument.angles import AngleSelection, AngleSetRef
from soundscapy.projection.project import ProjectionSettings, project
from soundscapy.provenance import hash_json
from soundscapy.survey.read import read_survey
from tests._helpers import ISD_FEATURES, ISD_MAPPING_CARRY, indoor_instruments, read_indoor

FIXTURES = Path(__file__).parent / "fixtures"
MAPPING = FIXTURES / "mapping.toml"
MAPPING_1_7 = FIXTURES / "mapping_1_7.toml"
HAND_CSV = FIXTURES / "hand_values.csv"
SCALE_1_7_CSV = FIXTURES / "scale_1_7.csv"
ORDER_CSV = FIXTURES / "order.csv"
CARRY_CSV = FIXTURES / "carry.csv"
CARRY_MAPPING = FIXTURES / "carry_mapping.toml"

# The two ISO/TS 12913-3:2019 hand values, derived in closed form (spec section 7.2).
HAND_XY = np.array(
    [
        [math.sqrt(2) - 1, 0.0],
        [1.5 - 1 / math.sqrt(2), 0.5 - 1 / math.sqrt(2)],
    ]
)


def test_hand_values_iso2019(hand_survey):
    coords = project(hand_survey, formulation="iso2019", angles="equal")
    # 1e-12: float64 sums of 8 terms against the closed form, as the kernel's tests.
    np.testing.assert_allclose(coords.xy[:2], HAND_XY, rtol=0, atol=1e-12)


def test_default_is_canonical_under_the_default_profile(hand_survey):
    coords = project(hand_survey)
    assert isinstance(coords.settings, ProjectionSettings)
    assert coords.settings.formulation == "canonical"
    # The recorded settings are the resolved model: the profile's satp@1.5, not the
    # model default "equal".
    satp = AngleSelection(default=AngleSetRef(name="satp", version="1.5"))
    assert coords.settings == ProjectionSettings(angles=satp)
    assert ProjectionSettings().angles.default == "equal"


def test_canonical_with_equal_angles_gives_the_iso2019_values(hand_survey):
    coords = project(hand_survey, angles="equal")
    assert isinstance(coords.settings, ProjectionSettings)
    assert coords.settings.formulation == "canonical"
    # 1e-12: canonical equals iso2019 at 45 degrees on 1..5 up to float64 rounding.
    np.testing.assert_allclose(coords.xy[:2], HAND_XY, rtol=0, atol=1e-12)


def test_excluded_row_is_nan_and_has_no_angle_set(hand_survey):
    coords = project(hand_survey, angles="equal")
    assert np.isnan(coords.xy[2]).all()
    assert coords.labels[COL_INCLUDED].tolist() == [True, True, False]
    assert coords.labels[COL_REASONS].tolist() == ["", "", "incomplete_attributes"]
    assert coords.labels[COL_ANGLE_SET].tolist() == ["equal", "equal", ""]


def test_labels_in_column_order(hand_survey):
    coords = project(hand_survey)
    assert list(coords.labels) == [
        "ssp_response_id",
        "ssp_included",
        "ssp_reasons",
        "ssp_flags",
        "ssp_language",
        "ssp_angle_set",
    ]
    assert coords.labels[COL_RESPONSE_ID].tolist() == ["h1", "h2", "h3"]
    assert coords.labels["ssp_language"].tolist() == ["eng"] * 3


def test_survey_is_unchanged(hand_survey):
    before = {
        "scores": hand_survey.scores["attributes"].copy(),
        "response_id": hand_survey.response_id.copy(),
        "language": hand_survey.language.copy(),
        "included": hand_survey.status.included.copy(),
        "reasons": hand_survey.status.reasons,
        "provenance": dict(hand_survey.provenance),
    }
    project(hand_survey)
    np.testing.assert_array_equal(hand_survey.scores["attributes"], before["scores"])
    np.testing.assert_array_equal(hand_survey.response_id, before["response_id"])
    np.testing.assert_array_equal(hand_survey.language, before["language"])
    np.testing.assert_array_equal(hand_survey.status.included, before["included"])
    assert hand_survey.status.reasons == before["reasons"]
    assert hand_survey.provenance == before["provenance"]


def test_project_uses_the_declared_scale():
    survey = read_survey(SCALE_1_7_CSV, MAPPING_1_7)
    coords = project(survey, angles="equal")
    # abs=1e-12: closed form x = 2 / (2 + 2*sqrt(2)) = sqrt(2) - 1 on the 1..7 scale; the
    # circumplex's 1..5 scale would give 3 / (2 + 2*sqrt(2)) = 0.6213.
    assert coords.xy[0, 0] == pytest.approx(math.sqrt(2) - 1, abs=1e-12)
    assert coords.xy[0, 1] == pytest.approx(0.0, abs=1e-12)  # closed form
    assert coords.origin[0].effective_scale == survey.mapping.groups.attributes.scale
    with pytest.raises(FormulationError):
        project(survey, formulation="iso2019", angles="equal")


@pytest.mark.parametrize("angles", ["satp@1.5", "aletta-2024@1"])
def test_project_accepts_the_shipped_angle_sets(hand_survey, angles):
    coords = project(hand_survey, angles=angles)
    assert coords.labels[COL_ANGLE_SET].tolist() == [angles, angles, ""]
    assert coords.origin[0].angle_sets == (angles,)


@pytest.mark.parametrize("angles", ["nope@1", "satp"])
def test_project_rejects_an_unknown_angle_set(hand_survey, angles):
    with pytest.raises(DataReferenceError) as info:
        project(hand_survey, angles=angles)
    assert "satp@1.5" in str(info.value)  # the shipped sets are listed


def test_project_accepts_aletta2024(hand_survey):
    coords = project(hand_survey, formulation="aletta2024", angles="equal")
    assert isinstance(coords.settings, ProjectionSettings)
    assert coords.settings.formulation == "aletta2024"
    # 1e-12: aletta2024 equals iso2019 at 45 degrees on 1..5 up to float64 rounding.
    np.testing.assert_allclose(coords.xy[:2], HAND_XY, rtol=0, atol=1e-12)


@pytest.mark.parametrize("formulation", ["nope", "iso", 3])
def test_project_rejects_unknown_formulation(hand_survey, formulation):
    with pytest.raises(SettingsError) as info:
        project(hand_survey, formulation=formulation)
    assert type(info.value) is SettingsError
    assert "formulation" in str(info.value)
    assert '"canonical"' in str(info.value)
    assert '"iso2019"' in str(info.value)
    assert '"aletta2024"' in str(info.value)
    assert "validation error" not in str(info.value)


def test_project_rejects_angles_of_another_type(hand_survey):
    with pytest.raises(SettingsError, match="angles"):
        project(hand_survey, angles=45)  # ty: ignore[invalid-argument-type]  # deliberate: exercises the runtime SettingsError


def test_angle_selection_equals_equal(hand_survey):
    by_name = project(hand_survey, angles="equal")
    # A bare AngleSelection() sets nothing, so it would leave the profile's set in place.
    by_model = project(hand_survey, angles=AngleSelection(default="equal"))
    np.testing.assert_array_equal(by_model.xy, by_name.xy)
    assert by_model.settings == by_name.settings
    assert by_model.provenance["settings_hash"] == hash_json(by_model.settings)


def test_settings_and_provenance(hand_survey):
    coords = project(hand_survey, formulation="iso2019", angles="equal")
    assert coords.settings == ProjectionSettings(formulation="iso2019")
    prov = coords.provenance
    assert prov["operation"] == "project"
    assert prov["settings_hash"] == hash_json(coords.settings)
    for key in (
        "input_hash",
        "mapping_hash",
        "response_id_source",
        "read",
        "id_columns",
        "response_id_columns",
        "response_key_blank_ok",
    ):
        assert prov[key] == hand_survey.provenance[key], key
    # The survey's refs come first; a named angle set would follow them, "equal" adds none.
    assert prov["data_refs"] == hand_survey.provenance["data_refs"]
    assert coords.circumplex == circumplex("iso-12913-outdoor", "1")


def test_project_uses_the_circumplex_the_survey_carries():
    # The indoor instrument does not ship, so no lookup by the mapping's instrument name
    # could find it: the projection takes it from the survey.
    survey = read_indoor(indoor_instruments())
    coords = project(survey, angles="equal")
    assert coords.circumplex == survey.circumplex
    assert list(coords.to_frame().columns[-2:]) == ["ssp_Comfort", "ssp_Content"]
    assert n_valid(coords) == 11
    with pytest.raises(DataReferenceError, match="indoor-test"):
        circumplex("indoor-test", "1")


def test_origin_segment(hand_survey):
    coords = project(hand_survey, angles="equal")
    (segment,) = coords.origin
    assert segment.kind == "survey"
    assert segment.dataset == "hand_values.csv"
    assert segment.n == 3
    assert segment.input_hash == hand_survey.provenance["input_hash"]
    assert segment.mapping_hash == hand_survey.provenance["mapping_hash"]
    assert segment.angle_sets == ("equal",)
    assert segment.settings_hash == hash_json(coords.settings)


def test_all_rows_excluded_projects_nothing(tmp_path):
    path = tmp_path / "blank.csv"
    lines = HAND_CSV.read_text(encoding="utf-8").splitlines()
    # Row h3 has a blank attribute; two copies of it with new ids exclude every row.
    rows = [lines[3], lines[3].replace("h3", "h4", 1)]
    path.write_text("\n".join([lines[0], *rows]) + "\n", encoding="utf-8")
    coords = project(read_survey(path, MAPPING))
    assert coords.xy.shape == (2, 2)
    assert np.isnan(coords.xy).all()
    assert n_valid(coords) == 0
    assert coords.labels[COL_ANGLE_SET].tolist() == ["", ""]
    assert coords.origin[0].angle_sets == ()


# Each example writes and reads a file: no deadline, and 25 of the 5040 permutations.
@settings(deadline=None, max_examples=25)
@given(st.permutations(range(7)))
def test_project_row_order_invariance(perm):
    lines = ORDER_CSV.read_text(encoding="utf-8").splitlines()
    header, rows = lines[0], lines[1:]
    assert len(rows) == 7
    base = project(read_survey(ORDER_CSV, MAPPING))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "permuted.csv"
        permuted = [rows[i] for i in perm]
        path.write_text("\n".join([header, *permuted]) + "\n", encoding="utf-8")
        coords = project(read_survey(path, MAPPING))
    index = np.asarray(perm)
    for column in (COL_RESPONSE_ID, COL_INCLUDED, COL_REASONS):
        np.testing.assert_array_equal(coords.labels[column], base.labels[column][index])
    np.testing.assert_array_equal(coords.xy, base.xy[index])


# --- the ISD subset ----------------------------------------------------------------------------


def test_subset_counts(isd_coords):
    assert isd_coords.n() == n(isd_coords) == 1552
    assert isd_coords.n_valid() == n_valid(isd_coords) == 1536
    mask = valid_mask(isd_coords)
    assert int(mask.sum()) == 1536
    assert not mask[~isd_coords.labels[COL_INCLUDED]].any()
    np.testing.assert_array_equal(isd_coords.valid_mask(), mask)


def test_subset_square_bounds(isd_coords):
    for v in (isd_coords.xy[:, 0], isd_coords.xy[:, 1]):
        finite = v[np.isfinite(v)]
        assert finite.size == 1536
        # spec §7.1 square-bound tolerance: float rounding of sums of 8 terms can put |x|
        # one ulp above 1, depending on the summation order
        assert (np.abs(finite) <= 1 + 1e-12).all()


def test_subset_labels_carry_the_id_columns(isd_coords):
    assert list(isd_coords.labels)[6:10] == ["LocationID", "SessionID", "GroupID", "RecordID"]
    assert list(isd_coords.labels)[10:] == [*ISD_MAPPING_CARRY, *ISD_FEATURES]


# --- carried columns (spec 6.9.2) ----------------------------------------------------------------


@pytest.fixture(scope="module")
def carry_survey():
    return read_survey(CARRY_CSV, CARRY_MAPPING)


def test_project_carries_mapping_columns(carry_survey):
    coords = project(carry_survey)
    assert list(coords.labels)[-2:] == ["Site", "start_time"]
    # Verbatim cell text: padding kept, a blank cell is "".
    assert coords.labels["start_time"].tolist() == [" 2019-05-02 11:40 ", "2019-05-02 11:41", ""]
    assert coords.labels["start_time"].dtype == np.object_


def test_project_carry_keyword_adds(carry_survey):
    coords = project(carry_survey, carry=["Survey_Version", "start_time"])
    assert list(coords.labels)[-3:] == ["Site", "start_time", "Survey_Version"]
    assert coords.labels["Survey_Version"].tolist() == ["v1", "", "v2"]
    assert list(project(carry_survey, carry=["start_time"]).labels) == list(
        project(carry_survey).labels
    )
    assert project(carry_survey, carry=["start_time"]).settings == project(carry_survey).settings


def test_project_carry_rejects_a_bare_string(carry_survey):
    with pytest.raises(TypeError, match="carry"):
        project(carry_survey, carry="start_time")


def test_project_carry_unknown_column_raises(carry_survey):
    with pytest.raises(MappingError, match="'nope'") as info:
        project(carry_survey, carry=["nope"])
    assert "Survey_Version" in str(info.value)  # the data's columns are listed


def test_project_carry_label_column_raises(carry_survey):
    with pytest.raises(MappingError, match="'Site'"):
        project(carry_survey, carry=["Site"])


def test_split_by_carried_column(carry_survey):
    parts = project(carry_survey).split("start_time")
    assert list(parts) == ["", " 2019-05-02 11:40 ", "2019-05-02 11:41"]
    assert [n(part) for part in parts.values()] == [1, 1, 1]


def test_provenance_carries_quality_skipped(carry_survey):
    coords = project(carry_survey)
    assert coords.provenance["quality_skipped"] == carry_survey.provenance["quality_skipped"]
    assert coords.provenance["quality_skipped"] == [
        "no_consent",
        "test_response",
        "paper_input",
        "under_age",
    ]


def test_coordinates_is_frozen(hand_survey):
    coords = project(hand_survey)
    with pytest.raises(dataclasses.FrozenInstanceError):
        coords.xy = np.zeros((3, 2))  # ty: ignore[invalid-assignment]  # deliberate: exercises frozen=True
