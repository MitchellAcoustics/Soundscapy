"""Profiles, settings files and the one settings-resolution rule (spec 6.3.4)."""

from __future__ import annotations

import re
from types import MappingProxyType

import pytest

from soundscapy import _data
from soundscapy._model import _UNSET, FrozenModel, merge_settings
from soundscapy.errors import DataReferenceError, ProfileConstraintError, SettingsError
from soundscapy.instrument.angles import AngleSelection, AngleSetRef
from soundscapy.profiles import (
    SECTIONS,
    ProfileHeader,
    ProfileRef,
    _freeze,
    _thaw,
    list_profiles,
    read_profile,
    read_settings_file,
    resolve_settings,
)
from soundscapy.projection.project import ProjectionSettings
from tests._helpers import write_text

_PROFILES = ("iso-12913-3-2019@1", "iso-12913-3-2024@1", "sal-2026@1")
_SATP = AngleSetRef(name="satp", version="1.5")


class _Inner(FrozenModel):
    depth: int = 0


class _Toy(FrozenModel):
    a: int = 0
    b: str = "x"
    inner: _Inner = _Inner()


def _toy(**kwargs):
    kwargs.setdefault("keywords", {})
    return resolve_settings(_Toy, "describe", **kwargs)


def _projection(**kwargs):
    kwargs.setdefault("keywords", {})
    return resolve_settings(ProjectionSettings, "projection", **kwargs)


# --- The shipped profiles -------------------------------------------------------------------------


def test_list_profiles_is_sorted_labels():
    assert list_profiles() == _PROFILES


def test_shipped_profiles_validate_and_pin():
    for label in _PROFILES:
        header, sections, digest = read_profile(label)
        ident, version = label.split("@")
        assert (header.id, header.version, header.label) == (ident, version, label)
        assert digest == _data.pin(f"profiles/{ident}/{version}.toml")
        assert header.citation.citation
        assert set(sections) <= set(SECTIONS)
        merge_settings(ProjectionSettings, [sections["projection"]], context=label)


def test_shipped_profile_contents():
    sal = _projection(profile="sal-2026")
    assert sal.settings == ProjectionSettings(angles=AngleSelection(default=_SATP))
    assert sal.profile == ProfileRef(
        id="sal-2026", version="1", hash=_data.pin("profiles/sal-2026/1.toml")
    )
    assert _projection(profile="iso-12913-3-2019").settings.formulation == "iso2019"
    assert _projection(profile="iso-12913-3-2024").settings.formulation == "canonical"
    header_2019, sections_2019, _ = read_profile("iso-12913-3-2019")
    header_2024, sections_2024, _ = read_profile("iso-12913-3-2024")
    assert (
        set(header_2019.locked)
        == set(header_2024.locked)
        == {
            "projection.formulation",
            "projection.angles.default",
            "projection.angles.per_language",
            "item_statistics.dispersion",
        }
    )
    assert sections_2019["item_statistics"] == {"dispersion": "range"}
    assert sections_2024["item_statistics"] == {"dispersion": "iqr"}
    assert "interpretation pending the owner's check of the text" in header_2024.notes
    header_sal, sections_sal, _ = read_profile("sal-2026")
    assert header_sal.locked == ()
    assert sections_sal["item_statistics"] == {"dispersion": "iqr"}
    assert "satp@1.5" in header_sal.notes


def test_read_profile_gives_a_fresh_copy_and_keeps_arrays():
    # The cached profile is frozen (tables become mapping proxies, arrays tuples); each
    # read copies it back, so a caller's edits never reach the next read.
    _, sections, _ = read_profile("sal-2026")
    sections["projection"]["formulation"] = "edited"
    assert read_profile("sal-2026")[1]["projection"]["formulation"] == "canonical"
    frozen = _freeze({"a": [1, {"b": [2]}]})
    assert isinstance(frozen, MappingProxyType)
    assert frozen["a"] == (1, MappingProxyType({"b": (2,)}))
    assert _thaw(frozen) == {"a": [1, {"b": [2]}]}


def test_bare_id_means_latest_and_full_label_is_exact():
    assert _projection(profile="sal-2026").profile.version == "1"
    assert _projection(profile="sal-2026@1").profile.label == "sal-2026@1"


@pytest.mark.parametrize("bad", ["x@1", "x", "sal-2026@9"])
def test_unknown_profile_lists_the_shipped_ones(bad):
    with pytest.raises(DataReferenceError, match=re.escape(str(list(_PROFILES)))):
        _projection(profile=bad)


# --- Precedence, rank by rank ---------------------------------------------------------------------


def test_default_profile_is_sal_2026():
    resolved = _projection()
    assert resolved.profile.label == "sal-2026@1"
    assert resolved.profile_inherited is None
    assert resolved.overrides == {}


def test_profile_section_beats_model_default():
    assert ProjectionSettings().angles.default == "equal"
    assert _projection().settings.angles.default == _SATP


def test_ranks_file_settings_keyword(tmp_path):
    path = write_text(tmp_path, 'extends = "sal-2026"\n[describe]\na = 1\nb = "file"\n')
    assert _toy().settings == _Toy()  # no [describe] section: the model default
    assert _toy(settings=path).settings == _Toy(a=1, b="file")
    assert _toy(settings=path, keywords={"a": 3}).settings == _Toy(a=3, b="file")
    assert _toy(settings={"a": 2}).settings == _Toy(a=2)
    assert _toy(settings=_Toy(a=2), keywords={"a": 3, "b": _UNSET}).settings == _Toy(a=3)
    assert _toy(keywords={"a": _UNSET, "b": _UNSET}).settings == _Toy()


def test_nested_layers_merge_leaf_by_leaf():
    resolved = _projection(settings={"angles": {"on_uncovered": "exclude"}})
    assert resolved.settings.angles == AngleSelection(default=_SATP, on_uncovered="exclude")
    assert resolved.overrides == {"projection.angles.on_uncovered": "exclude"}


def test_passed_model_contributes_only_set_fields():
    resolved = _projection(settings=ProjectionSettings())
    assert resolved.settings.angles.default == _SATP
    assert resolved.overrides == {}


def test_merged_result_validates_once_with_the_field_path():
    with pytest.raises(SettingsError, match="formulation"):
        _projection(keywords={"formulation": "nope"})
    with pytest.raises(SettingsError, match=re.escape("inner.depth")):
        _toy(settings={"inner": {"depth": "deep"}})


# --- Overrides ------------------------------------------------------------------------------------


def test_overrides_are_the_diff_against_the_profile():
    assert _projection(keywords={"angles": {"default": "equal"}}).overrides == {
        "projection.angles.default": "equal"
    }
    first = _projection(keywords={"formulation": "aletta2024"})
    assert first.overrides == {"projection.formulation": "aletta2024"}
    again = _projection(settings=first.settings)
    assert again.settings == first.settings
    assert again.overrides == first.overrides
    same = _projection(settings=_projection().settings)
    assert same.overrides == {}


# --- Locked fields --------------------------------------------------------------------------------


def test_locked_formulation_is_refused_with_a_suggestion():
    with pytest.raises(ProfileConstraintError, match=re.escape("projection.formulation")) as info:
        _projection(profile="iso-12913-3-2019", keywords={"formulation": "canonical"})
    assert 'profile="sal-2026"' in str(info.value)
    with pytest.raises(ProfileConstraintError, match=re.escape("projection.formulation")):
        _projection(profile="iso-12913-3-2024", keywords={"formulation": "aletta2024"})


def test_locked_angle_default_is_refused():
    with pytest.raises(ProfileConstraintError, match=re.escape("projection.angles.default")):
        _projection(profile="iso-12913-3-2019", keywords={"angles": {"default": "satp@1.5"}})


def test_locked_value_equal_to_the_profile_passes():
    resolved = _projection(profile="iso-12913-3-2019", keywords={"angles": {"default": "equal"}})
    assert resolved.settings.angles.default == "equal"
    assert resolved.overrides == {}


def test_locked_table_is_locked_as_a_whole():
    with pytest.raises(ProfileConstraintError, match=re.escape("projection.angles.per_language")):
        _projection(
            profile="iso-12913-3-2019",
            keywords={"angles": {"per_language": {"cmn": "aletta-2024@1"}}},
        )


def test_unlocked_profile_records_the_override():
    resolved = _projection(profile="sal-2026", keywords={"formulation": "aletta2024"})
    assert resolved.settings.formulation == "aletta2024"
    assert resolved.overrides == {"projection.formulation": "aletta2024"}


def test_unlocked_field_under_a_locked_profile_is_an_override():
    resolved = _projection(
        profile="iso-12913-3-2019", keywords={"angles": {"on_uncovered": "exclude"}}
    )
    assert resolved.overrides == {"projection.angles.on_uncovered": "exclude"}


# --- Inherited profiles ---------------------------------------------------------------------------


def test_inherited_profile_is_the_base_when_none_is_given():
    inherited = _projection(profile="iso-12913-3-2019").profile
    resolved = _projection(inherited=inherited)
    assert resolved.profile == inherited
    assert resolved.profile_inherited is None
    assert resolved.settings.formulation == "iso2019"
    as_mapping = _projection(inherited=inherited.model_dump())
    assert as_mapping.profile == inherited


def test_explicit_profile_replaces_and_records_the_inherited_one():
    inherited = _projection(profile="iso-12913-3-2019").profile
    resolved = _projection(profile="sal-2026", inherited=inherited)
    assert resolved.profile.label == "sal-2026@1"
    assert resolved.profile_inherited == inherited
    assert resolved.overrides == {}
    same = _projection(profile="iso-12913-3-2019", inherited=inherited)
    assert same.profile_inherited is None


def test_settings_file_extends_outranks_the_inherited_profile(tmp_path):
    # Spec 11.4: an explicit file's extends ranks with an explicit profile, above the
    # profile the input recorded; the replaced one is recorded as inherited.
    inherited = _projection(profile="iso-12913-3-2019").profile
    path = write_text(tmp_path, 'extends = "sal-2026"\n')
    resolved = _projection(settings=path, inherited=inherited)
    assert resolved.profile.label == "sal-2026@1"
    assert resolved.profile_inherited == inherited
    assert resolved.settings.formulation == "canonical"


# --- Settings files -------------------------------------------------------------------------------


def test_settings_file_extends_names_the_base(tmp_path):
    path = write_text(
        tmp_path, 'extends = "iso-12913-3-2019"\n[projection]\nformulation = "iso2019"\n'
    )
    assert read_settings_file(path) == (
        "iso-12913-3-2019",
        {"projection": {"formulation": "iso2019"}},
    )
    resolved = _projection(settings=path)
    assert resolved.profile.label == "iso-12913-3-2019@1"
    assert resolved.settings.formulation == "iso2019"
    assert resolved.overrides == {}


def test_settings_file_without_extends_lists_profiles_and_names_save_settings(tmp_path):
    path = write_text(tmp_path, '[projection]\nformulation = "iso2019"\n')
    with pytest.raises(SettingsError, match="extends") as info:
        read_settings_file(path)
    message = str(info.value)
    assert all(label in message for label in _PROFILES)
    assert "save_settings" in message


def test_settings_file_unknown_section_is_refused(tmp_path):
    path = write_text(tmp_path, 'extends = "sal-2026"\n[projektion]\nformulation = "iso2019"\n')
    with pytest.raises(SettingsError, match="projektion"):
        read_settings_file(path)


def test_settings_file_other_section_is_ignored(tmp_path):
    path = write_text(tmp_path, 'extends = "sal-2026"\n[describe]\nby = "LocationID"\n')
    resolved = _projection(settings=path)
    assert resolved.settings == _projection().settings
    assert resolved.overrides == {}


def test_settings_file_missing_or_invalid_names_the_path(tmp_path):
    missing = tmp_path / "nope.toml"
    # read_user_file quotes the path with repr, which doubles Windows backslashes.
    with pytest.raises(SettingsError, match=re.escape(repr(str(missing)))):
        read_settings_file(missing)
    broken = write_text(tmp_path, "extends = \n")
    with pytest.raises(SettingsError, match=re.escape(str(broken))):
        _projection(settings=broken)


def test_settings_file_that_is_not_utf8_names_the_path_and_says_to_resave_it(tmp_path):
    path = tmp_path / "settings.toml"
    path.write_bytes(b'extends = "sal-2026"\n# caf\xe9\n')  # é in Latin-1
    with pytest.raises(SettingsError, match=re.escape(repr(str(path)))) as err:
        read_settings_file(path)
    assert "UTF-8" in err.value.hint
    with pytest.raises(SettingsError, match=re.escape(repr(str(path)))):
        _projection(settings=path)


def test_settings_file_section_must_be_a_table(tmp_path):
    path = write_text(tmp_path, 'extends = "sal-2026"\nprojection = 3\n')
    with pytest.raises(SettingsError, match="projection"):
        read_settings_file(path)


def test_explicit_profile_wins_over_extends_and_the_file_still_applies(tmp_path):
    path = write_text(
        tmp_path, 'extends = "iso-12913-3-2019"\n[projection.angles]\non_uncovered = "exclude"\n'
    )
    resolved = _projection(settings=path, profile="sal-2026")
    assert resolved.profile.label == "sal-2026@1"
    assert resolved.settings.formulation == "canonical"
    assert resolved.settings.angles == AngleSelection(default=_SATP, on_uncovered="exclude")
    assert resolved.overrides == {"projection.angles.on_uncovered": "exclude"}


def test_settings_file_bad_value_fails_validation_with_the_path(tmp_path):
    path = write_text(tmp_path, 'extends = "sal-2026"\n[projection]\nformulation = 3\n')
    with pytest.raises(SettingsError, match="formulation"):
        _projection(settings=path)


# --- The project's settings.toml (rank 3) ---------------------------------------------------------


def _ref(label):
    return _projection(profile=label).profile


def test_project_section_ranks_below_the_settings_file_mapping_and_keyword(tmp_path):
    project = ("sal-2026@1", {"describe": {"a": 4, "b": "project"}})
    assert _toy(project=project).settings == _Toy(a=4, b="project")
    path = write_text(tmp_path, 'extends = "sal-2026"\n[describe]\na = 1\n')
    assert _toy(project=project, settings=path).settings == _Toy(a=1, b="project")
    assert _toy(project=project, settings={"a": 2}).settings == _Toy(a=2, b="project")
    assert _toy(project=project, keywords={"a": 3}).settings == _Toy(a=3, b="project")


def test_project_section_beats_the_profile_section():
    project = ("sal-2026@1", {"projection": {"angles": {"default": "equal"}}})
    assert _projection().settings.angles.default == _SATP
    assert _projection(project=project).settings.angles.default == "equal"


@pytest.mark.parametrize("with_file", [False, True], ids=["alone", "beside-a-settings-file"])
def test_a_bad_project_value_is_reported_against_the_project_settings_file(tmp_path, with_file):
    project = ("sal-2026@1", {"projection": {"formulation": "bogus"}})
    settings = write_text(tmp_path, 'extends = "sal-2026"\n') if with_file else _UNSET
    with pytest.raises(SettingsError, match=re.escape("the project's settings.toml")) as info:
        _projection(project=project, settings=settings)
    assert "formulation" in str(info.value)
    assert "with settings file" not in str(info.value)


def test_project_extends_is_the_base_when_nothing_else_names_one():
    resolved = _projection(project=("iso-12913-3-2024@1", {}))
    assert resolved.profile == _ref("iso-12913-3-2024")
    assert resolved.profile_inherited is None
    assert resolved.settings.formulation == "canonical"
    assert resolved.settings.angles.default == "equal"


def test_inherited_profile_beats_the_project_extends():
    inherited = _ref("iso-12913-3-2019")
    resolved = _projection(project=("iso-12913-3-2024@1", {}), inherited=inherited)
    assert resolved.profile == inherited
    assert resolved.profile_inherited is None


def test_settings_file_extends_beats_the_inherited_profile_and_the_project_extends(tmp_path):
    inherited = _ref("iso-12913-3-2019")
    path = write_text(tmp_path, 'extends = "sal-2026"\n')
    resolved = _projection(project=("iso-12913-3-2024@1", {}), inherited=inherited, settings=path)
    assert resolved.profile.label == "sal-2026@1"
    assert resolved.profile_inherited == inherited


def test_explicit_profile_beats_every_other_base(tmp_path):
    inherited = _ref("iso-12913-3-2024")
    path = write_text(tmp_path, 'extends = "sal-2026"\n')
    resolved = _projection(
        profile="iso-12913-3-2019",
        project=("sal-2026@1", {}),
        inherited=inherited,
        settings=path,
    )
    assert resolved.profile.label == "iso-12913-3-2019@1"
    assert resolved.profile_inherited == inherited


def test_project_extends_never_becomes_the_inherited_profile(tmp_path):
    # The project's extends is a base step, not the input's recorded profile, so replacing
    # it records nothing.
    project = ("iso-12913-3-2019@1", {})
    under_keyword = _projection(project=project, profile="sal-2026")
    assert under_keyword.profile.label == "sal-2026@1"
    assert under_keyword.profile_inherited is None
    path = write_text(tmp_path, 'extends = "sal-2026"\n')
    under_file = _projection(project=project, settings=path)
    assert under_file.profile.label == "sal-2026@1"
    assert under_file.profile_inherited is None


def test_project_section_still_applies_when_another_profile_is_the_base():
    project = ("iso-12913-3-2019@1", {"projection": {"angles": {"on_uncovered": "exclude"}}})
    resolved = _projection(project=project, profile="sal-2026")
    assert resolved.settings.formulation == "canonical"
    assert resolved.settings.angles == AngleSelection(default=_SATP, on_uncovered="exclude")


def test_project_section_cannot_change_a_field_the_iso_base_locks():
    project = ("iso-12913-3-2019@1", {"projection": {"formulation": "canonical"}})
    with pytest.raises(ProfileConstraintError, match=re.escape("projection.formulation")):
        _projection(project=project)
    # The lock is the base's, whichever step chose it: here the input's recorded profile.
    unlocked = ("sal-2026@1", {"projection": {"formulation": "aletta2024"}})
    with pytest.raises(ProfileConstraintError, match=re.escape("projection.formulation")):
        _projection(project=unlocked, inherited=_ref("iso-12913-3-2019"))


def test_project_section_values_are_recorded_as_overrides():
    project = ("sal-2026@1", {"projection": {"angles": {"on_uncovered": "exclude"}}})
    assert _projection(project=project).overrides == {"projection.angles.on_uncovered": "exclude"}


# --- Models ---------------------------------------------------------------------------------------


def test_profile_header_reads_the_schema_alias():
    header = ProfileHeader.model_validate(
        {"schema": "soundscapy.profile", "schema_version": 1, "id": "p", "version": "2"}
    )
    assert header.schema_name == "soundscapy.profile"
    assert header.model_dump(mode="json", by_alias=True)["schema"] == "soundscapy.profile"
    assert header.label == "p@2"
    with pytest.raises(ValueError, match="schema_version"):
        ProfileHeader.model_validate({"schema": "soundscapy.profile", "schema_version": 2})


def test_profile_ref_label():
    ref = ProfileRef(id="sal-2026", version="1", hash="h1-sha256:" + "a" * 64)
    assert ref.label == "sal-2026@1"
