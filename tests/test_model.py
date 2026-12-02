"""FrozenModel, key-to-value pair types, TOML round trip and namespace constants."""

from __future__ import annotations

import math
from typing import Literal

import pytest
from pydantic import StrictFloat, StrictStr, ValidationError, field_validator

from soundscapy import _model
from soundscapy._model import (
    _UNSET,
    FloatPairs,
    FrozenModel,
    StrPairs,
    StrTuplePairs,
    _Unset,
    axis_column,
    from_toml,
    merge_settings,
    settings_layer,
    to_toml,
)
from soundscapy.errors import MappingError, ProjectFormatError, SettingsError


class _Box(FrozenModel):
    x: StrictFloat = 0.0


class _Q(FrozenModel):
    x: StrictFloat = 0.0
    y: StrictFloat = 0.0


class _Nested(FrozenModel):
    a: StrictFloat = 0.0
    q: _Q = _Q()


class _Rec(FrozenModel):
    names: StrPairs = ()
    labels: StrTuplePairs = ()
    values: FloatPairs = ()
    bounds: tuple[StrictFloat, ...] = ()
    clip: Literal["none"] | tuple[StrictFloat, StrictFloat] = "none"


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_non_finite_floats_rejected(bad):
    with pytest.raises(ValidationError):
        _Box.model_validate({"x": bad})


def test_extra_keys_rejected():
    with pytest.raises(ValidationError):
        _Box.model_validate({"x": 1.0, "y": 2.0})


def test_frozen():
    box = _Box(x=1.0)
    with pytest.raises(ValidationError):
        box.x = 2.0  # ty: ignore[invalid-assignment]  # deliberate: exercises frozen=True


def test_integer_accepted_as_float():
    assert _Box.model_validate({"x": 1}).x == 1.0


def test_strpairs_from_table_and_pairs_are_equal():
    a = _Rec.model_validate({"names": {"a": "x"}})
    b = _Rec.model_validate({"names": (("a", "x"),)})
    assert a == b
    assert a.names == (("a", "x"),)
    assert a.model_dump(mode="json")["names"] == {"a": "x"}


def test_pairs_keep_order_and_it_matters_for_equality():
    a = _Rec.model_validate({"names": {"a": "1", "b": "2"}})
    b = _Rec.model_validate({"names": {"b": "2", "a": "1"}})
    assert a != b
    assert list(a.model_dump(mode="json")["names"]) == ["a", "b"]


def test_strpairs_duplicate_key_from_pairs_rejected():
    with pytest.raises(ValidationError, match="'a'"):
        _Rec.model_validate({"names": (("a", "x"), ("a", "y"))})


def test_float_and_tuple_pairs_duplicate_key_rejected():
    with pytest.raises(ValidationError, match="'k'"):
        _Rec.model_validate({"values": (("k", 1.0), ("k", 2.0))})
    with pytest.raises(ValidationError, match="'k'"):
        _Rec.model_validate({"labels": (("k", ("a",)), ("k", ("b",)))})


def test_float_pairs_reject_non_finite():
    with pytest.raises(ValidationError):
        _Rec.model_validate({"values": {"k": math.nan}})


def test_str_tuple_pairs_json_table():
    rec = _Rec.model_validate({"labels": {"eng": ["a", "b"]}})
    assert rec.labels == (("eng", ("a", "b")),)
    assert rec.model_dump(mode="json")["labels"] == {"eng": ["a", "b"]}


def test_python_mode_dump_keeps_pairs():
    rec = _Rec.model_validate({"names": {"a": "x"}})
    assert rec.model_dump()["names"] == (("a", "x"),)


def test_toml_round_trip():
    rec = _Rec.model_validate(
        {
            "names": {"a": "x", "b": "y"},
            "labels": {"eng": ["lo", "hi"]},
            "values": {"yes": 1.0, "no": 0.0},
            "bounds": [-1.0, 1.0],
            "clip": "none",
        },
    )
    text = to_toml(rec)
    assert from_toml(_Rec, text) == rec
    assert from_toml(_Rec, to_toml(from_toml(_Rec, text))) == rec
    assert to_toml(rec) == text  # deterministic bytes


def test_toml_round_trip_with_clip_box():
    rec = _Rec.model_validate({"clip": [-1.0, 1.0]})
    assert from_toml(_Rec, to_toml(rec)) == rec


def test_from_toml_bad_value_raises_settings_error():
    with pytest.raises(SettingsError, match="x"):
        from_toml(_Box, 'x = "nope"\n')


def test_from_toml_syntax_error_raises_settings_error():
    with pytest.raises(SettingsError, match="not valid TOML"):
        from_toml(_Box, "a = ")


def test_from_toml_unknown_key_raises_settings_error():
    with pytest.raises(SettingsError, match="extra"):
        from_toml(_Box, "extra = 1.0\n")


class _Lookup(FrozenModel):
    """A model whose validator reads a project file, as a mapping's instrument lookup does."""

    name: StrictStr

    @field_validator("name")
    @classmethod
    def _read(cls, name: str) -> str:
        msg = f"registered file {name!r} is missing: the project lacks a file its manifest lists"
        raise ProjectFormatError(msg)


def test_a_project_format_error_from_a_validator_reaches_the_caller_as_raised():
    with pytest.raises(ProjectFormatError, match="'x' is missing") as err:
        _model.validate(_Lookup, {"name": "x"}, error=MappingError, context="invalid mapping")
    assert not isinstance(err.value, MappingError)
    assert "invalid mapping" not in str(err.value)


def test_citation_defaults_and_strictness():
    cit = _model.Citation()
    assert (cit.citation, cit.doi_or_url, cit.licence, cit.date, cit.notes) == ("",) * 5
    with pytest.raises(ValidationError):
        _model.Citation.model_validate({"date": 2026})


def test_axis_column_and_constants():
    assert axis_column("ISOPleasant") == "ssp_ISOPleasant"
    assert _model.SSP_PREFIX == "ssp_"
    cols = [
        _model.COL_RESPONSE_ID,
        _model.COL_INCLUDED,
        _model.COL_REASONS,
        _model.COL_FLAGS,
        _model.COL_LANGUAGE,
        _model.COL_ANGLE_SET,
    ]
    assert all(c.startswith("ssp_") for c in cols)
    assert _model.COL_RESPONSE_ID == "ssp_response_id"
    assert _model.COL_ANGLE_SET == "ssp_angle_set"


# merge_settings and settings_layer (spec 6.3.4 ranks 1 and 2)


def test_merge_settings_later_layer_wins():
    merged = merge_settings(
        _Nested, [{"a": 1, "q": {"x": 1, "y": 2}}, {"q": {"y": 3}}], context="test"
    )
    assert (merged.a, merged.q.x, merged.q.y) == (1.0, 1.0, 3.0)


def test_settings_layer_instance_contributes_set_fields_only():
    layer = settings_layer(_Nested(q=_Q(y=5.0)), model=_Nested, name="settings")
    assert layer == {"q": {"y": 5.0}}
    merged = merge_settings(_Nested, [{"a": 2, "q": {"x": 9}}, layer], context="test")
    assert (merged.a, merged.q.x, merged.q.y) == (2.0, 9.0, 5.0)


def test_settings_layer_rejects_other_types():
    with pytest.raises(SettingsError, match="settings") as info:
        settings_layer("settings.toml", model=_Nested, name="settings")
    assert "_Nested" in str(info.value)
    assert "str" in str(info.value)


def test_settings_layer_converts_nested_instances():
    layer = settings_layer({"q": _Q(x=4.0)}, model=_Nested, name="settings")
    assert layer == {"q": {"x": 4.0}}
    merged = merge_settings(_Nested, [layer, {"q": {"y": 7.0}}], context="test")
    assert (merged.q.x, merged.q.y) == (4.0, 7.0)


def test_merge_settings_bad_value_is_settings_error():
    # The context prefix, then pydantic's location of the bad field somewhere after it.
    with pytest.raises(SettingsError, match=r"(?s)^test: .*q\.x"):
        merge_settings(_Nested, [{"q": {"x": "nope"}}], context="test")


def test_unset_sentinel():
    assert _UNSET is _Unset.UNSET
    assert len(_Unset) == 1


@pytest.mark.parametrize("bad", [5, "ab", (("a", "x", "y"),), ("a",)])
def test_pairs_reject_malformed_input(bad):
    with pytest.raises(ValidationError):
        _Rec.model_validate({"names": bad})


# --- read_user_file ---------------------------------------------------------------------------


def test_read_user_file_refuses_a_byte_order_mark_with_a_hint_to_resave(tmp_path):
    # Notepad's "UTF-8 with BOM": tomllib would report only "Invalid statement" at 1:1.
    path = tmp_path / "settings.toml"
    path.write_bytes(b'\xef\xbb\xbfextends = "sal-2026"\n')
    with pytest.raises(SettingsError, match="byte-order mark") as err:
        _model.read_user_file(path, what="settings file", error=SettingsError)
    assert repr(str(path)) in str(err.value)
    assert "without a byte-order mark" in err.value.hint


def test_read_user_file_names_a_folder_as_not_a_file(tmp_path):
    with pytest.raises(SettingsError, match="is not a file"):
        _model.read_user_file(tmp_path, what="settings file", error=SettingsError)


def test_read_user_file_turns_an_os_error_into_the_error_naming_the_file(tmp_path, monkeypatch):
    path = tmp_path / "settings.toml"
    path.write_text("", encoding="utf-8")

    def refuse(*_args: object, **_kwargs: object) -> str:
        msg = "Permission denied"
        raise PermissionError(msg)

    monkeypatch.setattr(type(path), "read_text", refuse)
    with pytest.raises(SettingsError, match=r"cannot be read: Permission denied") as err:
        _model.read_user_file(path, what="settings file", error=SettingsError)
    assert repr(str(path)) in str(err.value)
