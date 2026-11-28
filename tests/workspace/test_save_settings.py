"""``save_settings``: the file it writes, the sections it checks and the locks it keeps."""

from __future__ import annotations

import builtins
import io
import re

import pytest

from soundscapy.errors import DataReferenceError, ProfileConstraintError, SettingsError
from soundscapy.profiles import read_settings_file, resolve_settings
from soundscapy.projection.project import ProjectionSettings
from soundscapy.workspace import save_settings


def _projection(**kwargs):
    kwargs.setdefault("keywords", {})
    return resolve_settings(ProjectionSettings, "projection", **kwargs)


def _crlf_unless_newline_is_given(real_open):
    def open_(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, **kwargs):
        if newline is None and "b" not in mode and any(flag in mode for flag in "wax+"):
            newline = "\r\n"
        return real_open(file, mode, buffering, encoding, errors, newline, **kwargs)

    return open_


@pytest.fixture
def windows_newlines(monkeypatch, tmp_path):
    """Turn ``\\n`` into ``\\r\\n`` in every text write that leaves ``newline`` unset.

    Windows does this and POSIX does not, so without it a dropped ``newline="\\n"`` would
    fail only on the Windows runner.
    """
    monkeypatch.setattr(io, "open", _crlf_unless_newline_is_given(io.open))
    monkeypatch.setattr(builtins, "open", _crlf_unless_newline_is_given(builtins.open))
    probe = tmp_path / "probe.txt"
    probe.write_text("a\n", encoding="utf-8")
    assert probe.read_bytes() == b"a\r\n"  # the simulation is active


def test_save_settings_writes_extends_and_sections(tmp_path):
    path = tmp_path / "saved.toml"
    save_settings(path, extends="sal-2026", overrides={"projection.formulation": "aletta2024"})
    text = path.read_text(encoding="utf-8")
    assert 'extends = "sal-2026@1"' in text
    assert "[projection]" in text
    assert read_settings_file(path) == ("sal-2026@1", {"projection": {"formulation": "aletta2024"}})
    resolved = _projection(settings=path)
    assert resolved.settings == _projection(keywords={"formulation": "aletta2024"}).settings
    assert resolved.overrides == {"projection.formulation": "aletta2024"}


def test_save_settings_nests_dotted_keys(tmp_path):
    path = tmp_path / "saved.toml"
    overrides = {
        "projection.angles.on_uncovered": "exclude",
        "projection.angles.per_language.cmn": "aletta-2024@1",
        "item_statistics.dispersion": "range",
    }
    save_settings(path, extends="sal-2026@1", overrides=overrides)
    _, sections = read_settings_file(path)
    assert sections == {
        "projection": {
            "angles": {"on_uncovered": "exclude", "per_language": {"cmn": "aletta-2024@1"}}
        },
        "item_statistics": {"dispersion": "range"},
    }
    resolved = _projection(settings=path)
    assert resolved.overrides == {
        "projection.angles.on_uncovered": "exclude",
        "projection.angles.per_language": {"cmn": "aletta-2024@1"},
    }


def test_save_settings_refuses_a_locked_override(tmp_path):
    path = tmp_path / "saved.toml"
    with pytest.raises(ProfileConstraintError, match=re.escape("projection.formulation")):
        save_settings(
            path, extends="iso-12913-3-2019", overrides={"projection.formulation": "canonical"}
        )
    assert not path.exists()


def test_save_settings_validates_a_touched_section(tmp_path):
    path = tmp_path / "saved.toml"
    with pytest.raises(SettingsError, match="formulation"):
        save_settings(path, extends="sal-2026", overrides={"projection.formulation": "nope"})
    with pytest.raises(SettingsError, match="projektion"):
        save_settings(path, extends="sal-2026", overrides={"projektion.formulation": "iso2019"})
    with pytest.raises(SettingsError, match="formulation"):
        save_settings(path, extends="sal-2026", overrides={"formulation": "iso2019"})
    with pytest.raises(DataReferenceError):
        save_settings(path, extends="nope", overrides={})


@pytest.mark.usefixtures("windows_newlines")
def test_save_settings_writes_lf_line_ends(tmp_path):
    path = tmp_path / "saved.toml"
    save_settings(path, extends="sal-2026", overrides={"projection.formulation": "aletta2024"})
    data = path.read_bytes()
    assert b"\r" not in data
    assert b'extends = "sal-2026@1"\n' in data
    assert b'formulation = "aletta2024"\n' in data


def test_save_settings_overwrites(tmp_path):
    path = tmp_path / "saved.toml"
    save_settings(path, extends="sal-2026", overrides={"projection.formulation": "aletta2024"})
    save_settings(path, extends="iso-12913-3-2024", overrides={})
    assert read_settings_file(path) == ("iso-12913-3-2024@1", {})
