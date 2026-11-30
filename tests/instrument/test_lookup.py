"""Instrument lookup: registered instruments passed as data, then the shipped registry."""

from __future__ import annotations

import copy
import pickle
import re

import pytest

from soundscapy import _data
from soundscapy.errors import DataReferenceError, SettingsError
from soundscapy.instrument import (
    AngleSet,
    Circumplex,
    angle_set,
    circumplex,
    read_angle_set,
    read_circumplex,
)
from soundscapy.instrument.lookup import Instruments, find_angle_set, find_circumplex
from soundscapy.provenance import hash_file
from tests._helpers import INDOOR, SYNTHETIC_TIERS

INDOOR_FILE = INDOOR / "circumplex.toml"
SYNTHETIC_FILE = SYNTHETIC_TIERS / "1.toml"
OUTDOOR_PIN = _data.pin("circumplexes/iso-12913-outdoor/1.toml")
SATP_PIN = _data.pin("angle_sets/satp/1.5.toml")


def _indoor() -> tuple[Circumplex, str]:
    return read_circumplex(INDOOR_FILE), hash_file(INDOOR_FILE)


def _synthetic() -> tuple[AngleSet, str]:
    return read_angle_set(SYNTHETIC_FILE), hash_file(SYNTHETIC_FILE)


# --- read_circumplex --------------------------------------------------------------------------


def test_read_circumplex_reads_a_file_in_the_shipped_format():
    indoor = read_circumplex(INDOOR_FILE)
    assert (indoor.name, indoor.version) == ("indoor-test", "1")
    assert tuple(a.id for a in indoor.axes) == ("Comfort", "Content")
    assert len(indoor.positions) == 6


def test_read_circumplex_missing_file_raises_naming_the_path(tmp_path):
    path = tmp_path / "missing.toml"
    with pytest.raises(DataReferenceError, match=re.escape(repr(str(path)))):
        read_circumplex(path)


def test_read_circumplex_file_that_is_not_utf8_is_invalid_and_names_the_path(tmp_path):
    path = tmp_path / "latin1.toml"
    path.write_bytes(INDOOR_FILE.read_bytes() + b"# caf\xe9\n")  # é in Latin-1
    with pytest.raises(SettingsError, match=re.escape(repr(str(path)))) as info:
        read_circumplex(path)
    assert "UTF-8" in info.value.hint


def test_read_circumplex_invalid_file_raises_naming_the_path(tmp_path):
    path = tmp_path / "bad.toml"
    text = INDOOR_FILE.read_text(encoding="utf-8").replace("angle_deg = 60.0", "angle_deg = 400.0")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SettingsError, match=re.escape(repr(str(path)))) as info:
        read_circumplex(path)
    assert "outside [0, 360)" in str(info.value)


# --- find_circumplex and find_angle_set -------------------------------------------------------


def test_a_registered_circumplex_is_found_with_its_file_hash():
    indoor, digest = _indoor()
    instruments = Instruments(circumplexes=[(indoor, digest)])
    assert find_circumplex("indoor-test", "1", instruments) == (indoor, digest)
    assert instruments.get_circumplex("indoor-test", "1") == (indoor, digest)


def test_a_shipped_circumplex_is_found_with_its_pin_whether_or_not_any_is_registered():
    shipped = (circumplex("iso-12913-outdoor", "1"), OUTDOOR_PIN)
    assert find_circumplex("iso-12913-outdoor", "1") == shipped
    registered = Instruments(circumplexes=[_indoor()])
    assert find_circumplex("iso-12913-outdoor", "1", registered) == shipped
    assert registered.get_circumplex("iso-12913-outdoor", "1") is None


@pytest.mark.parametrize("instruments", [None, Instruments()], ids=["none", "empty"])
def test_a_circumplex_neither_registered_nor_shipped_raises(instruments):
    with pytest.raises(DataReferenceError, match="indoor-test"):
        find_circumplex("indoor-test", "1", instruments)


def test_a_registered_angle_set_is_found_with_its_file_hash():
    synthetic, digest = _synthetic()
    instruments = Instruments(angle_sets=[(synthetic, digest)])
    assert find_angle_set("synthetic-tiers", "1", instruments) == (synthetic, digest)
    assert instruments.get_angle_set("synthetic-tiers", "1") == (synthetic, digest)
    with pytest.raises(DataReferenceError, match="synthetic-tiers"):
        find_angle_set("synthetic-tiers", "1")


def test_a_registered_angle_set_is_looked_up_before_the_shipped_one():
    # A project refuses to register a shipped label; this shows the lookup order alone.
    satp = angle_set("satp", "1.5")
    copy = AngleSet.model_validate({**satp.model_dump(), "citation": {"notes": "a copy"}})
    instruments = Instruments(angle_sets=[(copy, "h1-sha256:copy")])
    assert find_angle_set("satp", "1.5", instruments) == (copy, "h1-sha256:copy")
    assert find_angle_set("satp", "1.5") == (satp, SATP_PIN)


def test_using_instruments_never_changes_what_the_shipped_loaders_return():
    instruments = Instruments(circumplexes=[_indoor()], angle_sets=[_synthetic()])
    find_circumplex("indoor-test", "1", instruments)
    find_angle_set("synthetic-tiers", "1", instruments)
    with pytest.raises(DataReferenceError, match="indoor-test"):
        circumplex("indoor-test", "1")
    with pytest.raises(DataReferenceError, match="synthetic-tiers"):
        angle_set("synthetic-tiers", "1")


@pytest.mark.parametrize(
    "duplicate",
    [
        lambda value: pickle.loads(pickle.dumps(value)),  # noqa: S301  # bytes made by this test
        copy.deepcopy,
    ],
    ids=["pickle", "deepcopy"],
)
def test_instruments_survive_pickling_and_deep_copying(duplicate):
    # A project's surveys carry their instruments to worker processes and through copies.
    indoor, synthetic = _indoor(), _synthetic()
    copied = duplicate(Instruments(circumplexes=[indoor], angle_sets=[synthetic]))
    assert copied.get_circumplex("indoor-test", "1") == indoor
    assert copied.get_angle_set("synthetic-tiers", "1") == synthetic
    assert copied.get_circumplex("iso-12913-outdoor", "1") is None
