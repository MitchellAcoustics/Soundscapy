"""Project names and paths: the one rule every name follows, and where each file goes."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

import pytest

from soundscapy.errors import ProjectFormatError
from soundscapy.workspace import _layout


@pytest.mark.parametrize(
    "name",
    [
        "a",
        "isd-2024.v1",
        "A_b",
        "x" * 64,
        # The names and versions of shipped data: the rule admits every one of them.
        "iso-12913-outdoor",
        "satp",
        "1.5",
        "aletta-2024",
        "console",  # a device name only when it is the whole name or the part before a dot
    ],
)
def test_a_name_that_follows_the_rule_is_kept(name):
    assert _layout.check_name(name, what="dataset") == name


@pytest.mark.parametrize(
    "name",
    [
        "",
        "../x",
        "a/b",
        "a\\b",
        "a b",
        "é",
        ".x",
        "-x",
        "x.",
        "x" * 65,
        "con",
        "CON",
        "nul.csv",
        "com1",
        "LPT9",
    ],
)
def test_a_name_that_breaks_the_rule_raises(name):
    with pytest.raises(ProjectFormatError, match=re.escape(f"dataset name {name!r}")):
        _layout.check_name(name, what="dataset")


def test_names_equal_after_case_folding_are_the_same_name():
    assert _layout.existing_name("ISD", ["other", "isd"]) == "isd"
    assert _layout.existing_name("isd", ["ISD"]) == "ISD"
    assert _layout.existing_name("isd-2", ["isd"]) is None


def test_paths_follow_the_project_layout():
    # The folder layout of a project directory, as spec section 6.18 fixes it.
    assert _layout.dataset_dir("isd") == PurePosixPath("datasets/isd")
    assert _layout.raw_file("isd", "ISD v1.0 Data.csv") == PurePosixPath(
        "datasets/isd/raw/ISD v1.0 Data.csv"
    )
    assert _layout.dataset_file("isd") == PurePosixPath("datasets/isd/dataset.toml")
    assert _layout.mapping_file("isd") == PurePosixPath("datasets/isd/mapping.toml")
    assert _layout.context_file("isd", "location", ".tsv") == PurePosixPath(
        "datasets/isd/context/location.tsv"
    )
    assert _layout.run_dir("isd-project") == PurePosixPath("runs/isd-project")
    assert _layout.run_file("isd-project", "coordinates", ".parquet") == PurePosixPath(
        "runs/isd-project/coordinates.parquet"
    )
    assert _layout.registered_file(_layout.ANGLE_SETS, "satp-local", "1.5") == PurePosixPath(
        "angle_sets/satp-local/1.5.toml"
    )
    assert _layout.registered_file(_layout.CIRCUMPLEXES, "indoor-test", "1") == PurePosixPath(
        "circumplexes/indoor-test/1.toml"
    )
