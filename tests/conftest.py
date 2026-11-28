"""Shared fixtures."""

# Before anything imports pyplot: tests run headless however they are started (task, plain
# pytest, an IDE), so the backend is fixed here, not by an environment variable.
from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")

import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeAlias

import pandas as pd
import pytest

from soundscapy.datasets import isd
from soundscapy.projection.project import project
from soundscapy.survey.read import read_survey
from soundscapy.workspace import add_dataset, init_project, register_circumplex
from tests._helpers import INDOOR, medium_warning

if TYPE_CHECKING:
    from soundscapy.distribution.coordinates import Coordinates
    from soundscapy.survey.read import Survey

MakeFrame: TypeAlias = Callable[[Mapping[str, Sequence[Any]]], Any]

# The two-response survey behind the ISO/TS 12913-3:2019 hand values (spec section 7.2).
PROJECTION_FIXTURES = Path(__file__).parent / "projection" / "fixtures"


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """Close the pyplot figures a test made (plot functions create them for ax=None).

    Looked up rather than imported, so test runs that never plot do not import pyplot.
    """
    yield
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


@pytest.fixture(params=["classic", "nullable"])
def frame_lib(request: pytest.FixtureRequest) -> MakeFrame:
    """Return a callable that builds a pandas frame with classic or with nullable dtypes.

    The nullable form is what ``DataFrame.convert_dtypes()`` gives: ``Int64``, ``Float64``,
    ``boolean`` and ``string`` columns with ``pd.NA`` for a missing value.
    """
    if request.param == "classic":
        return lambda data: pd.DataFrame(dict(data))
    return lambda data: pd.DataFrame(dict(data)).convert_dtypes()


@pytest.fixture(scope="session")
def isd_survey() -> Survey:
    """The bundled ISD subset, read once per session; tests must not mutate it."""
    return isd.load(subset=True)


@pytest.fixture(scope="module")
def hand_survey() -> Survey:
    """The hand-values survey, read once per test module; tests must not mutate it."""
    return read_survey(
        PROJECTION_FIXTURES / "hand_values.csv", PROJECTION_FIXTURES / "mapping.toml"
    )


@pytest.fixture(scope="session")
def isd_coords(isd_survey: Survey) -> Coordinates:
    """The ISD subset projected with the default settings; tests must not mutate it.

    Under the default profile the subset's 69 Mandarin rows project with medium-confidence
    angles, so the one warning that fires is expected here.
    """
    with medium_warning():
        return project(isd_survey)


class IndoorProject(NamedTuple):
    """What the indoor project fixture hands to a test."""

    root: Path
    survey: Survey
    coords: Coordinates


@pytest.fixture(scope="session")
def indoor_project(tmp_path_factory: pytest.TempPathFactory) -> IndoorProject:
    """A temporary project with the synthetic indoor circumplex registered and its survey added.

    ``root`` is the project folder, ``survey`` the indoor dataset as ``add_dataset`` returned
    it, and ``coords`` that survey projected with ``angles="equal"``. Built once per session;
    tests must not mutate any of it.
    """
    root = init_project(tmp_path_factory.mktemp("indoor") / "project")
    register_circumplex(root, INDOOR / "circumplex.toml")
    survey = add_dataset(root, "indoor", INDOOR / "survey.csv", INDOOR / "mapping.toml")
    return IndoorProject(root, survey, project(survey, angles="equal"))
