"""``Table``: a result frame with its settings, provenance, notes and extra tables."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from soundscapy.projection.project import ProjectionSettings
from soundscapy.tables import Table
from tests._helpers import fake_frame

_PROVENANCE: dict[str, object] = {"operation": "describe"}


def _counts() -> Table:
    return Table(
        frame=pd.DataFrame({"n": [2]}),
        name="counts",
        settings=ProjectionSettings(),
        provenance=_PROVENANCE,
    )


def test_a_table_keeps_its_own_copies():
    frame = pd.DataFrame({"value": [1.5, 2.5]})
    read = {"format": "csv"}
    provenance: dict[str, object] = {"operation": "describe", "read": read}
    extra = {"counts": _counts()}
    table = Table(
        frame=frame,
        name="summary",
        settings=ProjectionSettings(),
        provenance=provenance,
        notes=("a note",),
        extra=extra,
    )
    frame.loc[0, "value"] = -1.0
    read["format"] = "tsv"
    extra["other"] = _counts()
    assert table.frame["value"].tolist() == [1.5, 2.5]
    assert table.provenance == {"operation": "describe", "read": {"format": "csv"}}
    assert list(table.extra) == ["counts"]
    assert table.notes == ("a note",)


def test_a_table_has_no_notes_or_extra_tables_by_default():
    table = _counts()
    assert table.notes == ()
    assert table.extra == {}


@pytest.mark.parametrize(
    ("notes", "named"),
    [("one note", "'one note'"), (("a note", 2), "notes[1]")],
    ids=["single-string", "non-string-note"],
)
def test_notes_are_a_tuple_of_strings(notes, named):
    with pytest.raises(TypeError, match=re.escape(named)):
        Table(
            frame=pd.DataFrame({"n": [2]}),
            name="counts",
            settings=ProjectionSettings(),
            provenance=_PROVENANCE,
            notes=notes,
        )


def test_an_extra_table_must_be_a_table():
    with pytest.raises(TypeError, match=re.escape("extra['counts']")):
        Table(
            frame=pd.DataFrame({"n": [2]}),
            name="summary",
            settings=ProjectionSettings(),
            provenance=_PROVENANCE,
            extra={"counts": pd.DataFrame({"n": [2]})},  # ty: ignore[invalid-argument-type]  # deliberate: a bare frame is refused
        )


def test_a_table_takes_only_a_pandas_frame():
    with pytest.raises(TypeError, match=r"\.to_pandas\(\)"):
        Table(
            frame=fake_frame("polars.dataframe.frame"),  # ty: ignore[invalid-argument-type]  # deliberate: a polars frame is refused
            name="summary",
            settings=ProjectionSettings(),
            provenance=_PROVENANCE,
        )
