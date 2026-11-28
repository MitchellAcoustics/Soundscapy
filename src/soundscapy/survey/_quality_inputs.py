"""Reading the quality inputs and scale-violation message of a survey export."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from soundscapy._frames import column_text
from soundscapy.errors import CodingError, _shown
from soundscapy.survey._ids import stripped_text
from soundscapy.survey.mapping import Coding, ItemGroup, SurveyMapping, apply_coding

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd
    from numpy.typing import NDArray


def _scale_violation_message(
    groups: Mapping[str, ItemGroup],
    coded: Mapping[str, tuple[NDArray[np.float64], NDArray[np.bool_]]],
    response_ids: NDArray[np.object_],
) -> str:
    """Return one message for every group with a violation, in coding order (spec 6.4.3)."""
    segments = []
    for name, (scores, outside) in coded.items():
        if not outside.any():
            continue
        group = groups[name]
        entries = []
        for j, (key, column) in enumerate(group.columns):
            hit = outside[:, j]
            if not hit.any():
                continue
            counts = Counter(scores[hit, j].tolist())
            listed = ", ".join(f"{value:g} x{counts[value]}" for value in sorted(counts))
            ids = _shown(response_ids[hit].tolist())
            entries.append(f"{column!r} ({key}): {listed} (responses {ids})")
        scale = group.scale
        segments.append(f"{name} ({scale.minimum:g}..{scale.maximum:g}): " + "; ".join(entries))
    return "coded values outside their scales: " + " | ".join(segments)


def _age(
    frame: pd.DataFrame, mapping: SurveyMapping, response_ids: NDArray[np.object_]
) -> NDArray[np.float64] | None:
    """Code the age column as numbers, NaN where missing; ``None`` when unmapped."""
    if not mapping.age:
        return None
    cells = column_text(frame, mapping.age)[:, np.newaxis]
    try:
        coded = apply_coding(
            cells,
            Coding(),
            mapping.groups.attributes.scale,  # unused: nothing is reversed
            item_keys=(mapping.age,),
            response_ids=response_ids,
        )
    except CodingError as err:
        listed = err.failures[mapping.age]
        msg = f"the age column {mapping.age!r} holds texts that are not numbers: {listed}"
        hint = "map age to a column of numbers, or leave age unmapped"
        raise CodingError(msg, hint=hint, failures=err.failures) from err
    return coded[:, 0]


def _flag(frame: pd.DataFrame, mapping: SurveyMapping, name: str) -> NDArray[np.bool_] | None:
    """Whether each response's flag cell, stripped, is a true value; ``None`` when unmapped."""
    spec = getattr(mapping.flags, name)
    if not spec.column:
        return None
    return np.isin(stripped_text(frame, spec.column), list(spec.true_values))
