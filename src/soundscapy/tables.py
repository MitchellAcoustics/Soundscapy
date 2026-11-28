"""``Table``: a result held as a pandas frame, with the settings and provenance behind it."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from soundscapy._frames import require_frame

if TYPE_CHECKING:
    import pandas as pd

    from soundscapy._model import FrozenModel

__all__ = ["Table"]


@dataclass(frozen=True, eq=False, slots=True)
class Table:
    """A tabular result: a frame with the settings, provenance and notes that produced it.

    The frame is copied, and the provenance deep-copied, on construction, so later changes to
    the caller's objects do not reach the table.

    Parameters
    ----------
    frame : pandas.DataFrame
        The result's rows; its index is not part of the result and is not exported.
    name : str
        What the table holds, for example ``"counts"``.
    settings : FrozenModel
        The settings of the operation that made the table.
    provenance : dict
        The provenance envelope; ``provenance["operation"]`` names the operation.
    notes : tuple of str, optional
        Remarks on the result for the reader, such as a group left out; none by default.
    extra : dict of str to Table, optional
        Further tables that belong with this one, by name; none by default. An Excel
        export writes each as its own sheet, under its name.

    Raises
    ------
    TypeError
        If ``frame`` is not a pandas ``DataFrame``; a polars or Arrow table gets a message
        naming ``.to_pandas()``. Also if ``notes`` is a single string or holds a value that
        is not a string, or a value of ``extra`` is not a ``Table``; the message names the
        note or the key.
    ColumnCollisionError
        If two columns of ``frame`` share a name.
    """

    frame: pd.DataFrame
    name: str
    settings: FrozenModel
    provenance: dict[str, object]
    notes: tuple[str, ...] = ()
    extra: dict[str, Table] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check the notes and extra tables; copy the frame, provenance and extra mapping."""
        object.__setattr__(self, "frame", require_frame(self.frame).copy(deep=True))
        object.__setattr__(self, "provenance", copy.deepcopy(self.provenance))
        if isinstance(self.notes, str):
            # tuple() would split a lone string into one note per character.
            msg = f"notes must be a tuple of strings, not the single string {self.notes!r}; "
            msg += f"pass ({self.notes!r},)"
            raise TypeError(msg)
        notes = tuple(self.notes)
        for i, note in enumerate(notes):
            if not isinstance(note, str):
                msg = f"notes[{i}] is {type(note).__name__}, not a string: {note!r}"
                raise TypeError(msg)
        object.__setattr__(self, "notes", notes)
        extra = dict(self.extra)
        for key, table in extra.items():
            if not isinstance(table, Table):
                msg = f"extra[{key!r}] is {type(table).__name__}, not a Table"
                raise TypeError(msg)
        object.__setattr__(self, "extra", extra)
