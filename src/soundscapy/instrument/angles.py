"""Which attribute angles a projection uses: angle sets, their references and the selection."""

from __future__ import annotations

import functools
import itertools
import os
import re
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BeforeValidator,
    Field,
    PlainSerializer,
    StrictFloat,
    StrictStr,
    model_validator,
)

from soundscapy import _data
from soundscapy._model import (
    Citation,
    FrozenModel,
    _to_pairs,
    _to_table,
    from_toml,
    read_user_file,
    versioned_label,
)
from soundscapy.errors import DataReferenceError, SettingsError

__all__ = [
    "EQUAL",
    "AngleSelection",
    "AngleSet",
    "AngleSetRef",
    "LanguageAngles",
    "angle_set",
    "angle_set_pin",
    "read_angle_set",
    "shipped_angle_sets",
]

EQUAL: Final = "equal"
"""The angle choice that names the circumplex's nominal angles rather than a set."""

_LANGUAGE_CODE = re.compile(r"^[a-z]{3}$")
_FULL_TURN_DEG = 360.0
_DATA_PREFIX: Final = "angle_sets"
Tier = Literal["high", "medium", "low"]


class LanguageAngles(FrozenModel):
    """What an angle set says about one language.

    Attributes
    ----------
    tier : {"high", "medium", "low"}
        The source's confidence in the language's translation of the attributes.
    angles_deg : tuple of float, optional
        Adjusted attribute angles in degrees, in position order, each in ``[0, 360)`` and
        strictly increasing. Empty for a tier-only language, which the source assessed
        without publishing angles; a ``high`` language always has angles.
    note : str, optional
        Where the source's reading needs a remark, such as a table that prints another
        tier than the paper's stated rule gives.
    """

    tier: Tier
    angles_deg: tuple[StrictFloat, ...] = ()
    note: StrictStr = ""

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.tier == "high" and not self.angles_deg:
            msg = "a high-tier language must have angles_deg"
            raise ValueError(msg)
        for angle in self.angles_deg:
            if not 0.0 <= angle < _FULL_TURN_DEG:
                msg = f"angle {angle} is outside [0, 360)"
                raise ValueError(msg)
        if any(b <= a for a, b in itertools.pairwise(self.angles_deg)):
            msg = f"angles_deg must be strictly increasing, got {list(self.angles_deg)}"
            raise ValueError(msg)
        return self

    @property
    def has_angles(self) -> bool:
        """Whether the language has published angles (``False`` for a tier-only language)."""
        return bool(self.angles_deg)


LanguagePairs = Annotated[
    tuple[tuple[str, LanguageAngles], ...],
    BeforeValidator(_to_pairs),
    PlainSerializer(_to_table, when_used="json"),
]
"""Language code to ``LanguageAngles`` pairs, read from and written as ``[languages.<code>]``."""


class AngleSet(FrozenModel):
    """Published, language-specific attribute angles for one circumplex.

    The file form is ``_data/angle_sets/<name>/<version>.toml``; a user's set uses the same
    format and is read with ``read_angle_set``. Identity is ``(name, version)`` together with
    the circumplex it applies to; whether the set matches a survey's circumplex and angle
    count is checked where the two meet, not here. The identity keys ``schema`` and
    ``schema_version`` are required and always written.

    Attributes
    ----------
    schema_name : str
        Always ``"soundscapy.angle_set"``; the file key is ``schema``.
    schema_version : int
        Always ``1``.
    name, version : str
        Identity of the set; ``name`` is never ``"equal"``, which names the circumplex's
        nominal angles in an ``AngleSelection``.
    circumplex, circumplex_version : str
        The circumplex whose positions the angles belong to.
    citation : Citation
        Source of the angles and tiers.
    languages : pairs of str to LanguageAngles
        One entry per ISO 639-3 code (``^[a-z]{3}$``). Every entry with angles has the
        same number of them.

    References
    ----------
    Aletta et al. (2024) publish such a set for eighteen languages [@aletta2024soundscape];
    Mitchell et al. (2026) revise it [@mitchell2026translation].
    """

    model_config = FrozenModel.model_config | {"populate_by_name": True}

    schema_name: Literal["soundscapy.angle_set"] = Field(alias="schema")
    schema_version: Literal[1]
    name: StrictStr = Field(min_length=1)
    version: StrictStr = Field(min_length=1)
    circumplex: StrictStr = Field(min_length=1)
    circumplex_version: StrictStr = Field(min_length=1)
    citation: Citation = Citation()
    languages: LanguagePairs

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.name == EQUAL:
            msg = f"an angle set cannot be named {EQUAL!r}: that names the nominal angles"
            raise ValueError(msg)
        for code, _ in self.languages:
            if not _LANGUAGE_CODE.match(code):
                msg = f"language key {code!r} is not a three-letter lowercase ISO 639-3 code"
                raise ValueError(msg)
        counts = {len(entry.angles_deg) for _, entry in self.languages if entry.has_angles}
        if len(counts) > 1:
            msg = f"every language with angles must have the same number of angles, got {counts}"
            raise ValueError(msg)
        return self

    @property
    def label(self) -> str:
        """``name@version``."""
        return versioned_label(self.name, self.version)

    @property
    def n_angles(self) -> int | None:
        """The number of angles every language with angles has; ``None`` when none has any."""
        with_angles = (len(entry.angles_deg) for _, entry in self.languages if entry.has_angles)
        return next(with_angles, None)

    @property
    def by_language(self) -> dict[str, LanguageAngles]:
        """The entries as a dict keyed by language code."""
        return dict(self.languages)


class AngleSetRef(FrozenModel):
    """A reference to an angle set by name and version, as settings hold it.

    Attributes
    ----------
    name, version : str
        Identity of the set. The string form, ``label``, always carries the version.
    """

    name: StrictStr = Field(min_length=1)
    version: StrictStr = Field(min_length=1)

    @property
    def label(self) -> str:
        """``name@version``."""
        return versioned_label(self.name, self.version)

    @classmethod
    def parse(cls, text: str) -> Self:
        """Parse a ``name@version`` label.

        Parameters
        ----------
        text : str
            The label, such as ``"satp@1.5"``; a bare name is not accepted.

        Returns
        -------
        AngleSetRef
            The reference.

        Raises
        ------
        DataReferenceError
            If ``text`` has no version; the message lists the shipped labels.
        """
        name, sep, version = text.partition("@")
        if not (name and sep and version):
            msg = f"an angle set is named 'name@version', got {text!r}"
            msg = f"{msg}; shipped: {_shipped_labels()}"
            raise DataReferenceError(msg)
        return cls(name=name, version=version)


def _shipped_labels() -> list[str]:
    return [versioned_label(name, version) for name, version in shipped_angle_sets()]


def shipped_angle_sets() -> tuple[tuple[str, str], ...]:
    """List the angle sets soundscapy ships.

    Returns
    -------
    tuple of (str, str)
        Sorted ``(name, version)`` pairs, such as ``("satp", "1.5")``.
    """
    return _data.shipped(_DATA_PREFIX)


def angle_set_pin(name: str, version: str) -> str:
    """Return the ``h1`` pin of a shipped angle set.

    Parameters
    ----------
    name : str
        Set name, such as ``"satp"``.
    version : str
        Set version, such as ``"1.5"``.

    Returns
    -------
    str
        The hash recorded in ``_data.PINS`` for the set's file.

    Raises
    ------
    DataReferenceError
        If no such set ships.
    """
    return _data.pin(_data.relpath(_DATA_PREFIX, name, version))


@functools.cache
def angle_set(name: str, version: str) -> AngleSet:
    """Load a shipped angle set.

    The set is immutable, so each name and version is read and verified once per process
    and the same object returned after that.

    Parameters
    ----------
    name : str
        Set name, such as ``"satp"``.
    version : str
        Set version, such as ``"1.5"``.

    Returns
    -------
    AngleSet
        The set, read from a hash-verified data file.

    Raises
    ------
    DataReferenceError
        If no such set ships; the message lists the ones that do.
    DataIntegrityError
        If the shipped file does not match its pin.

    References
    ----------
    ``aletta-2024@1`` is Table 4 of [@aletta2024soundscape]; ``satp@1.5`` is Tables 4.7 and
    4.8 of [@mitchell2026translation].
    """
    if (name, version) not in shipped_angle_sets():
        msg = f"no angle set {name!r} version {version!r}; shipped: {_shipped_labels()}"
        raise DataReferenceError(msg)
    relpath = _data.relpath(_DATA_PREFIX, name, version)
    return from_toml(AngleSet, _data.read_bytes(relpath).decode("utf-8"))


def read_angle_set(path: str | os.PathLike[str]) -> AngleSet:
    """Read a user's angle set from a TOML file in the shipped format.

    Parameters
    ----------
    path : str or os.PathLike
        The TOML file, UTF-8 encoded.

    Returns
    -------
    AngleSet
        The validated set.

    Raises
    ------
    DataReferenceError
        If the file does not exist.
    SettingsError
        If the file is not UTF-8 text, is not valid TOML or fails validation; the message
        names the file and keeps pydantic's field paths.
    """
    text = read_user_file(
        path, what="angle set file", error=DataReferenceError, invalid=SettingsError
    )
    return from_toml(AngleSet, text, context=f"angle set {os.fspath(path)!r}")


def _parse_ref(value: object, *, allow_equal: bool) -> object:
    """Read ``"name@version"`` as an ``AngleSetRef``; a model passes, ``"equal"`` where allowed."""
    if not isinstance(value, str):
        return value
    if value == EQUAL:
        if allow_equal:
            return value
        msg = f"per_language names angle sets only, not {EQUAL!r}; leave the language out"
        raise ValueError(msg)
    return AngleSetRef.parse(value)


def _ref_label(value: AngleSetRef | str) -> str:
    return value if isinstance(value, str) else value.label


def _per_language_table(pairs: tuple[tuple[str, AngleSetRef], ...]) -> dict[str, str]:
    return {code: ref.label for code, ref in pairs}


AngleChoice = Annotated[
    AngleSetRef | Literal["equal"],
    BeforeValidator(functools.partial(_parse_ref, allow_equal=True)),
    PlainSerializer(_ref_label, when_used="json"),
]
"""An ``AngleSetRef`` or ``"equal"``, read from and written as ``"name@version"`` or ``"equal"``."""

NamedRef = Annotated[
    AngleSetRef,
    BeforeValidator(functools.partial(_parse_ref, allow_equal=False)),
    PlainSerializer(_ref_label, when_used="json"),
]
PerLanguagePairs = Annotated[
    tuple[tuple[str, NamedRef], ...],
    BeforeValidator(_to_pairs),
    PlainSerializer(_per_language_table, when_used="json"),
]
"""Language code to ``AngleSetRef`` pairs, read from and written as a ``[per_language]`` table."""

Policy = Literal["error", "exclude", "equal"]


class AngleSelection(FrozenModel):
    """The angle set each response is projected with, and what to do without validated angles.

    Per response, the set is ``per_language[language]`` if the language is listed, else
    ``default``. ``"equal"`` uses the circumplex's nominal angles and does not consult the
    language. A named set projects a high-tier language with its angles, a medium-tier one
    with its angles and a flag, a low-tier one per ``on_low_confidence``, and a language the
    set does not cover, or lists with a tier and no angles, per ``on_uncovered``.

    Attributes
    ----------
    default : AngleSetRef or "equal", optional
        The set for languages not in ``per_language``. A ``"name@version"`` string is
        accepted and is how the value is written; the model default is ``"equal"``.
    per_language : pairs of str to AngleSetRef, optional
        Language code to set, each a ``"name@version"`` string or an ``AngleSetRef``;
        ``"equal"`` is not allowed here. In TOML a ``[per_language]`` table.
    on_uncovered : {"error", "exclude", "equal"}, optional
        For a language absent from its set or listed without angles: raise, exclude the
        responses, or project them with the nominal angles and a flag.
    on_low_confidence : {"error", "exclude", "equal"}, optional
        The same three choices for a low-tier language that has angles.

    References
    ----------
    The tiers and the rule for using them: [@mitchell2026translation]; the first published
    set of language-specific angles: [@aletta2024soundscape].
    """

    default: AngleChoice = EQUAL
    per_language: PerLanguagePairs = ()
    on_uncovered: Policy = "error"
    on_low_confidence: Policy = "error"
