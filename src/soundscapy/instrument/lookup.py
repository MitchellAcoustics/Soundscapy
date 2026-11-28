"""Where instruments come from: a project's registered files, then the shipped data.

A project registers its own circumplexes and angle sets. They reach the code that needs an
instrument as data, an ``Instruments`` value passed down explicitly, never through a
module-level registry: ``find_circumplex`` and ``find_angle_set`` check the value first,
then the shipped loaders. ``circumplex()`` and ``angle_set()`` only ever see shipped data,
so registering never changes what they return.
"""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, Final

from soundscapy import _data
from soundscapy._model import from_toml, read_user_file
from soundscapy.errors import DataReferenceError
from soundscapy.instrument.angles import AngleSet, angle_set, angle_set_pin
from soundscapy.instrument.circumplex import Circumplex, circumplex

if TYPE_CHECKING:
    from collections.abc import Iterable

    from soundscapy.profiles import Sections

__all__ = [
    "INSTRUMENTS_KEY",
    "Instruments",
    "ProjectContext",
    "find_angle_set",
    "find_circumplex",
    "read_circumplex",
]

INSTRUMENTS_KEY: Final = "instruments"
"""The key under which pydantic's validation context carries an ``Instruments`` value."""

_CIRCUMPLEX_PREFIX: Final = "circumplexes"


class Instruments:
    """Registered circumplexes and angle sets, each with the ``h1`` hash of its file.

    Lookups go through ``get_circumplex`` and ``get_angle_set`` only, so a subclass can
    resolve an entry when it is first looked up instead of holding every object.

    Parameters
    ----------
    circumplexes : iterable of (Circumplex, str), optional
        Each registered circumplex with the hash of the file it was read from.
    angle_sets : iterable of (AngleSet, str), optional
        Each registered angle set with the hash of the file it was read from.
    """

    __slots__ = ("_angle_sets", "_circumplexes")

    def __init__(
        self,
        *,
        circumplexes: Iterable[tuple[Circumplex, str]] = (),
        angle_sets: Iterable[tuple[AngleSet, str]] = (),
    ) -> None:
        # Plain dicts, never handed out, so a survey carrying this value can be pickled
        # (sent to a worker process) and deep-copied; a mapping proxy can be neither.
        self._circumplexes = {
            (circ.name, circ.version): (circ, digest) for circ, digest in circumplexes
        }
        self._angle_sets = {
            (found.name, found.version): (found, digest) for found, digest in angle_sets
        }

    def get_circumplex(self, name: str, version: str) -> tuple[Circumplex, str] | None:
        """Return a registered circumplex and its file hash.

        Parameters
        ----------
        name, version : str
            Identity of the circumplex.

        Returns
        -------
        tuple of (Circumplex, str) or None
            The circumplex and the ``h1`` hash of its file; ``None`` when none is registered
            under that name and version.
        """
        return self._circumplexes.get((name, version))

    def get_angle_set(self, name: str, version: str) -> tuple[AngleSet, str] | None:
        """Return a registered angle set and its file hash.

        Parameters
        ----------
        name, version : str
            Identity of the set.

        Returns
        -------
        tuple of (AngleSet, str) or None
            The set and the ``h1`` hash of its file; ``None`` when none is registered under
            that name and version.
        """
        return self._angle_sets.get((name, version))


@dataclasses.dataclass(frozen=True, eq=False)
class ProjectContext:
    """What a survey read inside a project carries from that project.

    ``project()`` applies it exactly as running the projection inside the project does.

    Parameters
    ----------
    settings : tuple of (str, dict)
        The project's ``settings.toml`` as ``read_settings_file`` returned it when the
        survey was read: the profile it extends and its sections.
    instruments : Instruments
        The project's registered circumplexes and angle sets.
    """

    settings: tuple[str, Sections]
    instruments: Instruments


def find_circumplex(
    name: str, version: str, instruments: Instruments | None = None
) -> tuple[Circumplex, str]:
    """Look a circumplex up among the registered ones, then the shipped ones.

    Parameters
    ----------
    name, version : str
        Identity of the circumplex.
    instruments : Instruments, optional
        The registered instruments to check first; ``None`` means shipped data only.

    Returns
    -------
    tuple of (Circumplex, str)
        The circumplex and its hash: a registered file's hash, or a shipped file's pin.

    Raises
    ------
    DataReferenceError
        If the circumplex is neither registered nor shipped; the message lists the shipped
        ones.
    DataIntegrityError
        If the shipped file does not match its pin.
    """
    registered = None if instruments is None else instruments.get_circumplex(name, version)
    if registered is not None:
        return registered
    shipped = circumplex(name, version)
    return shipped, _data.pin(_data.relpath(_CIRCUMPLEX_PREFIX, name, version))


def find_angle_set(
    name: str, version: str, instruments: Instruments | None = None
) -> tuple[AngleSet, str]:
    """Look an angle set up among the registered ones, then the shipped ones.

    Parameters
    ----------
    name, version : str
        Identity of the set.
    instruments : Instruments, optional
        The registered instruments to check first; ``None`` means shipped data only.

    Returns
    -------
    tuple of (AngleSet, str)
        The set and its hash: a registered file's hash, or a shipped file's pin.

    Raises
    ------
    DataReferenceError
        If the set is neither registered nor shipped; the message lists the shipped ones.
    DataIntegrityError
        If the shipped file does not match its pin.
    """
    registered = None if instruments is None else instruments.get_angle_set(name, version)
    if registered is not None:
        return registered
    return angle_set(name, version), angle_set_pin(name, version)


def read_circumplex(path: str | os.PathLike[str]) -> Circumplex:
    """Read a circumplex from a TOML file in the shipped format.

    Parameters
    ----------
    path : str or os.PathLike
        The TOML file, UTF-8 encoded.

    Returns
    -------
    Circumplex
        The validated circumplex.

    Raises
    ------
    DataReferenceError
        If the file does not exist.
    SettingsError
        If the file is not valid TOML or fails validation; the message names the file and
        keeps pydantic's field paths.
    """
    text = read_user_file(path, what="circumplex file", error=DataReferenceError)
    return from_toml(Circumplex, text, context=f"circumplex file {os.fspath(path)!r}")
