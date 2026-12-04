"""Instruments: response scales, circumplexes and angle sets."""

from __future__ import annotations

from soundscapy.instrument.angles import AngleSet, AngleSetRef, angle_set, read_angle_set
from soundscapy.instrument.circumplex import Circumplex, circumplex
from soundscapy.instrument.lookup import read_circumplex
from soundscapy.instrument.scale import Scale

__all__ = [
    "AngleSet",
    "AngleSetRef",
    "Circumplex",
    "Scale",
    "angle_set",
    "circumplex",
    "read_angle_set",
    "read_circumplex",
]
