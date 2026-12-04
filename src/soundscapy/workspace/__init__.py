"""The user's workspace: project folders, attaching and exporting results, settings files."""

from __future__ import annotations

from soundscapy.workspace._io import attach, export
from soundscapy.workspace._project import (
    add_dataset,
    add_table,
    context_table,
    init_project,
    open_dataset,
    register_angle_set,
    register_circumplex,
)
from soundscapy.workspace._runs import export_run, read_coordinates, read_run, run, save_run
from soundscapy.workspace._settings import save_settings

__all__ = [
    "add_dataset",
    "add_table",
    "attach",
    "context_table",
    "export",
    "export_run",
    "init_project",
    "open_dataset",
    "read_coordinates",
    "read_run",
    "register_angle_set",
    "register_circumplex",
    "run",
    "save_run",
    "save_settings",
]
