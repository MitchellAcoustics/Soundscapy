"""Fixtures shared by the workspace tests."""

from __future__ import annotations

import builtins
import io

import pytest


def _crlf_unless_newline_is_given(real_open):
    def open_(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, **kwargs):
        if newline is None and "b" not in mode and any(flag in mode for flag in "wax+"):
            newline = "\r\n"
        return real_open(file, mode, buffering, encoding, errors, newline, **kwargs)

    return open_


@pytest.fixture
def windows_newlines(monkeypatch, tmp_path):
    """Turn ``\\n`` into ``\\r\\n`` in every text write that leaves ``newline`` unset.

    Windows does this and POSIX does not, so without it a dropped ``newline="\\n"`` would
    fail only on the Windows runner.
    """
    monkeypatch.setattr(io, "open", _crlf_unless_newline_is_given(io.open))
    monkeypatch.setattr(builtins, "open", _crlf_unless_newline_is_given(builtins.open))
    probe = tmp_path / "probe.txt"
    probe.write_text("a\n", encoding="utf-8")
    assert probe.read_bytes() == b"a\r\n"  # the simulation is active
