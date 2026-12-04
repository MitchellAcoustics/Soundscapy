"""``init_project`` and the project reader: what a new project holds, and what is refused."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tomllib

import pytest

import soundscapy
from soundscapy.errors import ProjectFormatError
from soundscapy.profiles import read_settings_file
from soundscapy.workspace import init_project
from soundscapy.workspace._records import Manifest, ProjectFile
from soundscapy.workspace._store import read_project

_EMPTY = Manifest(revision=0, datasets={}, runs={}, angle_sets=(), circumplexes=())
# The files and folders of a new project (spec section 6.18, with the circumplexes folder
# and the .gitattributes file this slice adds).
_FILES = {"soundscapy-project.toml", "settings.toml", "manifest.json", ".gitattributes"}
_FOLDERS = {"angle_sets", "circumplexes", "datasets", "figures", "runs"}


def test_init_project_creates_the_files_and_empty_folders(tmp_path):
    root = init_project(tmp_path / "study")
    assert root == tmp_path / "study"
    assert {path.name for path in root.iterdir()} == _FILES | _FOLDERS
    for name in _FOLDERS:
        assert list((root / name).iterdir()) == [], name
    project = tomllib.loads((root / "soundscapy-project.toml").read_text(encoding="utf-8"))
    assert project.keys() == {"format", "created_utc", "soundscapy_version"}
    assert project["format"] == 1
    assert project["soundscapy_version"] == soundscapy.__version__
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", project["created_utc"])
    assert json.loads((root / "manifest.json").read_text(encoding="utf-8")) == {
        "revision": 0,
        "datasets": {},
        "runs": {},
        "angle_sets": [],
        "circumplexes": [],
    }


def test_the_settings_file_extends_the_default_profile_with_no_overrides(tmp_path):
    root = init_project(tmp_path / "study")
    assert read_settings_file(root / "settings.toml") == ("sal-2026@1", {})


def test_git_keeps_the_line_ends_of_the_hash_checked_files(tmp_path):
    root = init_project(tmp_path / "study")
    lines = (root / ".gitattributes").read_text(encoding="utf-8").splitlines()
    rules = [line for line in lines if line and not line.startswith("#")]
    assert rules == [
        "datasets/** -text",
        "angle_sets/** -text",
        "circumplexes/** -text",
        "runs/** -text",
        "manifest.json -text",
        ".staging/** -text",
    ]


_GIT = shutil.which("git")


@pytest.mark.skipif(_GIT is None, reason="git is not on PATH")
def test_a_git_clone_that_converts_line_ends_keeps_the_manifest_and_staging_bytes(
    tmp_path, monkeypatch
):
    # As git exports them to a hook's commands, which may run these tests, here naming a
    # repository the git calls below must leave alone.
    hook_repository = tmp_path / "hook-repository.git"
    monkeypatch.setenv("GIT_DIR", str(hook_repository))
    monkeypatch.setenv("GIT_INDEX_FILE", str(hook_repository / "index"))
    # A user's own git attributes and ignore files, which the git calls below must not pick
    # up: these would check settings.toml out unconverted, and leave .staging/ uncommitted.
    user_config = tmp_path / "user-config"
    (user_config / "git").mkdir(parents=True)
    (user_config / "git" / "attributes").write_bytes(b"* text=auto eol=lf\n")
    (user_config / "git" / "ignore").write_bytes(b".staging/\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(user_config))
    root = init_project(tmp_path / "study")
    # What a change killed mid-commit leaves, which a project can be committed with: settling
    # it compares manifest.json's bytes with the journal's hash, and puts the old copy back.
    staged = {
        ".staging/0123456789abcdef/journal.json": b'{\n  "manifest_hash": "h1-sha256:a"\n}\n',
        ".staging/0123456789abcdef/old/runs/r1/table.csv": b"id,city\nA,Venice\n",
    }
    for relpath, data in staged.items():
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_bytes(data)
    kept = {"manifest.json": (root / "manifest.json").read_bytes(), **staged}
    # Only the git settings given here apply. HOME and XDG_CONFIG_HOME name an empty folder,
    # so the user's config, attributes and ignore files are not read, on any git version, and
    # GIT_CONFIG_NOSYSTEM and GIT_ATTR_NOSYSTEM leave out the system's config and attributes.
    # Every inherited GIT_ variable is left out too: git exports GIT_DIR and GIT_INDEX_FILE
    # to a hook's commands, and with them these git calls would commit to that repository
    # instead, and GIT_CONFIG_PARAMETERS would pass a parent's "git -c" settings on.
    no_settings = tmp_path / "git-home"
    no_settings.mkdir()
    inherited = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    env = inherited | {
        "HOME": str(no_settings),
        "XDG_CONFIG_HOME": str(no_settings),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ATTR_NOSYSTEM": "1",
    }
    author = ["-c", "user.name=soundscapy", "-c", "user.email=tests@example.invalid"]

    def git(*args: str) -> None:
        assert _GIT is not None  # the test is skipped without git
        subprocess.run([_GIT, *author, *args], env=env, check=True, capture_output=True)

    git("-C", str(root), "init", "-q")
    git("-C", str(root), "add", "-A")
    git("-C", str(root), "commit", "-q", "-m", "a project")
    clone = tmp_path / "clone"
    # Git for Windows checks out with core.autocrlf=true by default.
    git("clone", "-q", "--config", "core.autocrlf=true", str(root), str(clone))
    # The clone converts line ends where .gitattributes does not stop it, as in settings.toml.
    assert b"\r\n" in (clone / "settings.toml").read_bytes()
    for relpath, data in kept.items():
        assert (clone / relpath).read_bytes() == data, relpath
    assert not hook_repository.exists()


@pytest.mark.usefixtures("windows_newlines")
def test_every_file_init_writes_has_lf_line_ends(tmp_path):
    root = init_project(tmp_path / "study")
    for name in _FILES:
        assert b"\r" not in (root / name).read_bytes(), name


def test_init_project_succeeds_on_an_empty_folder(tmp_path):
    folder = tmp_path / "study"
    folder.mkdir()
    init_project(folder)
    assert read_project(folder) == _EMPTY


@pytest.mark.parametrize("name", [".DS_Store", "Thumbs.db", "desktop.ini"])
def test_init_project_succeeds_on_a_folder_holding_only_an_os_metadata_file(tmp_path, name):
    # macOS Finder and Windows Explorer write these into a folder a user opens.
    folder = tmp_path / "study"
    folder.mkdir()
    (folder / name).write_bytes(b"written by the file browser")
    init_project(folder)
    assert read_project(folder) == _EMPTY
    assert (folder / name).read_bytes() == b"written by the file browser"


def test_init_project_refuses_a_folder_that_is_not_empty(tmp_path):
    folder = tmp_path / "study"
    folder.mkdir()
    (folder / ".DS_Store").write_bytes(b"")
    (folder / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(folder)))) as err:
        init_project(folder)
    # The message names what the folder holds, not the file Finder hides.
    assert "'notes.txt'" in str(err.value)
    assert ".DS_Store" not in str(err.value)
    assert sorted(path.name for path in folder.iterdir()) == [".DS_Store", "notes.txt"]


def _contents(folder):
    return {path.name: path.read_bytes() if path.is_file() else None for path in folder.iterdir()}


def test_init_project_refuses_an_existing_project(tmp_path):
    root = init_project(tmp_path / "study")
    before = _contents(root)
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(root)))):
        init_project(root)
    assert _contents(root) == before


# --- The reader every workspace function starts with --------------------------------------------


def test_the_reader_returns_the_manifest_of_a_valid_project_file(tmp_path):
    root = init_project(tmp_path / "study")
    manifest = read_project(root)
    text = (root / "soundscapy-project.toml").read_text(encoding="utf-8")
    project = ProjectFile.model_validate(tomllib.loads(text))
    assert isinstance(project, ProjectFile)
    assert project.format == 1
    assert project.soundscapy_version == soundscapy.__version__
    assert manifest == _EMPTY
    assert read_project(str(root)) == manifest


def test_a_folder_without_a_project_file_is_not_a_project(tmp_path):
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(tmp_path)))):
        read_project(tmp_path)
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(tmp_path / "missing")))):
        read_project(tmp_path / "missing")


@pytest.mark.parametrize(
    "data",
    [
        b"format = 1\ncreated_utc = ",  # not TOML
        b'format = 1\nsoundscapy_version = "0.9"\n',  # created_utc is missing
        b'format = 1\ncreated_utc = 2026\nsoundscapy_version = "0.9"\n',  # not text
        b'format = 1\ncreated_utc = "2026"\nsoundscapy_version = "0.9"\nextra = 1\n',
        b'format = 1\ncreated_utc = "\xff"\nsoundscapy_version = "0.9"\n',  # not UTF-8
        b'created_utc = "2026"\nsoundscapy_version = "0.9"\n',  # no format
    ],
    ids=["not-toml", "missing-field", "wrong-type", "unknown-field", "not-utf8", "no-format"],
)
def test_a_malformed_project_file_raises(tmp_path, data):
    root = init_project(tmp_path / "study")
    path = root / "soundscapy-project.toml"
    path.write_bytes(data)
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(path)))):
        read_project(root)


@pytest.mark.parametrize(
    ("value", "shown"), [("2", "2"), ("0", "0"), ("true", "True"), ("1.0", "1.0"), ('"1"', "'1'")]
)
def test_a_project_of_another_format_raises(tmp_path, value, shown):
    root = init_project(tmp_path / "study")
    path = root / "soundscapy-project.toml"
    text = path.read_text(encoding="utf-8").replace("format = 1", f"format = {value}")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ProjectFormatError, match=re.escape(f"has format {shown};")) as err:
        read_project(root)
    assert repr(str(path)) in str(err.value)


_LISTS = b'"datasets": {}, "runs": {}, "angle_sets": [], "circumplexes": []'


@pytest.mark.parametrize(
    "data",
    [
        None,
        b"{",
        b'{"revision": 0, "datasets": {}, "runs": {}, "angle_sets": []}',
        b'"\xff"',
        b"{" + _LISTS + b"}",
        b'{"revision": -1, ' + _LISTS + b"}",
        b'{"revision": true, ' + _LISTS + b"}",
    ],
    ids=[
        "missing",
        "not-json",
        "missing-field",
        "not-utf8",
        "no-revision",
        "negative-revision",
        "boolean-revision",
    ],
)
def test_a_missing_or_malformed_manifest_raises(tmp_path, data):
    root = init_project(tmp_path / "study")
    path = root / "manifest.json"
    if data is None:
        path.unlink()
    else:
        path.write_bytes(data)
    with pytest.raises(ProjectFormatError, match=re.escape(repr(str(path)))):
        read_project(root)
