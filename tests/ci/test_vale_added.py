"""Unit tests for ``scripts/ci/vale_added.py``."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "ci" / "vale_added.py"


def _load_vale_added():
    spec = importlib.util.spec_from_file_location("vale_added", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_added_lines_includes_symlink_to_regular_file_typechange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symlink replaced by a regular file reports every line of the regular file and no line zero."""
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    (tmp_path / "target.md").write_text("# Target\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").symlink_to("target.md")
    subprocess.run(["git", "add", "target.md", "AGENTS.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, env=env, check=True)
    subprocess.run(["git", "branch", "base"], cwd=tmp_path, check=True)

    (tmp_path / "AGENTS.md").unlink()
    (tmp_path / "AGENTS.md").write_text("# Native\n\nBody line.\n", encoding="utf-8")
    subprocess.run(["git", "add", "AGENTS.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "replace symlink"], cwd=tmp_path, env=env, check=True)

    monkeypatch.chdir(tmp_path)
    vale_added = _load_vale_added()
    assert vale_added.added_lines("base") == {"AGENTS.md": {1, 2, 3}}
