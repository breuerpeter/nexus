"""Unit tests for ``scripts/ci/vale_added.py``."""

from __future__ import annotations

import importlib.util
import os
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


def _clean_git_env() -> dict[str, str]:
    """Preserve PATH while isolating repository-level git environment variables."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        }
    )
    return env


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, env=_clean_git_env(), check=True)


def _isolate_process_git_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)


def test_added_lines_includes_symlink_to_regular_file_typechange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symlink replaced by a regular file reports every line of the regular file and no line zero."""
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "target.md").write_text("# Target\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").symlink_to("target.md")
    _git(tmp_path, "add", "target.md", "AGENTS.md")
    _git(tmp_path, "commit", "-q", "-m", "init")
    _git(tmp_path, "branch", "base")

    (tmp_path / "AGENTS.md").unlink()
    (tmp_path / "AGENTS.md").write_text("# Native\n\nBody line.\n", encoding="utf-8")
    _git(tmp_path, "add", "AGENTS.md")
    _git(tmp_path, "commit", "-q", "-m", "replace symlink")

    _isolate_process_git_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    vale_added = _load_vale_added()
    assert vale_added.added_lines("base") == {"AGENTS.md": {1, 2, 3}}


def test_added_lines_ignores_triple_plus_content_inside_hunk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An added line starting with double plus inside a hunk never hides later hunks."""
    _git(tmp_path, "init", "-q", "-b", "main")
    base_lines = [f"Line {i}.\n" for i in range(1, 11)]
    (tmp_path / "doc.md").write_text("".join(base_lines), encoding="utf-8")
    _git(tmp_path, "add", "doc.md")
    _git(tmp_path, "commit", "-q", "-m", "init")
    _git(tmp_path, "branch", "base")

    updated = list(base_lines)
    updated[1] = "++ example\n"
    updated[8] = "Added prose in second hunk.\n"
    (tmp_path / "doc.md").write_text("".join(updated), encoding="utf-8")
    _git(tmp_path, "add", "doc.md")
    _git(tmp_path, "commit", "-q", "-m", "two hunks with triple-plus line")

    _isolate_process_git_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    vale_added = _load_vale_added()
    assert vale_added.added_lines("base") == {"doc.md": {2, 9}}


def test_added_lines_handles_diff_noprefix_and_mnemonic_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Repository diff prefix settings never drop typechanged files."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "diff.noprefix", "true")
    (tmp_path / "target.md").write_text("# Target\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").symlink_to("target.md")
    _git(tmp_path, "add", "target.md", "AGENTS.md")
    _git(tmp_path, "commit", "-q", "-m", "init")
    _git(tmp_path, "branch", "base")

    (tmp_path / "AGENTS.md").unlink()
    (tmp_path / "AGENTS.md").write_text("# Native\n\nBody line.\n", encoding="utf-8")
    _git(tmp_path, "add", "AGENTS.md")
    _git(tmp_path, "commit", "-q", "-m", "replace symlink under noprefix")

    _isolate_process_git_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    vale_added = _load_vale_added()
    assert vale_added.added_lines("base") == {"AGENTS.md": {1, 2, 3}}

    _git(tmp_path, "config", "diff.noprefix", "false")
    _git(tmp_path, "config", "diff.mnemonicPrefix", "true")
    assert vale_added.added_lines("base") == {"AGENTS.md": {1, 2, 3}}
