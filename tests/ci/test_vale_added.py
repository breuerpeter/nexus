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
    """Preserve PATH while isolating all repository-level git environment variables."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "LC_ALL": "C",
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


def test_added_lines_isolates_pathspec_and_diff_env_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Production git invocation ignores inherited pathspec and diff environment overrides."""
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "doc.md").write_text("Unchanged line 1.\nOriginal line 2.\nUnchanged line 3.\n", encoding="utf-8")
    _git(tmp_path, "add", "doc.md")
    _git(tmp_path, "commit", "-q", "-m", "init")
    _git(tmp_path, "branch", "base")

    (tmp_path / "doc.md").write_text("Unchanged line 1.\nEdited line 2.\nUnchanged line 3.\n", encoding="utf-8")
    _git(tmp_path, "add", "doc.md")
    _git(tmp_path, "commit", "-q", "-m", "edit line 2")

    _isolate_process_git_env(monkeypatch)
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")
    monkeypatch.setenv("GIT_GLOB_PATHSPECS", "1")
    monkeypatch.setenv("GIT_NOGLOB_PATHSPECS", "1")
    monkeypatch.setenv("GIT_ICASE_PATHSPECS", "1")
    monkeypatch.setenv("GIT_DIFF_OPTS", "--unified=1")
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", "/bin/false")
    monkeypatch.chdir(tmp_path)
    vale_added = _load_vale_added()
    assert vale_added.added_lines("base") == {"doc.md": {2}}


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


def test_added_lines_handles_diff_prefixes_and_dst_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Repository diff prefix settings never drop files or change headers."""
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

    _git(tmp_path, "config", "diff.mnemonicPrefix", "false")
    _git(tmp_path, "config", "diff.dstPrefix", "w/")
    assert vale_added.added_lines("base") == {"AGENTS.md": {1, 2, 3}}


def test_added_lines_handles_utf8_filename_typechange(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unicode file paths stay unquoted across symlink-to-file typechanges."""
    _git(tmp_path, "init", "-q", "-b", "main")
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "target.md").write_text("# Target\n", encoding="utf-8")
    (docs_dir / "café.md").symlink_to("target.md")
    _git(tmp_path, "add", "docs/target.md", "docs/café.md")
    _git(tmp_path, "commit", "-q", "-m", "init")
    _git(tmp_path, "branch", "base")

    (docs_dir / "café.md").unlink()
    (docs_dir / "café.md").write_text("# Café\n\nBody line.\n", encoding="utf-8")
    _git(tmp_path, "add", "docs/café.md")
    _git(tmp_path, "commit", "-q", "-m", "replace utf8 symlink")

    _isolate_process_git_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    vale_added = _load_vale_added()
    assert vale_added.added_lines("base") == {"docs/café.md": {1, 2, 3}}


def test_added_lines_handles_inter_hunk_context_and_blank_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inter-hunk context and blank empty context lines never desync hunk counting or mark unchanged lines."""
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "diff.interHunkContext", "1")
    _git(tmp_path, "config", "diff.suppressBlankEmpty", "true")
    (tmp_path / "doc.md").write_text("First line.\n\nThird line.\n", encoding="utf-8")
    _git(tmp_path, "add", "doc.md")
    _git(tmp_path, "commit", "-q", "-m", "init")
    _git(tmp_path, "branch", "base")

    (tmp_path / "doc.md").write_text("First updated.\n\nThird updated.\n", encoding="utf-8")
    _git(tmp_path, "add", "doc.md")
    _git(tmp_path, "commit", "-q", "-m", "edit around blank line")

    _isolate_process_git_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    vale_added = _load_vale_added()
    assert vale_added.added_lines("base") == {"doc.md": {1, 3}}

    synthetic = "\n".join(
        [
            "diff --git a/doc.md b/doc.md",
            "--- a/doc.md",
            "+++ b/doc.md",
            "@@ -1,4 +1,4 @@",
            " Unchanged header.",
            "-First line.",
            "+First updated.",
            "",
            "-Third line.",
            "+Third updated.",
            "diff --git a/next.md b/next.md",
            "--- a/next.md",
            "+++ b/next.md",
            "@@ -1 +1 @@",
            "-Old.",
            "+New.",
        ]
    )
    assert vale_added._parse_diff(synthetic) == {"doc.md": {2, 4}, "next.md": {1}}

    # Form feeds and Unicode line separators stay inside their LF-delimited diff line.
    form_feed = "diff --git a/a.py b/a.py\n--- /dev/null\n+++ b/a.py\n@@ -0,0 +1,2 @@\n+\f\n+# Example.\n"
    assert vale_added._parse_diff(form_feed) == {"a.py": {1, 2}}
    unicode_ls = "diff --git a/x.md b/x.md\n--- /dev/null\n+++ b/x.md\n@@ -0,0 +1,3 @@\n+a\u2028\n+b\n+c\n"
    assert vale_added._parse_diff(unicode_ls) == {"x.md": {1, 2, 3}}


def test_added_lines_preserves_bare_cr_and_spaced_filenames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end added_lines preserves bare carriage returns and paths containing spaces."""
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "cr.md").write_bytes(b"old\r text\n")
    _git(tmp_path, "add", "cr.md")
    _git(tmp_path, "commit", "-q", "-m", "init")
    _git(tmp_path, "branch", "base")

    (tmp_path / "cr.md").write_bytes(b"Updated line.\n")
    (tmp_path / "multi_cr.md").write_bytes(b"one\r\r\ntwo\nthree\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "my guide.md").write_text("Hello world.\n", encoding="utf-8")
    (tmp_path / 'guide"v2".md').write_text("Quoted filename.\n", encoding="utf-8")
    _git(tmp_path, "add", "cr.md", "multi_cr.md", "docs/my guide.md", 'guide"v2".md')
    _git(tmp_path, "commit", "-q", "-m", "edit cr and add spaced and quoted paths")

    _isolate_process_git_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    vale_added = _load_vale_added()
    assert vale_added.added_lines("base") == {
        "cr.md": {1},
        "multi_cr.md": {1, 2, 3},
        "docs/my guide.md": {1},
        'guide"v2".md': {1},
    }


def test_parse_diff_fails_closed_on_unrecognized_header() -> None:
    """An unrecognized diff destination header raises RuntimeError instead of skipping the file."""
    vale_added = _load_vale_added()
    bad_diff = "diff --git a/x.md b/x.md\n--- a/x.md\n+++ w/x.md\n@@ -0,0 +1 @@\n+Line.\n"
    with pytest.raises(RuntimeError, match="unrecognized diff header"):
        vale_added._parse_diff(bad_diff)
