"""Mechanical drift guards for agent docs, decision records, and justfile recipes."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
AGENTS_MD, CONTRIBUTING_MD, ARCHITECTURE_MD = REPO / "AGENTS.md", REPO / "CONTRIBUTING.md", REPO / "ARCHITECTURE.md"
README_MD, DECISIONS_DIR, JUSTFILE, MKDOCS_YML = (
    REPO / "README.md",
    REPO / "docs" / "decisions",
    REPO / "justfile",
    REPO / "mkdocs.yml",
)
EXPECTED_AGENT_DOCS = (
    "AGENTS.md",
    "docs/AGENTS.md",
    "nexus_uav/_src/peers/AGENTS.md",
    "nexus_uav/_src/peers/kit/AGENTS.md",
    "nexus_uav/_src/rendering/AGENTS.md",
    "nexus_uav/_src/usd/AGENTS.md",
    "nexus_uav/examples/AGENTS.md",
    "scripts/assets/AGENTS.md",
)
REQUIRED_ADRS = (
    "001-workspace-split.md",
    "002-render-backends.md",
    "003-cpu-first-ci.md",
    "004-px4-bridge-strategy.md",
)
MAX_AGENTS_LINES, MAX_AGENTS_CHARS = 75, 7500
MAX_ARCH_LINES, MAX_ARCH_CHARS = 115, 10000
MAX_ADR_LINES, MAX_ADR_CHARS = 45, 4000
FORBIDDEN_TERMS = ("claude.md", "kitpeer", "cesium", "nexus-kit", "freefly", "isaacsim", "omni.kit")
PERSONAL_TERMS = ("breuerpeter", "@gmail.com")
_NON_PATH_PREFIXES = ("origin/", "upstream/")
_SHELL_LANGS = {"", "sh", "bash", "zsh", "shell", "console", "fish"}
_JUST_VAL_FLAGS = set(
    "-f --justfile -d --working-directory -E --dotenv-path -e --dotenv-filename --color --shell --shell-arg --chooser".split()
)
_FENCE_OPEN = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_MD_LINK = re.compile(
    r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*(?:<([^>\n]+)>|([^)\s]+))(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)",
    re.DOTALL,
)
_MD_IMAGE = re.compile(
    r"!\[[^\[\]]*\]\(\s*(?:<([^>\n]+)>|([^)\s]+))(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)",
    re.DOTALL,
)
_MD_REF = re.compile(r"^[ ]{0,3}\[[^\]]+\]:[ \t]*(?:\n[ \t]*)?(?:<([^>\n]+)>|([^\s]+))", re.MULTILINE)
_JUST_RECIPE = re.compile(r"^@?([A-Za-z_][A-Za-z0-9_-]*)(?:\s+(?:[^:'\"]|'[^']*'|\"[^\"]*\")*)?:(?!=)")
_JUST_ALIAS = re.compile(r"^alias\s+([A-Za-z_][A-Za-z0-9_-]*)\s*:=")
_RECIPE_TOK = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_STATUS_LINE = re.compile(r"^Status:\s+(accepted|proposed|superseded|deprecated)\b", re.IGNORECASE)


class _MkDocsLoader(yaml.SafeLoader):
    """YAML safe loader ignoring MkDocs custom tags."""


_MkDocsLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda *_: None)
_MkDocsLoader.add_multi_constructor("!", lambda *_: None)


def _tracked_files(repo: Path = REPO, *patterns: str) -> list[str] | None:
    git_env = {**os.environ, "LC_ALL": "C"}
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=repo,
            env=git_env,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if top.returncode != 0:
        if "not a git repository" in top.stderr.lower():
            return None
        raise RuntimeError(f"git rev-parse failed: {top.stderr.strip()}")
    if Path(top.stdout.strip()).resolve() != repo.resolve():
        return None
    cmd = ["git", "ls-files", *(["--", *patterns] if patterns else [])]
    return subprocess.run(cmd, cwd=repo, env=git_env, capture_output=True, text=True, check=True).stdout.splitlines()


def _split_fences(text: str) -> tuple[str, list[str]]:
    prose, cmds, char, length, lang, buf = [], [], "", 0, "", ""
    for line in text.splitlines():
        if not char:
            m = _FENCE_OPEN.match(line)
            if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):
                char, length = m.group(1)[0], len(m.group(1))
                lang = m.group(2).strip().split()[0].lower() if m.group(2).strip() else ""
            else:
                prose.append(line)
        elif re.match(rf"^[ \t]*{re.escape(char)}{{{length},}}[ \t]*$", line):
            if buf:
                cmds.append(buf)
            char, length, lang, buf = "", 0, "", ""
        elif lang in _SHELL_LANGS:
            buf = f"{buf} {line.rstrip()[:-1]}" if line.rstrip().endswith("\\") else f"{buf} {line}"
            if not line.rstrip().endswith("\\"):
                cmds.append(buf)
                buf = ""
    if buf:
        cmds.append(buf)
    return "\n".join(prose), cmds


def _headings(text: str, level: int) -> list[str]:
    prefix = "#" * level + " "
    return [line for line in _split_fences(text)[0].splitlines() if line.startswith(prefix)]


def _anchors(text: str) -> set[str]:
    counts: dict[str, int] = {}
    out: set[str] = set()
    for line in _split_fences(text)[0].splitlines():
        if m := re.match(r"^#{1,6}\s+(.*?)\s*#*$", line):
            clean = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", m.group(1))
            clean = re.sub(r"(?<!\w)_+|_+(?!\w)", "", re.sub(r"[`*~]", "", clean))
            clean = re.sub(r"[^\w\s-]", "", clean.strip().lower())
            base = re.sub(r"\s+", "-", clean)
            n = counts.get(base, 0)
            counts[base] = n + 1
            out.add(base if n == 0 else f"{base}-{n}")
    return out


def _holding_today(text: str) -> str:
    prose = _split_fences(text)[0]
    m = re.search(r"^## Holding today\n(.*?)(?=^## |\Z)", prose, re.MULTILINE | re.DOTALL)
    return m.group(1).strip() if m else ""


def _budget_errors(name: str, text: str, max_lines: int, max_chars: int) -> list[str]:
    n_lines = len(text.splitlines())
    return ([f"{name}: {n_lines} lines > {max_lines}"] if n_lines > max_lines else []) + (
        [f"{name}: {len(text)} chars > {max_chars}"] if len(text) > max_chars else []
    )


def _target_exists(base: Path, rel: str, repo: Path, tracked: set[str] | None) -> bool:
    clean = rel.rstrip("/")
    candidate = (base / clean).resolve() if clean else None
    if candidate is None or not candidate.exists():
        return False
    try:
        rel_repo = candidate.relative_to(repo.resolve()).as_posix()
    except ValueError:
        return False
    return tracked is None or rel_repo in tracked or any(p.startswith(f"{rel_repo}/") for p in tracked)


def _missing_links(text: str, base: Path, repo: Path = REPO, tracked: set[str] | None = None) -> list[str]:
    prose = _split_fences(text)[0]
    masked = _INLINE_CODE.sub("", prose)
    targets = [m.group(1) or m.group(2) for m in _MD_LINK.finditer(masked)]
    targets += [m.group(1) or m.group(2) for m in _MD_IMAGE.finditer(masked)]
    targets += [m.group(1) or m.group(2) for m in _MD_REF.finditer(prose)]
    missing = set()
    for raw in targets:
        if "://" in raw or raw.startswith("mailto:"):
            continue
        path_part, _, frag = raw.partition("#")
        rel = path_part.split("?", 1)[0]
        if not rel:
            if frag and frag.lower() not in _anchors(text):
                missing.add(raw)
            continue
        if not _target_exists(base, rel, repo, tracked):
            missing.add(raw)
            continue
        dest = (base / rel.rstrip("/")).resolve()
        if frag and dest.is_file() and dest.suffix.lower() == ".md":
            if frag.lower() not in _anchors(dest.read_text(encoding="utf-8")):
                missing.add(raw)
    return sorted(missing)


def _missing_paths(text: str, base: Path, repo: Path = REPO, tracked: set[str] | None = None) -> list[str]:
    missing = set()
    for match in _INLINE_CODE.finditer(_split_fences(text)[0]):
        for raw in match.group(1).split():
            if any(ch in raw for ch in "()[]*<>{}$@&|"):
                continue
            tok = (raw.split("=", 1)[1] if raw.startswith("-") and "=" in raw else raw).strip(",;:\"'")
            tok = tok.split("::", 1)[0]
            if (
                tok
                and "/" in tok
                and "=" not in tok
                and "://" not in tok
                and not tok.startswith(("/", "~/", "-", *_NON_PATH_PREFIXES))
            ):
                if not (_target_exists(repo, tok, repo, tracked) or _target_exists(base, tok, repo, tracked)):
                    missing.add(tok)
    return sorted(missing)


def _justfile_recipes(text: str) -> set[str]:
    out = set()
    for line in text.splitlines():
        if not line or line[0].isspace() or line.startswith(("#", "[")):
            continue
        if m := _JUST_ALIAS.match(line):
            out.add(m.group(1))
        elif (
            line.split(None, 1)[0] not in {"set", "export", "import", "mod"}
            and (m := _JUST_RECIPE.match(line))
            and ":=" not in m.group(0)
        ):
            out.add(m.group(1))
    return out


def _referenced_just_recipes(text: str) -> list[str]:
    prose, cmds = _split_fences(text)
    cmds += [m.group(1) for m in _INLINE_CODE.finditer(prose)]
    found = set()
    for cmd in cmds:
        for seg in re.split(r"&&|\|\||[;|]", cmd):
            try:
                args = shlex.split(seg, comments=True)
            except ValueError:
                args = seg.split()
            args = args[1:] if args and args[0] == "$" else args
            if "just" not in args:
                continue
            i = args.index("just") + 1
            while i < len(args):
                t = args[i]
                if t == "--set":
                    i += 3
                elif t in _JUST_VAL_FLAGS:
                    i += 2
                elif t.startswith("-") or "=" in t:
                    i += 1
                else:
                    if _RECIPE_TOK.match(t):
                        found.add(t)
                    break
    return sorted(found)


def _mkdocs_decision_nav(text: str) -> list[str]:
    def walk(node: Any) -> list[str]:
        if isinstance(node, str):
            return [node]
        items = node.values() if isinstance(node, dict) else node if isinstance(node, list) else []
        return [p for v in items for p in walk(v)]

    nav = (yaml.load(text, Loader=_MkDocsLoader) or {}).get("nav", [])
    return sorted(p for p in walk(nav) if p.startswith("decisions/") and p.endswith(".md"))


def test_tracked_agent_docs_and_zero_claude_md() -> None:
    tracked_agents = _tracked_files(REPO, "*AGENTS.md")
    if tracked_agents is None:
        pytest.skip("git unavailable or outside a git worktree")
    assert sorted(tracked_agents) == sorted(EXPECTED_AGENT_DOCS)
    assert all((REPO / rel).is_file() and not (REPO / rel).is_symlink() for rel in EXPECTED_AGENT_DOCS)
    assert _tracked_files(REPO, "*CLAUDE.md") == []
    assert _tracked_files(REPO, "CONTRIBUTING.md") == ["CONTRIBUTING.md"]
    assert CONTRIBUTING_MD.is_symlink() and CONTRIBUTING_MD.resolve() == AGENTS_MD.resolve()


def test_budgets_and_architecture_headings() -> None:
    agents, arch = AGENTS_MD.read_text(encoding="utf-8"), ARCHITECTURE_MD.read_text(encoding="utf-8")
    assert _headings(agents, 1) and _budget_errors("AGENTS.md", agents, MAX_AGENTS_LINES, MAX_AGENTS_CHARS) == []
    assert _headings(arch, 1) and _budget_errors("ARCHITECTURE.md", arch, MAX_ARCH_LINES, MAX_ARCH_CHARS) == []
    assert {"## Holding today", "## Planned target architecture"} <= set(_headings(arch, 2))


def test_decision_records_and_mkdocs_nav_parity() -> None:
    adrs = sorted(DECISIONS_DIR.glob("*.md"))
    assert set(REQUIRED_ADRS) <= {a.name for a in adrs}
    for adr in adrs:
        text = adr.read_text(encoding="utf-8")
        assert _headings(text, 1) and len(_headings(text, 2)) >= 2
        assert any(_STATUS_LINE.match(line.strip()) for line in _split_fences(text)[0].splitlines())
        assert _budget_errors(adr.name, text, MAX_ADR_LINES, MAX_ADR_CHARS) == []
    assert _mkdocs_decision_nav(MKDOCS_YML.read_text(encoding="utf-8")) == [f"decisions/{a.name}" for a in adrs]


def test_links_and_paths_exist() -> None:
    all_tracked = _tracked_files(REPO)
    tracked = set(all_tracked) if all_tracked is not None else None
    docs = [*(REPO / p for p in EXPECTED_AGENT_DOCS), ARCHITECTURE_MD, README_MD, *sorted(DECISIONS_DIR.glob("*.md"))]
    for doc in docs:
        assert _missing_links(doc.read_text(encoding="utf-8"), doc.parent, REPO, tracked) == [], str(doc)
    for doc in [*(REPO / p for p in EXPECTED_AGENT_DOCS), README_MD]:
        assert _missing_paths(doc.read_text(encoding="utf-8"), doc.parent, REPO, tracked) == [], str(doc)
    assert _missing_paths(_holding_today(ARCHITECTURE_MD.read_text(encoding="utf-8")), REPO, REPO, tracked) == []


def test_just_recipes_and_forbidden_terms() -> None:
    defined = _justfile_recipes(JUSTFILE.read_text(encoding="utf-8"))
    referenced = _referenced_just_recipes(AGENTS_MD.read_text(encoding="utf-8"))
    assert referenced and set(referenced) <= defined
    for doc in [AGENTS_MD, ARCHITECTURE_MD, *sorted(DECISIONS_DIR.glob("*.md"))]:
        assert [t for t in FORBIDDEN_TERMS if t in doc.read_text(encoding="utf-8").lower()] == [], str(doc)
    assert [t for t in PERSONAL_TERMS if t in AGENTS_MD.read_text(encoding="utf-8").lower()] == []


def test_guards_catch_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _budget_errors("x.md", "a\n" * 4, 3, 100) and not _budget_errors("x.md", "a\n" * 3, 3, 100)
    assert _budget_errors("x.md", "x" * 20, 10, 10)
    fenced = "````md\n```sh\n# hidden\n```\n## Holding today\n````\n  ```sh\n# also hidden\n  ```\n"
    assert _headings(fenced, 1) == [] and _headings(fenced, 2) == []
    assert _holding_today("# A\n## Holding today\n`ok/a`\n## Planned target architecture\n`future/b`\n") == "`ok/a`"
    assert not (set(REQUIRED_ADRS) <= {"001-workspace-split.md"})
    assert _mkdocs_decision_nav("nav:\n  - Wrong: other/001.md\n  - Bad: decisions/sub/001.md\n") == [
        "decisions/sub/001.md"
    ]

    (tmp_path / "ok.md").write_text("# Ok\n## Real section\n## The px4_sitl peer\n", encoding="utf-8")
    (tmp_path / "my guide.md").write_text("# Guide\n", encoding="utf-8")
    (tmp_path / "badge.svg").write_text("<svg/>\n", encoding="utf-8")
    doc = (
        "# Self\nLink [w]( missing.md ), [wrap\ntext](bad.md), [r][id], [g](ok.md#real-section), "
        "[px4](ok.md#the-px4_sitl-peer), [bad-anchor](ok.md#nonexistent), [self-bad](#nope), "
        "[ok-space](<my guide.md>), [bad-space](<docs/missing guide.md>), "
        "[![Ok](badge.svg)](https://example.org/), [![Bad](missing-badge.svg)](https://example.org/).\n"
        "[id]:\n  ref-missing.md\n"
    )
    assert _missing_links(doc, tmp_path, tmp_path) == [
        "#nope",
        "bad.md",
        "docs/missing guide.md",
        "missing-badge.svg",
        "missing.md",
        "ok.md#nonexistent",
        "ref-missing.md",
    ]
    sample_paths = (
        "`loop.clock` `np.inf` `nexus.registry` `origin/main` "
        "`tests/docs/test_agent_docs.py::test_links_and_paths_exist` "
        "`tests/docs/missing.py::test_foo` `missing/file.py`"
    )
    assert _missing_paths(sample_paths, REPO, REPO) == ["missing/file.py", "tests/docs/missing.py"]

    jf = 'set shell := ["bash"]\nvar := "a:b"\nalias c := check\n@check:\n_h arg="v" *args:\n'
    assert _justfile_recipes(jf) == {"c", "check", "_h"}
    md = "just one test\n`just --quiet -f x.just check` `just test-cpu tests`\n```bash\njust \\\n  bogus arg\n```\n"
    assert _referenced_just_recipes(md) == ["bogus", "check", "test-cpu"]

    assert _tracked_files(tmp_path) is None
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 128, "", "fatal: detected dubious ownership in repository"),
    )
    with pytest.raises(RuntimeError, match="dubious ownership"):
        _tracked_files(REPO)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    assert _tracked_files(REPO) is None
