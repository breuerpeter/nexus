"""Mechanical drift guards for agent docs, glossary, decision records, and justfile recipes."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
AGENTS_MD, CONTRIBUTING_MD, ARCHITECTURE_MD = REPO / "AGENTS.md", REPO / "CONTRIBUTING.md", REPO / "ARCHITECTURE.md"
GLOSSARY_MD, GLOSSARY_DOC = REPO / "GLOSSARY.md", REPO / "docs" / "design" / "glossary.md"
README_MD, ADR_DIR, JUSTFILE, MKDOCS_YML = (
    REPO / "README.md",
    REPO / "docs" / "adr",
    REPO / "justfile",
    REPO / "mkdocs.yml",
)
EXPECTED_AGENT_DOCS = (
    "AGENTS.md",
    "docs/AGENTS.md",
    "nexus_uav/_src/peers/AGENTS.md",
    "nexus_uav/_src/usd/AGENTS.md",
    "nexus_uav/examples/AGENTS.md",
    "scripts/assets/AGENTS.md",
)
REQUIRED_ADRS = (
    "0001-workspace-split.md",
    "0002-render-backends.md",
    "0003-cpu-first-ci.md",
    "0004-px4-bridge-strategy.md",
    "0005-extension-model-and-usd-boundary.md",
)
MAX_AGENTS_LINES, MAX_AGENTS_CHARS = 75, 7500
MAX_NESTED_AGENTS_LINES, MAX_NESTED_AGENTS_CHARS = 50, 5000
MAX_ARCH_LINES, MAX_ARCH_CHARS = 115, 10000
MAX_ADR_LINES, MAX_ADR_CHARS = 45, 4000
FORBIDDEN_TERMS = ("claude.md", "kitpeer", "cesium", "nexus-kit", "freefly", "isaacsim", "omni.kit")
PERSONAL_TERMS = ("breuerpeter", "@gmail.com")
_SHELL_LANGS = {"", "sh", "bash", "zsh", "shell", "console", "fish"}
_JUST_BOOL_FLAGS = set(
    "-n --dry-run -q --quiet -v --verbose -u --unstable -l --list -g --global-justfile "
    "--no-dotenv --yes --one --unsorted --summary --check --clear-shell-args --timestamp "
    "--highlight --no-highlight --no-aliases --explain".split()
)
_JUST_VAL_FLAGS = set(
    "-f --justfile -d --working-directory -E --dotenv-path -e --dotenv-filename --color "
    "--shell --shell-arg --chooser --list-heading --list-prefix --timestamp-format".split()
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
_JUST_RECIPE = re.compile(r"^@?([A-Za-z_][A-Za-z0-9_-]*)((?:\s+(?:[^:'\"]|'[^']*'|\"[^\"]*\")*)?):(?!=)")
_JUST_ALIAS = re.compile(r"^alias\s+([A-Za-z_][A-Za-z0-9_-]*)\s*:=\s*([A-Za-z_][A-Za-z0-9_-]*)")
_JUST_VAR = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_-]*)\s*:=")
_RECIPE_TOK = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_STATUS_LINE = re.compile(r"^Status:\s+(accepted|proposed|superseded|deprecated)\b", re.IGNORECASE)
_ADR_FILENAME = re.compile(r"^\d{4}-[a-z0-9-]+\.md$")


class _MkDocsLoader(yaml.SafeLoader):
    """YAML safe loader ignoring MkDocs custom tags."""


_MkDocsLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda *_: None)
_MkDocsLoader.add_multi_constructor("!", lambda *_: None)


def _clean_git_env() -> dict[str, str]:
    git_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git_env["LC_ALL"] = "C"
    return git_env


def _tracked_files(repo: Path = REPO, *patterns: str) -> list[str] | None:
    git_env = _clean_git_env()
    try:
        top = subprocess.run(
            ["git", "-c", "safe.directory=*", "rev-parse", "--show-toplevel"],
            cwd=repo,
            env=git_env,
            capture_output=True,
            encoding="utf-8",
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
    cmd = [
        "git",
        "-c",
        "safe.directory=*",
        "-c",
        "core.quotePath=false",
        "ls-files",
        "-z",
        *(["--", *patterns] if patterns else []),
    ]
    out = subprocess.run(cmd, cwd=repo, env=git_env, capture_output=True, encoding="utf-8", check=True).stdout
    return [p for p in out.split("\0") if p]


def _repo_web_url() -> str | None:
    cfg = yaml.load(MKDOCS_YML.read_text(encoding="utf-8"), Loader=_MkDocsLoader) or {}
    url = cfg.get("repo_url")
    return url.rstrip("/") if isinstance(url, str) and url else None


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
    prefix = "#" * level
    pattern = re.compile(rf"^{prefix}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
    return [f"{prefix} {m.group(1)}" for line in _split_fences(text)[0].splitlines() if (m := pattern.match(line))]


def _strip_heading_markdown(heading: str) -> str:
    """Strip Markdown links and emphasis from a heading while keeping literal underscores inside code spans."""
    unlinked = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", heading)
    parts: list[str] = []
    pos = 0
    for m in _INLINE_CODE.finditer(unlinked):
        prose = re.sub(r"[*~]", "", unlinked[pos : m.start()])
        prose = re.sub(r"(?<!\w)_{1,2}([^_]+)_{1,2}(?!\w)", r"\1", prose)
        parts.append(prose)
        parts.append(m.group(1))
        pos = m.end()
    tail = re.sub(r"[*~]", "", unlinked[pos:])
    tail = re.sub(r"(?<!\w)_{1,2}([^_]+)_{1,2}(?!\w)", r"\1", tail)
    parts.append(tail)
    return "".join(parts)


def _anchors(text: str) -> set[str]:
    counts: dict[str, int] = {}
    out: set[str] = set()
    for line in _split_fences(text)[0].splitlines():
        if m := re.match(r"^#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", line):
            clean = _strip_heading_markdown(m.group(1)).strip().lower().replace("\t", " ")
            clean = re.sub(r"[^\w -]", "", clean)
            base = clean.replace(" ", "-")
            n = counts.get(base, 0)
            counts[base] = n + 1
            out.add(base if n == 0 else f"{base}-{n}")
    return out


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


def _missing_links(
    text: str,
    base: Path,
    repo: Path = REPO,
    tracked: set[str] | None = None,
    repo_url: str | None = None,
) -> list[str]:
    prose = _split_fences(text)[0]
    masked = _INLINE_CODE.sub("", prose)
    targets = [m.group(1) or m.group(2) for m in _MD_LINK.finditer(masked)]
    targets += [m.group(1) or m.group(2) for m in _MD_IMAGE.finditer(masked)]
    targets += [m.group(1) or m.group(2) for m in _MD_REF.finditer(prose)]
    web_re = re.compile(rf"^{re.escape(repo_url)}/(?:blob|tree)/main/(.+)$") if repo_url else None
    missing = set()
    for raw in targets:
        link_base = base
        check_raw = raw
        if web_re and (wm := web_re.match(raw)):
            check_raw = wm.group(1)
            link_base = repo
        elif "://" in raw or raw.startswith("mailto:"):
            continue
        path_part, _, raw_frag = check_raw.partition("#")
        rel = urllib.parse.unquote(path_part.split("?", 1)[0])
        frag = urllib.parse.unquote(raw_frag).lower()
        if not rel:
            if frag and frag not in _anchors(text):
                missing.add(raw)
            continue
        if not _target_exists(link_base, rel, repo, tracked):
            missing.add(raw)
            continue
        dest = (link_base / rel.rstrip("/")).resolve()
        if frag and dest.is_file() and dest.suffix.lower() == ".md":
            if frag not in _anchors(dest.read_text(encoding="utf-8")):
                missing.add(raw)
    return sorted(missing)


def _parse_justfile(text: str) -> tuple[dict[str, tuple[int, int | None]], set[str]]:
    """Return recipe arities and defined variable names parsed from a justfile."""
    recipes: dict[str, tuple[int, int | None]] = {}
    aliases: dict[str, str] = {}
    variables: set[str] = set()
    for line in text.splitlines():
        if not line or line[0].isspace() or line.startswith(("#", "[")):
            continue
        if m := _JUST_ALIAS.match(line):
            aliases[m.group(1)] = m.group(2)
        elif m := _JUST_VAR.match(line):
            variables.add(m.group(1))
        elif (
            line.split(None, 1)[0] not in {"set", "export", "import", "mod"}
            and (m := _JUST_RECIPE.match(line))
            and ":=" not in m.group(0)
        ):
            name = m.group(1)
            param_str = m.group(2).strip()
            min_args, max_args = 0, 0
            if param_str:
                try:
                    params = shlex.split(param_str)
                except ValueError:
                    params = param_str.split()
                for param in params:
                    clean_param = param.lstrip("$")
                    if clean_param.startswith("*"):
                        max_args = None
                    elif clean_param.startswith("+"):
                        min_args += 1
                        max_args = None
                    elif "=" in clean_param:
                        if max_args is not None:
                            max_args += 1
                    else:
                        min_args += 1
                        if max_args is not None:
                            max_args += 1
            recipes[name] = (min_args, max_args)
    for alias_name, target in aliases.items():
        if target in recipes:
            recipes[alias_name] = recipes[target]
    return recipes, variables


def _check_just_commands(
    text: str, recipes: dict[str, tuple[int, int | None]], variables: set[str]
) -> tuple[list[str], list[str]]:
    """Return referenced recipe names and any invalid just invocations found in text."""
    prose, cmds = _split_fences(text)
    cmds += [m.group(1) for m in _INLINE_CODE.finditer(prose)]
    referenced: set[str] = set()
    errors: list[str] = []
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
            bad_option = False
            while i < len(args):
                t = args[i]
                if t == "--":
                    i += 1
                    break
                if t == "--set":
                    if i + 2 >= len(args) or args[i + 1] not in variables:
                        errors.append(f"invalid --set in {seg.strip()!r}")
                        bad_option = True
                        break
                    i += 3
                elif t in _JUST_VAL_FLAGS:
                    if i + 1 >= len(args):
                        errors.append(f"missing value for {t!r} in {seg.strip()!r}")
                        bad_option = True
                        break
                    i += 2
                elif t.startswith("-") and "=" in t:
                    if t.split("=", 1)[0] in _JUST_VAL_FLAGS:
                        i += 1
                    else:
                        errors.append(f"unknown just flag {t!r} in {seg.strip()!r}")
                        bad_option = True
                        break
                elif t in _JUST_BOOL_FLAGS:
                    i += 1
                elif t.startswith("-"):
                    errors.append(f"unknown just flag {t!r} in {seg.strip()!r}")
                    bad_option = True
                    break
                elif "=" in t:
                    if t.split("=", 1)[0] in variables:
                        i += 1
                    else:
                        errors.append(f"unknown just assignment {t!r} in {seg.strip()!r}")
                        bad_option = True
                        break
                else:
                    break
            if bad_option or i >= len(args):
                continue
            while i < len(args):
                recipe = args[i]
                if not _RECIPE_TOK.match(recipe):
                    errors.append(f"unexpected just token {recipe!r} in {seg.strip()!r}")
                    break
                referenced.add(recipe)
                if recipe not in recipes:
                    errors.append(f"unknown just recipe {recipe!r} in {seg.strip()!r}")
                    break
                min_args, max_args = recipes[recipe]
                rest = args[i + 1 :]
                if max_args is None:
                    if len(rest) < min_args:
                        errors.append(f"just recipe {recipe!r} needs {min_args} arg(s) in {seg.strip()!r}")
                    break
                if max_args == 0:
                    if not rest:
                        break
                    if rest[0] in recipes and _RECIPE_TOK.match(rest[0]):
                        i += 1
                        continue
                    errors.append(f"unconsumed arguments {rest!r} for {recipe!r} in {seg.strip()!r}")
                    break
                if len(rest) < min_args:
                    errors.append(f"just recipe {recipe!r} needs {min_args} arg(s) in {seg.strip()!r}")
                    break
                if len(rest) > max_args:
                    next_tok = rest[max_args]
                    if next_tok in recipes and _RECIPE_TOK.match(next_tok):
                        i += 1 + max_args
                        continue
                    errors.append(f"unconsumed arguments {rest[max_args:]!r} for {recipe!r} in {seg.strip()!r}")
                    break
                break
    return sorted(referenced), errors


def _walk_nav(node: Any) -> list[str]:
    if isinstance(node, str):
        return [node]
    items = node.values() if isinstance(node, dict) else node if isinstance(node, list) else []
    return [p for v in items for p in _walk_nav(v)]


def _mkdocs_nav_paths(text: str) -> list[str]:
    nav = (yaml.load(text, Loader=_MkDocsLoader) or {}).get("nav", [])
    return _walk_nav(nav)


def _mkdocs_design_nav_paths(text: str) -> list[str]:
    nav = (yaml.load(text, Loader=_MkDocsLoader) or {}).get("nav", [])
    design_nodes = [entry["Design"] for entry in nav if isinstance(entry, dict) and "Design" in entry]
    return _walk_nav(design_nodes)


def _mkdocs_decision_nav(text: str) -> list[str]:
    return [p for p in _mkdocs_design_nav_paths(text) if p.startswith("adr/") and p.endswith(".md")]


def test_tracked_agent_docs_and_zero_claude_md() -> None:
    tracked_agents = _tracked_files(REPO, "*AGENTS.md")
    if tracked_agents is None:
        pytest.skip("git unavailable or outside a git worktree")
    assert sorted(tracked_agents) == sorted(EXPECTED_AGENT_DOCS)
    assert all((REPO / rel).is_file() and not (REPO / rel).is_symlink() for rel in EXPECTED_AGENT_DOCS)
    assert _tracked_files(REPO, "*CLAUDE.md") == []
    assert _tracked_files(REPO, "CONTRIBUTING.md") == ["CONTRIBUTING.md"]
    assert CONTRIBUTING_MD.is_symlink() and CONTRIBUTING_MD.resolve() == AGENTS_MD.resolve()
    assert _tracked_files(REPO, "GLOSSARY.md") == ["GLOSSARY.md"]
    assert GLOSSARY_MD.is_file() and not GLOSSARY_MD.is_symlink()


def test_budgets_and_architecture_headings() -> None:
    agents, arch = AGENTS_MD.read_text(encoding="utf-8"), ARCHITECTURE_MD.read_text(encoding="utf-8")
    assert _headings(agents, 1) and _budget_errors("AGENTS.md", agents, MAX_AGENTS_LINES, MAX_AGENTS_CHARS) == []
    for rel in EXPECTED_AGENT_DOCS:
        if rel == "AGENTS.md":
            continue
        text = (REPO / rel).read_text(encoding="utf-8")
        assert _budget_errors(rel, text, MAX_NESTED_AGENTS_LINES, MAX_NESTED_AGENTS_CHARS) == []
    assert _headings(arch, 1) and _budget_errors("ARCHITECTURE.md", arch, MAX_ARCH_LINES, MAX_ARCH_CHARS) == []
    assert {"## Holding today", "## Planned target architecture"} <= set(_headings(arch, 2))


def test_decision_records_and_mkdocs_nav_parity() -> None:
    assert not (REPO / "docs" / "decisions").exists()
    adrs = sorted(ADR_DIR.glob("*.md"))
    assert set(REQUIRED_ADRS) <= {a.name for a in adrs}
    for adr in adrs:
        assert _ADR_FILENAME.match(adr.name), adr.name
        text = adr.read_text(encoding="utf-8")
        assert _headings(text, 1) and len(_headings(text, 2)) >= 2
        assert any(_STATUS_LINE.match(line.strip()) for line in _split_fences(text)[0].splitlines())
        assert _budget_errors(adr.name, text, MAX_ADR_LINES, MAX_ADR_CHARS) == []
    mkdocs_text = MKDOCS_YML.read_text(encoding="utf-8")
    expected_adrs = [f"adr/{a.name}" for a in adrs]
    assert _mkdocs_decision_nav(mkdocs_text) == expected_adrs
    assert [p for p in _mkdocs_nav_paths(mkdocs_text) if p.startswith("adr/") and p.endswith(".md")] == expected_adrs


def test_glossary_and_mkdocs_nav_parity() -> None:
    glossary = GLOSSARY_MD.read_text(encoding="utf-8")
    assert _headings(glossary, 1) and "## Language" in _headings(glossary, 2)
    assert GLOSSARY_DOC.is_file()
    assert '--8<-- "GLOSSARY.md"' in GLOSSARY_DOC.read_text(encoding="utf-8")
    assert "design/glossary.md" in _mkdocs_design_nav_paths(MKDOCS_YML.read_text(encoding="utf-8"))


def test_markdown_links_resolve_across_all_docs() -> None:
    all_tracked = _tracked_files(REPO)
    tracked = set(all_tracked) if all_tracked is not None else None
    repo_url = _repo_web_url()
    docs = [
        *(REPO / p for p in EXPECTED_AGENT_DOCS),
        ARCHITECTURE_MD,
        GLOSSARY_MD,
        GLOSSARY_DOC,
        README_MD,
        *sorted(ADR_DIR.glob("*.md")),
    ]
    for doc in docs:
        assert _missing_links(doc.read_text(encoding="utf-8"), doc.parent, REPO, tracked, repo_url) == [], str(doc)


def test_just_recipes_and_forbidden_terms() -> None:
    recipes, variables = _parse_justfile(JUSTFILE.read_text(encoding="utf-8"))
    referenced, errors = _check_just_commands(AGENTS_MD.read_text(encoding="utf-8"), recipes, variables)
    assert referenced and not errors, errors
    for doc in [AGENTS_MD, ARCHITECTURE_MD, GLOSSARY_MD, GLOSSARY_DOC, *sorted(ADR_DIR.glob("*.md"))]:
        assert [t for t in FORBIDDEN_TERMS if t in doc.read_text(encoding="utf-8").lower()] == [], str(doc)
    for doc in [AGENTS_MD, GLOSSARY_MD, GLOSSARY_DOC]:
        assert [t for t in PERSONAL_TERMS if t in doc.read_text(encoding="utf-8").lower()] == [], str(doc)


def test_guards_catch_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _budget_errors("x.md", "a\n" * 4, 3, 100) and not _budget_errors("x.md", "a\n" * 3, 3, 100)
    assert _budget_errors("x.md", "x" * 20, 10, 10)
    fenced = "````md\n```sh\n# hidden\n```\n## Holding today\n````\n  ```sh\n# also hidden\n  ```\n"
    assert _headings(fenced, 1) == [] and _headings(fenced, 2) == []
    assert _headings("## Holding today ##\n## Real # heading ###\n", 2) == ["## Holding today", "## Real # heading"]
    assert not (set(REQUIRED_ADRS) <= {"0001-workspace-split.md"})
    assert _ADR_FILENAME.match("0001-workspace-split.md") and not _ADR_FILENAME.match("001-workspace-split.md")
    assert _mkdocs_decision_nav(
        "nav:\n  - Reference:\n      - Stray: adr/0001.md\n  - Design:\n      - Wrong: other/0001.md\n      - Bad: adr/sub/0001.md\n"
    ) == ["adr/sub/0001.md"]
    assert "design/glossary.md" not in _mkdocs_design_nav_paths(
        "nav:\n  - Reference:\n      - Glossary: design/glossary.md\n"
    )

    # GitHub heading slug parity, literal underscores inside code spans, trailing hashes, and percent-encoded anchors.
    (tmp_path / "ok.md").write_text(
        "# Ok #\n## Real section ##\n## The px4_sitl peer\n## `_src`\n## _italic_ note\n"
        "## Lockup & hero banner\n## Café menu\n",
        encoding="utf-8",
    )
    (tmp_path / "my guide.md").write_text("# Guide\n", encoding="utf-8")
    (tmp_path / "badge.svg").write_text("<svg/>\n", encoding="utf-8")
    doc = (
        "# Self\nNon-path code tokens `sim/vehicle/sensors/imu` `m/s` `owner/repo` never fail.\n"
        "Link [w]( missing.md ), [wrap\ntext](bad.md), [r][id], [g](ok.md#real-section), "
        "[px4](ok.md#the-px4_sitl-peer), [src-ok](ok.md#_src), [src-bad](ok.md#src), "
        "[ital](ok.md#italic-note), [lockup](ok.md#lockup--hero-banner), "
        "[lockup-bad](ok.md#lockup-hero-banner), [cafe](ok.md#caf%C3%A9-menu), "
        "[bad-anchor](ok.md#nonexistent), [self-bad](#nope), "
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
        "ok.md#lockup-hero-banner",
        "ok.md#nonexistent",
        "ok.md#src",
        "ref-missing.md",
    ]

    # Deleting tracked files or directories referenced by Markdown links fails link checks immediately.
    repo_tracked = _tracked_files(REPO)
    all_tracked = (
        set(repo_tracked)
        if repo_tracked is not None
        else {p.relative_to(REPO).as_posix() for p in REPO.rglob("*") if p.is_file()}
    )
    repo_url = _repo_web_url()
    peers_doc = REPO / "nexus_uav/_src/peers/AGENTS.md"
    without_xrce_agent = {p for p in all_tracked if not p.startswith("nexus_uav/_src/peers/xrce_agent/")}
    assert "xrce_agent/" in _missing_links(
        peers_doc.read_text(encoding="utf-8"), peers_doc.parent, REPO, without_xrce_agent
    )
    assert ".importlinter" in _missing_links(
        AGENTS_MD.read_text(encoding="utf-8"), REPO, REPO, all_tracked - {".importlinter"}
    )
    adr004 = ADR_DIR / "0004-px4-bridge-strategy.md"
    xrce_rel = "nexus_uav/_src/peers/xrce_agent/runner.py"
    assert any(
        xrce_rel in m
        for m in _missing_links(
            adr004.read_text(encoding="utf-8"), adr004.parent, REPO, all_tracked - {xrce_rel}, repo_url
        )
    )
    goto_rel = "nexus-rl/src/nexus_rl/tasks/direct/goto/goto_env.py"
    assert goto_rel in _missing_links(
        ARCHITECTURE_MD.read_text(encoding="utf-8"), REPO, REPO, all_tracked - {goto_rel}, repo_url
    )

    # Justfile parsing and rejection of unknown recipes, unconsumed flags, and assignments.
    jf = 'set shell := ["bash"]\nvar := "a:b"\nalias c := check\n@check:\nlint:\n_h arg="v" *args:\ntest-cpu *args:\n'
    recipes, variables = _parse_justfile(jf)
    assert set(recipes) == {"c", "check", "lint", "_h", "test-cpu"}
    assert variables == {"var"}
    ok_md = "`just --quiet -f x.just check` `just var=1 check` `just lint check` `just test-cpu -k 'clock or signal'`"
    ok_refs, ok_errs = _check_just_commands(ok_md, recipes, variables)
    assert ok_refs == ["check", "lint", "test-cpu"] and ok_errs == []
    bad_md = (
        "`just check --maxfail=1` `just lint -q` `just check FOO=1` "
        "`just --maxfail=1 check` `just NOPE=1 check`\n```bash\njust \\\n  bogus arg\n```\n"
    )
    _, bad_errs = _check_just_commands(bad_md, recipes, variables)
    assert len(bad_errs) == 6

    # Unicode tracked filenames and git environment isolation run strictly against a temporary repository.
    utf8_repo = tmp_path / "utf8repo"
    (utf8_repo / "docs").mkdir(parents=True)
    git_env = {
        **_clean_git_env(),
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=utf8_repo, env=git_env, check=True)
    (utf8_repo / "AGENTS.md").write_text("# Root\n", encoding="utf-8")
    (utf8_repo / "docs" / "AGENTS.md").write_text("# Docs\n", encoding="utf-8")
    (utf8_repo / "docs" / "café.md").write_text("# Café\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "AGENTS.md", "docs/AGENTS.md", "docs/café.md"], cwd=utf8_repo, env=git_env, check=True
    )
    subprocess.run(["git", "commit", "-q", "-m", "utf8"], cwd=utf8_repo, env=git_env, check=True)
    utf8_tracked = _tracked_files(utf8_repo)
    assert utf8_tracked == ["AGENTS.md", "docs/AGENTS.md", "docs/café.md"]
    assert (
        _missing_links(
            "[a](docs/caf%C3%A9.md#caf%C3%A9) [b](docs/café.md#café)", utf8_repo, utf8_repo, set(utf8_tracked)
        )
        == []
    )

    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    monkeypatch.setenv("GIT_DIR", str(utf8_repo / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(utf8_repo))
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")
    monkeypatch.setenv("GIT_GLOB_PATHSPECS", "1")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    assert _tracked_files(plain_dir) is None
    assert sorted(_tracked_files(utf8_repo, "*AGENTS.md") or ()) == ["AGENTS.md", "docs/AGENTS.md"]
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 128, "", "fatal: detected dubious ownership in repository"),
    )
    with pytest.raises(RuntimeError, match="dubious ownership"):
        _tracked_files(utf8_repo)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    assert _tracked_files(utf8_repo) is None
