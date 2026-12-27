"""Contract tests for agent skill sync, Rerun Model Context Protocol (MCP) config, and gitignore guards."""

from __future__ import annotations

import importlib.util
import json
import shlex
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "setup_agent_skills.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("setup_agent_skills", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_skill_bundles_are_unique_and_curated() -> None:
    mod = _load_script()
    mod.validate_bundles(mod.SKILL_BUNDLES)
    sources = ["rerun-io/rerun", "NVIDIA/skills", "NVIDIA-Omniverse/ovrtx", "NVIDIA-Omniverse/ovstage", "NVIDIA-Omniverse/usd-exchange", "isaac-sim/IsaacLab"]
    assert [source for source, _ in mod.SKILL_BUNDLES] == sources
    all_skills = [skill for _, skills in mod.SKILL_BUNDLES for skill in skills]
    assert len(all_skills) == len(set(all_skills)) == 44
    nvidia_skills = dict(mod.SKILL_BUNDLES)["NVIDIA/skills"]
    assert "using-ovnewton" in nvidia_skills and "ovnewton-usage" not in nvidia_skills
    with pytest.raises(ValueError, match="duplicate skill names"):
        mod.validate_bundles((("org/a", ("shared",)), ("org/b", ("shared",))))


def test_version_cwd_lock_path_and_agent_guards(tmp_path: Path) -> None:
    mod = _load_script()
    assert mod.parse_node_version("v20.19.4\n") == (20, 19, 4)
    assert mod.select_skills_pkg((20, 19, 4)) == mod.select_skills_pkg((22, 19, 0)) == "skills@1.5.16"
    assert mod.select_skills_pkg((22, 20, 0)) == mod.select_skills_pkg((24, 0, 0)) == "skills@latest"
    assert mod.select_skills_pkg((20, 19, 4), override="skills@1.5.16") == "skills@1.5.16"
    assert mod.project_cwd(REPO / "docs") == REPO.resolve() and mod.project_cwd(REPO.parent) == REPO.parent.resolve()
    assert mod.lock_file_path("project", cwd=REPO / "docs") == REPO.resolve() / "skills-lock.json"
    assert mod.lock_file_path("global", env={"XDG_STATE_HOME": str(tmp_path)}) == tmp_path / "skills" / ".skill-lock.json"
    with pytest.raises(ValueError, match="non-empty"):
        mod.select_skills_pkg((20, 19, 4), override="   ")
    with pytest.raises(RuntimeError, match="Node.js 18 or newer"):
        mod.select_skills_pkg((16, 20, 0))
    with pytest.raises(ValueError, match="unsupported project-scope agent"):
        mod.build_commands(scope="project", agents=("windsurf",), update=False, skills_pkg="skills@1.5.16")
    global_cmds = mod.build_commands(scope="global", agents=("windsurf",), update=False, skills_pkg="skills@1.5.16")
    assert all("--agent" in cmd and "windsurf" in cmd and "-g" in cmd for cmd in global_cmds)
    assert mod.main(["--update", "--agents", "codex", "--dry-run"]) == 1


@pytest.mark.parametrize(("node_ver", "expected_pkg"), [((20, 19, 4), "skills@1.5.16"), ((22, 20, 0), "skills@latest")])
@pytest.mark.parametrize("scope", ["project", "global"])
def test_dry_run_install_and_source_filtered_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    node_ver: tuple[int, int, int], expected_pkg: str, scope: str,
) -> None:
    mod = _load_script()
    monkeypatch.setattr(mod, "detect_node_version", lambda: node_ver)
    assert mod.main(["--scope", scope, "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(mod.SKILL_BUNDLES)
    for line, (source, skills) in zip(lines, mod.SKILL_BUNDLES, strict=True):
        expected = ["npx", "--yes", expected_pkg, "add", source, *(["-g"] if scope == "global" else [])]
        assert line == shlex.join([*expected, "--agent", "antigravity", "claude-code", "codex", "--skill", *skills, "-y"])

    lock_path = tmp_path / "skills-lock.json"
    monkeypatch.setattr(mod, "lock_file_path", lambda _scope, **_kw: lock_path)
    assert mod.main(["--scope", scope, "--update", "--dry-run"]) == 0
    assert "No installed curated skills found" in capsys.readouterr().out

    lock_path.write_text(json.dumps({"version": 1, "skills": {
        "rerun-docs": {"source": "rerun-io/rerun", "sourceType": "github"},
        "usd-authoring": {"source": "https://github.com/NVIDIA-Omniverse/usd-exchange.git", "sourceType": "github"},
        "warmup": {"source": "other-org/other-repo", "sourceType": "github"},
        "path-dictionary": {"source": "NVIDIA-Omniverse/ovstage", "sourceType": "local"},
        "custom-skill": {"source": "other-org/other-repo", "sourceType": "github"},
    }}), encoding="utf-8")
    assert mod.main(["--scope", scope, "--update", "--dry-run"]) == 0
    scope_flag = "-p" if scope == "project" else "-g"
    assert capsys.readouterr().out.splitlines() == [
        shlex.join(["npx", "--yes", expected_pkg, "update", scope_flag, "-y", "rerun-docs", "usd-authoring"])
    ]


def test_mcp_json_and_gitignore_contracts() -> None:
    assert json.loads((REPO / ".mcp.json").read_text(encoding="utf-8")) == {
        "mcpServers": {"rerun": {"command": "uv", "args": ["run", "--extra", "rerun", "rerun", "viewer-mcp"]}}
    }
    lines = {line.strip() for line in (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()}
    assert {"/.agents/skills/", "/.claude/skills/", "/skills-lock.json"} <= lines and "!/.claude/skills/" not in lines
    for sample in (".agents/skills/example/SKILL.md", ".claude/skills/example/SKILL.md", "skills-lock.json"):
        assert subprocess.run(["git", "check-ignore", "-q", sample], cwd=REPO, check=False).returncode == 0
