"""Install or refresh curated upstream Rerun and NVIDIA agent skills locally.

Installs into gitignored project folders (``.agents/skills/``, ``.claude/skills/``) or user
scope (``--scope global``) via ``npx`` and the ``skills`` command-line tool so third-party
skills stay out of git and refresh from upstream repositories in one command.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AGENTS: tuple[str, ...] = ("antigravity", "claude-code", "codex")
PROJECT_SCOPE_AGENTS: frozenset[str] = frozenset(DEFAULT_AGENTS)
SKILLS_PKG_LEGACY, SKILLS_PKG_LATEST = "skills@1.5.16", "skills@latest"
MIN_NODE_VERSION, MIN_LATEST_NODE_VERSION = (18, 0, 0), (22, 20, 0)
_NODE_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)")

SKILL_BUNDLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "rerun-io/rerun",
        tuple("rerun-data-model rerun-chunk-processing rerun-blueprint rerun-docs rerun-update".split()),
    ),
    (
        "NVIDIA/skills",
        tuple(
            "newton-usage newton-performance using-ovnewton physical-ai-physics-selection "
            "warp-compile-time-optimizer warp-debug-gradients warp-eval "
            "omniverse-usd-performance-tuning omniverse-cad-to-simready "
            "physical-ai-neural-reconstruction nvidia-skill-finder".split()
        ),
    ),
    (
        "NVIDIA-Omniverse/ovrtx",
        tuple(
            "renderer-creation stepping-and-rendering reading-render-output camera-outputs-rt2 "
            "configuring-lidar-sensors interpreting-lidar-pointclouds reading-sensor-pointclouds "
            "render-product-device-pinning render-settings sliced-rendering warmup cuda-interop update-0-6-to-0-7".split()
        ),
    ),
    (
        "NVIDIA-Omniverse/ovstage",
        tuple(
            "clone-subtree-multienv cpu-ahead-gpu-async dlpack-tensor-exchange path-dictionary "
            "runtime-loop usd-to-ovstage-migration update-0-3-to-0-4".split()
        ),
    ),
    ("NVIDIA-Omniverse/usd-exchange", ("usd-authoring",)),
    (
        "isaac-sim/IsaacLab",
        tuple(
            "isaaclab-preparing-assets-for-newton isaaclab-selecting-backends isaaclab-training-rl-agents "
            "isaaclab-debugging-rl-training isaaclab-randomizing-with-events "
            "isaaclab-using-sensors-actuators isaaclab-transferring-policies-sim-to-sim".split()
        ),
    ),
)


def validate_bundles(bundles: Sequence[tuple[str, Sequence[str]]] = SKILL_BUNDLES) -> None:
    """Verify every bundle is non-empty and all skill names are globally unique."""
    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for source, skills in bundles:
        if not source.strip() or not skills or any(not skill.strip() for skill in skills):
            raise ValueError(f"skill bundle {source!r} must have a non-empty source and skill names")
        for skill in skills:
            if skill in seen:
                duplicates.append(f"{skill} ({seen[skill]} and {source})")
            seen.setdefault(skill, source)
    if duplicates:
        raise ValueError(f"duplicate skill names across bundles: {', '.join(duplicates)}")


def parse_node_version(raw: str) -> tuple[int, int, int]:
    """Parse ``node --version`` output such as ``v20.19.4`` into a three-integer tuple."""
    match = _NODE_VERSION_RE.match(raw.strip())
    if not match:
        raise ValueError(f"unrecognized Node.js version string: {raw!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def detect_node_version() -> tuple[int, int, int] | None:
    """Return the local Node.js version tuple, or ``None`` if ``node`` isn't installed."""
    if shutil.which("node") is None:
        return None
    return parse_node_version(subprocess.run(["node", "--version"], capture_output=True, text=True, check=True).stdout)


def select_skills_pkg(node_version: tuple[int, int, int] | None, override: str | None = None) -> str:
    """Select a Node-compatible ``skills`` npm package specifier."""
    if override is not None:
        if not override.strip():
            raise ValueError("--skills-pkg must be non-empty")
        return override.strip()
    if node_version is None:
        return SKILLS_PKG_LEGACY
    if node_version < MIN_NODE_VERSION:
        found = ".".join(map(str, node_version))
        raise RuntimeError(f"Node.js 18 or newer is required for the skills command-line tool (found v{found})")
    return SKILLS_PKG_LATEST if node_version >= MIN_LATEST_NODE_VERSION else SKILLS_PKG_LEGACY


def project_cwd(cwd: Path | None = None) -> Path:
    """Resolve the repo root when run inside this checkout so rooted gitignore rules apply."""
    current = (cwd or Path.cwd()).resolve()
    return REPO_ROOT if current.is_relative_to(REPO_ROOT) else current


def lock_file_path(scope: str, *, cwd: Path | None = None, env: Mapping[str, str] | None = None) -> Path:
    """Return the lock path written by the ``skills`` command-line tool for ``scope``."""
    if scope == "project":
        return project_cwd(cwd) / "skills-lock.json"
    xdg = (os.environ if env is None else env).get("XDG_STATE_HOME")
    return (Path(xdg) / "skills" / ".skill-lock.json") if xdg else (Path.home() / ".agents" / ".skill-lock.json")


def _normalize_source(raw: str) -> str:
    text = raw.strip().rstrip("/")
    if text.lower().startswith("https://github.com/"):
        text = text[len("https://github.com/") :]
    return text.removesuffix(".git").lower()


def installed_curated_skills(
    lock_path: Path, bundles: Sequence[tuple[str, Sequence[str]]] = SKILL_BUNDLES
) -> list[str]:
    """Return curated skill names recorded in ``lock_path`` with a matching upstream source."""
    if not lock_path.is_file():
        return []
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    entries = data.get("skills", {}) if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        raise ValueError(f"invalid lock file {lock_path}: expected a JSON object with a 'skills' map")
    matched: list[str] = []
    for source, skills in bundles:
        expected = source.lower()
        for skill in skills:
            entry = entries.get(skill)
            if (
                isinstance(entry, dict)
                and entry.get("sourceType", "github") == "github"
                and isinstance(entry.get("source"), str)
                and _normalize_source(entry["source"]) == expected
            ):
                matched.append(skill)
    return matched


def build_commands(
    *,
    scope: str,
    agents: Sequence[str],
    update: bool,
    skills_pkg: str,
    bundles: Sequence[tuple[str, Sequence[str]]] = SKILL_BUNDLES,
    lock_path: Path | None = None,
) -> list[list[str]]:
    """Build the ordered ``npx`` commands to install or update agent skills."""
    if scope not in {"project", "global"}:
        raise ValueError(f"unsupported scope: {scope!r}")
    validate_bundles(bundles)
    if update:
        installed = installed_curated_skills(lock_file_path(scope) if lock_path is None else lock_path, bundles)
        return (
            [["npx", "--yes", skills_pkg, "update", "-p" if scope == "project" else "-g", "-y", *installed]]
            if installed
            else []
        )
    if not agents or any(not agent.strip() for agent in agents):
        raise ValueError("at least one non-empty agent name is required")
    if scope == "project" and (bad := sorted(set(agents) - PROJECT_SCOPE_AGENTS)):
        raise ValueError(f"unsupported project-scope agent(s): {', '.join(bad)} (allowed: {', '.join(DEFAULT_AGENTS)})")
    scope_args = ["-g"] if scope == "global" else []
    return [
        ["npx", "--yes", skills_pkg, "add", source, *scope_args, "--agent", *agents, "--skill", *skills, "-y"]
        for source, skills in bundles
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run or print the skill installation commands."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scope", choices=("project", "global"), default="project", help="Installation scope.")
    parser.add_argument("--agents", nargs="+", default=None, help="Target agents for `skills add` (install only).")
    parser.add_argument("--update", action="store_true", help="Refresh curated installed skills from upstream.")
    parser.add_argument("--skills-pkg", default=None, help="Override the npm `skills` package specifier.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing `npx`.")
    args = parser.parse_args(argv)
    try:
        if args.update and args.agents is not None:
            raise ValueError("--agents cannot be used with --update")
        agents = DEFAULT_AGENTS if args.agents is None else args.agents
        skills_pkg = select_skills_pkg(
            None if args.skills_pkg is not None else detect_node_version(), override=args.skills_pkg
        )
        commands = build_commands(scope=args.scope, agents=agents, update=args.update, skills_pkg=skills_pkg)
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not commands:
        print(f"No installed curated skills found in {lock_file_path(args.scope)}; run `just setup-agents` first.")
        return 0
    if args.dry_run:
        print("\n".join(shlex.join(cmd) for cmd in commands))
        return 0
    if shutil.which("npx") is None:
        print("error: `npx` was not found on PATH; install Node.js 18 or newer.", file=sys.stderr)
        return 1
    run_cwd = project_cwd() if args.scope == "project" else None
    for cmd in commands:
        print(f"+ {shlex.join(cmd)}", flush=True)
        try:
            subprocess.run(cmd, cwd=run_cwd, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
