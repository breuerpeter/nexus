"""Helpers for the nightly dependency bounds workflow.

Pure standard-library Python 3.12 so every helper runs inside bare virtual environments without
extra dependencies:
- ``diff-lock`` compares installed distributions bidirectionally against a `uv export` closure
  (reporting added, changed, and removed distributions).
- ``dev-reqs`` extracts dev test tools and pins them to `uv.lock` versions without overriding
  resolved consumer constraints.
- ``adr0001-reqs`` and ``adr0001-report`` assemble and classify the candidate stack for
  Architecture Decision Record (ADR) 0001, separating unsatisfiable solves from operational errors.
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import os
import platform
import re
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

_STACK_PACKAGES: tuple[tuple[str, str], ...] = (
    ("isaaclab", "rl"),
    ("newton", "root"),
    ("warp-lang", "root"),
    ("mujoco-warp", "root"),
    ("newton-usd-schemas", "rl"),
    ("usd-exchange", "rl"),
    ("rerun-sdk", "rl"),
    ("ulog-rrd", "rl"),
)


def norm(name: str) -> str:
    """Normalize a Python distribution name to canonical lowercase hyphenated form."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _marker_env(overrides: Mapping[str, str] | None = None) -> dict[str, str]:
    impl_v = sys.implementation.version
    impl_ver = f"{impl_v.major}.{impl_v.minor}.{impl_v.micro}"
    if impl_v.releaselevel != "final":
        impl_ver += f"{impl_v.releaselevel[0]}{impl_v.serial}"
    env = {
        "os_name": os.name,
        "sys_platform": sys.platform,
        "platform_machine": platform.machine(),
        "platform_python_implementation": platform.python_implementation(),
        "platform_release": platform.release(),
        "platform_system": platform.system(),
        "platform_version": platform.version(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_full_version": platform.python_version(),
        "implementation_name": sys.implementation.name,
        "implementation_version": impl_ver,
    }
    if overrides:
        env.update(overrides)
    return env


def eval_marker(expr: str, env: Mapping[str, str] | None = None) -> bool:
    """Check an environment marker string using standard-library syntax-tree parsing."""
    values = _marker_env(env)
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> object:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(_eval(v)) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(bool(_eval(v)) for v in node.values)
        if isinstance(node, ast.Compare):
            left = str(_eval(node.left))
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = str(_eval(comp))
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.In):
                    ok = left in right
                elif isinstance(op, ast.NotIn):
                    ok = left not in right
                elif isinstance(op, ast.Lt):
                    ok = _ver_key(left) < _ver_key(right)
                elif isinstance(op, ast.LtE):
                    ok = _ver_key(left) <= _ver_key(right)
                elif isinstance(op, ast.Gt):
                    ok = _ver_key(left) > _ver_key(right)
                elif isinstance(op, ast.GtE):
                    ok = _ver_key(left) >= _ver_key(right)
                else:
                    raise ValueError(f"unsupported marker operator: {type(op).__name__}")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        raise ValueError(f"unsupported marker expression: {expr!r}")

    return bool(_eval(tree))


def parse_exported_closure(text: str, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Parse ``uv export --no-hashes --no-annotate`` output into ``{norm_name: version}``."""
    closure: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        spec, sep, marker = line.partition(";")
        if "==" not in spec:
            continue
        if sep and not eval_marker(marker, env):
            continue
        pkg, _, ver = spec.partition("==")
        name = norm(pkg.split("[", 1)[0].strip())
        version = ver.split()[0].strip()
        if name and version:
            closure[name] = version
    return closure


def diff_distributions(
    locked: Mapping[str, str], installed: Mapping[str, str], *, skip: set[str] | None = None
) -> list[tuple[str, str, str]]:
    """Return sorted ``(package, locked_ver, resolved_ver)`` differences in both directions."""
    ignored = skip if skip is not None else {"nexus-uav"}
    diffs: list[tuple[str, str, str]] = []
    for pkg in sorted((set(locked) | set(installed)) - ignored):
        lo = locked.get(pkg, "<absent>")
        hi = installed.get(pkg, "<removed>")
        if lo != hi:
            diffs.append((pkg, lo, hi))
    return diffs


def format_diff_report(label: str, diffs: list[tuple[str, str, str]]) -> str:
    """Render a Markdown summary table for ``diff_distributions`` output."""
    lines = [
        f"### nexus-uav `{label}` vs `uv.lock`",
        "",
        f"{len(diffs)} distribution(s) differ from `uv.lock`.",
        "",
    ]
    if diffs:
        lines += ["| Package | `uv.lock` | Resolved |", "|---|---|---|"]
        lines += [f"| `{pkg}` | `{lo}` | `{hi}` |" for pkg, lo, hi in diffs]
    return "\n".join(lines) + "\n"


def _write_summary(report: str) -> None:
    print(report, end="")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report)


def _ver_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version))


def read_lock_versions(path: Path) -> dict[str, str]:
    """Read ``{norm_name: version}`` from a `uv.lock` file."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return {norm(p["name"]): p["version"] for p in data.get("package", []) if "version" in p}


def build_dev_pins(
    pyproject_path: Path, exported_dev_text: str, consumer_constraints_text: str, env: Mapping[str, str] | None = None
) -> tuple[list[str], list[str]]:
    """Return ``(dev_requirements, merged_constraints)`` pinning dev tools to `uv.lock` versions."""
    dev = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["dependency-groups"]["dev"]
    dev_reqs = [r for r in dev if not r.lower().startswith("nexus-uav")]
    consumer = parse_exported_closure(consumer_constraints_text, env)
    locked_dev = parse_exported_closure(exported_dev_text, env)
    merged = [f"{pkg}=={ver}" for pkg, ver in sorted(consumer.items())]
    for pkg, ver in sorted(locked_dev.items()):
        if pkg not in consumer and pkg != "nexus-uav":
            merged.append(f"{pkg}=={ver}")
    return dev_reqs, merged


def build_adr0001_reqs(pyproject_path: Path, rl_pyproject_path: Path, latest_isaaclab: str) -> list[str]:
    """Assemble requirements for the ADR 0001 joint candidate solve."""
    root = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    rl = tomllib.loads(rl_pyproject_path.read_text(encoding="utf-8"))
    opt = root["project"].get("optional-dependencies", {})

    reqs = [f"isaaclab=={latest_isaaclab}"]
    requested_extras: list[str] = []
    for dep in rl["project"]["dependencies"]:
        if match := re.match(r"^nexus-uav\[([^\]]+)\]", dep.strip(), flags=re.IGNORECASE):
            requested_extras.extend(x.strip() for x in match.group(1).split(",") if x.strip())
            continue
        name = norm(re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0])
        if name not in {"isaaclab", "nexus-uav"}:
            reqs.append(dep)

    for dep in root["project"]["dependencies"]:
        name = norm(re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0])
        if name not in {"newton", "warp-lang", "usd-core"}:
            reqs.append(dep)

    seen_extras: set[str] = set()
    queue = list(requested_extras)
    while queue:
        extra = queue.pop(0)
        if extra in seen_extras:
            continue
        seen_extras.add(extra)
        for dep in opt.get(extra, ()):
            if match := re.match(r"^nexus-uav\[([^\]]+)\]", dep.strip(), flags=re.IGNORECASE):
                queue.extend(x.strip() for x in match.group(1).split(",") if x.strip())
            else:
                reqs.append(dep)
    return reqs


def classify_compile_failure(stderr_text: str) -> str:
    """Return ``'incompatible'`` for a solver conflict, or ``'error'`` for operational failures."""
    lower = stderr_text.lower()
    if "no solution found when resolving dependencies" in lower or "are unsatisfiable" in lower:
        return "incompatible"
    return "error"


def _classify_row(locked: str, resolved: str, state: str) -> str:
    if state == "incompatible":
        return "incompatible"
    if state != "compatible":
        return "unknown (compile error)"
    if resolved == locked:
        return "current"
    if resolved == "<absent>":
        return "removed"
    if locked == "<absent>":
        return "added"
    lk, rk = _ver_key(locked), _ver_key(resolved)
    if rk > lk:
        return "upgrade available"
    if rk < lk:
        return "downgrade"
    return "changed"


def build_adr0001_report(
    *,
    rl_diff_text: str,
    root_lock: Mapping[str, str],
    rl_lock: Mapping[str, str],
    latest_isaaclab: str,
    cand_exit: int,
    cand_out_text: str,
    cand_err_text: str,
) -> tuple[str, int]:
    """Build the ADR 0001 Markdown report and return ``(markdown, exit_code)``."""
    updates = [
        line.strip() for line in rl_diff_text.splitlines() if line.lstrip().startswith(("Add ", "Update ", "Remove "))
    ]
    state = "compatible" if cand_exit == 0 else classify_compile_failure(cand_err_text)
    cand = parse_exported_closure(cand_out_text) if state == "compatible" else {}
    verdict_label = {
        "compatible": "compatible",
        "incompatible": "FAILED (incompatible)",
        "error": "FAILED (operational/network error; no compatibility verdict)",
    }[state]

    lines = [
        "### nexus-rl (`--resolution highest` dry-run) & ADR 0001 candidate stack",
        "",
        f"- Pinned `nexus-rl` dry-run: {len(updates)} package change(s) vs `nexus-rl/uv.lock`.",
        f"- Newest released `isaaclab` candidate: `{latest_isaaclab}`.",
        f"- Joint candidate solve (`isaaclab=={latest_isaaclab}` + non-physics `nexus-uav` ranges + `nexus-rl` extras): {verdict_label}.",
        "",
        "| Stack package | Locked | Candidate stack | Status |",
        "|---|---|---|---|",
    ]
    for pkg, which in _STACK_PACKAGES:
        locked = (root_lock if which == "root" else rl_lock).get(pkg, "<absent>")
        resolved = cand.get(pkg, "<absent>" if state == "compatible" else "<unsolved>")
        lines.append(f"| `{pkg}` | `{locked}` | `{resolved}` | {_classify_row(locked, resolved, state)} |")
    if state == "error":
        excerpt = " ".join(cand_err_text.strip().splitlines()[:4])[:300]
        lines += ["", f"Operational compile error: `{excerpt}`"]
    code = 0 if state == "compatible" else (1 if state == "incompatible" else 2)
    return "\n".join(lines) + "\n", code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nightly dependency-bounds helper.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, flags in (
        ("diff-lock", (("--label", str), ("--exported", Path))),
        (
            "dev-reqs",
            (
                ("--pyproject", Path),
                ("--exported-dev", Path),
                ("--constraints", Path),
                ("--out-reqs", Path),
                ("--out-constraints", Path),
            ),
        ),
        (
            "adr0001-reqs",
            (("--pyproject", Path), ("--rl-pyproject", Path), ("--isaaclab-version", str), ("--out", Path)),
        ),
        (
            "adr0001-report",
            (
                ("--rl-diff", Path),
                ("--root-lock", Path),
                ("--rl-lock", Path),
                ("--latest-isaaclab", str),
                ("--cand-exit", int),
                ("--cand-out", Path),
                ("--cand-err", Path),
            ),
        ),
    ):
        p = sub.add_parser(name)
        for flag, typ in flags:
            p.add_argument(flag, type=typ, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "diff-lock":
        locked = parse_exported_closure(args.exported.read_text(encoding="utf-8"))
        installed = {norm(d.metadata["Name"]): d.version for d in importlib.metadata.distributions()}
        _write_summary(format_diff_report(args.label, diff_distributions(locked, installed)))
        return 0
    if args.cmd == "dev-reqs":
        dev_reqs, merged = build_dev_pins(
            args.pyproject,
            args.exported_dev.read_text(encoding="utf-8"),
            args.constraints.read_text(encoding="utf-8"),
        )
        args.out_reqs.write_text("\n".join(dev_reqs) + "\n", encoding="utf-8")
        args.out_constraints.write_text("\n".join(merged) + "\n", encoding="utf-8")
        return 0
    if args.cmd == "adr0001-reqs":
        reqs = build_adr0001_reqs(args.pyproject, args.rl_pyproject, args.isaaclab_version)
        args.out.write_text("\n".join(reqs) + "\n", encoding="utf-8")
        return 0
    cand_out = args.cand_out.read_text(encoding="utf-8") if args.cand_out.exists() else ""
    cand_err = args.cand_err.read_text(encoding="utf-8") if args.cand_err.exists() else ""
    report, code = build_adr0001_report(
        rl_diff_text=args.rl_diff.read_text(encoding="utf-8"),
        root_lock=read_lock_versions(args.root_lock),
        rl_lock=read_lock_versions(args.rl_lock),
        latest_isaaclab=args.latest_isaaclab,
        cand_exit=args.cand_exit,
        cand_out_text=cand_out,
        cand_err_text=cand_err,
    )
    _write_summary(report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
