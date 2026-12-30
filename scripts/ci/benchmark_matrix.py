#!/usr/bin/env python3
# Acronyms: Real Time Factor (RTF).
"""The RTF benchmark matrix: closed-loop PX4 flights across {vehicle × scene × device} cells on
the pinned runner hardware (the 4-waypoint square, and the power-line inspection on ``powerline``),
producing the data the docs Benchmarking page renders.

Two tables:
    physics: astro_max_base × empty × {cpu, cuda}, no renderer
    rtx:     astro_max_fpv × {empty, powerline} × cuda, its camera rendered in-process through ovrtx

Per cell: run ``scripts/ci/benchmark_cell.py`` on the host and collect its ``--stats-json``. The
cell is a whole flight, since its own sim starts and stops PX4 and flies the mission, so this
runner only sequences cells, times them out and merges their numbers.
Writes ``docs/data/rtf_matrix.json`` (consumed by ``docs/hooks/benchmarks.py`` at docs build)
plus github-action-benchmark-style entries next to the per-cell artifacts.

CI flies one cell per GPU box, since a measured flight cannot share a GPU or PX4's fixed ports, in
three steps of which only the middle one needs a GPU or a nexus install: ``--list`` prints the cells
to fly and the tags skipped as one JSON for the workflow matrix, ``--cell <tag>`` flies one cell and
leaves its result beside its stats, and ``--merge`` joins the results the boxes uploaded over the
committed matrix. With none of the three, the cells fly one after another on this machine.

    uv run python scripts/ci/benchmark_matrix.py [--only physics|rtx] [--out docs/data/rtf_matrix.json]
    python3 scripts/ci/benchmark_matrix.py --list [--only …]
    uv run python scripts/ci/benchmark_matrix.py --cell <tag> [--work <dir>]
    python3 scripts/ci/benchmark_matrix.py --merge --plan '<the --list output>' [--work <dir>] [--out …]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMITTED = ROOT / "docs" / "data" / "rtf_matrix.json"
SCENES = ("empty", "powerline")
# The mission a scene's cell flies, when not the shared 4-waypoint square: benchmark_cell.py --mission.
MISSIONS = {"powerline": "inspection"}
RENDERER = "ovrtx"


def _cells(only: str | None) -> list[dict]:
    cells = []
    if only in (None, "physics"):
        cells += [
            {"renders": False, "device": d, "vehicle": "astro_max_base", "scene": "empty"} for d in ("cpu", "cuda")
        ]
    if only in (None, "rtx"):
        cells += [
            {"renders": True, "renderer": RENDERER, "device": "cuda", "vehicle": "astro_max_fpv", "scene": s}
            for s in SCENES
        ]
    return cells


def _key(cell: dict) -> tuple:
    return tuple(cell.get(k) for k in ("vehicle", "scene", "device"))


def _tag(cell: dict) -> str:
    return "-".join(_key(cell))


def _compatible_cell(cell: dict, spec: dict) -> bool:
    """Whether ``cell`` matches ``spec``, including observed ovrtx render evidence for RTX cells."""
    if cell.get("renders") is not bool(spec.get("renders")) or "kit" in cell:
        return False
    if spec.get("renders"):
        frames = cell.get("rendered_frames")
        return cell.get("renderer") == spec.get("renderer") and type(frames) is int and frames > 0
    return cell.get("renderer") is None


def _plan(only: str | None) -> tuple[list[dict], list[str]]:
    """The cells to fly and any tags skipped."""
    return _cells(only), []


def _ok(result: dict, spec: dict | None = None) -> bool:
    if result.get("error") or result.get("mission_ok") is not True:
        return False
    target = spec if spec is not None else {"renders": bool(result.get("renders")), "renderer": RENDERER}
    if spec is not None and _key(result) != _key(spec):
        return False
    return _compatible_cell(result, target)


def _run_cell(cell: dict, work: pathlib.Path, budget_s: float, cell_timeout: float) -> dict:
    stats_json = work / f"{_tag(cell)}.json"
    extra = ["--extra", "rtx"] if cell["renders"] else []
    # fmt: off
    cmd = [
        "uv", "run", *extra, "python", "scripts/ci/benchmark_cell.py",
        "--vehicle", cell["vehicle"], "--scene", cell["scene"], "--preset", "sitl", "--device", cell["device"],
        "--log", "--stats-json", str(stats_json),
        "--mission", MISSIONS.get(cell["scene"], "square"),
    ]
    # fmt: on
    env = {**os.environ, "NEWTON_CELL_FLY_S": str(budget_s)}
    print(f"\n===== {_tag(cell)}: {' '.join(cmd)} =====", flush=True)

    # Carry only the requested axes; renderer and rendered_frames must come from observed child stats.
    axes = {k: cell[k] for k in ("renders", "device", "vehicle", "scene")}
    result = dict(axes)
    stats_json.unlink(missing_ok=True)  # a stale per-tag file must never pass for fresh data
    # One wall leash for the whole cell, because the cell is the whole flight: it builds PX4 and,
    # for an RTX cell, warms shaders, reaches lockstep, flies, and dumps its stats.
    # A stale sim on :4560 needs no pre-check: it surfaces as the cell's own bind failure.
    proc_error: str | None = None
    try:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, timeout=cell_timeout, check=False)
        if proc.returncode != 0:
            proc_error = f"cell exited with code {proc.returncode}"
    except subprocess.TimeoutExpired:
        proc_error = f"cell did not finish within {cell_timeout:.0f}s"
    if stats_json.exists():
        result.update(json.loads(stats_json.read_text()))
        if _key(result) != _key(axes):
            proc_error = proc_error or f"cell reported {_key(result)!r} instead of requested {_key(axes)!r}"
    else:
        proc_error = proc_error or "cell dumped no stats"
    if proc_error is not None:
        result.update(axes)
        result["mission_ok"] = False
        if not result.get("error"):
            result["error"] = proc_error
    return result


def _box_meta() -> dict:
    """What the box that flew a cell knows for ``_meta``: its GPU, and the mission the cell flies."""
    # An import, not a copy, keeps one definition of the mission. It sits here, not at the top,
    # because it imports nexus and the merge runs on a box without it.
    from benchmark_cell import ALT, MISSION

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return {
        "gpu": gpu.splitlines()[0] if gpu else "unknown",
        "mission": "; ".join(f"{x:g},{y:g},{z:g}" for x, y, z in MISSION),
        "alt_m": ALT,
    }


def _finish(results: list[dict], skipped: list[str], box: dict, out: pathlib.Path, work: pathlib.Path) -> int:
    """Write the matrix and bench entries from the fresh cells; refuse to write if any fresh cell failed."""
    fresh = list(results)
    bad = [_tag(c) for c in fresh if not _ok(c)]
    if not fresh or bad:
        print(f"FAILED cells: {', '.join(bad) if bad else 'none'}", flush=True)
        return 1

    # Partial runs, with --only, keep cells they didn't fly: merge fresh cells over the committed
    # matrix, keyed by the cell axes, and drop committed cells the matrix no longer flies or whose
    # renderer no longer matches (such as legacy RTX rows).
    if COMMITTED.exists():
        fresh_keys = {_key(c) for c in results}
        planned = {_key(c): c for c in _cells(None)}
        prior = json.loads(COMMITTED.read_text()).get("cells", [])
        results = results + [
            c
            for c in prior
            if (spec := planned.get(_key(c))) is not None and _key(c) not in fresh_keys and _compatible_cell(c, spec)
        ]

    sha = (
        os.environ.get("GITHUB_SHA")
        or subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    meta = {"sha": sha[:12], "recorded": time.strftime("%Y-%m-%d"), **box, "skipped": skipped}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"_meta": meta, "cells": results}, indent=2) + "\n")
    print(f"\nwrote {out} ({len(results)} cells, {len(skipped)} skipped)", flush=True)

    bench = [
        {
            "name": f"rtf[{c['vehicle']}|{c['device']}|{c['scene']}]",
            "unit": "x realtime",
            "value": c["rtf"],
            "biggerIsBetter": True,
        }
        for c in results
        if c.get("rtf") is not None
    ]
    (work / "benchmark.json").write_text(json.dumps(bench, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["physics", "rtx"], default=None, help="run one table only")
    ap.add_argument("--list", action="store_true", help="print the cells to fly and the tags skipped as JSON")
    ap.add_argument("--cell", default=None, metavar="TAG", help="fly one cell and leave its result in --work")
    ap.add_argument("--merge", action="store_true", help="join the cell results in --work into the matrix")
    ap.add_argument("--plan", default=None, help="with --merge: the --list output, for planned and skipped cells")
    ap.add_argument("--out", default=str(ROOT / "docs" / "data" / "rtf_matrix.json"))
    ap.add_argument("--work", default=str(ROOT / ".eval-artifacts" / "matrix"), help="per-cell artifact dir")
    ap.add_argument("--budget", type=float, default=600.0, help="per-cell flight budget [sim s]")
    ap.add_argument("--cell-timeout", type=float, default=2400.0, help="per-cell wall leash [s]")
    args = ap.parse_args()

    if args.list:
        cells, skipped = _plan(args.only)
        print(json.dumps({"cells": [{**c, "tag": _tag(c)} for c in cells], "skipped": skipped}))
        return 0

    work = pathlib.Path(args.work).resolve()  # the cell runs from the repo root, whatever this process's cwd
    work.mkdir(parents=True, exist_ok=True)
    out = pathlib.Path(args.out)

    if args.cell:
        cell = next((c for c in _cells(None) if _tag(c) == args.cell), None)
        if cell is None:
            ap.error(f"unknown cell {args.cell!r}; the tags: {', '.join(_tag(c) for c in _cells(None))}")
        result = _run_cell(cell, work, args.budget, args.cell_timeout)
        # The result and what only this box knows, for --merge on a box with no GPU.
        (work / f"{args.cell}.cell.json").write_text(json.dumps({"result": result, **_box_meta()}, indent=2) + "\n")
        if not _ok(result, cell):
            print(f"FAILED cell: {args.cell}: {result.get('error') or 'mission not completed'}", flush=True)
            return 1
        return 0

    if args.merge:
        parts = sorted(work.glob("*.cell.json"))
        if not parts:
            print(f"no cell result under {work}", flush=True)
            return 1
        by_tag = {p.name.removesuffix(".cell.json"): json.loads(p.read_text()) for p in parts}
        specs = {_tag(c): c for c in _cells(None)}
        plan = json.loads(args.plan) if args.plan else None
        skipped = plan.get("skipped", []) if plan else []
        if plan is not None:
            tags = [c["tag"] for c in plan.get("cells", [])]
            missing = [tag for tag in tags if tag not in by_tag]
            if missing:
                print(f"missing cell results for planned tags: {', '.join(missing)}", flush=True)
                return 1
        else:
            tags = list(by_tag)
        bad = [tag for tag in tags if tag not in specs or not _ok(by_tag[tag]["result"], specs[tag])]
        if bad:
            print(f"FAILED cells: {', '.join(bad)}", flush=True)
            return 1
        loaded = [by_tag[tag] for tag in tags]
        box = {k: loaded[0][k] for k in ("gpu", "mission", "alt_m")}
        return _finish([p["result"] for p in loaded], skipped, box, out, work)

    cells, skipped = _plan(args.only)
    results = [_run_cell(cell, work, args.budget, args.cell_timeout) for cell in cells]
    return _finish(results, skipped, _box_meta(), out, work)


if __name__ == "__main__":
    sys.exit(main())
