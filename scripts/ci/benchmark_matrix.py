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
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMITTED = ROOT / "docs" / "data" / "rtf_matrix.json"
SCENES = ("empty", "powerline")
# The mission a scene's cell flies, when not the shared 4-waypoint square: benchmark_cell.py --mission.
MISSIONS = {"powerline": "inspection"}
RENDERER = "ovrtx"
_BOX_META_KEYS = ("gpu", "mission", "alt_m")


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
    if cell.get("renderer") is not None:
        return False
    return "rendered_frames" not in cell or (type(cell.get("rendered_frames")) is int and cell["rendered_frames"] == 0)


def _plan(only: str | None) -> tuple[list[dict], list[str]]:
    """The cells to fly and any tags skipped."""
    return _cells(only), []


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _ok(result: dict) -> bool:
    return result.get("error") is None and type(result.get("mission_ok")) is bool and result["mission_ok"] is True


def _valid_result(result: object, tag: str, spec: dict) -> bool:
    """Whether a cell result matches ``tag`` and ``spec`` with strict metric types and render evidence."""
    if not isinstance(result, dict):
        return False
    if not all(isinstance(result.get(k), str) for k in ("vehicle", "scene", "device")):
        return False
    if _tag(result) != tag or result.get("renders") is not bool(spec.get("renders")) or "kit" in result:
        return False
    mission_ok = result.get("mission_ok")
    if type(mission_ok) is not bool:
        return False
    error = result.get("error")
    if error is not None and not isinstance(error, str):
        return False
    if mission_ok and error is None:
        if not _compatible_cell(result, spec):
            return False
        if not _is_finite_number(result.get("rtf")):
            return False
        rtf_win = result.get("rtf_win")
        required_win = ("min", "avg", "max", "std") if not spec.get("renders") else ("min", "avg", "max")
        if not isinstance(rtf_win, dict) or not all(_is_finite_number(rtf_win.get(k)) for k in required_win):
            return False
        if "std" in rtf_win and not _is_finite_number(rtf_win.get("std")):
            return False
    else:
        if result.get("renderer") not in (None, spec.get("renderer")):
            return False
        if "rendered_frames" in result and (
            type(result.get("rendered_frames")) is not int or result["rendered_frames"] < 0
        ):
            return False
        if result.get("rtf") is not None and not _is_finite_number(result.get("rtf")):
            return False
    return True


def _run_cell(cell: dict, work: pathlib.Path, budget_s: float, cell_timeout: float) -> dict:
    stats_json = work / f"{_tag(cell)}.json"
    extra = ["--extra", "rtx"] if cell["renders"] else []
    # fmt: off
    cmd = [
        "uv", "run", *extra, "python", "scripts/ci/benchmark_cell.py",
        "--vehicle", cell["vehicle"], "--scene", cell["scene"], "--device", cell["device"],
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
        try:
            loaded_stats = json.loads(stats_json.read_text())
        except json.JSONDecodeError:
            loaded_stats = None
            proc_error = proc_error or "cell dumped invalid stats JSON"
        if isinstance(loaded_stats, dict):
            result.update(loaded_stats)
        elif loaded_stats is not None:
            proc_error = proc_error or "cell dumped non-object stats JSON"
    else:
        proc_error = proc_error or "cell dumped no stats"
    if proc_error is not None:
        # Preserve requested axes and never let stats.json mask a non-zero exit or timeout.
        result.update(axes)
        result["mission_ok"] = False
        existing_error = result.get("error")
        result["error"] = existing_error if isinstance(existing_error, str) and existing_error else proc_error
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


def _stage_text(target: pathlib.Path, text: str) -> pathlib.Path:
    """Write ``text`` to a flushed temp file beside ``target`` for atomic ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def _finish(
    results: list[dict],
    skipped: list[str],
    box: dict,
    out: pathlib.Path,
    work: pathlib.Path,
    *,
    expected: list[dict] | None = None,
    bench_out: pathlib.Path | None = None,
) -> int:
    """Verify every fresh cell matches its requested spec and passed before atomically publishing outputs."""
    fresh = list(results)
    if not fresh:
        print("INVALID cells: no fresh results", flush=True)
        return 1
    specs = {_tag(c): c for c in _cells(None)}
    if expected is not None:
        if len(fresh) != len(expected):
            print(f"INVALID cells: got {len(fresh)} result(s) for {len(expected)} planned cell(s)", flush=True)
            return 1
        pairs = list(zip(fresh, expected, strict=True))
    else:
        pairs = [
            (
                c,
                specs.get(_tag(c))
                if isinstance(c, dict) and all(isinstance(c.get(k), str) for k in ("vehicle", "scene", "device"))
                else None,
            )
            for c in fresh
        ]
    seen_tags: set[str] = set()
    invalid: list[str] = []
    for c, spec in pairs:
        if spec is None or not _valid_result(c, _tag(spec), spec):
            label = (
                _tag(spec)
                if spec is not None
                else (
                    "<non-dict>"
                    if not isinstance(c, dict)
                    else (
                        _tag(c)
                        if all(isinstance(c.get(k), str) for k in ("vehicle", "scene", "device"))
                        else "<missing-axes>"
                    )
                )
            )
            invalid.append(label)
            continue
        tag = _tag(spec)
        if tag in seen_tags:
            invalid.append(f"duplicate:{tag}")
        seen_tags.add(tag)
    if invalid:
        print(f"INVALID cells: {', '.join(invalid)}", flush=True)
        return 1
    bad = [_tag(c) for c in fresh if not _ok(c)]
    if bad:
        print(f"FAILED cells: {', '.join(bad)}", flush=True)
        return 1

    # Partial runs, with --only, keep cells they didn't fly: merge fresh cells over the committed
    # matrix, keyed by the cell axes, and drop committed cells the matrix no longer flies or whose
    # renderer no longer matches (such as legacy Kit RTX rows).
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
    matrix_text = json.dumps({"_meta": meta, "cells": results}, indent=2) + "\n"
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
    bench_text = json.dumps(bench, indent=2)
    bench_path = work / "benchmark.json" if bench_out is None else bench_out

    # Stage both outputs first and restore benchmark.json if replacing out fails so an OSError
    # never leaves the two files out of sync.
    tmp_bench: pathlib.Path | None = None
    tmp_out: pathlib.Path | None = None
    backup_bench: pathlib.Path | None = None
    bench_replaced = False
    bench_existed = bench_path.is_file()
    try:
        if bench_path.is_dir():
            raise IsADirectoryError(f"{bench_path} is a directory")
        if out.is_dir():
            raise IsADirectoryError(f"{out} is a directory")
        if bench_existed:
            backup_bench = _stage_text(bench_path, bench_path.read_text())
        tmp_bench = _stage_text(bench_path, bench_text)
        tmp_out = _stage_text(out, matrix_text)
        os.replace(tmp_bench, bench_path)
        tmp_bench = None
        bench_replaced = True
        os.replace(tmp_out, out)
        tmp_out = None
    except OSError as exc:
        if bench_replaced:
            if backup_bench is not None:
                os.replace(backup_bench, bench_path)
                backup_bench = None
            elif not bench_existed:
                bench_path.unlink(missing_ok=True)
        print(f"failed writing benchmark outputs: {exc}", flush=True)
        return 1
    finally:
        if tmp_bench is not None:
            tmp_bench.unlink(missing_ok=True)
        if tmp_out is not None:
            tmp_out.unlink(missing_ok=True)
        if backup_bench is not None:
            backup_bench.unlink(missing_ok=True)
    print(f"\nwrote {out} ({len(results)} cells, {len(skipped)} skipped)", flush=True)
    return 0


def _valid_tags(plan_json: str | None) -> tuple[set[str] | None, list[str]]:
    """The planned cell tags a merge requires and the skipped tags recorded in the plan."""
    specs = {_tag(c): c for c in _cells(None)}
    known = set(specs)
    if not plan_json:
        return known, []
    try:
        plan = json.loads(plan_json)
    except json.JSONDecodeError:
        print("invalid plan JSON", flush=True)
        return None, []
    if not isinstance(plan, dict):
        print("invalid plan: expected a JSON object", flush=True)
        return None, []
    raw_skipped = plan.get("skipped", [])
    if not isinstance(raw_skipped, list) or not all(isinstance(s, str) for s in raw_skipped):
        print("invalid plan: skipped must be a list of strings", flush=True)
        return None, []
    raw_cells = plan.get("cells")
    if not isinstance(raw_cells, list) or not raw_cells:
        print("invalid plan: cells must be a non-empty list", flush=True)
        return None, []
    planned: set[str] = set()
    for entry in raw_cells:
        if not isinstance(entry, dict) or not isinstance(entry.get("tag"), str):
            print(f"invalid plan cell entry: {entry!r}", flush=True)
            return None, []
        tag = entry["tag"]
        spec = specs.get(tag)
        if spec is None:
            print(f"unknown or obsolete plan tag: {tag}", flush=True)
            return None, []
        if tag in planned:
            print(f"duplicate plan tag: {tag}", flush=True)
            return None, []
        for axis in ("vehicle", "scene", "device"):
            if axis in entry and entry[axis] != spec[axis]:
                print(f"mismatched plan axis {axis!r} for {tag}: {entry[axis]!r} != {spec[axis]!r}", flush=True)
                return None, []
        if "renders" in entry and entry["renders"] is not spec["renders"]:
            print(f"mismatched plan axis 'renders' for {tag}: {entry['renders']!r} != {spec['renders']!r}", flush=True)
            return None, []
        if "renderer" in entry and entry["renderer"] != spec.get("renderer"):
            print(
                f"mismatched plan axis 'renderer' for {tag}: {entry['renderer']!r} != {spec.get('renderer')!r}",
                flush=True,
            )
            return None, []
        planned.add(tag)
    return planned, list(raw_skipped)


def _valid_payload(payload: object, tag: str, spec: dict) -> bool:
    """Whether a parsed ``*.cell.json`` payload carries required box metadata and a valid result for ``tag``."""
    if not isinstance(payload, dict):
        return False
    if not (
        isinstance(payload.get("gpu"), str)
        and isinstance(payload.get("mission"), str)
        and _is_finite_number(payload.get("alt_m"))
    ):
        return False
    return _valid_result(payload.get("result"), tag, spec)


def _merge(
    work: pathlib.Path, out: pathlib.Path, plan_json: str | None, *, bench_out: pathlib.Path | None = None
) -> int:
    """Join validated ``*.cell.json`` files under ``work`` into the matrix."""
    valid_tags, skipped = _valid_tags(plan_json)
    if not valid_tags:
        print("refusing to merge with invalid or empty plan", flush=True)
        return 1
    parts = sorted(work.glob("*.cell.json"))
    if not parts:
        print(f"no cell result under {work}", flush=True)
        return 1
    specs = {_tag(c): c for c in _cells(None)}
    loaded: dict[str, dict] = {}
    for part in parts:
        tag = part.name.removesuffix(".cell.json")
        if tag not in valid_tags:
            print(f"ignoring obsolete or unplanned cell result: {part.name}", flush=True)
            continue
        try:
            payload = json.loads(part.read_text())
        except json.JSONDecodeError:
            print(f"ignoring invalid or legacy cell result: {part.name}", flush=True)
            continue
        if not _valid_payload(payload, tag, specs[tag]):
            print(f"ignoring invalid or legacy cell result: {part.name}", flush=True)
            continue
        loaded[tag] = payload
    if not loaded:
        print(f"no valid cell result under {work}", flush=True)
        return 1
    missing = sorted(valid_tags - set(loaded))
    if missing:
        print(f"missing valid cell results for planned tags: {', '.join(missing)}", flush=True)
        return 1
    ordered_specs = [c for c in _cells(None) if _tag(c) in valid_tags]
    ordered = [loaded[_tag(c)] for c in ordered_specs]
    box = {k: ordered[0][k] for k in _BOX_META_KEYS}
    return _finish([p["result"] for p in ordered], skipped, box, out, work, expected=ordered_specs, bench_out=bench_out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["physics", "rtx"], default=None, help="run one table only")
    ap.add_argument("--list", action="store_true", help="print the cells to fly and the tags skipped as JSON")
    ap.add_argument("--cell", default=None, metavar="TAG", help="fly one cell and leave its result in --work")
    ap.add_argument("--merge", action="store_true", help="join the cell results in --work into the matrix")
    ap.add_argument(
        "--plan",
        default=None,
        help="with --merge: the --list output; validates and requires every planned cell before writing output",
    )
    ap.add_argument("--out", default=str(ROOT / "docs" / "data" / "rtf_matrix.json"))
    ap.add_argument(
        "--benchmark-out", default=None, help="output path for benchmark.json (default: <work>/benchmark.json)"
    )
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
    bench_out = pathlib.Path(args.benchmark_out) if args.benchmark_out else None

    if args.cell:
        cell = next((c for c in _cells(None) if _tag(c) == args.cell), None)
        if cell is None:
            ap.error(f"unknown cell {args.cell!r}; the tags: {', '.join(_tag(c) for c in _cells(None))}")
        result = _run_cell(cell, work, args.budget, args.cell_timeout)
        # The result and what only this box knows, for --merge on a box with no GPU.
        (work / f"{args.cell}.cell.json").write_text(json.dumps({"result": result, **_box_meta()}, indent=2) + "\n")
        if not _valid_result(result, args.cell, cell) or not _ok(result):
            reason = result.get("error") or (
                "mission not completed" if not _ok(result) else "invalid or incomplete cell metrics"
            )
            print(f"FAILED cell: {args.cell}: {reason}", flush=True)
            return 1
        return 0

    if args.merge:
        return _merge(work, out, args.plan, bench_out=bench_out)

    cells, skipped = _plan(args.only)
    results = [_run_cell(cell, work, args.budget, args.cell_timeout) for cell in cells]
    return _finish(results, skipped, _box_meta(), out, work, expected=cells, bench_out=bench_out)


if __name__ == "__main__":
    sys.exit(main())
