"""mkdocs hook: render benchmark tables from the committed data under ``docs/data/``.

Three markers, replaced at build time. The CI legs refresh the data files via reviewed
data-refresh PRs, and the site never fetches anything at build or view time:

* ``<!-- benchmark-matrix -->``: the Real-Time Factor (RTF) matrix tables from
  ``docs/data/rtf_matrix.json``, produced by ``scripts/ci/benchmark_matrix.py``: the 4-waypoint
  square on ``empty`` and the power-line inspection on ``powerline``.
* ``<!-- benchmark-examples -->``: the cross-example table from
  ``docs/data/examples_bench.json``, produced by ``scripts/ci/evaluate_examples.py``.
* ``<!-- example-stats: <name> -->``: one example's measured metrics as a small table
  from the same data file; renders a "no CI data yet" note for examples not yet in the feed.
* ``<!-- benchmark-trends -->``: the trend panels, which ``javascripts/bench-trends.js`` draws in
  the browser from the per-commit bench feed on the CI bucket. The build only states which metrics
  to plot and the bound each one's gate enforces, from ``scripts/ci/examples_baselines.json``.

As with ``vehicle_previews.py``, this lives under ``docs/hooks`` as a build tool, not content.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2]
_MATRIX = _REPO / "docs/data/rtf_matrix.json"
_EXAMPLES = _REPO / "docs/data/examples_bench.json"
_BASELINES = _REPO / "scripts/ci/examples_baselines.json"
_CATALOG = _REPO / "nexus_uav/_src/config/catalog.yaml"  # names the bucket's base, which the feed sits under
_MARKER = re.compile(
    r"<!--\s*(?P<kind>benchmark-matrix|benchmark-examples|benchmark-trends|example-stats:\s*(?P<name>[\w.-]+))\s*-->"
)
_ENTRY = re.compile(r"(?P<metric>[\w.-]+)\[(?P<example>[\w.-]+)\]")


def _fmt(value, unit: str) -> str:
    if unit == "x realtime":
        return f"{value:.2f}×"
    if unit == "m":
        return f"{value:.3f} m"
    if unit == "deg":
        return f"{value:.1f}°"
    if unit == "s":
        return f"{value:.1f} s"
    if isinstance(value, float) and not value.is_integer():
        return f"{value:.4g}"
    return f"{int(value)}"


def _stamp(meta: dict) -> str:
    return (
        f"<small>Measured on **{meta.get('gpu', 'unknown')}** · {meta.get('recorded', '?')} · "
        f"commit `{meta.get('sha', '?')}`</small>"
    )


_RTX_RENDERER = "ovrtx"


def _is_ovrtx_cell(cell: dict) -> bool:
    """Whether an RTX cell records an in-process ovrtx run rather than a legacy Kit run."""
    frames = cell.get("rendered_frames")
    has_frames = frames is None or (type(frames) is int and frames > 0)
    return bool(cell.get("renders")) and cell.get("renderer") == _RTX_RENDERER and "kit" not in cell and has_frames


def matrix_tables(data: dict) -> str:
    """Render the physics and in-process RTX tables from a parsed matrix JSON payload."""
    meta, cells = data.get("_meta", {}), data.get("cells", [])
    out: list[str] = []

    def win(cell: dict) -> str:
        w = cell.get("rtf_win") or {}
        if not w:
            return ""
        return f"{w['min']:.2f} / {w['avg']:.2f} / {w['max']:.2f} (σ {w['std']:.2f})"

    physics = [c for c in cells if not c.get("renders") and c.get("rtf") is not None]
    if physics:
        out += ["**Physics only** (a vehicle with no RTX sensor, no renderer)", ""]
        out += ["| Vehicle | Scene | Device | Steady RTF | Window min / avg / max |", "|---|---|---|---|---|"]
        out += [
            f"| `{c['vehicle']}` | `{c['scene']}` | {c['device']} | **{c['rtf']:.2f}×** | {win(c)} |"
            for c in physics
        ]
        out.append("")

    rtx = [c for c in cells if _is_ovrtx_cell(c) and c.get("rtf") is not None]
    if rtx:
        vehicles = list(dict.fromkeys(c["vehicle"] for c in rtx))
        scenes = list(dict.fromkeys(c["scene"] for c in rtx))
        by = {(c["vehicle"], c["scene"]): c for c in rtx}
        out += ["**RTX rendering** (the camera rendered in the loop's process through `ovrtx`, GPU)", ""]
        out += ["| Vehicle | " + " | ".join(f"`{s}`" for s in scenes) + " |", "|---|" + "---|" * len(scenes)]
        for v in vehicles:
            row = [f"**{by[(v, s)]['rtf']:.2f}×**" if (v, s) in by else "" for s in scenes]
            out.append(f"| `{v}` | " + " | ".join(row) + " |")
        out.append("")
        if any(s == "powerline" for s in scenes):
            out += ["<small>`powerline` flies an inspection of its power line, not the waypoints below.</small>", ""]
    else:
        out += ["*In-process `ovrtx` RTX cells pending the first scheduled `gpu-benchmark-matrix` run.*", ""]

    out.append(
        _stamp(meta)
        + f"<br><small>Mission: takeoff to {meta.get('alt_m', '?')} m, then waypoints `{meta.get('mission', '?')}` "
        "(x,y,z world offsets [m] from the takeoff point; +x is north).</small>"
    )
    return "\n".join(out)


def _matrix_tables() -> str:
    if not _MATRIX.exists():
        return "<!-- benchmark-matrix: docs/data/rtf_matrix.json missing -->"
    return matrix_tables(json.loads(_MATRIX.read_text()))


def _examples_data() -> tuple[dict, dict[str, list[dict]]]:
    data = json.loads(_EXAMPLES.read_text()) if _EXAMPLES.exists() else {}
    grouped: dict[str, list[dict]] = {}
    for e in data.get("entries", []):
        m = _ENTRY.fullmatch(e.get("name", ""))
        if m:
            grouped.setdefault(m["example"], []).append({**e, "metric": m["metric"]})
    return data.get("_meta", {}), grouped


def _examples_table() -> str:
    meta, grouped = _examples_data()
    if not grouped:
        return "<!-- benchmark-examples: docs/data/examples_bench.json missing/empty -->"
    out = ["| Example | Steady RTF | Pose APE rmse | Other measured metrics |", "|---|---|---|---|"]
    for example, entries in grouped.items():
        by = {e["metric"]: e for e in entries}
        rtf = f"**{by['rtf']['value']:.2f}×**" if "rtf" in by else ""
        ape = _fmt(by["ape_trans_rmse_m"]["value"], "m") if "ape_trans_rmse_m" in by else ""
        rest = ", ".join(
            f"{e['metric']} {_fmt(e['value'], e.get('unit', ''))}"
            for e in entries
            if e["metric"] not in ("rtf", "ape_trans_rmse_m")
        )
        out.append(f"| `{example}` | {rtf} | {ape} | {rest} |")
    out += ["", _stamp(meta)]
    return "\n".join(out)


def _example_stats(name: str) -> str:
    meta, grouped = _examples_data()
    entries = grouped.get(name)
    if not entries:
        return (
            f"*No CI-measured stats for `{name}` yet: they appear here after the first "
            f"`gpu-examples` run that covers it on the pinned runner.*"
        )
    out = ["| Metric | Value |", "|---|---|"]
    out += [f"| `{e['metric']}` | {_fmt(e['value'], e.get('unit', ''))} |" for e in entries]
    out += ["", _stamp(meta)]
    return "\n".join(out)


def _bound(rule) -> dict | None:
    """The bound a baseline rule enforces, as ``min`` and ``max`` of what passes, the way the
    harness's ``_check`` reads the rule: a bare value is an exact match, ``min``/``max`` are absolute,
    ``min_frac``/``max_frac`` are relative to the recorded value and idle while it's null. A rule
    on a non-number, such as a flag, has no panel.
    """
    if isinstance(rule, bool):
        return None
    if not isinstance(rule, dict):
        return {"min": rule, "max": rule}
    bound = {}
    value = rule.get("value")
    lows = [rule["min"]] if "min" in rule else []
    highs = [rule["max"]] if "max" in rule else []
    if value is not None:
        lows += [value * rule["min_frac"]] if "min_frac" in rule else []
        highs += [value * rule["max_frac"]] if "max_frac" in rule else []
    if lows:
        bound["min"] = max(lows)
    if highs:
        bound["max"] = min(highs)
    return bound


def trends(baselines: dict, repo: str = "") -> str:
    """The trend section for ``baselines``: the gated metrics, each with its bound, as one JSON block
    the page's script reads, the feed's URL and ``repo``, whose commit pages a point links to. The
    metrics carry the feed's names, ``metric[example]``, in the baselines' order.
    """
    gates = {}
    for example, rules in baselines.items():
        if example == "_meta":
            continue
        for metric, rule in rules.items():
            bound = _bound(rule)
            if bound is not None:
                gates[f"{metric}[{example}]"] = bound
    base = (yaml.safe_load(_CATALOG.read_text()).get("assets") or {}).get("base", "")
    return "\n".join(
        [
            f'<div class="bench-trends" data-feed="{base}/ci/bench/latest.json" data-repo="{repo}" markdown="0">',
            f'<script type="application/json" id="bench-gates">{json.dumps(gates)}</script>',
            '<p class="bench-trends-status">Loading the trend feed…</p>',
            "</div>",
        ]
    )


def on_page_markdown(markdown: str, *, page, config, files) -> str:
    if not _MARKER.search(markdown):
        return markdown

    def replace(match: re.Match) -> str:
        kind = match.group("kind")
        if kind == "benchmark-matrix":
            return _matrix_tables()
        if kind == "benchmark-examples":
            return _examples_table()
        if kind == "benchmark-trends":
            return trends(json.loads(_BASELINES.read_text()), config["repo_url"])
        return _example_stats(match.group("name"))

    return _MARKER.sub(replace, markdown)
