"""The Benchmarking page, which the docs hook renders from the committed data and the examples baselines."""

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _hook():
    spec = importlib.util.spec_from_file_location("benchmarks", ROOT / "docs" / "hooks" / "benchmarks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_built_page_plots_a_metric_when_the_baselines_hold_a_rule_for_it():
    """The built page plots a metric when `scripts/ci/examples_baselines.json` holds a rule for it, and
    carries that rule's bound.

    Given a baselines file with a rule for `rtf` of `pid` and none for its `final_err_m`, when the docs
    build, then the built Benchmarking page names `rtf[pid]` with its bound and leaves out
    `final_err_m[pid]`. The rule is at least 0.8 of a recorded 5.0, so the bound is a `min` of 4.0. The
    page carries the bounds as one JSON block, which the page's script reads.
    """
    baselines = {"_meta": {"hardware": "a box"}, "pid": {"rtf": {"value": 5.0, "min_frac": 0.8}}}

    section = _hook().trends(baselines)

    block = re.search(r'<script type="application/json"[^>]*>(.*?)</script>', section, re.S)
    assert json.loads(block.group(1)) == {"rtf[pid]": {"min": 4.0}}


def test_the_examples_table_still_builds_from_the_committed_data_with_its_one_stamp():
    """The examples table on the Benchmarking page still builds from `docs/data/examples_bench.json`
    with its one `_meta` stamp.

    Given the committed docs data, when the docs build, then the Benchmarking page holds one row per
    example and the stamp with the sha, the date and the GPU.
    """
    data = json.loads((ROOT / "docs" / "data" / "examples_bench.json").read_text())
    examples = {entry["name"].split("[")[1].rstrip("]") for entry in data["entries"]}
    expected = [f"| `{example}` |" for example in examples] + list(data["_meta"].values())

    page = _hook().on_page_markdown("<!-- benchmark-examples -->\n", page=None, config=None, files=None)

    assert expected and [text for text in expected if text not in page] == []


def test_the_matrix_never_renders_legacy_kit_or_untagged_rtx_cells_as_ovrtx():
    """The in-process ovrtx table excludes historical Kit and untagged RTX rows."""
    hook = _hook()
    meta = {"gpu": "NVIDIA A10G", "recorded": "2026-08-16", "sha": "abc123", "alt_m": 5.0, "mission": "20,0,5"}
    physics = {"renders": False, "device": "cuda", "vehicle": "astro_max_base", "scene": "empty", "rtf": 1.97}
    legacy_kit = {
        "renders": True,
        "device": "cuda",
        "vehicle": "astro_max_fpv",
        "scene": "empty",
        "rtf": 0.63,
        "kit": {"wall_s": 66.7},
    }
    untagged_rtx = {
        "renders": True,
        "device": "cuda",
        "vehicle": "astro_max_fpv",
        "scene": "powerline",
        "rtf": 0.55,
    }
    ovrtx_missing_frames = {
        "renders": True,
        "renderer": "ovrtx",
        "device": "cuda",
        "vehicle": "astro_max_fpv",
        "scene": "empty",
        "rtf": 1.11,
    }
    ovrtx_zero_frames = {
        "renders": True,
        "renderer": "ovrtx",
        "rendered_frames": 0,
        "device": "cuda",
        "vehicle": "astro_max_fpv",
        "scene": "empty",
        "rtf": 1.12,
    }
    ovrtx_cell = {
        "renders": True,
        "renderer": "ovrtx",
        "rendered_frames": 120,
        "device": "cuda",
        "vehicle": "astro_max_fpv",
        "scene": "powerline",
        "rtf": 1.42,
    }

    legacy_only = hook.matrix_tables(
        {"_meta": meta, "cells": [physics, legacy_kit, untagged_rtx, ovrtx_missing_frames, ovrtx_zero_frames]}
    )
    assert "1.97×" in legacy_only
    assert "**RTX rendering**" not in legacy_only
    assert "0.63×" not in legacy_only
    assert "0.55×" not in legacy_only
    assert "1.11×" not in legacy_only
    assert "1.12×" not in legacy_only
    assert "pending the first scheduled" in legacy_only

    mixed = hook.matrix_tables({"_meta": meta, "cells": [physics, legacy_kit, ovrtx_missing_frames, ovrtx_cell]})
    assert "**RTX rendering**" in mixed
    assert "1.42×" in mixed
    assert "`powerline`" in mixed
    assert "0.63×" not in mixed
    assert "1.11×" not in mixed


def test_the_committed_matrix_never_renders_legacy_kit_cells_as_ovrtx():
    """The committed matrix holds no legacy Kit or Cesium cells and never renders them as ovrtx."""
    hook = _hook()
    data = json.loads((ROOT / "docs" / "data" / "rtf_matrix.json").read_text())
    legacy_rtx = [
        c for c in data.get("cells", []) if c.get("renders") and not hook._is_ovrtx_cell(c) and c.get("rtf") is not None
    ]
    ovrtx_rtx = [c for c in data.get("cells", []) if hook._is_ovrtx_cell(c) and c.get("rtf") is not None]

    page = hook.on_page_markdown("<!-- benchmark-matrix -->\n", page=None, config=None, files=None)

    assert legacy_rtx == []
    assert all("kit" not in c and c.get("scene") != "cesium" for c in data.get("cells", []))
    assert "**Physics only**" in page
    if not ovrtx_rtx:
        assert "**RTX rendering**" not in page
        assert "pending the first scheduled" in page
