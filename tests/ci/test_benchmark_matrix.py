"""The real-time factor benchmark matrix, scripts/ci/benchmark_matrix.py: planned cells, merge
validation, and renderer provenance checks across partial refreshes.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci" / "benchmark_matrix.py"
BOX = {"gpu": "NVIDIA A10G", "mission": "20,0,5; 20,-20,8; 0,-20,5; 0,0,5", "alt_m": 5.0}


def _module():
    spec = importlib.util.spec_from_file_location("benchmark_matrix", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _list_plan(only: str | None = None) -> dict:
    cmd = [sys.executable, str(SCRIPT), "--list"]
    if only is not None:
        cmd += ["--only", only]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def _write_cell(work: pathlib.Path, tag: str, result: dict, box: dict | None = None) -> None:
    meta = BOX if box is None else box
    (work / f"{tag}.cell.json").write_text(json.dumps({"result": result, **meta}))


def _write_committed(path: pathlib.Path, cells: list[dict]) -> pathlib.Path:
    path.write_text(json.dumps({"_meta": BOX, "cells": cells}))
    return path


def _rtf_win(rtf: float) -> dict:
    return {"min": round(rtf - 0.02, 3), "avg": rtf, "max": round(rtf + 0.02, 3), "std": 0.01}


def _physics_cell(device: str, rtf: float) -> dict:
    return {
        "renders": False,
        "device": device,
        "vehicle": "astro_max_base",
        "scene": "empty",
        "mission_ok": True,
        "rtf": rtf,
        "rtf_win": _rtf_win(rtf),
    }


def _ovrtx_cell(scene: str, rtf: float, *, rendered_frames: int = 120) -> dict:
    return {
        "renders": True,
        "renderer": "ovrtx",
        "rendered_frames": rendered_frames,
        "device": "cuda",
        "vehicle": "astro_max_fpv",
        "scene": scene,
        "mission_ok": True,
        "rtf": rtf,
        "rtf_win": _rtf_win(rtf),
    }


def _run_merge(mod, monkeypatch, committed: pathlib.Path, work: pathlib.Path, out: pathlib.Path, plan: dict) -> int:
    monkeypatch.setattr(mod, "COMMITTED", committed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_matrix.py",
            "--merge",
            "--plan",
            json.dumps(plan),
            "--work",
            str(work),
            "--out",
            str(out),
        ],
    )
    return mod.main()


def test_the_rtx_row_flies_empty_and_powerline(monkeypatch):
    """The matrix's RTX row flies `empty` and `powerline` through ovrtx even with a legacy token set."""
    monkeypatch.setenv("CESIUM_ION_TOKEN", "dummy-token")

    plan = _list_plan("rtx")

    assert plan["skipped"] == []
    assert [c["scene"] for c in plan["cells"]] == ["empty", "powerline"]
    assert [c.get("renderer") for c in plan["cells"]] == ["ovrtx", "ovrtx"]


def test_a_physics_refresh_drops_legacy_kit_rtx_cells_and_keeps_ovrtx_cells(tmp_path, monkeypatch):
    """A physics-only refresh invalidates legacy Kit or untagged RTX cells while keeping ovrtx cells."""
    mod = _module()
    committed = _write_committed(
        tmp_path / "rtf_matrix.json",
        [
            _physics_cell("cpu", 0.40),
            {
                "renders": True,
                "device": "cuda",
                "vehicle": "astro_max_fpv",
                "scene": "empty",
                "mission_ok": True,
                "rtf": 0.63,
                "rtf_win": _rtf_win(0.63),
                "kit": {"wall_s": 66.7},
            },
            _ovrtx_cell("powerline", 1.35),
        ],
    )
    monkeypatch.setattr(mod, "COMMITTED", committed)
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "out.json"
    fresh = [_physics_cell("cpu", 0.45), _physics_cell("cuda", 2.05)]

    rc = mod._finish(fresh, [], BOX, out, work)

    assert rc == 0
    cells = json.loads(out.read_text())["cells"]
    kept = {(c["vehicle"], c["scene"], c["device"]): c for c in cells}
    assert set(kept) == {
        ("astro_max_base", "empty", "cpu"),
        ("astro_max_base", "empty", "cuda"),
        ("astro_max_fpv", "powerline", "cuda"),
    }
    assert kept[("astro_max_fpv", "powerline", "cuda")]["renderer"] == "ovrtx"
    assert all("kit" not in c for c in cells)


def test_a_physics_refresh_drops_untagged_rtx_cells(tmp_path, monkeypatch):
    """A physics-only refresh drops a committed RTX cell that lacks an ovrtx renderer tag."""
    mod = _module()
    committed = _write_committed(
        tmp_path / "rtf_matrix.json",
        [
            {
                "renders": True,
                "device": "cuda",
                "vehicle": "astro_max_fpv",
                "scene": "empty",
                "mission_ok": True,
                "rtf": 0.63,
                "rtf_win": _rtf_win(0.63),
            }
        ],
    )
    monkeypatch.setattr(mod, "COMMITTED", committed)
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "out.json"
    fresh = [_physics_cell("cpu", 0.45)]

    rc = mod._finish(fresh, [], BOX, out, work)

    assert rc == 0
    cells = json.loads(out.read_text())["cells"]
    assert [(c["vehicle"], c["scene"], c["device"]) for c in cells] == [("astro_max_base", "empty", "cpu")]


def test_merge_ignores_obsolete_and_unplanned_cell_results(tmp_path, monkeypatch):
    """Merge requires every planned tag, ignores stale cesium or unplanned files, and preserves committed ovrtx rows."""
    mod = _module()
    committed = _write_committed(
        tmp_path / "committed.json",
        [
            _physics_cell("cpu", 0.40),
            _physics_cell("cuda", 1.90),
            {
                "renders": True,
                "device": "cuda",
                "vehicle": "astro_max_fpv",
                "scene": "empty",
                "mission_ok": True,
                "rtf": 0.63,
                "rtf_win": _rtf_win(0.63),
                "kit": {"wall_s": 66.7},
            },
            {
                "renders": True,
                "device": "cuda",
                "vehicle": "astro_max_fpv",
                "scene": "cesium",
                "mission_ok": True,
                "rtf": 0.59,
                "rtf_win": _rtf_win(0.59),
                "kit": {"wall_s": 70.0},
            },
            _ovrtx_cell("powerline", 1.35),
        ],
    )
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"

    _write_cell(work, "astro_max_base-empty-cpu", _physics_cell("cpu", 0.44))
    _write_cell(work, "astro_max_base-empty-cuda", _physics_cell("cuda", 2.02))
    # Stale obsolete cesium result left in a reused work directory.
    _write_cell(
        work,
        "astro_max_fpv-cesium-cuda",
        {
            "renders": True,
            "device": "cuda",
            "vehicle": "astro_max_fpv",
            "scene": "cesium",
            "mission_ok": True,
            "rtf": 0.59,
            "rtf_win": _rtf_win(0.59),
            "kit": {"wall_s": 70.0},
        },
    )
    # Unplanned RTX result during a physics-only merge.
    _write_cell(work, "astro_max_fpv-powerline-cuda", _ovrtx_cell("powerline", 1.25))

    plan = _list_plan("physics")
    rc = _run_merge(mod, monkeypatch, committed, work, out, plan)

    assert rc == 0
    cells = json.loads(out.read_text())["cells"]
    bench = json.loads((work / "benchmark.json").read_text())
    by_key = {(c["vehicle"], c["scene"], c["device"]): c for c in cells}
    assert set(by_key) == {
        ("astro_max_base", "empty", "cpu"),
        ("astro_max_base", "empty", "cuda"),
        ("astro_max_fpv", "powerline", "cuda"),
    }
    assert by_key[("astro_max_base", "empty", "cpu")]["rtf"] == 0.44
    assert by_key[("astro_max_base", "empty", "cuda")]["rtf"] == 2.02
    assert by_key[("astro_max_fpv", "powerline", "cuda")]["rtf"] == 1.35
    assert all("kit" not in c for c in cells)
    assert all(c.get("renderer") == "ovrtx" for c in cells if c.get("renders"))
    assert all("cesium" not in entry["name"] for entry in bench)


def test_merge_fails_when_any_planned_tag_is_missing(tmp_path, monkeypatch):
    """Merge fails without writing output if any planned cell tag has no accepted result."""
    mod = _module()
    committed = _write_committed(tmp_path / "committed.json", [_physics_cell("cpu", 0.40), _physics_cell("cuda", 1.90)])
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"

    _write_cell(work, "astro_max_base-empty-cpu", _physics_cell("cpu", 0.44))

    plan = _list_plan("physics")
    rc = _run_merge(mod, monkeypatch, committed, work, out, plan)

    assert rc == 1
    assert not out.exists()
    assert not (work / "benchmark.json").exists()


def test_merge_fails_when_a_planned_tag_is_rejected_as_legacy_kit(tmp_path, monkeypatch):
    """Merge fails without writing output when one planned RTX cell is valid and another is legacy Kit."""
    mod = _module()
    committed = _write_committed(tmp_path / "committed.json", [_physics_cell("cpu", 0.40)])
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"

    _write_cell(work, "astro_max_fpv-powerline-cuda", _ovrtx_cell("powerline", 1.35))
    _write_cell(
        work,
        "astro_max_fpv-empty-cuda",
        {
            "renders": True,
            "device": "cuda",
            "vehicle": "astro_max_fpv",
            "scene": "empty",
            "mission_ok": True,
            "rtf": 0.63,
            "rtf_win": _rtf_win(0.63),
            "kit": {"wall_s": 66.7},
        },
    )

    plan = _list_plan("rtx")
    rc = _run_merge(mod, monkeypatch, committed, work, out, plan)

    assert rc == 1
    assert not out.exists()
    assert not (work / "benchmark.json").exists()


@pytest.mark.parametrize(
    "bad_raw",
    [
        "[]",
        '"not a dict"',
        "null",
        "{not valid json",
        json.dumps({"result": _physics_cell("cuda", 2.02), "mission": BOX["mission"], "alt_m": 5.0}),
        json.dumps({"result": _physics_cell("cuda", 2.02), "gpu": BOX["gpu"], "alt_m": 5.0}),
        json.dumps({"result": _physics_cell("cuda", 2.02), "gpu": BOX["gpu"], "mission": BOX["mission"]}),
        json.dumps(
            {"result": _physics_cell("cuda", 2.02), "gpu": BOX["gpu"], "mission": BOX["mission"], "alt_m": True}
        ),
        json.dumps(
            {
                "result": {**_physics_cell("cuda", 2.02), "mission_ok": "false"},
                **BOX,
            }
        ),
        json.dumps(
            {
                "result": {**_physics_cell("cuda", 2.02), "rtf": "2.02"},
                **BOX,
            }
        ),
        json.dumps(
            {
                "result": {**_physics_cell("cuda", 2.02), "rtf": True},
                **BOX,
            }
        ),
        json.dumps(
            {
                "result": {**_physics_cell("cuda", 2.02), "rtf_win": {"min": 1.9, "max": 2.1}},
                **BOX,
            }
        ),
        json.dumps(
            {
                "result": {**_physics_cell("cuda", 2.02), "rtf_win": {"min": 1.9, "avg": 2.0, "max": 2.1}},
                **BOX,
            }
        ),
        json.dumps(
            {
                "result": {**_physics_cell("cuda", 2.02), "error": 123},
                **BOX,
            }
        ),
    ],
)
def test_merge_rejects_malformed_or_incomplete_payloads_cleanly(tmp_path, monkeypatch, bad_raw):
    """Malformed JSON, non-dict payloads, missing box metadata, and bad metric types fail cleanly without raising."""
    mod = _module()
    committed = _write_committed(tmp_path / "committed.json", [_physics_cell("cpu", 0.40)])
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"

    _write_cell(work, "astro_max_base-empty-cpu", _physics_cell("cpu", 0.44))
    (work / "astro_max_base-empty-cuda.cell.json").write_text(bad_raw)

    plan = _list_plan("physics")
    rc = _run_merge(mod, monkeypatch, committed, work, out, plan)

    assert rc == 1
    assert not out.exists()
    assert not (work / "benchmark.json").exists()


@pytest.mark.parametrize(
    "bad_plan",
    [
        {"cells": [{"tag": "astro_max_base-empty-cpu"}, {"tag": "astro_max_base-empty-cudaa"}], "skipped": []},
        {"cells": [{"tag": "astro_max_fpv-cesium-cuda"}], "skipped": []},
        {"cells": [{"tag": "astro_max_base-empty-cpu"}, {"tag": "astro_max_base-empty-cpu"}], "skipped": []},
        {
            "cells": [{"tag": "astro_max_base-empty-cpu", "vehicle": "astro_max_fpv"}],
            "skipped": [],
        },
        {
            "cells": [{"tag": "astro_max_base-empty-cpu", "scene": "powerline"}],
            "skipped": [],
        },
        {
            "cells": [{"tag": "astro_max_base-empty-cpu", "device": "cuda"}],
            "skipped": [],
        },
        {
            "cells": [{"tag": "astro_max_base-empty-cpu", "renders": True}],
            "skipped": [],
        },
        {
            "cells": [{"tag": "astro_max_fpv-empty-cuda", "renderer": "kit"}],
            "skipped": [],
        },
        {"cells": ["not-a-dict"], "skipped": []},
        {"cells": [], "skipped": []},
        {"skipped": []},
    ],
)
def test_merge_rejects_misspelled_or_malformed_plan_entries(tmp_path, monkeypatch, bad_plan):
    """Any duplicate, mismatched, unknown, or malformed entry in --plan fails with exit 1 and writes nothing."""
    mod = _module()
    committed = _write_committed(tmp_path / "committed.json", [_physics_cell("cpu", 0.40)])
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"

    _write_cell(work, "astro_max_base-empty-cpu", _physics_cell("cpu", 0.44))
    _write_cell(work, "astro_max_base-empty-cuda", _physics_cell("cuda", 2.02))

    rc = _run_merge(mod, monkeypatch, committed, work, out, bad_plan)

    assert rc == 1
    assert not out.exists()
    assert not (work / "benchmark.json").exists()


def test_merge_leaves_existing_outputs_untouched_when_a_valid_cell_failed(tmp_path, monkeypatch):
    """A schema-valid cell with mission_ok=False exits 1 and never overwrites existing out or benchmark.json."""
    mod = _module()
    committed = _write_committed(tmp_path / "committed.json", [_physics_cell("cpu", 0.40)])
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"
    bench = work / "benchmark.json"
    prior_out = '{"sentinel": "keep-out"}\n'
    prior_bench = '[{"sentinel": "keep-bench"}]\n'
    out.write_text(prior_out)
    bench.write_text(prior_bench)

    _write_cell(work, "astro_max_base-empty-cpu", _physics_cell("cpu", 0.44))
    _write_cell(
        work,
        "astro_max_base-empty-cuda",
        {
            "renders": False,
            "device": "cuda",
            "vehicle": "astro_max_base",
            "scene": "empty",
            "mission_ok": False,
            "rtf": 1.80,
            "rtf_win": _rtf_win(1.80),
        },
    )

    plan = _list_plan("physics")
    rc = _run_merge(mod, monkeypatch, committed, work, out, plan)

    assert rc == 1
    assert out.read_text() == prior_out
    assert bench.read_text() == prior_bench


def test_merge_fails_when_only_obsolete_or_legacy_cell_results_exist(tmp_path, monkeypatch):
    """Merge fails when a work directory has only obsolete cesium or legacy Kit cell files."""
    mod = _module()
    committed = _write_committed(tmp_path / "committed.json", [_physics_cell("cpu", 0.40)])
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"

    _write_cell(
        work,
        "astro_max_fpv-cesium-cuda",
        {
            "renders": True,
            "device": "cuda",
            "vehicle": "astro_max_fpv",
            "scene": "cesium",
            "mission_ok": True,
            "rtf": 0.59,
            "rtf_win": _rtf_win(0.59),
            "kit": {"wall_s": 70.0},
        },
    )
    _write_cell(
        work,
        "astro_max_fpv-empty-cuda",
        {
            "renders": True,
            "device": "cuda",
            "vehicle": "astro_max_fpv",
            "scene": "empty",
            "mission_ok": True,
            "rtf": 0.63,
            "rtf_win": _rtf_win(0.63),
            "kit": {"wall_s": 66.7},
        },
    )

    plan = _list_plan("rtx")
    rc = _run_merge(mod, monkeypatch, committed, work, out, plan)

    assert rc == 1
    assert not out.exists()


@pytest.mark.parametrize("mode", ["nonzero", "timeout"])
def test_run_cell_preserves_failure_over_ok_stats_json(tmp_path, monkeypatch, mode):
    """A non-zero exit or timeout records a failure even when stats.json claims mission_ok=True and error=None."""
    mod = _module()
    work = tmp_path / "work"
    work.mkdir()
    cell = next(c for c in mod._cells("physics") if c["device"] == "cpu")
    stats_path = work / f"{mod._tag(cell)}.json"

    def fake_run(cmd, **kwargs):
        stats_path.write_text(
            json.dumps(
                {
                    "mission_ok": True,
                    "error": None,
                    "rtf": 0.45,
                    "rtf_win": _rtf_win(0.45),
                }
            )
        )
        if mode == "timeout":
            raise subprocess.TimeoutExpired(cmd, timeout=30.0)
        return subprocess.CompletedProcess(cmd, returncode=2)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    result = mod._run_cell(cell, work, budget_s=10.0, cell_timeout=30.0)

    assert result["mission_ok"] is False
    expected = "within 30s" if mode == "timeout" else "code 2"
    assert expected in result["error"]
    assert not mod._ok(result)


def test_cell_cli_fails_when_physics_rtf_win_lacks_std(tmp_path, monkeypatch):
    """The `--cell` command fails immediately when a physics cell returns `rtf_win` without `std`."""
    mod = _module()
    work = tmp_path / "work"
    work.mkdir()
    cell = next(c for c in mod._cells("physics") if c["device"] == "cpu")
    incomplete = {**cell, "mission_ok": True, "rtf": 0.44, "rtf_win": {"min": 0.42, "avg": 0.44, "max": 0.46}}

    monkeypatch.setattr(mod, "_run_cell", lambda *args, **kwargs: incomplete)
    monkeypatch.setattr(mod, "_box_meta", lambda: BOX)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_matrix.py", "--cell", mod._tag(cell), "--work", str(work)],
    )

    assert mod.main() == 1


def test_merged_matrix_renders_through_docs_hook(tmp_path, monkeypatch):
    """A full physics + ovrtx merge produces JSON that `docs/hooks/benchmarks.py::matrix_tables` renders cleanly."""
    mod = _module()
    hook_spec = importlib.util.spec_from_file_location("benchmarks", ROOT / "docs" / "hooks" / "benchmarks.py")
    hook = importlib.util.module_from_spec(hook_spec)
    hook_spec.loader.exec_module(hook)

    committed = _write_committed(tmp_path / "committed.json", [])
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"

    _write_cell(work, "astro_max_base-empty-cpu", _physics_cell("cpu", 0.44))
    _write_cell(work, "astro_max_base-empty-cuda", _physics_cell("cuda", 2.02))
    _write_cell(work, "astro_max_fpv-empty-cuda", _ovrtx_cell("empty", 1.12))
    _write_cell(work, "astro_max_fpv-powerline-cuda", _ovrtx_cell("powerline", 0.94))

    plan = _list_plan()
    rc = _run_merge(mod, monkeypatch, committed, work, out, plan)

    assert rc == 0
    rendered = hook.matrix_tables(json.loads(out.read_text()))
    assert "**Physics only**" in rendered
    assert "**RTX rendering**" in rendered
    assert "0.44×" in rendered
    assert "2.02×" in rendered
    assert "1.12×" in rendered
    assert "0.94×" in rendered
    assert "(σ 0.01)" in rendered
    assert "`powerline`" in rendered


@pytest.mark.parametrize(
    "bad_rtx_stats",
    [
        {"mission_ok": True, "rtf": 1.12, "rtf_win": _rtf_win(1.12), "renderer": "ovrtx", "rendered_frames": 0},
        {"mission_ok": True, "rtf": 1.12, "rtf_win": _rtf_win(1.12), "renderer": "ovrtx"},
        {"mission_ok": True, "rtf": 1.12, "rtf_win": _rtf_win(1.12), "rendered_frames": 120},
        {"mission_ok": True, "rtf": 1.12, "rtf_win": _rtf_win(1.12), "renderer": None, "rendered_frames": 120},
        {"mission_ok": True, "rtf": 1.12, "rtf_win": _rtf_win(1.12), "renderer": "kit", "rendered_frames": 120},
    ],
)
def test_rtx_cell_requires_observed_ovrtx_renderer_and_positive_frames(tmp_path, monkeypatch, bad_rtx_stats):
    """An RTX cell fails unless the child process reports observed renderer='ovrtx' and rendered_frames > 0."""
    mod = _module()
    work = tmp_path / "work"
    work.mkdir()
    cell = next(c for c in mod._cells("rtx") if c["scene"] == "empty")
    stats_path = work / f"{mod._tag(cell)}.json"

    def fake_run(cmd, **kwargs):
        stats_path.write_text(json.dumps(bad_rtx_stats))
        return subprocess.CompletedProcess(cmd, returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(mod, "_box_meta", lambda: BOX)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_matrix.py", "--cell", mod._tag(cell), "--work", str(work)],
    )

    assert mod.main() == 1


def test_sequential_run_rejects_mismatched_or_duplicate_child_scene(tmp_path, monkeypatch):
    """A sequential run fails when a child returns a mismatched scene or duplicates another planned cell."""
    mod = _module()
    committed = _write_committed(tmp_path / "committed.json", [])
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"
    monkeypatch.setattr(mod, "COMMITTED", committed)
    monkeypatch.setattr(mod, "_box_meta", lambda: BOX)

    # Return an `empty` result even when the plan requests `powerline`.
    def fake_run_cell(cell, *_args, **_kwargs):
        return _ovrtx_cell("empty", 1.12)

    monkeypatch.setattr(mod, "_run_cell", fake_run_cell)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_matrix.py", "--only", "rtx", "--work", str(work), "--out", str(out)],
    )

    assert mod.main() == 1
    assert not out.exists()
    assert not (work / "benchmark.json").exists()


def test_atomic_write_keeps_existing_matrix_when_benchmark_out_fails(tmp_path, monkeypatch):
    """A write failure at `--benchmark-out` leaves an existing `rtf_matrix.json` unchanged with no temp files."""
    mod = _module()
    committed = _write_committed(tmp_path / "committed.json", [])
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "rtf_matrix.json"
    prior_bytes = b'{"sentinel": "keep-existing-matrix"}\n'
    out.write_bytes(prior_bytes)
    bad_bench_out = tmp_path / "benchmark_dir"
    bad_bench_out.mkdir()  # os.replace onto an existing directory raises IsADirectoryError

    _write_cell(work, "astro_max_base-empty-cpu", _physics_cell("cpu", 0.44))
    _write_cell(work, "astro_max_base-empty-cuda", _physics_cell("cuda", 2.02))

    plan = _list_plan("physics")
    monkeypatch.setattr(mod, "COMMITTED", committed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_matrix.py",
            "--merge",
            "--plan",
            json.dumps(plan),
            "--work",
            str(work),
            "--out",
            str(out),
            "--benchmark-out",
            str(bad_bench_out),
        ],
    )

    assert mod.main() == 1
    assert out.read_bytes() == prior_bytes
    assert list(tmp_path.glob(".*.tmp")) == []
    assert bad_bench_out.is_dir()


def test_atomic_write_keeps_existing_benchmark_when_matrix_out_fails(tmp_path, monkeypatch):
    """A write failure at `--out` restores an existing `benchmark.json` untouched with no temp files."""
    mod = _module()
    committed = _write_committed(tmp_path / "committed.json", [])
    work = tmp_path / "work"
    work.mkdir()
    bad_out = tmp_path / "matrix_dir"
    bad_out.mkdir()
    bench_out = work / "benchmark.json"
    prior_bench = b'[{"sentinel": "keep-existing-benchmark"}]\n'
    bench_out.write_bytes(prior_bench)

    _write_cell(work, "astro_max_base-empty-cpu", _physics_cell("cpu", 0.44))
    _write_cell(work, "astro_max_base-empty-cuda", _physics_cell("cuda", 2.02))

    plan = _list_plan("physics")
    monkeypatch.setattr(mod, "COMMITTED", committed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_matrix.py",
            "--merge",
            "--plan",
            json.dumps(plan),
            "--work",
            str(work),
            "--out",
            str(bad_out),
            "--benchmark-out",
            str(bench_out),
        ],
    )

    assert mod.main() == 1
    assert bench_out.read_bytes() == prior_bench
    assert list(tmp_path.glob(".*.tmp")) == []
    assert list(work.glob(".*.tmp")) == []
    assert bad_out.is_dir()

    # Also cover rollback when os.replace fails on the second target after replacing benchmark.json.
    real_replace = mod.os.replace
    target_out = tmp_path / "rtf_matrix.json"
    calls = 0

    def fail_on_matrix_replace(src, dst):
        nonlocal calls
        calls += 1
        if pathlib.Path(dst) == target_out:
            raise OSError("simulated disk error on matrix replace")
        return real_replace(src, dst)

    monkeypatch.setattr(mod.os, "replace", fail_on_matrix_replace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_matrix.py",
            "--merge",
            "--plan",
            json.dumps(plan),
            "--work",
            str(work),
            "--out",
            str(target_out),
            "--benchmark-out",
            str(bench_out),
        ],
    )
    assert mod.main() == 1
    assert bench_out.read_bytes() == prior_bench
    assert not target_out.exists()
    assert list(tmp_path.glob(".*.tmp")) == []
    assert list(work.glob(".*.tmp")) == []


def test_benchmark_cell_render_evidence_reads_ovrtx_peer_and_image_writes(tmp_path):
    """`benchmark_cell._render_evidence` requires a started `RenderStage` and rejects `RenderStageFake`."""
    import types

    import nexus_uav as nx
    from nexus_uav._src.core.signals import HostBuffer, Signal
    from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake
    from nexus_uav._src.vehicle.sensors.rtx.stage import RenderStage

    cell_spec = importlib.util.spec_from_file_location("benchmark_cell", ROOT / "scripts" / "ci" / "benchmark_cell.py")
    cell_mod = importlib.util.module_from_spec(cell_spec)
    cell_spec.loader.exec_module(cell_mod)

    cam_sig = Signal("camera", nx.Image)
    cam_sig.buffer = HostBuffer()
    cam_sig.buffer.writes = 17
    imu_sig = Signal("imu", nx.ImuSample, shape=(1,))
    imu_sig.buffer = HostBuffer()
    imu_sig.buffer.writes = 999

    real_stage = RenderStage(vehicle_file=str(tmp_path / "vehicle.usda"), log_dir=tmp_path)
    real_stage._ovrtx = types.SimpleNamespace()
    ovrtx_sim = types.SimpleNamespace(
        artifacts=lambda: {"rrd": "/tmp/a.rrd", **real_stage.artifacts()},
        _orch=types.SimpleNamespace(peers=[real_stage], signals={"cam": cam_sig, "imu": imu_sig}),
    )
    assert cell_mod._render_evidence(ovrtx_sim) == ("ovrtx", 17)

    # An unstarted RenderStage (never loaded ovrtx) reports no render evidence.
    unstarted = RenderStage(vehicle_file=str(tmp_path / "vehicle.usda"), log_dir=tmp_path)
    unstarted_sim = types.SimpleNamespace(
        artifacts=lambda: {"rrd": "/tmp/a.rrd", **unstarted.artifacts()},
        _orch=types.SimpleNamespace(peers=[unstarted], signals={"cam": cam_sig}),
    )
    assert cell_mod._render_evidence(unstarted_sim) == (None, 0)

    # The shipped RenderStageFake shares name='ovrtx' and emits camera frames, but must not count as ovrtx.
    fake_stage = RenderStageFake(vehicle_file=str(tmp_path / "vehicle.usda"))
    fake_sim = types.SimpleNamespace(
        artifacts=lambda: {"rrd": "/tmp/a.rrd"},
        _orch=types.SimpleNamespace(peers=[fake_stage], signals={"cam": cam_sig, "imu": imu_sig}),
    )
    assert cell_mod._render_evidence(fake_sim) == (None, 0)

    physics_sim = types.SimpleNamespace(
        artifacts=lambda: {"rrd": "/tmp/a.rrd"},
        _orch=types.SimpleNamespace(peers=[], signals={"imu": imu_sig}),
    )
    assert cell_mod._render_evidence(physics_sim) == (None, 0)
