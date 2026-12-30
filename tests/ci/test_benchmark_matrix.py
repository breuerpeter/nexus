"""The real-time factor benchmark matrix, scripts/ci/benchmark_matrix.py: the cells it plans to fly,
read from its `--list` output as the GPU workflow reads them, and its merge behavior.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location("benchmark_matrix", ROOT / "scripts" / "ci" / "benchmark_matrix.py")
benchmark_matrix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark_matrix)


def _rtx_cells() -> list[dict]:
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ci" / "benchmark_matrix.py"), "--list", "--only", "rtx"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)["cells"]


def test_the_rtx_row_flies_empty_and_powerline_through_ovrtx():
    """The RTX table flies `empty` and `powerline` through in-process ovrtx, with no retired globe cell."""
    cells = _rtx_cells()
    assert [c["scene"] for c in cells] == ["empty", "powerline"]
    assert all(c["renderer"] == "ovrtx" for c in cells)


def test_run_cell_passes_rtx_extra_and_fails_on_nonzero_exit(monkeypatch, tmp_path):
    """`_run_cell` enables the `rtx` extra for RTX cells and marks a non-zero exit failed even if stats exist."""
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(cmd)
        stats_path = pathlib.Path(cmd[cmd.index("--stats-json") + 1])
        stats_path.write_text(json.dumps({"mission_ok": True, "rtf": 1.2, "renderer": "ovrtx", "rendered_frames": 100}))
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(benchmark_matrix.subprocess, "run", fake_run)
    cell = {"renders": True, "renderer": "ovrtx", "device": "cuda", "vehicle": "astro_max_fpv", "scene": "empty"}
    result = benchmark_matrix._run_cell(cell, tmp_path, 10.0, 60.0)

    assert "--extra" in seen_cmds[0] and "rtx" in seen_cmds[0]
    assert result["mission_ok"] is False
    assert "exited with code 1" in result["error"]


def test_finish_drops_legacy_rtx_cells_and_refuses_failed_runs(monkeypatch, tmp_path):
    """`_finish` drops legacy or untagged RTX rows from the committed matrix and never overwrites on failure."""
    committed = tmp_path / "committed.json"
    committed.write_text(
        json.dumps(
            {
                "cells": [
                    {"renders": False, "device": "cpu", "vehicle": "astro_max_base", "scene": "empty", "rtf": 1.5},
                    {
                        "renders": True,
                        "device": "cuda",
                        "vehicle": "astro_max_fpv",
                        "scene": "empty",
                        "rtf": 0.6,
                        "kit": {"wall_s": 50.0},
                    },
                ]
            }
        )
    )
    monkeypatch.setattr(benchmark_matrix, "COMMITTED", committed)
    out = tmp_path / "out.json"
    work = tmp_path / "work"
    work.mkdir()
    box = {"gpu": "NVIDIA A10G", "mission": "20,0,5", "alt_m": 5.0}

    # Missing ovrtx evidence fails without writing `out`.
    bad_rtx = {
        "renders": True,
        "device": "cuda",
        "vehicle": "astro_max_fpv",
        "scene": "powerline",
        "mission_ok": True,
        "rtf": 1.3,
        "renderer": None,
        "rendered_frames": 0,
    }
    assert benchmark_matrix._finish([bad_rtx], [], box, out, work) == 1
    assert not out.exists()

    # Valid ovrtx result merges with committed physics row and drops the legacy row.
    good_rtx = {**bad_rtx, "renderer": "ovrtx", "rendered_frames": 120}
    assert benchmark_matrix._finish([good_rtx], [], box, out, work) == 0
    written = json.loads(out.read_text())["cells"]
    assert [(c["scene"], c.get("renderer")) for c in written] == [("powerline", "ovrtx"), ("empty", None)]
    assert all("kit" not in c for c in written)


def test_merge_fails_when_a_planned_cell_is_missing(tmp_path):
    """`--merge --plan` refuses to write when any planned cell result is missing from `--work`."""
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "out.json"
    plan = json.dumps({"cells": [{"tag": "astro_max_base-empty-cpu"}], "skipped": []})
    (work / "astro_max_base-empty-cuda.cell.json").write_text(
        json.dumps(
            {
                "gpu": "NVIDIA A10G",
                "mission": "20,0,5",
                "alt_m": 5.0,
                "result": {
                    "renders": False,
                    "device": "cuda",
                    "vehicle": "astro_max_base",
                    "scene": "empty",
                    "mission_ok": True,
                    "rtf": 2.0,
                },
            }
        )
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ci" / "benchmark_matrix.py"),
            "--merge",
            "--plan",
            plan,
            "--work",
            str(work),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "missing cell results" in proc.stdout
    assert not out.exists()


def test_device_fallback_is_rejected_in_cell_and_merge(monkeypatch, tmp_path):
    """A CUDA cell that silently falls back to CPU fails both `_run_cell` and `--merge`."""

    def fake_run(cmd, **kwargs):
        stats_path = pathlib.Path(cmd[cmd.index("--stats-json") + 1])
        stats_path.write_text(
            json.dumps({"vehicle": "astro_max_base", "scene": "empty", "device": "cpu", "mission_ok": True, "rtf": 1.5})
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(benchmark_matrix.subprocess, "run", fake_run)
    cuda_cell = {"renders": False, "device": "cuda", "vehicle": "astro_max_base", "scene": "empty"}
    result = benchmark_matrix._run_cell(cuda_cell, tmp_path, 10.0, 60.0)
    monkeypatch.undo()
    assert result["mission_ok"] is False
    assert "instead of requested" in result["error"]

    # Even if an artifact on disk carries mismatched axes under a CUDA tag, --merge refuses it.
    work = tmp_path / "work"
    work.mkdir()
    out = tmp_path / "out.json"
    plan = json.dumps({"cells": [{"tag": "astro_max_base-empty-cuda"}], "skipped": []})
    (work / "astro_max_base-empty-cuda.cell.json").write_text(
        json.dumps(
            {
                "gpu": "NVIDIA A10G",
                "mission": "20,0,5",
                "alt_m": 5.0,
                "result": {
                    "renders": False,
                    "vehicle": "astro_max_base",
                    "scene": "empty",
                    "device": "cpu",
                    "mission_ok": True,
                    "rtf": 1.5,
                },
            }
        )
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "ci" / "benchmark_matrix.py"),
            "--merge",
            "--plan",
            plan,
            "--work",
            str(work),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "FAILED cells" in proc.stdout
    assert not out.exists()


def test_benchmark_cell_inspection_mission_accepts_omitted_layer_and_rejects_explicit_layer(monkeypatch, tmp_path):
    """``benchmark_cell.py --mission inspection`` succeeds with no ``--layer`` and rejects an explicit ``--layer``."""
    import pytest

    cell_spec = importlib.util.spec_from_file_location("benchmark_cell", ROOT / "scripts" / "ci" / "benchmark_cell.py")
    benchmark_cell = importlib.util.module_from_spec(cell_spec)
    cell_spec.loader.exec_module(benchmark_cell)

    seen: dict = {}

    class _FakeSim:
        def __init__(self, args):
            seen["layer"] = args.layer
            self._orch = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self, timeout=None):
            pass

        def artifacts(self):
            return {}

        def results(self):
            return {"rtf": 1.0, "full_rtf": 1.0, "control_steps": 10}

    from nexus_uav._src.config import resolve

    real_from_args = benchmark_cell.nx.Sim.from_args

    def _capture_from_args(cls, args, **kw):
        real_sim = real_from_args(args, **kw)
        seen["resolved"] = resolve(real_sim._launch, fetch=False)
        return _FakeSim(args)

    monkeypatch.setattr(benchmark_cell.nx.Sim, "from_args", classmethod(_capture_from_args))
    monkeypatch.setattr(benchmark_cell, "_fly_inspection", lambda sim: True)
    monkeypatch.setattr(benchmark_cell.nx, "save_run_artifacts", lambda sim, args, stats: seen.update(stats=stats))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_cell.py",
            "--vehicle",
            "astro_max_base",
            "--scene",
            "empty",
            "--preset",
            "sitl",
            "--mission",
            "inspection",
        ],
    )

    assert benchmark_cell.main() == 0
    assert isinstance(seen["layer"], str) and seen["layer"].endswith(".usda")
    assert seen["stats"]["mission_ok"] is True
    assert seen["resolved"].tested_config.preset == "sitl"
    assert seen["resolved"].preset_spec is not None
    assert [c.name for c in seen["resolved"].preset_spec.controllers] == ["px4"]
    assert "px4_sitl" in seen["resolved"].preset_spec.peers

    # Verify benchmark_matrix._run_cell passes --preset sitl to benchmark_cell.py.
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd, **_kw):
        captured_cmds.append(list(cmd))
        return types.SimpleNamespace(returncode=1)

    monkeypatch.setattr(benchmark_matrix.subprocess, "run", _fake_run)
    benchmark_matrix._run_cell(
        {"renders": False, "device": "cpu", "vehicle": "astro_max_base", "scene": "empty"},
        tmp_path,
        10.0,
        30.0,
    )
    assert captured_cmds and "--preset" in captured_cmds[0]
    preset_idx = captured_cmds[0].index("--preset")
    assert captured_cmds[0][preset_idx + 1] == "sitl"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_cell.py",
            "--vehicle",
            "astro_max_base",
            "--scene",
            "empty",
            "--mission",
            "inspection",
            "--layer",
            str(tmp_path / "extra.usda"),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        benchmark_cell.main()
    assert exc.value.code == 2
