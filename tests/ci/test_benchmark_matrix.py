"""The real-time factor benchmark matrix, scripts/ci/benchmark_matrix.py: the cells it plans to fly, read from its
`--list` output as the GPU workflow reads them.
"""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location("benchmark_matrix", ROOT / "scripts" / "ci" / "benchmark_matrix.py")
benchmark_matrix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark_matrix)


def _rtx_scenes() -> list[str]:
    # A token so the plan keeps the cesium cell instead of skipping it.
    env = {**os.environ, "CESIUM_ION_TOKEN": "test"}
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ci" / "benchmark_matrix.py"), "--list", "--only", "rtx"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [c["scene"] for c in json.loads(out)["cells"]]


def test_the_rtx_row_flies_a_static_geometry_scene_as_its_middle_column():
    """The isaacsim matrix's RTX row flies the scene as its middle column: `empty`, then
    `powerline`, then `cesium`.
    """
    assert _rtx_scenes() == ["empty", "powerline", "cesium"]


class _Container:
    def __init__(self):
        self.removed = False

    def remove(self, force):
        self.removed = force


def test_the_sweep_before_a_cell_removes_the_containers_that_carry_the_kit_label(monkeypatch):
    """The sweep an RTX cell runs first imports what it needs when called, so only a call shows a name that
    moved: it asks the daemon for the containers labeled as the Kit peer and removes each one.
    """
    import nexus_uav._src.peers.containers as containers

    left, asked = _Container(), []

    class _Daemon:
        class containers:
            @staticmethod
            def list(**query):
                asked.append(query)
                return [left]

    monkeypatch.setattr(containers, "client", _Daemon)
    benchmark_matrix._kill_kit()
    assert asked == [{"all": True, "filters": {"label": "nexus.peer=kit"}}]
    assert left.removed is True
