"""Custom recording sinks, loop frame forwarding, and headless runs without importing Rerun."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("newton")
pytest.importorskip("pxr")

import nexus_uav as nx
from nexus_uav import RecordingSink, Registry, Sim
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake

pytestmark = [pytest.mark.usefixtures("warp_cpu", "no_docker"), pytest.mark.xdist_group("px4_ports")]
ROOT = Path(__file__).resolve().parents[2]


class _MemorySink:
    """Minimal recording sink implementing only the five protocol methods, without Rerun."""

    def __init__(self) -> None:
        self.started, self.stopped, self.settings, self.stop_stats = False, False, None, None
        self.sensors, self.blocks, self.frames = [], [], []

    def on_start(self, *, settings=None, sensors=()) -> None:
        self.started, self.settings, self.sensors = True, settings, [dict(s) for s in sensors]

    def write_block(self, histories, start: int, stop: int | None = None) -> None:
        self.blocks.append((start, stop, sorted(histories)))

    def log_frame(self, path: str, frame, *, metadata=None) -> None:
        self.frames.append((path, frame, dict(metadata) if metadata is not None else None))

    def on_stop(self, *, stats=None, sim_time: float | None = None) -> None:
        self.stopped, self.stop_stats = True, dict(stats) if stats is not None else None

    def artifacts(self) -> dict:
        return {"custom_log": "memory://recording"}


def test_custom_recording_sink_receives_lifecycle_blocks_frames_and_artifacts(tmp_path):
    """A custom sink receives run settings, sensor setup, camera frames, history blocks, and stop stats."""
    sink = _MemorySink()
    assert isinstance(sink, RecordingSink)
    reg = Registry({"NexusPx4SitlAPI": Px4Fake, "ovrtx": RenderStageFake})
    with Sim(
        "astro_max_fpv", scene="empty", device="cpu", sink=sink, registry=reg, run_dir=tmp_path / "r", max_steps=15
    ) as sim:
        sim.run()
        arts = sim.artifacts()

    assert sink.started and sink.stopped and sink.settings and sink.settings["scene"] == "empty"
    assert any(s.get("name") == "fpvcam" and s.get("kind") == "cameras" for s in sink.sensors)
    assert sink.blocks and any("vehicle/body/body_frd" in keys for _, _, keys in sink.blocks)
    first_path, first_frame, first_meta = sink.frames[0]
    assert first_path == "vehicle/sensors/fpvcam/camera" and isinstance(first_frame, nx.Image)
    assert first_meta and first_meta.get("source") == "RtxCameraSensor"
    assert sink.stop_stats and sink.stop_stats["control_steps"] == 15
    assert arts["custom_log"] == "memory://recording" and arts["rrd"] is None


def test_sim_rejects_custom_sink_combined_with_log_or_view():
    """Passing a custom sink together with ``log=True`` or ``view=True`` raises ``ValueError``."""
    sink = _MemorySink()
    with pytest.raises(ValueError, match="sink"):
        Sim("astro_max_base", scene="empty", log=True, sink=sink)
    with pytest.raises(ValueError, match="sink"):
        Sim("astro_max_base", scene="empty", view=True, sink=sink)


def test_rerun_recording_sink_satisfies_protocol(tmp_path):
    """The Rerun recording sink satisfies the public ``RecordingSink`` protocol."""
    pytest.importorskip("rerun")
    from nexus_uav import RerunRecordingSink

    sink = RerunRecordingSink(model=None, serve=False, record_to_rrd=str(tmp_path / "proto.rrd"))
    try:
        assert isinstance(sink, RecordingSink)
    finally:
        sink.on_stop()


_ZERO_RERUN = """
import json, sys
from nexus_uav import Registry, Sim
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake
mode, run_dir = sys.argv[1], sys.argv[2]
class _Noop:
    started = False; frames = 0; blocks = 0
    def on_start(self, *, settings=None, sensors=()): self.started = True
    def write_block(self, histories, start, stop=None): self.blocks += 1
    def log_frame(self, path, frame, *, metadata=None): self.frames += 1
    def on_stop(self, *, stats=None, sim_time=None): pass
    def artifacts(self): return {}
sink = _Noop() if mode == "custom" else None
reg = Registry({"NexusPx4SitlAPI": Px4Fake, "ovrtx": RenderStageFake})
with Sim("astro_max_fpv", scene="empty", device="cpu", log=False, sink=sink, registry=reg, run_dir=run_dir, max_steps=12) as sim:
    sim.run()
mods = sorted(m for m in sys.modules if m == "rerun" or m.startswith("rerun."))
print("RESULT:" + json.dumps({"mods": mods, "ok": (not sink) or (sink.started and sink.blocks > 0 and sink.frames > 0)}))
"""


@pytest.mark.parametrize("mode", ["none", "custom"])
def test_sim_without_rerun_logging_never_imports_rerun(tmp_path, mode):
    """Headless runs with ``sink=None`` or a custom sink never import Rerun."""
    proc = subprocess.run(
        [sys.executable, "-c", _ZERO_RERUN, mode, str(tmp_path / f"run_{mode}")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(next(r for r in proc.stdout.splitlines() if r.startswith("RESULT:"))[7:])
    assert payload == {"mods": [], "ok": True}
