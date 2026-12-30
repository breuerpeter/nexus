"""The ULog a PX4 Software In The Loop (SITL) run names in its artifacts: the file PX4 wrote for that
run, and not one an earlier run left in the PX4 tree.

The module fixture flies two runs of the fixture vehicle in a row through ``nx.Sim``, which builds and
launches PX4 from the tree on this machine, so the tests need docker and a PX4 tree carrying the airframe
the sim flies; they skip without one.
"""

import time
from pathlib import Path

import pytest

pytest.importorskip("pymavlink")
pytest.importorskip("newton")
pytest.importorskip("pxr")

import nexus_uav as nx
from nexus_uav.px4 import Px4MavlinkController, Px4Sitl
from tests.usd import sensor_vehicle as sv

# PX4's ports are the machine's, so the tests that bind or dial them run on one worker, one at a time.
pytestmark = [pytest.mark.px4_sitl, pytest.mark.xdist_group("px4_ports")]


@pytest.fixture(scope="module")
def two_runs(px4_vehicle):
    """Two PX4 runs in a row, each its wall-clock start, its wall-clock end and its artifacts."""
    runs = []
    for _ in range(2):
        began = time.time()
        with nx.Sim(
            px4_vehicle,
            scene=sv.SCENE,
            components=[Px4MavlinkController()],
            peers=[Px4Sitl(airframe="astro_max")],
        ) as sim:
            sim.start(timeout=120.0)
            sim.sleep(1.0)
        runs.append((began, time.time(), sim.artifacts()))
    return runs


def _written_during(path, began: float, ended: float) -> bool:
    """Whether ``path`` is an existing ``.ulg`` file last written between ``began`` and ``ended``."""
    return path is not None and path.endswith(".ulg") and _exists(path) and began <= Path(path).stat().st_mtime <= ended


def _exists(path) -> bool:
    """Whether ``path`` names an existing file."""
    return path is not None and Path(path).is_file()


def test_a_px4_run_the_sim_starts_names_the_ulog_px4_wrote_for_it(two_runs):
    """A PX4 run the sim starts names the ULog PX4 wrote for it.

    Given a real PX4 run that flies, when it closes, then `sim.artifacts()["ulog"]` is an existing
    `.ulg` file last written during the run.
    """
    began, ended, artifacts = two_runs[0]
    assert _written_during(artifacts.get("ulog"), began, ended), artifacts


def test_a_run_names_its_own_ulog_not_an_earlier_runs(two_runs):
    """A run names its own ULog, not an earlier run's.

    Given two real PX4 runs in a row, when each closes, then each run's `ulog` names an existing file,
    and the two files differ.
    """
    ulogs = [artifacts.get("ulog") for _, _, artifacts in two_runs]
    assert all(_exists(u) for u in ulogs) and ulogs[0] != ulogs[1], ulogs


def test_a_px4_run_with_run_dir_leaves_its_recording_console_and_ulog_there_and_nothing_else(tmp_path, px4_vehicle):
    """A PX4 run with `run_dir` leaves its recording, PX4's console and its ULog in that folder and nothing else,
    and `sim.artifacts()` names each there.

    Given a real PX4 run, when it flies under `Sim(..., log=True, run_dir=d)` and closes, then `d` holds
    `nexus.rrd`, `px4_sitl/console.log` and one `.ulg` at `px4_sitl/<date>/<time>.ulg` and nothing else, and
    `sim.artifacts()` names each in `d`.
    """
    d = tmp_path / "run"
    with nx.Sim(
        px4_vehicle,
        scene=sv.SCENE,
        components=[Px4MavlinkController()],
        peers=[Px4Sitl(airframe="astro_max")],
        log=True,
        run_dir=d,
    ) as sim:
        sim.start(timeout=120.0)
        sim.sleep(1.0)
    artifacts = sim.artifacts()

    files = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
    shape = sorted(
        "px4_sitl/*/*.ulg" if f.startswith("px4_sitl/") and f.endswith(".ulg") and f.count("/") == 2 else f
        for f in files
    )
    named = {key: Path(artifacts.get(key) or "/").is_relative_to(d) for key in ("rrd", "px4_log", "ulog")}
    assert (shape, named) == (
        ["nexus.rrd", "px4_sitl/*/*.ulg", "px4_sitl/console.log"],
        {"rrd": True, "px4_log": True, "ulog": True},
    )


def test_a_real_px4_flight_recording_carries_the_px4_layout_and_comparison_series(tmp_path, rrd_layout):
    """A real PX4 flight recording holds the PX4 tab, 3D estimate, world-frame position, setpoint, and mode."""
    pytest.importorskip("rerun")
    pytest.importorskip("ulog_rrd")
    import numpy as np
    from rerun.chunk import RrdReader

    from nexus_uav._src.peers.px4_sitl.runner import (
        ESTIMATE_POSITION_ENTITY,
        FLIGHT_MODE_ENTITY,
        SETPOINT_POSITION_ENTITY,
    )
    from nexus_uav.px4 import OffboardClient

    with nx.Sim(
        "astro_max_base", scene="empty", preset="sitl", device="cpu", log=True, run_dir=tmp_path / "flight"
    ) as sim:
        sim.start(timeout=120.0)
        with OffboardClient.connect(sim, 60.0) as op:
            op.takeoff(2.0)
            sim.wait_until(op.at_target, sim_timeout=60.0)
        body = sim.base_body
    rrd = sim.artifacts()["rrd"]
    assert rrd is not None

    layout = rrd_layout(rrd)
    assert layout.shows("Scene", "/sim/model/shapes/shape_1") and layout.shows("Scene", "/px4_sitl/logs/vehicle")
    assert layout.view("Position (Truth vs. PX4)")["contents"] == [
        f"+ /sim/vehicle/body/{body}/position",
        f"+ /{ESTIMATE_POSITION_ENTITY}",
        f"+ /{SETPOINT_POSITION_ENTITY}",
    ]
    assert layout.view("Flight Mode")["origin"] == f"/{FLIGHT_MODE_ENTITY}"
    assert set(layout.origins("ULog")) == {"/px4_sitl/logs/vehicle", "/px4_sitl/logs", "/px4_sitl/logs/log"}

    scalars: dict[str, list[list[float]]] = {}
    has_px4_vehicle = False
    for chunk in RrdReader(rrd).stream():
        batch = chunk.to_record_batch()
        if chunk.entity_path == "/px4_sitl/logs/vehicle" and "Transform3D:translation" in batch.schema.names:
            has_px4_vehicle = True
        if not chunk.is_static and "Scalars:scalars" in batch.schema.names:
            scalars.setdefault(chunk.entity_path, []).extend(batch.column("Scalars:scalars").to_pylist())

    est = np.asarray(scalars.get(f"/{ESTIMATE_POSITION_ENTITY}", []), dtype=np.float64)
    sp = np.asarray(scalars.get(f"/{SETPOINT_POSITION_ENTITY}", []), dtype=np.float64)
    mode = scalars.get(f"/{FLIGHT_MODE_ENTITY}", [])
    assert has_px4_vehicle and est.size > 0 and float(np.nanmax(est[:, 2])) > 0.8
    assert sp.size > 0 and bool(np.isfinite(sp).any()) and len(mode) > 0
