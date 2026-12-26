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
from tests.peers.px4_sitl.conftest import NEEDS_PX4_TREE
from tests.usd import sensor_vehicle as sv

# PX4's ports are the machine's, so the tests that bind or dial them run on one worker, one at a time.
pytestmark = [pytest.mark.px4_sitl, pytest.mark.xdist_group("px4_ports"), NEEDS_PX4_TREE]


@pytest.fixture(scope="module")
def two_runs(px4_vehicle):
    """Two PX4 runs in a row, each its wall-clock start, its wall-clock end and its artifacts."""
    runs = []
    for _ in range(2):
        began = time.time()
        with nx.Sim(px4_vehicle, scene=sv.SCENE) as sim:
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
    with nx.Sim(px4_vehicle, scene=sv.SCENE, log=True, run_dir=d) as sim:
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
