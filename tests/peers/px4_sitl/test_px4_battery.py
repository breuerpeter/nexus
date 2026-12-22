"""End-to-end PX4 Software In The Loop (SITL) battery telemetry and hover voltage-sag verification (#387).

Flies a battery-equipped fixture quad under real PX4 SITL and verifies:
- ``Px4Sitl`` disables PX4's synthetic ``battery_simulator`` so only the simulated pack publishes uORB ``battery_status``.
- PX4's own MAVLink telemetry (``BATTERY_STATUS`` / ``SYS_STATUS`` from ``MAV_COMP_ID_AUTOPILOT1``) and flight ULog
  report the simulated battery's sagged bus voltage, pack current, and draining charge.
- Hovering on a discharging pack causes PX4 to hold height by raising rotor throttle command as bus voltage drops.
- Draining below ``BAT_LOW_THR`` triggers PX4's own low-battery warning.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pymavlink")
pytest.importorskip("newton")
pytest.importorskip("pxr")

from pyulog import ULog

import nexus_uav as nx
from nexus_uav._src.peers.px4_sitl import checkout
from nexus_uav.px4 import OffboardClient
from tests.usd import sensor_vehicle as sv

_TREE = checkout.tree(fetch_missing=False)
pytestmark = [
    pytest.mark.px4_sitl,
    pytest.mark.xdist_group("px4_ports"),
    pytest.mark.skipif(
        _TREE is None
        or not list((_TREE / "ROMFS" / "px4fmu_common" / "init.d-posix" / "airframes").glob("*_none_astro_max")),
        reason="needs docker and a PX4 tree on this machine, the pinned checkout or commit, carrying the none_astro_max airframe",
    ),
]


def _step_for(sim: nx.Sim, seconds: float) -> None:
    """Step ``sim`` forward by ``seconds`` of sim time."""
    until = sim.time + seconds
    sim.wait_until(lambda: sim.time >= until, sim_timeout=seconds + 1.0)


@pytest.fixture(scope="module")
def battery_hover_flight(tmp_path_factory) -> SimpleNamespace:
    """Fly one hover flight on a small-capacity 6S pack under real PX4 SITL and capture sim + PX4 telemetry."""
    assert _TREE is not None
    mp = pytest.MonkeyPatch()
    mp.setenv("NEXUS_PX4_SITL_REF", str(_TREE))
    mp.setenv("NEXUS_CACHE_DIR", str(tmp_path_factory.mktemp("px4_battery_cache")))
    try:
        sensors = (
            sv.prim("Imu", "NexusImuAPI")
            + sv.prim("Mag", "NexusMagAPI", "float nexus:rate = 100")
            + sv.prim("Baro", "NexusBaroAPI", "float nexus:rate = 50")
            + sv.prim("Gps", "NexusGpsAPI", "float nexus:rate = 30")
        )
        # 0.55 Ah 6S pack with R_int = 0.02 Ohm and initialCharge = 0.85 (open-circuit voltage = 25.25 V -> distinct from
        # stock 4S 16.8 V battery_simulator). At ~65 A hover, drains ~3.3%/s: stays over BAT_LOW_THR (15%) across a 7 s
        # hover window while sagging >1 V, then crosses BAT_LOW_THR in the tail to fire PX4's low-battery warning.
        battery = sv.prim(
            "Battery",
            "NexusBatteryAPI",
            "float nexus:capacity = 0.55\n"
            "float nexus:internalResistance = 0.02\n"
            "float2[] nexus:ocvCurve = [(0.0, 21.0), (1.0, 26.0)]\n"
            "float nexus:initialCharge = 0.85\n"
            "float nexus:minVoltage = 0.0\n",
            kind="Scope",
        )
        veh = sv.vehicle(tmp_path_factory.mktemp("px4_battery"), sensors, root=battery, px4=True)

        with nx.Sim(veh, scene=sv.SCENE, clean=True) as sim:
            sim.start(timeout=120.0)
            with OffboardClient.connect(sim, 30.0) as op:
                sim.wait_until(
                    lambda: (
                        op.battery_voltage() is not None
                        and op.battery_remaining() is not None
                        and op.battery_current() is not None
                    ),
                    sim_timeout=30.0,
                )
                disarmed_op = (op.battery_voltage(), op.battery_current(), op.battery_remaining())
                disarmed_sim = (
                    float(sim.read("vehicle/commands/battery/bus_voltage")),
                    float(sim.read("vehicle/commands/battery/pack_current")),
                    float(sim.read("vehicle/commands/battery/state_of_charge")),
                )

                op.takeoff(3.0)
                sim.wait_until(op.at_target, sim_timeout=60.0)
                _step_for(sim, 1.5)  # settle into steady Hold hover

                t_hover_start = sim.time
                hover_start_op = (op.battery_voltage(), op.battery_current(), op.battery_remaining())
                _step_for(sim, 7.0)
                t_hover_end = sim.time
                hover_end_op = (op.battery_voltage(), op.battery_current(), op.battery_remaining())

                # Keep hovering briefly until remaining charge crosses PX4's default BAT_LOW_THR (15%) to verify warning.
                sim.wait_until(
                    lambda: float(sim.read("vehicle/commands/battery/state_of_charge")) < 0.12,
                    sim_timeout=25.0,
                )
                _step_for(sim, 1.0)

            v_hist = sim["vehicle/commands/battery/bus_voltage"].history()
            i_hist = sim["vehicle/commands/battery/pack_current"].history()
            s_hist = sim["vehicle/commands/battery/state_of_charge"].history()
            ctrl_hist = sim["vehicle/controllers/controller/controls"].history()
            body_hist = sim["vehicle/body/body"].history()
            artifacts = sim.artifacts()
    finally:
        mp.undo()

    return SimpleNamespace(
        disarmed_op=disarmed_op,
        disarmed_sim=disarmed_sim,
        hover_start_op=hover_start_op,
        hover_end_op=hover_end_op,
        t_hover_start=t_hover_start,
        t_hover_end=t_hover_end,
        v_hist=v_hist,
        i_hist=i_hist,
        s_hist=s_hist,
        ctrl_hist=ctrl_hist,
        body_hist=body_hist,
        artifacts=artifacts,
    )


def test_px4_telemetry_and_ulog_report_simulated_battery_without_battery_simulator(battery_hover_flight):
    """PX4 telemetry and ULog report the simulated pack's voltage, current, and remaining charge with ``battery_simulator`` off."""
    f = battery_hover_flight
    # Disarmed: PX4 reports the simulated 6S open-circuit voltage (25.25 V) and 85% charge, not battery_simulator's 4S 100%.
    assert f.disarmed_op[0] == pytest.approx(f.disarmed_sim[0], abs=0.2)
    assert f.disarmed_op[0] == pytest.approx(25.25, abs=0.2)
    assert f.disarmed_op[1] == pytest.approx(0.0, abs=0.5)
    assert f.disarmed_op[2] == pytest.approx(0.85, abs=0.02)

    # Hovering: PX4 reports resistive voltage sag, high pack current, and draining remaining charge.
    assert f.hover_start_op[0] < f.disarmed_op[0] - 0.8
    assert f.hover_end_op[0] < f.hover_start_op[0] - 0.8
    assert f.hover_start_op[1] > 30.0 and f.hover_end_op[1] > 30.0
    assert f.hover_end_op[2] < f.hover_start_op[2] - 0.15

    # ULog holds exactly one battery_status instance (battery_simulator never started) tracking the real pack and low warning.
    ulog = ULog(f.artifacts["ulog"])
    bat_topics = [d for d in ulog.data_list if d.name == "battery_status"]
    assert len(bat_topics) == 1
    data = bat_topics[0].data
    assert float(np.max(data["voltage_v"])) == pytest.approx(25.25, abs=0.25)
    assert float(np.min(data["voltage_v"])) < float(np.max(data["voltage_v"])) - 2.0
    assert float(np.max(data["current_a"])) > 30.0
    assert float(np.min(data["remaining"])) < 0.15
    assert int(np.max(data["warning"])) >= 1  # battery_status_s::WARNING_LOW

    log = Path(f.artifacts["px4_log"]).read_text(errors="ignore")
    assert "Low battery" in log


def test_px4_raises_hover_throttle_to_hold_altitude_as_battery_voltage_sags(battery_hover_flight):
    """During steady hover on a discharging pack, PX4 holds altitude while raising mean rotor command as bus voltage drops."""
    f = battery_hover_flight
    t = f.v_hist["t"]
    early = (t >= f.t_hover_start) & (t <= f.t_hover_start + 1.5)
    late = (t >= f.t_hover_end - 1.5) & (t <= f.t_hover_end)

    v_early = float(np.mean(f.v_hist["bus_voltage"][early]))
    v_late = float(np.mean(f.v_hist["bus_voltage"][late]))
    soc_early = float(np.mean(f.s_hist["state_of_charge"][early]))
    soc_late = float(np.mean(f.s_hist["state_of_charge"][late]))
    u_early = float(np.mean(f.ctrl_hist["controls"][early, :4]))
    u_late = float(np.mean(f.ctrl_hist["controls"][late, :4]))
    z_early = float(np.mean(f.body_hist["position"][early, 2]))
    z_late = float(np.mean(f.body_hist["position"][late, 2]))

    assert v_late < v_early - 0.8
    assert soc_late < soc_early - 0.15
    assert abs(z_early - 3.0) < 0.8 and abs(z_late - 3.0) < 0.8
    assert u_late > u_early + 0.02
