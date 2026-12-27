"""End-to-end PX4 Software In The Loop (SITL) Manual-mode airframe drag verification (#372).

Flies the catalog ``astro_max_base`` under real PX4 SITL in Manual mode: accelerates forward with
3 s of pitch stick ``+0.35``, centres the sticks, and verifies that the airframe levels within 1°
of pitch and slows below 0.5 m/s within 15 s instead of coasting.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("pymavlink")
pytest.importorskip("newton")
pytest.importorskip("pxr")

import nexus_uav as nx
from nexus_uav.px4 import OffboardClient

pytestmark = [pytest.mark.px4_sitl, pytest.mark.xdist_group("px4_ports"), pytest.mark.usefixtures("warp_cpu")]


def _step_for(sim: nx.Sim, seconds: float) -> None:
    """Step ``sim`` forward by ``seconds`` of sim time."""
    until = sim.time + seconds
    sim.wait_until(lambda: sim.time >= until, sim_timeout=seconds + 1.0)


def _pitch_deg(q_xyzw: np.ndarray) -> float:
    """Pitch angle in degrees of a Forward Right Down (FRD) body in world axes."""
    x, y, z, w = (float(v) for v in q_xyzw)
    return math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (x * z - w * y)))))


def test_astro_max_base_slows_in_level_manual_flight_instead_of_coasting(tmp_path, monkeypatch, px4_tree) -> None:
    """``astro_max_base`` levels within 1 deg and slows below 0.5 m/s within 15 s after centring sticks in Manual."""
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(px4_tree))
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))

    with nx.Sim("astro_max_base", scene="empty", device="cpu", clean=True, run_dir=tmp_path / "run") as sim:
        sim.start(timeout=120.0)
        body_key = f"vehicle/body/{sim.base_body}"

        def _speed_and_pitch() -> tuple[float, float]:
            body = sim.read(body_key)
            return float(np.hypot(body.linear_velocity[0], body.linear_velocity[1])), _pitch_deg(body.orientation)

        with OffboardClient.connect(sim, 60.0) as op:
            op.takeoff(5.0)
            sim.wait_until(op.at_target, sim_timeout=60.0)

            op.set_mode("Manual")
            op.set_rc(roll=0.0, pitch=0.0, throttle=0.5, yaw=0.0)
            _step_for(sim, 1.0)

            op.set_rc(roll=0.0, pitch=0.35, throttle=0.55, yaw=0.0)
            _step_for(sim, 3.0)
            peak_speed, _ = _speed_and_pitch()
            assert peak_speed > 3.0, f"expected >3.0 m/s after 3 s pitch +0.35, got {peak_speed:.3f} m/s"

            op.set_rc(roll=0.0, pitch=0.0, throttle=0.5, yaw=0.0)
            _step_for(sim, 1.0)
            _, settled_pitch = _speed_and_pitch()
            assert abs(settled_pitch) < 1.0, f"expected level within 1 deg after centring, got {settled_pitch:.2f} deg"

            t_center = sim.time - 1.0
            sim.wait_until(lambda: _speed_and_pitch()[0] < 0.5, sim_timeout=15.0)
            final_speed, final_pitch = _speed_and_pitch()
            decel_time = sim.time - t_center
            assert final_speed < 0.5
            assert abs(final_pitch) < 1.0
            assert decel_time <= 15.0
