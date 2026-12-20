"""Openly licensed ``quad`` generic quadrotor authoring script and catalog checks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from nexus_uav import Catalog

REPO = Path(__file__).resolve().parents[2]


def _load_author_module():
    path = REPO / "scripts" / "assets" / "author_quad_vehicle.py"
    spec = importlib.util.spec_from_file_location("author_quad_vehicle", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_catalog_lists_open_quad_first() -> None:
    """The bundled catalog lists the openly licensed ``quad`` vehicle first."""
    catalog = Catalog.from_yaml()
    vehicles = list(catalog.vehicles)
    assert vehicles[0] == "quad"
    assert "astro_max_base" in vehicles


@pytest.mark.usefixtures("warp_cpu")
def test_author_quad_vehicle_uses_primitives_only_and_flies(tmp_path: Path) -> None:
    """``author_quad_vehicle.author`` produces a primitive-only quad that settles and climbs cleanly."""
    pytest.importorskip("newton")
    pxr = pytest.importorskip("pxr")
    from nexus_uav._src.api.sim import Sim
    from nexus_uav._src.build.assembly import build_loop
    from nexus_uav._src.physics.vehicle import VehicleUsd
    from nexus_uav._src.usd.reader import read_stage
    from nexus_uav._src.vehicle.rotors import rotors
    from tests.usd.sensor_vehicle import scenario
    from tests.vehicle.quad import Commands

    mod = _load_author_module()
    out = Path(mod.author(tmp_path / "quad.usdz"))
    assert out.is_file()

    # Pure primitives: zero authored Mesh prims.
    stage = pxr.Usd.Stage.Open(str(out))
    meshes = [p.GetPath() for p in stage.Traverse() if p.IsA(pxr.UsdGeom.Mesh)]
    assert meshes == []

    # Declares 4 rotors, all 4 analytic sensors, PX4 controller, and PX4 Software In The Loop (SITL) peer.
    assert len(rotors(out)) == 4
    data = read_stage(out)
    schemas = {schema for _, schema, _ in data.declarations}
    assert {
        "NexusImuAPI",
        "NexusMagAPI",
        "NexusBaroAPI",
        "NexusGpsAPI",
        "NexusPx4API_1",
        "NexusPx4SitlAPI",
    } <= schemas

    cfg = scenario()
    cfg["physics"]["force_cpu"] = True
    loop = build_loop(
        "quad", cfg, VehicleUsd({"usd_path": str(out)}), controllers=[Commands((1.0, 1.0, 1.0, 1.0))], max_steps=150
    )
    with wp.ScopedDevice("cpu"), Sim._from_loop(loop) as sim:
        sim.run()
        pos = sim[f"vehicle/body/{sim.base_body}"].history_arrays()["position"]
    assert float(pos[-1, 2] - pos[0, 2]) > 1.0
    assert float(np.max(np.abs(pos[:, :2]))) < 1e-3

    # Batched open-loop rollout on the authored quad: powered copy climbs past the disarmed copy.
    import nexus_uav as nx
    from tests.usd import sensor_vehicle as sv

    init = nx.RolloutState(
        position=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]], dtype=np.float32),
        orientation=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        linear_velocity=np.zeros((2, 3), dtype=np.float32),
        angular_velocity=np.zeros((2, 3), dtype=np.float32),
    )
    cmds = np.full((2, 50, 4), np.nan, dtype=np.float32)
    cmds[1, :, :] = 0.9
    roll = nx.rollout_open_loop(out, init, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    assert roll.position.shape == (2, 51, 3)
    assert float(roll.position[1, -1, 2] - roll.position[0, -1, 2]) > 0.1
