"""Openly licensed ``quad`` generic quadrotor authoring script and catalog checks."""

from __future__ import annotations

import importlib.util
import math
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


def _assert_quad_stage(pxr, path: Path, mod=None) -> None:
    """Verify ``path`` uses primitives only and matches the authored quad's physical and sensor declarations."""
    from nexus_uav._src.usd.reader import read_stage
    from nexus_uav._src.vehicle.rotors import rotors

    mod = mod or _load_author_module()
    stage = pxr.Usd.Stage.Open(str(path))
    assert [p.GetPath() for p in stage.Traverse() if p.IsA(pxr.UsdGeom.Mesh)] == []
    assert len(rotors(path)) == 4

    data = read_stage(path)
    by_schema = {schema: attrs for _, schema, attrs in data.declarations}
    assert {
        "NexusImuAPI",
        "NexusMagAPI",
        "NexusBaroAPI",
        "NexusGpsAPI",
        "NexusPx4API_1",
        "NexusPx4SitlAPI",
    } <= set(by_schema)
    sitl = by_schema["NexusPx4SitlAPI"]
    assert sitl["airframe"] == mod.PX4_AIRFRAME
    assert list(sitl["params"]) == list(mod.PX4_PARAMS)

    # Body and rotor mass, inertia, placement, and propulsion constants match author_quad_vehicle.py.
    cache = pxr.UsdGeom.XformCache()
    body_prim = stage.GetPrimAtPath(mod.BODY_PATH)
    body_mass = pxr.UsdPhysics.MassAPI(body_prim)
    assert body_mass.GetMassAttr().Get() == pytest.approx(mod.BODY_MASS)
    np.testing.assert_allclose(body_mass.GetDiagonalInertiaAttr().Get(), mod.BODY_INERTIA, atol=1e-6)
    body_inv = cache.GetLocalToWorldTransform(body_prim).GetInverse()

    decls_by_prim = {}
    for prim_path, schema, attrs in data.declarations:
        decls_by_prim.setdefault(prim_path, {})[schema] = attrs
    for name, channel, pos, _ccw in mod.ROTORS:
        rprim = stage.GetPrimAtPath(f"{mod.BODY_PATH}/{name}")
        rmass = pxr.UsdPhysics.MassAPI(rprim)
        assert rmass.GetMassAttr().Get() == pytest.approx(mod.ROTOR_MASS)
        np.testing.assert_allclose(rmass.GetDiagonalInertiaAttr().Get(), mod.ROTOR_INERTIA, atol=1e-7)
        rxf = cache.GetLocalToWorldTransform(rprim) * body_inv
        np.testing.assert_allclose(rxf.ExtractTranslation(), pos, atol=1e-5)
        rdecls = decls_by_prim[f"{mod.BODY_PATH}/{name}"]
        assert rdecls["NexusEscAPI"]["channel"] == channel
        assert rdecls["NexusEscAPI"]["bus_voltage"] == pytest.approx(mod.ESC_ATTRS["nexus:busVoltage"])
        assert rdecls["NexusMotorAPI"]["kv"] == pytest.approx(mod.MOTOR_ATTRS["nexus:kv"])
        assert rdecls["NexusMotorAPI"]["resistance"] == pytest.approx(mod.MOTOR_ATTRS["nexus:resistance"])
        assert rdecls["NexusPropellerAPI"]["ct"] == pytest.approx(mod.PROPELLER_ATTRS["nexus:ct"])
        assert rdecls["NexusPropellerAPI"]["cd"] == pytest.approx(mod.PROPELLER_ATTRS["nexus:cd"])
    assert by_schema["NexusImuAPI"]["rate"] == pytest.approx(250.0)
    assert by_schema["NexusImuAPI"]["acc_noise"] == pytest.approx(0.02)
    assert by_schema["NexusMagAPI"]["rate"] == pytest.approx(100.0)
    assert by_schema["NexusBaroAPI"]["rate"] == pytest.approx(50.0)
    assert by_schema["NexusGpsAPI"]["rate"] == pytest.approx(30.0)

    # Strut endpoints embed inside both chassis (|y| <= 0.060, |z| <= 0.0225) and skids (|y| in [0.078, 0.092]).
    for side in ("left", "right"):
        for end in ("front", "rear"):
            prim = stage.GetPrimAtPath(f"/quad/Geometry/body_frd/strut_{side}_{end}")
            assert prim.IsValid()
            xf = cache.GetLocalToWorldTransform(prim) * body_inv
            top = xf.Transform(pxr.Gf.Vec3d(0.0, 0.0, -0.5))
            bot = xf.Transform(pxr.Gf.Vec3d(0.0, 0.0, 0.5))
            assert abs(top[1]) < 0.060 and abs(top[2]) < 0.0225
            assert 0.078 <= abs(bot[1]) <= 0.092 and 0.078 <= bot[2] <= 0.092


def test_catalog_lists_open_quad_first() -> None:
    """The bundled catalog lists the openly licensed ``quad`` vehicle first."""
    catalog = Catalog.from_yaml()
    vehicles = list(catalog.vehicles)
    assert vehicles[0] == "quad"
    assert "astro_max_base" in vehicles


def test_author_quad_vehicle_overwrites_existing_usda_and_usdc(tmp_path: Path) -> None:
    """``author_quad_vehicle.author`` replaces existing ``.usda`` and ``.usdc`` files cleanly."""
    pxr = pytest.importorskip("pxr")
    mod = _load_author_module()

    for ext in (".usda", ".usdc"):
        out = tmp_path / f"quad{ext}"
        # Create a stale valid Universal Scene Description (USD) file first, then overwrite it twice.
        stale = pxr.Usd.Stage.CreateNew(str(out))
        pxr.UsdGeom.Mesh.Define(stale, "/StaleMesh")
        stale.GetRootLayer().Save()
        del stale

        first = Path(mod.author(out))
        second = Path(mod.author(out))
        assert first == out and second == out
        _assert_quad_stage(pxr, out)


@pytest.mark.usefixtures("warp_cpu")
def test_hosted_quad_vehicle_matches_spec_preserves_arm_colors_and_flies(tmp_path: Path, monkeypatch) -> None:
    """``Catalog.fetch_vehicle('quad')`` resolves the hosted blob, keeps distinct arm colors, and flies."""
    newton = pytest.importorskip("newton")
    pxr = pytest.importorskip("pxr")
    pytest.importorskip("rerun")
    from rerun.chunk import RrdReader

    import nexus_uav as nx
    from nexus_uav._src.api.sim import Sim
    from nexus_uav._src.build.assembly import build_loop
    from nexus_uav._src.logging import RerunRecordingSink
    from nexus_uav._src.physics.vehicle import VehicleUsd
    from tests.usd import sensor_vehicle as sv
    from tests.vehicle.quad import Commands

    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    hosted = Catalog.from_yaml().fetch_vehicle("quad")
    assert hosted.is_file()
    _assert_quad_stage(pxr, hosted)

    # Rerun recording preserves orange front arms and gray rear arms in separate colored meshes.
    mb = newton.ModelBuilder()
    VehicleUsd({"usd_path": str(hosted)}).build(mb)
    rrd = str(tmp_path / "quad_colors.rrd")
    sink = RerunRecordingSink(mb.finalize(), serve=False, record_to_rrd=rrd)
    dynamic_counts = {entity: len(parents) for entity, parents, _, _ in sink._dynamic}
    sink.close()
    mesh_colors: dict[str, tuple[int, int, int]] = {}
    for chunk in RrdReader(rrd).stream():
        batch = chunk.to_record_batch()
        if chunk.entity_path.startswith("/sim/model/shapes/") and "Mesh3D:vertex_colors" in batch.schema.names:
            for row in batch.column("Mesh3D:vertex_colors").to_pylist():
                if row:
                    packed = int(row[0])
                    mesh_colors[chunk.entity_path] = (
                        (packed >> 24) & 0xFF,
                        (packed >> 16) & 0xFF,
                        (packed >> 8) & 0xFF,
                    )
    # The four equal-size arm boxes split into two orange front arms and two neutral gray rear arms.
    split_pairs = [
        (ent[: -len("/color_1")], ent)
        for ent in mesh_colors
        if ent.endswith("/color_1") and ent[: -len("/color_1")] in mesh_colors
    ]
    arm_pairs = [
        (base, sub)
        for base, sub in split_pairs
        if dynamic_counts.get(base.lstrip("/")) == 2 and dynamic_counts.get(sub.lstrip("/")) == 2
    ]
    assert arm_pairs, (mesh_colors, dynamic_counts)
    assert any(
        any(r > 200 and r > 2 * b for r, _, b in pair) and any(abs(r - b) < 25 for r, _, b in pair)
        for pair in ((mesh_colors[base], mesh_colors[sub]) for base, sub in arm_pairs)
    ), [(base, mesh_colors[base], mesh_colors[sub]) for base, sub in arm_pairs]

    # Single-env Sim climb on the fetched catalog asset.
    cfg = sv.scenario()
    cfg["physics"]["force_cpu"] = True
    loop = build_loop(
        "quad", cfg, VehicleUsd({"usd_path": str(hosted)}), controllers=[Commands((1.0, 1.0, 1.0, 1.0))], max_steps=150
    )
    with wp.ScopedDevice("cpu"), Sim._from_loop(loop) as sim:
        sim.run()
        pos = sim[f"vehicle/body/{sim.base_body}"].history_arrays()["position"]
    assert float(pos[-1, 2] - pos[0, 2]) > 1.0
    assert float(np.max(np.abs(pos[:, :2]))) < 1e-3

    # Batched open-loop rollout on the fetched catalog asset: powered copy climbs past the disarmed copy.
    init = nx.RolloutState(
        position=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]], dtype=np.float32),
        orientation=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        linear_velocity=np.zeros((2, 3), dtype=np.float32),
        angular_velocity=np.zeros((2, 3), dtype=np.float32),
    )
    cmds = np.full((2, 50, 4), np.nan, dtype=np.float32)
    cmds[1, :, :] = 0.9
    roll = nx.rollout_open_loop(hosted, init, cmds, dt=0.004, scene=sv.SCENE, device="cpu")
    assert roll.position.shape == (2, 51, 3)
    assert float(roll.position[1, -1, 2] - roll.position[0, -1, 2]) > 0.1


@pytest.mark.px4_sitl
@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_hosted_quad_flies_closed_loop_with_px4_sitl(tmp_path: Path, monkeypatch) -> None:
    """The hosted catalog ``quad`` arms, climbs, flies a north leg, and yaws under real PX4 Software In The Loop (SITL) with zero warnings."""
    import nexus_uav as nx
    from nexus_uav._src.peers.px4_sitl import checkout
    from nexus_uav.examples.controllers.px4.log_warnings import px4_warnings
    from nexus_uav.px4 import OffboardClient

    tree = checkout.tree(fetch_missing=False)
    airframes = None if tree is None else tree / "ROMFS" / "px4fmu_common" / "init.d-posix" / "airframes"
    if airframes is None or not list(airframes.glob("*_none_iris")):
        pytest.skip("needs docker and a local PX4 tree carrying the none_iris airframe")

    # Point PX4 at the existing tree while isolating its persistent parameter store under tmp_path.
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(tree))
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))

    with nx.Sim("quad", scene="empty", device="cpu", clean=True, run_dir=tmp_path / "run") as sim:
        sim.start(timeout=180.0)
        with OffboardClient.connect(sim, 120.0) as op:
            op.takeoff(3.0)
            sim.wait_until(op.at_target, sim_timeout=120.0)
            assert op.relative_altitude() > 1.5
            anchor_x, anchor_y, _ = sim.read(f"vehicle/body/{sim.base_body}").position
            op.goto((5.0, 0.0, 3.0), yaw=-math.radians(90.0))
            sim.wait_until(op.at_target, sim_timeout=60.0)
            end_x, end_y, end_z = sim.read(f"vehicle/body/{sim.base_body}").position
        px4_log = Path(sim.artifacts()["px4_log"])

    assert px4_log.is_file() and px4_log.read_text().strip()
    assert px4_warnings(px4_log) == []
    assert math.hypot(end_x - (anchor_x + 5.0), end_y - anchor_y) < 1.5
    assert end_z > 2.0
