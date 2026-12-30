"""Tests for procedural thin-branch forest, sloped/soft terrain, and 3DGS splat scene authors."""

from __future__ import annotations

import importlib
import importlib.util
import math
from pathlib import Path

import newton
import numpy as np
import pytest
import warp as wp
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils, UsdVol

from nexus_uav._src.physics import NewtonPhysics, VehicleUsd
from nexus_uav._src.scene.ingest import add_scene
from nexus_uav._src.vehicle.sensors.warp_lidar import WarpLidarSensor

ASSETS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "assets"
_DROP_BOX_USDA = (
    '#usda 1.0\n(upAxis = "Z"\nmetersPerUnit = 1\ndefaultPrim = "veh")\n'
    'def Xform "veh" {\n  def Cube "body" (prepend apiSchemas = ['
    '"PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]) {\n'
    "    double size = 0.2\n    float physics:mass = 2\n  }\n}\n"
)


@pytest.fixture(autouse=True)
def _assets_scripts_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ASSETS_DIR))


def _quat_z_axis(q: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = (float(c) for c in q)
    return np.array([2.0 * (qx * qz + qw * qy), 2.0 * (qy * qz - qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)])


def _min_surface_dist(points: np.ndarray, capsules: list[tuple[str, np.ndarray, np.ndarray, float]]) -> np.ndarray:
    best = np.full(len(points), np.inf)
    for _, a, b, r in capsules:
        ab = b - a
        denom = float(np.dot(ab, ab))
        proj = a if denom <= 1e-12 else a + np.outer(np.clip(((points - a) @ ab) / denom, 0.0, 1.0), ab)
        best = np.minimum(best, np.abs(np.linalg.norm(points - proj, axis=1) - r))
    return best


@pytest.mark.usefixtures("warp_cpu")
def test_forest_scene_thin_branches_clearing_and_warp_lidar_hits(tmp_path: Path) -> None:
    """Forest author builds thin collision branches, clears takeoff/corridor zones, and intersects ``WarpLidarSensor``."""
    forest = importlib.import_module("author_forest_scene")
    out_a = Path(forest.author(tmp_path / "forest_a.usdz", seed=42, trees=24, clearing_radius=3.5, corridor_width=3.6))
    out_b = Path(forest.author(tmp_path / "forest_b.usdz", seed=42, trees=24, clearing_radius=3.5, corridor_width=3.6))
    stage, stage_b = Usd.Stage.Open(str(out_a)), Usd.Stage.Open(str(out_b))
    world = stage.GetDefaultPrim()
    assert str(world.GetPath()) == "/World" and not UsdGeom.Xformable(world).GetOrderedXformOps()
    assert stage.GetPrimAtPath("/World/PhysicsScene").GetAttribute("nexus:geodeticOrigin").HasAuthoredValueOpinion()
    assert not stage.GetPrimAtPath("/World/Ground").HasAPI(UsdPhysics.CollisionAPI)
    xc, trunks, branches = UsdGeom.XformCache(), [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Capsule):
            continue
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        cap = UsdGeom.Capsule(prim)
        r, h, mat = (
            float(cap.GetRadiusAttr().Get()),
            float(cap.GetHeightAttr().Get()),
            xc.GetLocalToWorldTransform(prim),
        )
        p0, p1 = (np.array(mat.Transform(Gf.Vec3d(0.0, 0.0, s * h)), dtype=np.float64) for s in (-0.5, 0.5))
        for frac in (0.0, 0.5, 1.0):
            pt = p0 + frac * (p1 - p0)
            assert math.hypot(pt[0], pt[1]) >= 3.5 + r - 1.0e-3
            assert not (pt[0] > -r and abs(pt[1]) < 1.8 + r - 1.0e-3)
        if prim.GetName().startswith("branch_"):
            assert 0.02 <= r <= 0.08
            branches.append((str(prim.GetPath()), p0, p1, r))
        elif prim.GetName() == "trunk":
            trunks.append((str(prim.GetPath()), p0, p1, r))
    assert len(trunks) == 24 and len(branches) >= 48

    xc_b = UsdGeom.XformCache()
    for path, p0, p1, _ in branches[:10]:
        pb = stage_b.GetPrimAtPath(path)
        mb_x, hb = xc_b.GetLocalToWorldTransform(pb), float(UsdGeom.Capsule(pb).GetHeightAttr().Get())
        np.testing.assert_allclose(mb_x.Transform(Gf.Vec3d(0.0, 0.0, -0.5 * hb)), p0, atol=1e-5)
        np.testing.assert_allclose(mb_x.Transform(Gf.Vec3d(0.0, 0.0, 0.5 * hb)), p1, atol=1e-5)

    mb, state = newton.ModelBuilder(), None
    mb.add_ground_plane()
    assert len(add_scene(mb, {"scene_usd_path": str(out_a)})) == len(trunks) + len(branches) + 1
    drone = mb.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 2.5), wp.quat_identity()), mass=1.0, label="/vehicle/body")
    mb.add_shape_box(body=drone, hx=0.1, hy=0.1, hz=0.05)
    model = mb.finalize(device="cpu")
    fl = {lbl: int(model.shape_flags.numpy()[i]) for i, lbl in enumerate(model.shape_label)}
    assert (fl["/World/Ground"] & int(newton.ShapeFlags.COLLIDE_SHAPES)) == 0
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    ls = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(ls, "/vehicle/body")
    UsdGeom.Xform.Define(ls, "/vehicle/body/Lidar").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.15))
    kw = {"channels": 32, "azimuth_steps": 240, "fov_v": (-15.0, 35.0), "min_range": 0.4, "max_range": 22.0}
    pts = WarpLidarSensor(model, "/vehicle/body/Lidar", stage=ls, acquisition_time=False, **kw).scan_snapshot(state)
    elev = pts[pts[:, 2] > 1.0]
    b_hits = (_min_surface_dist(elev, branches) < 0.04) & (_min_surface_dist(elev, trunks) > 0.15)
    assert len(elev) > 20 and int(b_hits.sum()) >= 5
    assert len(elev[(elev[:, 0] > 0.0) & (np.abs(elev[:, 1]) < 1.6)]) == 0


@pytest.mark.usefixtures("warp_cpu")
def test_terrain_scenes_sloped_normal_and_soft_ground_newton_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sloped pad matches authored normal; soft ground contacts only its pad in NewtonPhysics; atomic writes hold."""
    terrain, sr = importlib.import_module("author_terrain_scenes"), importlib.import_module("scene_root")
    sloped_path, soft_path = terrain.author(tmp_path / "terrains", kind="all", slope_deg=12.0)
    custom_sloped = terrain.author(tmp_path / "sloped_15.usda", kind="sloped", slope_deg=15.0)[0]
    terrain.author(custom_sloped, kind="sloped", slope_deg=15.0)
    orig_usda, orig_usdz = Path(custom_sloped).read_bytes(), Path(sloped_path).read_bytes()
    with pytest.raises(RuntimeError, match="boom"):
        with sr.authored_scene(custom_sloped):
            raise RuntimeError("boom")
    with monkeypatch.context() as mp:
        mp.setattr(UsdUtils, "CreateNewUsdzPackage", lambda *_a, **_k: False)
        with pytest.raises(RuntimeError, match="usdz packaging failed"):
            terrain.author(sloped_path, kind="sloped", slope_deg=12.0)
    assert Path(custom_sloped).read_bytes() == orig_usda and Path(sloped_path).read_bytes() == orig_usdz

    box_usd = tmp_path / "drop_box.usda"
    box_usd.write_text(_DROP_BOX_USDA, encoding="utf-8")
    vusd = VehicleUsd({"usd_path": str(box_usd)})
    base_p = {"dt": 0.002, "solver": "mujoco", "use_mujoco_cpu": True, "use_mujoco_contacts": True, "contacts": True}
    for path, expected_deg in ((sloped_path, 12.0), (custom_sloped, 15.0)):
        stage, rad = Usd.Stage.Open(path), math.radians(expected_deg)
        pad = stage.GetPrimAtPath("/World/SlopedPad")
        assert pad.IsValid() and pad.HasAPI(UsdPhysics.CollisionAPI)
        assert not stage.GetPrimAtPath("/World/LaunchApron").HasAPI(UsdPhysics.CollisionAPI)
        mat = UsdGeom.XformCache().GetLocalToWorldTransform(pad)
        n_raw = np.array(mat.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0)), dtype=np.float64)
        exp_n = np.array([-math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)
        np.testing.assert_allclose(n_raw / np.linalg.norm(n_raw), exp_n, atol=1e-5)
        np.testing.assert_allclose(mat.Transform(Gf.Vec3d(-0.5, 0.0, 0.5)), [4.0, 0.0, 0.25], atol=1e-5)
        mb = newton.ModelBuilder()
        mb.add_ground_plane()
        assert len(add_scene(mb, {"scene_usd_path": path})) == 2
        sm_s = mb.finalize(device="cpu")
        xf = {lbl: sm_s.shape_transform.numpy()[i] for i, lbl in enumerate(sm_s.shape_label)}
        fl_s = {lbl: int(sm_s.shape_flags.numpy()[i]) for i, lbl in enumerate(sm_s.shape_label)}
        np.testing.assert_allclose(_quat_z_axis(xf["/World/SlopedPad"][3:7]), exp_n, atol=1e-4)
        assert (fl_s["/World/LaunchApron"] & int(newton.ShapeFlags.COLLIDE_SHAPES)) == 0

    # Ordinary local launch (default settle at origin) rests cleanly on ground_plane without pad overlap.
    for scene_p in (sloped_path, soft_path):
        s0 = NewtonPhysics(vehicle_usd=vusd, cfg={"physics": base_p, "scene_usd_path": scene_p}, use_mujoco_cpu=True)
        s0.reset()
        nm0, d0 = [s0.solver.mj_model.geom(i).name for i in range(s0.solver.mj_model.ngeom)], s0.solver.mj_data
        c0 = [(nm0[d0.contact[i].geom1], nm0[d0.contact[i].geom2]) for i in range(int(d0.ncon))]
        assert c0 and all(any("ground_plane" in n for n in p) and any("body" in n for n in p) for p in c0)
        np.testing.assert_allclose(s0.state0.body_q.numpy()[0, :3], [0.0, 0.0, 0.1], atol=0.02)

    # Touchdown onto /World/SoftGround contacts only the compliant pad (zero ground_plane contacts).
    p_drop = {**base_p, "spawn": {"pos": [terrain.SOFT_PAD_CENTER_X, 0.0, 0.75], "attitude": "none"}}
    sim = NewtonPhysics(vehicle_usd=vusd, cfg={"physics": p_drop, "scene_usd_path": soft_path}, use_mujoco_cpu=True)
    sim.reset()
    soft_i = list(sim.model.shape_label).index("/World/SoftGround")
    exp_m = {"mu": 1.15, "mu_static": 1.35, "restitution": 0.02, "ke": 800.0, "kd": 350.0}
    for key, val in (exp_m | {"mu_torsional": 0.5, "mu_rolling": 0.2}).items():
        assert float(getattr(sim.model, f"shape_material_{key}").numpy()[soft_i]) == pytest.approx(val, rel=1e-5)
    names, seen, active = [sim.solver.mj_model.geom(i).name for i in range(sim.solver.mj_model.ngeom)], set(), set()
    for _ in range(250):
        sim.clear_forces(sim.state0)
        sim.step(sim.state0, 0.002)
        for c in (sim.solver.mj_data.contact[ci] for ci in range(int(sim.solver.mj_data.ncon))):
            pair = tuple(sorted((names[c.geom1], names[c.geom2])))
            seen.add(pair)
            if c.dist <= c.includemargin:
                active.add(pair)
    assert active and seen == active and 0.32 < float(sim.state0.body_q.numpy()[0, 2]) < 0.36
    assert all(all("ground_plane" not in n for n in p) and any("SoftGround" in n for n in p) for p in seen)

    # Exercise command-line tool entry points (including single-kind defaults) and error checks.
    forest, splat = importlib.import_module("author_forest_scene"), importlib.import_module("author_splat_scene")
    defs = tmp_path / "defaults"
    monkeypatch.setattr(terrain, "_DEFAULT_OUT_DIR", defs)
    terrain.main(["--kind", "sloped"])
    terrain.main(["--kind", "soft"])
    forest.main(["--out", str(tmp_path / "cli_f.usda"), "--trees", "50", "--clearing-radius", "2.0", "--seed", "1"])
    splat.main(["--out", str(tmp_path / "cli_g.usda"), "--count", "8", "--seed", "1"])
    assert all(p.is_file() for p in (defs / "sloped_pad.usdz", defs / "soft_ground.usdz", tmp_path / "cli_g.usda"))
    dense, dxc = Usd.Stage.Open(str(tmp_path / "cli_f.usda")), UsdGeom.XformCache()
    tr = [dxc.GetLocalToWorldTransform(p).ExtractTranslation() for p in dense.Traverse() if p.GetName() == "trunk"]
    assert len(tr) == 50 and max(math.hypot(float(t[0]), float(t[1])) for t in tr) > 10.0
    t_kws = ({"kind": "sloped", "slope_deg": 0.0}, {"kind": "sloped", "slope_deg": 50.0}, {"kind": "all"})
    f_kws = ({"trees": 0}, {"clearing_radius": 20.0}, {"trees": 400, "clearing_radius": 1.0})
    s_kws = ({"count": 0}, {"cloud_radius": 0.0}, {"center": "bad"})
    for fn, kws in ((terrain.author, (*t_kws, {"kind": "bogus"})), (forest.author, f_kws), (splat.author, s_kws)):
        for kw in kws:
            with pytest.raises(ValueError):
                fn(tmp_path / "b.usdz", **kw)


@pytest.mark.usefixtures("warp_cpu")
def test_splat_scene_usd_schema_and_newton_load(tmp_path: Path) -> None:
    """3DGS author writes deterministic ``ParticleField3DGaussianSplat`` attributes and loads cleanly in Newton."""
    splat_mod = importlib.import_module("author_splat_scene")
    out_a = splat_mod.author(tmp_path / "splat_a.usdz", seed=7, count=32)
    out_b = splat_mod.author(tmp_path / "splat_b.usdz", seed=7, count=32)
    stage_a, stage_b = Usd.Stage.Open(out_a), Usd.Stage.Open(out_b)
    prim_a, prim_b = stage_a.GetPrimAtPath("/World/SplatCloud"), stage_b.GetPrimAtPath("/World/SplatCloud")
    assert prim_a.IsA(UsdVol.ParticleField3DGaussianSplat)
    gs_a, gs_b = UsdVol.ParticleField3DGaussianSplat(prim_a), UsdVol.ParticleField3DGaussianSplat(prim_b)
    pos_a = np.asarray(gs_a.GetPositionsAttr().Get(), dtype=np.float32)
    assert pos_a.shape == (32, 3) and np.all(np.isfinite(pos_a))
    np.testing.assert_array_equal(pos_a, np.asarray(gs_b.GetPositionsAttr().Get(), dtype=np.float32))
    assert int(gs_a.GetRadianceSphericalHarmonicsDegreeAttr().Get()) == 0
    assert len(gs_a.GetRadianceSphericalHarmonicsCoefficientsAttr().Get()) == 32
    extent, g_prim = np.asarray(gs_a.GetExtentAttr().Get(), dtype=np.float32), stage_a.GetPrimAtPath("/World/Ground")
    assert extent.shape == (2, 3) and np.all(extent[1] > extent[0]) and g_prim.IsValid()
    assert not g_prim.HasAPI(UsdPhysics.CollisionAPI)
    mb = newton.ModelBuilder()
    mb.add_ground_plane()
    add_scene(mb, {"scene_usd_path": out_a})
    model = mb.finalize(device="cpu")
    types, flags = model.shape_type.numpy(), model.shape_flags.numpy()
    by_lbl = {lbl: (int(types[i]), int(flags[i])) for i, lbl in enumerate(model.shape_label)}
    col_bit = int(newton.ShapeFlags.COLLIDE_SHAPES)
    assert by_lbl["/World/SplatCloud"][0] == int(newton.GeoType.GAUSSIAN)
    assert (by_lbl["/World/SplatCloud"][1] & col_bit) == 0 and (by_lbl["/World/Ground"][1] & col_bit) == 0
    assert by_lbl["ground_plane"][0] == int(newton.GeoType.PLANE) and (by_lbl["ground_plane"][1] & col_bit) != 0


@pytest.mark.gpu
@pytest.mark.usefixtures("no_docker")
def test_splat_scene_renders_in_ovrtx(tmp_path: Path) -> None:
    """Authored 3DGS ``.usdz`` loads and renders visible Gaussian splats through the RTX render stage."""
    if importlib.util.find_spec("ovrtx") is None:
        pytest.skip("ovrtx extra not installed")
    from tests.usd import sensor_vehicle as sv

    splat_mod, sr = importlib.import_module("author_splat_scene"), importlib.import_module("scene_root")
    splat_scene = splat_mod.author(tmp_path / "splat.usdz", seed=42, count=64)
    plain_scene = str(tmp_path / "plain.usdz")
    with sr.authored_scene(plain_scene) as stage:
        sr.add_box_slab(stage, "/World/Ground", (20.0, 20.0, 0.2), (0.0, 0.0, -0.1), (0.25, 0.25, 0.25), collide=False)
    look = 'float xformOp:rotateX = 180\nuniform token[] xformOpOrder = ["xformOp:rotateX"]'
    attrs = f"int nexus:width = 128\nint nexus:height = 128\nfloat nexus:rate = 25\n{look}"
    veh = sv.vehicle(tmp_path, sv.prim("Cam", "NexusCameraAPI", attrs, kind="Camera"))

    def _capture(scene_path: str) -> np.ndarray:
        loop = sv.build(veh, scene=scene_path, device="cuda", fall_from=(0.0, 0.0, 4.0))
        try:
            assert loop.step()
            frame = loop.signals["vehicle/sensors/cam/camera"].read()
            assert frame is not None
            return frame.pixels.copy()
        finally:
            loop.close()

    img_splat, img_plain = _capture(splat_scene), _capture(plain_scene)
    red_dom = img_splat[:, :, 0].astype(np.int32) - np.maximum(img_splat[:, :, 1], img_splat[:, :, 2]).astype(np.int32)
    assert img_splat.shape == (128, 128, 3) and float(img_splat.std()) > 5.0 and int((red_dom > 40).sum()) >= 50
    assert float(np.abs(img_splat.astype(np.float32) - img_plain.astype(np.float32)).mean()) > 5.0
