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

from nexus_uav._src.scene.ingest import add_scene
from nexus_uav._src.vehicle.sensors.warp_lidar import WarpLidarSensor

ASSETS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "assets"


@pytest.fixture(autouse=True)
def _assets_scripts_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ASSETS_DIR))


def _min_surface_dist(points: np.ndarray, capsules: list[tuple[str, np.ndarray, np.ndarray, float]]) -> np.ndarray:
    best = np.full(len(points), np.inf)
    for _, a, b, r in capsules:
        ab = b - a
        denom = float(np.dot(ab, ab))
        d = (
            np.linalg.norm(points - a, axis=1)
            if denom <= 1e-12
            else np.linalg.norm(points - (a + np.outer(np.clip(((points - a) @ ab) / denom, 0.0, 1.0), ab)), axis=1)
        )
        best = np.minimum(best, np.abs(d - r))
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

    xc, trunks, branches = UsdGeom.XformCache(), [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Capsule):
            continue
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        cap = UsdGeom.Capsule(prim)
        r, h = float(cap.GetRadiusAttr().Get()), float(cap.GetHeightAttr().Get())
        mat = xc.GetLocalToWorldTransform(prim)
        p0 = np.array(mat.Transform(Gf.Vec3d(0.0, 0.0, -0.5 * h)), dtype=np.float64)
        p1 = np.array(mat.Transform(Gf.Vec3d(0.0, 0.0, 0.5 * h)), dtype=np.float64)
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

    # Determinism: the same seed produces the same branch world segments.
    xc_b = UsdGeom.XformCache()
    for path, p0, p1, _ in branches[:10]:
        pb = stage_b.GetPrimAtPath(path)
        mb, hb = xc_b.GetLocalToWorldTransform(pb), float(UsdGeom.Capsule(pb).GetHeightAttr().Get())
        np.testing.assert_allclose(mb.Transform(Gf.Vec3d(0.0, 0.0, -0.5 * hb)), p0, atol=1e-5)
        np.testing.assert_allclose(mb.Transform(Gf.Vec3d(0.0, 0.0, 0.5 * hb)), p1, atol=1e-5)

    # Load into Newton and scan with WarpLidarSensor from the takeoff clearing.
    mb = newton.ModelBuilder()
    assert len(add_scene(mb, {"scene_usd_path": str(out_a)})) >= len(trunks) + len(branches) + 1
    drone = mb.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 2.5), wp.quat_identity()), mass=1.0, label="/vehicle/body")
    mb.add_shape_box(body=drone, hx=0.1, hy=0.1, hz=0.05)
    model = mb.finalize(device="cpu")
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    lstage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(lstage, "/vehicle/body")
    UsdGeom.Xform.Define(lstage, "/vehicle/body/Lidar").AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.15))
    lid_kw = {"channels": 32, "azimuth_steps": 240, "fov_v": (-15.0, 35.0), "min_range": 0.4, "max_range": 22.0}
    lidar = WarpLidarSensor(model, "/vehicle/body/Lidar", stage=lstage, acquisition_time=False, **lid_kw)
    pts = lidar.scan_snapshot(state)
    elevated = pts[pts[:, 2] > 1.0]
    assert len(elevated) > 20
    assert (
        int(((_min_surface_dist(elevated, branches) < 0.04) & (_min_surface_dist(elevated, trunks) > 0.15)).sum()) >= 5
    )
    assert len(elevated[(elevated[:, 0] > 0.0) & (np.abs(elevated[:, 1]) < 1.6)]) == 0


@pytest.mark.usefixtures("warp_cpu")
def test_terrain_scenes_sloped_normal_and_soft_ground_newton_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sloped pad matches authored tilt normal; soft ground overrides Newton defaults; atomic writes preserve files."""
    terrain, sr = importlib.import_module("author_terrain_scenes"), importlib.import_module("scene_root")
    sloped_path, soft_path = terrain.author(tmp_path / "terrains", kind="all", slope_deg=12.0)
    custom_sloped = terrain.author(tmp_path / "sloped_15.usda", kind="sloped", slope_deg=15.0)[0]
    # Rewriting succeeds, and errors during authoring or packaging preserve original bytes untouched.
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

    for path, expected_deg in ((sloped_path, 12.0), (custom_sloped, 15.0)):
        stage = Usd.Stage.Open(path)
        pad = stage.GetPrimAtPath("/World/SlopedPad")
        assert pad.IsValid() and pad.HasAPI(UsdPhysics.CollisionAPI)
        mat = UsdGeom.XformCache().GetLocalToWorldTransform(pad)
        n_raw = np.array(mat.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0)), dtype=np.float64)
        n_unit = n_raw / np.linalg.norm(n_raw)
        assert math.degrees(math.acos(np.clip(n_unit[2], -1.0, 1.0))) == pytest.approx(expected_deg, abs=1e-4)
        assert n_unit[0] < 0.0
        np.testing.assert_allclose(mat.Transform(Gf.Vec3d(-0.5, 0.0, 0.5)), [4.0, 0.0, 0.0], atol=1e-5)

        mb = newton.ModelBuilder()
        assert len(add_scene(mb, {"scene_usd_path": path})) == 2
        xforms = mb.finalize(device="cpu").shape_transform.numpy()
        tilts = [
            math.degrees(math.acos(np.clip(1.0 - 2.0 * (float(x[3]) ** 2 + float(x[4]) ** 2), -1.0, 1.0)))
            for x in xforms
        ]
        assert max(tilts) == pytest.approx(expected_deg, abs=1e-3) and min(tilts) == pytest.approx(0.0, abs=1e-4)

    mb_soft = newton.ModelBuilder()
    assert len(add_scene(mb_soft, {"scene_usd_path": soft_path})) == 1
    sm = mb_soft.finalize(device="cpu")
    # Every soft-ground material attribute overrides Newton's ShapeConfig defaults (ke=2500, kd=100, mu=1.0, rest=0).
    exp_m = {"mu": 1.15, "mu_static": 1.35, "restitution": 0.02, "ke": 800.0, "kd": 350.0}
    exp_m |= {"mu_torsional": 0.5, "mu_rolling": 0.2}
    for key, expected in exp_m.items():
        assert float(getattr(sm, f"shape_material_{key}").numpy()[0]) == pytest.approx(expected, rel=1e-5, abs=1e-5)

    # Exercise command-line tool entry points (including default outputs for single terrain kinds) and error checks.
    forest, splat = importlib.import_module("author_forest_scene"), importlib.import_module("author_splat_scene")
    defs = tmp_path / "defaults"
    monkeypatch.setattr(terrain, "_DEFAULT_OUT_DIR", defs)
    terrain.main(["--kind", "sloped"])
    terrain.main(["--kind", "soft"])
    forest.main(["--out", str(tmp_path / "cli_f.usda"), "--trees", "50", "--clearing-radius", "2.0", "--seed", "1"])
    splat.main(["--out", str(tmp_path / "cli_g.usda"), "--count", "8", "--seed", "1"])
    assert all(p.is_file() for p in (defs / "sloped_pad.usdz", defs / "soft_ground.usdz", tmp_path / "cli_g.usda"))
    dense, dxc = Usd.Stage.Open(str(tmp_path / "cli_f.usda")), UsdGeom.XformCache()
    tr = [
        dxc.GetLocalToWorldTransform(p).ExtractTranslation()
        for p in dense.Traverse()
        if p.IsA(UsdGeom.Capsule) and p.GetName() == "trunk"
    ]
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
    extent = np.asarray(gs_a.GetExtentAttr().Get(), dtype=np.float32)
    assert extent.shape == (2, 3) and np.all(extent[1] > extent[0])

    # Newton loads the splat as a visual-only Gaussian shape and the ground slab as a colliding box.
    mb = newton.ModelBuilder()
    add_scene(mb, {"scene_usd_path": out_a})
    model = mb.finalize(device="cpu")
    types, flags = model.shape_type.numpy(), model.shape_flags.numpy()
    by_label = {lbl: (int(types[i]), int(flags[i])) for i, lbl in enumerate(model.shape_label)}
    assert by_label["/World/SplatCloud"][0] == int(newton.GeoType.GAUSSIAN)
    assert (by_label["/World/SplatCloud"][1] & int(newton.ShapeFlags.COLLIDE_SHAPES)) == 0
    assert by_label["/World/Ground"][0] == int(newton.GeoType.BOX)
    assert (by_label["/World/Ground"][1] & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0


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
        sr.add_box_collider(stage, "/World/Ground", (20.0, 20.0, 0.2), (0.0, 0.0, -0.1), (0.25, 0.25, 0.25))
    look_down = 'float xformOp:rotateX = 180\nuniform token[] xformOpOrder = ["xformOp:rotateX"]'
    attrs = f"int nexus:width = 128\nint nexus:height = 128\nfloat nexus:rate = 25\n{look_down}"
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
    assert img_splat.shape == (128, 128, 3) and float(img_splat.std()) > 5.0
    red_dom = img_splat[:, :, 0].astype(np.int32) - np.maximum(img_splat[:, :, 1], img_splat[:, :, 2]).astype(np.int32)
    assert int((red_dom > 40).sum()) >= 50
    assert float(np.abs(img_splat.astype(np.float32) - img_plain.astype(np.float32)).mean()) > 5.0
