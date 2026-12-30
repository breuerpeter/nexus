"""The run's builder: resolve a vehicle Universal Scene Description (USD) via nexus_uav._src.config + route by
control kind.

Exercises resolution, the vehicle's USD and the routing, not the heavy NewtonPhysics build,
which needs a real newton-loadable USD asset. The resolved USD is a file:// asset, sha-verified by
the real asset resolver.
"""

import hashlib
import logging
import re
from pathlib import Path
from typing import ClassVar

import pytest

from nexus_uav._src.config import Catalog, LaunchConfig
from nexus_uav._src.core.interfaces import Component
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from tests.usd import sensor_vehicle as sv

# PX4's ports are the machine's, so the tests that bind or dial them run on one worker, one at a time.
pytestmark = pytest.mark.xdist_group("px4_ports")


@pytest.fixture(autouse=True)
def daemon(monkeypatch, tmp_path):
    """``build_from_launch`` starts the PX4 Software In The Loop (SITL) peer, which builds and runs PX4
    in docker. These tests exercise resolution and routing, so the docker daemon is a stand-in
    that records what the build asks of it, and ``$NEXUS_PX4_SITL_REF`` a stand-in tree, so nothing fetches.
    """
    from docker.errors import NotFound

    import nexus_uav._src.peers.containers as containers

    runs = []

    class Images:
        def get(self, tag):
            return object()

    class _Foreground:
        def start(self):
            pass

        def wait(self, **kwargs):
            return {"StatusCode": 0}

        def logs(self, **kwargs):
            return b""

        def remove(self, force=False):
            pass

    class Containers:
        def create(self, image, **kwargs):
            runs.append({"image": image, **kwargs})
            return _Foreground()

        def run(self, image, **kwargs):
            runs.append({"image": image, **kwargs})
            return b"" if not kwargs.get("detach", True) else object()

        def get(self, name):
            raise NotFound(name)

        def list(self, **kwargs):
            return []

    class Client:
        images = Images()
        containers = Containers()

    c = Client()
    monkeypatch.setattr(containers, "client", lambda: c)
    monkeypatch.setattr(containers, "_pump_logs", lambda container, log_path: None)
    px4 = tmp_path / "px4"
    px4.mkdir()
    (px4 / "Makefile").write_text("px4_sitl:\n")
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", str(px4))
    monkeypatch.setenv("NEXUS_PX4_BACKEND", "docker")
    return runs


# Pure Plant USD vehicle with no controller or peer prims.
PURE_PLANT_VEHICLE = b'#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n\ndef Xform "vehicle"\n{\n}\n'


def _astro_catalog(usd_ref: dict, *, airframe: str | None = "80001") -> Catalog:
    vehicle_entry: dict = {"usd": usd_ref}
    if airframe is not None:
        vehicle_entry["px4_airframe"] = airframe
    return Catalog.from_dict(
        {
            "vehicles": {"astro": vehicle_entry},
            "scenes": {"empty": {"usd": sv.SCENE_REF}},
            "presets": {"sitl": {"controllers": ["px4"], "peers": {"px4_sitl": {}}}},
        }
    )


def _usd_ref(tmp_path) -> dict:
    blob = tmp_path / "vehicle.usda"
    blob.write_bytes(PURE_PLANT_VEHICLE)
    return {"url": blob.as_uri(), "sha256": hashlib.sha256(blob.read_bytes()).hexdigest(), "filename": "vehicle.usda"}


def test_resolve_vehicle_usd_uses_resolved_usd(tmp_path):
    from nexus_uav._src.build.launch import resolve_vehicle_usd

    ref = _usd_ref(tmp_path)
    reg = _astro_catalog(ref)
    vehicle_usd, _ = resolve_vehicle_usd(
        LaunchConfig().set_vehicle("astro").set_scene("empty"), reg, cache_dir=tmp_path / "cache"
    )
    # the vehicle's USD points at the verified, content-addressed local copy of the asset
    assert Path(vehicle_usd.cfg["usd_path"]).read_bytes() == PURE_PLANT_VEHICLE
    assert ref["sha256"] in str(vehicle_usd.cfg["usd_path"])  # content-addressed cache path


def test_scenario_from_receipt_honors_dt_seed_device(tmp_path):
    from nexus_uav._src.build.launch import _scenario_from_receipt
    from nexus_uav._src.config import Runtime

    cfg = _scenario_from_receipt(Runtime(dt=0.01, seed=7, device="cpu"))
    assert cfg["physics"]["dt"] == 0.01
    assert cfg["physics"]["force_cpu"] is True
    assert cfg["seed"] == 7

    cfg_gpu = _scenario_from_receipt(Runtime(device="cuda"))
    assert cfg_gpu["physics"]["force_cpu"] is False


def _scene_usd(tmp_path, name, body: bytes) -> dict:
    blob = tmp_path / name
    blob.write_bytes(body)
    return {"url": blob.as_uri(), "sha256": hashlib.sha256(blob.read_bytes()).hexdigest(), "filename": name}


def test_scene_threads_uniformly_and_anchors_at_its_origin(tmp_path, monkeypatch):
    """A scene is *data*: its USD + start thread into the cfg for the one uniform ingestion, where
    physics parses the UsdPhysics prims, reads the geodetic origin its PhysicsScene authors into the
    model, which anchors *both* the render world and the sensors, so the Ground Control Station (GCS)
    minimap matches the camera feed, and a renderer shows everything, with no routing anywhere.
    Runtime-*neutral* since the controller unbind: the run's builder does this for every runtime.
    """
    import nexus_uav._src.build.launch as L

    scene = (
        b'#usda 1.0\ndef Mesh "island" {}\ndef PhysicsScene "PhysicsScene" (\n'
        b'    prepend apiSchemas = ["NexusSceneAPI"]\n)\n'
        b"{\n    double3 nexus:geodeticOrigin = (37.7942, -122.3954, -30.5)\n}\n"
    )
    reg = Catalog.from_dict(
        {
            "vehicles": {"astro": {"usd": _usd_ref(tmp_path), "px4_airframe": "80001"}},
            "scenes": {
                "geo-scene": {"usd": _scene_usd(tmp_path, "scene.usda", scene), "start": [10.0, -94.0, -8.5]},
            },
            "presets": {"sitl": {"controllers": ["px4"], "peers": {"px4_sitl": {}}}},
        }
    )
    captured = {}

    def fake_build(label, cfg, **kw):
        captured["cfg"] = cfg
        captured["kw"] = kw
        return "ORCH"

    monkeypatch.setattr(L, "build_physics", lambda label, cfg, vehicle_usd: None)
    monkeypatch.setattr(L, "build_loop", fake_build)
    lc = LaunchConfig().set_vehicle("astro").set_scene("geo-scene").set_preset("sitl")
    assert L.build_from_launch(lc, catalog=reg, cache_dir=tmp_path / "cache") == "ORCH"

    cfg = captured["cfg"]
    assert (cfg["scene_usd_path"] is not None, cfg["scene_start"]) == (True, (10.0, -94.0, -8.5))


def test_build_from_launch_starts_the_px4_peer_before_the_assembly(tmp_path, monkeypatch, daemon):
    """The catalog's airframe reaches ``Px4Sitl`` under ``preset="sitl"`` and starts before the loop builds."""
    import nexus_uav._src.build.launch as L

    order = []
    monkeypatch.setattr(L, "build_physics", lambda label, cfg, vehicle_usd: None)
    monkeypatch.setattr(L, "build_loop", lambda label, cfg, **kw: order.append("loop") or kw)

    reg = _astro_catalog(_usd_ref(tmp_path), airframe="80001")
    lc = LaunchConfig().set_vehicle("astro").set_scene("empty").set_preset("sitl")
    kw = L.build_from_launch(lc, catalog=reg, cache_dir=tmp_path / "cache")

    started = [r["environment"].get("PX4_SIM_MODEL") for r in daemon if r.get("detach", True)]
    assert order == ["loop"] and started == ["none_80001"], "the peer starts before the assembly"
    assert [p.airframe for p in kw["peers"] if hasattr(p, "airframe")] == ["80001"], "the airframe reaches the peer"


# --- scope components and explicit presets/peers on Pure Plant vehicles -----------------------------

CTRL_SCOPED = """\
def Xform "vehicle"
{
    def Scope "Controller" (
        prepend apiSchemas = ["StandInControllerAPI"]
    )
    {
    }
}
"""

CTRL_ROOT = """\
def Xform "vehicle" (
    prepend apiSchemas = ["StandInControllerAPI"]
)
{
}
"""


def _local_vehicle(tmp_path, prims: str) -> str:
    """A local vehicle file with root prim `/vehicle`, defined by `prims`."""
    path = tmp_path / "local_vehicle.usda"
    path.write_text(f'#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n\n{prims}')
    return str(path)


def _catalog(tmp_path, *, airframe: str | None = "foo") -> Catalog:
    return _astro_catalog(_usd_ref(tmp_path), airframe=airframe)


def _build(tmp_path, prims: str, *, preset: str | None = None, airframe: str | None = "foo", **kw):
    """Build a run of a local vehicle defined by `prims`."""
    import nexus_uav._src.build.launch as L

    lc = LaunchConfig().set_vehicle(_local_vehicle(tmp_path, prims)).set_scene("empty")
    if preset is not None:
        lc = lc.set_preset(preset)
    return L.build_from_launch(lc, catalog=_catalog(tmp_path, airframe=airframe), cache_dir=tmp_path / "cache", **kw)


def test_the_receipt_records_the_airframe_the_catalog_supplies_for_sitl(tmp_path, monkeypatch):
    """The run's receipt records the ``px4_sitl`` declaration and catalog airframe under ``preset="sitl"``."""
    import nexus_uav._src.build.launch as L

    monkeypatch.setattr(L, "build_physics", lambda label, cfg, vehicle_usd: None)
    monkeypatch.setattr(L, "build_loop", lambda label, cfg, **kw: kw)
    lc = LaunchConfig().set_vehicle("astro").set_scene("empty").set_preset("sitl")
    receipt = L.build_from_launch(lc, catalog=_catalog(tmp_path, airframe="foo"), cache_dir=tmp_path / "cache")[
        "settings"
    ]

    (peer,) = [d for d in receipt["declarations"] if d["schema"] == "px4_sitl"]
    assert peer["values"] == {"airframe": "foo"}


def test_a_vehicle_that_declares_no_controller_fails_the_build(tmp_path, daemon):
    """A Pure Plant vehicle with no preset or Python controller fails the build loudly before any peer starts."""
    with pytest.raises(ValueError) as err:
        _build(tmp_path, 'def Xform "vehicle"\n{\n}\n')

    assert ("/vehicle" in str(err.value), daemon) == (True, [])


class _StandInController(Component):
    """A second controller: the controller role and nothing more."""

    role = "controller"

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def connect(self, links):
        pass

    def close(self):
        pass

    def stages(self):
        return []


def test_two_schemas_of_one_role_on_one_scope_fail_the_build(tmp_path, daemon):
    """Two schemas of one role on one ``Scope`` fail the build before any peer starts."""
    components = Registry({"StandInControllerAPI": _StandInController})
    both = CTRL_SCOPED.replace('["StandInControllerAPI"]', '["NexusGimbalControllerAPI", "StandInControllerAPI"]')

    with pytest.raises(ValueError) as err:
        _build(tmp_path, both, components=components)

    named = [s in str(err.value) for s in ("/vehicle/Controller", "NexusGimbalControllerAPI", "StandInControllerAPI")]
    assert (named, daemon) == ([True, True, True], [])


def test_a_px4_sitl_peer_with_no_airframe_authored_fails_the_build(tmp_path, monkeypatch, daemon):
    """A ``px4_sitl`` preset run with no airframe configured fails the build before any peer starts."""
    import nexus_uav._src.build.launch as L

    monkeypatch.setattr(L, "build_physics", lambda label, cfg, vehicle_usd: None)
    monkeypatch.setattr(L, "build_loop", lambda label, cfg, **kw: kw)
    with pytest.raises(ValueError) as err:
        _build(tmp_path, 'def Xform "vehicle"\n{\n}\n', preset="sitl", airframe=None)

    assert ("airframe" in str(err.value).lower(), daemon) == (True, [])


@pytest.mark.parametrize("airframe", ["../..", "/tmp/elsewhere", "a/b", "."])
def test_a_px4_sitl_peer_whose_airframe_is_no_plain_name_fails_the_build(tmp_path, monkeypatch, daemon, airframe):
    """A ``px4_sitl`` run whose airframe is no plain name fails the build before any peer starts."""
    import nexus_uav._src.build.launch as L

    monkeypatch.setattr(L, "build_physics", lambda label, cfg, vehicle_usd: None)
    monkeypatch.setattr(L, "build_loop", lambda label, cfg, **kw: kw)
    lc = LaunchConfig().set_vehicle("astro").set_scene("empty").set_preset("sitl")
    with pytest.raises(ValueError) as err:
        L.build_from_launch(lc, catalog=_catalog(tmp_path, airframe=airframe), cache_dir=tmp_path / "cache")

    assert (repr(airframe) in str(err.value), daemon) == (True, [])


class _Px4Peer:
    """Stand-in ``px4_sitl`` peer recording the airframe passed to it."""

    name = "px4_sitl"
    clock = "stepped"
    vehicle_metadata_kwargs: ClassVar[dict[str, str]] = {"px4_airframe": "airframe"}

    @staticmethod
    def check_pin(pin):
        return pin

    @classmethod
    def from_usd(cls, ctx, attrs):
        return cls(**attrs)

    def __init__(self, *, airframe: str, **run):
        self.airframe = airframe

    def start(self):
        pass

    def stop(self):
        pass

    def alive(self):
        return True


def _build_message(tmp_path, monkeypatch, prims: str, *, components: Registry | None = None) -> str:
    """The error a run of a local vehicle defined by `prims` fails with, or `no error`."""
    import nexus_uav._src.build.launch as L

    monkeypatch.setattr(L, "build_physics", lambda label, cfg, vehicle_usd: None)
    monkeypatch.setattr(L, "build_loop", lambda label, cfg, **kw: kw)
    try:
        _build(tmp_path, prims, components=components)
    except ValueError as exc:
        return str(exc)
    return "no error"


def test_a_pure_plant_vehicle_with_sitl_preset_flies_px4_and_starts_the_peer(tmp_path, monkeypatch, daemon):
    """A Pure Plant vehicle under ``preset="sitl"`` attaches ``Px4MavlinkController`` and starts ``px4_sitl``."""
    import nexus_uav._src.build.launch as L

    monkeypatch.setattr(L, "build_physics", lambda label, cfg, vehicle_usd: None)
    monkeypatch.setattr(L, "build_loop", lambda label, cfg, **kw: kw)
    lc = LaunchConfig().set_vehicle("astro").set_scene("empty").set_preset("sitl")

    kw = L.build_from_launch(
        lc,
        catalog=_catalog(tmp_path, airframe="foo"),
        cache_dir=tmp_path / "cache",
        components=Registry({"px4_sitl": _Px4Peer}),
    )

    peers = [p.airframe for p in kw["peers"] if isinstance(p, _Px4Peer)]
    assert (type(kw["controllers"][0]).__name__, peers) == ("Px4MavlinkController", ["foo"])


@pytest.mark.parametrize(
    "prims, prim",
    [
        ('def Xform "vehicle"\n{\n' + CTRL_ROOT.replace('"vehicle"', '"Controller"') + "}\n", "/vehicle/Controller"),
        (CTRL_ROOT, "/vehicle"),
    ],
    ids=["xform-child", "root"],
)
def test_a_scope_component_schema_on_a_prim_that_is_not_a_scope_fails_the_build(
    tmp_path, monkeypatch, daemon, prims, prim
):
    """A scope-role component schema on a prim that isn't a ``Scope`` fails the build and says ``Scope``."""
    message = _build_message(
        tmp_path, monkeypatch, prims, components=Registry({"StandInControllerAPI": _StandInController})
    )

    named = [f"{prim}:" in message, "StandInControllerAPI" in message, "Scope" in message]
    assert (named, daemon) == ([True, True, True], []), message


def test_a_controller_scope_outside_the_vehicles_root_prim_fails_the_build(tmp_path, monkeypatch, daemon):
    """A controller's scope outside the vehicle's root prim fails the build and names the prim and the root."""
    sibling = 'def Xform "vehicle"\n{\n}\n\ndef Scope "Controller" (\n    prepend apiSchemas = ["StandInControllerAPI"]\n)\n{\n}\n'

    message = _build_message(
        tmp_path, monkeypatch, sibling, components=Registry({"StandInControllerAPI": _StandInController})
    )

    named = ["/Controller:" in message, "/vehicle" in message]
    assert (named, daemon) == ([True, True], []), message


# --- the override layer a run composes over its vehicle --------------------------------------------

_IMU_RATE_500 = 'over "vehicle"\n{\n    over "body"\n    {\n        over "Imu"\n        {\n            float nexus:rate = 500\n        }\n    }\n}\n'


def _layer(tmp_path, body: str, name: str = "override.usda") -> Path:
    """A local override layer whose prims are `body`."""
    path = tmp_path / name
    path.write_text(f"#usda 1.0\n\n{body}")
    return path


def _layered(tmp_path, vehicle: str, layer: Path | str) -> LaunchConfig:
    """A launch of `vehicle`, a catalog name or a local path, in the empty scene, with the override layer `layer`."""
    return LaunchConfig.from_dict({"vehicle": vehicle, "scene": "empty", "layer": str(layer)})


def _referenced_imu(tmp_path, metadata: str = "", contents: str = "", rate: float | None = 250.0) -> str:
    """A local Pure Plant vehicle referencing the base fixture with an Inertial Measurement Unit (IMU) on ``/vehicle/body/Imu``."""
    authored = f"            float nexus:rate = {rate:g}\n" if rate is not None else ""
    body_imu = (
        '    over "body"\n    {\n'
        '        def Sphere "Imu" (\n            prepend apiSchemas = ["NexusImuAPI"]\n        )\n'
        f"        {{\n            double radius = 0.01\n{authored}        }}\n"
        "    }\n"
    )
    path = tmp_path / "referencing_vehicle.usda"
    path.write_text(
        f'#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n\n'
        f'def Xform "vehicle" (\n    references = @{sv.BASE}@\n{metadata})\n{{\n{body_imu}{contents}}}\n'
    )
    return str(path)


def _built_imu_rates(tmp_path, vehicle: str, layer: Path) -> list[float]:
    """Build Pure Plant `vehicle` over `layer` and return the configured ``rate`` of each Inertial Measurement Unit (IMU) sensor."""
    import nexus_uav._src.build.launch as L

    launch = LaunchConfig.from_dict(
        {"vehicle": vehicle, "scene": sv.SCENE, "layer": str(layer), "runtime": {"device": "cpu"}}
    )
    loop = L.build_from_launch(launch, preroll_timeout=10.0, extra_components=[sv.Controller()])
    rates = [float(s.rate) for s in loop.sensors if hasattr(s, "rate")]
    loop.close()
    return rates


def test_a_layer_that_changes_a_declared_value_changes_what_the_run_builds(tmp_path, warp_cpu):
    """A layer that changes a declared physical sensor value changes what the run builds."""
    layer = _layer(tmp_path, _IMU_RATE_500)

    assert _built_imu_rates(tmp_path, _referenced_imu(tmp_path), layer) == [500.0]


def test_a_layer_that_selects_a_variant_builds_that_variant(tmp_path, warp_cpu):
    """A layer that selects a variant builds that variant."""
    metadata = '    variants = {\n        string imu_mode = "slow"\n    }\n    prepend variantSets = "imu_mode"\n'
    contents = (
        '    variantSet "imu_mode" = {\n'
        '        "slow" {\n            over "body" {\n                over "Imu" {\n                    float nexus:rate = 100\n                }\n            }\n        }\n'
        '        "fast" {\n            over "body" {\n                over "Imu" {\n                    float nexus:rate = 400\n                }\n            }\n        }\n'
        "    }\n"
    )
    layer = _layer(tmp_path, 'over "vehicle" (\n    variants = {\n        string imu_mode = "fast"\n    }\n)\n{\n}\n')

    vehicle = _referenced_imu(tmp_path, metadata, contents, rate=None)

    assert _built_imu_rates(tmp_path, vehicle, layer) == [400.0]


def test_a_layer_that_deactivates_a_declaration_builds_nothing_for_it(tmp_path, warp_cpu):
    """A layer that deactivates a declaration builds nothing for it."""
    import nexus_uav._src.build.launch as L

    sensors = "".join(
        sv.prim(name, schema)
        for name, schema in (
            ("Imu", "NexusImuAPI"),
            ("Mag", "NexusMagAPI"),
            ("Baro", "NexusBaroAPI"),
            ("Gps", "NexusGpsAPI"),
        )
    )
    vehicle = sv.vehicle(tmp_path, sensors)
    layer = _layer(
        tmp_path,
        'over "vehicle"\n{\n    over "body"\n    {\n'
        '        over "Mag" (\n            active = false\n        )\n        {\n        }\n'
        "    }\n}\n",
    )
    launch = LaunchConfig.from_dict(
        {"vehicle": vehicle, "scene": sv.SCENE, "layer": str(layer), "preset": "sitl", "runtime": {"device": "cpu"}}
    )

    loop = L.build_from_launch(launch, preroll_timeout=10.0, components=Registry({"px4_sitl": Px4Fake}))
    built = [type(s).__name__ for s in loop.sensors]
    loop.close()

    assert built == ["ImuSensor", "BaroSensor", "GpsSensor"]


def test_the_receipt_records_the_layers_hash_beside_the_vehicle_assets(tmp_path):
    """The receipt records the layer's hash beside the vehicle asset's."""
    from nexus_uav._src.config import resolve

    vehicle = _local_vehicle(tmp_path, 'def Xform "vehicle"\n{\n}\n')
    layer = _layer(tmp_path, _IMU_RATE_500)
    before = hashlib.sha256(layer.read_bytes()).hexdigest()
    first = resolve(_layered(tmp_path, vehicle, layer), _catalog(tmp_path), cache_dir=tmp_path / "cache")
    layer.write_text(layer.read_text().replace("500", "750"))
    after = hashlib.sha256(layer.read_bytes()).hexdigest()
    second = resolve(_layered(tmp_path, vehicle, layer), _catalog(tmp_path), cache_dir=tmp_path / "cache")

    first_json, second_json = first.tested_config.to_json(), second.tested_config.to_json()
    assert (before in first_json, after in second_json, before in second_json) == (True, True, False)


def test_a_run_with_no_layer_builds_and_records_as_today(tmp_path, monkeypatch, warp_cpu):
    """A run of ``astro_max_base`` with ``preset="sitl"`` builds PX4, all four sensors, and ``Px4Fake``."""
    import nexus_uav._src.build.launch as L

    monkeypatch.delenv("NEXUS_ASSET_CACHE", raising=False)  # the shipped vehicle comes from the checkout's own cache
    monkeypatch.chdir(tmp_path)  # no project catalog: only the bundled one
    launch = LaunchConfig.from_dict(
        {"vehicle": "astro_max_base", "scene": "empty", "preset": "sitl", "runtime": {"device": "cpu"}}
    )

    loop = L.build_from_launch(launch, preroll_timeout=10.0, components=Registry({"px4_sitl": Px4Fake}))
    built = (
        type(loop.controllers[0]).__name__,
        [type(s).__name__ for s in loop.sensors],
        [type(p).__name__ for p in loop.peers if isinstance(p, Px4Fake)],
    )
    loop.close()
    receipt = loop.settings
    recorded = {k: receipt[k] for k in ("vehicle", "layer", "scene", "scene_start")}
    (peer,) = [d for d in receipt["declarations"] if d["schema"] == "px4_sitl"]

    assert (built, recorded, peer["values"]) == (
        ("Px4MavlinkController", ["ImuSensor", "MagSensor", "BaroSensor", "GpsSensor"], ["Px4Fake"]),
        {"vehicle": "astro_max_base", "layer": None, "scene": "empty", "scene_start": None},
        {"airframe": "astro_max"},
    )


def _px4_run(tmp_path, device: str):
    """Build the Pure Plant fixture vehicle with ``preset="sitl"`` and ``Px4Fake``."""
    import nexus_uav._src.build.launch as L

    launch = LaunchConfig.from_dict(
        {"vehicle": sv.vehicle(tmp_path), "scene": sv.SCENE, "preset": "sitl", "runtime": {"device": device}}
    )
    loop = L.build_from_launch(launch, preroll_timeout=10.0, components=Registry({"px4_sitl": Px4Fake}))
    return loop, loop.settings


def test_a_px4_runs_receipt_carries_no_substeps_determinism_or_sensors(tmp_path, warp_cpu):
    """A PX4 run's receipt carries no `substeps`, no `determinism` and no `sensors`.

    Given a launch of the fixture vehicle in the fixture scene on the PX4 fake, when the run builds and a caller reads
    its receipt as JSON, then `runtime` holds exactly `device`, `seed`, `dt`, `max_steps`, `rtf`, `solver`,
    `clean` and `exchange_timeout`, and the receipt has no `sensors` key.
    """
    loop, receipt = _px4_run(tmp_path, "cpu")
    loop.close()

    assert (sorted(receipt["runtime"]), "sensors" in receipt) == (
        ["clean", "device", "dt", "exchange_timeout", "max_steps", "rtf", "seed", "solver"],
        False,
    )


def test_the_receipt_of_a_run_on_auto_records_the_device_the_run_picked(tmp_path, warp_cpu):
    """The receipt of a run on `auto` records the device the run picked, never `auto`.

    Given a launch on `runtime.device: auto` on the PX4 fake, when the run builds, then its receipt's
    `runtime.device` is `cuda` on a box with CUDA and `cpu` on a box without, the same kind as the Warp
    device the loop runs on.
    """
    import warp as wp

    loop, receipt = _px4_run(tmp_path, "auto")
    ran_on = "cuda" if loop.physics.model.device.is_cuda else "cpu"
    loop.close()

    box = "cuda" if wp.is_cuda_available() else "cpu"
    assert (receipt["runtime"]["device"], ran_on) == (box, box)


def test_a_run_on_an_explicit_cpu_runs_on_the_cpu_and_records_cpu(tmp_path, warp_cpu):
    """A run on an explicit `cpu` still runs on the CPU and records `cpu`.

    Given a launch on `runtime.device: cpu` on the PX4 fake, on a box with or without CUDA, when the run
    builds, then the loop's Warp device is `cpu` and the receipt's `runtime.device` is `cpu`.
    """
    loop, receipt = _px4_run(tmp_path, "cpu")
    ran_on = str(loop.physics.model.device)
    loop.close()

    assert (ran_on, receipt["runtime"]["device"]) == ("cpu", "cpu")


def test_a_px4_run_steps_the_physics_once_per_control_tick(tmp_path, warp_cpu, caplog):
    """A PX4 run still steps the physics once per control tick.

    Given a launch of the fixture vehicle in the fixture scene on the PX4 fake, when the run builds and ticks five
    times, then every tick runs, and the stage plan the run logs at its first tick, the ring every tick
    runs, names the physics `step` stage once, so the five ticks step the physics five times.
    """
    loop, _ = _px4_run(tmp_path, "cpu")
    with caplog.at_level(logging.INFO, logger="nexus"):
        ticked = [loop.step() for _ in range(5)]
    loop.close()

    plans = [r.getMessage() for r in caplog.records if r.getMessage().startswith("stage plan:")]
    steps_per_tick = [len(re.findall(r"\bstep\b", plan)) for plan in plans]
    assert (ticked, steps_per_tick) == ([True] * 5, [1])


def test_a_px4_run_takes_no_estimator_stage(tmp_path, warp_cpu, caplog):
    """A PX4 run takes no estimator stage.

    Given the fixture vehicle, which declares no sensor, on the PX4 fake, when the run takes its first tick, then
    its logged stage plan holds PX4's `truth` and `exchange` host stages between the device segments, with no
    estimator stage.
    """
    loop, _ = _px4_run(tmp_path, "cpu")
    with caplog.at_level(logging.INFO, logger="nexus"):
        loop.step()
    loop.close()

    plans = [r.getMessage() for r in caplog.records if r.getMessage().startswith("stage plan:")]
    assert plans == [
        "stage plan: eager(clock -> clear -> esc_current -> esc -> esc_current -> esc -> esc_current -> esc -> esc_current -> esc -> motor -> motor -> motor -> motor -> propeller -> propeller -> propeller -> propeller -> step -> state) host(truth) host(exchange) "
        "eager(record)"
    ]


def test_a_layer_path_that_does_not_exist_fails_before_any_peer_starts(tmp_path, daemon):
    """A layer path that doesn't exist fails before any peer starts.

    Given a layer path with no file behind it, when the run builds, then it raises
    `FileNotFoundError` naming the path, and no peer has started.
    """
    import nexus_uav._src.build.launch as L

    missing = tmp_path / "no_such_layer.usda"
    launch = _layered(tmp_path, _local_vehicle(tmp_path, 'def Xform "vehicle"\n{\n}\n'), missing).set_preset("sitl")

    with pytest.raises(FileNotFoundError) as err:
        L.build_from_launch(launch, catalog=_catalog(tmp_path), cache_dir=tmp_path / "cache")

    assert (str(missing) in str(err.value), daemon) == (True, [])


@pytest.mark.parametrize("flag", ["log", "view"])
def test_build_from_launch_rejects_custom_sink_combined_with_log_or_view(tmp_path, daemon, flag):
    """Passing a custom sink together with output.log or output.view fails before any peer starts."""
    import nexus_uav._src.build.launch as L

    lc = (
        LaunchConfig()
        .set_vehicle(_local_vehicle(tmp_path, 'def Xform "vehicle"\n{\n}\n'))
        .set_scene("empty")
        .set_preset("sitl")
    )
    setattr(lc.output, flag, True)

    with pytest.raises(ValueError, match="sink"):
        L.build_from_launch(lc, catalog=_catalog(tmp_path), cache_dir=tmp_path / "cache", sink=object())

    assert daemon == []


def test_build_context_device_resolves_auto_cfg_override_and_required(tmp_path, monkeypatch, warp_cpu):
    """``BuildContext.device`` receives resolved ``"cpu"`` or ``"cuda"``, never ``"auto"`` or ``None``."""
    import warp as wp

    import nexus_uav._src.build.launch as L
    from nexus_uav._src.build.assembly import build_scenario
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.physics import VehicleUsd
    from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake

    seen: list[str | None] = []

    class _SpyPeer:
        name = "radio"
        clock = "on_request"

        def bind_run(self, ctx):
            seen.append(ctx.device)
            return self

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    # Case 1: launch.runtime.device="auto" without CUDA resolves to "cpu" (never "auto").
    monkeypatch.setattr(wp, "is_cuda_available", lambda: False)
    veh = sv.vehicle(tmp_path)
    lc = LaunchConfig.from_dict({"vehicle": veh, "scene": sv.SCENE, "runtime": {"device": "auto"}})
    loop = L.build_from_launch(
        lc, extra_components=[sv.Controller()], peer_instances=[_SpyPeer()], run_dir=tmp_path / "run_auto"
    )
    loop.close()

    # Case 2: explicit cfg force_cpu=True overrides CUDA detection to "cpu" in context and receipt.
    monkeypatch.setattr(wp, "is_cuda_available", lambda: True)
    cfg_cpu = build_scenario()
    cfg_cpu["physics"]["force_cpu"] = True
    loop = L.build_from_launch(
        lc,
        cfg=cfg_cpu,
        extra_components=[sv.Controller()],
        peer_instances=[_SpyPeer()],
        run_dir=tmp_path / "run_cfg",
    )
    receipt_device = loop.settings["runtime"]["device"]
    loop.close()
    assert receipt_device == "cpu"

    # Case 3: required() resolves "cuda" when CUDA is available and force_cpu is False, else "cpu".
    cam_dir = tmp_path / "cam"
    cam_dir.mkdir()
    cam_veh = sv.vehicle(
        cam_dir,
        sv.prim(
            "Cam", "NexusCameraAPI", "int nexus:width = 8\nint nexus:height = 6\nfloat nexus:rate = 25", kind="Camera"
        ),
    )
    req_devices: list[str | None] = []

    class _SpyRender(RenderStageFake):
        @classmethod
        def from_usd(cls, ctx, attrs):
            req_devices.append(ctx.device)
            return super().from_usd(ctx, attrs)

    vusd = VehicleUsd({"usd_path": cam_veh})
    for has_cuda, expected in ((True, "cuda"), (False, "cpu")):
        monkeypatch.setattr(wp, "is_cuda_available", lambda flag=has_cuda: flag)
        cfg = build_scenario()
        cfg["physics"]["force_cpu"] = False
        _, started = L.required(vusd, cfg, components=Registry({"ovrtx": _SpyRender}))
        for item in started:
            item.stop()
        assert req_devices[-1] == expected

    assert seen == ["cpu", "cpu"]
