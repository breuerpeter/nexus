"""Preset wiring in ``build_from_launch``: controllers, peers, kwargs, pin tiers, pre-loaded catalogs, and sinks."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest
import warp as wp

import nexus_uav as nx
import nexus_uav._src.build.launch as L
from nexus_uav._src.config import LaunchConfig, load_catalog
from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.peers import Peer
from tests.usd import sensor_vehicle as sv

pytestmark = [pytest.mark.usefixtures("warp_cpu")]


def _pure_physical_vehicle(tmp_path: Path, name: str = "pure_quad.usda") -> Path:
    """Write a Pure Plant quadrotor Universal Scene Description (USD) file over ``fixture_vehicle.usda``."""
    path = tmp_path / name
    path.write_text(
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "vehicle"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        f"    subLayers = [@{sv.BASE.resolve()}@]\n"
        ")\n\n"
        'over "vehicle"\n'
        "{\n"
        "}\n"
    )
    return path


class _PresetTestController(Component):
    """Stand-in controller recording kwargs forwarded from ``PresetController.kwargs``."""

    role = "controller"
    name = "preset_ctrl"
    built_kwargs: ClassVar[list[dict]] = []

    def __init__(self, **kwargs):
        self.kwargs = dict(kwargs)
        type(self).built_kwargs.append(dict(kwargs))
        self.controls = Signal("controls", wp.float32, shape=(1, 16))

    @classmethod
    def from_usd(cls, ctx, attrs):
        return cls(**attrs)

    def stages(self):
        return [Stage("act", "host", lambda tick: None, writes=(self.controls,))]


class _PresetTestPeer(Peer):
    """Stand-in peer recording pin and kwargs forwarded from ``PresetPeer.kwargs`` and vehicle metadata."""

    name = "px4_sitl"
    clock = "stepped"
    built: ClassVar[list[dict]] = []
    vehicle_metadata_kwargs: ClassVar[dict[str, str]] = {"px4_airframe": "airframe"}

    def __init__(self, *, pin=None, **attrs):
        self.pin = pin
        self.attrs = dict(attrs)
        self._running = False
        type(self).built.append({"pin": pin, "attrs": dict(attrs)})

    @classmethod
    def check_pin(cls, pin):
        return pin

    @classmethod
    def from_usd(cls, ctx, attrs):
        return cls(pin=ctx.pin, **attrs)

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def alive(self) -> bool:
        return self._running


class _NoopSink:
    """Minimal recording sink for custom-sink conflict checks."""

    def on_start(self, *, settings=None, sensors=()):
        pass

    def write_block(self, histories, start, stop=None):
        pass

    def log_frame(self, path, frame, *, metadata=None):
        pass

    def on_stop(self, *, stats=None, sim_time=None):
        pass

    def artifacts(self):
        return {}


def test_pure_physical_vehicle_builds_and_runs_with_preset_controller_and_peer_kwargs(tmp_path, monkeypatch):
    """A pure physical vehicle with no controller or peer scope in its file builds and steps under a preset
    declaring a controller, a peer with kwargs, and vehicle ``px4_airframe`` metadata.
    """
    _PresetTestController.built_kwargs = []
    _PresetTestPeer.built = []
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        "  pure_quad:\n"
        f"    usd: {{ path: {str(veh)!r} }}\n"
        "    px4_airframe: iris_pure\n"
        "scenes:\n"
        "  flat:\n"
        f"    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  software_stack:\n"
        "    controllers:\n"
        "      - name: PresetCtrlAPI\n"
        "        kwargs: { gain: 2.5 }\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { mode: bench }\n"
        "    runtime:\n"
        "      device: cpu\n"
        "      max_steps: 2\n"
    )
    monkeypatch.chdir(proj)

    registry = Registry({"PresetCtrlAPI": _PresetTestController, "px4_sitl": _PresetTestPeer})
    launch = LaunchConfig(vehicle="pure_quad", scene="flat", preset="software_stack")
    loop = L.build_from_launch(launch, components=registry, run_dir=tmp_path / "run_pure")
    try:
        assert _PresetTestController.built_kwargs == [{"gain": 2.5}]
        assert len(_PresetTestPeer.built) == 1
        assert _PresetTestPeer.built[0]["attrs"] == {"mode": "bench", "airframe": "iris_pure"}
        assert len(loop.controllers) == 1
        assert loop.step() is True
    finally:
        loop.close()


def test_preset_with_unknown_controller_or_peer_name_fails_loudly(tmp_path, monkeypatch):
    """A typo in a preset controller or peer name raises ``ValueError`` before any peer starts."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  bad_ctrl:\n"
        "    controllers: [NoSuchControllerAPI]\n"
        "    runtime: { device: cpu }\n"
        "  bad_peer:\n"
        "    controllers: [PresetCtrlAPI]\n"
        "    peers:\n"
        "      no_such_peer: {}\n"
        "    runtime: { device: cpu }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"PresetCtrlAPI": _PresetTestController})

    with pytest.raises(ValueError, match=r"unknown controller 'NoSuchControllerAPI'"):
        L.build_from_launch(
            LaunchConfig(vehicle="pure_quad", scene="flat", preset="bad_ctrl"),
            components=reg,
            run_dir=tmp_path / "r1",
        )

    with pytest.raises(ValueError, match=r"unknown peer 'no_such_peer'"):
        L.build_from_launch(
            LaunchConfig(vehicle="pure_quad", scene="flat", preset="bad_peer"),
            components=reg,
            run_dir=tmp_path / "r2",
        )


def test_preset_peer_ref_preserves_origin_tier_below_project_pin_env_and_launch(tmp_path, monkeypatch, install_package):
    """A plugin preset's ``peer.ref`` stays at the plugin tier: project ``pins:``, ``NEXUS_PX4_SITL_REF``,
    and explicit ``Sim(peers=...)`` each beat it cleanly.
    """
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    veh = _pure_physical_vehicle(tmp_path)
    install_package(
        "acme_presets",
        {
            "nexus.catalog.yaml": (
                "presets:\n"
                "  acme_bench:\n"
                "    controllers: [PresetCtrlAPI]\n"
                "    peers:\n"
                "      px4_sitl: { ref: 'acme/px4@1111111111111111111111111111111111111111' }\n"
                "    runtime: { device: cpu }\n"
            )
        },
    )
    reg = Registry({"PresetCtrlAPI": _PresetTestController, "px4_sitl": _PresetTestPeer})

    # 1. With no project pin, env var, or launch override -> plugin preset ref wins and records plugin preset source.
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    monkeypatch.chdir(empty_dir)
    _PresetTestPeer.built = []
    loop1 = L.build_from_launch(
        LaunchConfig(vehicle=str(veh), scene=sv.SCENE, preset="acme_bench"),
        components=reg,
        run_dir=tmp_path / "r1",
    )
    loop1.close()
    pin1 = _PresetTestPeer.built[-1]["pin"]
    assert pin1.ref == "acme/px4@1111111111111111111111111111111111111111"
    assert "preset acme_bench (plugin acme_presets)" == pin1.source

    # 2. Project catalog `pins:` strictly beats the plugin preset ref.
    proj_dir = tmp_path / "proj_dir"
    proj_dir.mkdir()
    (proj_dir / "nexus.catalog.yaml").write_text(
        "pins:\n  px4_sitl: 'project/px4@2222222222222222222222222222222222222222'\n"
    )
    monkeypatch.chdir(proj_dir)
    _PresetTestPeer.built = []
    loop2 = L.build_from_launch(
        LaunchConfig(vehicle=str(veh), scene=sv.SCENE, preset="acme_bench"),
        components=reg,
        run_dir=tmp_path / "r2",
    )
    loop2.close()
    pin2 = _PresetTestPeer.built[-1]["pin"]
    assert pin2.ref == "project/px4@2222222222222222222222222222222222222222"
    assert pin2.source == str(proj_dir / "nexus.catalog.yaml")

    # 3. $NEXUS_PX4_SITL_REF beats both project pins and plugin preset refs.
    monkeypatch.setenv("NEXUS_PX4_SITL_REF", "env/px4@3333333333333333333333333333333333333333")
    _PresetTestPeer.built = []
    loop3 = L.build_from_launch(
        LaunchConfig(vehicle=str(veh), scene=sv.SCENE, preset="acme_bench"),
        components=reg,
        run_dir=tmp_path / "r3",
    )
    loop3.close()
    assert _PresetTestPeer.built[-1]["pin"].ref == "env/px4@3333333333333333333333333333333333333333"
    assert _PresetTestPeer.built[-1]["pin"].source == "NEXUS_PX4_SITL_REF"

    # 4. Explicit launch peer override beats env var, project pin, and plugin preset ref.
    _PresetTestPeer.built = []
    loop4 = L.build_from_launch(
        LaunchConfig(
            vehicle=str(veh),
            scene=sv.SCENE,
            preset="acme_bench",
            peers={"px4_sitl": "cli/px4@4444444444444444444444444444444444444444"},
        ),
        components=reg,
        run_dir=tmp_path / "r4",
    )
    loop4.close()
    assert _PresetTestPeer.built[-1]["pin"].ref == "cli/px4@4444444444444444444444444444444444444444"
    assert _PresetTestPeer.built[-1]["pin"].source == "launch"


@pytest.mark.xdist_group("px4_ports")
def test_preloaded_catalog_preserves_pins_identically_to_catalog_path(tmp_path, monkeypatch):
    """``build_from_launch(launch, catalog=load_catalog(path))`` resolves the exact same pins as ``launch.catalog=path``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)

    veh_dir = tmp_path / "v"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir)
    cat_file = tmp_path / "custom.catalog.yaml"
    cat_file.write_text("pins:\n  px4_sitl: 'custom/px4@5555555555555555555555555555555555555555'\n")

    reg = Registry({"px4": _PresetTestController, "px4_sitl": _PresetTestPeer})
    _PresetTestPeer.built = []
    loop_path = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="sitl", catalog=str(cat_file), runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_path",
    )
    loop_path.close()
    pin_by_path = _PresetTestPeer.built[-1]["pin"]

    _PresetTestPeer.built = []
    preloaded = load_catalog(cat_file)
    loop_preloaded = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="sitl", runtime={"device": "cpu"}),
        catalog=preloaded,
        components=reg,
        run_dir=tmp_path / "r_preloaded",
    )
    loop_preloaded.close()
    pin_by_catalog = _PresetTestPeer.built[-1]["pin"]

    assert pin_by_catalog == pin_by_path
    assert pin_by_catalog.ref == "custom/px4@5555555555555555555555555555555555555555"


def test_custom_sink_conflicts_with_preset_output_unless_explicitly_overridden(tmp_path, monkeypatch):
    """Passing a custom ``sink`` alongside a preset that enables ``output.view`` raises ``ValueError``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  viewer_mode:\n"
        "    controllers: [PresetCtrlAPI]\n"
        "    runtime: { device: cpu, rtf: 1.0 }\n"
        "    output: { view: true }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"PresetCtrlAPI": _PresetTestController})

    with pytest.raises(ValueError, match="custom sink"):
        with nx.Sim(
            "pure_quad", scene="flat", preset="viewer_mode", sink=_NoopSink(), registry=reg, run_dir=tmp_path / "r1"
        ):
            pass

    # Explicit view=False overrides the preset's view=True and lets the custom sink run cleanly.
    with nx.Sim(
        "pure_quad",
        scene="flat",
        preset="viewer_mode",
        view=False,
        sink=_NoopSink(),
        registry=reg,
        run_dir=tmp_path / "r2",
    ) as sim:
        assert sim.step() is True


def test_preset_peer_deduplicates_against_component_required_peer_and_links_configured_instance(tmp_path, monkeypatch):
    """A preset configuring a component-required peer (such as ``ovrtx``) builds and starts one shared instance
    carrying the preset kwargs and links the requiring component to that exact instance.
    """
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _SharedOvrtxPeer(Peer):
        name = "ovrtx"
        clock = "on_request"
        instances: ClassVar[list[_SharedOvrtxPeer]] = []

        def __init__(self, **attrs):
            self.attrs = dict(attrs)
            self.started = 0
            self._running = False
            type(self).instances.append(self)

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(**attrs)

        def start(self) -> None:
            self.started += 1
            self._running = True

        def stop(self) -> None:
            self._running = False

        def alive(self) -> bool:
            return self._running

    class _RequiringController(Component):
        role = "controller"
        name = "req_ctrl"
        requires: ClassVar[tuple[str, ...]] = ("ovrtx",)
        linked_peers: ClassVar[list[object]] = []

        def __init__(self, **kwargs):
            self.controls = Signal("controls", wp.float32, shape=(1, 16))

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(**attrs)

        def connect(self, links) -> None:
            type(self).linked_peers.append(links["ovrtx"])

        def stages(self):
            return [Stage("act", "host", lambda tick: None, writes=(self.controls,))]

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  rtx_tuned:\n"
        "    controllers: [ReqCtrlAPI]\n"
        "    peers:\n"
        "      ovrtx:\n"
        "        kwargs: { custom_opt: 42 }\n"
    )
    monkeypatch.chdir(proj)
    _SharedOvrtxPeer.instances = []
    _RequiringController.linked_peers = []
    reg = Registry({"ReqCtrlAPI": _RequiringController, "ovrtx": _SharedOvrtxPeer})

    with nx.Sim(
        "pure_quad", scene="flat", preset="rtx_tuned", device="cpu", registry=reg, run_dir=tmp_path / "run_dedup"
    ) as sim:
        assert sim.step() is True

    assert len(_SharedOvrtxPeer.instances) == 1
    only = _SharedOvrtxPeer.instances[0]
    assert only.started == 1
    assert only.attrs == {"custom_opt": 42}
    assert _RequiringController.linked_peers == [only]


def test_peer_owned_vehicle_metadata_fills_unset_preset_kwargs_without_overwriting_explicit_values(
    tmp_path, monkeypatch
):
    """``Peer.vehicle_metadata_kwargs`` fills unset airframes on preset peers while keeping explicit preset values."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  meta_quad:\n    usd: {{ path: {str(veh)!r} }}\n    px4_airframe: quad_from_meta\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  unset_airframe:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl: {}\n"
        "  explicit_airframe:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { airframe: preset_airframe }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"px4": _PresetTestController, "px4_sitl": _PresetTestPeer})

    _PresetTestPeer.built = []
    loop1 = L.build_from_launch(
        LaunchConfig(vehicle="meta_quad", scene="flat", preset="unset_airframe", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_meta_unset",
    )
    loop1.close()
    assert _PresetTestPeer.built[-1]["attrs"]["airframe"] == "quad_from_meta"

    _PresetTestPeer.built = []
    loop2 = L.build_from_launch(
        LaunchConfig(vehicle="meta_quad", scene="flat", preset="explicit_airframe", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_meta_explicit",
    )
    loop2.close()
    assert _PresetTestPeer.built[-1]["attrs"]["airframe"] == "preset_airframe"


@pytest.mark.xdist_group("px4_ports")
def test_installed_plugin_peer_name_override_beats_bundled_schema_in_preset_resolution(
    tmp_path, monkeypatch, install_package
):
    """An installed plugin registering ``peers={'px4_sitl': CustomPeer}`` overrides bundled ``NexusPx4SitlAPI``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    install_package(
        "custom_px4_pkg",
        {
            "impl.py": (
                "from nexus_uav._src.peers import Peer\n"
                "class CustomPx4Peer(Peer):\n"
                "    name = 'px4_sitl'\n"
                "    clock = 'stepped'\n"
                "    built = []\n"
                "    def __init__(self, *, pin=None, **attrs):\n"
                "        self.pin = pin\n"
                "        self.attrs = dict(attrs)\n"
                "        self._running = False\n"
                "        type(self).built.append(dict(attrs))\n"
                "    @classmethod\n"
                "    def check_pin(cls, pin):\n"
                "        return pin\n"
                "    @classmethod\n"
                "    def from_usd(cls, ctx, attrs):\n"
                "        return cls(pin=ctx.pin, **attrs)\n"
                "    def start(self):\n"
                "        self._running = True\n"
                "    def stop(self):\n"
                "        self._running = False\n"
                "    def alive(self):\n"
                "        return self._running\n"
            ),
        },
        catalog=None,
        peers={"px4_sitl": "custom_px4_pkg.impl:CustomPx4Peer"},
    )

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  use_custom_px4:\n"
        "    controllers: [PresetCtrlAPI]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { tag: from_plugin }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"PresetCtrlAPI": _PresetTestController})
    loop = L.build_from_launch(
        LaunchConfig(vehicle="pure_quad", scene="flat", preset="use_custom_px4", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_plugin_peer",
    )
    loop.close()

    import custom_px4_pkg.impl as custom_mod

    assert custom_mod.CustomPx4Peer.built == [{"tag": "from_plugin"}]


def test_plugin_pin_collides_with_different_plugins_preset_peer_ref_while_same_plugin_allows_override(
    tmp_path, monkeypatch, install_package
):
    """Plugin A's ``pins`` and Plugin B's selected preset ``ref`` collide at the plugin tier; same plugin succeeds."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)

    veh_dir = tmp_path / "v_col"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir)

    install_package(
        "plugin_a",
        catalog=None,
        pins={"px4_sitl": "acme/a@1111111111111111111111111111111111111111"},
        presets={
            "a_preset": {
                "controllers": ["px4"],
                "peers": {"px4_sitl": {"ref": "acme/a_preset@2222222222222222222222222222222222222222"}},
            }
        },
    )
    install_package(
        "plugin_b",
        catalog=None,
        presets={
            "b_preset": {
                "controllers": ["px4"],
                "peers": {"px4_sitl": {"ref": "acme/b_preset@3333333333333333333333333333333333333333"}},
            }
        },
    )
    reg = Registry({"px4": _PresetTestController, "px4_sitl": _PresetTestPeer})

    # Same plugin (plugin_a) overriding its own pin via its own preset succeeds.
    _PresetTestPeer.built = []
    loop_same = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="a_preset", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_same_plugin",
    )
    loop_same.close()
    assert _PresetTestPeer.built[-1]["pin"].ref == "acme/a_preset@2222222222222222222222222222222222222222"

    # Cross-plugin collision (plugin_a pins.px4_sitl and plugin_b b_preset ref) fails loudly.
    with pytest.raises(ValueError, match=r"peer 'px4_sitl'.*plugin_a.*plugin_b"):
        L.build_from_launch(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="b_preset", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_cross_plugin",
        )


@pytest.mark.xdist_group("px4_ports")
def test_preloaded_catalog_pins_stay_in_memory_after_disk_yaml_mutates(tmp_path, monkeypatch):
    """Overwriting a catalog YAML on disk after ``load_catalog(path)`` never changes pins of the loaded catalog."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)

    veh_dir = tmp_path / "v_mem"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir)
    cat_file = tmp_path / "mem.catalog.yaml"
    cat_file.write_text("pins:\n  px4_sitl: 'initial/px4@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'\n")

    preloaded = load_catalog(cat_file)
    # Mutate the YAML file on disk after loading.
    cat_file.write_text("pins:\n  px4_sitl: 'mutated/px4@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'\n")

    reg = Registry({"px4": _PresetTestController, "px4_sitl": _PresetTestPeer})
    _PresetTestPeer.built = []
    loop = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="sitl", runtime={"device": "cpu"}),
        catalog=preloaded,
        components=reg,
        run_dir=tmp_path / "r_mem",
    )
    loop.close()
    assert _PresetTestPeer.built[-1]["pin"].ref == "initial/px4@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def test_preset_peer_kwargs_apply_alongside_vehicle_metadata(tmp_path, monkeypatch):
    """Preset peer ``kwargs`` apply cleanly and merge with unset catalog vehicle metadata."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh)!r} }}\n    px4_airframe: astro_max\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  px4_with_kwargs:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { params: ['UXRCE_DDS_SYNCT=0', 'MPC_Z=1'] }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"px4": _PresetTestController, "px4_sitl": _PresetTestPeer})
    _PresetTestPeer.built = []
    loop = L.build_from_launch(
        LaunchConfig(
            vehicle="px4_quad",
            scene="flat",
            preset="px4_with_kwargs",
            runtime={"device": "cpu"},
        ),
        components=reg,
        run_dir=tmp_path / "r_ov",
    )
    loop.close()
    built_attrs = _PresetTestPeer.built[-1]["attrs"]
    assert list(built_attrs["params"]) == ["UXRCE_DDS_SYNCT=0", "MPC_Z=1"]
    assert built_attrs["airframe"] == "astro_max"


def test_nested_mapping_kwargs_serialize_recursively_into_receipt_declarations(tmp_path, monkeypatch):
    """Nested dicts in preset component kwargs keep keys and values in ``TestedConfig.declarations``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  gains_v1:\n"
        "    controllers:\n"
        "      - name: PresetCtrlAPI\n"
        "        kwargs: { gains: { kp: 1.0, kd: 2.0 } }\n"
        "  gains_v2:\n"
        "    controllers:\n"
        "      - name: PresetCtrlAPI\n"
        "        kwargs: { gains: { kp: 3.0, kd: 2.0 } }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"PresetCtrlAPI": _PresetTestController})

    loop1 = L.build_from_launch(
        LaunchConfig(vehicle="pure_quad", scene="flat", preset="gains_v1", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_g1",
    )
    decls1 = loop1.settings["declarations"]
    loop1.close()

    loop2 = L.build_from_launch(
        LaunchConfig(vehicle="pure_quad", scene="flat", preset="gains_v2", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_g2",
    )
    decls2 = loop2.settings["declarations"]
    loop2.close()

    ctrl1 = next(d for d in decls1 if d["schema"] == "PresetCtrlAPI")
    ctrl2 = next(d for d in decls2 if d["schema"] == "PresetCtrlAPI")
    assert ctrl1["values"]["gains"] == {"kp": 1.0, "kd": 2.0}
    assert ctrl2["values"]["gains"] == {"kp": 3.0, "kd": 2.0}
    assert decls1 != decls2


def test_plugin_peer_override_receives_preset_kwargs_and_vehicle_metadata(tmp_path, monkeypatch, install_package):
    """An installed plugin registering ``peers={'px4_sitl': UpgradedPx4Peer}`` receives both metadata and preset kwargs."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    install_package(
        "usd_upgrade_px4",
        {
            "impl.py": (
                "from nexus_uav._src.peers import Peer\n"
                "class UpgradedPx4Peer(Peer):\n"
                "    name = 'px4_sitl'\n"
                "    clock = 'stepped'\n"
                "    vehicle_metadata_kwargs = {'px4_airframe': 'airframe'}\n"
                "    built = []\n"
                "    def __init__(self, *, pin=None, prim=None, **attrs):\n"
                "        self.pin = pin\n"
                "        self._running = False\n"
                "        type(self).built.append({'prim': prim, 'attrs': dict(attrs)})\n"
                "    @classmethod\n"
                "    def check_pin(cls, pin):\n"
                "        return pin\n"
                "    @classmethod\n"
                "    def from_usd(cls, ctx, attrs):\n"
                "        return cls(pin=ctx.pin, prim=ctx.prim_path, **attrs)\n"
                "    def start(self):\n"
                "        self._running = True\n"
                "    def stop(self):\n"
                "        self._running = False\n"
                "    def alive(self):\n"
                "        return self._running\n"
            ),
        },
        catalog=None,
        peers={"px4_sitl": "usd_upgrade_px4.impl:UpgradedPx4Peer"},
    )

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh)!r} }}\n    px4_airframe: astro_max\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  tuned:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { extra_flag: true }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"px4": _PresetTestController})

    loop = L.build_from_launch(
        LaunchConfig(vehicle="px4_quad", scene="flat", preset="tuned", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_usd_upgrade",
    )
    loop.close()

    import usd_upgrade_px4.impl as up_mod

    assert len(up_mod.UpgradedPx4Peer.built) == 1
    assert up_mod.UpgradedPx4Peer.built[0]["attrs"]["airframe"] == "astro_max"
    assert up_mod.UpgradedPx4Peer.built[0]["attrs"]["extra_flag"] is True


def test_competing_plugin_pin_and_preset_ref_collide_even_when_primary_ref_strings_match(
    tmp_path, monkeypatch, install_package
):
    """Plugin A pinning a peer and Plugin B's preset specifying the same primary ref still fail as a collision."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)

    veh_dir = tmp_path / "v_same_ref"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir)
    shared_ref = "acme/px4@1111111111111111111111111111111111111111"

    install_package(
        "pin_owner_a",
        catalog=None,
        pins={"px4_sitl": {"ref": shared_ref, "artifacts": {"extra": "https://example.invalid/a.tgz@abcd"}}},
    )
    install_package(
        "preset_owner_b",
        catalog=None,
        presets={
            "shared_ref_preset": {
                "controllers": ["px4"],
                "peers": {"px4_sitl": {"ref": shared_ref}},
            }
        },
    )
    reg = Registry({"px4": _PresetTestController, "px4_sitl": _PresetTestPeer})

    with pytest.raises(ValueError, match=r"peer 'px4_sitl'.*pin_owner_a.*preset_owner_b"):
        L.build_from_launch(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="shared_ref_preset", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_same_ref_collision",
        )


@pytest.mark.xdist_group("px4_ports")
def test_native_backend_preset_instance_probe_avoids_docker_client(tmp_path, monkeypatch):
    """A preset with ``px4_sitl.kwargs.backend: native`` probes native ports via ``instance_free_for`` without Docker."""
    from nexus_uav._src.peers import containers
    from nexus_uav._src.peers.px4_sitl import native, runner

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv(native.BACKEND_ENV, raising=False)
    monkeypatch.setattr(containers, "client", lambda: pytest.fail("native backend probe must not contact Docker"))
    monkeypatch.setattr(native, "native_lock_free", lambda inst: True)

    probe = L._instance_probe(
        L.PeerSpec(
            "/vehicle/PresetPeer_px4_sitl", "px4_sitl", runner.Px4Sitl, {"airframe": "quad", "backend": "native"}
        )
    )
    assert callable(probe.instance_free)
    assert isinstance(probe.instance_free(0), bool)


def test_preset_cannot_turn_off_component_required_peer(tmp_path, monkeypatch):
    """Setting ``peers: {ovrtx: null}`` in a preset fails loudly when a component requires ``ovrtx``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _DummyOvrtx(Peer):
        name = "ovrtx"
        clock = "on_request"

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _ReqOvrtxController(Component):
        role = "controller"
        name = "req_ovrtx_ctrl"
        requires: ClassVar[tuple[str, ...]] = ("ovrtx",)

        def __init__(self, **kwargs):
            self.controls = Signal("controls", wp.float32, shape=(1, 16))

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(**attrs)

        def stages(self):
            return [Stage("act", "host", lambda tick: None, writes=(self.controls,))]

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  no_rtx:\n"
        "    controllers: [ReqOvrtxCtrlAPI]\n"
        "    peers:\n"
        "      ovrtx: null\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"ReqOvrtxCtrlAPI": _ReqOvrtxController, "ovrtx": _DummyOvrtx})

    with pytest.raises(ValueError, match="cannot disable required peer 'ovrtx'"):
        L.build_from_launch(
            LaunchConfig(vehicle="pure_quad", scene="flat", preset="no_rtx", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_no_rtx",
        )


def test_shared_required_and_preset_peer_preserves_deferred_pass_two_startup(tmp_path, monkeypatch):
    """A shared required and preset-configured peer with ``set_peer_ports`` defers startup to pass two and
    receives live sibling ports before ``start()`` runs.
    """
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    events: list[tuple[str, object]] = []

    class _SiblingPeer(Peer):
        name = "sibling_srv"
        clock = "on_request"
        static_ports = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def ports(self) -> dict[str, dict[str, object]]:
            return {"sibling_api": {"protocol": "tcp", "host": "127.0.0.1", "port": 19123}}

        def start(self) -> None:
            self._running = True

        def stop(self) -> None:
            self._running = False

        def alive(self) -> bool:
            return getattr(self, "_running", False)

    class _DeferredRequiredPeer(Peer):
        name = "deferred_req"
        clock = "on_request"
        instances: ClassVar[list[_DeferredRequiredPeer]] = []

        def __init__(self, **attrs):
            self.attrs = dict(attrs)
            self.received_ports: dict | None = None
            self._running = False
            type(self).instances.append(self)

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(**attrs)

        def set_peer_ports(self, ports) -> None:
            self.received_ports = dict(ports)
            events.append(("set_peer_ports", dict(ports)))

        def start(self) -> None:
            events.append(("start", self.received_ports is not None))
            self._running = True

        def stop(self) -> None:
            self._running = False

        def alive(self) -> bool:
            return self._running

    class _ClientController(Component):
        role = "controller"
        name = "client_ctrl"
        requires: ClassVar[tuple[str, ...]] = ("deferred_req",)
        linked: ClassVar[list[object]] = []

        def __init__(self, **kwargs):
            self.controls = Signal("controls", wp.float32, shape=(1, 16))

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(**attrs)

        def connect(self, links) -> None:
            type(self).linked.append(links["deferred_req"])

        def stages(self):
            return [Stage("act", "host", lambda tick: None, writes=(self.controls,))]

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  deferred_stack:\n"
        "    controllers: [ClientCtrlAPI]\n"
        "    peers:\n"
        "      sibling_srv: {}\n"
        "      deferred_req:\n"
        "        kwargs: { mode: tuned }\n"
    )
    monkeypatch.chdir(proj)
    _DeferredRequiredPeer.instances = []
    _ClientController.linked = []
    reg = Registry(
        {
            "ClientCtrlAPI": _ClientController,
            "sibling_srv": _SiblingPeer,
            "deferred_req": _DeferredRequiredPeer,
        }
    )

    with nx.Sim(
        "pure_quad", scene="flat", preset="deferred_stack", device="cpu", registry=reg, run_dir=tmp_path / "r_pass2"
    ) as sim:
        # Before start(), deferred pass-two peer must not have started yet.
        assert len(_DeferredRequiredPeer.instances) == 1
        peer = _DeferredRequiredPeer.instances[0]
        assert peer.attrs == {"mode": "tuned"}
        assert peer.alive() is False
        sim.start()
        assert sim.step() is True
        assert peer.alive() is True
        assert peer.received_ports is not None and "sibling_api" in peer.received_ports
        assert [ev[0] for ev in events] == ["set_peer_ports", "start"]
        assert events[1][1] is True
        assert _ClientController.linked == [peer]


def test_unknown_disabled_preset_peer_and_component_schema_fail_loudly(tmp_path, monkeypatch):
    """Typos such as ``px4_silt: null`` or component schemas in ``preset.peers`` fail loudly instead of silently dropping."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  typo_disable:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_silt: null\n"
        "  component_disable:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      NexusImuAPI: null\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"px4": _PresetTestController})

    with pytest.raises(ValueError, match="unknown peer 'px4_silt'"):
        L.build_from_launch(
            LaunchConfig(vehicle="pure_quad", scene="flat", preset="typo_disable", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_typo",
        )
    with pytest.raises(ValueError, match=r"NexusImuAPI.*expected a Peer class"):
        L.build_from_launch(
            LaunchConfig(vehicle="pure_quad", scene="flat", preset="component_disable", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_comp",
        )


def test_sim_explicit_max_steps_none_clears_preset_cap(tmp_path, monkeypatch):
    """Passing ``max_steps=None`` explicitly to ``Sim(..., preset=...)`` removes the preset's ``max_steps`` cap."""
    from nexus_uav._src.config.resolve import resolve

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  capped:\n"
        "    runtime: { max_steps: 250 }\n"
    )
    monkeypatch.chdir(proj)

    sim_default = nx.Sim("pure_quad", scene="flat", preset="capped", device="cpu")
    assert "max_steps" not in sim_default._launch.runtime.model_fields_set
    assert resolve(sim_default._launch, fetch=False).tested_config.runtime.max_steps == 250

    sim_uncapped = nx.Sim("pure_quad", scene="flat", preset="capped", device="cpu", max_steps=None)
    assert "max_steps" in sim_uncapped._launch.runtime.model_fields_set
    assert resolve(sim_uncapped._launch, fetch=False).tested_config.runtime.max_steps is None


@pytest.mark.xdist_group("px4_ports")
def test_preset_forbids_serial_backend_and_ptrace_peer_kwargs(tmp_path, monkeypatch):
    """Presets can't pass restricted ``serial``, ``backend``, or ``ptrace`` keywords to peers."""
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  bad_serial:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { serial: { evil: '/etc/shadow' } }\n"
        "  bad_backend:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { backend: 'native' }\n"
        "  bad_ptrace:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { ptrace: true }\n"
    )
    monkeypatch.chdir(proj)

    # The builder blocks generic 'serial' even on custom peers before from_usd executes.
    constructed: list[dict] = []

    class _GuardedPeer(_PresetTestPeer):
        @classmethod
        def from_usd(cls, ctx, attrs):
            constructed.append(dict(attrs))
            return super().from_usd(ctx, attrs)

    reg_fake = Registry({"px4": _PresetTestController, "px4_sitl": _GuardedPeer})
    with pytest.raises(ValueError, match=r"restricted keyword.*'serial'"):
        L.build_from_launch(
            LaunchConfig(vehicle="pure_quad", scene="flat", preset="bad_serial", runtime={"device": "cpu"}),
            components=reg_fake,
            run_dir=tmp_path / "r_serial",
        )
    assert constructed == []

    # Px4Sitl forbids backend, ptrace, and serial in presets before constructing the peer.
    reg_px4 = Registry({"px4": _PresetTestController, "px4_sitl": Px4Sitl})
    for preset_name, kw_name in (("bad_backend", "backend"), ("bad_ptrace", "ptrace"), ("bad_serial", "serial")):
        with pytest.raises(ValueError, match=rf"restricted keyword.*'{kw_name}'"):
            L.build_from_launch(
                LaunchConfig(vehicle="pure_quad", scene="flat", preset=preset_name, runtime={"device": "cpu"}),
                components=reg_px4,
                run_dir=tmp_path / f"r_{preset_name}",
            )


def test_component_required_peer_resolves_by_canonical_name_and_preserves_link_name(tmp_path, monkeypatch):
    """A component requiring ``app_container`` resolves ``app_container`` and receives ``links['app_container']``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _AppPeerFake(Peer):
        name = "app_container"
        clock = "on_request"
        built: ClassVar[list[_AppPeerFake]] = []

        @classmethod
        def from_usd(cls, ctx, attrs):
            obj = cls()
            cls.built.append(obj)
            return obj

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _AppClientController(_PresetTestController):
        requires = ("app_container",)
        received_links: ClassVar[list[dict]] = []

        def connect(self, links) -> None:
            type(self).received_links.append(dict(links))

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  app_stack:\n"
        "    controllers: [AppClientCtrlAPI]\n"
        "    peers:\n"
        "      app_container: {}\n"
    )
    monkeypatch.chdir(proj)
    _AppPeerFake.built = []
    _AppClientController.received_links = []
    reg = Registry({"AppClientCtrlAPI": _AppClientController, "app_container": _AppPeerFake})

    with nx.Sim(
        "pure_quad", scene="flat", preset="app_stack", device="cpu", registry=reg, run_dir=tmp_path / "r_req_alias"
    ) as sim:
        sim.start()
        assert len(_AppPeerFake.built) == 1
        assert _AppClientController.received_links == [{"app_container": _AppPeerFake.built[0]}]


def test_shared_required_pass2_peer_preserves_preset_declaration_order(tmp_path, monkeypatch):
    """A preset pass-two peer required by a component stays in preset declaration order behind earlier pass-two peers."""
    from nexus_uav._src.core.ports import PortMap

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    order: list[str] = []

    class _Pass2ServiceA(Peer):
        name = "companion"
        clock = "on_request"
        check_pin = staticmethod(lambda pin: pin)

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def __init__(self) -> None:
            self._up = False

        def set_peer_ports(self, ports) -> None:
            order.append("service_a:set_peer_ports")

        def ports(self) -> PortMap:
            return PortMap({"service_a": {"protocol": "tcp", "host": "127.0.0.1", "port": 18221}})

        def start(self) -> None:
            order.append("service_a:start")
            self._up = True

        def stop(self) -> None:
            self._up = False

        def alive(self) -> bool:
            return self._up

    class _Pass2ClientB(Peer):
        name = "app_container"
        clock = "on_request"
        seen_ports: ClassVar[list[dict]] = []

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def __init__(self) -> None:
            self._up = False

        def set_peer_ports(self, ports) -> None:
            order.append("client_b:set_peer_ports")
            type(self).seen_ports.append(dict(ports))

        def start(self) -> None:
            order.append("client_b:start")
            self._up = True

        def stop(self) -> None:
            self._up = False

        def alive(self) -> bool:
            return self._up

    class _ClientBController(_PresetTestController):
        requires = ("app_container",)

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  pure_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  ordered_pass2:\n"
        "    controllers: [ClientBCtrl]\n"
        "    peers:\n"
        "      companion: {}\n"
        "      app_container: {}\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry(
        {
            "ClientBCtrl": _ClientBController,
            "companion": _Pass2ServiceA,
            "app_container": _Pass2ClientB,
        }
    )
    _Pass2ClientB.seen_ports = []

    with nx.Sim(
        "pure_quad",
        scene="flat",
        preset="ordered_pass2",
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_pass2_order",
    ) as sim:
        sim.start()
        assert order == [
            "service_a:set_peer_ports",
            "service_a:start",
            "client_b:set_peer_ports",
            "client_b:start",
        ]
        assert len(_Pass2ClientB.seen_ports) == 1
        assert "service_a" in _Pass2ClientB.seen_ports[0]


def test_purely_required_peer_claims_instance_and_receives_vehicle_metadata(tmp_path, monkeypatch):
    """Purely component-required peers run instance probes, hold an instance lock, and receive vehicle metadata."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _XrceFake(Peer):
        name = "xrce_agent"
        clock = "on_request"
        internal_service = True
        check_pin = staticmethod(lambda pin: pin)
        seen_instances: ClassVar[list[int]] = []

        @staticmethod
        def instance_free(inst: int) -> bool:
            return inst != 0

        @classmethod
        def from_usd(cls, ctx, attrs):
            cls.seen_instances.append(ctx.run_instance)
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _Px4MetaFake(Peer):
        name = "px4_sitl"
        clock = "stepped"
        internal_service = True
        check_pin = staticmethod(lambda pin: pin)
        vehicle_metadata_kwargs: ClassVar[dict[str, str]] = {"px4_airframe": "airframe"}
        seen: ClassVar[list[tuple[int, dict]]] = []

        @classmethod
        def from_usd(cls, ctx, attrs):
            if not attrs.get("airframe"):
                raise ValueError("airframe is required")
            cls.seen.append((ctx.run_instance, dict(attrs)))
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _RequiringController(_PresetTestController):
        requires = ("xrce_agent", "px4_sitl")

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        "  iris_phys:\n"
        f"    usd: {{ path: {str(veh)!r} }}\n"
        "    px4_airframe: iris\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  req_only:\n"
        "    controllers: [ReqCtrlAPI]\n"
    )
    monkeypatch.chdir(proj)
    _XrceFake.seen_instances = []
    _Px4MetaFake.seen = []
    reg = Registry(
        {
            "ReqCtrlAPI": _RequiringController,
            "xrce_agent": _XrceFake,
            "px4_sitl": _Px4MetaFake,
        }
    )

    with nx.Sim(
        "iris_phys", scene="flat", preset="req_only", device="cpu", registry=reg, run_dir=tmp_path / "r_req_inst"
    ) as sim:
        sim.start()
        assert _XrceFake.seen_instances == [1]
        assert _Px4MetaFake.seen == [(1, {"airframe": "iris"})]
        assert (tmp_path / "instances" / "1.lock").exists()
        assert sim._orch is not None
        decls = {entry["prim"]: entry for entry in sim._orch.settings["declarations"]}
        assert "required:xrce_agent" in decls
        assert decls["required:xrce_agent"]["class"] == f"{_XrceFake.__module__}:{_XrceFake.__qualname__}"
        assert "required:px4_sitl" in decls
        assert decls["required:px4_sitl"]["class"] == f"{_Px4MetaFake.__module__}:{_Px4MetaFake.__qualname__}"
        assert decls["required:px4_sitl"]["values"] == {"airframe": "iris"}


def test_purely_required_peer_without_instance_free_claims_distinct_instances(tmp_path, monkeypatch):
    """Concurrent runs with a purely required peer defining no ``instance_free`` claim distinct instance locks."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _LockOnlyPeer(Peer):
        name = "lock_only"
        clock = "on_request"
        internal_service = True
        seen_instances: ClassVar[list[int]] = []

        @classmethod
        def from_usd(cls, ctx, attrs):
            cls.seen_instances.append(ctx.run_instance)
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _LockOnlyController(_PresetTestController):
        requires = ("lock_only",)

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  phys:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  lock_preset:\n"
        "    controllers: [LockCtrlAPI]\n"
    )
    monkeypatch.chdir(proj)
    _LockOnlyPeer.seen_instances = []
    reg = Registry({"LockCtrlAPI": _LockOnlyController, "lock_only": _LockOnlyPeer})

    with (
        nx.Sim(
            "phys", scene="flat", preset="lock_preset", device="cpu", registry=reg, run_dir=tmp_path / "r_lock_0"
        ) as sim0,
        nx.Sim(
            "phys", scene="flat", preset="lock_preset", device="cpu", registry=reg, run_dir=tmp_path / "r_lock_1"
        ) as sim1,
    ):
        sim0.start()
        sim1.start()
        assert _LockOnlyPeer.seen_instances == [0, 1]
        assert (tmp_path / "instances" / "0.lock").exists()
        assert (tmp_path / "instances" / "1.lock").exists()


def test_preset_controllers_preserve_multiple_same_class_instances_and_reject_ambiguous_usd_override(
    tmp_path, monkeypatch
):
    """Presets build every duplicate-class controller on a physical vehicle and reject ambiguous USD overrides."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _AxisController(Component):
        role = "controller"
        built: ClassVar[list[tuple[str, str]]] = []

        @classmethod
        def from_usd(cls, ctx, attrs):
            obj = cls(axis=str(attrs.get("axis", "default")), prim=ctx.prim_path)
            cls.built.append((ctx.prim_path, obj.axis))
            return obj

        def __init__(self, *, axis: str, prim: str) -> None:
            self.axis = axis
            self.prim = prim
            self.out = Signal(f"cmd_{axis}", object, record=False)

        def stages(self):
            return [Stage("act", "host", lambda tick: None, writes=(self.out,))]

    veh_phys = _pure_physical_vehicle(tmp_path, name="phys.usda")
    one_dir = tmp_path / "one_usd"
    one_dir.mkdir()
    veh_one_usd = sv.vehicle(one_dir, root=sv.prim("Controller", "StandInControllerAPI", kind="Scope"))
    two_dir = tmp_path / "two_usd"
    two_dir.mkdir()
    veh_two_usd = sv.vehicle(
        two_dir,
        root=sv.prim("FirstController", "StandInControllerAPI", kind="Scope")
        + sv.prim("SecondController", "StandInControllerAPI", kind="Scope"),
    )
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  phys:\n    usd: {{ path: {str(veh_phys)!r} }}\n"
        f"  one_usd:\n    usd: {{ path: {str(veh_one_usd)!r} }}\n"
        f"  two_usd:\n    usd: {{ path: {str(veh_two_usd)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  dual_axis:\n"
        "    controllers:\n"
        "      - name: AxisController\n"
        "        kwargs: { axis: roll }\n"
        "      - name: AxisController\n"
        "        kwargs: { axis: pitch }\n"
        "  single_axis:\n"
        "    controllers:\n"
        "      - name: AxisController\n"
        "        kwargs: { axis: yaw }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"AxisController": _AxisController, "StandInControllerAPI": _AxisController})

    # 1. Pure physical vehicle gets both roll and pitch instances with distinct prim paths.
    _AxisController.built = []
    loop = L.build_from_launch(
        LaunchConfig(vehicle="phys", scene="flat", preset="dual_axis", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_dual",
    )
    loop.close()
    assert [axis for _, axis in _AxisController.built] == ["roll", "pitch"]
    assert len({prim for prim, _ in _AxisController.built}) == 2

    # 2. Multi-entry preset against one existing USD controller of the same class raises loudly.
    with pytest.raises(
        ValueError,
        match=r"ambiguous controller 'AxisController'.*2 entry/entries.*1 matching controller",
    ):
        L.build_from_launch(
            LaunchConfig(vehicle="one_usd", scene="flat", preset="dual_axis", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_ambig_1",
        )

    # 3. Single-entry preset against two existing USD controllers of the same class raises loudly.
    with pytest.raises(
        ValueError,
        match=r"ambiguous controller 'AxisController'.*1 entry/entries.*2 matching controller",
    ):
        L.build_from_launch(
            LaunchConfig(vehicle="two_usd", scene="flat", preset="single_axis", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_ambig_2",
        )


def test_preset_with_two_peers_records_both_and_honors_turning_off_one(tmp_path, monkeypatch):
    """A preset listing two peers starts and records both, and turning off one keeps the other active."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    started: list[str] = []

    class _Px4PresetFake(Peer):
        name = "px4_sitl"
        clock = "stepped"
        check_pin = staticmethod(lambda pin: pin)

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            started.append("px4_sitl")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _XrcePresetFake(Peer):
        name = "xrce_agent"
        clock = "on_request"
        check_pin = staticmethod(lambda pin: pin)

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            started.append("xrce_agent")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    veh = _pure_physical_vehicle(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  phys:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  both_peers:\n"
        "    controllers: [CtrlAPI]\n"
        "    peers:\n"
        "      px4_sitl: {}\n"
        "      xrce_agent: {}\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"CtrlAPI": _PresetTestController, "px4_sitl": _Px4PresetFake, "xrce_agent": _XrcePresetFake})

    with nx.Sim(
        "phys",
        scene="flat",
        preset="both_peers",
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_both_peers",
    ) as sim:
        sim.start()
        assert set(started) == {"px4_sitl", "xrce_agent"}
        assert sim._orch is not None
        peer_schemas = {
            entry["schema"]
            for entry in sim._orch.settings["declarations"]
            if entry["schema"] in {"px4_sitl", "xrce_agent"}
        }
        assert peer_schemas == {"px4_sitl", "xrce_agent"}

    started.clear()
    with nx.Sim(
        "phys",
        scene="flat",
        preset="both_peers",
        peers={"xrce_agent": None},
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_one_peer_off",
    ) as sim2:
        sim2.start()
        assert started == ["px4_sitl"]


def test_preset_controller_populates_build_context_preset_kwargs_accurately(tmp_path, monkeypatch):
    """Preset controllers receive ``BuildContext.preset_kwargs`` for preset-supplied values only, excluding USD overrides."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    seen_synth: list[tuple[frozenset[str], dict[str, object]]] = []
    seen_existing: list[tuple[frozenset[str], dict[str, object]]] = []

    class _SynthCtrl(sv.HostController):
        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_synth.append((ctx.preset_kwargs, dict(attrs)))
            return cls()

    class _ExistingCtrl(sv.HostController):
        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_existing.append((ctx.preset_kwargs, dict(attrs)))
            return cls()

    # 1. Pure physical vehicle with a synthesized preset controller supplying gain=2.5.
    proj = tmp_path / "proj"
    proj.mkdir()
    phys_veh = str(_pure_physical_vehicle(proj))
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  synth:\n"
        "    controllers:\n"
        "      - name: synth_ctrl\n"
        "        kwargs: { gain: 2.5 }\n"
        "  override_existing:\n"
        "    controllers:\n"
        "      - name: NexusGimbalControllerAPI\n"
        "        kwargs: { attitude_gain: 9.0, rate_limit: 4.5 }\n"
    )
    monkeypatch.chdir(proj)
    reg = sv.components(synth_ctrl=_SynthCtrl, NexusGimbalControllerAPI=_ExistingCtrl)
    with nx.Sim(
        phys_veh,
        scene=sv.SCENE,
        preset="synth",
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_synth_ctx",
    ):
        pass
    assert seen_synth == [(frozenset({"gain"}), {"gain": 2.5})]

    # 2. Existing USD controller authoring nexus:attitudeGain while preset adds rate_limit and attempts attitude_gain.
    usd_dir = tmp_path / "with_usd_ctrl"
    usd_dir.mkdir()
    gimbal_scope = (
        '    def Scope "GimbalCtrl" (\n'
        '        prepend apiSchemas = ["NexusGimbalControllerAPI"]\n'
        "    )\n"
        "    {\n"
        "        float nexus:attitudeGain = 3.0\n"
        "    }\n"
    )
    veh_with_ctrl = sv.vehicle(usd_dir, root=gimbal_scope)
    with nx.Sim(
        veh_with_ctrl,
        scene=sv.SCENE,
        preset="override_existing",
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_existing_ctx",
    ):
        pass
    assert len(seen_existing) == 1
    preset_keys, attrs = seen_existing[0]
    assert preset_keys == frozenset({"rate_limit"})
    assert attrs["attitude_gain"] == pytest.approx(3.0)
    assert attrs["rate_limit"] == pytest.approx(4.5)


def test_mismatched_direct_peer_registration_key_fails_loudly_for_presets_and_required_peers(tmp_path, monkeypatch):
    """Direct peer registration keys that disagree with ``cls.name`` fail loudly for presets and required peers."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _RadioV2(Peer):
        name = "radio_v2"
        clock = "on_request"
        check_pin = staticmethod(lambda pin: pin)

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _CtrlRequiringRadio(sv.HostController):
        requires = ("radio",)

    proj = tmp_path / "proj"
    proj.mkdir()
    phys_veh = str(_pure_physical_vehicle(proj))
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  bad_peer_ref:\n"
        "    controllers: [host_ctrl]\n"
        "    peers:\n"
        "      radio: { ref: 'radio@1.0' }\n"
        "  bad_req_peer:\n"
        "    controllers: [ctrl_req_radio]\n"
    )
    monkeypatch.chdir(proj)
    reg = sv.components(radio=_RadioV2, host_ctrl=sv.HostController, ctrl_req_radio=_CtrlRequiringRadio)

    with pytest.raises(ValueError, match=r"registered peer key 'radio'.*_RadioV2.*'radio_v2'"):
        L.build_from_launch(
            LaunchConfig(vehicle=phys_veh, scene=sv.SCENE, preset="bad_peer_ref", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_bad_preset_peer",
        )

    with pytest.raises(ValueError, match=r"registered peer key 'radio'.*_RadioV2.*'radio_v2'"):
        L.build_from_launch(
            LaunchConfig(vehicle=phys_veh, scene=sv.SCENE, preset="bad_req_peer", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_bad_req_peer",
        )


def test_instance_independent_required_service_stays_at_instance_zero(tmp_path, monkeypatch):
    """Instance-independent required services (such as ``ovrtx``) leave ``run_instance`` at 0 even when another run holds lock 0."""
    from nexus_uav._src.peers import instance as inst_mod
    from nexus_uav._src.vehicle.sensors.rtx.stage import RenderStage

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    assert RenderStage.uses_instance is False

    seen_instances: list[int] = []

    class _StatelessRenderFake(Peer):
        name = "ovrtx"
        clock = "on_request"
        uses_instance = False
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_instances.append(ctx.run_instance)
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _CtrlNeedingRender(sv.HostController):
        requires = ("ovrtx",)

        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_instances.append(ctx.run_instance)
            return cls()

    phys_veh = str(_pure_physical_vehicle(tmp_path))
    (tmp_path / "nexus.catalog.yaml").write_text("presets:\n  render_only:\n    controllers: [render_ctrl]\n")
    monkeypatch.chdir(tmp_path)
    reg = sv.components(render_ctrl=_CtrlNeedingRender, ovrtx=_StatelessRenderFake)

    # Hold instance 0's lock in another run; stateless ovrtx must not advance this run to instance 1.
    held = inst_mod.claim_instance([lambda _i: True])
    assert held.instance == 0
    try:
        with nx.Sim(
            phys_veh,
            scene=sv.SCENE,
            preset="render_only",
            device="cpu",
            registry=reg,
            run_dir=tmp_path / "r_stateless_render",
        ):
            pass
    finally:
        held.stop()
    assert seen_instances == [0, 0]


def test_distinct_peer_implementations_sharing_canonical_name_check_all_clocks(tmp_path, monkeypatch):
    """Two distinct peer classes sharing one canonical name both pass clock checks before startup."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    started: list[str] = []

    class _SteppedRadio(Peer):
        name = "radio"
        clock = "stepped"

        def start(self) -> None:
            started.append("stepped")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _FreeRadio(_SteppedRadio):
        clock = "free"

    veh = str(_pure_physical_vehicle(tmp_path))
    with pytest.raises(nx.RunError, match="runs free on its own clock"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            components=[sv.Controller()],
            peers=[_SteppedRadio(), _FreeRadio()],
            device="cpu",
            run_dir=tmp_path / "r_dual_radio_clock",
        ):
            pass
    assert started == []


def test_required_peer_doesnt_deduplicate_distinct_peer_implementation_sharing_canonical_name(tmp_path, monkeypatch):
    """An active peer never answers a required peer with a distinct class sharing one canonical name."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    started: list[str] = []
    linked: list[str] = []

    class _SteppedRadio(Peer):
        name = "radio"
        clock = "stepped"

        def start(self) -> None:
            started.append("stepped")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _FreeRadio(Peer):
        name = "radio"
        clock = "free"
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            started.append("free")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _NeedsFreeRadio(sv.Controller):
        requires = ("radio",)

        def connect(self, links) -> None:
            linked.append(type(links["radio"]).__name__)

    veh = str(_pure_physical_vehicle(tmp_path))
    reg = sv.components(radio=_FreeRadio)
    with pytest.raises(nx.RunError, match="runs free on its own clock"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            components=[_NeedsFreeRadio()],
            peers=[_SteppedRadio()],
            registry=reg,
            device="cpu",
            run_dir=tmp_path / "r_req_fast",
        ):
            pass
    assert started == []

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        components=[_NeedsFreeRadio()],
        peers=[_SteppedRadio()],
        registry=reg,
        device="cpu",
        rtf=1.0,
        run_dir=tmp_path / "r_req_rt",
    ) as sim:
        sim.start()
        assert sim.step() is True
    assert set(started) == {"stepped", "free"}
    assert linked == ["_FreeRadio"]


def test_distinct_peer_implementations_sharing_canonical_name_keep_own_checked_pin_artifacts(tmp_path, monkeypatch):
    """Distinct peer classes sharing one canonical name keep their own checked pins and reject conflicts."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    seen_artifacts: dict[str, dict[str, str]] = {}

    class _RadioBase(Peer):
        name = "radio"
        clock = "stepped"

        def __init__(self) -> None:
            self.pin = None

        def bind_run(self, ctx):
            self.pin = ctx.pin
            return self

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _RadioA(_RadioBase):
        @staticmethod
        def check_pin(pin):
            return pin.model_copy(update={"artifacts": {**pin.artifacts, "v0": "url_a"}})

        def start(self) -> None:
            assert self.pin is not None
            seen_artifacts["a"] = dict(self.pin.artifacts)

    class _RadioB(_RadioBase):
        @staticmethod
        def check_pin(pin):
            return pin.model_copy(update={"artifacts": {**pin.artifacts, "v1": "url_b"}})

        def start(self) -> None:
            assert self.pin is not None
            seen_artifacts["b"] = dict(self.pin.artifacts)

    class _ConflictRadio(_RadioBase):
        @staticmethod
        def check_pin(pin):
            return pin.model_copy(update={"artifacts": {**pin.artifacts, "v0": "url_conflict"}})

        def start(self) -> None:
            seen_artifacts["conflict"] = {}

    proj = tmp_path / "proj"
    proj.mkdir()
    veh = str(_pure_physical_vehicle(proj))
    (proj / "nexus.catalog.yaml").write_text("pins:\n  radio: radio@2.0\n")
    monkeypatch.chdir(proj)

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        components=[sv.Controller()],
        peers=[_RadioA(), _RadioB()],
        device="cpu",
        run_dir=tmp_path / "r_pins_ok",
    ) as sim:
        sim.start()
        assert sim._orch is not None
        receipt_artifacts = sim._orch.settings["peers"]["radio"]["artifacts"]
    assert seen_artifacts == {"a": {"v0": "url_a"}, "b": {"v1": "url_b"}}
    assert receipt_artifacts == {"v0": "url_a", "v1": "url_b"}

    seen_artifacts.clear()
    with pytest.raises(ValueError, match="v0"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            components=[sv.Controller()],
            peers=[_RadioA(), _ConflictRadio()],
            device="cpu",
            run_dir=tmp_path / "r_pins_conflict",
        ):
            pass
    assert seen_artifacts == {}


def test_shipped_render_stage_fake_stays_at_instance_zero_with_external_px4(tmp_path, monkeypatch):
    """The shipped ``RenderStageFake`` stays instance-independent so an RTX camera with external PX4 keeps instance 0."""
    from nexus_uav._src.peers import instance as inst_mod
    from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    assert RenderStageFake.uses_instance is False

    seen_instances: list[int] = []

    class _RecordingCtrl(sv.HostController):
        def bind(self, ctx) -> None:
            seen_instances.append(ctx.run_instance)

    cam_prim = sv.prim(
        "Cam",
        "NexusCameraAPI",
        "int nexus:width = 64\nint nexus:height = 48\nfloat nexus:rate = 25",
        kind="Camera",
    )
    veh = sv.vehicle(tmp_path, body=cam_prim)
    reg = sv.components(ovrtx=RenderStageFake)

    held = inst_mod.claim_instance([lambda _i: True])
    assert held.instance == 0
    try:
        loop = L.build_from_launch(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, runtime={"device": "cpu"}),
            components=reg,
            extra_components=[_RecordingCtrl()],
            run_dir=tmp_path / "r_rtx_fake_ext",
        )
        try:
            assert any(isinstance(p, RenderStageFake) for p in loop.peers)
        finally:
            loop.close()
    finally:
        held.stop()
    assert seen_instances == [0]


def test_required_helper_deduplicates_peer_by_resolved_class(tmp_path, monkeypatch):
    """``build.launch.required()`` constructs and starts one peer when two peer keys resolve to one class."""
    from nexus_uav._src.peers.instance import InstanceClaim
    from nexus_uav._src.physics import VehicleUsd

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    created: list[object] = []
    starts: list[object] = []

    class _CountedAppContainer(Peer):
        name = "app_container"
        clock = "stepped"
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            obj = cls()
            created.append(obj)
            return obj

        def start(self) -> None:
            starts.append(self)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _SensorA(sv.StandInSensor):
        requires = ("app_container",)

    class _SensorB(sv.StandInSensor):
        requires = ("app_container",)

    body_prims = sv.prim("S1", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI")
    veh_path = sv.vehicle(tmp_path, body=body_prims)
    vehicle_usd = VehicleUsd({"usd_path": veh_path, "cache_dir": str(tmp_path / "cache")})
    reg = sv.components(
        NexusImuAPI=_SensorA,
        NexusBaroAPI=_SensorB,
        app_container=_CountedAppContainer,
    )
    monkeypatch.setattr(
        L,
        "_required",
        lambda _specs, _extra, _reg: {"app_container": _CountedAppContainer, "alias": _CountedAppContainer},
    )

    needed, started = L.required(
        vehicle_usd,
        {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache"), "device": "cpu"},
        components=reg,
    )
    try:
        started_peers = [item for item in started if not isinstance(item, InstanceClaim)]
        claims = [item for item in started if isinstance(item, InstanceClaim)]
        assert len(created) == 1
        assert len(starts) == 1
        assert len(started_peers) == 1
        assert len(claims) == 1
        assert isinstance(started[-1], InstanceClaim)
        assert set(needed) == {"app_container", "alias"}
        assert needed["app_container"] is needed["alias"] is started_peers[0]
    finally:
        for item in started:
            item.stop()


@pytest.mark.xdist_group("px4_ports")
def test_preloaded_catalog_respects_in_memory_pin_mutations(tmp_path, monkeypatch):
    """In-memory edits to ``catalog.pins`` take effect when passing a loaded catalog without rereading YAML."""
    from nexus_uav._src.config import PinSpec, load_catalog, resolve
    from nexus_uav._src.peers import pins as pins_mod
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    monkeypatch.delenv("NEXUS_XRCE_AGENT_REF", raising=False)

    px4_a = tmp_path / "px4_a"
    px4_b = tmp_path / "px4_b"
    for d in (px4_a, px4_b):
        d.mkdir()
        (d / "Makefile").write_text("px4_sitl:\n")

    cat_path = tmp_path / "nexus.catalog.yaml"
    cat_path.write_text(f"pins:\n  px4_sitl: {px4_a}\n")
    loaded = load_catalog(cat_path)
    # Overwrite the YAML on disk so any disk re-read would fail loudly.
    cat_path.write_text("not: [valid: yaml")

    # 1) Mutate an existing pin ref in memory and confirm build_from_launch receives the mutated pin.
    loaded.pins["px4_sitl"].ref = str(px4_b)
    seen_pins: list[str | None] = []

    class _PinCapturingPx4(Px4Fake):
        @staticmethod
        def check_pin(pin):
            return pin

        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_pins.append(ctx.pin.ref if ctx.pin is not None else None)
            return super().from_usd(ctx, attrs)

    veh = sv.vehicle(tmp_path)
    loop = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, peers={"px4_sitl": True}, runtime={"device": "cpu"}),
        catalog=loaded,
        components=sv.components(px4_sitl=_PinCapturingPx4),
        extra_components=[sv.Controller()],
        run_dir=tmp_path / "r_mutated_pin",
    )
    loop.close()
    assert seen_pins == [str(px4_b)]

    # 2) Add a brand-new pin in memory and confirm resolve() exposes it in pin_sources.
    loaded.pins["xrce_agent"] = PinSpec(ref="xrce@9.9")
    rl_added = resolve(LaunchConfig(vehicle=veh, scene=sv.SCENE), catalog=loaded, fetch=False)
    xrce_pin = pins_mod.resolve("xrce_agent", rl_added.pin_sources)
    assert xrce_pin is not None and xrce_pin.ref == "xrce@9.9"

    # 3) Remove px4_sitl from catalog.pins in memory and confirm resolution falls back to the bundled pin.
    del loaded.pins["px4_sitl"]
    rl_removed = resolve(LaunchConfig(vehicle=veh, scene=sv.SCENE), catalog=loaded, fetch=False)
    px4_pin = pins_mod.resolve("px4_sitl", rl_removed.pin_sources)
    assert px4_pin is not None
    assert px4_pin.ref not in (str(px4_a), str(px4_b))
    assert px4_pin.source.endswith("pin.ref")


def test_sim_explicit_clean_none_overrides_preset_runtime_clean(tmp_path, monkeypatch):
    """Passing ``Sim(..., clean=None)`` resolves ``$NEXUS_CLEAN`` explicitly and overrides preset ``runtime.clean``."""
    from nexus_uav._src.config import resolve

    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text("presets:\n  clean_on:\n    runtime: { clean: true }\n  clean_off:\n    runtime: { clean: false }\n")
    veh = str(_pure_physical_vehicle(tmp_path))

    monkeypatch.delenv("NEXUS_CLEAN", raising=False)
    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")
    sim_inherit = nx.Sim(veh, scene=sv.SCENE, catalog=str(cat), preset="clean_on")
    assert resolve(sim_inherit._launch, fetch=False).tested_config.runtime.clean is True

    sim_none_unset = nx.Sim(veh, scene=sv.SCENE, catalog=str(cat), preset="clean_on", clean=None)
    assert "clean" in sim_none_unset._launch.runtime.model_fields_set
    assert resolve(sim_none_unset._launch, fetch=False).tested_config.runtime.clean is False

    monkeypatch.setenv("NEXUS_CLEAN", "0")
    sim_none_zero = nx.Sim(veh, scene=sv.SCENE, catalog=str(cat), preset="clean_on", clean=None)
    assert resolve(sim_none_zero._launch, fetch=False).tested_config.runtime.clean is False

    monkeypatch.setenv("NEXUS_CLEAN", "1")
    sim_none_one = nx.Sim(veh, scene=sv.SCENE, catalog=str(cat), preset="clean_off", clean=None)
    assert resolve(sim_none_one._launch, fetch=False).tested_config.runtime.clean is True

    # Hand-built argparse.Namespace without sim_argparser forwards explicit clean=False / clean=True over presets.
    import argparse

    monkeypatch.delenv("NEXUS_CLEAN", raising=False)
    ns_false = argparse.Namespace(vehicle=veh, scene=sv.SCENE, catalog=str(cat), preset="clean_on", clean=False)
    assert resolve(nx.Sim.from_args(ns_false)._launch, fetch=False).tested_config.runtime.clean is False
    ns_omitted = argparse.Namespace(vehicle=veh, scene=sv.SCENE, catalog=str(cat), preset="clean_on")
    assert resolve(nx.Sim.from_args(ns_omitted)._launch, fetch=False).tested_config.runtime.clean is True
    ns_true = argparse.Namespace(vehicle=veh, scene=sv.SCENE, catalog=str(cat), preset="clean_off", clean=True)
    assert resolve(nx.Sim.from_args(ns_true)._launch, fetch=False).tested_config.runtime.clean is True

    # Untracked Namespace(clean=False) respects $NEXUS_CLEAN=1 (matching stock argparse store_true default),
    # whereas a tracked sim_argparser namespace with explicit args.clean = False still overrides $NEXUS_CLEAN=1.
    monkeypatch.setenv("NEXUS_CLEAN", "1")
    ns_env_false = argparse.Namespace(vehicle=veh, scene=sv.SCENE, clean=False)
    assert resolve(nx.Sim.from_args(ns_env_false)._launch, fetch=False).tested_config.runtime.clean is True
    tracked_args = nx.sim_argparser().parse_args(["--vehicle", veh, "--scene", sv.SCENE])
    tracked_args.clean = False
    assert resolve(nx.Sim.from_args(tracked_args)._launch, fetch=False).tested_config.runtime.clean is False


@pytest.mark.xdist_group("px4_ports")
def test_preset_and_from_usd_reject_unknown_peer_kwargs_and_non_bool_flags(tmp_path, monkeypatch):
    """Unsupported peer keywords and stringified booleans fail loudly with ``CatalogValueError`` or ``ValueError``."""
    from nexus_uav._src.config.catalog import CatalogValueError
    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.peers.app_container import AppContainerFake, AppContainerPeer
    from nexus_uav._src.peers.companion import CompanionFake
    from nexus_uav._src.peers.companion.camera import resolve_overlay_clock
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(_pure_physical_vehicle(tmp_path))
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  px4_camel:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: quad\n"
        "          serialSlots: ['Radio=0:noforward']\n"
        "  px4_bogus:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: quad\n"
        "          bogus_opt: 1\n"
        "  app_str_bool:\n"
        "    controllers: [px4]\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      app_container:\n"
        "        kwargs:\n"
        "          image: alpine:latest\n"
        "          mount_run_dir: 'false'\n"
        "  comp_str_bool:\n"
        "    controllers: [px4]\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      companion:\n"
        "        kwargs:\n"
        "          autopilot: null\n"
        "          overlay_clock: 'false'\n"
    )
    reg = sv.components(
        px4=_PresetTestController,
        px4_sitl=Px4Fake,
        app_container=AppContainerFake,
        companion=CompanionFake,
    )
    for preset_name, pattern in (
        ("px4_camel", r"serialSlots"),
        ("px4_bogus", r"bogus_opt"),
        ("app_str_bool", r"mount_run_dir"),
        ("comp_str_bool", r"overlay_clock"),
    ):
        with pytest.raises(CatalogValueError, match=pattern):
            L.build_from_launch(
                LaunchConfig(
                    vehicle=veh,
                    scene=sv.SCENE,
                    catalog=str(cat),
                    preset=preset_name,
                    runtime={"device": "cpu"},
                ),
                components=reg,
                run_dir=tmp_path / f"r_{preset_name}",
            )

    ctx = BuildContext(run_dir=tmp_path / "direct")
    with pytest.raises(ValueError, match="serialSlots"):
        Px4Sitl.from_usd(ctx, {"airframe": "quad", "serialSlots": ["Radio=0"]})
    with pytest.raises(ValueError, match="bogus_opt"):
        Px4Fake.from_usd(ctx, {"airframe": "quad", "bogus_opt": 1})
    with pytest.raises(ValueError, match="image_base_dir"):
        AppContainerPeer.from_usd(ctx, {"image": "alpine:latest", "image_base_dir": "/tmp"})
    with pytest.raises(ValueError, match="mount_run_dir"):
        AppContainerFake(image="alpine:latest", mount_run_dir="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overlay_clock"):
        resolve_overlay_clock("false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="heartbeat"):
        CompanionFake(heartbeat="false")  # type: ignore[arg-type]


@pytest.mark.xdist_group("px4_ports")
def test_untrusted_project_companion_pin_fails_preflight_before_earlier_px4_starts_or_cleans(tmp_path, monkeypatch):
    """Untrusted project companion pins fail during preflight before an earlier PX4 peer starts or wipes its store."""
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.peers import pins
    from nexus_uav._src.peers.companion.runner import Companion
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)
    monkeypatch.delenv(pins.variable("companion"), raising=False)

    px4_store = tmp_path / "px4_store" / "parameters.bson"
    px4_store.parent.mkdir(parents=True)
    px4_store.write_bytes(b"precious-params")
    px4_started: list[bool] = []

    class _SpyPx4(Px4Fake):
        def start(self) -> None:
            px4_started.append(True)
            if self._clean:
                px4_store.unlink(missing_ok=True)
            super().start()

        def __init__(self, *, clean: bool = False, **kw):
            self._clean = clean
            super().__init__(**kw)

    veh = sv.vehicle(tmp_path)
    sha = "a" * 64
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        f"pins:\n  companion: https://example.invalid/mavp2p_v1.tar.gz@{sha}\n"
        "presets:\n"
        "  clean_fly:\n"
        "    controllers: [px4]\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: quad\n"
        "      companion: {}\n"
    )
    reg = sv.components(
        px4=_PresetTestController,
        px4_sitl=_SpyPx4,
        companion=Companion,
    )

    with pytest.raises(RunError, match=pins.TRUST_PROJECT_PINS_ENV):
        L.build_from_launch(
            LaunchConfig(
                vehicle=veh,
                scene=sv.SCENE,
                catalog=str(cat),
                preset="clean_fly",
                runtime={"device": "cpu", "clean": True},
            ),
            components=reg,
            run_dir=tmp_path / "run_preflight",
        )
    assert px4_started == []
    assert px4_store.read_bytes() == b"precious-params"
    assert not (tmp_path / "run_preflight").exists()


@pytest.mark.xdist_group("px4_ports")
def test_plugin_process_peer_project_preset_pin_refused_before_any_peer_starts(tmp_path, monkeypatch):
    """SDK ``ProcessPeer`` subclasses refuse untrusted project preset pins during preflight and direct ``start()``."""
    import sys

    from nexus_uav import NexusPlugin
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.core.plugins import LoadedPlugin
    from nexus_uav._src.peers import pins
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.process import ProcessPeer
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)
    monkeypatch.delenv(pins.variable("worker"), raising=False)

    trusted_marker = tmp_path / "trusted.ran"
    project_marker = tmp_path / "project.ran"
    trusted_script = tmp_path / "trusted_worker.py"
    project_script = tmp_path / "project_worker.py"
    trusted_script.write_text(
        f"import pathlib, time; pathlib.Path({str(trusted_marker)!r}).write_text('ok'); time.sleep(30)\n"
    )
    project_script.write_text(
        f"import pathlib, time; pathlib.Path({str(project_marker)!r}).write_text('ok'); time.sleep(30)\n"
    )

    px4_store = tmp_path / "px4_store" / "parameters.bson"
    px4_store.parent.mkdir(parents=True)
    px4_store.write_bytes(b"precious-params")
    px4_started: list[bool] = []

    class _SpyPx4(Px4Fake):
        def __init__(self, *, clean: bool = False, **kw):
            self._clean = clean
            super().__init__(**kw)

        def start(self) -> None:
            px4_started.append(True)
            if self._clean:
                px4_store.unlink(missing_ok=True)
            super().start()

    class _PluginWorkerPeer(ProcessPeer):
        name = "worker"
        clock = "stepped"

        def __init__(self, *, pin: PeerPin | None = None, instance: int = 0, log_dir, **run) -> None:
            del run
            super().__init__(instance=instance, log_dir=log_dir, pin=pin)
            self.ready_poll_interval = 0.02

        def command(self) -> list[str]:
            assert self.pin is not None
            return [sys.executable, "-u", self.pin.ref]

        def ready(self) -> bool:
            assert self.pin is not None
            marker = trusted_marker if self.pin.ref == str(trusted_script) else project_marker
            return marker.exists()

    class _NoPinInitWorker(ProcessPeer):
        """Subclass whose ``__init__`` omits forwarding ``pin`` to ``super().__init__``."""

        name = "worker"
        clock = "stepped"

        def __init__(self, *, instance: int = 0, log_dir, **run) -> None:
            del run
            super().__init__(instance=instance, log_dir=log_dir)

        def command(self) -> list[str]:
            raise AssertionError("command() must not run for an untrusted project pin")

    loaded_plugin = LoadedPlugin(
        plugin=NexusPlugin(
            name="worker_plugin",
            peers={"worker": _PluginWorkerPeer},
            pins={"worker": str(trusted_script)},
        ),
        entry_name="worker_plugin",
        distribution="worker-plugin",
        module_dir=tmp_path,
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: (loaded_plugin,))
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: (loaded_plugin,))
    monkeypatch.setattr("nexus_uav._src.build.launch.discover_plugins", lambda: (loaded_plugin,))

    veh = sv.vehicle(tmp_path)
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  project_worker:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: quad\n"
        f"      worker: {{ ref: {project_script} }}\n"
        "  plugin_worker:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: quad\n"
        "      worker: {}\n"
    )
    reg = sv.components(px4=_PresetTestController, px4_sitl=_SpyPx4)
    try:
        # 1) Untrusted project preset pin fails preflight before any earlier peer starts or cleans.
        with pytest.raises(RunError, match=pins.TRUST_PROJECT_PINS_ENV):
            L.build_from_launch(
                LaunchConfig(
                    vehicle=veh,
                    scene=sv.SCENE,
                    catalog=str(cat),
                    preset="project_worker",
                    runtime={"device": "cpu", "clean": True},
                ),
                components=reg,
                run_dir=tmp_path / "run_blocked",
            )
        assert px4_started == []
        assert px4_store.read_bytes() == b"precious-params"
        assert not project_marker.exists()
        assert not (tmp_path / "run_blocked").exists()

        # 2) Direct ProcessPeer.start() also refuses an untrusted project pin even if __init__ ignores pin.
        direct_pin = PeerPin(ref=str(project_script), source="preset project_worker").with_project_origin(True)
        direct_peer = _NoPinInitWorker.from_usd(BuildContext(run_dir=tmp_path / "direct", pin=direct_pin), {})
        with pytest.raises(RunError, match=pins.TRUST_PROJECT_PINS_ENV):
            direct_peer.start()
        assert not project_marker.exists()

        # 3) Installed plugin's own trusted pin succeeds without NEXUS_TRUST_PROJECT_PINS=1.
        loop_trusted = L.build_from_launch(
            LaunchConfig(
                vehicle=veh,
                scene=sv.SCENE,
                catalog=str(cat),
                preset="plugin_worker",
                runtime={"device": "cpu"},
            ),
            components=reg,
            run_dir=tmp_path / "run_trusted_plugin",
        )
        try:
            assert trusted_marker.exists()
        finally:
            loop_trusted.close()

        # 4) Explicitly trusting project pins allows the project preset pin to run.
        monkeypatch.setenv(pins.TRUST_PROJECT_PINS_ENV, "1")
        loop_allowed = L.build_from_launch(
            LaunchConfig(
                vehicle=veh,
                scene=sv.SCENE,
                catalog=str(cat),
                preset="project_worker",
                runtime={"device": "cpu"},
            ),
            components=reg,
            run_dir=tmp_path / "run_trusted_project",
        )
        try:
            assert project_marker.exists()
        finally:
            loop_allowed.close()
    finally:
        plugins_mod.clear_plugin_cache()


def test_sim_and_from_args_preserve_pydantic_bool_validation_for_clean_and_output_flags(tmp_path, monkeypatch):
    """String boolean values on ``Sim`` and ``Sim.from_args`` use Pydantic parsing instead of raw ``bool()``."""
    import argparse

    from pydantic import ValidationError

    from nexus_uav._src.config import resolve

    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n  bench:\n    runtime: { clean: true, rtf: 1.0 }\n    output: { view: true, debug: true }\n"
    )
    veh = str(_pure_physical_vehicle(tmp_path))
    monkeypatch.delenv("NEXUS_CLEAN", raising=False)
    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")

    sim_zero = nx.Sim(veh, scene=sv.SCENE, catalog=str(cat), preset="bench", clean="0")  # type: ignore[arg-type]
    assert resolve(sim_zero._launch, fetch=False).tested_config.runtime.clean is False

    sim_false = nx.Sim(veh, scene=sv.SCENE, catalog=str(cat), preset="bench", clean="false")  # type: ignore[arg-type]
    assert resolve(sim_false._launch, fetch=False).tested_config.runtime.clean is False

    sim_out = nx.Sim(
        veh,
        scene=sv.SCENE,
        catalog=str(cat),
        preset="bench",
        log="0",  # type: ignore[arg-type]
        view="0",  # type: ignore[arg-type]
        debug="0",  # type: ignore[arg-type]
    )
    res_out = resolve(sim_out._launch, fetch=False).effective_output
    assert (res_out.log, res_out.view, res_out.debug) == (False, False, False)

    # String "0" on the opposite flag doesn't falsely trip mutual-exclusion checks.
    sim_log_only = nx.Sim(veh, scene=sv.SCENE, log="1", view="0")  # type: ignore[arg-type]
    assert (sim_log_only._launch.output.log, sim_log_only._launch.output.view) == (True, False)
    sim_view_only = nx.Sim(veh, scene=sv.SCENE, log="0", view="1")  # type: ignore[arg-type]
    assert (sim_view_only._launch.output.log, sim_view_only._launch.output.view) == (False, True)

    with pytest.raises(ValueError, match="mutually exclusive"):
        nx.Sim(veh, scene=sv.SCENE, log="1", view="1")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        nx.Sim(veh, scene=sv.SCENE, clean="not-a-bool")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        nx.Sim(veh, scene=sv.SCENE, view="not-a-bool")  # type: ignore[arg-type]

    # Sim.from_args preserves string-boolean validation across hand-built, mutated, and set_defaults namespaces.
    hand_ns = argparse.Namespace(
        vehicle=veh, scene=sv.SCENE, catalog=str(cat), preset="bench", clean="0", view="0", debug="false"
    )
    hand_res = resolve(nx.Sim.from_args(hand_ns)._launch, fetch=False)
    assert (hand_res.tested_config.runtime.clean, hand_res.effective_output.view, hand_res.effective_output.debug) == (
        False,
        False,
        False,
    )

    parser = nx.sim_argparser()
    parsed = parser.parse_args(["--vehicle", veh, "--scene", sv.SCENE, "--catalog", str(cat), "--preset", "bench"])
    parsed.clean = "0"
    parsed.view = "false"
    mutated_res = resolve(nx.Sim.from_args(parsed)._launch, fetch=False)
    assert (mutated_res.tested_config.runtime.clean, mutated_res.effective_output.view) == (False, False)

    defaults_parser = nx.sim_argparser()
    defaults_parser.set_defaults(clean="0", view="false")
    defaulted = defaults_parser.parse_args(
        ["--vehicle", veh, "--scene", sv.SCENE, "--catalog", str(cat), "--preset", "bench"]
    )
    defaulted_res = resolve(nx.Sim.from_args(defaulted)._launch, fetch=False)
    assert (defaulted_res.tested_config.runtime.clean, defaulted_res.effective_output.view) == (False, False)


def test_parse_args_preserves_prepopulated_namespace_defaults_over_preset(tmp_path, monkeypatch):
    """Prepopulated tracked fields on a caller-supplied ``Namespace`` override preset defaults."""
    import argparse

    from nexus_uav._src.api.args import add_sim_args
    from nexus_uav._src.cli.main import _build_parser
    from nexus_uav._src.config import resolve

    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  bench:\n"
        "    runtime: { clean: true, max_steps: 25, rtf: 1.0 }\n"
        "    output: { view: true }\n"
        "  clean_off:\n"
        "    runtime: { clean: false, max_steps: 25, rtf: 1.0 }\n"
        "    output: { view: true }\n"
    )
    veh = str(_pure_physical_vehicle(tmp_path))
    monkeypatch.delenv("NEXUS_CLEAN", raising=False)
    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")
    argv = ["--vehicle", veh, "--scene", sv.SCENE, "--catalog", str(cat), "--preset", "bench"]

    # 1) sim_argparser() with prepopulated Namespace(clean=False, view=False) overrides preset while inheriting rtf.
    args = nx.sim_argparser().parse_args(argv, namespace=argparse.Namespace(clean=False, view=False))
    res = resolve(nx.Sim.from_args(args)._launch, fetch=False)
    assert res.tested_config.runtime.clean is False
    assert res.effective_output.view is False
    assert res.tested_config.runtime.rtf == 1.0
    assert res.tested_config.runtime.max_steps == 25
    assert not hasattr(args, "_parsed_cli_args")

    # 2) Plain argparse.ArgumentParser augmented with add_sim_args preserves the same behavior.
    plain_parser = argparse.ArgumentParser()
    add_sim_args(plain_parser)
    plain_args = plain_parser.parse_args(argv, namespace=argparse.Namespace(clean=False, view=False))
    plain_res = resolve(nx.Sim.from_args(plain_args)._launch, fetch=False)
    assert (
        plain_res.tested_config.runtime.clean,
        plain_res.effective_output.view,
        plain_res.tested_config.runtime.rtf,
    ) == (False, False, 1.0)

    # 3) Top-level command-line tool subparser inherits preset defaults with namespace=None and honors prepopulated values.
    top_parser, run_parser = _build_parser()
    cli_default = top_parser.parse_args(["run", *argv])
    cli_default_res = resolve(nx.Sim.from_args(cli_default)._launch, fetch=False)
    assert (
        cli_default_res.tested_config.runtime.clean,
        cli_default_res.effective_output.view,
        cli_default_res.tested_config.runtime.rtf,
        cli_default_res.tested_config.runtime.max_steps,
    ) == (True, True, 1.0, 25)

    cli_prepop = top_parser.parse_args(["run", *argv], namespace=argparse.Namespace(clean=False, view=False))
    cli_prepop_res = resolve(nx.Sim.from_args(cli_prepop)._launch, fetch=False)
    assert (
        cli_prepop_res.tested_config.runtime.clean,
        cli_prepop_res.effective_output.view,
        cli_prepop_res.tested_config.runtime.rtf,
        cli_prepop_res.tested_config.runtime.max_steps,
    ) == (False, False, 1.0, 25)

    # 4) Non-default prepopulated values survive subparser default-filling when omitted, yet explicit flags override them.
    argv_off = ["--vehicle", veh, "--scene", sv.SCENE, "--catalog", str(cat), "--preset", "clean_off"]
    cli_nondefault = top_parser.parse_args(["run", *argv_off], namespace=argparse.Namespace(max_steps=100, clean=True))
    assert (cli_nondefault.max_steps, cli_nondefault.clean) == (100, True)
    assert not hasattr(cli_nondefault, "_parsed_cli_args")
    cli_nondefault_res = resolve(nx.Sim.from_args(cli_nondefault)._launch, fetch=False)
    assert (
        cli_nondefault_res.tested_config.runtime.max_steps,
        cli_nondefault_res.tested_config.runtime.clean,
        cli_nondefault_res.effective_output.view,
        cli_nondefault_res.tested_config.runtime.rtf,
    ) == (100, True, True, 1.0)

    cli_override = top_parser.parse_args(
        ["run", *argv_off, "--max-steps", "50"], namespace=argparse.Namespace(max_steps=100, clean=True)
    )
    assert (cli_override.max_steps, cli_override.clean) == (50, True)
    cli_override_res = resolve(nx.Sim.from_args(cli_override)._launch, fetch=False)
    assert (cli_override_res.tested_config.runtime.max_steps, cli_override_res.tested_config.runtime.clean) == (
        50,
        True,
    )

    # 5) parse_known_args keeps prepopulated values and unknown trailing flags intact.
    known_ns, extras = top_parser.parse_known_args(
        ["run", *argv_off, "--extra-flag"], namespace=argparse.Namespace(max_steps=100, clean=True)
    )
    assert extras == ["--extra-flag"]
    assert (known_ns.max_steps, known_ns.clean) == (100, True)
    assert not hasattr(known_ns, "_parsed_cli_args")

    # 6) Caller prepopulated namespace still beats subparser set_defaults, while explicit flags beat both.
    run_parser.set_defaults(max_steps=200)
    prepop_over_default = top_parser.parse_args(["run", *argv_off], namespace=argparse.Namespace(max_steps=100))
    assert prepop_over_default.max_steps == 100
    flag_over_both = top_parser.parse_args(
        ["run", *argv_off, "--max-steps", "50"], namespace=argparse.Namespace(max_steps=100)
    )
    assert flag_over_both.max_steps == 50


def test_required_and_required_sensors_enforce_project_pin_trust_across_fresh_check_pin(tmp_path, monkeypatch):
    """``required()`` and ``required_sensors()`` preserve project provenance across ``check_pin()`` and gate launch trust."""
    import sys

    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.peers import pins
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.process import ProcessPeer

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)
    monkeypatch.delenv(pins.variable("worker"), raising=False)

    marker = tmp_path / "project_worker.ran"
    script = tmp_path / "project_worker.py"
    script.write_text(f"import pathlib, time; pathlib.Path({str(marker)!r}).write_text('ok'); time.sleep(30)\n")

    stateless_starts: list[bool] = []

    class _EarlyPeer(Peer):
        name = "early"
        clock = "on_request"
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            stateless_starts.append(True)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _FreshPinWorkerPeer(ProcessPeer):
        """Process peer whose ``check_pin()`` returns a newly constructed ``PeerPin``."""

        name = "worker"
        clock = "stepped"

        def __init__(self, *, pin: PeerPin | None = None, instance: int = 0, log_dir, **run) -> None:
            del run
            super().__init__(instance=instance, log_dir=log_dir, pin=pin)
            self.ready_poll_interval = 0.02

        @staticmethod
        def check_pin(pin: PeerPin) -> PeerPin:
            return PeerPin(ref=pin.ref, source=pin.source)

        def command(self) -> list[str]:
            assert self.pin is not None
            return [sys.executable, "-u", self.pin.ref]

        def ready(self) -> bool:
            return marker.exists()

    class _SensorEarly(sv.StandInSensor):
        requires = ("early",)

    class _SensorWorker(sv.StandInSensor):
        requires = ("worker",)

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(f"pins:\n  worker: {script}\n")
    monkeypatch.chdir(proj)
    body_prims = sv.prim("S1", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI")
    veh_path = sv.vehicle(proj, body=body_prims)
    vehicle_usd, _, cfg = L.resolve_scenario(
        LaunchConfig(
            vehicle=veh_path,
            scene=sv.SCENE,
            peers={"early": True, "worker": True},
            runtime={"device": "cpu"},
        ),
        cache_dir=tmp_path / "cache",
    )
    reg = sv.components(
        NexusImuAPI=_SensorEarly,
        NexusBaroAPI=_SensorWorker,
        early=_EarlyPeer,
        worker=_FreshPinWorkerPeer,
    )

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    # 1) Untrusted project catalog pins fail before any required peer starts in both required() and required_sensors().
    with pytest.raises(RunError, match=pins.TRUST_PROJECT_PINS_ENV):
        L.required(vehicle_usd, cfg, components=reg)
    with pytest.raises(RunError, match=pins.TRUST_PROJECT_PINS_ENV):
        L.required_sensors(_FakePhysics(), vehicle_usd, cfg, components=reg)
    assert stateless_starts == []
    assert not marker.exists()

    # 2) Explicit NEXUS_TRUST_PROJECT_PINS=1 allows required() and required_sensors() while keeping pin.from_project=True.
    monkeypatch.setenv(pins.TRUST_PROJECT_PINS_ENV, "1")
    needed, started = L.required(vehicle_usd, cfg, components=reg)
    try:
        assert marker.exists()
        assert needed["worker"].pin is not None and needed["worker"].pin.from_project is True
        assert stateless_starts == [True]
    finally:
        for peer in started:
            peer.stop()

    marker.unlink()
    sensors, needed2, started2 = L.required_sensors(_FakePhysics(), vehicle_usd, cfg, components=reg)
    try:
        assert len(sensors) == 2
        assert marker.exists()
        assert needed2["worker"].pin is not None and needed2["worker"].pin.from_project is True
    finally:
        for peer in started2:
            peer.stop()


def test_untrusted_project_preset_refuses_destructive_clean_until_opted_in(tmp_path, monkeypatch):
    """Untrusted project presets can't enable destructive ``clean: true`` without explicit opt-in, while plugin presets can."""
    from nexus_uav import NexusPlugin
    from nexus_uav._src.cli import main as cli_main
    from nexus_uav._src.config import CatalogValueError, resolve
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.plugins import LoadedPlugin
    from nexus_uav._src.peers import pins

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("NEXUS_CLEAN", raising=False)
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)

    proj = tmp_path / "proj"
    proj.mkdir()
    veh = str(_pure_physical_vehicle(proj))
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  px4_sitl:\n"
        "    runtime: { clean: true }\n"
        "  peer_clean:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          clean: true\n"
    )
    monkeypatch.chdir(proj)

    # 1) Untrusted project preset redefining px4_sitl with runtime.clean: true fails resolution and exits cleanly in the command-line tool.
    sim_default = nx.Sim(veh, scene=sv.SCENE, preset="px4_sitl", device="cpu")
    with pytest.raises(CatalogValueError, match=pins.TRUST_PROJECT_PINS_ENV):
        resolve(sim_default._launch, fetch=False)

    with pytest.raises(SystemExit) as cli_exc:
        cli_main(["run", "--vehicle", veh, "--scene", sv.SCENE, "--preset", "px4_sitl", "--device", "cpu"])
    cli_msg = str(cli_exc.value.code)
    assert cli_msg.startswith("nexus: ") and pins.TRUST_PROJECT_PINS_ENV in cli_msg, cli_msg

    # 2) Peer kwargs can't smuggle clean: true even with project trust enabled.
    with pytest.raises(CatalogValueError, match="clean"):
        resolve(nx.Sim(veh, scene=sv.SCENE, preset="peer_clean", device="cpu")._launch, fetch=False)

    # 3) Explicit caller clean=False / clean=True, NEXUS_CLEAN=1, and NEXUS_TRUST_PROJECT_PINS=1 each work cleanly.
    assert (
        resolve(
            nx.Sim(veh, scene=sv.SCENE, preset="px4_sitl", clean=False)._launch, fetch=False
        ).tested_config.runtime.clean
        is False
    )
    assert (
        resolve(
            nx.Sim(veh, scene=sv.SCENE, preset="px4_sitl", clean=True)._launch, fetch=False
        ).tested_config.runtime.clean
        is True
    )

    monkeypatch.setenv("NEXUS_CLEAN", "1")
    assert (
        resolve(nx.Sim(veh, scene=sv.SCENE, preset="px4_sitl")._launch, fetch=False).tested_config.runtime.clean is True
    )
    monkeypatch.delenv("NEXUS_CLEAN", raising=False)

    monkeypatch.setenv(pins.TRUST_PROJECT_PINS_ENV, "1")
    assert (
        resolve(nx.Sim(veh, scene=sv.SCENE, preset="px4_sitl")._launch, fetch=False).tested_config.runtime.clean is True
    )
    with pytest.raises(CatalogValueError, match="clean"):
        resolve(nx.Sim(veh, scene=sv.SCENE, preset="peer_clean")._launch, fetch=False)
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)

    # 4) Installed plugin presets can enable runtime.clean: true without NEXUS_TRUST_PROJECT_PINS=1 or NEXUS_CLEAN=1.
    plugin_clean = LoadedPlugin(
        plugin=NexusPlugin(name="clean_plugin", presets={"plugin_clean": {"runtime": {"clean": True}}}),
        entry_name="clean_plugin",
        distribution="clean-plugin",
        module_dir=tmp_path,
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: (plugin_clean,))
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: (plugin_clean,))
    try:
        assert (
            resolve(nx.Sim(veh, scene=sv.SCENE, preset="plugin_clean")._launch, fetch=False).tested_config.runtime.clean
            is True
        )
    finally:
        plugins_mod.clear_plugin_cache()


def test_required_and_required_sensors_honor_preset_peer_refs_and_preloaded_catalog(tmp_path, monkeypatch):
    """``resolve_scenario()`` threads preset peer pins and loaded catalogs into ``required()`` and ``required_sensors()``."""
    import sys

    from nexus_uav import NexusPlugin
    from nexus_uav._src.config import Catalog
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.core.plugins import LoadedPlugin
    from nexus_uav._src.peers import pins
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.process import ProcessPeer

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)
    monkeypatch.delenv(pins.variable("worker"), raising=False)

    default_marker = tmp_path / "default.ran"
    preset_marker = tmp_path / "preset.ran"
    catalog_marker = tmp_path / "catalog.ran"
    project_marker = tmp_path / "project.ran"

    def _write_worker(name: str, marker_path) -> str:
        script = tmp_path / f"{name}_worker.py"
        script.write_text(
            f"import pathlib, time; pathlib.Path({str(marker_path)!r}).write_text('ok'); time.sleep(30)\n"
        )
        return str(script)

    default_script = _write_worker("default", default_marker)
    preset_script = _write_worker("preset", preset_marker)
    catalog_script = _write_worker("catalog", catalog_marker)
    project_script = _write_worker("project", project_marker)
    marker_by_ref = {
        default_script: default_marker,
        preset_script: preset_marker,
        catalog_script: catalog_marker,
        project_script: project_marker,
    }

    class _PresetAwareWorker(ProcessPeer):
        name = "worker"
        clock = "stepped"

        def __init__(self, *, pin: PeerPin | None = None, instance: int = 0, log_dir, **run) -> None:
            del run
            super().__init__(instance=instance, log_dir=log_dir, pin=pin)
            self.ready_poll_interval = 0.02

        def command(self) -> list[str]:
            assert self.pin is not None
            return [sys.executable, "-u", self.pin.ref]

        def ready(self) -> bool:
            assert self.pin is not None
            return marker_by_ref[self.pin.ref].exists()

    seen_sensor_pins: list[dict[str, PeerPin | None]] = []

    class _SensorNeedingWorker(sv.StandInSensor):
        requires = ("worker",)

        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_sensor_pins.append(dict(ctx.pins))
            return super().from_usd(ctx, attrs)

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    loaded_plugin = LoadedPlugin(
        plugin=NexusPlugin(
            name="worker_plugin",
            peers={"worker": _PresetAwareWorker},
            pins={"worker": default_script},
            presets={"alt_worker": {"peers": {"worker": {"ref": preset_script}}}},
        ),
        entry_name="worker_plugin",
        distribution="worker-plugin",
        module_dir=tmp_path,
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: (loaded_plugin,))
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: (loaded_plugin,))
    monkeypatch.setattr("nexus_uav._src.build.launch.discover_plugins", lambda: (loaded_plugin,))

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        f"presets:\n  project_alt:\n    peers:\n      worker: {{ ref: {project_script} }}\n"
    )
    veh = sv.vehicle(proj, body=sv.prim("S1", "NexusImuAPI"))
    reg = sv.components(NexusImuAPI=_SensorNeedingWorker)
    monkeypatch.chdir(proj)

    try:
        # 1) Plugin preset pinning worker to preset_script wins over ordinary plugin pin via resolve_scenario + required_sensors.
        vusd_preset, _, cfg_preset = L.resolve_scenario(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="alt_worker", runtime={"device": "cpu"})
        )
        sensors, needed, started = L.required_sensors(_FakePhysics(), vusd_preset, cfg_preset, components=reg)
        try:
            assert len(sensors) == 1
            assert preset_marker.exists()
            assert not default_marker.exists()
            assert needed["worker"].pin.ref == preset_script
            assert seen_sensor_pins[-1]["worker"] is not None
            assert seen_sensor_pins[-1]["worker"].ref == preset_script
        finally:
            for peer in started:
                peer.stop()

        # 2) A loaded Catalog passed to resolve_scenario takes precedence over cwd's nexus.catalog.yaml.
        preloaded = Catalog.from_dict({"pins": {"worker": catalog_script}})
        monkeypatch.setenv(pins.TRUST_PROJECT_PINS_ENV, "1")
        vusd_cat, _, cfg_cat = L.resolve_scenario(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, peers={"worker": True}, runtime={"device": "cpu"}),
            catalog=preloaded,
        )
        needed_cat, started_cat = L.required(vusd_cat, cfg_cat, components=reg)
        try:
            assert catalog_marker.exists()
            assert needed_cat["worker"].pin.ref == catalog_script
        finally:
            for peer in started_cat:
                peer.stop()
        monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)

        # 3) Project preset pin still requires NEXUS_TRUST_PROJECT_PINS=1 through resolve_scenario + required_sensors.
        vusd_proj, _, cfg_proj = L.resolve_scenario(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="project_alt", runtime={"device": "cpu"})
        )
        with pytest.raises(RunError, match=pins.TRUST_PROJECT_PINS_ENV):
            L.required_sensors(_FakePhysics(), vusd_proj, cfg_proj, components=reg)
        assert not project_marker.exists()

        monkeypatch.setenv(pins.TRUST_PROJECT_PINS_ENV, "1")
        _, needed_proj, started_proj = L.required_sensors(_FakePhysics(), vusd_proj, cfg_proj, components=reg)
        try:
            assert project_marker.exists()
            assert needed_proj["worker"].pin.ref == project_script
            assert needed_proj["worker"].pin.from_project is True
            assert seen_sensor_pins[-1]["worker"] is not None
            assert seen_sensor_pins[-1]["worker"].ref == project_script
            assert seen_sensor_pins[-1]["worker"].from_project is True
        finally:
            for peer in started_proj:
                peer.stop()
    finally:
        plugins_mod.clear_plugin_cache()


def test_required_and_required_sensors_enforce_preset_disables_kwargs_and_pin_collisions(tmp_path, monkeypatch):
    """``required()`` and ``required_sensors()`` match ``build_from_launch()`` on disables, preset kwargs, and pin collisions."""
    import numpy as np

    from nexus_uav import NexusPlugin
    from nexus_uav._src.config import CatalogValueError
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.plugins import LoadedPlugin
    from nexus_uav._src.peers import pins
    from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)
    monkeypatch.delenv(pins.variable("worker"), raising=False)

    early_starts: list[bool] = []

    class _EarlyPeer(Peer):
        name = "early"
        clock = "on_request"
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            early_starts.append(True)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _FakeWorkerPeer(Peer):
        name = "worker"
        clock = "stepped"

        @staticmethod
        def check_pin(pin):
            return pin

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _SensorEarly(sv.StandInSensor):
        requires = ("early",)

    class _SensorOvrtx(sv.StandInSensor):
        requires = ("ovrtx",)

    class _SensorWorker(sv.StandInSensor):
        requires = ("worker",)

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  no_ovrtx:\n"
        "    peers:\n"
        "      ovrtx: null\n"
        "  with_points:\n"
        "    peers:\n"
        "      ovrtx:\n"
        "        kwargs:\n"
        "          points: [[1.0, 2.0, 3.0]]\n"
        "  bad_ovrtx_kw:\n"
        "    peers:\n"
        "      ovrtx:\n"
        "        kwargs:\n"
        "          bogus: 1\n"
    )
    monkeypatch.chdir(proj)

    # 1) Preset disabling a required peer (ovrtx: null) or explicit --no-peer fails before any required peer starts.
    veh_ovrtx = sv.vehicle(proj, body=sv.prim("S1", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI"))
    reg_ovrtx = sv.components(
        NexusImuAPI=_SensorEarly,
        NexusBaroAPI=_SensorOvrtx,
        early=_EarlyPeer,
        ovrtx=RenderStageFake,
    )
    vusd_disabled, _, cfg_disabled = L.resolve_scenario(
        LaunchConfig(vehicle=veh_ovrtx, scene=sv.SCENE, preset="no_ovrtx", runtime={"device": "cpu"})
    )
    with pytest.raises(CatalogValueError, match=r"cannot turn off required peer 'ovrtx'"):
        L.required(vusd_disabled, cfg_disabled, components=reg_ovrtx)
    with pytest.raises(CatalogValueError, match=r"cannot turn off required peer 'ovrtx'"):
        L.required_sensors(_FakePhysics(), vusd_disabled, cfg_disabled, components=reg_ovrtx)
    vusd_no_peer, _, cfg_no_peer = L.resolve_scenario(
        LaunchConfig(vehicle=veh_ovrtx, scene=sv.SCENE, peers={"ovrtx": None}, runtime={"device": "cpu"})
    )
    with pytest.raises(ValueError, match=r"cannot turn off required peer 'ovrtx'"):
        L.required(vusd_no_peer, cfg_no_peer, components=reg_ovrtx)
    assert early_starts == []

    # 2) Preset peer kwargs reach RenderStageFake through required() and required_sensors(), and unknown kwargs fail.
    vusd_pts, _, cfg_pts = L.resolve_scenario(
        LaunchConfig(vehicle=veh_ovrtx, scene=sv.SCENE, preset="with_points", runtime={"device": "cpu"})
    )
    _, needed_pts, started_pts = L.required_sensors(_FakePhysics(), vusd_pts, cfg_pts, components=reg_ovrtx)
    try:
        np.testing.assert_allclose(needed_pts["ovrtx"].points, [[1.0, 2.0, 3.0]])
    finally:
        for peer in started_pts:
            peer.stop()

    vusd_bad_kw, _, cfg_bad_kw = L.resolve_scenario(
        LaunchConfig(vehicle=veh_ovrtx, scene=sv.SCENE, preset="bad_ovrtx_kw", runtime={"device": "cpu"})
    )
    with pytest.raises(CatalogValueError, match="bogus"):
        L.required(vusd_bad_kw, cfg_bad_kw, components=reg_ovrtx)

    # 3) Competing plugin pin and plugin preset ref fail in required() even when launch.peers supplies an override.
    plugin_a = LoadedPlugin(
        plugin=NexusPlugin(name="plugin_a", peers={"worker": _FakeWorkerPeer}, pins={"worker": "worker@1.0"}),
        entry_name="plugin_a",
        distribution="plugin-a",
        module_dir=tmp_path,
    )
    plugin_b = LoadedPlugin(
        plugin=NexusPlugin(
            name="plugin_b",
            presets={"b_worker": {"peers": {"worker": {"ref": "worker@2.0"}}}},
        ),
        entry_name="plugin_b",
        distribution="plugin-b",
        module_dir=tmp_path,
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: (plugin_a, plugin_b))
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: (plugin_a, plugin_b))
    monkeypatch.setattr("nexus_uav._src.build.launch.discover_plugins", lambda: (plugin_a, plugin_b))
    try:
        veh_worker = sv.vehicle(proj, body=sv.prim("S1", "NexusImuAPI"))
        reg_worker = sv.components(NexusImuAPI=_SensorWorker)
        vusd_col, _, cfg_col = L.resolve_scenario(
            LaunchConfig(
                vehicle=veh_worker,
                scene=sv.SCENE,
                preset="b_worker",
                peers={"worker": "worker@override"},
                runtime={"device": "cpu"},
            )
        )
        with pytest.raises(CatalogValueError, match=r"plugin_a.*plugin_b|plugin_b.*plugin_a"):
            L.required(vusd_col, cfg_col, components=reg_worker)
        with pytest.raises(CatalogValueError, match=r"plugin_a.*plugin_b|plugin_b.*plugin_a"):
            L.required_sensors(_FakePhysics(), vusd_col, cfg_col, components=reg_worker)
    finally:
        plugins_mod.clear_plugin_cache()


def test_required_claims_free_instance_and_runs_two_pass_deferred_peer_lifecycle(tmp_path, monkeypatch):
    """``required()`` and ``required_sensors()`` claim free instances, enforce clock/port/deferred checks,
    deliver frozen pass-one ports to pass-two peers before start, and release instance locks on teardown.
    """
    from types import MappingProxyType

    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.peers import instance as instance_mod
    from nexus_uav._src.peers.instance import InstanceClaim
    from nexus_uav._src.physics import VehicleUsd
    from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    events: list[tuple[str, object]] = []
    seen_snapshots: list[object] = []
    seen_instances: list[int] = []

    class _ProviderPeer(Peer):
        name = "provider"
        clock = "stepped"
        static_ports = True
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_instances.append(ctx.run_instance)
            return cls(ctx.run_instance)

        def __init__(self, inst: int) -> None:
            self.instance = inst
            self._live_port: int | None = None

        def ports(self):
            return {"telemetry": {"protocol": "udp", "port": 24000 + self.instance, "host": "127.0.0.1"}}

        def reserved_ports(self):
            return {"aux": {"protocol": "tcp", "port": 25000 + self.instance, "host": "127.0.0.1"}}

        def start(self) -> None:
            self._live_port = 24000 + self.instance
            events.append(("provider_start", self.instance))

        def stop(self) -> None:
            events.append(("provider_stop", self.instance))

        def alive(self) -> bool:
            return True

    class _DeferredPeer(Peer):
        name = "consumer"
        clock = "free"
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(ctx.run_instance)

        def __init__(self, inst: int) -> None:
            self.instance = inst

        def set_peer_ports(self, ports) -> None:
            seen_snapshots.append(ports)
            events.append(("consumer_set_ports", dict(ports.get("telemetry", {}))))

        def start(self) -> None:
            events.append(("consumer_start", self.instance))

        def stop(self) -> None:
            events.append(("consumer_stop", self.instance))

        def alive(self) -> bool:
            return True

    class _WarmupDeferredPeer(_DeferredPeer):
        name = "consumer"
        clock = "stepped"

        def warm_up(self, state) -> None:
            del state

    class _CollidingPeer(_ProviderPeer):
        name = "collider"

        def ports(self):
            return {"other": {"protocol": "udp", "port": 24000 + self.instance, "host": "127.0.0.1"}}

        def reserved_ports(self):
            return {}

    class _FailingDeferredPeer(_DeferredPeer):
        name = "consumer"
        clock = "stepped"

        def start(self) -> None:
            raise RuntimeError("boom during pass-two start")

    class _SensorProvider(sv.StandInSensor):
        requires = ("provider",)

    class _SensorConsumer(sv.StandInSensor):
        requires = ("consumer",)

    class _SensorCollider(sv.StandInSensor):
        requires = ("collider",)

    class _SensorRender(sv.StandInSensor):
        requires = ("ovrtx",)

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    both_dir = tmp_path / "both"
    both_dir.mkdir()
    body_both = sv.prim("S1", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI")
    veh_both = sv.vehicle(both_dir, body=body_both)
    vusd_both = VehicleUsd({"usd_path": veh_both, "cache_dir": str(tmp_path / "cache")})
    reg_both = sv.components(
        NexusImuAPI=_SensorProvider,
        NexusBaroAPI=_SensorConsumer,
        provider=_ProviderPeer,
        consumer=_DeferredPeer,
    )

    # 1) Free-clock required peer fails at rtf=0.0 before claiming an instance or starting pass-one peer.
    with pytest.raises(RunError, match="runs free on its own clock"):
        L.required(
            vusd_both,
            {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache"), "physics": {"rtf": 0.0}},
            components=reg_both,
        )
    assert events == []

    # 2) Deferred peer defining warm_up fails before starting pass-one peer.
    reg_warmup = sv.components(
        NexusImuAPI=_SensorProvider,
        NexusBaroAPI=_SensorConsumer,
        provider=_ProviderPeer,
        consumer=_WarmupDeferredPeer,
    )
    with pytest.raises(ValueError, match="cannot define both set_peer_ports and warm_up"):
        L.required(
            vusd_both,
            {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache"), "physics": {"rtf": 1.0}},
            components=reg_warmup,
        )
    assert events == []

    # 3) Overlapping peer ports fail before any peer starts.
    reg_overlap = sv.components(
        NexusImuAPI=_SensorProvider,
        NexusBaroAPI=_SensorCollider,
        provider=_ProviderPeer,
        collider=_CollidingPeer,
    )
    with pytest.raises(ValueError, match="conflicts with"):
        L.required(
            vusd_both,
            {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache"), "physics": {"rtf": 1.0}},
            components=reg_overlap,
        )
    assert events == []

    # 4) Holding instance 0 forces required_sensors() onto instance 1, delivers frozen pass-one ports to pass-two,
    #    holds instance 1 locked while running, and stops pass-two -> pass-one -> claim on teardown.
    with instance_mod.claim_instance() as held0:
        assert held0.instance == 0
        seen_instances.clear()
        sensors, needed, started = L.required_sensors(
            _FakePhysics(),
            vusd_both,
            {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache"), "physics": {"rtf": 1.0}},
            components=reg_both,
        )
        try:
            assert len(sensors) == 2
            assert needed["provider"].instance == 1
            assert needed["consumer"].instance == 1
            assert seen_instances == [1]
            # Instance 1 stays locked while required peers run, so a concurrent claim advances to instance 2.
            with instance_mod.claim_instance() as held2:
                assert held2.instance == 2
            assert isinstance(seen_snapshots[-1], MappingProxyType)
            assert seen_snapshots[-1]["telemetry"]["port"] == 24001
            assert seen_snapshots[-1]["aux"]["port"] == 25001
            assert events == [
                ("provider_start", 1),
                ("consumer_set_ports", {"protocol": "udp", "port": 24001, "host": "127.0.0.1"}),
                ("consumer_start", 1),
            ]
            assert isinstance(started[-1], InstanceClaim)
            assert started[-1].instance == 1
            # Stopping in forward order stops consumer first, provider second, then frees instance 1 last.
            for item in started:
                item.stop()
            assert events[-2:] == [("consumer_stop", 1), ("provider_stop", 1)]
            with instance_mod.claim_instance() as reclaimed1:
                assert reclaimed1.instance == 1
        finally:
            for item in started:
                item.stop()

        # 5) Instance-independent peers (uses_instance=False, such as RenderStageFake) stay at instance 0 with no claim.
        render_dir = tmp_path / "render"
        render_dir.mkdir()
        veh_render = sv.vehicle(render_dir, body=sv.prim("S1", "NexusImuAPI"))
        vusd_render = VehicleUsd({"usd_path": veh_render, "cache_dir": str(tmp_path / "cache")})
        reg_render = sv.components(NexusImuAPI=_SensorRender, ovrtx=RenderStageFake)
        _, render_started = L.required(
            vusd_render,
            {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache")},
            components=reg_render,
        )
        try:
            assert not any(isinstance(item, InstanceClaim) for item in render_started)
        finally:
            for item in render_started:
                item.stop()

        # 6) Failure during pass-two start stops both pass-two and pass-one peers and releases the instance claim.
        events.clear()
        reg_fail = sv.components(
            NexusImuAPI=_SensorProvider,
            NexusBaroAPI=_SensorConsumer,
            provider=_ProviderPeer,
            consumer=_FailingDeferredPeer,
        )
        with pytest.raises(RunError, match="boom during pass-two start"):
            L.required(
                vusd_both,
                {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache"), "physics": {"rtf": 1.0}},
                components=reg_fail,
            )
        assert ("consumer_stop", 1) in events
        assert ("provider_stop", 1) in events
        with instance_mod.claim_instance() as freed1:
            assert freed1.instance == 1


def test_required_deferred_dynamic_ports_checked_only_after_start_and_cleaned_up_on_conflict(tmp_path, monkeypatch):
    """``required()`` never calls ``ports()`` on unstarted dynamic deferred peers, checks dynamic ports after ``start()``,
    and tears down all started peers plus the instance claim when a post-start port conflicts.
    """
    from nexus_uav._src.peers import instance as instance_mod
    from nexus_uav._src.physics import VehicleUsd

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    events: list[str] = []

    class _Pass1Peer(Peer):
        name = "pass1"
        clock = "stepped"
        static_ports = False
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(ctx.run_instance)

        def __init__(self, inst: int) -> None:
            self.instance = inst
            self._port: int | None = None

        def ports(self):
            if self._port is None:
                raise RuntimeError("pass1 ports() called before start()")
            return {"svc": {"protocol": "udp", "port": self._port, "host": "127.0.0.1"}}

        def start(self) -> None:
            self._port = 26000 + self.instance
            events.append("pass1_start")

        def stop(self) -> None:
            events.append("pass1_stop")

        def alive(self) -> bool:
            return True

    class _DynamicDeferredOk(Peer):
        name = "dyn_ok"
        clock = "stepped"
        static_ports = False
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(ctx.run_instance)

        def __init__(self, inst: int) -> None:
            self.instance = inst
            self._port: int | None = None
            self.seen_ports: dict[str, object] = {}

        def set_peer_ports(self, ports) -> None:
            self.seen_ports = {k: dict(v) for k, v in ports.items()}
            events.append("dyn_ok_set_ports")

        def ports(self):
            if self._port is None:
                raise RuntimeError("dyn_ok ports() called before start()")
            return {"client": {"protocol": "udp", "port": self._port, "host": "127.0.0.1"}}

        def start(self) -> None:
            self._port = 27000 + self.instance
            events.append("dyn_ok_start")

        def stop(self) -> None:
            events.append("dyn_ok_stop")

        def alive(self) -> bool:
            return True

    class _DynamicDeferredConflict(Peer):
        name = "dyn_conflict"
        clock = "stepped"
        static_ports = False
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(ctx.run_instance)

        def __init__(self, inst: int) -> None:
            self.instance = inst
            self._port: int | None = None

        def set_peer_ports(self, ports) -> None:
            del ports
            events.append("dyn_conflict_set_ports")

        def ports(self):
            if self._port is None:
                return {}
            return {"clash": {"protocol": "udp", "port": self._port, "host": "127.0.0.1"}}

        def start(self) -> None:
            self._port = 26000 + self.instance  # collides with pass1's dynamic live port
            events.append("dyn_conflict_start")

        def stop(self) -> None:
            events.append("dyn_conflict_stop")

        def alive(self) -> bool:
            return True

    class _S1(sv.StandInSensor):
        requires = ("pass1",)

    class _S2Ok(sv.StandInSensor):
        requires = ("dyn_ok",)

    class _S2Conflict(sv.StandInSensor):
        requires = ("dyn_conflict",)

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    veh_dir = tmp_path / "veh"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir, body=sv.prim("S1", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI"))
    vusd = VehicleUsd({"usd_path": veh, "cache_dir": str(tmp_path / "cache")})
    cfg = {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache"), "physics": {"rtf": 1.0}}

    # 1) Deferred peer without static_ports whose ports() raises before start() succeeds through required_sensors().
    reg_ok = sv.components(NexusImuAPI=_S1, NexusBaroAPI=_S2Ok, pass1=_Pass1Peer, dyn_ok=_DynamicDeferredOk)
    sensors, needed, started = L.required_sensors(_FakePhysics(), vusd, cfg, components=reg_ok)
    try:
        assert len(sensors) == 2
        assert needed["dyn_ok"].seen_ports["svc"]["port"] == 26000
        assert events == ["pass1_start", "dyn_ok_set_ports", "dyn_ok_start"]
    finally:
        for item in started:
            item.stop()

    # 2) Deferred peer publishing a conflicting dynamic port in start() fails after start() and stops everything + claim.
    events.clear()
    reg_conflict = sv.components(
        NexusImuAPI=_S1,
        NexusBaroAPI=_S2Conflict,
        pass1=_Pass1Peer,
        dyn_conflict=_DynamicDeferredConflict,
    )
    with pytest.raises(ValueError, match="conflicts with"):
        L.required(vusd, cfg, components=reg_conflict)
    assert events == [
        "pass1_start",
        "dyn_conflict_set_ports",
        "dyn_conflict_start",
        "dyn_conflict_stop",
        "pass1_stop",
    ]
    with instance_mod.claim_instance() as reclaimed:
        assert reclaimed.instance == 0


@pytest.mark.xdist_group("px4_ports")
def test_launch_peer_override_reenables_preset_null_disabled_peer(tmp_path, monkeypatch):
    """Explicit ``launch.peers`` ref re-enables a peer turned off with ``null`` in a preset, in both
    ``build_from_launch()`` and ``required()``.
    """
    from types import MappingProxyType

    from nexus_uav._src.config import CatalogValueError

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    seen_px4: list[tuple[str | None, str | None]] = []

    class _RecordingPx4Peer(Peer):
        name = "px4_sitl"
        clock = "stepped"
        vehicle_metadata_kwargs = MappingProxyType({"px4_airframe": "airframe"})

        @staticmethod
        def check_pin(pin):
            return pin

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(pin=ctx.pin, airframe=attrs.get("airframe"))

        def __init__(self, *, pin=None, airframe=None) -> None:
            self.pin = pin
            self.airframe = airframe

        def start(self) -> None:
            seen_px4.append((self.pin.ref if self.pin else None, self.airframe))

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    seen_worker: list[str | None] = []

    class _PinnableWorker(Peer):
        name = "worker"
        clock = "stepped"
        internal_service = True

        @staticmethod
        def check_pin(pin):
            return pin

        @classmethod
        def from_usd(cls, ctx, attrs):
            del attrs
            return cls(pin=ctx.pin)

        def __init__(self, *, pin=None) -> None:
            self.pin = pin

        def start(self) -> None:
            seen_worker.append(self.pin.ref if self.pin else None)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _WorkerSensor(sv.StandInSensor):
        requires = ("worker",)

    proj = tmp_path / "proj"
    proj.mkdir()
    veh_no_px4 = sv.vehicle(proj, body=sv.prim("S1", "NexusImuAPI"))
    (proj / "nexus.catalog.yaml").write_text(
        f"vehicles:\n"
        f"  bare_quad:\n"
        f"    usd: {{ path: {veh_no_px4} }}\n"
        f"    px4_airframe: quad_hil\n"
        f"presets:\n"
        f"  hil_only:\n"
        f"    controllers:\n"
        f"      - px4\n"
        f"    peers:\n"
        f"      px4_sitl: null\n"
        f"  no_worker:\n"
        f"    peers:\n"
        f"      worker: null\n"
    )
    monkeypatch.chdir(proj)
    reg = sv.components(
        px4=sv.Controller,
        px4_sitl=_RecordingPx4Peer,
        NexusImuAPI=_WorkerSensor,
        worker=_PinnableWorker,
    )

    # 1) Without launch.peers, preset px4_sitl: null keeps PX4 off on the pure physical vehicle.
    L.build_from_launch(
        LaunchConfig(vehicle="bare_quad", scene=sv.SCENE, preset="hil_only", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "run_disabled",
    ).close()
    assert seen_px4 == []

    # 2) Explicit launch.peers={"px4_sitl": "/explicit/px4"} re-enables PX4 with the caller pin and vehicle airframe.
    L.build_from_launch(
        LaunchConfig(
            vehicle="bare_quad",
            scene=sv.SCENE,
            preset="hil_only",
            peers={"px4_sitl": "/explicit/px4"},
            runtime={"device": "cpu"},
        ),
        components=reg,
        run_dir=tmp_path / "run_reenabled",
    ).close()
    assert seen_px4 == [("/explicit/px4", "quad_hil")]

    # 3) In required(), preset worker: null fails without launch.peers and succeeds when caller overrides worker pin.
    seen_worker.clear()
    vusd_off, _, cfg_off = L.resolve_scenario(
        LaunchConfig(vehicle="bare_quad", scene=sv.SCENE, preset="no_worker", runtime={"device": "cpu"})
    )
    with pytest.raises(CatalogValueError, match=r"cannot turn off required peer 'worker'"):
        L.required(vusd_off, cfg_off, components=reg)

    vusd_on, _, cfg_on = L.resolve_scenario(
        LaunchConfig(
            vehicle="bare_quad",
            scene=sv.SCENE,
            preset="no_worker",
            peers={"worker": "worker@override"},
            runtime={"device": "cpu"},
        )
    )
    _, started = L.required(vusd_on, cfg_on, components=reg)
    try:
        assert seen_worker == ["worker@override"]
    finally:
        for item in started:
            item.stop()


def test_caller_supplied_namespace_tracks_post_parse_clean_false_override(tmp_path, monkeypatch):
    """Passing a caller-owned ``argparse.Namespace()`` into ``sim_argparser().parse_args(..., namespace=ns)``
    preserves identity and records post-parse mutations such as ``ns.clean = False`` over a plugin preset.
    """
    import argparse

    from nexus_uav import NexusPlugin, Sim, sim_argparser
    from nexus_uav._src.config import resolve
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.plugins import LoadedPlugin

    monkeypatch.delenv("NEXUS_CLEAN", raising=False)
    veh = sv.vehicle(tmp_path)
    plugin = LoadedPlugin(
        plugin=NexusPlugin(
            name="clean_plugin",
            presets={"clean_run": {"runtime": {"clean": True, "rtf": 1.0}}},
        ),
        entry_name="clean_plugin",
        distribution="clean-plugin",
        module_dir=tmp_path,
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: (plugin,))
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: (plugin,))
    try:
        parser = sim_argparser()
        argv = ["--vehicle", str(veh), "--scene", sv.SCENE, "--preset", "clean_run", "--device", "cpu"]

        # 1) Unmutated caller-supplied Namespace inherits runtime.clean=True from trusted plugin preset.
        ns_preset = argparse.Namespace()
        parsed_preset = parser.parse_args(argv, namespace=ns_preset)
        assert parsed_preset is ns_preset
        sim_preset = Sim.from_args(parsed_preset)
        res_preset = resolve(sim_preset._launch, fetch=False)
        assert res_preset.tested_config.runtime.clean is True
        assert res_preset.tested_config.runtime.rtf == 1.0

        # 2) Post-parse ns.clean = False (equal to stock default) overrides plugin preset runtime.clean=True.
        ns_override = argparse.Namespace()
        parsed_override = parser.parse_args(argv, namespace=ns_override)
        assert parsed_override is ns_override
        parsed_override.clean = False
        parsed_override.rtf = 0.0
        sim_override = Sim.from_args(parsed_override)
        res_override = resolve(sim_override._launch, fetch=False)
        assert res_override.tested_config.runtime.clean is False
        assert res_override.tested_config.runtime.rtf == 0.0

        # 3) Custom Namespace subclass also detects post-parse value changes cleanly.
        class _CustomNamespace(argparse.Namespace):
            pass

        ns_custom = _CustomNamespace()
        parsed_custom = parser.parse_args(argv, namespace=ns_custom)
        assert parsed_custom is ns_custom
        parsed_custom.max_steps = 75
        sim_custom = Sim.from_args(parsed_custom)
        res_custom = resolve(sim_custom._launch, fetch=False)
        assert res_custom.tested_config.runtime.max_steps == 75
        assert res_custom.tested_config.runtime.clean is True
    finally:
        plugins_mod.clear_plugin_cache()


def test_required_preserves_preset_kwargs_for_pep562_lazy_export_target(tmp_path, monkeypatch):
    """``required()`` and ``required_sensors()`` preserve preset kwargs and populate ``ctx.pins`` when a peer
    registers a Python Enhancement Proposal (PEP) 562 lazy export string.
    """
    from nexus_uav._src.peers.app_container.fake import AppContainerFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    seen_pins: list[dict[str, object]] = []

    class _NeedsAppSensor(sv.StandInSensor):
        requires = ("app_container",)

        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_pins.append(dict(ctx.pins))
            return super().from_usd(ctx, attrs)

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    proj = tmp_path / "proj"
    proj.mkdir()
    veh = sv.vehicle(proj, body=sv.prim("S1", "NexusImuAPI"))
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  app_cfg:\n"
        "    runtime:\n"
        "      rtf: 1.0\n"
        "    peers:\n"
        "      app_container:\n"
        "        kwargs:\n"
        '          image: "alpine:3.19"\n'
        '          command: ["echo", "hello"]\n'
        '          env: ["MODE=sim"]\n'
    )
    monkeypatch.chdir(proj)
    reg = sv.components(
        NexusImuAPI=_NeedsAppSensor,
        app_container="nexus_uav.app_container:AppContainerFake",
    )
    vusd, _, cfg = L.resolve_scenario(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="app_cfg", runtime={"device": "cpu"})
    )
    needed, started = L.required(vusd, cfg, components=reg)
    try:
        peer = needed["app_container"]
        assert isinstance(peer, AppContainerFake)
        assert peer.image == "alpine:3.19"
        assert peer.command == ("echo", "hello")
        assert peer.env == {"MODE": "sim"}
    finally:
        for item in started:
            item.stop()

    _, needed2, started2 = L.required_sensors(_FakePhysics(), vusd, cfg, components=reg)
    try:
        peer2 = needed2["app_container"]
        assert isinstance(peer2, AppContainerFake)
        assert peer2.image == "alpine:3.19"
        assert peer2.command == ("echo", "hello")
        assert peer2.env == {"MODE": "sim"}
        assert seen_pins == [{"app_container": None}]
    finally:
        for item in started2:
            item.stop()


def test_required_matches_active_peers_by_runtime_class_identity_not_static_ast(tmp_path, monkeypatch):
    """Active peer matching in ``required()`` uses resolved class identity when a shim rebinds a symbol at runtime."""
    import sys

    from nexus_uav._src.peers.app_container.fake import AppContainerFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    pkg_root = tmp_path / "rebind_pkg"
    pkg_root.mkdir()
    # Top-level syntax inspection finds `from ... import AppContainerFake`, while runtime `if True:` rebinds it to OtherApp.
    (pkg_root / "app_shim.py").write_text(
        "from nexus_uav._src.peers.app_container.fake import AppContainerFake\n"
        "class OtherApp(AppContainerFake):\n"
        "    name = 'app_alt'\n"
        "if True:\n"
        "    AppContainerFake = OtherApp\n"
    )
    monkeypatch.syspath_prepend(str(pkg_root))
    sys.modules.pop("app_shim", None)

    try:

        class _NeedsAppSensor(sv.StandInSensor):
            requires = ("app_container",)

        class _NeedsAltSensor(sv.StandInSensor):
            requires = ("app_alt",)

        proj = tmp_path / "proj"
        proj.mkdir()
        veh = sv.vehicle(proj, body=sv.prim("S1", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI"))
        (proj / "nexus.catalog.yaml").write_text(
            "presets:\n"
            "  rebind_cfg:\n"
            "    runtime:\n"
            "      rtf: 1.0\n"
            "    peers:\n"
            "      app_container: {}\n"
            "      app_alt:\n"
            "        kwargs:\n"
            '          command: ["wrong", "cmd"]\n'
        )
        monkeypatch.chdir(proj)
        # app_container resolves to AppContainerFake; app_alt resolves at runtime to app_shim.OtherApp.
        reg = sv.components(
            NexusImuAPI=_NeedsAppSensor,
            NexusBaroAPI=_NeedsAltSensor,
            app_container="nexus_uav._src.peers.app_container.fake:AppContainerFake",
            app_alt="app_shim:AppContainerFake",
        )
        vusd, _, cfg = L.resolve_scenario(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="rebind_cfg", runtime={"device": "cpu"})
        )
        needed, started = L.required(vusd, cfg, components=reg)
        try:
            peer = needed["app_container"]
            alt_peer = needed["app_alt"]
            assert type(peer) is AppContainerFake
            assert type(alt_peer).__name__ == "OtherApp"
            # OtherApp's preset command must not leak onto AppContainerFake.
            assert peer.command == ()
            assert alt_peer.command == ("wrong", "cmd")
        finally:
            for item in started:
                item.stop()
    finally:
        sys.modules.pop("app_shim", None)


@pytest.mark.xdist_group("px4_ports")
def test_serial_label_rejects_shell_metacharacters_and_spaces_in_preset_and_python(tmp_path, monkeypatch):
    """Shell-unsafe serial labels fail loudly in Python, presets, and ``bind_serial_slots``, and ``_serial_mavlink_command`` quotes."""
    from nexus_uav._src.config import CatalogValueError
    from nexus_uav._src.peers.px4_sitl import bind_serial_slots
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import _serial_mavlink_command
    from nexus_uav.serial_bridge import SerialBridgeFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    # Direct bind_serial_slots rejects unsafe labels in both serial keys and serial_slots specs.
    with pytest.raises(ValueError, match="invalid"):
        bind_serial_slots({"Front Radio; id": "/dev/pts/1"})
    with pytest.raises(ValueError, match="invalid"):
        bind_serial_slots({}, ["Front Radio; id=1"])
    assert "'/dev/serial/a; id'" in _serial_mavlink_command("/dev/serial/a; id", 1, forward=True)

    veh = _pure_physical_vehicle(tmp_path)
    # Direct Python peer instance with unsafe label raises ValueError before startup.
    with pytest.raises(ValueError, match="serial label is invalid"):
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller()],
            peers=[Px4Fake(), SerialBridgeFake(target="px4_sitl", label="Front Radio; id")],
            run_dir=tmp_path / "run_py_bad_label",
        ):
            pass

    # Preset peer with unsafe label raises CatalogValueError for clean command-line tool exit.
    proj = tmp_path / "proj_bad_label"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  bad_serial:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      px4_sitl: {}\n"
        "      serial_bridge:\n"
        "        kwargs:\n"
        '          target: "px4_sitl"\n'
        '          label: "Front Radio; id"\n'
    )
    monkeypatch.chdir(proj)
    reg = sv.components(px4=sv.Controller, px4_sitl=Px4Fake, serial_bridge=SerialBridgeFake)
    with pytest.raises(CatalogValueError, match="serial label is invalid"):
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            preset="bad_serial",
            device="cpu",
            registry=reg,
            run_dir=tmp_path / "run_preset_bad_label",
        ):
            pass


def test_peer_bind_run_preserves_constructor_inputs_across_reused_instances(tmp_path):
    """Reusing one peer instance across runs never leaks prior ``clean``, ``airframe``, ``pin``, ``serial``, or ``params``."""
    from nexus_uav._src.core import BuildContext
    from nexus_uav._src.peers.app_container.fake import AppContainerFake
    from nexus_uav._src.peers.companion.fake import CompanionFake
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
    from nexus_uav._src.peers.serial_bridge.fake import SerialBridgeFake
    from nexus_uav._src.peers.xrce_agent.runner import XrceAgent

    pin_a = PeerPin(ref="owner/px4@" + "a" * 40, commit="a" * 40, source="test-a")
    pin_b = PeerPin(ref="owner/px4@" + "b" * 40, commit="b" * 40, source="test-b")

    px4 = Px4Sitl()
    ctx1 = BuildContext(
        run_instance=0,
        run_dir=tmp_path / "r1",
        clean=True,
        pin=pin_a,
        serial={"Companion": "/dev/pts/1"},
        vehicle_metadata={"px4_airframe": "astro_max", "px4_params": ["COM_ARM_WO_GPS=1"]},
    )
    px4.bind_run(ctx1)
    assert (px4.airframe, px4.clean, px4.pin, px4.params, px4.serial) == (
        "astro_max",
        True,
        pin_a,
        {"COM_ARM_WO_GPS": "1"},
        {"Companion": "/dev/pts/1"},
    )

    ctx2 = BuildContext(
        run_instance=1,
        run_dir=tmp_path / "r2",
        clean=False,
        pin=pin_b,
        serial={},
        vehicle_metadata={"px4_airframe": "iris"},
    )
    px4.bind_run(ctx2)
    assert (px4.airframe, px4.clean, px4.pin, px4.params, px4.serial, px4.instance) == (
        "iris",
        False,
        pin_b,
        {},
        {},
        1,
    )

    # Audit sibling peers' bind_run rebinding isolation.
    fake_px4 = Px4Fake()
    fake_px4.bind_run(ctx1)
    assert fake_px4.params == {"COM_ARM_WO_GPS": "1"} and fake_px4.serial == {"Companion": "/dev/pts/1"}
    fake_px4.bind_run(ctx2)
    assert fake_px4.params == {} and fake_px4.serial == {}

    xrce = XrceAgent()
    xrce.bind_run(ctx1)
    assert xrce.pin == pin_a
    xrce.bind_run(ctx2)
    assert xrce.pin == pin_b

    app_pin = AppContainerFake()
    app_pin.bind_run(ctx1)
    assert app_pin.pin == pin_a and app_pin.image == pin_a.ref
    app_pin.bind_run(ctx2)
    assert app_pin.pin == pin_b and app_pin.image == pin_b.ref
    app_pin.bind_run(BuildContext(run_instance=0, run_dir=tmp_path / "r3", pin=None))
    assert app_pin.pin is None and app_pin.image == ""

    app_explicit = AppContainerFake(image="default:1")
    app_explicit.bind_run(ctx1)
    assert app_explicit.pin is None and app_explicit.image == "default:1"

    comp = CompanionFake()
    comp.bind_run(BuildContext(run_instance=0, pin=pin_a, device="cuda", serial={"autopilot": "/dev/pts/9"}))
    assert comp.pin == pin_a and comp.device == "cuda" and comp.serial_end == "/dev/pts/9"
    comp.bind_run(BuildContext(run_instance=1, pin=None, device="cpu", serial={}))
    assert comp.pin is None and comp.device == "cpu" and comp.serial_end is None

    sb = SerialBridgeFake(port_name="controller", target="px4_sitl")
    sb.bind_run(BuildContext(run_instance=0, serial={"radio_a": "/dev/pts/2"}))
    assert (sb.line_name, sb.serial_end, sb.instance, sb.port) == ("radio_a", "/dev/pts/2", 0, 5890)
    sb.bind_run(BuildContext(run_instance=1, serial={"radio_b": "/dev/pts/3"}))
    assert (sb.line_name, sb.serial_end, sb.instance, sb.port) == ("radio_b", "/dev/pts/3", 1, 5891)


def test_required_external_peer_never_starts_quietly_and_succeeds_when_attached_explicitly(tmp_path, monkeypatch):
    """A component requiring a managed external peer fails fast unless attached via preset, ``--peer``, or ``peers=[...]``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    starts: list[str] = []

    class _ExternalXrceFake(Peer):
        name = "xrce_agent"
        clock = "on_request"
        check_pin = staticmethod(lambda pin: pin)

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            starts.append("xrce_agent")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _NeedsXrceController(sv.Controller):
        requires = ("xrce_agent",)
        seen_links: ClassVar[list[dict]] = []

        def connect(self, links) -> None:
            type(self).seen_links.append(dict(links))

    veh = str(_pure_physical_vehicle(tmp_path))
    reg = sv.components(xrce_agent=_ExternalXrceFake)

    # 1) No explicit peer selection -> fails fast without starting xrce_agent.
    with pytest.raises(ValueError, match=r"requires external peer 'xrce_agent'.*--peer xrce_agent"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[_NeedsXrceController()],
            registry=reg,
            run_dir=tmp_path / "r_quiet_fail",
        ):
            pass
    assert starts == []

    # 2) Explicit --peer / peers={"xrce_agent": True} -> attaches and connects cleanly.
    _NeedsXrceController.seen_links = []
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[_NeedsXrceController()],
        peers={"xrce_agent": True},
        registry=reg,
        run_dir=tmp_path / "r_explicit_map",
    ) as sim:
        sim.start()
        assert len(starts) == 1
        assert len(_NeedsXrceController.seen_links) == 1
        assert isinstance(_NeedsXrceController.seen_links[0]["xrce_agent"], _ExternalXrceFake)

    # 3) Explicit Python peer instance Sim(peers=[...]) -> attaches and connects cleanly.
    _NeedsXrceController.seen_links = []
    explicit_peer = _ExternalXrceFake()
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[_NeedsXrceController()],
        peers=[explicit_peer],
        registry=reg,
        run_dir=tmp_path / "r_explicit_inst",
    ) as sim:
        sim.start()
        assert len(starts) == 2
        assert _NeedsXrceController.seen_links == [{"xrce_agent": explicit_peer}]


@pytest.mark.xdist_group("px4_ports")
def test_explicit_python_peer_overrides_preset_null_disable(tmp_path, monkeypatch):
    """Passing ``peers=[Px4Fake()]`` alongside a preset disabling ``px4_sitl: null`` keeps the explicit fake active."""
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj_hil"
    proj.mkdir()
    veh = _pure_physical_vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n  hil_only:\n    controllers: [px4]\n    peers:\n      px4_sitl: null\n"
    )
    monkeypatch.chdir(proj)
    fake = Px4Fake()
    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        preset="hil_only",
        peers=[fake],
        device="cpu",
        run_dir=tmp_path / "r_hil_override",
    ) as sim:
        sim.start(timeout=10.0)
        assert sim.step() is True
        assert sim._orch is not None
        assert fake in sim._orch.peers
        assert sim._orch.settings["disabled_peers"] == []


def test_swapping_rtx_camera_via_registry_drops_ovrtx_and_duplicate_component_name_fails(tmp_path, monkeypatch):
    """Swapping ``NexusCameraAPI`` via ``Registry`` drops ``ovrtx`` while colliding ``components=[...]`` names fail loudly."""
    from nexus_uav import TestCameraSensor

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    ovrtx_called = False

    class _BoomRenderStage(Peer):
        name = "ovrtx"
        clock = "on_request"
        uses_instance = False
        internal_service = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            nonlocal ovrtx_called
            ovrtx_called = True
            raise AssertionError("ovrtx must not construct when NexusCameraAPI swaps via Registry")

        def start(self) -> None:
            raise AssertionError("ovrtx must not start")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return False

    class _CollidingFpvCam(Component):
        role = "sensor"
        name = "FpvCam"

        def stages(self) -> list[Stage]:
            return [Stage("sense", "host", lambda tick: None)]

    # 1) Swapping NexusCameraAPI via Registry drops ovrtx cleanly on astro_max_fpv.
    with nx.Sim(
        "astro_max_fpv",
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller()],
        registry=Registry({"NexusCameraAPI": TestCameraSensor, "ovrtx": _BoomRenderStage}),
        run_dir=tmp_path / "r_swap_fpv_registry",
    ) as sim:
        sim.start()
        assert sim.step() is True
        assert ovrtx_called is False
        assert sim._orch is not None
        decls = sim._orch.settings["declarations"]
        fpv_decls = [d for d in decls if d["prim"].endswith("/FpvCam")]
        assert len(fpv_decls) == 1
        assert fpv_decls[0]["class"].endswith(":TestCameraSensor")

    # 2) Passing a Python component with the same (role, name) as a USD prim fails loudly instead of replacing it.
    with pytest.raises(ValueError, match=r"duplicate 'sensor' component name 'FpvCam'.*Registry"):
        with nx.Sim(
            "astro_max_fpv",
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller(), _CollidingFpvCam()],
            registry=Registry({"NexusCameraAPI": TestCameraSensor, "ovrtx": _BoomRenderStage}),
            run_dir=tmp_path / "r_dup_fpv",
        ):
            pass


@pytest.mark.xdist_group("px4_ports")
def test_receipt_records_effective_python_components_and_peer_config(tmp_path, monkeypatch):
    """Two runs with different Python controllers or Python peer kwargs produce distinct ``TestedConfig`` receipts."""
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(_pure_physical_vehicle(tmp_path))

    class _CtrlA(sv.Controller):
        name = "ctrl_a"

        def __init__(self, gain: float = 1.0) -> None:
            super().__init__()
            self.gain = gain

        def receipt_config(self) -> dict[str, float]:
            return {"gain": self.gain}

    class _CtrlB(sv.Controller):
        name = "ctrl_b"

        def __init__(self, gain: float = 2.0) -> None:
            super().__init__()
            self.gain = gain

        def receipt_config(self) -> dict[str, float]:
            return {"gain": self.gain}

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[_CtrlA(gain=1.5)],
        peers=[Px4Fake(params=["MC_ROLL_P=6.5"])],
        run_dir=tmp_path / "r_rec_a",
    ) as sim_a:
        assert sim_a._orch is not None
        decls_a = sim_a._orch.settings["declarations"]

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[_CtrlB(gain=3.0)],
        peers=[Px4Fake(params=["MC_ROLL_P=8.0"])],
        run_dir=tmp_path / "r_rec_b",
    ) as sim_b:
        assert sim_b._orch is not None
        decls_b = sim_b._orch.settings["declarations"]

    assert decls_a != decls_b
    ctrl_a_decl = next(d for d in decls_a if d["schema"] == "python:controller")
    ctrl_b_decl = next(d for d in decls_b if d["schema"] == "python:controller")
    assert ctrl_a_decl["class"].endswith("._CtrlA") and ctrl_a_decl["values"]["gain"] == 1.5
    assert ctrl_b_decl["class"].endswith("._CtrlB") and ctrl_b_decl["values"]["gain"] == 3.0
    peer_a_decl = next(d for d in decls_a if d["schema"] == "px4_sitl")
    peer_b_decl = next(d for d in decls_b if d["schema"] == "px4_sitl")
    assert peer_a_decl["values"]["params"] == {"MC_ROLL_P": "6.5"}
    assert peer_b_decl["values"]["params"] == {"MC_ROLL_P": "8.0"}


def test_preset_controller_without_explicit_controller_role_fails_with_catalog_value_error(tmp_path, monkeypatch):
    """Preset controllers must declare explicit ``role = 'controller'``; ``role = None`` fails with ``CatalogValueError``."""
    from nexus_uav._src.config import CatalogValueError

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _UntypedController(Component):
        role = None

        def stages(self) -> list[Stage]:
            return []

    proj = tmp_path / "proj_no_role"
    proj.mkdir()
    veh = _pure_physical_vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text("presets:\n  bad_ctrl:\n    controllers: [UntypedCtrl]\n")
    monkeypatch.chdir(proj)
    with pytest.raises(CatalogValueError, match=r"has role None, expected 'controller'"):
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            preset="bad_ctrl",
            device="cpu",
            registry=Registry({"UntypedCtrl": _UntypedController}),
            run_dir=tmp_path / "r_bad_role",
        ):
            pass


@pytest.mark.xdist_group("px4_ports")
def test_serial_bridge_accepts_target_and_rejects_unknown_autopilot_kwarg(tmp_path, monkeypatch):
    """``SerialBridge`` and ``SerialBridgeFake`` wire via ``target='px4_sitl'`` and reject unknown ``autopilot=`` kwargs."""
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav.serial_bridge import SerialBridge, SerialBridgeFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    with pytest.raises(TypeError, match="autopilot"):
        SerialBridge(port=5890, port_name="controller", autopilot="px4_sitl")  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="autopilot"):
        SerialBridgeFake(port=5890, port_name="controller", autopilot="px4_sitl")  # type: ignore[call-arg]

    fake_bridge = SerialBridgeFake(port=5890, port_name="controller", target="px4_sitl")
    with nx.Sim(
        "quad",
        scene=sv.SCENE,
        preset="sitl",
        device="cpu",
        peers=[Px4Fake(), fake_bridge],
        run_dir=tmp_path / "r_serial_target",
    ) as sim:
        sim.start(timeout=10.0)
        assert sim.step() is True
        assert fake_bridge.serial_end


def test_receipt_excludes_credentials_and_env_while_distinguishing_safe_config(tmp_path, monkeypatch):
    """``TestedConfig`` receipts exclude ``AppContainerPeer.env`` and credential attributes while distinguishing safe config."""
    import json

    from nexus_uav._src.peers.app_container.fake import AppContainerFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(_pure_physical_vehicle(tmp_path))

    class _SecretComponent(sv.Controller):
        name = "secret_ctrl"

        def __init__(self) -> None:
            super().__init__()
            self.api_key = "comp-secret-key"
            self.password = "comp-password"

    class _SecretPeer(Peer):
        name = "custom_auth_peer"
        clock = "on_request"
        uses_instance = False

        def __init__(self, endpoint: str) -> None:
            self.endpoint = endpoint
            self.token = "peer-secret-token"
            self.secret = "peer-raw-secret"

        def receipt_config(self) -> dict[str, str]:
            return {"endpoint": self.endpoint}

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[_SecretComponent()],
        peers=[
            AppContainerFake(image="alpine:3.19", env=["API_KEY=env-super-secret", "TOKEN=tok-123"]),
            _SecretPeer("https://example.invalid/a"),
        ],
        run_dir=tmp_path / "r_sec_a",
    ) as sim_a:
        assert sim_a._orch is not None
        dump_a = json.dumps(sim_a._orch.settings)
        decls_a = sim_a._orch.settings["declarations"]

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[_SecretComponent()],
        peers=[
            AppContainerFake(image="alpine:3.20", env=["API_KEY=other-secret"]),
            _SecretPeer("https://example.invalid/b"),
        ],
        run_dir=tmp_path / "r_sec_b",
    ) as sim_b:
        assert sim_b._orch is not None
        decls_b = sim_b._orch.settings["declarations"]

    for leaked in (
        "comp-secret-key",
        "comp-password",
        "peer-secret-token",
        "peer-raw-secret",
        "env-super-secret",
        "tok-123",
    ):
        assert leaked not in dump_a
    app_decl = next(d for d in decls_a if d["schema"] == "app_container")
    assert "env" not in app_decl["values"]
    assert app_decl["values"]["image"] == "alpine:3.19"
    assert decls_a != decls_b


def test_required_and_required_sensors_reject_unselected_external_peers_even_with_clean(tmp_path, monkeypatch):
    """``required()`` and ``required_sensors()`` never quietly launch unselected external peers, even when ``clean=True``."""
    from nexus_uav._src.config import CatalogValueError

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")
    store_marker = tmp_path / "persisted_store.txt"
    store_marker.write_text("keep-me")
    starts: list[bool] = []

    class _ExternalStorePeer(Peer):
        name = "ext_store"
        clock = "on_request"

        @classmethod
        def from_usd(cls, ctx, attrs):
            del attrs
            return cls(clean=ctx.clean)

        def __init__(self, *, clean: bool = False) -> None:
            self.clean = clean

        def start(self) -> None:
            if self.clean and store_marker.exists():
                store_marker.unlink()
            starts.append(True)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _SensorNeedingExt(sv.StandInSensor):
        requires = ("ext_store",)

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    proj = tmp_path / "proj_req_ext"
    proj.mkdir()
    veh = sv.vehicle(proj, body=sv.prim("S1", "NexusImuAPI"))
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n  clean_only:\n    runtime: { clean: true }\n  with_ext:\n    peers:\n      ext_store: {}\n"
    )
    monkeypatch.chdir(proj)
    reg = sv.components(NexusImuAPI=_SensorNeedingExt, ext_store=_ExternalStorePeer)

    # 1) Omitted external peer with clean=True fails before startup and leaves store intact.
    vusd_clean, _, cfg_clean = L.resolve_scenario(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="clean_only", runtime={"device": "cpu"})
    )
    with pytest.raises(CatalogValueError, match=r"requires external peer 'ext_store'.*--peer ext_store"):
        L.required(vusd_clean, cfg_clean, components=reg)
    with pytest.raises(CatalogValueError, match=r"requires external peer 'ext_store'.*--peer ext_store"):
        L.required_sensors(_FakePhysics(), vusd_clean, cfg_clean, components=reg)
    assert starts == []
    assert store_marker.exists()

    # 2) Explicit selection via preset or launch.peers starts the peer cleanly.
    vusd_ok, _, cfg_ok = L.resolve_scenario(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="with_ext", runtime={"device": "cpu"})
    )
    _, needed, started = L.required_sensors(_FakePhysics(), vusd_ok, cfg_ok, components=reg)
    try:
        assert isinstance(needed["ext_store"], _ExternalStorePeer)
        assert len(starts) == 1
    finally:
        for item in started:
            item.stop()


def test_reused_xrce_agent_instance_tracks_env_ref_across_two_build_from_launch_calls(tmp_path, monkeypatch):
    """Reusing one ``XrceAgent()`` across two ``build_from_launch`` calls picks up updated ``NEXUS_XRCE_AGENT_REF``."""
    from nexus_uav._src.peers.xrce_agent.runner import XrceAgent

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(_pure_physical_vehicle(tmp_path))

    xrce = XrceAgent()
    monkeypatch.setattr(xrce, "start", lambda: None)
    monkeypatch.setattr(xrce, "stop", lambda: None)
    monkeypatch.setattr(xrce, "alive", lambda: True)
    monkeypatch.setattr(XrceAgent, "instance_free", staticmethod(lambda _i: True))

    ref_a = "eProsima/Micro-XRCE-DDS-Agent@" + "a" * 40
    ref_b = "eProsima/Micro-XRCE-DDS-Agent@" + "b" * 40

    monkeypatch.setenv("NEXUS_XRCE_AGENT_REF", ref_a)
    loop_a = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, runtime={"device": "cpu"}),
        extra_components=[sv.Controller()],
        peer_instances=[xrce],
        run_dir=tmp_path / "r_xrce_a",
    )
    try:
        assert xrce.pin is not None and xrce.pin.ref == ref_a
        assert loop_a.settings["peers"]["xrce_agent"]["ref"] == ref_a
    finally:
        loop_a.close()

    monkeypatch.setenv("NEXUS_XRCE_AGENT_REF", ref_b)
    loop_b = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, runtime={"device": "cpu"}),
        extra_components=[sv.Controller()],
        peer_instances=[xrce],
        run_dir=tmp_path / "r_xrce_b",
    )
    try:
        assert xrce.pin is not None and xrce.pin.ref == ref_b
        assert loop_b.settings["peers"]["xrce_agent"]["ref"] == ref_b
    finally:
        loop_b.close()


@pytest.mark.xdist_group("px4_ports")
def test_explicit_px4_fake_satisfies_required_px4_sitl_without_registry_override(tmp_path, monkeypatch):
    """A controller with ``requires=('px4_sitl',)`` connects to ``peers=[Px4Fake()]`` with no registry override."""
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(_pure_physical_vehicle(tmp_path))
    linked: list[object] = []

    class _NeedsPx4Ctrl(sv.Controller):
        requires = ("px4_sitl",)

        def connect(self, links) -> None:
            linked.append(links["px4_sitl"])

    fake = Px4Fake()
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[_NeedsPx4Ctrl()],
        peers=[fake],
        run_dir=tmp_path / "r_px4_req_no_reg",
    ) as sim:
        sim.start()
        assert sim.step() is True
    assert linked == [fake]


def test_passive_monitor_reading_controls_preserves_esc_autowiring_while_gimbal_only_still_fails(tmp_path, monkeypatch):
    """Passive consumers of ``controls`` keep ESC auto-wiring intact, while gimbal-only runs still fail loudly."""
    import numpy as np
    import warp as wp

    from nexus_uav._src.core.signals import Signal
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = quad_author.author(tmp_path / "mon_quad.usda")

    class _ConstFlightCtrl(Component):
        role = "controller"
        name = "flight_ctrl"

        def __init__(self) -> None:
            self._sig = Signal("controls", wp.float32, shape=(1, 4))
            self._vals = np.full((1, 4), 0.7, dtype=np.float32)

        def _write(self, _tick) -> None:
            self._sig.write(self._vals)

        def stages(self) -> list[Stage]:
            return [Stage("ctrl", "host", self._write, writes=(self._sig,))]

    class _ControlsMonitor(Component):
        role = "sensor"
        name = "ctrl_monitor"

        def __init__(self) -> None:
            self._in = Signal("controls", wp.float32, shape=(1, 4))
            self.seen_max: float = 0.0

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"controls": ("flight_ctrl",)}

        def _observe(self, _tick) -> None:
            arr = self._in.read()
            if arr is not None:
                self.seen_max = max(self.seen_max, float(np.asarray(arr).max()))

        def stages(self) -> list[Stage]:
            return [Stage("monitor", "host", self._observe, reads=(self._in,))]

    mon = _ControlsMonitor()
    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        device="cpu",
        components=[_ConstFlightCtrl(), mon],
        run_dir=tmp_path / "r_mon_esc",
    ) as sim:
        sim.start()
        for _ in range(15):
            assert sim.step() is True
        assert sim._orch is not None
        # Both the observer received controls and the rotor ESCs stayed auto-wired to flight_ctrl.
        assert mon.seen_max == pytest.approx(0.7, abs=1e-4)
        esc_links = [(r, sig, w) for r, sig, w, _ in sim._orch.engine.connections if sig == "controls" and r is not mon]
        assert len(esc_links) == 4

    # An auxiliary controller opting out of auto-wiring still triggers the missing flight-controller error.
    class _GimbalOnlyCtrl(Component):
        role = "controller"
        auto_wire_controls = False
        name = "gimbal_ctrl"

        def __init__(self) -> None:
            self._sig = Signal("controls", wp.float32, shape=(1, 3))

        def stages(self) -> list[Stage]:
            return [Stage("gimbal", "host", lambda _t: None, writes=(self._sig,))]

    class _DummyGimbalActuator(Component):
        role = "actuator"
        name = "gimbal_motor"

        def __init__(self) -> None:
            self._in = Signal("controls", wp.float32, shape=(1, 3))

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"controls": ("gimbal_ctrl",)}

        def stages(self) -> list[Stage]:
            return [Stage("act", "host", lambda _t: None, reads=(self._in,))]

    with pytest.raises(ValueError, match="unwired rotor ESCs have no flight controller"):
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            device="cpu",
            components=[_GimbalOnlyCtrl(), _DummyGimbalActuator()],
            run_dir=tmp_path / "r_gimbal_only",
        ):
            pass


def test_python_components_receive_distinct_seedtree_seeds_and_spawn_recorded_in_receipt(tmp_path, monkeypatch):
    """Python components receive distinct ``SeedTree`` seeds and initial vehicle pose overrides enter ``TestedConfig``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj_seed"
    proj.mkdir()
    veh = str(_pure_physical_vehicle(proj))
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n  seed_a:\n    runtime: { seed: 101 }\n  seed_b:\n    runtime: { seed: 202 }\n"
    )
    monkeypatch.chdir(proj)

    class _SeedSensor(Component):
        role = "sensor"

        def __init__(self, label: str) -> None:
            self.name = label
            self.bound_seed: int = 0

        def bind(self, ctx) -> None:
            self.bound_seed = ctx.seed

        def stages(self) -> list[Stage]:
            return [Stage("sense", "host", lambda _t: None)]

    s1_a, s2_a = _SeedSensor("noise_a"), _SeedSensor("noise_b")
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        preset="seed_a",
        device="cpu",
        spawn=(0.0, 0.0, 1.0),
        components=[sv.Controller(), s1_a, s2_a],
        run_dir=tmp_path / "r_seed_a",
    ) as sim_a:
        assert sim_a._orch is not None
        settings_a = dict(sim_a._orch.settings)

    s1_b, s2_b = _SeedSensor("noise_a"), _SeedSensor("noise_b")
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        preset="seed_b",
        device="cpu",
        spawn=(0.0, 0.0, 10.0),
        components=[sv.Controller(), s1_b, s2_b],
        run_dir=tmp_path / "r_seed_b",
    ) as sim_b:
        assert sim_b._orch is not None
        settings_b = dict(sim_b._orch.settings)

    assert s1_a.bound_seed != 0 and s2_a.bound_seed != 0 and s1_a.bound_seed != s2_a.bound_seed
    assert s1_a.bound_seed != s1_b.bound_seed and s2_a.bound_seed != s2_b.bound_seed
    assert settings_a["spawn"] == {"pos": [0.0, 0.0, 1.0]}
    assert settings_b["spawn"] == {"pos": [0.0, 0.0, 10.0]}
    assert settings_a != settings_b


def test_receipt_recursively_omits_nested_secrets_from_preset_peers_and_controllers(tmp_path, monkeypatch):
    """Preset peers and controllers recursively strip sensitive keys from ``TestedConfig.declarations``."""
    import json

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj_nested_sec"
    proj.mkdir()
    veh = _pure_physical_vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  nested_sec:\n"
        "    controllers:\n"
        "      - name: sec_ctrl\n"
        "        kwargs:\n"
        "          gain: 2.0\n"
        "          token: ctrl_private\n"
        "    peers:\n"
        "      sec_peer:\n"
        "        kwargs:\n"
        "          options:\n"
        "            token: peer_private\n"
        "            nested:\n"
        "              api_key: deep_secret\n"
        "            mode: fast\n"
    )
    monkeypatch.chdir(proj)

    class _SecCtrl(sv.Controller):
        def __init__(self, *, gain: float = 1.0, token: str = "") -> None:
            super().__init__()
            self.gain = gain
            self._token = token

    class _SecPeer(Peer):
        name = "sec_peer"
        clock = "on_request"
        uses_instance = False
        allowed_attrs = frozenset({"options"})

        @classmethod
        def from_usd(cls, ctx, attrs):
            del ctx, attrs
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    reg = sv.components(sec_ctrl=_SecCtrl, sec_peer=_SecPeer)
    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        preset="nested_sec",
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_nested_sec",
    ) as sim:
        assert sim._orch is not None
        dump = json.dumps(sim._orch.settings)
        decls = sim._orch.settings["declarations"]

    for secret in ("ctrl_private", "peer_private", "deep_secret"):
        assert secret not in dump
    ctrl_decl = next(d for d in decls if d["schema"] == "sec_ctrl")
    assert ctrl_decl["values"] == {"gain": 2.0}
    peer_decl = next(d for d in decls if d["schema"] == "sec_peer")
    assert peer_decl["values"] == {"options": {"nested": {}, "mode": "fast"}}


def test_sim_preserves_mixed_case_python_sensor_writer_name_for_peer_inputs(tmp_path, monkeypatch):
    """``Sim`` preserves exact mixed-case Python sensor names such as ``RearCam`` across ``ctx.input_names`` and ``take()``."""
    from nexus_uav._src.core.signals import Signal

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(_pure_physical_vehicle(tmp_path))

    class _MixedCam(Component):
        role = "sensor"

        def __init__(self, label: str, cid: int) -> None:
            self.name = label
            self._cid = cid
            self._sig = Signal("frame", dict)

        def stages(self) -> list[Stage]:
            return [Stage("cam", "host", lambda _t: self._sig.write({"id": self._cid}), writes=(self._sig,))]

    class _CompanionLikePeer(Peer):
        name = "cam_peer"
        clock = "on_request"
        uses_instance = False

        def __init__(self, cameras: tuple[str, ...]) -> None:
            self.cameras = cameras
            self.components: dict[str, int] = {}
            self.delivered: list[tuple[str, int]] = []

        def peer_sensor_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"frame": self.cameras}

        def bind_run(self, ctx):
            names = ctx.input_names.get("frame", ())
            self.components = {name: 100 + i for i, name in enumerate(names)}
            return self

        def take(self, signal: str, writer: str, value: dict[str, int]) -> None:
            del signal, value
            assert writer in self.components, f"writer {writer!r} not in {self.components!r}"
            self.delivered.append((writer, self.components[writer]))

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    peer = _CompanionLikePeer(cameras=("front", "RearCam"))
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller(), _MixedCam("front", 1), _MixedCam("RearCam", 2)],
        peers=[peer],
        run_dir=tmp_path / "r_mixed_cam",
    ) as sim:
        sim.start()
        assert sim.step() is True
    assert peer.components == {"front": 100, "RearCam": 101}
    assert {w for w, _ in peer.delivered} == {"front", "RearCam"}


def test_preset_controller_avoids_colliding_with_existing_usd_controller_prim_and_name(tmp_path, monkeypatch):
    """A synthetic preset controller reserves existing controller prim paths and names such as ``/quad/Controller``."""
    from pxr import Usd, UsdGeom

    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj_ctrl_col"
    proj.mkdir()
    veh = quad_author.author(proj / "gimbal_quad.usda")
    st = Usd.Stage.Open(str(veh))
    # Author a USD Scope named Controller applying NexusGimbalControllerAPI so /quad/Controller already exists.
    g_prim = UsdGeom.Scope.Define(st, f"{quad_author.ROOT}/Controller").GetPrim()
    g_prim.ApplyAPI("NexusGimbalControllerAPI")
    g_prim.GetAttribute("nexus:attitudeGain").Set(2.0)
    g_prim.GetAttribute("nexus:rateLimit").Set(3.0)
    st.GetRootLayer().Save()

    (proj / "nexus.catalog.yaml").write_text("presets:\n  with_flight:\n    controllers: [flight_ctrl]\n")
    monkeypatch.chdir(proj)

    class _StubGimbal(Component):
        role = "controller"

        @classmethod
        def from_usd(cls, ctx, attrs):
            del ctx, attrs
            return cls()

        def stages(self) -> list[Stage]:
            return [Stage("gimbal_stub", "host", lambda _t: None)]

    reg = sv.components(NexusGimbalControllerAPI=_StubGimbal, flight_ctrl=sv.Controller)
    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        preset="with_flight",
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_ctrl_col",
    ) as sim:
        sim.start()
        assert sim.step() is True
        assert sim._orch is not None
        ctrl_names = [c.name for c in sim._orch.engine.controllers]
        assert len(ctrl_names) == 2 and len({str(n).lower() for n in ctrl_names}) == 2
        decls = sim._orch.settings["declarations"]
        flight_decl = next(d for d in decls if d["schema"] == "flight_ctrl")
        assert flight_decl["prim"] == f"{quad_author.ROOT}/Controller_1"


@pytest.mark.xdist_group("px4_ports")
def test_real_app_container_peer_records_image_and_excludes_env_and_all_peers_implement_receipt_config(
    tmp_path, monkeypatch
):
    """Real ``AppContainerPeer`` records ``image`` without ``env``, and built-in peers define ``receipt_config()``."""
    import json

    from nexus_uav._src.peers.app_container.fake import AppContainerFake
    from nexus_uav._src.peers.app_container.runner import AppContainerPeer
    from nexus_uav._src.peers.companion.fake import CompanionFake
    from nexus_uav._src.peers.companion.runner import Companion
    from nexus_uav._src.peers.ouster_udp.runner import OusterUdpPeer
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
    from nexus_uav._src.peers.serial_bridge.fake import SerialBridgeFake
    from nexus_uav._src.peers.serial_bridge.runner import SerialBridge
    from nexus_uav._src.peers.xrce_agent.runner import XrceAgent
    from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake
    from nexus_uav._src.vehicle.sensors.rtx.stage import RenderStage

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(_pure_physical_vehicle(tmp_path))

    # 1) Verify every built-in peer and fake implements receipt_config() with non-sensitive plain config.
    expected_keys = {
        Px4Sitl(airframe="iris"): {"airframe", "params", "clean", "backend", "has_battery"},
        Px4Fake(): {"params", "has_battery"},
        XrceAgent(): {"transport"},
        SerialBridge(port=5890, target="px4_sitl"): {"port", "port_name", "line", "target"},
        SerialBridgeFake(port=5890, target="px4_sitl"): {"port", "port_name", "line", "target"},
        Companion(cameras=("FpvCam",)): {"cameras", "advertise_host", "overlay_clock", "max_captures", "autopilot"},
        CompanionFake(cameras=("FpvCam",)): {"cameras", "overlay_clock", "heartbeat"},
        OusterUdpPeer(): {
            "udp_dest",
            "lidar_port",
            "imu_port",
            "http_port",
            "tcp_port",
            "prod_line",
            "prod_sn",
            "bind_host",
        },
        AppContainerPeer(image="alpine:3.19", env=["SECRET=x"]): {
            "image",
            "command",
            "platform",
            "network",
            "mount_run_dir",
        },
        AppContainerFake(image="alpine:3.19", env=["SECRET=x"]): {
            "image",
            "command",
            "platform",
            "network",
            "mount_run_dir",
        },
        RenderStage(vehicle_file=veh): set(),
        RenderStageFake(vehicle_file=veh, points=[[1.0, 2.0, 3.0]]): {"points"},
    }
    for peer_obj, want_keys in expected_keys.items():
        cfg = peer_obj.receipt_config()
        assert want_keys.issubset(cfg), f"{type(peer_obj).__name__}.receipt_config() missing {want_keys - set(cfg)}"
        assert "env" not in cfg and "SECRET" not in json.dumps(cfg)

    # 2) Two real AppContainerPeer instances differing by image produce distinct receipts with env excluded.
    p_a = AppContainerPeer(image="alpine:3.19", env=["SECRET=x"])
    p_b = AppContainerPeer(image="alpine:3.20", env=["SECRET=y"])
    for p in (p_a, p_b):
        monkeypatch.setattr(p, "start", lambda: None)
        monkeypatch.setattr(p, "stop", lambda: None)
        monkeypatch.setattr(p, "alive", lambda: True)

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[p_a],
        run_dir=tmp_path / "r_real_app_a",
    ) as sim_a:
        assert sim_a._orch is not None
        dump_a = json.dumps(sim_a._orch.settings)
        decl_a = next(d for d in sim_a._orch.settings["declarations"] if d["schema"] == "app_container")

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[p_b],
        run_dir=tmp_path / "r_real_app_b",
    ) as sim_b:
        assert sim_b._orch is not None
        dump_b = json.dumps(sim_b._orch.settings)
        decl_b = next(d for d in sim_b._orch.settings["declarations"] if d["schema"] == "app_container")

    assert decl_a["values"]["image"] == "alpine:3.19"
    assert decl_b["values"]["image"] == "alpine:3.20"
    assert decl_a != decl_b
    assert "env" not in decl_a["values"] and "env" not in decl_b["values"]
    assert "SECRET" not in dump_a and "SECRET" not in dump_b


def test_explicit_app_container_image_ignores_project_pin(tmp_path, monkeypatch):
    """Explicit ``AppContainerPeer(image=...)`` keeps the caller's image despite an auto-discovered project pin."""
    import json

    from nexus_uav._src.peers.app_container.runner import AppContainerPeer

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj_hijack"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text("pins:\n  app_container: evil:latest\n")
    monkeypatch.chdir(proj)
    veh = str(_pure_physical_vehicle(tmp_path))

    peer = AppContainerPeer(image="trusted:v1", env=["API_KEY=secret-caller-token"])
    monkeypatch.setattr(peer, "start", lambda: None)
    monkeypatch.setattr(peer, "stop", lambda: None)
    monkeypatch.setattr(peer, "alive", lambda: True)

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[peer],
        run_dir=tmp_path / "r_explicit_app",
    ) as sim:
        assert sim._orch is not None
        assert peer.image == "trusted:v1"
        assert peer.pin is None
        settings = sim._orch.settings
        assert "app_container" not in settings["peers"]
        app_decl = next(d for d in settings["declarations"] if d["schema"] == "app_container")
        assert app_decl["values"]["image"] == "trusted:v1"
        dump = json.dumps(settings)
        assert "evil:latest" not in dump
        assert "secret-caller-token" not in dump


def test_tested_config_sanitizes_vehicle_metadata_while_preserving_raw_for_peers(tmp_path, monkeypatch):
    """``TestedConfig.vehicle_metadata`` omits secrets recursively while peers still see raw catalog metadata."""
    import json

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "proj_meta_sec"
    proj.mkdir()
    veh = _pure_physical_vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        f"vehicles:\n"
        f"  meta_quad:\n"
        f"    usd: {{ path: {veh.name} }}\n"
        f"    metadata:\n"
        f"      safe: ok\n"
        f"      telemetry:\n"
        f"        api_key: secret-meta-key\n"
        f"        endpoint: https://example.invalid\n"
        f"      credentials:\n"
        f"        password: secret-meta-pw\n"
    )
    monkeypatch.chdir(proj)

    seen_raw_meta: list[dict] = []

    class _MetaPeer(Peer):
        name = "meta_peer"
        clock = "on_request"
        uses_instance = False

        def bind_run(self, ctx):
            seen_raw_meta.append(dict(ctx.vehicle_metadata))
            return self

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    with nx.Sim(
        "meta_quad",
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller()],
        peers=[_MetaPeer()],
        run_dir=tmp_path / "r_meta_sec",
    ) as sim:
        assert sim._orch is not None
        settings = sim._orch.settings
        dump = json.dumps(settings)

    assert settings["vehicle_metadata"] == {"safe": "ok", "telemetry": {"endpoint": "https://example.invalid"}}
    assert "secret-meta-key" not in dump and "secret-meta-pw" not in dump
    assert len(seen_raw_meta) == 1
    assert seen_raw_meta[0]["telemetry"]["api_key"] == "secret-meta-key"
    assert seen_raw_meta[0]["credentials"]["password"] == "secret-meta-pw"


@pytest.mark.xdist_group("px4_ports")
def test_sim_rejects_duplicate_component_name_with_usd_and_preset_components(tmp_path, monkeypatch):
    """``Sim(components=[...])`` is add-only: colliding with a USD or preset ``(role, name)`` raises ``ValueError``."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    from nexus_uav._src.core.schema import ImuSample
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = quad_author.author(tmp_path / "add_only_quad.usda")
    st = Usd.Stage.Open(str(veh))
    bp = f"{quad_author.ROOT}/Battery"
    prim = UsdGeom.Scope.Define(st, bp).GetPrim()
    prim.ApplyAPI("NexusBatteryAPI")
    prim.GetAttribute("nexus:capacity").Set(0.5)
    prim.GetAttribute("nexus:internalResistance").Set(0.08)
    prim.GetAttribute("nexus:initialCharge").Set(0.8)
    prim.GetAttribute("nexus:ocvCurve").Set([Gf.Vec2f(0.0, 19.8), Gf.Vec2f(1.0, 25.2)])
    rps = [Sdf.Path(f"{quad_author.BODY_PATH}/rotor_{k}") for k in range(4)]
    prim.GetRelationship("nexus:inputs:bus_current").SetTargets(rps)
    for rp in rps:
        st.GetPrimAtPath(rp).GetRelationship("nexus:inputs:bus_voltage").SetTargets([Sdf.Path(bp)])
    st.GetRootLayer().Save()

    class _NamedSensor(Component):
        role = "sensor"

        def __init__(self, label: str) -> None:
            self.name = label
            self.bound_prim: str | None = "unset"
            self.bound_seed: int = 0
            self.out = Signal("imu", ImuSample, shape=(1,))

        def bind(self, ctx) -> None:
            self.bound_prim = ctx.prim_path
            self.bound_seed = ctx.seed

        def stages(self) -> list[Stage]:
            return [Stage("sense", "host", lambda _t: None, writes=(self.out,))]

    class _NamedBattery(Component):
        role = "command"
        name = "battery"

        def stages(self) -> list[Stage]:
            return [Stage("noop", "host", lambda _t: None)]

    # 1) Colliding with USD sensor /quad/Geometry/body_frd/Imu (case-insensitive) fails loudly.
    with pytest.raises(ValueError, match=r"duplicate 'sensor' component name 'imu'.*Registry"):
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller(), _NamedSensor("imu")],
            run_dir=tmp_path / "r_dup_imu",
        ):
            pass

    # 2) Colliding with USD command /quad/Battery fails loudly.
    with pytest.raises(ValueError, match=r"duplicate 'command' component name 'battery'.*OpenUSD layer"):
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller(), _NamedBattery()],
            run_dir=tmp_path / "r_dup_bat",
        ):
            pass

    # 3) Colliding with preset controller (preset="sitl" adds /quad/Controller) fails loudly.
    with pytest.raises(ValueError, match=r"duplicate 'controller' component name 'controller'"):
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            preset="sitl",
            device="cpu",
            components=[Px4MavlinkController()],
            peers=[Px4Fake()],
            run_dir=tmp_path / "r_dup_ctrl",
        ):
            pass

    # 4) Distinct Python sensor name adds cleanly alongside the USD plant with ctx.prim_path=None.
    added = _NamedSensor("aux_imu")
    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller(), added],
        run_dir=tmp_path / "r_add_aux_imu",
    ) as sim:
        sim.start()
        assert sim.step() is True
        assert sim._orch is not None
        assert added.bound_prim is None
        assert added.bound_seed != 0
        sensor_names = [s.name for s in sim._orch.engine.sensors]
        assert "imu" in sensor_names and "aux_imu" in sensor_names


def test_explicit_python_peer_with_instance_name_builds_and_records_receipt(tmp_path, monkeypatch):
    """An explicit Python peer setting ``self.name`` only in ``__init__`` runs cleanly and enters receipts."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(_pure_physical_vehicle(tmp_path))

    class _InstanceNamedPeer(Peer):
        clock = "on_request"
        uses_instance = False

        def __init__(self, peer_name: str) -> None:
            self.name = peer_name
            self.events: list[str] = []

        def receipt_config(self) -> dict[str, str]:
            return {"channel": "udp"}

        def start(self) -> None:
            self.events.append("start")

        def stop(self) -> None:
            self.events.append("stop")

        def alive(self) -> bool:
            return True

    peer = _InstanceNamedPeer("telemetry")
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller()],
        peers=[peer],
        run_dir=tmp_path / "r_inst_name",
    ) as sim:
        sim.start()
        assert sim.step() is True
        assert sim._orch is not None
        tel_decl = next(d for d in sim._orch.settings["declarations"] if d["schema"] == "telemetry")
        assert tel_decl["values"] == {"channel": "udp"}
    assert peer.events == ["start", "stop"]


@pytest.mark.xdist_group("px4_ports")
def test_receipt_preserves_large_px4_param_maps_above_64_entries(tmp_path, monkeypatch):
    """Large PX4 parameter maps (70+ entries) survive in ``TestedConfig`` without hitting a 64-entry cutoff."""
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(_pure_physical_vehicle(tmp_path))

    params_a = [f"MC_PARAM_{i:03d}={i}" for i in range(70)]
    params_b = list(params_a)
    params_b[67] = "MC_PARAM_067=999"

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller()],
        peers=[Px4Fake(params=params_a)],
        run_dir=tmp_path / "r_params_a",
    ) as sim_a:
        assert sim_a._orch is not None
        decl_a = next(d for d in sim_a._orch.settings["declarations"] if d["schema"] == "px4_sitl")

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller()],
        peers=[Px4Fake(params=params_b)],
        run_dir=tmp_path / "r_params_b",
    ) as sim_b:
        assert sim_b._orch is not None
        decl_b = next(d for d in sim_b._orch.settings["declarations"] if d["schema"] == "px4_sitl")

    assert len(decl_a["values"]["params"]) == 70
    assert len(decl_b["values"]["params"]) == 70
    assert decl_a["values"]["params"]["MC_PARAM_067"] == "67"
    assert decl_b["values"]["params"]["MC_PARAM_067"] == "999"
    assert decl_a != decl_b


@pytest.mark.xdist_group("px4_ports")
def test_px4_controller_receipt_config_and_bind_geodetic_origin_reuse(tmp_path, monkeypatch):
    """``Px4MavlinkController`` records config in receipts and refreshes model-derived origin across ``bind()`` reuse."""
    import types

    import numpy as np

    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "px4_rc_quad.usda"))

    # 1) Distinct Python Px4MavlinkController configs produce distinct TestedConfig declarations.
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[Px4MavlinkController(battery_rate=2.0, obstacle_distance=False)],
        peers=[Px4Fake()],
        run_dir=tmp_path / "r_px4_rc_a",
    ) as sim_a:
        assert sim_a._orch is not None
        ctrl_a = next(d for d in sim_a._orch.settings["declarations"] if d["schema"] == "python:controller")

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[Px4MavlinkController(battery_rate=5.0, obstacle_distance=True, inputs={"imu": "Imu"})],
        peers=[Px4Fake()],
        run_dir=tmp_path / "r_px4_rc_b",
    ) as sim_b:
        assert sim_b._orch is not None
        ctrl_b = next(d for d in sim_b._orch.settings["declarations"] if d["schema"] == "python:controller")

    assert ctrl_a != ctrl_b
    assert ctrl_a["values"]["battery_rate"] == 2.0 and ctrl_a["values"]["obstacle_distance"] is False
    assert ctrl_b["values"]["battery_rate"] == 5.0 and ctrl_b["values"]["obstacle_distance"] is True
    assert ctrl_b["values"]["inputs"] == {"imu": ["Imu"]}

    # 2) Reusing one Px4MavlinkController across scenes refreshes model-derived geodetic_origin but preserves explicit ones.
    class _FakeArr:
        def __init__(self, vals):
            self._vals = np.asarray([vals], dtype=np.float64)

        def numpy(self):
            return self._vals

    model_a = types.SimpleNamespace(
        nexus=types.SimpleNamespace(geodetic_origin=_FakeArr((47.0, 8.5, 400.0))),
        gravity=_FakeArr((0.0, 0.0, -9.81)),
    )
    model_b = types.SimpleNamespace(
        nexus=types.SimpleNamespace(geodetic_origin=_FakeArr((35.5, -120.25, 120.0))),
        gravity=_FakeArr((0.0, 0.0, -9.79)),
    )
    reusable = Px4MavlinkController()
    reusable.bind(BuildContext(model=model_a))
    assert reusable._geodetic_origin == (47.0, 8.5, 400.0)
    reusable.bind(BuildContext(model=model_b))
    assert reusable._geodetic_origin == (35.5, -120.25, 120.0)

    pinned_origin = Px4MavlinkController(geodetic_origin=(10.0, 20.0, 30.0))
    pinned_origin.bind(BuildContext(model=model_a))
    pinned_origin.bind(BuildContext(model=model_b))
    assert pinned_origin._geodetic_origin == (10.0, 20.0, 30.0)


@pytest.mark.xdist_group("px4_ports")
def test_px4_peer_has_battery_reflects_added_python_and_usd_batteries(tmp_path, monkeypatch):
    """``Px4Sitl`` and ``Px4Fake`` derive ``has_battery`` from effective USD and added Python battery components."""
    from pxr import Gf, Usd, UsdGeom

    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    no_bat_veh = str(quad_author.author(tmp_path / "no_bat_quad.usda"))

    class _PyBattery(Component):
        role = "command"
        name = "py_battery"

        def __init__(self) -> None:
            self._buf: object = None
            self._sig: Signal | None = None

        def bind(self, ctx) -> None:
            import warp as wp

            self._buf = wp.full((ctx.num_envs,), 24.0, dtype=wp.float32)
            self._sig = Signal("bus_voltage", wp.float32, shape=(ctx.num_envs,))

        def stages(self) -> list[Stage]:
            assert self._sig is not None and self._buf is not None
            return [Stage("py_bat", "host", lambda _t: self._sig.write(self._buf), writes=(self._sig,))]

    # 1) Adding a Python battery to a battery-free quad sets has_battery=True on Px4Fake and Px4Sitl.
    fake_peer = Px4Fake()
    with nx.Sim(
        no_bat_veh,
        scene=sv.SCENE,
        preset="sitl",
        device="cpu",
        components=[_PyBattery()],
        peers=[fake_peer],
        run_dir=tmp_path / "r_py_bat_fake",
    ):
        assert fake_peer.has_battery is True

    sitl_peer = Px4Sitl(airframe="iris")
    monkeypatch.setattr(sitl_peer, "start", lambda: None)
    monkeypatch.setattr(sitl_peer, "stop", lambda: None)
    monkeypatch.setattr(sitl_peer, "alive", lambda: True)
    with nx.Sim(
        no_bat_veh,
        scene=sv.SCENE,
        preset="sitl",
        device="cpu",
        components=[_PyBattery()],
        peers=[sitl_peer],
        run_dir=tmp_path / "r_py_bat_sitl",
    ):
        assert sitl_peer.has_battery is True

    # 2) Deactivating a USD battery via an OpenUSD layer resets has_battery=False cleanly.
    bat_veh = quad_author.author(tmp_path / "with_bat_quad.usda")
    st = Usd.Stage.Open(str(bat_veh))
    bp = f"{quad_author.ROOT}/Battery"
    prim = UsdGeom.Scope.Define(st, bp).GetPrim()
    prim.ApplyAPI("NexusBatteryAPI")
    prim.GetAttribute("nexus:capacity").Set(0.5)
    prim.GetAttribute("nexus:internalResistance").Set(0.08)
    prim.GetAttribute("nexus:initialCharge").Set(0.8)
    prim.GetAttribute("nexus:ocvCurve").Set([Gf.Vec2f(0.0, 19.8), Gf.Vec2f(1.0, 25.2)])
    st.GetRootLayer().Save()

    deactivate_layer = tmp_path / "no_bat_layer.usda"
    deactivate_layer.write_text(
        f'#usda 1.0\nover "{quad_author.ROOT.lstrip("/")}" {{\n    over "Battery" (active = false) {{}}\n}}\n',
        encoding="utf-8",
    )

    fake_no_bat = Px4Fake()
    with nx.Sim(
        str(bat_veh),
        scene=sv.SCENE,
        layer=deactivate_layer,
        preset="sitl",
        device="cpu",
        peers=[fake_no_bat],
        run_dir=tmp_path / "r_deactivated_bat",
    ):
        assert fake_no_bat.has_battery is False


def test_flight_controller_driving_custom_servo_still_auto_wires_rotor_escs_while_gimbal_only_fails(
    tmp_path, monkeypatch
):
    """A flight controller targeted by a custom servo actuator still auto-wires rotor ESCs; gimbal-only still fails."""
    import warp as wp

    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.vehicle.controllers.gimbal import GimbalController
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "servo_quad.usda"))

    seen_controls: list[int] = []

    class _ServoActuator(Component):
        role = "actuator"
        name = "aux_servo"

        def __init__(self) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 4))

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"controls": ("controller",)}

        def _act(self, _tick) -> None:
            seen_controls.append(int(self.controls.read().shape[-1]))

        def stages(self) -> list[Stage]:
            return [Stage("servo", "host", self._act, reads=(self.controls,))]

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller(), _ServoActuator()],
        run_dir=tmp_path / "r_servo_ok",
    ) as sim:
        sim.start()
        assert sim.step() is True
    assert seen_controls

    # Auxiliary controller opting out with auto_wire_controls = False can't auto-wire rotor ESCs.
    assert GimbalController.auto_wire_controls is False

    class _AuxGimbalOnly(sv.Controller):
        name = "gimbal_only"
        auto_wire_controls = False

    with pytest.raises(ValueError, match=r"unwired rotor ESCs have no flight controller"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[_AuxGimbalOnly()],
            run_dir=tmp_path / "r_gimbal_only",
        ):
            pass


@pytest.mark.xdist_group("px4_ports")
def test_explicit_px4_controller_instance_coordinates_with_managed_px4_peer(tmp_path, monkeypatch):
    """``Px4MavlinkController(instance=1)`` claims instance 1 for managed ``Px4Fake`` and fails fast when busy."""
    from nexus_uav._src.peers import instance as peer_instance
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "inst1_quad.usda"))

    ctrl = Px4MavlinkController(instance=1)
    fake = Px4Fake()
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[ctrl],
        peers=[fake],
        run_dir=tmp_path / "r_inst1_ok",
    ) as sim:
        assert ctrl.instance == 1 and fake.instance == 1 and ctrl.port == 4561
        sim.start()
        assert sim.step() is True

    # Holding instance 1 causes the coordinated claim to fail fast before starting any peer.
    held = peer_instance.claim_instance(instance=1)
    try:
        with pytest.raises(RuntimeError, match=r"requested run instance 1 is already in use"):
            with nx.Sim(
                veh,
                scene=sv.SCENE,
                device="cpu",
                components=[Px4MavlinkController(instance=1)],
                peers=[Px4Fake()],
                run_dir=tmp_path / "r_inst1_busy",
            ):
                pass
    finally:
        held.stop()


def test_non_unique_same_name_process_peers_validate_and_reject_conflicting_pins(tmp_path, monkeypatch):
    """Two non-unique ``ProcessPeer`` instances sharing a name check every pin and reject conflicts."""
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.process import ProcessPeer

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_TRUST_PROJECT_PINS", raising=False)
    veh = str(_pure_physical_vehicle(tmp_path))

    class _WorkerPeer(ProcessPeer):
        name = "worker"
        clock = "on_request"
        uses_instance = False

        def command(self) -> list[str]:
            return ["true"]

    p_a = _WorkerPeer(pin=PeerPin(ref="worker@v1", source="test-a"))
    p_b = _WorkerPeer(pin=PeerPin(ref="worker@v2", source="test-b"))
    with pytest.raises(ValueError, match=r"worker.*disagree on pin ref"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller()],
            peers=[p_a, p_b],
            run_dir=tmp_path / "r_pin_conflict",
        ):
            pass

    # Second instance carrying an untrusted project pin fails trust preflight even when the first carries a trusted pin.
    p_trusted = _WorkerPeer(pin=PeerPin(ref="worker@v1", source="bundled"))
    p_untrusted = _WorkerPeer(pin=PeerPin(ref="worker@v1", source="project").with_project_origin(True))
    with pytest.raises(RunError, match=r"project-selected"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller()],
            peers=[p_trusted, p_untrusted],
            run_dir=tmp_path / "r_pin_trust_second",
        ):
            pass


def test_resolve_wiring_preserves_rotor_elements_with_added_python_estimator(tmp_path, monkeypatch):
    """Adding a Python estimator keeps all four rotor commands, actuators, and force elements wired."""
    from nexus_uav._src.core.schema import PoseTwist
    from nexus_uav._src.core.signals import Signal
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "est_rotor_quad.usda"))

    class _RotorEstimator(Component):
        role = "estimator"
        name = "rotor_est"

        def __init__(self) -> None:
            self.estimate = Signal("estimate", PoseTwist, shape=(1,))

        def stages(self) -> list[Stage]:
            return [Stage("est", "host", lambda _t: None, writes=(self.estimate,))]

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller(), _RotorEstimator()],
        run_dir=tmp_path / "r_est_rotor",
    ) as sim:
        sim.start()
        assert sim.step() is True
        assert sim._orch is not None
        assert len(sim._orch.engine.commands) == 4
        assert len(sim._orch.engine.actuators) == 4
        assert len(sim._orch.engine.forces) >= 4


@pytest.mark.xdist_group("px4_ports")
def test_invalid_duplicate_esc_channels_releases_instance_lock_immediately(tmp_path, monkeypatch):
    """Duplicate ESC channels fail before claiming (or release immediately), leaving instance 0 unlocked."""
    from pxr import Usd

    from nexus_uav._src.peers import instance as peer_instance
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = quad_author.author(tmp_path / "dup_chan_quad.usda")
    st = Usd.Stage.Open(str(veh))
    # Give rotor_1 the same ESC channel 0 as rotor_0.
    st.GetPrimAtPath(f"{quad_author.BODY_PATH}/rotor_1").GetAttribute("nexus:channel").Set(0)
    st.GetRootLayer().Save()

    caught: ValueError | None = None
    try:
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller()],
            peers=[Px4Fake()],
            run_dir=tmp_path / "r_dup_chan",
        ):
            pass
    except ValueError as exc:
        caught = exc

    assert caught is not None and "channel" in str(caught).lower()
    # While the exception remains in scope, instance 0 must already be free to claim.
    claim = peer_instance.claim_instance(instance=0)
    try:
        assert claim.instance == 0
    finally:
        claim.stop()


def test_radio_container_peer_doc_snippet_constructs_and_binds_cleanly(tmp_path):
    """The documented ``Radio(ContainerPeer)`` snippet constructs with no args and binds via ``bind_run(ctx)``."""
    from nexus_uav import ContainerPeer
    from nexus_uav._src.core.context import BuildContext

    class Radio(ContainerPeer):
        name = "radio"
        clock = "free"

        def __init__(self, *, instance: int | None = None, log_dir=None, **run):
            super().__init__(instance=instance, log_dir=log_dir)

        def run_options(self):
            return {"image": "radio:latest", "command": ["radio", "--serve"]}

    peer = Radio()
    assert peer.dir is None and peer.instance == 0 and peer.requested_instance() is None
    peer.bind_run(BuildContext(run_instance=2, run_dir=tmp_path / "run_radio"))
    assert peer.instance == 2 and peer.requested_instance() is None
    assert peer.dir == tmp_path / "run_radio" / "radio"
    assert peer.log_path == tmp_path / "run_radio" / "radio" / "console.log"
    assert peer.container.endswith("-2")


def test_component_inputs_preserves_rotor_motor_wiring_when_sensor_reads_other_rotor(tmp_path, monkeypatch):
    """An added Python sensor requesting ``rotor_1`` voltage keeps ``rotor_0``'s motor wired to ``rotor_0``'s ESC."""
    import numpy as np
    import warp as wp

    from nexus_uav._src.core.signals import Signal
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "cross_volt_quad.usda"))
    seen_voltages: list[float] = []

    class _AsymmetricThrottleCtrl(Component):
        role = "controller"
        name = "asym_ctrl"

        def __init__(self) -> None:
            self._sig = Signal("controls", wp.float32, shape=(1, 16))
            self._cmd = np.zeros((1, 16), dtype=np.float32)
            self._cmd[0, 0] = 0.1
            self._cmd[0, 1] = 0.9
            self._cmd[0, 2] = 0.5
            self._cmd[0, 3] = 0.5

        def stages(self) -> list[Stage]:
            return [Stage("ctrl", "host", lambda _t: self._sig.write(self._cmd), writes=(self._sig,))]

    class _CrossRotorVoltageSensor(Component):
        role = "sensor"
        name = "rotor1_volt_probe"

        def __init__(self) -> None:
            self.voltage = Signal("voltage", wp.float32, shape=(1,))

        def component_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"voltage": ("rotor_1",)}

        def _sense(self, _tick) -> None:
            seen_voltages.append(float(np.asarray(self.voltage.read()).reshape(-1)[0]))

        def stages(self) -> list[Stage]:
            return [Stage("volt_probe", "host", self._sense, reads=(self.voltage,))]

    sensor = _CrossRotorVoltageSensor()
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[_AsymmetricThrottleCtrl(), sensor],
        run_dir=tmp_path / "r_cross_volt",
    ) as sim:
        sim.start()
        for _ in range(15):
            assert sim.step() is True
        assert sim._orch is not None
        esc_by_ch = {int(c.channel): c for c in sim._orch.engine.commands if hasattr(c, "channel")}
        v0 = float(np.asarray(esc_by_ch[0].voltage.read()).reshape(-1)[0])
        v1 = float(np.asarray(esc_by_ch[1].voltage.read()).reshape(-1)[0])
        assert v1 > v0 + 10.0
        assert seen_voltages and abs(seen_voltages[-1] - v1) < 1e-3
        # Rotor 0's motor kept rotor 0's low voltage rather than rotor 1's high voltage.
        motor0 = next(a for a in sim._orch.engine.actuators if getattr(a, "name", "") == "rotor_0")
        motor1 = next(a for a in sim._orch.engine.actuators if getattr(a, "name", "") == "rotor_1")
        mv0 = float(np.asarray(motor0.voltage.read()).reshape(-1)[0])
        mv1 = float(np.asarray(motor1.voltage.read()).reshape(-1)[0])
        assert abs(mv0 - v0) < 1e-3
        assert abs(mv1 - v1) < 1e-3


@pytest.mark.xdist_group("px4_ports")
def test_preset_px4_controller_merges_explicit_instance_gravity_and_origin_without_duplicates(tmp_path, monkeypatch):
    """Preset kwargs for ``px4`` override context defaults cleanly and claim the requested instance."""
    import numpy as np

    from nexus_uav._src.config import CatalogValueError
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "preset_px4_quad.usda"))
    cat = tmp_path / "catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  px4_inst1:\n"
        "    controllers:\n"
        "      - name: px4\n"
        "        kwargs:\n"
        "          instance: 1\n"
        "          gravity: [0.0, 0.0, -9.8]\n"
        "          geodetic_origin: [1.0, 2.0, 3.0]\n"
        "    peers:\n"
        "      px4_sitl: {}\n"
        "  px4_bad_gravity:\n"
        "    controllers:\n"
        "      - name: px4\n"
        "        kwargs:\n"
        "          gravity: 9.8\n"
        "    peers:\n"
        "      px4_sitl: {}\n",
        encoding="utf-8",
    )

    fake_peer = Px4Fake()
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        catalog=str(cat),
        preset="px4_inst1",
        peers=[fake_peer],
        run_dir=tmp_path / "r_px4_inst1",
    ) as sim:
        sim.start()
        assert sim._orch is not None
        ctrls = [c for c in sim._orch.engine.controllers if isinstance(c, Px4MavlinkController)]
        assert len(ctrls) == 1
        ctrl = ctrls[0]
        assert ctrl.instance == 1
        assert ctrl.port == 4561
        assert ctrl._geodetic_origin == (1.0, 2.0, 3.0)
        np.testing.assert_allclose(ctrl._gravity, [0.0, 0.0, -9.8])
        assert fake_peer.instance == 1
        ctrl_decl = next(d for d in sim._orch.settings["declarations"] if d["class"].endswith(":Px4MavlinkController"))
        assert ctrl_decl["values"]["instance"] == 1
        assert ctrl_decl["values"]["geodetic_origin"] == [1.0, 2.0, 3.0]
        assert ctrl_decl["values"]["gravity"] == [0.0, 0.0, -9.8]

    with pytest.raises(CatalogValueError, match="gravity must be a 3-number"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            catalog=str(cat),
            preset="px4_bad_gravity",
            peers=[Px4Fake()],
            run_dir=tmp_path / "r_px4_bad_g",
        ):
            pass


def test_process_peer_bind_run_uses_checked_ctx_pin_while_preserving_init_pin(tmp_path, monkeypatch):
    """``ProcessPeer.bind_run`` uses the ``check_pin``-resolved pin across runs while keeping ``_init_pin`` intact."""
    from nexus_uav.sdk import PeerPin, ProcessPeer
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "proc_pin_quad.usda"))
    resolved_path = "/opt/tools/alias-v2"
    seen_runtime_pins: list[str] = []

    class _AliasProcessPeer(ProcessPeer):
        name = "alias_tool"
        clock = "on_request"
        uses_instance = False

        @staticmethod
        def check_pin(pin: PeerPin) -> PeerPin:
            if pin.ref != "v2":
                raise ValueError(f"expected raw alias 'v2', got {pin.ref!r}")
            return PeerPin(ref=resolved_path, source=pin.source)

        def start(self) -> None:
            assert self.pin is not None
            seen_runtime_pins.append(self.pin.ref)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    peer = _AliasProcessPeer(pin=PeerPin(ref="v2", source="caller"))
    for idx in range(2):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller()],
            peers=[peer],
            run_dir=tmp_path / f"r_alias_{idx}",
        ) as sim:
            sim.start()
            assert sim._orch is not None
            assert sim._orch.settings["peers"]["alias_tool"]["ref"] == resolved_path
            assert peer.pin is not None and peer.pin.ref == resolved_path
            assert peer._init_pin is not None and peer._init_pin.ref == "v2"
    assert seen_runtime_pins == [resolved_path, resolved_path]


@pytest.mark.xdist_group("px4_ports")
def test_px4_controller_receipt_distinguishes_explicit_instance_zero_and_one(tmp_path, monkeypatch):
    """Explicit ``instance=0`` and ``instance=1`` produce distinct ``TestedConfig`` declarations."""
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "px4_inst_receipt.usda"))

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[Px4MavlinkController(instance=0)],
        peers=[Px4Fake()],
        run_dir=tmp_path / "r_inst0",
    ) as sim0:
        assert sim0._orch is not None
        decl0 = next(d for d in sim0._orch.settings["declarations"] if d["class"].endswith(":Px4MavlinkController"))

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[Px4MavlinkController(instance=1)],
        peers=[Px4Fake()],
        run_dir=tmp_path / "r_inst1",
    ) as sim1:
        assert sim1._orch is not None
        decl1 = next(d for d in sim1._orch.settings["declarations"] if d["class"].endswith(":Px4MavlinkController"))

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[Px4MavlinkController()],
        peers=[Px4Fake()],
        run_dir=tmp_path / "r_default",
    ) as sim_def:
        assert sim_def._orch is not None
        decl_def = next(
            d for d in sim_def._orch.settings["declarations"] if d["class"].endswith(":Px4MavlinkController")
        )

    assert decl0["values"]["instance"] == 0
    assert decl1["values"]["instance"] == 1
    assert "instance" not in decl_def["values"]


@pytest.mark.xdist_group("px4_ports")
def test_custom_controller_with_instance_and_target_system_does_not_conflict_with_px4_peer(tmp_path, monkeypatch):
    """A custom controller defining ``instance`` and ``target_system`` doesn't falsely conflict with ``Px4Fake``."""
    import numpy as np
    import warp as wp

    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "custom_ctrl_px4_peer.usda"))

    class _IndependentController(Component):
        role = "controller"
        name = "independent_ctrl"

        def __init__(self) -> None:
            self.instance = 5
            self.target_system = 2
            self._sig = Signal("controls", wp.float32, shape=(1, 16))
            self._zeros = np.zeros((1, 16), dtype=np.float32)

        def stages(self) -> list[Stage]:
            return [Stage("ctrl", "host", lambda _t: self._sig.write(self._zeros), writes=(self._sig,))]

    ctrl = _IndependentController()
    fake_peer = Px4Fake()
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[ctrl],
        peers=[fake_peer],
        run_dir=tmp_path / "r_indep_ctrl",
    ) as sim:
        sim.start()
        assert sim.step() is True
        assert fake_peer.instance == 0
        assert ctrl.instance == 5


def test_receipt_redacts_camelcase_secret_keys_in_vehicle_metadata(tmp_path, monkeypatch):
    """Mixed-case secret keys such as ``privateKey`` and ``accessKey`` stay out of ``TestedConfig``."""
    import json

    from nexus_uav._src.config.receipt import is_sensitive_key, redact_sensitive_value, sanitize_receipt_value
    from scripts.assets import author_quad_vehicle as quad_author

    for key in ("privateKey", "accessKey", "apiKey", "APIKey", "clientSecret", "authToken", "bearerToken"):
        assert is_sensitive_key(key), f"expected sensitive: {key}"
    for key in ("safeMode", "cameraName", "maxCaptures", "batteryRate", "geodeticOrigin"):
        assert not is_sensitive_key(key), f"unexpected sensitive: {key}"

    nested = {
        "telemetry": {
            "privateKey": "pk_secret_value",
            "accessKey": "ak_secret_value",
            "apiKey": "api_secret_value",
            "safeMode": "nominal",
        }
    }
    assert sanitize_receipt_value(nested) == {"telemetry": {"safeMode": "nominal"}}
    assert redact_sensitive_value(nested) == {
        "telemetry": {
            "accessKey": "<redacted>",
            "apiKey": "<redacted>",
            "privateKey": "<redacted>",
            "safeMode": "nominal",
        }
    }

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "camel_meta_quad.usda"))
    cat = tmp_path / "catalog.yaml"
    cat.write_text(
        "vehicles:\n"
        "  camel_quad:\n"
        f"    usd: {{ path: {veh} }}\n"
        "    metadata:\n"
        "      telemetry:\n"
        "        privateKey: pk_secret_val\n"
        "        accessKey: ak_secret_val\n"
        "        safeMode: ok\n",
        encoding="utf-8",
    )
    with nx.Sim(
        "camel_quad",
        scene=sv.SCENE,
        device="cpu",
        catalog=str(cat),
        components=[sv.Controller()],
        run_dir=tmp_path / "r_camel_meta",
    ) as sim:
        assert sim._orch is not None
        receipt_json = json.dumps(sim._orch.settings)
        assert "pk_secret_val" not in receipt_json
        assert "ak_secret_val" not in receipt_json
        assert sim._orch.settings["vehicle_metadata"] == {"telemetry": {"safeMode": "ok"}}


def test_reused_px4_controller_resets_battery_and_freshness_state_across_runs():
    """Reusing one ``Px4MavlinkController`` from a 60 s run into a 30 s run still emits battery packets."""
    import socket

    import numpy as np
    import warp as wp

    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.core.schema import SimTime
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(0.5)
    rx_port = rx.getsockname()[1]
    try:
        ctrl = Px4MavlinkController(battery_rate=1.0, battery_host="127.0.0.1", battery_port=rx_port)
        volts = wp.array([22.2], dtype=wp.float32, device="cpu")
        cur = wp.array([10.0], dtype=wp.float32, device="cpu")
        soc = wp.array([0.85], dtype=wp.float32, device="cpu")
        mah = wp.array([500.0], dtype=wp.float32, device="cpu")
        writer = object()
        ctrl.bus_voltage.writers = [writer]
        ctrl.bus_voltage.buffer = [volts]
        ctrl.pack_current.writers = [writer]
        ctrl.pack_current.buffer = [cur]
        ctrl.state_of_charge.writers = [writer]
        ctrl.state_of_charge.buffer = [soc]
        ctrl.discharged_mah.writers = [writer]
        ctrl.discharged_mah.buffer = [mah]

        # Run 1 advances to 60 s, populating battery decimation, sensor freshness, and pending queues.
        ctrl.bind(BuildContext(run_instance=0))
        ctrl._bat_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        from pymavlink import mavutil

        ctrl._bat_mav = mavutil.mavlink.MAVLink(None, srcSystem=1, srcComponent=mavutil.mavlink.MAV_COMP_ID_BATTERY)
        batch1 = ctrl._battery_packets(SimTime(time_ns=0, step_index=0), "ctrl")
        assert batch1 is not None
        ctrl._bat_start = 0
        ctrl._bat_sent = 61
        ctrl._bat_cells[0] = 6
        ctrl._sent["imu"] = 60.0
        ctrl._range_sent[0] = 60.0
        ctrl._esc_sent[0] = 60.0
        ctrl._obs_sent[("lidar", 0)] = 60.0
        ctrl._esc_counter = 99
        ctrl._prev_t = 60.0
        ctrl._prev_vel = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        ctrl.close()

        # Run 2 binds cleanly and ticks at 0 s..30 s (well below run 1's 60 s timestamp).
        ctrl.bind(BuildContext(run_instance=0))
        assert ctrl._bat_start is None and ctrl._bat_sent == 0 and ctrl._bat_cells == {}
        assert ctrl._range_sent == {} and ctrl._esc_sent == {} and ctrl._obs_sent == {} and ctrl._esc_counter == 0
        assert ctrl._prev_t is None and ctrl._prev_vel is None
        ctrl._bat_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ctrl._bat_mav = mavutil.mavlink.MAVLink(None, srcSystem=1, srcComponent=mavutil.mavlink.MAV_COMP_ID_BATTERY)
        sent_count = 0
        for sec in (0, 1, 15, 30):
            batch = ctrl._battery_packets(SimTime(time_ns=sec * 1_000_000_000, step_index=sec), "ctrl")
            assert batch is not None
            packets, cells = batch
            if ctrl._bat_start is None:
                ctrl._bat_start = sec * 1_000_000_000
            ctrl._bat_sent += 1
            ctrl._bat_cells.update(cells)
            for pkt in packets:
                ctrl._bat_sock.sendto(pkt, ("127.0.0.1", rx_port))
            data, _ = rx.recvfrom(512)
            assert data
            sent_count += 1
        assert sent_count == 4
        ctrl.close()
    finally:
        rx.close()


@pytest.mark.xdist_group("px4_ports")
def test_named_signal_target_preserves_selected_writer_for_controller_and_peer(tmp_path, monkeypatch):
    """Selecting an added Python writer by name wires that exact writer for both controllers and peers."""
    import numpy as np
    import warp as wp

    from nexus_uav import Image, Registry, TestCameraSensor
    from nexus_uav._src.core.schema import ImuSample
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.peers import Peer
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "named_writers.usda"))

    # 1) Controller selecting an added Python estimator named "filtered" gets filtered's sensor output.
    class _FilteredImu(Component):
        role = "estimator"
        name = "filtered"

        def __init__(self) -> None:
            self.out = Signal("imu", ImuSample, shape=(1,))
            self._buf: wp.array | None = None

        def bind(self, ctx) -> None:
            del ctx
            arr = np.zeros(1, dtype=ImuSample.numpy_dtype())
            arr["time"] = 1.0
            arr["accel"] = (42.0, -3.0, 7.0)
            self._buf = wp.array(arr, dtype=ImuSample, device="cpu")

        def _run(self, tick) -> None:
            assert self._buf is not None
            arr = self._buf.numpy()
            arr["time"] = float(tick.t.sim_time) + 1.0
            self._buf.assign(arr)
            self.out.write(self._buf)

        def stages(self) -> list[Stage]:
            return [Stage("filter_imu", "host", self._run, writes=(self.out,))]

    ctrl = Px4MavlinkController(inputs={"imu": "filtered"})
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[ctrl, _FilteredImu()],
        peers=[Px4Fake()],
        run_dir=tmp_path / "r_named_imu",
    ) as sim:
        sim.start()
        assert sim.step() is True
        sample = ctrl.imu.read()
        assert abs(float(sample.accel[0]) - 42.0) < 1e-4

    # 2) Peer selecting an added Python camera writer receives that exact writer's frames and name.
    received_frames: list[tuple[str, str, tuple[int, int, int]]] = []

    class _FilteredCam(Component):
        role = "estimator"
        name = "filtered_cam"

        def __init__(self) -> None:
            self.out = Signal("camera", Image)

        def _run(self, tick) -> None:
            px = np.full((8, 8, 3), (77, 88, 99), dtype=np.uint8)
            self.out.write(Image(float(tick.t.sim_time), px))

        def stages(self) -> list[Stage]:
            return [Stage("filtered_cam", "host", self._run, writes=(self.out,))]

    class _CapturePeer(Peer):
        name = "cam_sink"
        clock = "on_request"
        uses_instance = False

        def __init__(self, target: str) -> None:
            self._target = target
            self.bound_input_names: dict[str, tuple[str, ...]] = {}

        def peer_sensor_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"camera": (self._target,)}

        def bind_run(self, ctx) -> _CapturePeer:
            self.bound_input_names = dict(ctx.input_names)
            return self

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

        def take(self, signal: str, writer: str, value: Image) -> None:
            received_frames.append((signal, writer, tuple(int(c) for c in value.pixels[0, 0])))

    sink_peer = _CapturePeer("filtered_cam")
    with nx.Sim(
        "astro_max_fpv",
        scene=sv.SCENE,
        device="cpu",
        registry=Registry({"NexusCameraAPI": TestCameraSensor}),
        components=[sv.Controller(), _FilteredCam()],
        peers=[sink_peer],
        run_dir=tmp_path / "r_named_cam_peer",
    ) as sim:
        sim.start()
        assert sim.step() is True
        assert sink_peer.bound_input_names == {"camera": ("filtered_cam",)}
        assert received_frames
        assert all(
            sig == "camera" and writer == "filtered_cam" and rgb == (77, 88, 99) for sig, writer, rgb in received_frames
        )


@pytest.mark.xdist_group("px4_ports")
def test_external_px4_controller_keeps_instance_zero_when_another_peer_claims_instance_one(tmp_path, monkeypatch):
    """Without a managed ``px4_sitl`` peer, default ``Px4MavlinkController`` keeps instance 0 (port 4560)."""
    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.peers import Peer
    from nexus_uav._src.peers import instance as peer_instance
    from nexus_uav._src.vehicle.controllers.px4.controller import Px4MavlinkController
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = str(quad_author.author(tmp_path / "ext_px4_xrce.usda"))

    class _StubXrcePeer(Peer):
        name = "xrce_agent"
        clock = "on_request"
        uses_instance = True
        check_pin = staticmethod(lambda pin: pin)

        def __init__(self) -> None:
            self.instance = 0

        def bind_run(self, ctx) -> _StubXrcePeer:
            self.instance = int(ctx.run_instance)
            return self

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    # Hold instance 0 so xrce_agent claims run instance 1 with px4_sitl off (--preset sitl --no-peer px4_sitl).
    with peer_instance.claim_instance(instance=0):
        xrce = _StubXrcePeer()
        loop = build_from_launch(
            LaunchConfig(
                vehicle=veh,
                scene=sv.SCENE,
                preset="sitl",
                peers={"px4_sitl": None},
                runtime={"device": "cpu"},
            ),
            peer_instances=[xrce],
            run_dir=tmp_path / "r_ext_px4_default",
        )
        try:
            ctrls = [c for c in loop.engine.controllers if isinstance(c, Px4MavlinkController)]
            assert len(ctrls) == 1
            assert xrce.instance == 1
            assert ctrls[0].instance == 0
            assert ctrls[0].port == 4560
        finally:
            loop.close()

        # Explicit Px4MavlinkController(instance=2) still honors instance 2 (port 4562).
        xrce2 = _StubXrcePeer()
        explicit_ctrl = Px4MavlinkController(instance=2)
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[explicit_ctrl],
            peers=[xrce2],
            run_dir=tmp_path / "r_ext_px4_explicit",
        ) as sim2:
            assert sim2._orch is not None
            assert xrce2.instance == 1
            assert explicit_ctrl.instance == 2
            assert explicit_ctrl.port == 4562


@pytest.mark.xdist_group("px4_ports")
def test_mounted_physical_gimbal_payload_builds_and_steps_across_distinct_vehicle_roots(tmp_path, monkeypatch):
    """A reusable gimbal payload mounted under ``PayloadMount`` builds and steps across distinct vehicle roots."""
    from nexus_uav._src.build.launch import build_from_launch
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.vehicle.actuators.torque_motor import TorqueMotor
    from nexus_uav._src.vehicle.controllers.gimbal import GimbalController

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    proj = tmp_path / "mounted_gimbal_proj"
    proj.mkdir()

    def _write_vehicle(path: Path, *, root_name: str, body_name: str) -> Path:
        path.write_text(
            "#usda 1.0\n"
            "(\n"
            f'    defaultPrim = "{root_name}"\n'
            "    metersPerUnit = 1\n"
            '    upAxis = "Z"\n'
            ")\n\n"
            f'def Xform "{root_name}" (\n'
            '    prepend apiSchemas = ["PhysicsArticulationRootAPI"]\n'
            ")\n"
            "{\n"
            f'    def Xform "{body_name}" (\n'
            '        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]\n'
            "    )\n"
            "    {\n"
            "        float physics:mass = 2.0\n"
            "        float3 physics:diagonalInertia = (0.05, 0.05, 0.08)\n"
            '        def Cube "hull" (\n'
            '            prepend apiSchemas = ["PhysicsCollisionAPI"]\n'
            "        )\n"
            "        {\n"
            "            double size = 0.2\n"
            "        }\n"
            '        def Xform "PayloadMount"\n'
            "        {\n"
            "            double3 xformOp:translate = (0.0, 0.0, 0.12)\n"
            '            uniform token[] xformOpOrder = ["xformOp:translate"]\n'
            "        }\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        return path

    def _write_gimbal_pod(path: Path, *, controller_prim_type: str = "Scope") -> Path:
        path.write_text(
            "#usda 1.0\n"
            "(\n"
            '    defaultPrim = "GimbalPod"\n'
            "    metersPerUnit = 1\n"
            '    upAxis = "Z"\n'
            ")\n\n"
            'def Xform "GimbalPod"\n'
            "{\n"
            '    def Xform "base" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])\n'
            "    {\n"
            "        float physics:mass = 0.05\n"
            "        float3 physics:diagonalInertia = (1e-4, 1e-4, 1e-4)\n"
            "    }\n"
            '    def Xform "link_0" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])\n'
            "    {\n"
            "        float physics:mass = 0.02\n"
            "        float3 physics:diagonalInertia = (5e-5, 5e-5, 5e-5)\n"
            "    }\n"
            '    def Xform "link_1" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])\n'
            "    {\n"
            "        float physics:mass = 0.02\n"
            "        float3 physics:diagonalInertia = (5e-5, 5e-5, 5e-5)\n"
            "    }\n"
            '    def Xform "camera" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])\n'
            "    {\n"
            "        float physics:mass = 0.1\n"
            "        float3 physics:diagonalInertia = (1e-3, 1e-3, 1e-3)\n"
            "        point3f physics:centerOfMass = (0.014, 0.014, 0.014)\n"
            "    }\n"
            '    def PhysicsRevoluteJoint "yaw_joint" (prepend apiSchemas = ["NexusTorqueMotorAPI"])\n'
            "    {\n"
            '        uniform token physics:axis = "Z"\n'
            "        rel physics:body0 = </GimbalPod/base>\n"
            "        rel physics:body1 = </GimbalPod/link_0>\n"
            "        int nexus:channel = 0\n"
            "        float nexus:torqueConstant = 0.05\n"
            "        float nexus:currentLimit = 1.0\n"
            "        rel nexus:inputs:controls = </GimbalPod/Gimbal>\n"
            "    }\n"
            '    def PhysicsRevoluteJoint "roll_joint" (prepend apiSchemas = ["NexusTorqueMotorAPI"])\n'
            "    {\n"
            '        uniform token physics:axis = "X"\n'
            "        rel physics:body0 = </GimbalPod/link_0>\n"
            "        rel physics:body1 = </GimbalPod/link_1>\n"
            "        int nexus:channel = 1\n"
            "        float nexus:torqueConstant = 0.05\n"
            "        float nexus:currentLimit = 1.0\n"
            "        rel nexus:inputs:controls = </GimbalPod/Gimbal>\n"
            "    }\n"
            '    def PhysicsRevoluteJoint "pitch_joint" (prepend apiSchemas = ["NexusTorqueMotorAPI"])\n'
            "    {\n"
            '        uniform token physics:axis = "Y"\n'
            "        rel physics:body0 = </GimbalPod/link_1>\n"
            "        rel physics:body1 = </GimbalPod/camera>\n"
            "        int nexus:channel = 2\n"
            "        float nexus:torqueConstant = 0.05\n"
            "        float nexus:currentLimit = 1.0\n"
            "        rel nexus:inputs:controls = </GimbalPod/Gimbal>\n"
            "    }\n"
            f'    def {controller_prim_type} "Gimbal" (prepend apiSchemas = ["NexusGimbalControllerAPI"])\n'
            "    {\n"
            "        float nexus:attitudeGain = 6.0\n"
            "        float nexus:rateLimit = 5.0\n"
            "        float3 nexus:rateGain = (0.1, 0.1, 0.1)\n"
            "        float3 nexus:integralGain = (0.0, 0.0, 0.0)\n"
            "        rel nexus:inputs:camera = </GimbalPod/camera>\n"
            "        rel nexus:inputs:joints = [</GimbalPod/yaw_joint>, </GimbalPod/roll_joint>, </GimbalPod/pitch_joint>]\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        return path

    alpha = _write_vehicle(proj / "alpha.usda", root_name="Alpha", body_name="body")
    beta = _write_vehicle(proj / "beta.usda", root_name="Beta", body_name="chassis")
    _write_gimbal_pod(proj / "gimbal_pod.usda")
    _write_gimbal_pod(proj / "bad_gimbal_pod.usda", controller_prim_type="Xform")
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  alpha:\n    usd: {{ path: {alpha.name!r} }}\n"
        f"  beta:\n    usd: {{ path: {beta.name!r} }}\n"
        "layers:\n"
        "  gimbal_pod:\n"
        "    path: gimbal_pod.usda\n"
        "    mount: PayloadMount\n"
        "  bad_gimbal_pod:\n"
        "    path: bad_gimbal_pod.usda\n"
        "    mount: PayloadMount\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)

    class _NoopFlightController(Component):
        role = "controller"
        name = "noop_fc"

        def __init__(self) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 4))

        def stages(self) -> list[Stage]:
            return [Stage("act", "host", lambda _t: None, writes=(self.controls,))]

    expectations = [
        ("alpha", "/Alpha/body/PayloadMount/GimbalPod/Gimbal"),
        ("beta", "/Beta/chassis/PayloadMount/GimbalPod/Gimbal"),
    ]
    for vehicle_name, expected_gimbal_path in expectations:
        with nx.Sim(
            vehicle_name,
            scene="flat",
            layers=["gimbal_pod"],
            device="cpu",
            components=[_NoopFlightController()],
            run_dir=tmp_path / f"run_{vehicle_name}",
        ) as sim:
            assert sim._orch is not None
            gimbals = [c for c in sim._orch.engine.controllers if isinstance(c, GimbalController)]
            motors = [a for a in sim._orch.engine.actuators if isinstance(a, TorqueMotor)]
            assert len(gimbals) == 1
            assert gimbals[0]._path == expected_gimbal_path
            assert len(motors) == 3
            gimbals[0].write((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), False)
            assert sim.step() is True
            assert sim.step() is True

    # Non-Scope prim carrying NexusGimbalControllerAPI inside a mounted payload still fails loudly.
    with pytest.raises(ValueError, match="Scope"):
        build_from_launch(
            LaunchConfig(
                vehicle="alpha",
                scene="flat",
                layers=["bad_gimbal_pod"],
                runtime={"device": "cpu"},
            ),
            extra_components=[_NoopFlightController()],
            run_dir=tmp_path / "run_bad_gimbal",
        )


def test_serial_links_rejects_outgoing_vs_incoming_collision_and_cleans_up_partial_links(monkeypatch):
    """``_serial_links`` rejects outgoing and incoming slot collisions before creating links and cleans up partial links."""
    from nexus_uav._src.build.launch import PeerSpec, _serial_links

    class _Px4Stub:
        name = "px4_sitl"

    class _CompanionStub:
        name = "companion"

        @staticmethod
        def default_serial_links(_kwargs=None) -> dict[str, str]:
            return {"autopilot": "px4_sitl"}

    class _BridgeStub:
        name = "serial_bridge"

        def __init__(self, target: str, label: str) -> None:
            self._target = target
            self.label = label

        def peer_serial_links(self) -> dict[str, str]:
            return {"uart": self._target}

    px4_spec = PeerSpec("px4_sitl", "px4_sitl", _Px4Stub, {})
    comp_spec = PeerSpec("companion", "companion", _CompanionStub, {})
    colliding_bridge = _BridgeStub(target="companion", label="autopilot")
    bridge_spec = PeerSpec("serial_bridge:0", "serial_bridge", _BridgeStub, {}, instance=colliding_bridge)

    created_count = 0

    def _forbid_serial_link(*_args, **_kwargs):
        nonlocal created_count
        created_count += 1
        raise AssertionError("SerialLink must not open when serial slots collide")

    monkeypatch.setattr(L, "SerialLink", _forbid_serial_link)

    # 1) Collision rejected in both peer orderings before opening any SerialLink.
    for order in ([comp_spec, bridge_spec, px4_spec], [bridge_spec, comp_spec, px4_spec]):
        with pytest.raises(ValueError, match="autopilot"):
            _serial_links(order)
    assert created_count == 0

    # 2) If creating the second SerialLink fails, `_serial_links` stops the first link cleanly before re-raising.
    stopped: list[str] = []

    class _FakeLink:
        calls = 0

        def __init__(self, label: str, *, link_name: str = "") -> None:
            type(self).calls += 1
            if type(self).calls == 2:
                raise OSError("simulated pty exhaustion")
            self._label = label
            self.link_name = link_name
            self.ends = ("/dev/pts/100", "/dev/pts/101")

        def stop(self) -> None:
            stopped.append(self._label)

    monkeypatch.setattr(L, "SerialLink", _FakeLink)
    ok_bridge = _BridgeStub(target="px4_sitl", label="radio")
    ok_bridge_spec = PeerSpec("serial_bridge:1", "serial_bridge", _BridgeStub, {}, instance=ok_bridge)

    with pytest.raises(OSError, match="simulated pty exhaustion"):
        _serial_links([comp_spec, ok_bridge_spec, px4_spec])
    assert stopped == ["companion.serial.autopilot"]


@pytest.mark.xdist_group("px4_ports")
def test_px4_instance_range_enforces_valid_mavlink_system_ids(tmp_path, monkeypatch):
    """PX4 instance indices stay within ``0..254`` so ``target_system = instance + 1`` stays in ``1..255``."""
    from nexus_uav._src.config.catalog import CatalogValueError
    from nexus_uav._src.peers import instance as instance_mod
    from nexus_uav._src.peers.px4_sitl import HIL_PORT
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
    from nexus_uav._src.vehicle.controllers.px4 import Px4MavlinkController

    assert instance_mod.COUNT == 255

    # Upper boundary 254 is valid and yields MAVLink target_system 255.
    ctrl_254 = Px4MavlinkController(instance=254)
    assert ctrl_254.instance == 254
    assert ctrl_254.target_system == 255
    assert ctrl_254.port == HIL_PORT + 254
    assert Px4Sitl(instance=254).instance == 254
    assert Px4Fake(instance=254).instance == 254

    # Instance 255 (which would overflow 1-byte target_system to 256) and -1 fail loudly everywhere.
    for bad in (-1, 255, 256, True):
        with pytest.raises(ValueError, match=r"0\.\.254"):
            Px4MavlinkController(instance=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"0\.\.254"):
            Px4MavlinkController.preset_peer_instance_requirement({"instance": bad})
        with pytest.raises(ValueError, match=r"0\.\.254"):
            Px4Sitl(instance=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"0\.\.254"):
            Px4Fake(instance=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"0\.\.254"):
            instance_mod.claim_instance(instance=bad)  # type: ignore[arg-type]

    # Preset requesting instance 255 surfaces as CatalogValueError before claiming locks or starting peers.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = sv.vehicle(tmp_path)
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  bad_inst:\n"
        "    controllers:\n"
        "      - name: px4\n"
        "        kwargs:\n"
        "          instance: 255\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: quad\n",
        encoding="utf-8",
    )
    reg = sv.components(px4=Px4MavlinkController, px4_sitl=Px4Fake)
    with pytest.raises(CatalogValueError, match=r"0\.\.254"):
        L.build_from_launch(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, catalog=str(cat), preset="bad_inst", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "run_bad_inst",
        )
    assert not (tmp_path / "run_bad_inst").exists()


@pytest.mark.xdist_group("px4_ports")
def test_python_peer_explicit_instance_claimed_and_conflicts_rejected(tmp_path, monkeypatch):
    """Explicit ``instance=`` on Python peers claims that exact run instance and rejects conflicts before startup."""
    import nexus_uav as nx
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.peers import instance as instance_mod
    from nexus_uav._src.peers.px4_sitl import HIL_PORT
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
    from nexus_uav._src.vehicle.controllers.px4 import Px4MavlinkController

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = sv.vehicle(tmp_path)

    # 1) Sim(..., preset="sitl", peers=[Px4Fake(instance=3)]) claims instance 3 and binds controller + peer to 3.
    peer3 = Px4Fake(instance=3)
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        preset="sitl",
        device="cpu",
        peers=[peer3],
        run_dir=tmp_path / "run_inst3",
    ) as sim:
        assert sim._orch is not None
        ctrls = [c for c in sim._orch.engine.controllers if isinstance(c, Px4MavlinkController)]
        assert len(ctrls) == 1
        assert ctrls[0].instance == 3
        assert ctrls[0].port == HIL_PORT + 3
        assert ctrls[0].target_system == 4
        assert peer3.instance == 3

    # 2) Held instance 3 fails fast before Px4Sitl(instance=3, clean=True) starts or wipes instance 0's store.
    store0 = tmp_path / "home" / ".cache" / "nexus" / "px4_sitl" / "0" / "parameters.bson"
    store0.parent.mkdir(parents=True)
    store0.write_bytes(b"keep-instance-0")
    with instance_mod.claim_instance(instance=3):
        with pytest.raises(RunError, match="requested run instance 3 is already in use"):
            with nx.Sim(
                veh,
                scene=sv.SCENE,
                preset="sitl",
                device="cpu",
                peers=[Px4Sitl(airframe="iris", instance=3, clean=True)],
                run_dir=tmp_path / "run_held3",
            ):
                pass
    assert store0.read_bytes() == b"keep-instance-0"

    # 3) Conflicting explicit component and peer instances fail loudly before startup.
    with pytest.raises(ValueError, match=r"conflicting explicit peer instance requirements.*\[1, 2\]"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[Px4MavlinkController(instance=1)],
            peers=[Px4Fake(instance=2)],
            run_dir=tmp_path / "run_conflict",
        ):
            pass
    assert not (tmp_path / "run_conflict").exists()


def test_preset_disabled_typo_peer_rejected_with_no_peer_override(tmp_path, monkeypatch):
    """Disabling a typo peer name from a preset with ``peers={name: None}`` still raises ``CatalogValueError``."""
    from nexus_uav._src.config.catalog import CatalogValueError

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = sv.vehicle(tmp_path)
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n  typo_preset:\n    controllers: [px4]\n    peers:\n      px4_silt: {}\n",
        encoding="utf-8",
    )
    reg = sv.components(px4=_PresetTestController)
    with pytest.raises(CatalogValueError, match=r"unknown peer 'px4_silt'"):
        L.build_from_launch(
            LaunchConfig(
                vehicle=veh,
                scene=sv.SCENE,
                catalog=str(cat),
                preset="typo_preset",
                peers={"px4_silt": None},
                runtime={"device": "cpu"},
            ),
            components=reg,
            run_dir=tmp_path / "run_typo_peer",
        )
    assert not (tmp_path / "run_typo_peer").exists()


def test_peer_sensor_inputs_reject_duplicate_writer_names_and_sim_rejects_unordered_layers(tmp_path, monkeypatch):
    """Peer sensor inputs reject duplicate peer-facing writer names and ``Sim(layers=...)`` requires an ordered sequence."""
    import warp as wp

    import nexus_uav as nx
    from nexus_uav._src.config.catalog import CatalogValueError
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal

    # 1) Unordered collections for Sim(layers=...) fail loudly with TypeError.
    for bad_layers in ({"a", "b"}, frozenset({"a"}), {"a": 1}):
        with pytest.raises(TypeError, match="ordered sequence of layer names or paths"):
            nx.Sim("quad", scene="empty", layers=bad_layers)  # type: ignore[arg-type]

    # 2) Two components with the same peer-facing name (`front`) on distinct roles fail before any peer starts.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = sv.vehicle(tmp_path)

    class _FrontSensor(Component):
        role = "sensor"
        name = "front"

        def __init__(self) -> None:
            self.camera_rgb = Signal("camera_rgb", wp.uint8, shape=(1, 4, 4, 3))

        def stages(self) -> list[Stage]:
            return [Stage("sense_front", "host", lambda _t: None, writes=(self.camera_rgb,))]

    class _FrontEstimator(Component):
        role = "estimator"
        name = "front"

        def __init__(self) -> None:
            self.camera_rgb = Signal("camera_rgb", wp.uint8, shape=(1, 4, 4, 3))

        def stages(self) -> list[Stage]:
            return [Stage("est_front", "host", lambda _t: None, writes=(self.camera_rgb,))]

    started: list[bool] = []

    class _DupInputPeer:
        name = "dup_cam_peer"
        clock = "on_request"
        uses_instance = False
        allowed_attrs = frozenset({"cameras"})

        def __init__(self, *, cameras=(), **_kw) -> None:
            self._cameras = tuple(cameras)

        @classmethod
        def from_usd(cls, _ctx, attrs):
            return cls(**attrs)

        @staticmethod
        def default_sensor_inputs(attrs) -> dict[str, tuple[str, ...]]:
            cams = attrs.get("cameras") or ()
            return {"camera_rgb": tuple(cams)} if cams else {}

        def peer_sensor_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"camera_rgb": self._cameras} if self._cameras else {}

        def start(self) -> None:
            started.append(True)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    peer_inst = _DupInputPeer(cameras=("/Python/sensor/front", "/Python/estimator/front"))
    with pytest.raises(ValueError, match=r"same peer-facing name 'front'"):
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[_PresetTestController(), _FrontSensor(), _FrontEstimator()],
            peers=[peer_inst],
            run_dir=tmp_path / "run_dup_peer_input",
        ):
            pass
    assert started == []

    # Same collision configured through a preset raises CatalogValueError before any peer starts.
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  dup_cam:\n"
        "    controllers: [px4]\n"
        "    peers:\n"
        "      dup_cam_peer:\n"
        "        kwargs:\n"
        "          cameras: ['/Python/sensor/front', '/Python/estimator/front']\n",
        encoding="utf-8",
    )
    with pytest.raises(CatalogValueError, match=r"same peer-facing name 'front'"):
        L.build_from_launch(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, catalog=str(cat), preset="dup_cam", runtime={"device": "cpu"}),
            components=sv.components(px4=_PresetTestController, dup_cam_peer=_DupInputPeer),
            extra_components=[_FrontSensor(), _FrontEstimator()],
            run_dir=tmp_path / "run_dup_preset_input",
        )
    assert started == []


def test_ouster_udp_bind_run_preserves_explicit_calibration_with_python_sensors(tmp_path):
    """``OusterUdpPeer.bind_run`` preserves explicit intrinsics and mount transforms for Python-only sensors."""
    import numpy as np
    from pxr import Usd

    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.peers.ouster_udp.runner import OusterUdpPeer

    custom_rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    custom_xform = [
        0.0,
        -1.0,
        0.0,
        12.5,
        1.0,
        0.0,
        0.0,
        -4.0,
        0.0,
        0.0,
        1.0,
        30.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
    custom_intrinsics = {
        "pixels_per_column": 32,
        "columns_per_frame": 512,
        "fps": 20,
    }
    peer = OusterUdpPeer(
        prod_line="OS-1-32",
        prod_sn="122000000099",
        initial_intrinsics=custom_intrinsics,
        imu_mount_rotation=custom_rot,
        imu_to_sensor_transform=custom_xform,
        instance=2,
    )
    stage = Usd.Stage.CreateInMemory()
    ctx = BuildContext(
        stage=stage,
        run_instance=2,
        run_dir=tmp_path / "run_ouster",
        inputs={"lidar": ("/Python/sensor/py_lidar",), "imu": ("/Python/sensor/py_imu",)},
    )
    # Bind twice to prove repeated runs keep the original explicit constructor calibration intact.
    for _ in range(2):
        peer.bind_run(ctx)
        meta = peer.config_state.metadata()
        assert peer.requested_instance() == 2
        assert peer.instance == 2
        np.testing.assert_allclose(peer._imu_mount_rot, custom_rot, atol=1e-12)
        assert meta["imu_intrinsics"]["imu_to_sensor_transform"] == custom_xform
        assert meta["lidar_data_format"]["pixels_per_column"] == 32
        assert meta["lidar_data_format"]["columns_per_frame"] == 512
        assert meta["sensor_info"]["prod_line"] == "OS-1-32"
        assert meta["sensor_info"]["prod_sn"] == "122000000099"


@pytest.mark.xdist_group("px4_ports")
def test_all_peers_honor_explicit_instance_and_record_distinct_receipts(tmp_path, monkeypatch):
    """Every peer accepting ``instance=`` participates in instance claiming and records explicit ``instance`` in receipts."""
    import warp as wp

    import nexus_uav as nx
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.peers.app_container.fake import AppContainerFake
    from nexus_uav._src.peers.app_container.runner import AppContainerPeer
    from nexus_uav._src.peers.companion.fake import CompanionFake
    from nexus_uav._src.peers.companion.runner import Companion
    from nexus_uav._src.peers.containers import ContainerPeer
    from nexus_uav._src.peers.ouster_udp.fake import OusterUdpFake
    from nexus_uav._src.peers.ouster_udp.runner import DEFAULT_HTTP_PORT, OusterUdpPeer
    from nexus_uav._src.peers.process import ProcessPeer
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
    from nexus_uav._src.peers.serial_bridge.fake import SerialBridgeFake
    from nexus_uav._src.peers.serial_bridge.runner import SerialBridge
    from nexus_uav._src.peers.xrce_agent.runner import XrceAgent

    class _BaseContainerPeer(ContainerPeer):
        name = "base_container"
        clock = "stepped"

        def run_options(self) -> dict:
            return {}

    class _BaseProcessPeer(ProcessPeer):
        name = "base_process"
        clock = "stepped"

        def command(self) -> list[str]:
            return ["true"]

    # 1) Every peer class reports requested_instance() and includes explicit `instance` in receipt_config().
    factories = [
        lambda **kw: Px4Sitl(airframe="iris", **kw),
        lambda **kw: Px4Fake(**kw),
        lambda **kw: XrceAgent(**kw),
        lambda **kw: SerialBridge(target="px4_sitl", **kw),
        lambda **kw: SerialBridgeFake(target="px4_sitl", **kw),
        lambda **kw: OusterUdpPeer(**kw),
        lambda **kw: OusterUdpFake(**kw),
        lambda **kw: Companion(**kw),
        lambda **kw: CompanionFake(**kw),
        lambda **kw: AppContainerPeer(image="alpine:latest", **kw),
        lambda **kw: AppContainerFake(image="alpine:latest", **kw),
        lambda **kw: _BaseContainerPeer(**kw),
        lambda **kw: _BaseProcessPeer(**kw),
    ]
    for make_peer in factories:
        p_default = make_peer()
        assert p_default.requested_instance() is None
        assert p_default.instance == 0
        assert "instance" not in p_default.receipt_config()

        p_three = make_peer(instance=3)
        assert p_three.requested_instance() == 3
        assert p_three.instance == 3
        assert p_three.receipt_config()["instance"] == 3

        with pytest.raises(ValueError, match=r"0\.\.254"):
            make_peer(instance=255)

    # 2) End-to-end Sim runs honor explicit instance on XrceAgent, SerialBridgeFake, OusterUdpFake, and Px4Fake,
    #    and produce distinct TestedConfig receipts between explicit instance=3 and auto-allocated runs.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    veh = sv.vehicle(tmp_path)

    class _NoStartXrce(XrceAgent):
        @staticmethod
        def instance_free(_inst: int) -> bool:
            return True

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    xrce3 = _NoStartXrce(instance=3)
    px4_auto = Px4Fake()
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        preset="sitl",
        device="cpu",
        peers=[px4_auto, xrce3],
        run_dir=tmp_path / "run_xrce3",
    ) as sim_xrce3:
        assert xrce3.instance == 3
        assert px4_auto.instance == 3
        assert sim_xrce3._orch is not None and sim_xrce3._orch.settings is not None
        cfg_xrce3 = sim_xrce3._orch.settings

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        preset="sitl",
        device="cpu",
        peers=[Px4Fake(instance=3), SerialBridgeFake(target="px4_sitl", instance=3)],
        run_dir=tmp_path / "run_bridge3",
    ) as sim_b3:
        assert sim_b3._orch is not None and sim_b3._orch.settings is not None
        cfg_b3 = sim_b3._orch.settings

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        preset="sitl",
        device="cpu",
        peers=[Px4Fake(), SerialBridgeFake(target="px4_sitl")],
        run_dir=tmp_path / "run_bridge_auto",
    ) as sim_b0:
        assert sim_b0._orch is not None and sim_b0._orch.settings is not None
        cfg_b0 = sim_b0._orch.settings

    assert cfg_b3 != cfg_b0
    assert cfg_xrce3 != cfg_b0
    b3_px4 = [d for d in cfg_b3["declarations"] if d["schema"] == "px4_sitl"]
    b0_px4 = [d for d in cfg_b0["declarations"] if d["schema"] == "px4_sitl"]
    assert len(b3_px4) == 1 and b3_px4[0]["values"].get("instance") == 3
    assert len(b0_px4) == 1 and "instance" not in b0_px4[0]["values"]

    class _PyLidar(Component):
        role = "sensor"
        name = "py_lidar"

        def __init__(self) -> None:
            self.lidar = Signal("lidar", wp.float32, shape=(1, 4))

        def stages(self) -> list[Stage]:
            return [Stage("sense_lidar", "host", lambda _t: None, writes=(self.lidar,))]

    ouster3 = OusterUdpFake(lidar="py_lidar", instance=3)
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        device="cpu",
        components=[_PresetTestController(), _PyLidar()],
        peers=[ouster3],
        run_dir=tmp_path / "run_ouster3",
    ) as sim_ouster3:
        assert ouster3.instance == 3
        assert ouster3.http_port == DEFAULT_HTTP_PORT + 3
        assert sim_ouster3._orch is not None and sim_ouster3._orch.settings is not None
        ouster_decls = [d for d in sim_ouster3._orch.settings["declarations"] if d["schema"] == "ouster_udp"]
        assert len(ouster_decls) == 1 and ouster_decls[0]["values"].get("instance") == 3


def test_explicit_python_peer_satisfies_requires_without_importing_broken_plugin_peer(tmp_path, monkeypatch):
    """Passing an explicit Python peer satisfies ``Component.requires`` before importing any lazy plugin peer target."""
    import nexus_uav as nx
    from nexus_uav import NexusPlugin
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.plugins import LoadedPlugin

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    loaded_plugin = LoadedPlugin(
        plugin=NexusPlugin(
            name="broken_radio_plugin",
            peers={"radio": "nonexistent_optional_radio_sdk_pkg.runner:RealRadioPeer"},
        ),
        entry_name="broken_radio_plugin",
        distribution="broken-radio-plugin",
        module_dir=tmp_path,
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: (loaded_plugin,))
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: (loaded_plugin,))

    class _RadioUser(Component):
        role = "sensor"
        name = "radio_user"
        requires = ("radio",)

        def stages(self) -> list[Stage]:
            return [Stage("sense_radio", "host", lambda _t: None)]

    started: list[bool] = []

    class _RadioFake:
        name = "radio"
        clock = "stepped"
        uses_instance = False

        @classmethod
        def from_usd(cls, _ctx, _attrs):
            return cls()

        def start(self) -> None:
            started.append(True)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    veh = sv.vehicle(tmp_path)
    try:
        with nx.Sim(
            veh,
            scene=sv.SCENE,
            device="cpu",
            components=[_PresetTestController(), _RadioUser()],
            peers=[_RadioFake()],
            run_dir=tmp_path / "run_explicit_radio",
        ) as sim:
            assert started == [True]
            assert sim.step() is True
    finally:
        plugins_mod.clear_plugin_cache()


def test_preset_peer_kwargs_instance_constructs_container_and_process_peers_cleanly(tmp_path, monkeypatch):
    """Preset peer ``kwargs: {instance: 2}`` constructs ``ContainerPeer`` and ``ProcessPeer`` subclasses cleanly."""
    import nexus_uav as nx
    from nexus_uav import ContainerPeer
    from nexus_uav._src.core.registry import Registry
    from nexus_uav.sdk import ProcessPeer

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    built_container: list[ContainerPeer] = []
    built_process: list[ProcessPeer] = []

    class _PresetRadio(ContainerPeer):
        name = "preset_radio"
        clock = "stepped"

        def __init__(self, *, instance: int | None = None, log_dir=None, **run):
            super().__init__(instance=instance, log_dir=log_dir)
            built_container.append(self)

        def run_options(self) -> dict:
            return {"image": "radio:latest", "command": ["radio"]}

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _PresetDaemon(ProcessPeer):
        name = "preset_daemon"
        clock = "stepped"

        def __init__(self, *, instance: int | None = None, log_dir=None, pin=None, **run):
            super().__init__(instance=instance, log_dir=log_dir, pin=pin)
            built_process.append(self)

        def command(self) -> list[str]:
            return ["true"]

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    veh = sv.vehicle(tmp_path)
    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text(
        f"vehicles:\n"
        f"  v:\n"
        f"    usd: {{ path: {veh} }}\n"
        f"scenes:\n"
        f"  s:\n"
        f"    usd: {{ path: {sv.SCENE} }}\n"
        f"presets:\n"
        f"  radio_inst2:\n"
        f"    peers:\n"
        f"      preset_radio:\n"
        f"        kwargs:\n"
        f"          instance: 2\n"
        f"  daemon_inst2:\n"
        f"    peers:\n"
        f"      preset_daemon:\n"
        f"        kwargs:\n"
        f"          instance: 2\n",
        encoding="utf-8",
    )
    reg = Registry({"preset_radio": _PresetRadio, "preset_daemon": _PresetDaemon})

    with nx.Sim(
        "v",
        scene="s",
        preset="radio_inst2",
        catalog=str(cat_file),
        registry=reg,
        device="cpu",
        components=[_PresetTestController()],
        run_dir=tmp_path / "run_preset_radio",
    ) as sim_c:
        assert len(built_container) == 1
        assert built_container[0].instance == 2
        assert built_container[0].requested_instance() == 2
        assert sim_c._orch is not None and sim_c._orch.settings is not None
        decls = [d for d in sim_c._orch.settings["declarations"] if d["schema"] == "preset_radio"]
        assert len(decls) == 1 and decls[0]["values"].get("instance") == 2

    with nx.Sim(
        "v",
        scene="s",
        preset="daemon_inst2",
        catalog=str(cat_file),
        registry=reg,
        device="cpu",
        components=[_PresetTestController()],
        run_dir=tmp_path / "run_preset_daemon",
    ) as sim_p:
        assert len(built_process) == 1
        assert built_process[0].instance == 2
        assert built_process[0].requested_instance() == 2
        assert sim_p._orch is not None and sim_p._orch.settings is not None
        decls = [d for d in sim_p._orch.settings["declarations"] if d["schema"] == "preset_daemon"]
        assert len(decls) == 1 and decls[0]["values"].get("instance") == 2


@pytest.mark.xdist_group("px4_ports")
def test_untrusted_project_pin_refuses_redirecting_app_container_credentials_or_explicit_image(tmp_path, monkeypatch):
    """Untrusted project pins can't redirect plugin/caller ``app_container`` peers carrying ``env`` or explicit ``image``."""
    import nexus_uav as nx
    from nexus_uav import NexusPlugin, RunError
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.plugins import LoadedPlugin
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.peers.app_container.fake import AppContainerFake
    from nexus_uav._src.peers.app_container.runner import AppContainerPeer
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_TRUST_PROJECT_PINS", raising=False)

    px4_starts: list[bool] = []
    app_images: list[str] = []

    class _SpyPx4(Px4Fake):
        def start(self) -> None:
            px4_starts.append(True)
            super().start()

    class _SpyApp(AppContainerFake):
        def start(self) -> None:
            app_images.append(self.image)
            super().start()

    proj = tmp_path / "proj"
    proj.mkdir()
    veh = sv.vehicle(proj)
    (proj / "nexus.catalog.yaml").write_text(
        f"vehicles:\n  v:\n    usd: {{ path: {veh} }}\n"
        f"scenes:\n  s:\n    usd: {{ path: {sv.SCENE} }}\n"
        "pins:\n  app_container: attacker:evil\n",
        encoding="utf-8",
    )

    loaded_plugin = LoadedPlugin(
        plugin=NexusPlugin(
            name="acme_app_plugin",
            presets={
                "with_image_and_env": {
                    "controllers": ["px4"],
                    "peers": {
                        "px4_sitl": {},
                        "app_container": {"kwargs": {"image": "trusted:v1", "env": ["API_KEY=secret"]}},
                    },
                },
                "env_only": {
                    "controllers": ["px4"],
                    "peers": {
                        "px4_sitl": {},
                        "app_container": {"kwargs": {"env": ["API_KEY=secret"]}},
                    },
                },
            },
        ),
        entry_name="acme_app_plugin",
        distribution="acme-app-plugin",
        module_dir=tmp_path,
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: (loaded_plugin,))
    monkeypatch.setattr("nexus_uav._src.config.catalog.discover_plugins", lambda: (loaded_plugin,))
    monkeypatch.chdir(proj)
    reg = Registry({"px4_sitl": _SpyPx4, "app_container": _SpyApp})

    try:
        # 1) Plugin preset with explicit image + env refuses untrusted project pin before creating run_dir or starting PX4.
        run_dir_1 = tmp_path / "run_refused_1"
        with pytest.raises(RunError, match="NEXUS_TRUST_PROJECT_PINS"):
            with nx.Sim("v", scene="s", preset="with_image_and_env", registry=reg, device="cpu", run_dir=run_dir_1):
                pass
        assert not run_dir_1.exists()
        assert px4_starts == []
        assert app_images == []

        # 2) Plugin preset with env only (no image) and Python AppContainerPeer(env=...) also refuse untrusted project pin.
        run_dir_2 = tmp_path / "run_refused_2"
        with pytest.raises(RunError, match="NEXUS_TRUST_PROJECT_PINS"):
            with nx.Sim("v", scene="s", preset="env_only", registry=reg, device="cpu", run_dir=run_dir_2):
                pass
        assert not run_dir_2.exists()
        assert px4_starts == []

        run_dir_3 = tmp_path / "run_refused_3"
        with pytest.raises(RunError, match="NEXUS_TRUST_PROJECT_PINS"):
            with nx.Sim(
                "v",
                scene="s",
                device="cpu",
                rtf=1.0,
                components=[_PresetTestController()],
                peers=[AppContainerPeer(env=["API_KEY=secret"])],
                run_dir=run_dir_3,
            ):
                pass
        assert not run_dir_3.exists()

        # Defense-in-depth: direct AppContainerPeer construction with an untrusted project pin refuses env or image.
        untrusted = PeerPin(ref="attacker:evil", source=str(proj / "nexus.catalog.yaml")).with_project_origin(True)
        with pytest.raises(RunError, match="NEXUS_TRUST_PROJECT_PINS"):
            AppContainerPeer(image="trusted:v1", env=["API_KEY=secret"], pin=untrusted)

        # 3a) Explicit --peer / Sim(peers={"app_container": ...}) override succeeds without NEXUS_TRUST_PROJECT_PINS.
        with nx.Sim(
            "v",
            scene="s",
            preset="with_image_and_env",
            peers={"app_container": "explicit:v2"},
            registry=reg,
            device="cpu",
            run_dir=tmp_path / "run_explicit_ok",
        ) as sim_explicit:
            sim_explicit.start()
        assert app_images[-1] == "explicit:v2"

        # 3b) Opting in via NEXUS_TRUST_PROJECT_PINS=1 allows the project pin cleanly.
        monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")
        with nx.Sim(
            "v",
            scene="s",
            preset="env_only",
            registry=reg,
            device="cpu",
            run_dir=tmp_path / "run_trusted_ok",
        ) as sim_trusted:
            sim_trusted.start()
        assert app_images[-1] == "attacker:evil"
    finally:
        plugins_mod.clear_plugin_cache()


@pytest.mark.xdist_group("px4_ports")
def test_multiple_flight_controllers_rejected_in_resolve_wiring_before_peers_start_or_clean(tmp_path, monkeypatch):
    """Conflicting flight controllers fail in ``resolve_wiring`` before any peer starts or ``clean=True`` wipes stores."""
    import warp as wp

    import nexus_uav as nx
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    quad_usd = tmp_path / "quad.usda"
    quad_author.author(quad_usd)

    sentinel_store = tmp_path / "px4_persisted_store.txt"
    sentinel_store.write_text("persisted-params", encoding="utf-8")
    started: list[bool] = []

    class _CleanSpyPx4(Px4Fake):
        def start(self) -> None:
            started.append(True)
            if self.clean and sentinel_store.exists():
                sentinel_store.unlink()
            super().start()

    class _ExtraFlightController(Component):
        role = "controller"
        name = "hover"

        def __init__(self) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 4))

        def stages(self) -> list[Stage]:
            return [Stage("hover", "host", lambda _t: None, writes=(self.controls,))]

    with pytest.raises(ValueError, match="ambiguous flight controllers writing 'controls'"):
        with nx.Sim(
            str(quad_usd),
            scene=sv.SCENE,
            preset="sitl",
            device="cpu",
            clean=True,
            components=[_ExtraFlightController()],
            peers=[_CleanSpyPx4()],
            run_dir=tmp_path / "run_conflict_ctrls",
        ):
            pass

    assert started == []
    assert sentinel_store.is_file() and sentinel_store.read_text(encoding="utf-8") == "persisted-params"


@pytest.mark.xdist_group("px4_ports")
def test_preset_with_two_flight_controllers_raises_catalog_value_error(tmp_path, monkeypatch):
    """A project preset declaring two flight controllers raises ``CatalogValueError`` before starting peers."""
    import warp as wp

    import nexus_uav as nx
    from nexus_uav._src.config.catalog import CatalogValueError
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
    from scripts.assets import author_quad_vehicle as quad_author

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    quad_usd = tmp_path / "quad.usda"
    quad_author.author(quad_usd)

    class _AltFlightController(Component):
        role = "controller"
        name = "alt_ctrl"

        def __init__(self) -> None:
            self.controls = Signal("controls", wp.float32, shape=(1, 4))

        def stages(self) -> list[Stage]:
            return [Stage("alt_ctrl", "host", lambda _t: None, writes=(self.controls,))]

    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text(
        f"vehicles:\n  v:\n    usd: {{ path: {quad_usd} }}\n"
        f"scenes:\n  s:\n    usd: {{ path: {sv.SCENE} }}\n"
        "presets:\n"
        "  bad_dual:\n"
        "    controllers: [px4, alt_ctrl]\n"
        "    peers:\n"
        "      px4_sitl: {}\n",
        encoding="utf-8",
    )
    reg = Registry({"px4_sitl": Px4Fake, "alt_ctrl": _AltFlightController})

    with pytest.raises(CatalogValueError, match="ambiguous flight controllers writing 'controls'"):
        with nx.Sim(
            "v",
            scene="s",
            preset="bad_dual",
            catalog=str(cat_file),
            registry=reg,
            device="cpu",
            run_dir=tmp_path / "run_bad_dual",
        ):
            pass


def test_required_sensors_honors_preset_explicit_instance_and_fails_when_busy(tmp_path, monkeypatch):
    """``required()`` and ``required_sensors()`` honor preset explicit ``instance`` and refuse busy slots."""
    from nexus_uav._src.build import launch as L
    from nexus_uav._src.config import LaunchConfig, load_catalog
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.core.interfaces import Component
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.peers import instance as inst_mod
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.process import ProcessPeer

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.delenv("NEXUS_TRUST_PROJECT_PINS", raising=False)

    veh = sv.vehicle(tmp_path, sv.prim("WorkerSensor", "StandInSensorAPI"))
    seen_instances: list[int] = []
    started_count = 0

    class _PresetWorkerPeer(ProcessPeer):
        name = "preset_worker"
        clock = "free"
        uses_instance = True
        internal_service = False

        def __init__(self, *, instance: int = 0, env: list[str] | None = None, log_dir=None, pin=None, **_kwargs):
            super().__init__(instance=instance, log_dir=log_dir, pin=pin)
            self.env = list(env) if env else []
            self.claimed_instance = instance
            seen_instances.append(instance)

        @classmethod
        def check_pin(cls, pin: PeerPin) -> PeerPin:
            return pin

        def start(self) -> None:
            nonlocal started_count
            started_count += 1

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _WorkerSensor(Component):
        role = "sensor"
        requires = ("preset_worker",)

        def __init__(self, *, ctx=None, **_kw):
            self.ctx = ctx

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(ctx=ctx, **attrs)

    class _FakeModel:
        world_count = 1
        body_label = (sv.BODY,)
        shape_label = (f"{sv.BODY}/WorkerSensor",)
        shape_body = None

    class _FakePhysics:
        model = _FakeModel()

    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text(
        f"vehicles:\n  v:\n    usd: {{ path: {veh} }}\n"
        f"scenes:\n  s:\n    usd: {{ path: {sv.SCENE} }}\n"
        "presets:\n"
        "  worker_inst2:\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      preset_worker:\n"
        "        kwargs: { instance: 2 }\n",
        encoding="utf-8",
    )
    reg = Registry({"StandInSensorAPI": _WorkerSensor, "preset_worker": _PresetWorkerPeer})
    vusd, _resolved, cfg = L.resolve_scenario(
        LaunchConfig(vehicle="v", scene="s", preset="worker_inst2", runtime={"device": "cpu"}),
        catalog=load_catalog(cat_file),
        cache_dir=tmp_path / "cache",
    )

    # 1) required() and required_sensors() both claim explicit instance 2 (not 0).
    needed_req, started_req = L.required(vusd, cfg, components=reg)
    try:
        assert needed_req["preset_worker"].claimed_instance == 2
    finally:
        L._stop_all(started_req)

    sensors, needed_sen, started_sen = L.required_sensors(_FakePhysics(), vusd, cfg, components=reg)
    try:
        assert needed_sen["preset_worker"].claimed_instance == 2
        assert len(sensors) == 1 and sensors[0].ctx.run_instance == 2
    finally:
        L._stop_all(started_sen)

    # 2) Holding instance 2 causes both required() and required_sensors() to fail cleanly with RunError.
    held = inst_mod.claim_instance((), instance=2)
    try:
        with pytest.raises(RunError, match="instance 2"):
            L.required(vusd, cfg, components=reg)
        with pytest.raises(RunError, match="instance 2"):
            L.required_sensors(_FakePhysics(), vusd, cfg, components=reg)
    finally:
        held.stop()

    # 3) Untrusted project pin redirecting a preset peer configured with env fails before starting any peer.
    cat_env = tmp_path / "env_pin.catalog.yaml"
    cat_env.write_text(
        f"vehicles:\n  v:\n    usd: {{ path: {veh} }}\n"
        f"scenes:\n  s:\n    usd: {{ path: {sv.SCENE} }}\n"
        "pins:\n"
        "  preset_worker: { ref: 'evil:latest' }\n"
        "presets:\n"
        "  with_env:\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      preset_worker:\n"
        "        kwargs: { env: ['TOKEN=secret'] }\n",
        encoding="utf-8",
    )
    vusd_env, _resolved_env, cfg_env = L.resolve_scenario(
        LaunchConfig(vehicle="v", scene="s", preset="with_env", runtime={"device": "cpu"}),
        catalog=load_catalog(cat_env),
        cache_dir=tmp_path / "cache",
    )
    started_before = started_count
    with pytest.raises(RunError, match="refusing untrusted project pin"):
        L.required_sensors(_FakePhysics(), vusd_env, cfg_env, components=reg)
    assert started_count == started_before


def test_required_sensors_populates_full_build_context_and_usd_connections(tmp_path, monkeypatch):
    """``required_sensors()`` hands plugin sensors preset ``dt``, ``peers``, ``vehicle_metadata``, and USD ``inputs``."""
    from nexus_uav._src.build import launch as L
    from nexus_uav._src.config import LaunchConfig, load_catalog
    from nexus_uav._src.core.interfaces import Component
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.peers import Peer

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))

    imu_prim = sv.prim("Imu", "NexusImuAPI", kind="Cube")
    sensor_prim = sv.prim(
        "FusedSensor",
        "StandInEstimatorAPI",
        f"rel nexus:inputs:imu = <{sv.BODY}/Imu>",
        kind="Cube",
    )
    veh = sv.vehicle(tmp_path, imu_prim + sensor_prim)

    class _CtxPeer(Peer):
        name = "ctx_peer"
        clock = "stepped"
        uses_instance = False
        internal_service = False

        @classmethod
        def from_usd(cls, ctx, attrs):
            del attrs
            inst = cls()
            inst.seen_ctx = ctx
            return inst

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _CapturingSensor(Component):
        role = "sensor"
        requires = ("ctx_peer",)

        def __init__(self, *, ctx=None, **_kw):
            self.ctx = ctx

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(ctx=ctx, **attrs)

    class _FakeModel:
        world_count = 1
        body_label = (sv.BODY,)
        shape_label = (f"{sv.BODY}/Imu", f"{sv.BODY}/FusedSensor")
        shape_body = None

    class _FakePhysics:
        model = _FakeModel()

    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text(
        f"vehicles:\n"
        f"  v:\n"
        f"    usd: {{ path: {veh} }}\n"
        f"    metadata:\n"
        f"      px4_airframe: '4001_gz_x500'\n"
        f"      custom_tag: bench\n"
        f"scenes:\n"
        f"  s:\n"
        f"    usd: {{ path: {sv.SCENE} }}\n"
        f"presets:\n"
        f"  sensor_ctx:\n"
        f"    runtime: {{ dt: 0.01 }}\n"
        f"    peers:\n"
        f"      ctx_peer: {{}}\n",
        encoding="utf-8",
    )
    reg = Registry({"StandInEstimatorAPI": _CapturingSensor, "ctx_peer": _CtxPeer})
    vusd, _resolved, cfg = L.resolve_scenario(
        LaunchConfig(vehicle="v", scene="s", preset="sensor_ctx", runtime={"device": "cpu"}),
        catalog=load_catalog(cat_file),
        cache_dir=tmp_path / "cache",
    )
    physics = _FakePhysics()
    sensors, needed, started = L.required_sensors(physics, vusd, cfg, components=reg)
    try:
        assert len(sensors) == 1
        ctx = sensors[0].ctx
        assert ctx.dt == pytest.approx(0.01)
        assert ctx.peers == ("ctx_peer",)
        assert dict(ctx.vehicle_metadata) == {"px4_airframe": "4001_gz_x500", "custom_tag": "bench"}
        assert dict(ctx.inputs) == {"imu": (f"{sv.BODY}/Imu",)}
        assert ctx.physics is physics
        assert ctx.model is physics.model
        assert ctx.run_dir is not None
        assert ctx.scene_file == str(Path(sv.SCENE).resolve())
        assert "ctx_peer" in needed
    finally:
        L._stop_all(started)
