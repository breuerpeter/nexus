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
    """Write a pure physical quadrotor Universal Scene Description (USD) file over ``fixture_vehicle.usda``
    with no controller or peer scopes.
    """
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
        '    over "Controller" (\n'
        "        active = false\n"
        "    )\n"
        "    {\n"
        "    }\n"
        "}\n"
    )
    return path


class _PresetTestController(Component):
    """Stand-in controller recording kwargs forwarded from ``PresetController.kwargs``."""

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

    registry = Registry({"PresetCtrlAPI": _PresetTestController, "NexusPx4SitlAPI": _PresetTestPeer})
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

    # Running the same preset against a file that already declares NexusPx4SitlAPI doesn't duplicate the peer.
    _PresetTestPeer.built = []
    with_px4_dir = tmp_path / "with_px4"
    with_px4_dir.mkdir()
    usd_with_px4 = sv.vehicle(with_px4_dir, px4=True)
    loop_dup = L.build_from_launch(
        LaunchConfig(vehicle=usd_with_px4, scene="flat", preset="software_stack"),
        components=Registry(
            {
                "NexusPx4API_1": _PresetTestController,
                "PresetCtrlAPI": _PresetTestController,
                "NexusPx4SitlAPI": _PresetTestPeer,
            }
        ),
        run_dir=tmp_path / "run_dup",
    )
    try:
        assert len(_PresetTestPeer.built) == 1
        assert _PresetTestPeer.built[0]["attrs"]["mode"] == "bench"
        assert _PresetTestPeer.built[0]["attrs"]["airframe"] == "astro_max"
    finally:
        loop_dup.close()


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
    reg = Registry({"PresetCtrlAPI": _PresetTestController, "NexusPx4SitlAPI": _PresetTestPeer})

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
    veh = sv.vehicle(veh_dir, px4=True)
    cat_file = tmp_path / "custom.catalog.yaml"
    cat_file.write_text("pins:\n  px4_sitl: 'custom/px4@5555555555555555555555555555555555555555'\n")

    reg = Registry({"NexusPx4API_1": _PresetTestController, "NexusPx4SitlAPI": _PresetTestPeer})
    _PresetTestPeer.built = []
    loop_path = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, catalog=str(cat_file), runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_path",
    )
    loop_path.close()
    pin_by_path = _PresetTestPeer.built[-1]["pin"]

    _PresetTestPeer.built = []
    preloaded = load_catalog(cat_file)
    loop_preloaded = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, runtime={"device": "cpu"}),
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


def test_peer_owned_vehicle_metadata_applies_to_usd_declared_peer_without_overwriting_explicit_values(
    tmp_path, monkeypatch
):
    """``Peer.vehicle_metadata_kwargs`` fills unset airframes on USD-declared peers while keeping explicit USD values."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    # USD declaring NexusPx4SitlAPI with NO nexus:airframe authored.
    unset_veh = tmp_path / "unset_px4.usda"
    unset_veh.write_text(
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "vehicle"\n'
        "    metersPerUnit = 1\n"
        '    upAxis = "Z"\n'
        f"    subLayers = [@{sv.BASE.resolve()}@]\n"
        ")\n\n"
        'over "vehicle"\n'
        "{\n"
        '    def Scope "Px4" (\n'
        '        prepend apiSchemas = ["NexusPx4SitlAPI"]\n'
        "    )\n"
        "    {\n"
        "    }\n"
        "}\n"
    )
    explicit_dir = tmp_path / "explicit_veh"
    explicit_dir.mkdir()
    explicit_veh = sv.vehicle(explicit_dir, px4=True)  # authors nexus:airframe = "astro_max"

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  meta_unset:\n    usd: {{ path: {str(unset_veh)!r} }}\n    px4_airframe: quad_from_meta\n"
        f"  meta_explicit:\n    usd: {{ path: {str(explicit_veh)!r} }}\n    px4_airframe: quad_from_meta\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"NexusPx4API_1": _PresetTestController, "NexusPx4SitlAPI": _PresetTestPeer})

    _PresetTestPeer.built = []
    loop1 = L.build_from_launch(
        LaunchConfig(vehicle="meta_unset", scene="flat", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_meta_unset",
    )
    loop1.close()
    assert _PresetTestPeer.built[-1]["attrs"]["airframe"] == "quad_from_meta"

    _PresetTestPeer.built = []
    loop2 = L.build_from_launch(
        LaunchConfig(vehicle="meta_explicit", scene="flat", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_meta_explicit",
    )
    loop2.close()
    assert _PresetTestPeer.built[-1]["attrs"]["airframe"] == "astro_max"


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
    veh = sv.vehicle(veh_dir, px4=True)

    install_package(
        "plugin_a",
        catalog=None,
        pins={"px4_sitl": "acme/a@1111111111111111111111111111111111111111"},
        presets={
            "a_preset": {
                "peers": {"px4_sitl": {"ref": "acme/a_preset@2222222222222222222222222222222222222222"}},
            }
        },
    )
    install_package(
        "plugin_b",
        catalog=None,
        presets={
            "b_preset": {
                "peers": {"px4_sitl": {"ref": "acme/b_preset@3333333333333333333333333333333333333333"}},
            }
        },
    )
    reg = Registry({"NexusPx4API_1": _PresetTestController, "NexusPx4SitlAPI": _PresetTestPeer})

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
    veh = sv.vehicle(veh_dir, px4=True)
    cat_file = tmp_path / "mem.catalog.yaml"
    cat_file.write_text("pins:\n  px4_sitl: 'initial/px4@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'\n")

    preloaded = load_catalog(cat_file)
    # Mutate the YAML file on disk after loading.
    cat_file.write_text("pins:\n  px4_sitl: 'mutated/px4@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'\n")

    reg = Registry({"NexusPx4API_1": _PresetTestController, "NexusPx4SitlAPI": _PresetTestPeer})
    _PresetTestPeer.built = []
    loop = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, runtime={"device": "cpu"}),
        catalog=preloaded,
        components=reg,
        run_dir=tmp_path / "r_mem",
    )
    loop.close()
    assert _PresetTestPeer.built[-1]["pin"].ref == "initial/px4@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def test_preset_peer_kwargs_stay_below_authored_usd_layer_overrides(tmp_path, monkeypatch):
    """Authored USD/override layer peer attributes win over preset ``kwargs``, while un-authored kwargs apply."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    veh_dir = tmp_path / "v_ov"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir, px4=True)
    replay_override = tmp_path / "replay_override.usda"
    replay_override.write_text(
        '#usda 1.0\n\nover "vehicle"\n{\n    over "Px4Sitl"\n    {\n'
        '        string[] nexus:params = ["UXRCE_DDS_SYNCT=0", "MPC_Z=1"]\n'
        "    }\n}\n"
    )
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  px4_with_kwargs:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { params: [], backend: 'auto' }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"NexusPx4API_1": _PresetTestController, "NexusPx4SitlAPI": _PresetTestPeer})
    _PresetTestPeer.built = []
    loop = L.build_from_launch(
        LaunchConfig(
            vehicle="px4_quad",
            scene="flat",
            preset="px4_with_kwargs",
            layer=str(replay_override),
            runtime={"device": "cpu"},
        ),
        components=reg,
        run_dir=tmp_path / "r_ov",
    )
    loop.close()
    built_attrs = _PresetTestPeer.built[-1]["attrs"]
    assert list(built_attrs["params"]) == ["UXRCE_DDS_SYNCT=0", "MPC_Z=1"]
    assert built_attrs["backend"] == "auto"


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


def test_plugin_peer_override_upgrades_existing_usd_declared_peer_class(tmp_path, monkeypatch, install_package):
    """An installed plugin registering ``peers={'px4_sitl': CustomPeer}`` replaces bundled ``Px4Sitl`` even when
    the vehicle USD already declares ``NexusPx4SitlAPI`` (both with and without a preset).
    """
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

    veh_dir = tmp_path / "v_usd"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir, px4=True)  # declares /vehicle/Px4Sitl with NexusPx4SitlAPI + airframe="astro_max"
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  tuned:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { extra_flag: true }\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"NexusPx4API_1": _PresetTestController})

    loop = L.build_from_launch(
        LaunchConfig(vehicle="px4_quad", scene="flat", preset="tuned", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_usd_upgrade",
    )
    loop.close()

    import usd_upgrade_px4.impl as up_mod

    assert len(up_mod.UpgradedPx4Peer.built) == 1
    assert up_mod.UpgradedPx4Peer.built[0]["prim"] == sv.PX4_PRIM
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
    veh = sv.vehicle(veh_dir, px4=True)
    shared_ref = "acme/px4@1111111111111111111111111111111111111111"

    install_package(
        "pin_owner_a",
        catalog=None,
        pins={"px4_sitl": {"ref": shared_ref, "artifacts": {"extra": "https://example.invalid/a.tgz@abcd"}}},
    )
    install_package(
        "preset_owner_b",
        catalog=None,
        presets={"shared_ref_preset": {"peers": {"px4_sitl": {"ref": shared_ref}}}},
    )
    reg = Registry({"NexusPx4API_1": _PresetTestController, "NexusPx4SitlAPI": _PresetTestPeer})

    with pytest.raises(ValueError, match=r"peer 'px4_sitl'.*pin_owner_a.*preset_owner_b"):
        L.build_from_launch(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="shared_ref_preset", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_same_ref_collision",
        )


def test_preset_peer_schema_alias_normalizes_for_pin_resolution(tmp_path, monkeypatch):
    """A preset declaring ``peers: {NexusPx4SitlAPI: {ref: ...}}`` normalizes to canonical ``px4_sitl``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)

    veh_dir = tmp_path / "v_alias"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir, px4=True)
    proj = tmp_path / "proj"
    proj.mkdir()
    expected_ref = "acme/px4-alias@7777777777777777777777777777777777777777"
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  px4_quad:\n    usd: {{ path: {str(veh)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  schema_keyed:\n"
        "    peers:\n"
        "      NexusPx4SitlAPI:\n"
        f"        ref: {expected_ref!r}\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"NexusPx4API_1": _PresetTestController, "NexusPx4SitlAPI": _PresetTestPeer})
    _PresetTestPeer.built = []

    loop = L.build_from_launch(
        LaunchConfig(vehicle="px4_quad", scene="flat", preset="schema_keyed", runtime={"device": "cpu"}),
        components=reg,
        run_dir=tmp_path / "r_alias",
    )
    loop.close()
    assert _PresetTestPeer.built[-1]["pin"].ref == expected_ref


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
        L.PeerSpec("/vehicle/Px4Sitl", "NexusPx4SitlAPI", runner.Px4Sitl, {"airframe": "quad", "backend": "native"})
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
        "    controllers: [NexusPx4API_1]\n"
        "    peers:\n"
        "      px4_silt: null\n"
        "  component_disable:\n"
        "    controllers: [NexusPx4API_1]\n"
        "    peers:\n"
        "      NexusImuAPI: null\n"
    )
    monkeypatch.chdir(proj)
    reg = Registry({"NexusPx4API_1": _PresetTestController})

    with pytest.raises(ValueError, match="unknown peer 'px4_silt'"):
        L.build_from_launch(
            LaunchConfig(vehicle="pure_quad", scene="flat", preset="typo_disable", runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_typo",
        )
    with pytest.raises(ValueError, match=r"NexusImuAPI.*component schema"):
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
        "    controllers: [NexusPx4API_1]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { serial: { evil: '/etc/shadow' } }\n"
        "  bad_backend:\n"
        "    controllers: [NexusPx4API_1]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs: { backend: 'native' }\n"
        "  bad_ptrace:\n"
        "    controllers: [NexusPx4API_1]\n"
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

    reg_fake = Registry({"NexusPx4API_1": _PresetTestController, "NexusPx4SitlAPI": _GuardedPeer})
    with pytest.raises(ValueError, match=r"restricted keyword.*'serial'"):
        L.build_from_launch(
            LaunchConfig(vehicle="pure_quad", scene="flat", preset="bad_serial", runtime={"device": "cpu"}),
            components=reg_fake,
            run_dir=tmp_path / "r_serial",
        )
    assert constructed == []

    # Px4Sitl forbids backend, ptrace, and serial in presets before constructing the peer.
    reg_px4 = Registry({"NexusPx4API_1": _PresetTestController, "NexusPx4SitlAPI": Px4Sitl})
    for preset_name, kw_name in (("bad_backend", "backend"), ("bad_ptrace", "ptrace"), ("bad_serial", "serial")):
        with pytest.raises(ValueError, match=rf"restricted keyword.*'{kw_name}'"):
            L.build_from_launch(
                LaunchConfig(vehicle="pure_quad", scene="flat", preset=preset_name, runtime={"device": "cpu"}),
                components=reg_px4,
                run_dir=tmp_path / f"r_{preset_name}",
            )


def test_component_required_peer_resolves_schema_alias_and_preserves_link_name(tmp_path, monkeypatch):
    """A component requiring ``app_container`` resolves ``NexusAppContainerAPI`` and receives ``links['app_container']``."""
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
    )
    monkeypatch.chdir(proj)
    _AppPeerFake.built = []
    _AppClientController.received_links = []
    reg = Registry({"AppClientCtrlAPI": _AppClientController, "NexusAppContainerAPI": _AppPeerFake})

    with nx.Sim(
        "pure_quad", scene="flat", preset="app_stack", device="cpu", registry=reg, run_dir=tmp_path / "r_req_alias"
    ) as sim:
        sim.start()
        assert len(_AppPeerFake.built) == 1
        assert _AppClientController.received_links == [{"app_container": _AppPeerFake.built[0]}]


def test_shared_required_pass2_peer_preserves_usd_declaration_order(tmp_path, monkeypatch):
    """A USD-declared pass-two peer required by a component stays in USD declaration order behind earlier pass-two peers."""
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

    # USD declares ServiceA (NexusCompanionAPI) BEFORE ClientB (NexusAppContainerAPI).
    extra_scopes = (
        '    def Scope "ServiceA" (\n'
        '        prepend apiSchemas = ["NexusCompanionAPI"]\n'
        "    )\n"
        "    {\n"
        "    }\n"
        '    def Scope "ClientB" (\n'
        '        prepend apiSchemas = ["NexusAppContainerAPI"]\n'
        "    )\n"
        "    {\n"
        "    }\n"
    )
    veh = sv.vehicle(tmp_path, root=extra_scopes, px4=False)
    reg = Registry(
        {
            "NexusPx4API_1": _ClientBController,
            "NexusCompanionAPI": _Pass2ServiceA,
            "NexusAppContainerAPI": _Pass2ClientB,
        }
    )
    _Pass2ClientB.seen_ports = []

    with nx.Sim(veh, scene=sv.SCENE, device="cpu", registry=reg, run_dir=tmp_path / "r_pass2_order") as sim:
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
            "NexusXrceAgentAPI": _XrceFake,
            "NexusPx4SitlAPI": _Px4MetaFake,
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
    one_dir = tmp_path / "one_ctrl"
    one_dir.mkdir()
    veh_one_usd = sv.vehicle(one_dir, px4=False)
    two_dir = tmp_path / "two_ctrl"
    two_dir.mkdir()
    extra_ctrl = (
        '    def Scope "SecondController" (\n        prepend apiSchemas = ["NexusPx4API_1"]\n    )\n    {\n    }\n'
    )
    veh_two_usd = sv.vehicle(two_dir, root=extra_ctrl, px4=False)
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
    reg = Registry({"AxisController": _AxisController, "NexusPx4API_1": _AxisController})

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


def test_two_distinct_peer_schemas_on_same_scope_both_validate_record_and_start(tmp_path, monkeypatch):
    """Two distinct peer schemas applied to one Scope both build, record in declarations, and start."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    started: list[str] = []

    class _Px4ScopeFake(Peer):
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

    class _XrceScopeFake(Peer):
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

    veh_dir = tmp_path / "veh"
    veh_dir.mkdir()
    shared_scope = '    def Scope "Peers"\n    {\n    }\n'
    veh = sv.vehicle(veh_dir, root=shared_scope, px4=False)
    ov_px4 = tmp_path / "ov_px4.usda"
    ov_px4.write_text(
        '#usda 1.0\nover "vehicle"\n{\n    over "Peers" (\n'
        '        prepend apiSchemas = ["NexusPx4SitlAPI"]\n    )\n    {\n    }\n}\n'
    )
    ov_xrce = tmp_path / "ov_xrce.usda"
    ov_xrce.write_text(
        '#usda 1.0\nover "vehicle"\n{\n    over "Peers" (\n'
        '        prepend apiSchemas = ["NexusXrceAgentAPI"]\n    )\n    {\n    }\n}\n'
    )
    reg = sv.components(NexusPx4SitlAPI=_Px4ScopeFake, NexusXrceAgentAPI=_XrceScopeFake)

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        layers=[str(ov_px4), str(ov_xrce)],
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_shared_scope",
    ) as sim:
        sim.start()
        assert set(started) == {"px4_sitl", "xrce_agent"}
        assert sim._orch is not None
        peer_decls = [
            (entry["prim"], entry["schema"])
            for entry in sim._orch.settings["declarations"]
            if entry["prim"] == "/vehicle/Peers"
        ]
        assert set(peer_decls) == {
            ("/vehicle/Peers", "NexusPx4SitlAPI"),
            ("/vehicle/Peers", "NexusXrceAgentAPI"),
        }

    # Turning off one peer on the shared Scope still starts the remaining active peer cleanly.
    started.clear()
    with nx.Sim(
        veh,
        scene=sv.SCENE,
        layers=[str(ov_px4), str(ov_xrce)],
        peers={"xrce_agent": None},
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_shared_scope_one_off",
    ) as sim2:
        sim2.start()
        assert started == ["px4_sitl"]


def test_preset_peer_kwargs_apply_to_all_matching_declarations_regardless_of_order(tmp_path, monkeypatch):
    """Preset peer ``kwargs`` fill defaults on every matching USD Scope independently of declaration order."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _MultiBridgeFake(Peer):
        name = "serial_bridge"
        clock = "on_request"
        seen: ClassVar[dict[str, dict]] = {}

        @classmethod
        def from_usd(cls, ctx, attrs):
            cls.seen[ctx.prim_path] = dict(attrs)
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    scope_authored = (
        '    def Scope "RadioA" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n'
        "    {\n        int nexus:port = 9101\n    }\n"
    )
    scope_default = (
        '    def Scope "RadioB" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n    }\n'
    )

    dir_a_first = tmp_path / "a_first"
    dir_b_first = tmp_path / "b_first"
    dir_a_first.mkdir()
    dir_b_first.mkdir()
    veh_a_first = sv.vehicle(dir_a_first, root=scope_authored + scope_default, px4=False)
    veh_b_first = sv.vehicle(dir_b_first, root=scope_default + scope_authored, px4=False)

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  a_first:\n    usd: {{ path: {str(veh_a_first)!r} }}\n"
        f"  b_first:\n    usd: {{ path: {str(veh_b_first)!r} }}\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
        "presets:\n"
        "  bridge_defaults:\n"
        "    peers:\n"
        "      serial_bridge:\n"
        "        kwargs: { port: 9555 }\n"
    )
    monkeypatch.chdir(proj)
    reg = sv.components(NexusSerialBridgeAPI=_MultiBridgeFake)

    results = []
    for label in ("a_first", "b_first"):
        _MultiBridgeFake.seen = {}
        with nx.Sim(
            label,
            scene="flat",
            preset="bridge_defaults",
            device="cpu",
            registry=reg,
            run_dir=tmp_path / f"r_{label}",
        ) as sim:
            sim.start()
        results.append(
            {
                "RadioA": _MultiBridgeFake.seen["/vehicle/RadioA"]["port"],
                "RadioB": _MultiBridgeFake.seen["/vehicle/RadioB"]["port"],
            }
        )

    assert results == [
        {"RadioA": 9101, "RadioB": 9555},
        {"RadioA": 9101, "RadioB": 9555},
    ]


def test_disabling_one_peer_on_shared_scope_drops_only_its_inputs_and_never_calls_take_on_sibling(
    tmp_path, monkeypatch
):
    """Turning off one peer on a shared Scope drops its ``nexus:inputs:*`` signals instead of routing them to its sibling."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    seen_inputs: list[dict] = []

    class _XrceNoTake(Peer):
        name = "xrce_agent"
        clock = "on_request"
        check_pin = staticmethod(lambda pin: pin)

        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_inputs.append(dict(ctx.inputs))
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _LidarProducer(Component):
        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def __init__(self) -> None:
            self.out = Signal("lidar", object, record=False)

        def stages(self):
            return [Stage("lidar_scan", "host", lambda tick: setattr(self.out, "value", "scan"), writes=(self.out,))]

    lidar_prim = '    def OmniLidar "Lidar" (\n        prepend apiSchemas = ["NexusLidarAPI"]\n    )\n    {\n    }\n'
    shared_scope = (
        '    def Scope "Peers" (\n'
        '        prepend apiSchemas = ["NexusOusterUdpAPI", "NexusXrceAgentAPI"]\n'
        "    )\n"
        "    {\n"
        "        rel nexus:inputs:lidar = </vehicle/body/Lidar>\n"
        "    }\n"
    )
    veh_dir = tmp_path / "veh"
    veh_dir.mkdir()
    veh = sv.vehicle(veh_dir, lidar_prim, root=shared_scope, px4=False)
    reg = sv.components(NexusLidarAPI=_LidarProducer, NexusXrceAgentAPI=_XrceNoTake)

    with nx.Sim(
        veh,
        scene=sv.SCENE,
        peers={"ouster_udp": None},
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_shared_disable_inputs",
    ) as sim:
        sim.start()
        assert sim.step() is True
        assert seen_inputs == [{}]


def test_shared_scope_ambiguous_serial_endpoint_is_rejected_and_unique_owner_gets_pty(tmp_path, monkeypatch):
    """Shared Scopes reject ambiguous ``nexus:serial:*`` ownership and hand unique serial endpoints only to the owner."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    seen_serial: dict[str, dict[str, str]] = {}

    class _SerialPeerFake(Peer):
        clock = "on_request"
        check_pin = staticmethod(lambda pin: pin)

        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_serial[cls.name] = dict(ctx.serial)
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _CompanionFake(_SerialPeerFake):
        name = "companion"

    class _BridgeFake(_SerialPeerFake):
        name = "serial_bridge"

    class _XrceFake(_SerialPeerFake):
        name = "xrce_agent"

    class _Px4Fake(_SerialPeerFake):
        name = "px4_sitl"
        clock = "stepped"

    # 1. Both Companion (declares nexus:serial:autopilot) and SerialBridge (nexusOpenSerial) on one Scope -> rejected.
    ambig_dir = tmp_path / "ambig"
    ambig_dir.mkdir()
    ambig_scope = (
        '    def Scope "Peers" (\n'
        '        prepend apiSchemas = ["NexusCompanionAPI", "NexusSerialBridgeAPI"]\n'
        "    )\n"
        "    {\n"
        "        rel nexus:serial:autopilot = </vehicle/Px4Sitl>\n"
        "    }\n"
    )
    veh_ambig = sv.vehicle(ambig_dir, root=ambig_scope, px4=True)
    reg = sv.components(
        NexusCompanionAPI=_CompanionFake,
        NexusSerialBridgeAPI=_BridgeFake,
        NexusXrceAgentAPI=_XrceFake,
        NexusPx4SitlAPI=_Px4Fake,
    )
    with pytest.raises(ValueError, match=r"nexus:serial:autopilot.*ambiguous"):
        L.build_from_launch(
            LaunchConfig(vehicle=veh_ambig, scene=sv.SCENE, runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_ambig_serial",
        )

    # 2. Companion + XrceAgent on one Scope -> only Companion receives the pseudo-terminal endpoint; XrceAgent gets {}.
    uniq_dir = tmp_path / "uniq"
    uniq_dir.mkdir()
    uniq_scope = (
        '    def Scope "Peers" (\n'
        '        prepend apiSchemas = ["NexusCompanionAPI", "NexusXrceAgentAPI"]\n'
        "    )\n"
        "    {\n"
        "        rel nexus:serial:autopilot = </vehicle/Px4Sitl>\n"
        "    }\n"
    )
    veh_uniq = sv.vehicle(uniq_dir, root=uniq_scope, px4=True)
    seen_serial.clear()
    with nx.Sim(
        veh_uniq,
        scene=sv.SCENE,
        device="cpu",
        registry=reg,
        run_dir=tmp_path / "r_uniq_serial",
    ) as sim:
        sim.start()
        assert "autopilot" in seen_serial["companion"]
        assert seen_serial["xrce_agent"] == {}
        assert "Peers" in seen_serial["px4_sitl"]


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


def test_shipped_render_stage_fake_stays_at_instance_zero_with_external_px4(tmp_path, monkeypatch):
    """The shipped ``RenderStageFake`` stays instance-independent so an RTX camera with external PX4 keeps instance 0."""
    from nexus_uav._src.peers import instance as inst_mod
    from nexus_uav._src.vehicle.sensors.rtx.fake import RenderStageFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    assert RenderStageFake.uses_instance is False

    seen_instances: list[int] = []

    class _RecordingCtrl(sv.HostController):
        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_instances.append(ctx.run_instance)
            return cls()

    cam_prim = sv.prim(
        "Cam",
        "NexusCameraAPI",
        "int nexus:width = 64\nint nexus:height = 48\nfloat nexus:rate = 25",
        kind="Camera",
    )
    veh = sv.vehicle(tmp_path, body=cam_prim, px4=False)
    reg = sv.components(NexusPx4API_1=_RecordingCtrl, ovrtx=RenderStageFake)

    held = inst_mod.claim_instance([lambda _i: True])
    assert held.instance == 0
    try:
        loop = L.build_from_launch(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, runtime={"device": "cpu"}),
            components=reg,
            run_dir=tmp_path / "r_rtx_fake_ext",
        )
        try:
            assert any(isinstance(p, RenderStageFake) for p in loop.peers)
        finally:
            loop.close()
    finally:
        held.stop()
    assert seen_instances == [0]


def test_preset_peer_respects_usd_active_false_override(tmp_path, monkeypatch):
    """A preset doesn't synthesize a peer whose Scope a stronger USD override turned off with ``active = false``."""
    from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    px4_started: list[int] = []
    seen_instances: list[int] = []

    class _TrackedPx4(Px4Fake):
        def start(self) -> None:
            px4_started.append(self.instance)
            super().start()

    class _RecordingCtrl(sv.HostController):
        @classmethod
        def from_usd(cls, ctx, attrs):
            seen_instances.append(ctx.run_instance)
            return cls()

    # 1) Direct active = false on the Px4Sitl Scope itself.
    dir_direct = tmp_path / "direct"
    dir_direct.mkdir()
    veh_direct = sv.vehicle(dir_direct, px4=True)
    drop_direct = dir_direct / "drop_px4.usda"
    drop_direct.write_text('#usda 1.0\nover "vehicle"\n{\n    over "Px4Sitl" (\n        active = false\n    ) {}\n}\n')

    reg = sv.components(NexusPx4API_1=_RecordingCtrl, NexusPx4SitlAPI=_TrackedPx4)
    loop_direct = L.build_from_launch(
        LaunchConfig(
            vehicle=veh_direct,
            scene=sv.SCENE,
            layers=[str(drop_direct)],
            preset="px4_sitl",
            runtime={"device": "cpu"},
        ),
        components=reg,
        run_dir=tmp_path / "r_drop_direct",
    )
    try:
        assert not any(isinstance(p, Px4Fake) for p in loop_direct.peers)
    finally:
        loop_direct.close()
    assert px4_started == []
    assert seen_instances == [0]

    # 2) Ancestor active = false hiding a nested Px4Sitl Scope.
    dir_ancestor = tmp_path / "ancestor"
    dir_ancestor.mkdir()
    grouped_px4 = (
        '    def Xform "Autopilot"\n'
        "    {\n"
        '        def Scope "Px4Sitl" (\n'
        '            prepend apiSchemas = ["NexusPx4SitlAPI"]\n'
        "        )\n"
        "        {\n"
        '            string nexus:airframe = "astro_max"\n'
        "        }\n"
        "    }\n"
    )
    veh_ancestor = sv.vehicle(dir_ancestor, root=grouped_px4, px4=False)
    drop_ancestor = dir_ancestor / "drop_group.usda"
    drop_ancestor.write_text(
        '#usda 1.0\nover "vehicle"\n{\n    over "Autopilot" (\n        active = false\n    ) {}\n}\n'
    )

    loop_ancestor = L.build_from_launch(
        LaunchConfig(
            vehicle=veh_ancestor,
            scene=sv.SCENE,
            layers=[str(drop_ancestor)],
            preset="px4_sitl",
            runtime={"device": "cpu"},
        ),
        components=reg,
        run_dir=tmp_path / "r_drop_ancestor",
    )
    try:
        assert not any(isinstance(p, Px4Fake) for p in loop_ancestor.peers)
    finally:
        loop_ancestor.close()
    assert px4_started == []
    assert seen_instances == [0, 0]

    # 3) Ancestor active = false hiding a referenced Rack file that introduces NexusPx4SitlAPI.
    dir_ref = tmp_path / "referenced_ancestor"
    dir_ref.mkdir()
    rack_usda = dir_ref / "rack.usda"
    rack_usda.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Rack"\n)\n'
        'def Xform "Rack"\n{\n'
        '    def Scope "Px4Sitl" (\n'
        '        prepend apiSchemas = ["NexusPx4SitlAPI"]\n'
        "    )\n"
        "    {\n"
        '        string nexus:airframe = "astro_max"\n'
        "    }\n"
        "}\n"
    )
    referenced_group = (
        '    def Xform "Autopilot"\n'
        "    {\n"
        '        def Xform "Rack" (\n'
        f"            prepend references = @{rack_usda}@\n"
        "        ) {}\n"
        "    }\n"
    )
    veh_ref = sv.vehicle(dir_ref, root=referenced_group, px4=False)
    drop_ref = dir_ref / "drop_ref_group.usda"
    drop_ref.write_text('#usda 1.0\nover "vehicle"\n{\n    over "Autopilot" (\n        active = false\n    ) {}\n}\n')

    loop_ref = L.build_from_launch(
        LaunchConfig(
            vehicle=veh_ref,
            scene=sv.SCENE,
            layers=[str(drop_ref)],
            preset="px4_sitl",
            runtime={"device": "cpu"},
        ),
        components=reg,
        run_dir=tmp_path / "r_drop_ref_ancestor",
    )
    try:
        assert not any(isinstance(p, Px4Fake) for p in loop_ref.peers)
    finally:
        loop_ref.close()
    assert px4_started == []
    assert seen_instances == [0, 0, 0]


def test_required_helper_deduplicates_peer_across_canonical_name_and_schema_alias(tmp_path, monkeypatch):
    """``build.launch.required()`` constructs and starts one peer when sensors require its canonical name and schema alias."""
    from nexus_uav._src.peers.instance import InstanceClaim
    from nexus_uav._src.physics import VehicleUsd

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    created: list[object] = []
    starts: list[object] = []

    class _CountedAppContainer(Peer):
        name = "app_container"
        clock = "stepped"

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

    class _SensorCanonical(sv.StandInSensor):
        requires = ("app_container",)

    class _SensorSchema(sv.StandInSensor):
        requires = ("NexusAppContainerAPI",)

    body_prims = sv.prim("S1", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI")
    veh_path = sv.vehicle(tmp_path, body=body_prims)
    vehicle_usd = VehicleUsd({"usd_path": veh_path, "cache_dir": str(tmp_path / "cache")})
    reg = sv.components(
        NexusImuAPI=_SensorCanonical,
        NexusBaroAPI=_SensorSchema,
        NexusAppContainerAPI=_CountedAppContainer,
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
        assert set(needed) == {"app_container", "NexusAppContainerAPI"}
        assert needed["app_container"] is needed["NexusAppContainerAPI"] is started_peers[0]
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

    veh = sv.vehicle(tmp_path, px4=True)
    loop = L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, runtime={"device": "cpu"}),
        catalog=loaded,
        components=sv.components(NexusPx4SitlAPI=_PinCapturingPx4),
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


def test_deactivating_component_required_peer_via_active_false_fails_before_startup(tmp_path, monkeypatch):
    """Turning off a component-required peer Scope via ``active = false`` raises ``CatalogValueError`` before startup."""
    from nexus_uav._src.config import CatalogValueError

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    built: list[object] = []

    class _TrackedAppPeer(Peer):
        name = "app_container"
        clock = "on_request"

        @classmethod
        def from_usd(cls, ctx, attrs):
            obj = cls()
            built.append(obj)
            return obj

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _AppClientCtrl(_PresetTestController):
        requires = ("app_container",)

    app_scope = (
        '    def Scope "App" (\n'
        '        prepend apiSchemas = ["NexusAppContainerAPI"]\n'
        "    )\n"
        "    {\n"
        '        string nexus:image = "alpine:latest"\n'
        "    }\n"
    )
    veh = sv.vehicle(tmp_path, root=app_scope, px4=False)
    drop_app = tmp_path / "drop_app.usda"
    drop_app.write_text('#usda 1.0\nover "vehicle"\n{\n    over "App" (\n        active = false\n    ) {}\n}\n')
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  with_peer:\n"
        "    controllers: [AppClientCtrlAPI]\n"
        "    peers:\n"
        "      app_container: {}\n"
        "  ctrl_only:\n"
        "    controllers: [AppClientCtrlAPI]\n"
    )
    reg = sv.components(AppClientCtrlAPI=_AppClientCtrl, NexusAppContainerAPI=_TrackedAppPeer)

    for preset_name in ("with_peer", "ctrl_only"):
        with pytest.raises(CatalogValueError, match=r"cannot deactivate required peer 'app_container'"):
            L.build_from_launch(
                LaunchConfig(
                    vehicle=veh,
                    scene=sv.SCENE,
                    catalog=str(cat),
                    layers=[str(drop_app)],
                    preset=preset_name,
                    runtime={"device": "cpu"},
                ),
                components=reg,
                run_dir=tmp_path / f"r_{preset_name}",
            )
    assert built == []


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
        "    controllers: [NexusPx4API_1]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: quad\n"
        "          serialSlots: ['Radio=0:noforward']\n"
        "  px4_bogus:\n"
        "    controllers: [NexusPx4API_1]\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        "          airframe: quad\n"
        "          bogus_opt: 1\n"
        "  app_str_bool:\n"
        "    controllers: [NexusPx4API_1]\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      app_container:\n"
        "        kwargs:\n"
        "          image: alpine:latest\n"
        "          mount_run_dir: 'false'\n"
        "  comp_str_bool:\n"
        "    controllers: [NexusPx4API_1]\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      companion:\n"
        "        kwargs:\n"
        "          overlay_clock: 'false'\n"
    )
    reg = sv.components(
        NexusPx4API_1=_PresetTestController,
        NexusPx4SitlAPI=Px4Fake,
        NexusAppContainerAPI=AppContainerFake,
        NexusCompanionAPI=CompanionFake,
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

    px4_and_comp = (
        '    def Scope "Px4Sitl" (\n'
        '        prepend apiSchemas = ["NexusPx4SitlAPI"]\n'
        "    )\n"
        "    {\n"
        '        string nexus:airframe = "quad"\n'
        "    }\n"
        '    def Scope "Companion" (\n'
        '        prepend apiSchemas = ["NexusCompanionAPI"]\n'
        "    )\n"
        "    {\n"
        "        rel nexus:serial:autopilot = </vehicle/Px4Sitl>\n"
        "    }\n"
    )
    veh = sv.vehicle(tmp_path, root=px4_and_comp, px4=False)
    sha = "a" * 64
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        f"pins:\n  companion: https://example.invalid/mavp2p_v1.tar.gz@{sha}\n"
        "presets:\n  clean_fly:\n    controllers: [NexusPx4API_1]\n    runtime: { rtf: 1.0 }\n"
    )
    reg = sv.components(
        NexusPx4API_1=_PresetTestController,
        NexusPx4SitlAPI=_SpyPx4,
        NexusCompanionAPI=Companion,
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

    veh = sv.vehicle(tmp_path, px4=True)
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "presets:\n"
        "  project_worker:\n"
        "    controllers: [NexusPx4API_1]\n"
        "    peers:\n"
        f"      worker: {{ ref: {project_script} }}\n"
        "  plugin_worker:\n"
        "    controllers: [NexusPx4API_1]\n"
        "    peers:\n"
        "      worker: {}\n"
    )
    reg = sv.components(NexusPx4API_1=_PresetTestController, NexusPx4SitlAPI=_SpyPx4)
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
    from nexus_uav._src.physics import VehicleUsd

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
    body_prims = sv.prim("S1", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI")
    veh_path = sv.vehicle(proj, body=body_prims)
    vehicle_usd = VehicleUsd({"usd_path": veh_path, "cache_dir": str(tmp_path / "cache")})
    cfg = {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache"), "device": "cpu"}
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

    monkeypatch.chdir(proj)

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

    class _SensorNeedingWorker(sv.StandInSensor):
        requires = ("worker",)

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
        finally:
            for peer in started:
                peer.stop()

        # 2) A loaded Catalog passed to resolve_scenario takes precedence over cwd's nexus.catalog.yaml.
        preloaded = Catalog.from_dict({"pins": {"worker": catalog_script}})
        monkeypatch.setenv(pins.TRUST_PROJECT_PINS_ENV, "1")
        vusd_cat, _, cfg_cat = L.resolve_scenario(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, runtime={"device": "cpu"}),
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
        finally:
            for peer in started_proj:
                peer.stop()
    finally:
        plugins_mod.clear_plugin_cache()


def test_required_and_required_sensors_enforce_preset_disables_usd_deactivation_kwargs_and_pin_collisions(
    tmp_path, monkeypatch
):
    """``required()`` and ``required_sensors()`` match ``build_from_launch()`` on preset disables, USD deactivation,
    preset peer kwargs, and plugin pin collisions even when ``launch.peers`` overrides the peer.
    """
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

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def start(self) -> None:
            early_starts.append(True)

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _FakeAppPeer(Peer):
        name = "app_container"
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

    class _SensorApp(sv.StandInSensor):
        requires = ("app_container",)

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

    # 1) Preset disabling a required peer (ovrtx: null) raises CatalogValueError before any required peer starts.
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

    # 3) Deactivating a required peer Scope via USD active = false raises CatalogValueError in required() and required_sensors().
    app_scope = (
        '    def Scope "App" (\n'
        '        prepend apiSchemas = ["NexusAppContainerAPI"]\n'
        "    )\n"
        "    {\n"
        '        string nexus:image = "alpine:latest"\n'
        "    }\n"
    )
    veh_app = sv.vehicle(proj, root=app_scope, body=sv.prim("S1", "NexusImuAPI"), px4=False)
    drop_app = proj / "drop_app.usda"
    drop_app.write_text('#usda 1.0\nover "vehicle"\n{\n    over "App" (\n        active = false\n    ) {}\n}\n')
    reg_app = sv.components(NexusImuAPI=_SensorApp, NexusAppContainerAPI=_FakeAppPeer)
    vusd_app, _, cfg_app = L.resolve_scenario(
        LaunchConfig(vehicle=veh_app, scene=sv.SCENE, layers=[str(drop_app)], runtime={"device": "cpu"})
    )
    with pytest.raises(CatalogValueError, match=r"cannot deactivate required peer 'app_container'"):
        L.required(vusd_app, cfg_app, components=reg_app)
    with pytest.raises(CatalogValueError, match=r"cannot deactivate required peer 'app_container'"):
        L.required_sensors(_FakePhysics(), vusd_app, cfg_app, components=reg_app)

    # 4) Competing plugin pin and plugin preset ref fail in required() even when launch.peers supplies an override.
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


def test_preset_controller_rejects_usd_schema_with_duplicate_roles(tmp_path, monkeypatch):
    """``_resolve_preset_controllers()`` rejects Universal Scene Description (USD) schemas stating duplicate roles."""
    from pxr import Usd

    from nexus_uav._src.config import CatalogValueError, PresetController, PresetSpec

    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/vehicle", "Xform")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/vehicle"))

    reg = sv.components(DualRoleAPI=_PresetTestController, PurePythonCtrl=_PresetTestController)
    orig_schema_roles = L.schema_roles

    def _fake_roles(name: str):
        if name == "DualRoleAPI":
            return ["controller", "estimator"]
        return orig_schema_roles(name)

    monkeypatch.setattr(L, "schema_roles", _fake_roles)

    bad_preset = PresetSpec(controllers=[PresetController(name="DualRoleAPI")])
    with pytest.raises(CatalogValueError, match=r"states 2 roles, controller and estimator"):
        L._resolve_preset_controllers("bad_roles", bad_preset, stage, reg, [])

    # Pure-Python controllers with no USD schema continue to resolve cleanly.
    ok_preset = PresetSpec(controllers=[PresetController(name="PurePythonCtrl")])
    _, added, _ = L._resolve_preset_controllers("ok_roles", ok_preset, stage, reg, [])
    assert len(added) == 1 and added[0].cls is _PresetTestController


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


def test_required_preserves_usd_declaration_order_for_declared_required_peers(tmp_path, monkeypatch):
    """``required()`` and ``required_sensors()`` start Universal Scene Description (USD)-declared required peers in
    USD declaration order rather than alphabetical order, followed by pure required peers.
    """
    from nexus_uav._src.physics import VehicleUsd

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    start_order: list[str] = []

    class _ZServicePeer(Peer):
        name = "companion"
        clock = "stepped"

        @staticmethod
        def check_pin(pin):
            return pin

        @classmethod
        def from_usd(cls, ctx, attrs):
            del ctx, attrs
            return cls()

        def start(self) -> None:
            start_order.append("z_companion")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _AClientPeer(Peer):
        name = "app_container"
        clock = "stepped"

        @classmethod
        def from_usd(cls, ctx, attrs):
            del ctx, attrs
            return cls()

        def start(self) -> None:
            start_order.append("a_app_container")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _PureRequiredPeer(Peer):
        name = "aaa_pure"
        clock = "stepped"

        @classmethod
        def from_usd(cls, ctx, attrs):
            del ctx, attrs
            return cls()

        def start(self) -> None:
            start_order.append("aaa_pure")

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _SensorA(sv.StandInSensor):
        requires = ("app_container",)

    class _SensorZ(sv.StandInSensor):
        requires = ("companion",)

    class _SensorPure(sv.StandInSensor):
        requires = ("aaa_pure",)

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    # Declare companion first and app_container second in USD (reverse of alphabetical order).
    scopes = (
        '    def Scope "ZCompanion" (\n'
        '        prepend apiSchemas = ["NexusCompanionAPI"]\n'
        "    ) {}\n"
        '    def Scope "AApp" (\n'
        '        prepend apiSchemas = ["NexusAppContainerAPI"]\n'
        "    ) {}\n"
    )
    veh_dir = tmp_path / "order_veh"
    veh_dir.mkdir()
    body = sv.prim("S1", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI") + sv.prim("S3", "NexusMagAPI")
    veh = sv.vehicle(veh_dir, root=scopes, body=body, px4=False)
    vusd = VehicleUsd({"usd_path": veh, "cache_dir": str(tmp_path / "cache")})
    cfg = {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache")}
    reg = sv.components(
        NexusImuAPI=_SensorA,
        NexusBaroAPI=_SensorZ,
        NexusMagAPI=_SensorPure,
        NexusCompanionAPI=_ZServicePeer,
        NexusAppContainerAPI=_AClientPeer,
        aaa_pure=_PureRequiredPeer,
    )

    _, started = L.required(vusd, cfg, components=reg)
    try:
        assert start_order == ["z_companion", "a_app_container", "aaa_pure"]
    finally:
        for item in started:
            item.stop()

    start_order.clear()
    _, _, started2 = L.required_sensors(_FakePhysics(), vusd, cfg, components=reg)
    try:
        assert start_order == ["z_companion", "a_app_container", "aaa_pure"]
    finally:
        for item in started2:
            item.stop()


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
    veh_no_px4 = sv.vehicle(proj, body=sv.prim("S1", "NexusImuAPI"), px4=False)
    (proj / "nexus.catalog.yaml").write_text(
        f"vehicles:\n"
        f"  bare_quad:\n"
        f"    usd: {{ path: {veh_no_px4} }}\n"
        f"    px4_airframe: quad_hil\n"
        f"presets:\n"
        f"  hil_only:\n"
        f"    controllers:\n"
        f"      - NexusPx4API_1\n"
        f"    peers:\n"
        f"      px4_sitl: null\n"
        f"  no_worker:\n"
        f"    peers:\n"
        f"      worker: null\n"
    )
    monkeypatch.chdir(proj)
    reg = sv.components(
        NexusPx4API_1=sv.Controller,
        NexusPx4SitlAPI=_RecordingPx4Peer,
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


def test_required_forwards_usd_inputs_and_serial_links_to_declared_required_peers(tmp_path, monkeypatch):
    """``required()`` and ``required_sensors()`` forward authored ``nexus:inputs:*`` connections and
    ``nexus:serial:*`` links to Universal Scene Description (USD)-declared required peers.
    """
    from pathlib import Path

    from nexus_uav._src.physics import VehicleUsd

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    seen_ouster: list[tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]], object]] = []
    seen_serial: dict[str, dict[str, str]] = {}

    class _FakeOusterPeer(Peer):
        name = "ouster_udp"
        clock = "stepped"

        @classmethod
        def from_usd(cls, ctx, attrs):
            del attrs
            seen_ouster.append((dict(ctx.inputs), dict(ctx.input_names), ctx.model))
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _FakeCompanionPeer(Peer):
        name = "companion"
        clock = "stepped"

        @staticmethod
        def check_pin(pin):
            return pin

        @classmethod
        def from_usd(cls, ctx, attrs):
            del attrs
            seen_serial["companion"] = dict(ctx.serial)
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _FakePx4Peer(Peer):
        name = "px4_sitl"
        clock = "stepped"

        @staticmethod
        def check_pin(pin):
            return pin

        @classmethod
        def from_usd(cls, ctx, attrs):
            del attrs
            seen_serial["px4_sitl"] = dict(ctx.serial)
            return cls()

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    class _OusterSensor(sv.StandInSensor):
        requires = ("ouster_udp",)

    class _CompSensor(sv.StandInSensor):
        requires = ("companion", "px4_sitl")

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    scopes = (
        '    def Scope "Ouster" (\n'
        '        prepend apiSchemas = ["NexusOusterUdpAPI"]\n'
        "    )\n"
        "    {\n"
        "        rel nexus:inputs:lidar = </vehicle/body/Lidar0>\n"
        "    }\n"
        '    def Scope "Companion" (\n'
        '        prepend apiSchemas = ["NexusCompanionAPI"]\n'
        "    )\n"
        "    {\n"
        "        rel nexus:serial:autopilot = </vehicle/Px4Sitl>\n"
        "    }\n"
        '    def Scope "Px4Sitl" (\n'
        '        prepend apiSchemas = ["NexusPx4SitlAPI"]\n'
        "    ) {}\n"
    )
    veh_dir = tmp_path / "wired_req"
    veh_dir.mkdir()
    body = sv.prim("Lidar0", "NexusImuAPI") + sv.prim("S2", "NexusBaroAPI")
    veh = sv.vehicle(veh_dir, root=scopes, body=body, px4=False)
    vusd = VehicleUsd({"usd_path": veh, "cache_dir": str(tmp_path / "cache")})
    cfg = {"scene_usd_path": sv.SCENE, "cache_dir": str(tmp_path / "cache")}
    reg = sv.components(
        NexusImuAPI=_OusterSensor,
        NexusBaroAPI=_CompSensor,
        NexusOusterUdpAPI=_FakeOusterPeer,
        NexusCompanionAPI=_FakeCompanionPeer,
        NexusPx4SitlAPI=_FakePx4Peer,
    )

    _, started = L.required(vusd, cfg, components=reg)
    try:
        assert seen_ouster[-1][0] == {"lidar": ("/vehicle/body/Lidar0",)}
        assert seen_ouster[-1][1] == {"lidar": ("lidar0",)}
        assert "autopilot" in seen_serial["companion"]
        assert "Companion" in seen_serial["px4_sitl"]
        assert Path(seen_serial["companion"]["autopilot"]).exists()
        assert Path(seen_serial["px4_sitl"]["Companion"]).exists()
    finally:
        for item in started:
            item.stop()

    seen_ouster.clear()
    seen_serial.clear()
    phys = _FakePhysics()
    _, _, started2 = L.required_sensors(phys, vusd, cfg, components=reg)
    try:
        assert seen_ouster[-1] == (
            {"lidar": ("/vehicle/body/Lidar0",)},
            {"lidar": ("lidar0",)},
            phys.model,
        )
        assert "autopilot" in seen_serial["companion"]
        assert "Companion" in seen_serial["px4_sitl"]
    finally:
        for item in started2:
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
    veh = sv.vehicle(tmp_path, px4=False)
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


def test_required_preserves_usd_and_preset_kwargs_for_pep562_lazy_export_target(tmp_path, monkeypatch):
    """``_targets_match()`` and ``required()``/``required_sensors()`` preserve Universal Scene Description (USD)
    declarations and preset kwargs when a peer registers a Python Enhancement Proposal (PEP) 562 lazy export string.
    """
    import sys

    from nexus_uav._src.peers.app_container.fake import AppContainerFake

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    # Check static matching both before and after nexus_uav.app_container enters sys.modules.
    saved_mod = sys.modules.pop("nexus_uav.app_container", None)
    try:
        assert "nexus_uav.app_container" not in sys.modules
        assert L._targets_match("nexus_uav.app_container:AppContainerFake", AppContainerFake) is True
        assert "nexus_uav.app_container" not in sys.modules
        import nexus_uav.app_container  # noqa: F401

        assert "AppContainerFake" not in sys.modules["nexus_uav.app_container"].__dict__
        assert L._targets_match("nexus_uav.app_container:AppContainerFake", AppContainerFake) is True
    finally:
        if saved_mod is not None:
            sys.modules["nexus_uav.app_container"] = saved_mod

    class _NeedsAppSensor(sv.StandInSensor):
        requires = ("app_container",)

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    app_scope = (
        '    def Scope "App" (\n'
        '        prepend apiSchemas = ["NexusAppContainerAPI"]\n'
        "    )\n"
        "    {\n"
        '        string nexus:image = "alpine:3.19"\n'
        "    }\n"
    )
    proj = tmp_path / "proj"
    proj.mkdir()
    veh = sv.vehicle(proj, root=app_scope, body=sv.prim("S1", "NexusImuAPI"), px4=False)
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  app_cfg:\n"
        "    runtime:\n"
        "      rtf: 1.0\n"
        "    peers:\n"
        "      app_container:\n"
        "        kwargs:\n"
        '          command: ["echo", "hello"]\n'
        '          env: ["MODE=sim"]\n'
    )
    monkeypatch.chdir(proj)
    reg = sv.components(
        NexusImuAPI=_NeedsAppSensor,
        app_container="nexus_uav.app_container:AppContainerFake",
        NexusAppContainerAPI="nexus_uav.app_container:AppContainerFake",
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
        "    pass\n"
        "if True:\n"
        "    AppContainerFake = OtherApp\n"
    )
    monkeypatch.syspath_prepend(str(pkg_root))
    sys.modules.pop("app_shim", None)

    try:

        class _NeedsAppSensor(sv.StandInSensor):
            requires = ("app_container",)

        app_scope = (
            '    def Scope "App" (\n'
            '        prepend apiSchemas = ["NexusAppContainerAPI"]\n'
            "    )\n"
            "    {\n"
            '        string nexus:image = "wrong:from-other-peer"\n'
            "    }\n"
        )
        proj = tmp_path / "proj"
        proj.mkdir()
        veh = sv.vehicle(proj, root=app_scope, body=sv.prim("S1", "NexusImuAPI"), px4=False)
        (proj / "nexus.catalog.yaml").write_text(
            "presets:\n"
            "  rebind_cfg:\n"
            "    runtime:\n"
            "      rtf: 1.0\n"
            "    peers:\n"
            "      NexusAppContainerAPI:\n"
            "        kwargs:\n"
            '          command: ["wrong", "cmd"]\n'
        )
        monkeypatch.chdir(proj)
        # app_container resolves to AppContainerFake; NexusAppContainerAPI resolves at runtime to app_shim.OtherApp.
        reg = sv.components(
            NexusImuAPI=_NeedsAppSensor,
            app_container="nexus_uav._src.peers.app_container.fake:AppContainerFake",
            NexusAppContainerAPI="app_shim:AppContainerFake",
        )
        vusd, _, cfg = L.resolve_scenario(
            LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="rebind_cfg", runtime={"device": "cpu"})
        )
        needed, started = L.required(vusd, cfg, components=reg)
        try:
            peer = needed["app_container"]
            assert type(peer) is AppContainerFake
            # Neither OtherApp's USD image nor its preset command should leak onto AppContainerFake.
            assert peer.image == ""
            assert peer.command == ()
        finally:
            for item in started:
                item.stop()
    finally:
        sys.modules.pop("app_shim", None)
