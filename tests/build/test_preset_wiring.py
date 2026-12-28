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
