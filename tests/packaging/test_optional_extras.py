"""Base ``nexus-uav`` stays free of optional extras, and missing extras fail with install guidance."""

from __future__ import annotations

import importlib
import sys
import tomllib
from pathlib import Path

import pytest

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
_OPTIONAL_DISTS = frozenset(
    {
        "pymavlink",
        "pyulog",
        "docker",
        "rerun-sdk",
        "ulog-rrd",
        "boto3",
        "ovnewton",
        "ovrtx",
        "ovstage",
        "torch",
        "warp-optix",
    }
)


def _dist_name(spec: str) -> str:
    for sep in ("[", "<", ">", "=", "!", "~", ";", " "):
        spec = spec.split(sep, 1)[0]
    return spec.strip().lower()


def test_base_dependencies_omit_px4_rerun_s3_rtx_and_policy_extras():
    """Base ``dependencies`` names none of the optional extra distributions, and extras list them cleanly."""
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    base = {_dist_name(dep) for dep in project["dependencies"]}
    extras = {
        name: {_dist_name(dep) for dep in deps} for name, deps in project.get("optional-dependencies", {}).items()
    }

    assert sorted(base & _OPTIONAL_DISTS) == []
    assert {"pymavlink", "docker"}.issubset(extras["px4"])
    assert {"pymavlink"}.issubset(extras["companion"])
    assert {"rerun-sdk", "ulog-rrd"}.issubset(extras["rerun"])
    assert {"pyulog", "scipy"}.issubset(extras["sim2real"])
    assert any(dep.lower() == "newton[optix]" for dep in project["optional-dependencies"]["optix"])
    assert any("companion" in dep.lower() for dep in project["optional-dependencies"]["all"])
    assert any(dep.lower() == "nexus-uav[px4]" for dep in project["optional-dependencies"]["replay"])
    for extra_name in ("examples", "policy", "acados"):
        assert any(dep.lower() == "nexus-uav[rerun]" for dep in project["optional-dependencies"][extra_name])


def test_missing_docker_client_names_px4_extra(monkeypatch, tmp_path):
    """Container helpers and PX4 peer startup without Docker raise ``RuntimeError`` naming ``nexus-uav[px4]``."""
    import nexus_uav._src.peers.containers as containers
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl

    monkeypatch.setattr(containers, "_client", None)
    monkeypatch.setitem(sys.modules, "docker", None)
    monkeypatch.setitem(sys.modules, "docker.errors", None)
    monkeypatch.setitem(sys.modules, "docker.types", None)

    with pytest.raises(RuntimeError, match=r"nexus-uav\[px4\]"):
        containers.client()
    with pytest.raises(RuntimeError, match=r"nexus-uav\[px4\]"):
        containers.run_container(image="example:latest")
    with pytest.raises(RuntimeError, match=r"nexus-uav\[px4\]"):
        containers.stop_container("example")
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    with pytest.raises(RuntimeError, match=r"nexus-uav\[px4\]"):
        containers.ensure_image(tmp_path, "example")

    peer = Px4Sitl(airframe="astro_max", pin=None, instance=0, log_dir=tmp_path / "run")
    assert peer.errors() == []
    with pytest.raises(RuntimeError, match=r"nexus-uav\[px4\]"):
        peer._clear_leftovers()


@pytest.mark.usefixtures("warp_cpu")
def test_missing_rerun_names_rerun_extra(monkeypatch, tmp_path):
    """Importing ``RerunRecordingSink`` stays clean without Rerun, while recording fails before starting peers."""
    import nexus_uav as nx
    import nexus_uav._src.build.launch as L
    from nexus_uav._src.config import LaunchConfig
    from tests.usd import sensor_vehicle as sv

    orig_logging_pkg = sys.modules.get("nexus_uav._src.logging")
    orig_rerun_mod = sys.modules.get("nexus_uav._src.logging.rerun_logging")
    src_pkg = sys.modules["nexus_uav._src"]
    had_src_logging = "logging" in src_pkg.__dict__
    orig_src_logging = src_pkg.__dict__.get("logging")
    had_nx_sink = "RerunRecordingSink" in nx.__dict__
    orig_nx_sink = nx.__dict__.get("RerunRecordingSink")

    monkeypatch.setitem(sys.modules, "rerun", None)
    monkeypatch.setitem(sys.modules, "rerun.blueprint", None)
    monkeypatch.setitem(sys.modules, "rerun.archetypes", None)
    sys.modules.pop("nexus_uav._src.logging.rerun_logging", None)
    sys.modules.pop("nexus_uav._src.logging", None)
    src_pkg.__dict__.pop("logging", None)
    nx.__dict__.pop("RerunRecordingSink", None)

    try:
        # Every public export resolves on a base install without rerun-sdk.
        for name in nx.__all__:
            assert getattr(nx, name) is not None

        rerun_logging = importlib.import_module("nexus_uav._src.logging.rerun_logging")
        with pytest.raises(RuntimeError, match=r"nexus-uav\[rerun\]"):
            rerun_logging.RerunRecordingSink()

        # Requesting recording fails before starting peers or letting clean=True wipe a peer's saved store.
        store_sentinel = tmp_path / "peer-store" / "mission.bin"
        store_sentinel.parent.mkdir()
        store_sentinel.write_text("saved-mission")
        events: list[str] = []

        class _GuardedPeer:
            name = "radio"
            clock = "stepped"

            @classmethod
            def from_usd(cls, ctx, attrs):
                return cls(clean=ctx.clean)

            def __init__(self, *, clean: bool = False, **_kwargs) -> None:
                self._clean = clean
                events.append("init")

            def start(self) -> None:
                events.append("start")
                if self._clean and store_sentinel.exists():
                    store_sentinel.unlink()

            def stop(self) -> None:
                events.append("stop")

            def alive(self) -> bool:
                return True

        vehicle = sv.vehicle(tmp_path)
        launch = LaunchConfig.from_dict(
            {
                "vehicle": str(vehicle),
                "scene": sv.SCENE,
                "peers": {"radio": True},
                "runtime": {"device": "cpu", "clean": True},
                "output": {"log": True},
            }
        )
        registry = sv.components(radio=_GuardedPeer)
        with pytest.raises(RuntimeError, match=r"nexus-uav\[rerun\]"):
            L.build_from_launch(
                launch,
                components=registry,
                extra_components=[sv.Controller()],
                run_dir=tmp_path / "run",
            )
        assert events == []
        assert store_sentinel.read_text() == "saved-mission"
        assert not (tmp_path / "run").exists()
    finally:
        # Never leave a poisoned rr=None module cached for later tests in the same worker.
        if orig_rerun_mod is None:
            sys.modules.pop("nexus_uav._src.logging.rerun_logging", None)
        else:
            sys.modules["nexus_uav._src.logging.rerun_logging"] = orig_rerun_mod
        if orig_logging_pkg is None:
            sys.modules.pop("nexus_uav._src.logging", None)
        else:
            sys.modules["nexus_uav._src.logging"] = orig_logging_pkg
        if had_src_logging:
            src_pkg.__dict__["logging"] = orig_src_logging
        else:
            src_pkg.__dict__.pop("logging", None)
        if had_nx_sink:
            nx.__dict__["RerunRecordingSink"] = orig_nx_sink
        else:
            nx.__dict__.pop("RerunRecordingSink", None)


def test_missing_pymavlink_names_px4_extra(monkeypatch, tmp_path):
    """Importing ``offboard`` without ``pymavlink`` installed raises ``RuntimeError`` naming ``nexus-uav[px4]``."""
    monkeypatch.setitem(sys.modules, "pymavlink", None)
    monkeypatch.delitem(sys.modules, "nexus_uav._src.peers.px4_sitl.offboard", raising=False)
    monkeypatch.delitem(sys.modules, "tests.usd.sensor_vehicle", raising=False)

    with pytest.raises(RuntimeError, match=r"nexus-uav\[px4\]"):
        importlib.import_module("nexus_uav._src.peers.px4_sitl.offboard")
    # Shared Universal Scene Description (USD) test fixtures stay importable without pymavlink, as nexus-rl needs.
    sv = importlib.import_module("tests.usd.sensor_vehicle")
    assert sv.BASE.is_file()

    # Role-scoped element and sensor resolution on a Pure Plant vehicle stays free of optional PX4 and Docker imports.
    monkeypatch.setitem(sys.modules, "docker", None)

    from nexus_uav._src.build.assembly import ELEMENT_ROLES
    from nexus_uav._src.core.components import resolve_components
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.registry import Registry
    from nexus_uav._src.vehicle.sensors.declared import sensor_specs

    plant_dir = tmp_path / "plant"
    plant_dir.mkdir()
    plant_vehicle = sv.vehicle(plant_dir)
    element_specs = resolve_components(plant_vehicle, only_roles=frozenset(ELEMENT_ROLES))
    assert element_specs
    assert all(spec.role in ELEMENT_ROLES for spec in element_specs)
    assert isinstance(sensor_specs(plant_vehicle), list)

    # Role-scoped resolution still rejects malformed non-peer schemas that state no role.
    class _NoRoleComp(Component):
        def stages(self) -> list[Stage]:
            return []

    bad_vehicle = sv.vehicle(tmp_path, body=sv.prim("Bad", "StandInNoRoleAPI"))
    with pytest.raises(ValueError, match="declares invalid role None"):
        sensor_specs(bad_vehicle, Registry({"StandInNoRoleAPI": _NoRoleComp}))


@pytest.mark.usefixtures("warp_cpu")
def test_missing_ulog_rrd_fails_before_px4_peer_starts(monkeypatch, tmp_path):
    """With ``rerun-sdk`` installed and only ``ulog_rrd`` missing, file recording fails before PX4 starts or cleans its store."""
    import nexus_uav._src.build.launch as L
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
    from tests.usd import sensor_vehicle as sv

    started: list[bool] = []

    class _NoStartPx4(Px4Sitl):
        def start(self) -> None:
            started.append(True)

    from nexus_uav.px4 import Px4MavlinkController

    monkeypatch.setitem(sys.modules, "ulog_rrd", None)
    px4_tree = tmp_path / "px4"
    px4_tree.mkdir()
    (px4_tree / "Makefile").write_text("px4_sitl:\n")
    veh_dir = tmp_path / "veh"
    veh_dir.mkdir()
    vehicle = sv.vehicle(veh_dir)
    launch = LaunchConfig.from_dict(
        {
            "vehicle": str(vehicle),
            "scene": sv.SCENE,
            "peers": {"px4_sitl": str(px4_tree)},
            "runtime": {"device": "cpu", "clean": True},
            "output": {"log": True},
        }
    )
    with pytest.raises(RuntimeError, match=r"nexus-uav\[rerun\]"):
        L.build_from_launch(
            launch,
            extra_components=[Px4MavlinkController()],
            peer_instances=[_NoStartPx4(airframe="astro_max")],
            run_dir=tmp_path / "run",
        )
    assert started == []
    assert not (tmp_path / "run").exists()


def test_missing_pymavlink_names_companion_extra(monkeypatch):
    """Importing companion camera or runner without ``pymavlink`` raises ``RuntimeError`` naming ``nexus-uav[companion]``."""
    monkeypatch.setitem(sys.modules, "pymavlink", None)
    monkeypatch.setitem(sys.modules, "pymavlink.dialects", None)
    monkeypatch.setitem(sys.modules, "pymavlink.dialects.v20", None)
    monkeypatch.setitem(sys.modules, "pymavlink.dialects.v20.common", None)
    monkeypatch.delitem(sys.modules, "nexus_uav._src.peers.companion.camera", raising=False)
    monkeypatch.delitem(sys.modules, "nexus_uav._src.peers.companion.runner", raising=False)

    companion_pkg = importlib.import_module("nexus_uav._src.peers.companion")
    assert (companion_pkg.GCS_PORT, companion_pkg.RTSP_PORT) == (5790, 8554)
    with pytest.raises(RuntimeError, match=r"nexus-uav\[companion\]"):
        importlib.import_module("nexus_uav._src.peers.companion.camera")
    with pytest.raises(RuntimeError, match=r"nexus-uav\[companion\]"):
        importlib.import_module("nexus_uav._src.peers.companion.runner")


def test_public_sdk_and_rollout_import_without_optional_extras():
    """``nexus_uav.sdk`` exports and ``rollout_open_loop`` resolve cleanly on the base package."""
    import subprocess

    script = (
        "import sys, nexus_uav, nexus_uav.sdk as sdk\n"
        "assert callable(nexus_uav.rollout_open_loop)\n"
        "for n in sdk.__all__: assert getattr(sdk, n) is not None\n"
        "assert 'rerun' in sdk.list_sinks()\n"
        "for n in ('WarpCameraSensor', 'OptixCameraSensor', 'WarpLidarSensor', 'OptixLidarSensor'):\n"
        "    assert getattr(nexus_uav, n) is not None\n"
        "assert 'warp_optix' not in sys.modules\n"
        "assert 'pyulog' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_base_and_sim2real_import_without_pyulog_or_scipy():
    """Base ``nexus_uav`` and ``nexus_uav.sim2real`` import cleanly without ``pyulog`` or ``scipy``."""
    import subprocess

    script = (
        "import sys\n"
        "sys.modules['pyulog'] = None\n"
        "sys.modules['scipy'] = None\n"
        "import nexus_uav\n"
        "import nexus_uav.sim2real as s2r\n"
        "assert callable(s2r.load_ulog)\n"
        "assert callable(s2r.fit_analytical_parameters)\n"
        "assert 'pyulog' not in nexus_uav.__all__\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)
