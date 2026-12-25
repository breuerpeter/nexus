"""Unit and integration tests for :class:`AppContainerPeer` and :class:`AppContainerFake`.

Covers Open Container Initiative (OCI) image and ``Dockerfile`` pin checks, container run options,
two-pass sibling port discovery across Universal Scene Description (USD) prim orders, wall-clock
enforcement, and base-only imports without Docker.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from nexus_uav._src.core.ports import PortMap
from nexus_uav._src.peers.pins import PeerPin

_DIGEST = "a" * 64


@pytest.mark.parametrize(
    "ref",
    [
        "ubuntu:24.04",
        "ghcr.io/example-org/app:v1.2.3-rc.1",
        "localhost:5000/my_app:dev",
        f"ghcr.io/example/app@sha256:{_DIGEST}",
        f"registry.example.com:8443/ns/app:1.0@sha256:{_DIGEST}",
    ],
)
def test_check_pin_accepts_valid_oci_references(ref: str) -> None:
    from nexus_uav._src.peers.app_container.runner import check_pin

    pin = PeerPin(ref=ref, source="test")
    assert check_pin(pin) == pin


def test_check_pin_local_dockerfile_dir(tmp_path: Path) -> None:
    from nexus_uav._src.peers.app_container.runner import check_pin

    app_dir, empty = tmp_path / "my_app", tmp_path / "empty_dir"
    app_dir.mkdir()
    empty.mkdir()
    (app_dir / "Dockerfile").write_text("FROM scratch\n")
    pin = PeerPin(ref=str(app_dir), source="test")
    assert check_pin(pin) == pin
    with pytest.raises(ValueError, match="Dockerfile"):
        check_pin(PeerPin(ref=str(empty), source="test"))


@pytest.mark.parametrize(
    "bad_ref",
    [
        "",
        "   ",
        "ubuntu",
        "localhost:5000/app",
        "ubuntu:24.04; rm -rf /",
        "ubuntu:24.04 $(id)",
        "ubuntu:24.04\n",
        "ubuntu:24.04\x00",
        "UPPER/app:v1",
        "ghcr.io/org/app@sha256:short",
        "/no/such/nexus-app-container-dir",
    ],
)
def test_check_pin_rejects_invalid_references(bad_ref: str) -> None:
    from nexus_uav._src.peers.app_container.runner import check_pin

    with pytest.raises(ValueError, match="test"):
        check_pin(PeerPin(ref=bad_ref, source="test"))


def test_run_options_ports_env_platform_command_mounts_and_artifacts(monkeypatch, tmp_path: Path) -> None:
    import nexus_uav._src.peers.app_container.runner as runner_mod
    import nexus_uav._src.peers.containers as containers_mod
    from nexus_uav._src.peers.app_container import AppContainerPeer

    peer = AppContainerPeer(
        image="ghcr.io/example/app:v2",
        command=["python", "-m", "app", "--verbose"],
        platform="linux/arm64",
        env=["CUSTOM_KEY=a=b", "EMPTY_VAL=", "NEXUS_HOST_XRCE=10.0.0.5"],
        network="host",
        mount_run_dir=True,
        instance=3,
        log_dir=tmp_path / "run",
    )
    assert (peer.name, peer.clock, peer.static_ports, peer.stop_grace) == ("app_container", "free", True, 5.0)
    peer.set_peer_ports(
        {
            "xrce": {"protocol": "udp", "host": "0.0.0.0", "port": 8891},
            "offboard": {"protocol": "udp", "port": 14543, "system_id": 1},
            "depth-cam.0": {"protocol": "tcp", "host": "127.0.0.2", "port": 7003},
        }
    )
    opts = peer.run_options()
    out_dir = tmp_path / "run" / "app_container" / "out"
    assert (opts["image"], opts["network_mode"], opts["platform"], opts["command"]) == (
        "ghcr.io/example/app:v2",
        "host",
        "linux/arm64",
        ["python", "-m", "app", "--verbose"],
    )
    assert opts["volumes"] == {str(out_dir): {"bind": "/nexus/out", "mode": "rw"}}
    env = opts["environment"]
    assert {k: env[k] for k in ("NEXUS_INSTANCE", "NEXUS_OUT_DIR", "CUSTOM_KEY", "EMPTY_VAL")} == {
        "NEXUS_INSTANCE": "3",
        "NEXUS_OUT_DIR": "/nexus/out",
        "CUSTOM_KEY": "a=b",
        "EMPTY_VAL": "",
    }
    assert (env["NEXUS_PORT_XRCE"], env["NEXUS_HOST_XRCE"]) == ("8891", "10.0.0.5")  # USD nexus:env overrides
    assert (env["NEXUS_PORT_OFFBOARD"], env["NEXUS_HOST_OFFBOARD"]) == ("14543", "127.0.0.1")  # omitted host defaults
    assert (env["NEXUS_PORT_DEPTH_CAM_0"], env["NEXUS_HOST_DEPTH_CAM_0"]) == ("7003", "127.0.0.2")
    assert json.loads(env["NEXUS_PORTS_JSON"]) == {
        "depth-cam.0": {"host": "127.0.0.2", "port": 7003, "protocol": "tcp"},
        "offboard": {"port": 14543, "protocol": "udp", "system_id": 1},
        "xrce": {"host": "0.0.0.0", "port": 8891, "protocol": "udp"},
    }
    assert peer.artifacts() == {
        "app_container_log": str(tmp_path / "run" / "app_container" / "console.log"),
        "app_container_out": str(out_dir),
    }

    started_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(containers_mod, "run_container", lambda **kw: (started_calls.append(kw), object())[1])
    peer.start()
    assert out_dir.is_dir() and started_calls[0]["labels"] == {"nexus.peer": "app_container"}

    app_dir = tmp_path / "dockerfile_dir"
    app_dir.mkdir()
    (app_dir / "Dockerfile").write_text("FROM scratch\n")
    built: list[tuple[Path, str]] = []
    monkeypatch.setattr(runner_mod, "ensure_image", lambda root, name: (built.append((root, name)), f"{name}:built")[1])
    local_peer = AppContainerPeer(
        image="ignored:old",
        pin=PeerPin(ref=str(app_dir), source="launch"),
        mount_run_dir=False,
        instance=0,
        log_dir=tmp_path / "run2",
    )
    local_opts = local_peer.run_options()
    assert built == [(app_dir.resolve(), "nexus-app-container")] and local_opts["image"] == "nexus-app-container:built"
    assert not ({"command", "platform", "volumes"} & set(local_opts))
    assert "NEXUS_OUT_DIR" not in local_opts["environment"]
    assert local_peer.artifacts() == {"app_container_log": str(tmp_path / "run2" / "app_container" / "console.log")}


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"image": ""}, "image"),
        ({"image": "ubuntu:24.04", "network": "bridge"}, "host"),
        ({"image": "ubuntu:24.04", "platform": "bad platform"}, "platform"),
        ({"image": "ubuntu:24.04", "env": ["NO_EQUALS"]}, "KEY=VALUE"),
        ({"image": "ubuntu:24.04", "env": ["1BAD=val"]}, "KEY=VALUE"),
        ({"image": "ubuntu:24.04", "env": ["GOOD=bad\x00val"]}, "NUL"),
    ],
)
def test_app_container_rejects_invalid_config(tmp_path: Path, kwargs: dict[str, Any], match: str) -> None:
    from nexus_uav._src.peers.app_container import AppContainerPeer

    with pytest.raises(ValueError, match=match):
        AppContainerPeer(instance=0, log_dir=tmp_path / "run", **kwargs)


@pytest.mark.usefixtures("warp_cpu")
def test_two_pass_port_discovery_and_pass2_failure_rollback(tmp_path: Path, monkeypatch) -> None:
    import nexus_uav._src.build.launch as launch_mod
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.core.interfaces import Component, Stage
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    events, seen_ports = [], []

    class _PortSensor(Component):
        static_ports = True

        def __init__(self, **_kw: Any) -> None:
            super().__init__()

        def stages(self) -> list[Stage]:
            return [Stage("s", "host", lambda tick: None)]

        def ports(self) -> dict[str, dict[str, Any]]:
            return {"sensor_stream": {"protocol": "tcp", "port": 7100}, "suppressed": {"protocol": "udp", "port": 7101}}

    class _Pass1:
        name, clock, static_ports, check_pin = "xrce_agent", "on_request", True, staticmethod(lambda p: p)
        from_usd = classmethod(lambda cls, ctx, attrs: cls(instance=ctx.run_instance))

        def __init__(self, *, instance: int) -> None:
            self.instance, self._up = instance, False

        def reserved_ports(self) -> dict[str, dict[str, Any]]:
            return {"xrce": {"protocol": "udp", "host": "0.0.0.0", "port": 8888 + self.instance}}

        def ports(self) -> PortMap:
            return PortMap(
                {"telemetry": {"protocol": "udp", "port": 9100 + self.instance}}, missing={"suppressed": "off"}
            )

        def start(self) -> None:
            self._up = True
            events.append("pass1:start")

        def stop(self) -> None:
            self._up = False
            events.append("pass1:stop")

        def alive(self) -> bool:
            return self._up

    class _Pass2:
        name, clock, static_ports, fail_start = "app_container", "on_request", True, False
        from_usd = classmethod(lambda cls, ctx, attrs: cls())
        _up = False

        def set_peer_ports(self, ports) -> None:
            events.append("pass2:set_peer_ports")
            seen_ports.append(ports)

        def start(self) -> None:
            events.append("pass2:start")
            if type(self).fail_start:
                raise RuntimeError("boom on pass2")
            self._up = True

        def stop(self) -> None:
            self._up = False
            events.append("pass2:stop")

        def alive(self) -> bool:
            return self._up

    # Author AppContainer before XrceAgent to verify discovery works in any USD prim order.
    roots = sv.prim(
        "AppContainer", "NexusAppContainerAPI", 'string nexus:image = "ubuntu:24.04"', kind="Scope"
    ) + sv.prim("XrceAgent", "NexusXrceAgentAPI", kind="Scope")
    vehicle = sv.vehicle(tmp_path, body=sv.prim("S", "StandInSensorAPI"), root=roots)
    launch = LaunchConfig.from_dict({"vehicle": vehicle, "scene": sv.SCENE, "runtime": {"device": "cpu"}})
    reg = sv.components(StandInSensorAPI=_PortSensor, NexusXrceAgentAPI=_Pass1, NexusAppContainerAPI=_Pass2)

    loop = launch_mod.build_from_launch(launch, components=reg, run_dir=tmp_path / "run_ok")
    try:
        assert events == ["pass1:start", "pass2:set_peer_ports", "pass2:start"]
        snap = seen_ports[0]
        assert (snap["xrce"]["port"], snap["telemetry"]["port"], snap["sensor_stream"]) == (
            8888,
            9100,
            {"protocol": "tcp", "port": 7100},
        )
        assert "suppressed" not in snap
        with pytest.raises(TypeError):
            snap["xrce"] = {}
        with pytest.raises(TypeError):
            snap["xrce"]["port"] = 0
    finally:
        loop.close()

    events.clear()

    class _FailingPass2(_Pass2):
        fail_start = True

    reg_fail = sv.components(StandInSensorAPI=_PortSensor, NexusXrceAgentAPI=_Pass1, NexusAppContainerAPI=_FailingPass2)
    with pytest.raises(RunError, match="boom on pass2"):
        launch_mod.build_from_launch(launch, components=reg_fail, run_dir=tmp_path / "run_fail")
    assert events == ["pass1:start", "pass2:set_peer_ports", "pass2:start", "pass1:stop"]


@pytest.mark.usefixtures("warp_cpu")
def test_app_container_clock_pin_overrides_and_fake_in_sim(tmp_path: Path, monkeypatch) -> None:
    import nexus_uav as nx
    import nexus_uav._src.build.launch as launch_mod
    from nexus_uav.app_container import AppContainerFake, AppContainerPeer
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.delenv("NEXUS_APP_CONTAINER_REF", raising=False)
    veh = sv.vehicle(
        tmp_path, root=sv.prim("App", "NexusAppContainerAPI", 'string nexus:image = "ubuntu:24.04"', kind="Scope")
    )
    empty_dir = tmp_path / "empty_veh"
    empty_dir.mkdir()
    empty_veh = sv.vehicle(empty_dir, root=sv.prim("App", "NexusAppContainerAPI", kind="Scope"))

    with pytest.raises(nx.RunError, match="--rtf 1"):
        launch_mod.build_from_launch(
            nx.LaunchConfig.from_dict({"vehicle": veh, "scene": sv.SCENE, "runtime": {"device": "cpu"}}),
            components=sv.components(),
            run_dir=tmp_path / "run_rtf",
        )
    with pytest.raises(ValueError, match="image"):
        launch_mod.build_from_launch(
            nx.LaunchConfig.from_dict(
                {"vehicle": empty_veh, "scene": sv.SCENE, "runtime": {"device": "cpu", "rtf": 1.0}}
            ),
            components=sv.components(),
            run_dir=tmp_path / "run_empty",
        )

    fakes: list[AppContainerFake] = []

    class _SpyFake(AppContainerFake):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            fakes.append(self)

    # Env var, pin file, and peers={} each override USD nexus:image.
    monkeypatch.setenv("NEXUS_APP_CONTAINER_REF", "ghcr.io/example/env:v3")
    with nx.Sim(
        vehicle=empty_veh,
        scene=sv.SCENE,
        device="cpu",
        registry=sv.components(NexusAppContainerAPI=_SpyFake),
        run_dir=tmp_path / "r1",
    ):
        assert fakes[-1].image == "ghcr.io/example/env:v3"
    monkeypatch.delenv("NEXUS_APP_CONTAINER_REF")

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text("vehicles: {}\nscenes: {}\n")
    (proj / "nexus.app_container.ref").write_text("ghcr.io/example/file:v4\n")
    monkeypatch.chdir(proj)
    with nx.Sim(
        vehicle=empty_veh,
        scene=sv.SCENE,
        device="cpu",
        registry=sv.components(NexusAppContainerAPI=_SpyFake),
        run_dir=tmp_path / "r2",
    ):
        assert fakes[-1].image == "ghcr.io/example/file:v4"

    with nx.Sim(
        vehicle=veh,
        scene=sv.SCENE,
        device="cpu",
        peers={"app_container": "ghcr.io/example/override:v9"},
        registry=sv.components(NexusAppContainerAPI=_SpyFake),
        run_dir=tmp_path / "r3",
    ) as sim:
        sim.step()
        assert fakes[-1].alive() and fakes[-1].image == "ghcr.io/example/override:v9" and fakes[-1].peer_ports == {}
    assert not fakes[-1].alive() and AppContainerPeer.name == "app_container"


def test_app_container_imports_cleanly_without_docker() -> None:
    import nexus_uav as nx
    import nexus_uav.app_container as mod
    import nexus_uav.sdk as sdk

    assert dir(mod) == ["AppContainerFake", "AppContainerPeer"]
    assert not ({"AppContainerFake", "AppContainerPeer"} & (set(nx.__all__) | set(sdk.__all__)))
    with pytest.raises(AttributeError, match="no attribute 'Missing'"):
        _ = mod.Missing
    code = (
        "import sys; sys.modules['docker'] = None\n"
        "from nexus_uav.app_container import AppContainerFake, AppContainerPeer\n"
        "print(AppContainerPeer.name, AppContainerFake.name)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert out.stdout.strip() == "app_container app_container"
