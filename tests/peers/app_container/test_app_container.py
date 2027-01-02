"""Unit and integration tests for :class:`AppContainerPeer` and :class:`AppContainerFake`.

Covers Open Container Initiative (OCI) image and ``Dockerfile`` pin checks, container run options,
two-pass post-proxy sibling port discovery across Universal Scene Description (USD) prim orders and
User Datagram Protocol (UDP) push links, duplicate-peer rejection, wall-clock enforcement, and
base-only imports without Docker.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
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
        "localhost:1/my_app:dev",
        "localhost:65535/my_app:dev",
        "[::1]:5000/team/app:v1",
        "[::1]:65535/team/app:v1",
        f"[2001:db8::1]/team/app@sha256:{_DIGEST}",
        f"[::1]:5000/team/app@sha256:{_DIGEST}",
        f"ghcr.io/example/app@sha256:{_DIGEST}",
        f"registry.example.com:8443/ns/app:1.0@sha256:{_DIGEST}",
    ],
)
def test_check_pin_accepts_valid_oci_references(ref: str) -> None:
    from nexus_uav._src.peers.app_container.runner import check_pin

    pin = PeerPin(ref=ref, source="test")
    assert check_pin(pin) == pin


def test_check_pin_and_prepare_local_dockerfile_and_oci(monkeypatch, tmp_path: Path) -> None:
    import nexus_uav._src.peers.app_container.runner as runner_mod
    import nexus_uav._src.peers.containers as containers_mod
    from nexus_uav._src.peers.app_container import check_pin, prepare

    app_dir, empty = tmp_path / "my_app", tmp_path / "empty_dir"
    app_dir.mkdir()
    empty.mkdir()
    (app_dir / "Dockerfile").write_text("FROM scratch\n")
    pin = PeerPin(ref=str(app_dir), source="test")
    assert check_pin(pin) == pin
    with pytest.raises(ValueError, match="Dockerfile"):
        check_pin(PeerPin(ref=str(empty), source="test"))

    # image_tag hashes platform into the tag and ensure_image forwards platform to Docker build.
    tag_default = containers_mod.image_tag(app_dir, "nexus-app-container")
    tag_arm = containers_mod.image_tag(app_dir, "nexus-app-container", platform="linux/arm64")
    tag_amd = containers_mod.image_tag(app_dir, "nexus-app-container", platform="linux/amd64")
    assert len({tag_default, tag_arm, tag_amd}) == 3

    from docker.errors import ImageNotFound

    build_calls: list[dict[str, Any]] = []
    pull_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeClient:
        class images:
            @staticmethod
            def get(tag: str) -> None:
                raise ImageNotFound(tag)

            @staticmethod
            def pull(image: str, **kw: Any) -> None:
                pull_calls.append((image, kw))

        class api:
            @staticmethod
            def build(**kw: Any):
                build_calls.append(kw)
                yield {"stream": "ok\n"}

    monkeypatch.setattr(containers_mod, "client", lambda: _FakeClient())
    assert prepare(pin, platform="linux/arm64") == tag_arm
    assert build_calls[-1]["platform"] == "linux/arm64" and build_calls[-1]["tag"] == tag_arm
    assert prepare("ghcr.io/example/app:v1", platform="linux/arm64") == "ghcr.io/example/app:v1"
    assert pull_calls == [("ghcr.io/example/app:v1", {"platform": "linux/arm64"})]
    assert runner_mod.IMAGE == "nexus-app-container"


@pytest.mark.parametrize(
    "bad_ref",
    [
        "",
        "   ",
        "ubuntu",
        "localhost:5000/app",
        "[::1]:5000/team/app",
        "[:::bad]:5000/team/app:v1",
        "localhost:0/app:v1",
        "localhost:05000/app:v1",
        "localhost:65536/app:v1",
        "[::1]:0/team/app:v1",
        "[::1]:65536/team/app:v1",
        "registry.example.com:65536/ns/app:v1",
        "myreg:65536/app:v1",
        "ubuntu:24.04; rm -rf /",
        "ubuntu:24.04 $(id)",
        "ubuntu:24.04\n",
        "ubuntu:24.04\x00",
        "UPPER/app:v1",
        "ghcr.io/org/app@sha256:short",
        "/no/such/nexus-app-container-dir",
        "~no_such_nexus_user_xyz/app",
    ],
)
def test_check_pin_rejects_invalid_references(bad_ref: str) -> None:
    from nexus_uav._src.peers.app_container.runner import check_pin

    with pytest.raises(ValueError, match="test"):
        check_pin(PeerPin(ref=bad_ref, source="test"))


def test_run_options_ports_env_platform_command_mounts_relative_dir_and_collisions(monkeypatch, tmp_path: Path) -> None:
    import nexus_uav._src.peers.app_container.runner as runner_mod
    import nexus_uav._src.peers.containers as containers_mod
    from nexus_uav._src.peers.app_container import AppContainerPeer

    monkeypatch.chdir(tmp_path)
    peer = AppContainerPeer(
        image="ghcr.io/example/app:v2",
        command=["python", "-m", "app", "--verbose"],
        platform="linux/arm64",
        env=["CUSTOM_KEY=a=b", "EMPTY_VAL=", "NEXUS_HOST_XRCE=10.0.0.5"],
        network="host",
        mount_run_dir=True,
        instance=3,
        log_dir="runs/rel",  # relative path must resolve to an absolute bind mount source
    )
    assert (peer.name, peer.clock, peer.static_ports, peer.stop_grace) == ("app_container", "free", True, 5.0)
    peer.set_peer_ports(
        {
            "xrce": {"protocol": "udp", "host": "0.0.0.0", "port": 8891},
            "v4_wild": {"protocol": "udp", "host": "0.0.0.0", "port": 8892},
            "v6_wild": {"protocol": "tcp", "host": "::", "port": 8893},
            "offboard": {"protocol": "udp", "port": 14543, "system_id": 1},
            "depth-cam.0": {"protocol": "tcp", "host": "127.0.0.2", "port": 7003},
        }
    )
    opts = peer.run_options()
    out_dir = (tmp_path / "runs" / "rel" / "app_container" / "out").resolve()
    assert out_dir.is_absolute() and opts["volumes"] == {str(out_dir): {"bind": "/nexus/out", "mode": "rw"}}
    assert (opts["image"], opts["network_mode"], opts["platform"], opts["command"]) == (
        "ghcr.io/example/app:v2",
        "host",
        "linux/arm64",
        ["python", "-m", "app", "--verbose"],
    )
    env = opts["environment"]
    assert {k: env[k] for k in ("NEXUS_INSTANCE", "NEXUS_OUT_DIR", "CUSTOM_KEY", "EMPTY_VAL")} == {
        "NEXUS_INSTANCE": "3",
        "NEXUS_OUT_DIR": "/nexus/out",
        "CUSTOM_KEY": "a=b",
        "EMPTY_VAL": "",
    }
    assert (env["NEXUS_PORT_XRCE"], env["NEXUS_HOST_XRCE"]) == ("8891", "10.0.0.5")  # USD nexus:env overrides
    assert (env["NEXUS_PORT_V4_WILD"], env["NEXUS_HOST_V4_WILD"]) == ("8892", "127.0.0.1")  # 0.0.0.0 -> 127.0.0.1
    assert (env["NEXUS_PORT_V6_WILD"], env["NEXUS_HOST_V6_WILD"]) == ("8893", "::1")  # :: -> ::1
    assert (env["NEXUS_PORT_OFFBOARD"], env["NEXUS_HOST_OFFBOARD"]) == ("14543", "127.0.0.1")  # omitted host defaults
    assert (env["NEXUS_PORT_DEPTH_CAM_0"], env["NEXUS_HOST_DEPTH_CAM_0"]) == ("7003", "127.0.0.2")
    assert json.loads(env["NEXUS_PORTS_JSON"]) == {
        "depth-cam.0": {"host": "127.0.0.2", "port": 7003, "protocol": "tcp"},
        "offboard": {"port": 14543, "protocol": "udp", "system_id": 1},
        "v4_wild": {"host": "0.0.0.0", "port": 8892, "protocol": "udp"},
        "v6_wild": {"host": "::", "port": 8893, "protocol": "tcp"},
        "xrce": {"host": "0.0.0.0", "port": 8891, "protocol": "udp"},
    }
    assert peer.artifacts() == {
        "app_container_log": str((tmp_path / "runs" / "rel" / "app_container" / "console.log").resolve()),
        "app_container_out": str(out_dir),
    }

    # Ambiguous normalized sibling port keys raise ValueError instead of silently overwriting.
    with pytest.raises(ValueError, match=r"camera-1.*camera_1.*NEXUS_PORT_CAMERA_1"):
        peer.set_peer_ports(
            {
                "camera-1": {"protocol": "tcp", "port": 5900},
                "camera_1": {"protocol": "tcp", "port": 5901},
            }
        )

    started_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(containers_mod, "run_container", lambda **kw: (started_calls.append(kw), object())[1])
    peer.start()
    assert out_dir.is_dir() and started_calls[0]["labels"] == {"nexus.peer": "app_container"}

    # Local Dockerfile dir forwards platform to ensure_image; mount_run_dir=False omits volume and NEXUS_OUT_DIR.
    app_dir = tmp_path / "dockerfile_dir"
    app_dir.mkdir()
    (app_dir / "Dockerfile").write_text("FROM scratch\n")
    built: list[tuple[Path, str, str | None]] = []
    monkeypatch.setattr(
        runner_mod,
        "ensure_image",
        lambda root, name, *, platform=None: (built.append((root, name, platform)), f"{name}:built")[1],
    )
    local_peer = AppContainerPeer(
        image="ignored:old",
        pin=PeerPin(ref=str(app_dir), source="launch"),
        platform="linux/arm64",
        mount_run_dir=False,
        instance=0,
        log_dir=tmp_path / "run2",
    )
    local_opts = local_peer.run_options()
    assert built == [(app_dir.resolve(), "nexus-app-container", "linux/arm64")]
    assert local_opts["image"] == "nexus-app-container:built" and local_opts["platform"] == "linux/arm64"
    assert not ({"command", "volumes"} & set(local_opts))
    assert "NEXUS_OUT_DIR" not in local_opts["environment"]
    assert local_peer.artifacts() == {
        "app_container_log": str((tmp_path / "run2" / "app_container" / "console.log").resolve())
    }


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"image": ""}, "image"),
        ({"image": "ubuntu:24.04", "network": "bridge"}, "host"),
        ({"image": "ubuntu:24.04", "platform": "bad platform"}, "platform"),
        ({"image": "ubuntu:24.04", "env": ["NO_EQUALS"]}, "KEY=VALUE"),
        ({"image": "ubuntu:24.04", "env": ["1BAD=val"]}, "KEY=VALUE"),
        ({"image": "ubuntu:24.04", "env": ["GOOD=bad\x00val"]}, "NUL"),
        ({"image": "ubuntu:24.04", "mount_run_dir": "false"}, "mount_run_dir"),
        ({"image": "ubuntu:24.04", "mount_run_dir": 1}, "mount_run_dir"),
    ],
)
def test_app_container_rejects_invalid_config(tmp_path: Path, kwargs: dict[str, Any], match: str) -> None:
    from nexus_uav._src.peers.app_container import AppContainerPeer

    with pytest.raises(ValueError, match=match):
        AppContainerPeer(instance=0, log_dir=tmp_path / "run", **kwargs)


@pytest.mark.usefixtures("warp_cpu")
def test_two_pass_live_proxy_delivery_dynamic_component_and_rollback(tmp_path: Path, monkeypatch) -> None:
    """Pass-two peers receive live post-proxy endpoints (including UDP push), connected dynamic ports, and roll back cleanly."""
    import nexus_uav as nx
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.peers.app_container import AppContainerPeer
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    events: list[str] = []
    seen_opts: list[dict[str, Any]] = []
    seen_snaps: list[Any] = []

    # Dynamic component (static_ports omitted / False) whose ports() requires connect() to have run first.
    class _DynamicSensor(Component):
        role = "sensor"

        def __init__(self, **_kw: Any) -> None:
            super().__init__()
            self._connected_port: int | None = None

        def connect(self, links) -> None:
            del links
            self._connected_port = 7100
            events.append("sensor:connect")

        def stages(self) -> list[Stage]:
            return [Stage("s", "host", lambda tick: None)]

        def ports(self) -> dict[str, dict[str, Any]]:
            if self._connected_port is None:
                raise AttributeError("ports() called before connect()")
            return {
                "sensor_stream": {"protocol": "tcp", "port": self._connected_port, "faultable": False},
                "suppressed": {"protocol": "udp", "port": 7101},
            }

    # Live pass-1 peer running a real TCP echo server ("video") and reserving a UDP push target ("offboard") + "xrce".
    class _LivePass1Peer:
        name, clock, static_ports, check_pin = "xrce_agent", "on_request", False, staticmethod(lambda p: p)
        from_usd = classmethod(lambda cls, ctx, attrs: cls(instance=ctx.run_instance))

        def __init__(self, *, instance: int = 0) -> None:
            self.instance, self._up = instance, False
            self._tcp_sock: socket.socket | None = None
            self._stop = threading.Event()
            self._thread: threading.Thread | None = None
            self.raw_tcp_port = 0
            self.raw_push_port = 0

        def bind_run(self, ctx) -> None:
            self.instance = ctx.run_instance

        def reserved_ports(self) -> dict[str, dict[str, Any]]:
            return {"xrce": {"protocol": "udp", "host": "0.0.0.0", "port": 8888 + self.instance}}

        def ports(self) -> PortMap:
            return PortMap(
                {
                    "video": {"protocol": "tcp", "host": "127.0.0.1", "port": self.raw_tcp_port},
                    "offboard": {
                        "protocol": "udp",
                        "host": "127.0.0.1",
                        "port": self.raw_push_port,
                        "direction": "push",
                    },
                },
                missing={"suppressed": "off"},
            )

        def start(self) -> None:
            self._stop.clear()
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0))
            srv.listen(4)
            srv.settimeout(0.05)
            self._tcp_sock = srv
            self.raw_tcp_port = int(srv.getsockname()[1])
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.bind(("127.0.0.1", 0))
                self.raw_push_port = int(probe.getsockname()[1])

            def _serve() -> None:
                while not self._stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        return
                    with conn:
                        conn.settimeout(0.5)
                        while not self._stop.is_set():
                            try:
                                data = conn.recv(64)
                            except (TimeoutError, OSError):
                                break
                            if not data:
                                break
                            conn.sendall(data)

            self._thread = threading.Thread(target=_serve, daemon=True)
            self._thread.start()
            self._up = True
            events.append("pass1:start")

        def stop(self) -> None:
            self._stop.set()
            if self._tcp_sock is not None:
                self._tcp_sock.close()
                self._tcp_sock = None
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                self._thread = None
            self._up = False
            events.append("pass1:stop")

        def alive(self) -> bool:
            return self._up

    class _SpyAppPeer(AppContainerPeer):
        clock = "on_request"  # allow unthrottled live socket test
        fail_start = False

        def set_peer_ports(self, ports) -> None:
            super().set_peer_ports(ports)
            seen_snaps.append(ports)
            events.append("pass2:set_peer_ports")

        def start(self) -> None:
            events.append("pass2:start")
            if type(self).fail_start:
                raise RuntimeError("boom on pass2")
            seen_opts.append(self.run_options())
            self._up = True

        def stop(self) -> None:
            self._up = False
            events.append("pass2:stop")

        def alive(self) -> bool:
            return getattr(self, "_up", False)

    # Pass AppContainer before XrceAgent to verify discovery works in any peer list order.
    vehicle = sv.vehicle(tmp_path)
    with nx.Sim(
        vehicle=vehicle,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller(), _DynamicSensor()],
        peers=[_SpyAppPeer(image="ubuntu:24.04"), _LivePass1Peer()],
        run_dir=tmp_path / "run_ok",
    ) as sim:
        pass1_peer = next(p for p in sim._orch.peers if isinstance(p, _LivePass1Peer))
        sim.start()
        assert events == ["pass1:start", "sensor:connect", "pass2:set_peer_ports", "pass2:start"]
        snap = seen_snaps[0]
        with pytest.raises(TypeError):
            snap["xrce"] = {}
        with pytest.raises(TypeError):
            snap["xrce"]["port"] = 0

        env = seen_opts[0]["environment"]
        assert "suppressed" not in snap and int(env["NEXUS_PORT_SENSOR_STREAM"]) == 7100
        assert int(env["NEXUS_PORT_XRCE"]) == 8888 + pass1_peer.instance
        # Proxied client endpoints differ from raw ports and match live sim.ports exactly.
        proxied_offboard = int(env["NEXUS_PORT_OFFBOARD"])
        proxied_video = int(env["NEXUS_PORT_VIDEO"])
        assert proxied_offboard == sim.ports["offboard"]["port"] != pass1_peer.raw_push_port
        assert proxied_video == sim.ports["video"]["port"] != pass1_peer.raw_tcp_port

        # Live socket verification: app binds NEXUS_PORT_OFFBOARD (no EADDRINUSE) and talks through proxies.
        with (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as app_udp,
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender_udp,
            socket.create_connection((env["NEXUS_HOST_VIDEO"], proxied_video), timeout=2.0) as app_tcp,
        ):
            app_udp.bind((env["NEXUS_HOST_OFFBOARD"], proxied_offboard))
            app_udp.settimeout(2.0)
            sender_udp.sendto(b"telem0", ("127.0.0.1", pass1_peer.raw_push_port))
            assert app_udp.recvfrom(64)[0] == b"telem0"

            app_tcp.settimeout(2.0)
            app_tcp.sendall(b"ping")
            assert app_tcp.recv(4) == b"ping"

            # Fault injection cuts both links cleanly because the app uses the proxied endpoints.
            sim.inject("offboard", "off")
            sim.inject("video", "off")
            sim.step()
            sender_udp.sendto(b"dropped", ("127.0.0.1", pass1_peer.raw_push_port))
            app_udp.settimeout(0.1)
            with pytest.raises(TimeoutError):
                app_udp.recvfrom(64)
            app_tcp.sendall(b"cut")
            app_tcp.settimeout(0.1)
            with pytest.raises(TimeoutError):
                app_tcp.recv(3)
    assert events[-2:] == ["pass2:stop", "pass1:stop"]

    # Pass-2 partial failure during start() stops the failing pass-2 peer, pass-1 peers, and proxies cleanly.
    events.clear()
    failed_push_ports: list[int] = []

    class _FailingPass2(_SpyAppPeer):
        fail_start = True

        def start(self) -> None:
            self._up = (
                True  # simulate partial resource acquisition (for example, container launched before watcher fails)
            )
            super().start()

    with pytest.raises(nx.RunError, match="boom on pass2"):
        with nx.Sim(
            vehicle=vehicle,
            scene=sv.SCENE,
            device="cpu",
            components=[sv.Controller(), _DynamicSensor()],
            peers=[_FailingPass2(image="ubuntu:24.04"), _LivePass1Peer()],
            run_dir=tmp_path / "run_fail",
        ) as sim:
            p1 = next(p for p in sim._orch.peers if isinstance(p, _LivePass1Peer))
            failed_push_ports.append(p1.raw_push_port)
            sim.start()
    assert events == [
        "pass1:start",
        "sensor:connect",
        "pass2:set_peer_ports",
        "pass2:start",
        "pass2:stop",
        "pass1:stop",
    ]
    # Teardown releases the raw_push_port proxy socket after failed pass-2 startup.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as check_udp:
        check_udp.bind(("127.0.0.1", failed_push_ports[0]))


@pytest.mark.usefixtures("warp_cpu")
def test_pass2_waiting_controller_wired_inputs_own_proxy_and_ipv6_push(tmp_path: Path, monkeypatch) -> None:
    """Pass-two peers start before waiting attach, skip pre-start wired takes, get own proxies, and preserve IPv6 push host."""
    import nexus_uav as nx
    from nexus_uav._src.peers.app_container import AppContainerPeer
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    order: list[str] = []
    seen_env: list[dict[str, str]] = []

    # Waiting controller (attached=False until a peer dials its Hardware In The Loop (HIL) TCP listener) plus an IPv6 UDP push entry with no host.
    class _WaitingCtrl(sv.Controller):
        attached = False

        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self._srv: socket.socket | None = None
            self._hil_port = 0
            self._ipv6_port = 0
            self._dialed = False

        def connect(self, links) -> None:
            del links
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0))
            srv.listen(2)
            srv.settimeout(2.0)
            self._srv = srv
            self._hil_port = int(srv.getsockname()[1])
            with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as probe:
                probe.bind(("::1", 0))
                self._ipv6_port = int(probe.getsockname()[1])

        def close(self) -> None:
            if self._srv is not None:
                self._srv.close()
                self._srv = None

        def reserved_ports(self) -> dict[str, dict[str, Any]]:
            return {"hil": {"protocol": "tcp", "host": "127.0.0.1", "port": self._hil_port}} if self._hil_port else {}

        def ports(self) -> dict[str, dict[str, Any]]:
            if not self._ipv6_port:
                return {}
            return {"ipv6_telem": {"protocol": "udp", "port": self._ipv6_port, "direction": "push", "peer_host": "::1"}}

        def exchange(self, t, timeout=None):
            if not self._dialed:
                assert self._srv is not None
                conn, _ = self._srv.accept()
                conn.close()
                self._dialed = True
                self.attached = True
            return super().exchange(t, timeout)

    # Pass-two peer wired to Inertial Measurement Unit (IMU) inputs that dials HIL and serves its own faultable TCP port ("api").
    class _WiredPass2Peer(AppContainerPeer):
        name = "radio"
        clock = "on_request"
        unique_per_run = False

        def __init__(self, **kw: Any) -> None:
            kw.setdefault("image", "ubuntu:24.04")
            super().__init__(**kw)
            self._api_srv: socket.socket | None = None
            self._stop = threading.Event()
            self._thread: threading.Thread | None = None
            self.raw_api_port = 0
            self._up = False

        def peer_sensor_inputs(self) -> dict[str, tuple[str, ...]]:
            return {"imu": ("Imu",)}

        def ports(self) -> dict[str, dict[str, Any]]:
            return (
                {"api": {"protocol": "tcp", "host": "127.0.0.1", "port": self.raw_api_port}}
                if self.raw_api_port
                else {}
            )

        def take(self, signal: str, writer: str, value: Any) -> None:
            del signal, writer, value
            order.append("take")
            if not self._up:
                raise RuntimeError("take called before start")

        def start(self) -> None:
            env = self.run_options()["environment"]
            seen_env.append(env)
            # Dial the waiting controller's HIL listener so SessionRunner._attach() succeeds.
            with socket.create_connection((env["NEXUS_HOST_HIL"], int(env["NEXUS_PORT_HIL"])), timeout=2.0):
                pass
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0))
            srv.listen(2)
            srv.settimeout(0.05)
            self._api_srv = srv
            self.raw_api_port = int(srv.getsockname()[1])

            def _serve() -> None:
                while not self._stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        return
                    with conn:
                        conn.settimeout(0.5)
                        while not self._stop.is_set():
                            try:
                                data = conn.recv(16)
                            except (TimeoutError, OSError):
                                break
                            if not data:
                                break
                            conn.sendall(data)

            self._thread = threading.Thread(target=_serve, daemon=True)
            self._thread.start()
            self._up = True
            order.append("start")

        def stop(self) -> None:
            self._stop.set()
            if self._api_srv is not None:
                self._api_srv.close()
                self._api_srv = None
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                self._thread = None
            self._up = False

        def alive(self) -> bool:
            return self._up

    imu_prim = sv.prim("Imu", "NexusImuAPI")
    vehicle = sv.vehicle(tmp_path, body=imu_prim)
    with nx.Sim(
        vehicle=vehicle,
        scene=sv.SCENE,
        device="cpu",
        components=[_WaitingCtrl()],
        peers=[_WiredPass2Peer()],
        run_dir=tmp_path / "run_wired",
    ) as sim:
        sim.start()
        sim.step()
        # 1. Start strictly preceded every wired take().
        assert order[0] == "start" and "take" in order
        # 2. IPv6 UDP push proxy preserved its ::1 client host despite omitted host on the raw entry.
        assert seen_env[0]["NEXUS_HOST_IPV6_TELEM"] == "::1"
        assert int(seen_env[0]["NEXUS_PORT_IPV6_TELEM"]) == sim.ports["ipv6_telem"]["port"]
        # 3. Pass-two peer's own faultable TCP port receives a proxy and obeys sim.inject("api", "off").
        peer = next(p for p in sim._orch.peers if isinstance(p, _WiredPass2Peer))
        proxied_api = sim.ports["api"]["port"]
        assert proxied_api != peer.raw_api_port
        with socket.create_connection(("127.0.0.1", proxied_api), timeout=2.0) as cli:
            cli.settimeout(2.0)
            cli.sendall(b"ok")
            assert cli.recv(2) == b"ok"
            sim.inject("api", "off")
            sim.step()
            cli.sendall(b"no")
            cli.settimeout(0.1)
            with pytest.raises(TimeoutError):
                cli.recv(2)


@pytest.mark.usefixtures("warp_cpu")
def test_app_container_clock_duplicates_pin_overrides_and_fake_in_sim(tmp_path: Path, monkeypatch) -> None:
    import nexus_uav as nx
    import nexus_uav._src.build.launch as launch_mod
    from nexus_uav.app_container import AppContainerFake, AppContainerPeer
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.delenv("NEXUS_APP_CONTAINER_REF", raising=False)
    veh = sv.vehicle(tmp_path)

    # clock = "free" rejects rtf != 1; missing image fails; duplicate app declarations fail before any peer starts.
    with pytest.raises(nx.RunError, match="--rtf 1"):
        launch_mod.build_from_launch(
            nx.LaunchConfig.from_dict({"vehicle": veh, "scene": sv.SCENE, "runtime": {"device": "cpu"}}),
            extra_components=[sv.Controller()],
            peer_instances=[AppContainerPeer(image="ubuntu:24.04")],
            run_dir=tmp_path / "run_rtf",
        )
    with pytest.raises(ValueError, match="image"):
        launch_mod.build_from_launch(
            nx.LaunchConfig.from_dict({"vehicle": veh, "scene": sv.SCENE, "runtime": {"device": "cpu", "rtf": 1.0}}),
            extra_components=[sv.Controller()],
            peer_instances=[AppContainerPeer()],
            run_dir=tmp_path / "run_empty",
        )
    for cls, rtf in ((AppContainerPeer, 1.0), (AppContainerFake, 0.0)):
        with pytest.raises(ValueError, match=r"duplicate 'app_container'"):
            launch_mod.build_from_launch(
                nx.LaunchConfig.from_dict(
                    {"vehicle": veh, "scene": sv.SCENE, "runtime": {"device": "cpu", "rtf": rtf}}
                ),
                extra_components=[sv.Controller()],
                peer_instances=[cls(image="ubuntu:24.04"), cls(image="ubuntu:24.04")],
                run_dir=tmp_path / f"run_dup_{cls.__name__}",
            )

    fakes: list[AppContainerFake] = []

    class _SpyFake(AppContainerFake):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            fakes.append(self)

    # Env var, pin file, and peers={} each override AppContainer image cleanly.
    monkeypatch.setenv("NEXUS_APP_CONTAINER_REF", "ghcr.io/example/env:v3")
    with nx.Sim(
        vehicle=veh,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller()],
        peers=[_SpyFake()],
        run_dir=tmp_path / "r1",
    ) as sim:
        sim.start()
        assert fakes[-1].image == "ghcr.io/example/env:v3"
    monkeypatch.delenv("NEXUS_APP_CONTAINER_REF")

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles: {}\nscenes: {}\npins:\n  app_container: ghcr.io/example/file:v4\n"
    )
    monkeypatch.chdir(proj)
    with nx.Sim(
        vehicle=veh,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller()],
        peers=[_SpyFake()],
        run_dir=tmp_path / "r2",
    ) as sim:
        sim.start()
        assert fakes[-1].image == "ghcr.io/example/file:v4"

    with nx.Sim(
        vehicle=veh,
        scene=sv.SCENE,
        device="cpu",
        components=[sv.Controller()],
        peers={"app_container": "ghcr.io/example/override:v9"},
        registry=nx.Registry({"app_container": _SpyFake}),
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


def test_usd_relative_dockerfile_anchoring_and_anonymous_fallback(tmp_path: Path, monkeypatch) -> None:
    """USD-authored relative ``Dockerfile`` paths anchor to the authoring file and fall back to cwd if anonymous."""
    from pxr import Sdf, Usd

    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.peers.app_container import AppContainerPeer

    bdir, odir, cdir = tmp_path / "base", tmp_path / "ov", tmp_path / "cwd"
    for d in (bdir / "b_app", odir / "o_app", cdir / "c_app"):
        d.mkdir(parents=True)
        (d / "Dockerfile").write_text("FROM scratch\n")
    b_usd, o_usd, o_cmd = bdir / "v.usda", odir / "o.usda", odir / "c.usda"
    b_usd.write_text('#usda 1.0\ndef Xform "Q" {\n  def Scope "A" {\n    string nexus:image = "./b_app"\n  }\n}\n')
    sub = f"#usda 1.0\n(\n  subLayers = [@{b_usd.as_posix()}@]\n)\n"
    o_usd.write_text(sub + 'over "Q" {\n  over "A" {\n    string nexus:image = "./o_app"\n  }\n}\n')
    o_cmd.write_text(sub + 'over "Q" {\n  over "A" {\n    string[] nexus:command = ["run"]\n  }\n}\n')
    monkeypatch.chdir(cdir)

    def _from(stage: Any, image: str, veh: Path | None = None, pin: PeerPin | None = None) -> Path | None:
        ctx = BuildContext(
            stage=stage, prim_path="/Q/A", run_dir=tmp_path / "r", vehicle_file=veh and str(veh), pin=pin
        )
        return AppContainerPeer.from_usd(ctx, {"image": image})._image_dir

    for path, img, exp in (
        (b_usd, "./b_app", bdir / "b_app"),
        (o_usd, "./o_app", odir / "o_app"),
        (o_cmd, "./b_app", bdir / "b_app"),
    ):
        assert _from(Usd.Stage.Open(str(path)), img, path) == exp.resolve()
    with pytest.raises(ValueError, match=r"resolved to .*base/c_app.*does not exist"):
        _from(Usd.Stage.Open(str(b_usd)), "./c_app", b_usd)
    anon = Usd.Stage.CreateInMemory()
    anon.DefinePrim("/Q/A", "Scope").CreateAttribute("nexus:image", Sdf.ValueTypeNames.String).Set("./c_app")
    assert _from(anon, "./c_app") == (cdir / "c_app").resolve()
    assert (
        _from(Usd.Stage.Open(str(b_usd)), "./b_app", b_usd, PeerPin(ref="./c_app", source="launch"))
        == (cdir / "c_app").resolve()
    )

    # Catalog-cached file:// vehicles fall back to cwd because their cached copy holds no sibling Dockerfile directory.
    import hashlib

    import nexus_uav as nx
    import nexus_uav._src.build.launch as launch_mod
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.delenv("NEXUS_APP_CONTAINER_REF", raising=False)
    cat_src = tmp_path / "cat_src"
    cat_src.mkdir()
    cat_veh = sv.vehicle(cat_src)
    sha = hashlib.sha256(Path(cat_veh).read_bytes()).hexdigest()
    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text(
        f"vehicles:\n  cat_app:\n    usd: {{url: {Path(cat_veh).as_uri()}, sha256: {sha}}}\nscenes: {{}}\n"
    )
    loop_cat = launch_mod.build_from_launch(
        nx.LaunchConfig.from_dict(
            {
                "vehicle": "cat_app",
                "scene": sv.SCENE,
                "catalog": str(cat_file),
                "runtime": {"device": "cpu", "rtf": 1.0},
            }
        ),
        cache_dir=tmp_path / "cache",
        extra_components=[sv.Controller()],
        peer_instances=[AppContainerPeer(image="./c_app")],
        run_dir=tmp_path / "r_cat",
    )
    try:
        peer_cat = next(p for p in loop_cat._deferred_peers if isinstance(p, AppContainerPeer))
        assert peer_cat._image_dir == (cdir / "c_app").resolve()
    finally:
        loop_cat.close()


@pytest.mark.usefixtures("warp_cpu")
def test_deferred_peer_cancellation_warmup_rejection_port_guards_and_multi_order() -> None:
    """Deferred peers honor stop cancellation, forbid ``warm_up`` and port collisions, and chain in order."""
    from types import SimpleNamespace

    from nexus_uav._src.core.clock import Clock
    from nexus_uav._src.core.interfaces import Component, Stage
    from nexus_uav._src.core.loop import Loop

    def _tcp(port: int) -> dict[str, Any]:
        return {"protocol": "tcp", "host": "127.0.0.1", "port": port}

    class _Ctrl(Component):
        def __init__(self, ports=None, res=None) -> None:
            self._p, self._r = ports or {}, res or {}

        def ports(self):
            return dict(self._p)

        def reserved_ports(self):
            return dict(self._r)

        def stages(self):
            return [Stage("act", "host", lambda t: True)]

    class _Peer:
        clock = "on_request"

        def __init__(self, name, *, static=False, live=None, res=None, on_set=None, on_start=None, ev=None):
            self.name, self.static_ports, self._live, self._res = name, static, live, res or {}
            self._on_set, self._on_start, self._ev = on_set, on_start, ([] if ev is None else ev)
            self.snap, self.started, self.stopped = None, False, False

        def set_peer_ports(self, ports):
            self.snap = ports
            self._ev.append(f"{self.name}:set")
            if self._on_set:
                self._on_set()

        def start(self):
            self._ev.append(f"{self.name}:start")
            self.started = True
            if self._on_start:
                self._on_start()

        def stop(self):
            self._ev.append(f"{self.name}:stop")
            self.stopped = True

        def alive(self):
            return self.started and not self.stopped

        def ports(self):
            return self._live(self) if callable(self._live) else ({} if self._live is None else self._live)

        def reserved_ports(self):
            return dict(self._res)

    def _loop(*, ctrl=None, peers=(), deferred=(), links=None) -> Loop:
        st = [Stage(n, "device", lambda t: None) for n in ("clear", "step", "state")]
        phys = SimpleNamespace(reset=lambda: {"q": 0}, stages=lambda: st)
        return Loop(
            clock=Clock(0.004),
            physics=phys,
            sensors=[],
            controllers=[ctrl or _Ctrl()],
            peers=list(peers),
            deferred_peers=list(deferred),
            links=links,
            max_steps=1,
        )

    class _BadWarm(_Peer):
        def warm_up(self, state):
            del state

    with pytest.raises(ValueError, match=r"set_peer_ports.*warm_up"):
        _loop(deferred=[_BadWarm("bad")])

    # Stop during warm_up (preserving waiting-sensor initial recording), set_peer_ports, ports() check, or start.
    import warp as wp

    from nexus_uav._src.core.signals import Signal
    from nexus_uav._src.recording import Recorder

    ev, ref = [], []
    p_skip = _Peer("skip", ev=ev)
    wlink = SimpleNamespace(warm_up=lambda _s: (ev.append("w"), ref[0].stop()))
    snap_calls: list[int] = []
    snap_stopper = SimpleNamespace(
        name="snap_stop",
        clock="on_request",
        ports=lambda: (snap_calls.append(1), ref[0].stop() if len(snap_calls) >= 2 else None, {})[2],
        stop=lambda: None,
        alive=lambda: True,
    )
    p_set = _Peer("s", ev=ev, on_set=lambda: ref[0].stop())
    p_chk = _Peer("c", ev=ev, static=True, live=lambda _s: (ev.append("c:ports"), ref[0].stop(), {})[2])
    p_a, p_b = _Peer("a", ev=ev, on_start=lambda: ref[0].stop()), _Peer("b", ev=ev)
    for exp, kw in (
        (["w"], {"deferred": [p_skip], "links": {"ovrtx": wlink}}),
        ([], {"peers": [snap_stopper], "deferred": [p_skip]}),
        (["s:set", "s:stop"], {"deferred": [p_set, p_b]}),
        (["c:set", "c:ports", "c:stop"], {"deferred": [p_chk, p_b]}),
        (["a:set", "a:start", "a:stop"], {"deferred": [p_a, p_b]}),
    ):
        ev.clear()
        ref[:] = [_loop(**kw)]
        ref[0].run()
        assert ev == exp
    assert not p_skip.started and not p_chk.started and not p_b.started

    # A peer whose set_peer_ports() raises still gets stop() called during teardown.
    p_boom = _Peer("boom", ev=ev, on_set=lambda: (_ for _ in ()).throw(RuntimeError("bad snapshot")))
    ev.clear()
    with pytest.raises(RuntimeError, match="bad snapshot"):
        _loop(deferred=[p_boom]).run()
    assert ev == ["boom:set", "boom:stop"] and not p_boom.started

    # Stop during warm_up with a waiting sensor still finalizes the committed tick-0 row without launching pass-two.
    class _WaitCam(Component):
        attached = False
        _connected = False

        def connect(self, links):
            del links
            self._connected = True

        def recording_metadata(self):
            assert self._connected
            return {"kind": "cameras", "name": "cam"}

        def stages(self):
            return [Stage("cap", "host", lambda t: None)]

    class _RecCtrl(_Ctrl):
        def __init__(self):
            super().__init__()
            self.sig = Signal("val", wp.float32, shape=(1,))

        def stages(self):
            return [Stage("act", "device", lambda t: None, writes=(self.sig,))]

    sink_rows, sink_stopped = [], []
    sink = SimpleNamespace(
        on_start=lambda **kw: None,
        write_block=lambda h, s, e=None: sink_rows.append((s, e, len(h))),
        on_stop=lambda **kw: sink_stopped.append(True),
        log_frame=lambda *a, **kw: None,
    )
    p_wait = _Peer("w2", ev=ev)
    st = [Stage(n, "device", lambda t: None) for n in ("clear", "step", "state")]
    loop_w = Loop(
        clock=Clock(0.004),
        physics=SimpleNamespace(reset=lambda: {"q": 0}, stages=lambda: st),
        sensors=[_WaitCam()],
        controllers=[_RecCtrl()],
        deferred_peers=[p_wait],
        links={"ovrtx": SimpleNamespace(warm_up=lambda _s: ref[0].stop())},
        recorder=Recorder(),
        sink=sink,
        max_steps=1,
    )
    ref[:] = [loop_w]
    loop_w.run()
    assert not p_wait.started and sink_rows == [(0, None, 1)] and sink_stopped == [True]

    # Pass-two peers can't override or suppress component or pass-one ports; two pass-two peers chain in order.
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv_a,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv_b,
    ):
        for s in (srv, srv_a, srv_b):
            s.bind(("127.0.0.1", 0))
            s.listen(1)
        pa, pb = int(srv_a.getsockname()[1]), int(srv_b.getsockname()[1])
        ctrl = _Ctrl(ports={"stream": _tcp(int(srv.getsockname()[1]))}, res={"ctrl_res": _tcp(62001)})
        p1_map = {"p1_port": {"protocol": "udp", "port": 62004, "faultable": False}}
        p1 = SimpleNamespace(name="p1", clock="on_request", ports=lambda: p1_map, stop=lambda: None, alive=lambda: True)
        ckw, pkw = {"ctrl": ctrl}, {"peers": [p1]}
        sup_s, sup_p = PortMap({}, missing={"stream": "off"}), PortMap({}, missing={"p1_port": "off"})
        for peer, kw, match, started in (
            (_Peer("st", static=True, live={"stream": _tcp(62002)}), ckw, "override component port 'stream'", False),
            (_Peer("res", res={"ctrl_res": _tcp(62009)}), ckw, "override component port 'ctrl_res'", False),
            (
                _Peer("dyn", live=lambda s: {"stream": _tcp(62003)} if s.started else {}),
                ckw,
                "override component port 'stream'",
                True,
            ),
            (_Peer("sup", live=lambda s: sup_s if s.started else {}), ckw, "suppress component port 'stream'", True),
            (_Peer("sup1", static=True, live=sup_p), pkw, "suppress peer port 'p1_port'", False),
        ):
            with pytest.raises(ValueError, match=match):
                _loop(deferred=[peer], **kw).run()
            assert peer.started is started and peer.stopped

        # Dynamic suppression by an earlier deferred peer still fails when a later deferred peer publishes the key.
        p_early_sup = _Peer("es", live=lambda s: PortMap({}, missing={"api_b": "off"}) if s.started else {})
        p_late_pub = _Peer("lp", live=lambda s: {"api_b": _tcp(pb)} if s.started else {})
        with pytest.raises(ValueError, match="suppress peer port 'api_b'"):
            _loop(deferred=[p_early_sup, p_late_pub]).run()
        assert p_early_sup.stopped and p_late_pub.stopped

        ev.clear()
        p2a = _Peer("a", ev=ev, live=lambda s: {"api_a": _tcp(pa)} if s.started else {}, res={"res_a": _tcp(62010)})
        p2b = _Peer("b", ev=ev, live=lambda s: {"api_b": _tcp(pb)} if s.started else {})
        loop_m = _loop(deferred=[p2a, p2b])
        assert loop_m.step() is True and "api_a" not in p2a.snap and "res_a" not in p2a.snap
        assert p2b.snap["api_a"]["port"] == loop_m.ports["api_a"]["port"] != pa
        assert p2b.snap["res_a"]["port"] == 62010 and loop_m.ports["api_b"]["port"] != pb
        loop_m.close()
        assert ev == ["a:set", "a:start", "b:set", "b:start", "b:stop", "a:stop"]


@pytest.mark.usefixtures("warp_cpu")
def test_build_preflight_rejects_deferred_warmup_and_port_collisions_before_pass1_starts(
    tmp_path: Path, monkeypatch
) -> None:
    """Builder preflight rejects pass-two ``warm_up`` and static/reserved port collisions before pass-one starts."""
    import nexus_uav as nx
    import nexus_uav._src.build.launch as launch_mod
    from nexus_uav._src.peers.app_container import AppContainerFake
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    pass1_starts: list[bool] = []

    class _SpyPass1:
        name, clock, static_ports, check_pin = "xrce_agent", "on_request", True, staticmethod(lambda p: p)

        @classmethod
        def from_usd(cls, ctx, attrs):
            del ctx, attrs
            return cls()

        def ports(self):
            return {"xrce": {"protocol": "udp", "port": 62022}}

        def start(self):
            pass1_starts.append(True)

        def stop(self):
            pass

        def alive(self):
            return True

    class _StaticCtrl(sv.Controller):
        static_ports = True

        def ports(self):
            return {"gimbal": {"protocol": "udp", "port": 62020}}

    class _WarmApp(AppContainerFake):
        def warm_up(self, state):
            del state

    class _CollideApp(AppContainerFake):
        def reserved_ports(self):
            return {"gimbal": {"protocol": "udp", "port": 62021}}

    class _SuppressPeerApp(AppContainerFake):
        def ports(self):
            return PortMap({}, missing={"xrce": "off"})

    veh = sv.vehicle(tmp_path)
    launch = nx.LaunchConfig.from_dict({"vehicle": veh, "scene": sv.SCENE, "runtime": {"device": "cpu"}})
    for app_cls, match in (
        (_WarmApp, r"set_peer_ports.*warm_up"),
        (_CollideApp, "override component port 'gimbal'"),
        (_SuppressPeerApp, "suppress peer port 'xrce'"),
    ):
        with pytest.raises(ValueError, match=match):
            launch_mod.build_from_launch(
                launch,
                extra_components=[_StaticCtrl()],
                peer_instances=[_SpyPass1(), app_cls(image="ubuntu:24.04")],
                run_dir=tmp_path / app_cls.__name__,
            )
    assert pass1_starts == []


def test_app_container_relative_dockerfile_preserved_across_local_and_cached_usdz_snapshots(
    tmp_path: Path, monkeypatch
) -> None:
    """``AppContainerPeer`` keeps local ``.usdz`` authoring dirs and falls back to cwd for cached ``.usdz`` archives."""
    import zipfile

    from nexus_uav._src.assets.resolver import StageLayer, sha256_file, stack_layers
    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.peers.app_container import AppContainerPeer
    from nexus_uav._src.usd.reader import open_stage

    def _write_usdz(dst: Path, image_ref: str) -> None:
        with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr(
                "veh.usda",
                '#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n'
                'def Xform "vehicle"\n{\n'
                '    def Scope "App"\n'
                "    {\n"
                f'        string nexus:image = "{image_ref}"\n'
                "    }\n"
                "}\n",
            )

    # 1. Local .usdz beside ./app/Dockerfile resolves relative to /proj even from another cwd, standalone and stacked.
    proj = tmp_path / "proj"
    local_app = proj / "app"
    local_app.mkdir(parents=True)
    (local_app / "Dockerfile").write_text("FROM scratch\n")
    local_usdz = proj / "veh.usdz"
    _write_usdz(local_usdz, "./app")

    ov = tmp_path / "ov.usda"
    ov.write_text('#usda 1.0\nover "vehicle"\n{\n    custom int flag = 1\n}\n')
    cache = tmp_path / "run_cache"
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    standalone_stage = open_stage(local_usdz, cache_dir=cache)
    ctx_standalone = BuildContext(
        stage=standalone_stage,
        prim_path="/vehicle/App",
        run_instance=0,
        run_dir=tmp_path / "run_local",
        cache_dir=cache,
        vehicle_file=str(local_usdz),
    )
    peer_standalone = AppContainerPeer.from_usd(ctx_standalone, {"image": "./app"})
    assert peer_standalone._image_dir == local_app.resolve()

    composed = stack_layers(
        [StageLayer(path=ov, sha256=sha256_file(ov))],
        local_usdz,
        sha256_file(local_usdz),
        cache_dir=cache,
    )
    stacked_stage = open_stage(composed, cache_dir=cache)
    ctx_stacked = BuildContext(
        stage=stacked_stage,
        prim_path="/vehicle/App",
        run_instance=0,
        run_dir=tmp_path / "run_stacked",
        cache_dir=cache,
        vehicle_file=str(composed),
    )
    peer_stacked = AppContainerPeer.from_usd(ctx_stacked, {"image": "./app"})
    assert peer_stacked._image_dir == local_app.resolve()

    # 2. Catalog-cached .usdz inside asset cache resolves ./c_app relative to cwd, never the asset cache folder.
    asset_cache = tmp_path / "asset_cache"
    cached_dir = asset_cache / ("a" * 64)
    cached_dir.mkdir(parents=True)
    cached_usdz = cached_dir / "veh.usdz"
    _write_usdz(cached_usdz, "./c_app")

    cwd_dir = tmp_path / "work_cwd"
    cwd_app = cwd_dir / "c_app"
    cwd_app.mkdir(parents=True)
    (cwd_app / "Dockerfile").write_text("FROM scratch\n")
    monkeypatch.chdir(cwd_dir)

    cached_stage = open_stage(cached_usdz, cache_dir=asset_cache)
    ctx_cached = BuildContext(
        stage=cached_stage,
        prim_path="/vehicle/App",
        run_instance=0,
        run_dir=tmp_path / "run_cached",
        cache_dir=asset_cache,
        vehicle_file=str(cached_usdz),
    )
    peer_cached = AppContainerPeer.from_usd(ctx_cached, {"image": "./c_app"})
    assert peer_cached._image_dir == cwd_app.resolve()


def test_byte_identical_usdz_archives_in_different_dirs_preserve_distinct_authoring_dirs(
    tmp_path: Path, monkeypatch
) -> None:
    """Opening matching ``.usdz`` archives from separate folders in one shared cache keeps each folder's base dir."""
    import zipfile

    from nexus_uav._src.core.context import BuildContext
    from nexus_uav._src.peers.app_container import AppContainerPeer
    from nexus_uav._src.usd.reader import open_stage

    content = (
        '#usda 1.0\n(\n    defaultPrim = "vehicle"\n)\n'
        'def Xform "vehicle"\n{\n'
        '    def Scope "App"\n'
        "    {\n"
        '        string nexus:image = "./app"\n'
        "    }\n"
        "}\n"
    )
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    (dir_a / "app").mkdir(parents=True)
    (dir_b / "app").mkdir(parents=True)
    (dir_a / "app" / "Dockerfile").write_text("FROM scratch\n")
    (dir_b / "app" / "Dockerfile").write_text("FROM scratch\n")

    usdz_a = dir_a / "vehicle.usdz"
    usdz_b = dir_b / "vehicle.usdz"
    with zipfile.ZipFile(usdz_a, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("veh.usda", content)
    usdz_b.write_bytes(usdz_a.read_bytes())

    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    shared_cache = tmp_path / "shared_cache"

    stage_a = open_stage(usdz_a, cache_dir=shared_cache)
    stage_b = open_stage(usdz_b, cache_dir=shared_cache)

    peer_a = AppContainerPeer.from_usd(
        BuildContext(
            stage=stage_a,
            prim_path="/vehicle/App",
            run_instance=0,
            run_dir=tmp_path / "run_a",
            cache_dir=shared_cache,
            vehicle_file=str(usdz_a),
        ),
        {"image": "./app"},
    )
    peer_b = AppContainerPeer.from_usd(
        BuildContext(
            stage=stage_b,
            prim_path="/vehicle/App",
            run_instance=0,
            run_dir=tmp_path / "run_b",
            cache_dir=shared_cache,
            vehicle_file=str(usdz_b),
        ),
        {"image": "./app"},
    )
    assert peer_a._image_dir == (dir_a / "app").resolve()
    assert peer_b._image_dir == (dir_b / "app").resolve()


def test_preset_supplied_app_container_image_anchors_consistently_to_cwd_with_or_without_layers(
    tmp_path: Path, monkeypatch
) -> None:
    """Preset-supplied relative ``image`` paths anchor to the working folder with or without stacked layers."""
    import nexus_uav._src.build.launch as L
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.peers.app_container import AppContainerPeer
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    work_cwd = tmp_path / "work"
    (work_cwd / "app").mkdir(parents=True)
    (work_cwd / "app" / "Dockerfile").write_text("FROM scratch\n")

    vehicles_dir = tmp_path / "vehicles"
    (vehicles_dir / "app").mkdir(parents=True)
    (vehicles_dir / "app" / "Dockerfile").write_text("FROM scratch\n")
    veh = sv.vehicle(vehicles_dir)
    cal = tmp_path / "cal.usda"
    cal.write_text('#usda 1.0\nover "vehicle"\n{\n    custom int cal = 1\n}\n')

    seen_dirs: list[Path | None] = []

    class _SpyAppContainer(AppContainerPeer):
        @classmethod
        def from_usd(cls, ctx, attrs):
            inst = super().from_usd(ctx, attrs)
            seen_dirs.append(inst._image_dir)
            return inst

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    (work_cwd / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  with_app:\n"
        "    runtime: { rtf: 1.0 }\n"
        "    peers:\n"
        "      app_container:\n"
        '        kwargs: { image: "./app" }\n'
    )
    monkeypatch.chdir(work_cwd)
    reg = sv.components(app_container=_SpyAppContainer)

    # 1. Standalone unlayered local vehicle: preset image anchors to work_cwd/app, not vehicles_dir/app.
    L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, preset="with_app", runtime={"device": "cpu"}),
        components=reg,
        extra_components=[sv.Controller()],
        cache_dir=tmp_path / "cache",
        run_dir=tmp_path / "run_plain",
    ).close()
    # 2. Same vehicle with an unrelated calibration layer: preset image still anchors to work_cwd/app.
    L.build_from_launch(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, layers=[str(cal)], preset="with_app", runtime={"device": "cpu"}),
        components=reg,
        extra_components=[sv.Controller()],
        cache_dir=tmp_path / "cache",
        run_dir=tmp_path / "run_layered",
    ).close()

    expected = (work_cwd / "app").resolve()
    assert seen_dirs == [expected, expected]


def test_app_container_parse_env_never_echoes_secret_values(tmp_path: Path) -> None:
    """Invalid ``AppContainerPeer`` ``env`` values fail cleanly without echoing credential values."""
    from nexus_uav._src.peers.app_container import AppContainerPeer

    cases = [
        ([{"API_KEY": "privatevalue"}], "privatevalue"),
        ({"API_KEY": "privatevalue"}, "privatevalue"),
        (["secret_without_equals"], "secret_without_equals"),
        (["1BAD=privatevalue"], "privatevalue"),
        (["GOOD=private\x00value"], "private"),
        (b"API_KEY=privatevalue", "privatevalue"),
    ]
    for bad_env, forbidden in cases:
        with pytest.raises(ValueError) as exc_info:
            AppContainerPeer(image="ubuntu:24.04", env=bad_env, instance=0, log_dir=tmp_path / "run")  # type: ignore[arg-type]
        assert forbidden not in str(exc_info.value)
