"""Unit and integration tests for :class:`SerialBridge` and :class:`SerialBridgeFake`."""

from __future__ import annotations

import errno
import os
import select
import socket
import threading
import time
import tty
from typing import ClassVar

import pytest

import nexus_uav._src.peers.serial_bridge.runner as runner_mod
from nexus_uav import Registry, Sim
from nexus_uav._src.peers.companion import GCS_PORT, HTTP_PORT
from nexus_uav._src.peers.companion import runner as companion_runner
from nexus_uav._src.peers.instance import port_free
from nexus_uav._src.peers.px4_sitl import HIL_PORT
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl
from nexus_uav._src.peers.serial import SerialLink
from nexus_uav._src.peers.serial_bridge import (
    DEFAULT_PORT,
    DEFAULT_PORT_NAME,
    RESERVED_PORT_NAMES,
    SerialBridge,
    SerialBridgeFake,
)
from tests.usd import sensor_vehicle as sv


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _free_port_pair() -> int:
    """Return a base port ``p`` (not ``DEFAULT_PORT``) where both ``p`` and ``p + 1`` are free on all interfaces."""
    for _ in range(64):
        p = _free_port()
        if p != DEFAULT_PORT and p < 65534 and port_free("0.0.0.0", p) and port_free("0.0.0.0", p + 1):
            return p
    pytest.fail("could not find two consecutive free TCP ports")


def _read_exact(src: int | socket.socket, count: int, timeout: float = 2.0) -> bytes:
    buf, deadline = bytearray(), time.monotonic() + timeout
    while len(buf) < count and (rem := deadline - time.monotonic()) > 0:
        if isinstance(src, int):
            if not select.select([src], [], [], min(0.05, rem))[0]:
                continue
            chunk = os.read(src, count - len(buf))
        else:
            src.settimeout(min(0.1, rem))
            try:
                chunk = src.recv(count - len(buf))
            except TimeoutError:
                continue
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _probe_heartbeat(sock: socket.socket, mavlink, timeout: float = 1.5) -> bool:
    rc_mav = mavlink.MAVLink(None, srcSystem=255, srcComponent=mavlink.MAV_COMP_ID_MISSIONPLANNER)
    beat = rc_mav.heartbeat_encode(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0).pack(rc_mav)
    parser, deadline = mavlink.MAVLink(None), time.monotonic() + timeout
    sock.sendall(beat)
    while (rem := deadline - time.monotonic()) > 0:
        sock.settimeout(min(0.1, rem))
        try:
            data = sock.recv(4096)
        except TimeoutError:
            continue
        if not data:
            return False
        if any(m.get_type() == "HEARTBEAT" for m in (parser.parse_buffer(data) or [])):
            return True
    return False


@pytest.mark.parametrize("cls", [SerialBridge, SerialBridgeFake])
def test_validation_shared_between_real_and_fake(cls) -> None:
    """Both ``SerialBridge`` and ``SerialBridgeFake`` reject bad wiring, ports, reserved names, and line collisions."""
    with pytest.raises(ValueError, match="wires no serial line"):
        cls(serial={})
    with pytest.raises(ValueError, match="one wired serial line"):
        cls(serial={"a": "/dev/null", "b": "/dev/null"})
    for bad_port in (0, -1, 65536, True):
        with pytest.raises(ValueError, match="port"):
            cls(port=bad_port, serial={"link": "/dev/null"})
    with pytest.raises(ValueError, match="65535"):
        cls(port=65530, instance=10, serial={"link": "/dev/null"})
    for bad_name in ("", "   ", 123):
        with pytest.raises(ValueError, match="port_name"):
            cls(port_name=bad_name, serial={"link": "/dev/null"})
    for reserved in sorted(RESERVED_PORT_NAMES):
        with pytest.raises(ValueError, match="reserved"):
            cls(port_name=reserved, serial={"link": "/dev/null"})
    with pytest.raises(ValueError, match="collides with wired serial line"):
        cls(port_name="radio", serial={"radio": "/dev/null"})

    peer = cls(port=6000, port_name="  rc  ", instance=2, serial={"radio": "/dev/null"}, pin=None)
    assert (peer.port, peer.port_name, peer.line_name, peer.clock) == (6002, "rc", "radio", "on_request")
    assert (peer.artifacts(), peer.alive(), peer.static_ports) == ({}, False, True)
    if cls is SerialBridge:
        assert peer.ports() == {"rc": {"protocol": "tcp", "host": "0.0.0.0", "port": 6002}}
        assert peer.errors() == []
    else:
        assert "rc" not in peer.ports()
        peer.start()
        assert peer.alive() is True
        peer.stop()
        peer.stop()
        assert peer.alive() is False


def test_tcp_serial_roundtrip_fanout_halfclose_resets_and_fair_scheduling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bridge forwards bidirectionally, keeps half-closed clients open, preserves write buffers, and stays fair."""
    link, port = SerialLink("/Vehicle/Radio.nexus:serial:radio"), _free_port()
    bridge = SerialBridge(port=port, serial={"radio": link.ends[0]})
    far_fd = os.open(link.ends[1], os.O_RDWR | os.O_NOCTTY)
    tty.setraw(far_fd)
    before = {t.name for t in threading.enumerate()}
    try:
        assert bridge.instance_free(0) is True
        bridge.start()
        bridge.start()
        assert bridge.alive() is True and bridge.instance_free(0) is False
        with (
            socket.create_connection(("127.0.0.1", port), timeout=2.0) as c1,
            socket.create_connection(("127.0.0.1", port), timeout=2.0) as c2,
        ):
            os.write(far_fd, b"from-autopilot")
            assert (_read_exact(c1, 14), _read_exact(c2, 14)) == (b"from-autopilot", b"from-autopilot")
            c1.sendall(b"rc-1")
            assert _read_exact(far_fd, 4) == b"rc-1"
            c2.sendall(b"rc-2")
            assert _read_exact(far_fd, 4) == b"rc-2"

            # TCP half-close (SHUT_WR): client still receives the full reply from the serial end.
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as half:
                half.sendall(b"half-req")
                half.shutdown(socket.SHUT_WR)
                assert _read_exact(far_fd, 8) == b"half-req"
                time.sleep(0.05)
                os.write(far_fd, b"half-reply")
                assert _read_exact(half, 10) == b"half-reply"
                assert _read_exact(c1, 10) == b"half-reply"
                assert _read_exact(c2, 10) == b"half-reply"

            c1.close()
            time.sleep(0.05)
            os.write(far_fd, b"still-here")
            assert _read_exact(c2, 10) == b"still-here"
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as c3:
                c3.sendall(b"reconnected")
                assert _read_exact(far_fd, 11) == b"reconnected"
                os.write(far_fd, b"pong")
                assert (_read_exact(c2, 4), _read_exact(c3, 4)) == (b"pong", b"pong")

                # Read-side transient reset backs off without killing the bridge thread.
                real_read, read_injected = os.read, [False]

                def flaky_read(fd: int, n: int) -> bytes:
                    if fd == bridge._pty_fd and not read_injected[0]:
                        read_injected[0] = True
                        raise OSError(errno.EIO, "transient read reset")
                    return real_read(fd, n)

                with monkeypatch.context() as mp:
                    mp.setattr(os, "read", flaky_read)
                    os.write(far_fd, b"after-reset")
                    assert _read_exact(c3, 11) == b"after-reset" and read_injected[0] and bridge.alive()

                # Write-side partial write + transient reset preserves all unwritten bytes until recovery.
                real_write, write_step = os.write, [0]

                def flaky_write(fd: int, data: bytes) -> int:
                    if fd == bridge._pty_fd:
                        write_step[0] += 1
                        if write_step[0] == 1:
                            return real_write(fd, data[:4])
                        if write_step[0] == 2:
                            raise OSError(errno.EIO, "transient write reset")
                    return real_write(fd, data)

                with monkeypatch.context() as mp:
                    mp.setattr(os, "write", flaky_write)
                    payload = b"0123456789abcdef"
                    c3.sendall(payload)
                    assert _read_exact(far_fd, len(payload)) == payload
                    assert write_step[0] >= 3 and bridge.alive()

        # Fair round-robin under sustained backpressure: flooding client 1 can't starve client 2.
        bridge.stop()
        with monkeypatch.context() as mp:
            mp.setattr(runner_mod, "_MAX_PTY_BUF", 4096)
            mp.setattr(runner_mod, "_CHUNK", 2048)
            real_write = os.write
            yield_next = [False]

            def slow_write(fd: int, data: bytes) -> int:
                if fd == bridge._pty_fd:
                    if yield_next[0]:
                        yield_next[0] = False
                        raise OSError(errno.EAGAIN, "paced write")
                    yield_next[0] = True
                    return real_write(fd, data[:256])
                return real_write(fd, data)

            mp.setattr(os, "write", slow_write)
            bridge.start()
            stop_flood = threading.Event()
            with (
                socket.create_connection(("127.0.0.1", port), timeout=2.0) as flooder,
                socket.create_connection(("127.0.0.1", port), timeout=2.0) as tagged,
            ):
                flooder.settimeout(0.2)

                def _flood() -> None:
                    while not stop_flood.is_set():
                        try:
                            flooder.sendall(b"A" * 2048)
                        except (TimeoutError, OSError):
                            pass

                t = threading.Thread(target=_flood, daemon=True)
                t.start()
                try:
                    # Wait until flood traffic starts flowing, then send tagged message from client 2.
                    assert _read_exact(far_fd, 256, timeout=2.0)
                    tag = b"<C2-FAIR-CMD>"
                    tagged.sendall(tag)
                    seen = bytearray()
                    deadline = time.monotonic() + 2.0
                    while tag not in seen and (rem := deadline - time.monotonic()) > 0:
                        if select.select([far_fd], [], [], min(0.05, rem))[0]:
                            seen.extend(os.read(far_fd, 4096))
                    assert tag in seen
                finally:
                    stop_flood.set()
                    t.join(timeout=2.0)

        bridge.stop()
        bridge.stop()
        assert bridge.alive() is False and bridge.instance_free(0) is True
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        assert [
            t.name for t in threading.enumerate() if t.name.startswith("serial-bridge-") and t.name not in before
        ] == []
    finally:
        bridge.stop()
        os.close(far_fd)
        link.stop()


def test_start_cleanup_on_bind_and_thread_failures_and_fatal_worker_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Failed bind or thread launch releases all resources cleanly, and fatal worker errors surface in ``errors()``."""
    link = SerialLink("/Vehicle/Radio.nexus:serial:radio")
    far_fd = os.open(link.ends[1], os.O_RDWR | os.O_NOCTTY)
    tty.setraw(far_fd)
    try:
        busy_port = _free_port()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(("0.0.0.0", busy_port))
            holder.listen(1)
            bridge = SerialBridge(port=busy_port, serial={"radio": link.ends[0]})
            with pytest.raises(OSError):
                bridge.start()
            assert (bridge.alive(), bridge._server, bridge._pty_fd, bridge._wake_r, bridge._wake_w) == (
                False,
                None,
                None,
                None,
                None,
            )

        free_port = _free_port()
        bridge2 = SerialBridge(port=free_port, serial={"radio": link.ends[0]})
        with monkeypatch.context() as mp:
            mp.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("thread limit")))
            with pytest.raises(RuntimeError, match="thread limit"):
                bridge2.start()
        assert (bridge2.alive(), bridge2._server, bridge2._pty_fd, bridge2._wake_r, bridge2._wake_w) == (
            False,
            None,
            None,
            None,
            None,
        )
        assert port_free("0.0.0.0", free_port) is True

        bridge3 = SerialBridge(port=free_port, serial={"radio": link.ends[0]})
        bridge3.start()
        try:
            real_read = os.read

            def fatal_read(fd: int, n: int) -> bytes:
                if fd == bridge3._pty_fd:
                    raise OSError(errno.EBADF, "fatal device error")
                return real_read(fd, n)

            monkeypatch.setattr(os, "read", fatal_read)
            os.write(far_fd, b"trigger")
            deadline = time.monotonic() + 2.0
            while bridge3.alive() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert bridge3.alive() is False
            assert bridge3.errors() and "fatal device error" in bridge3.errors()[0]
            assert str(free_port) in bridge3.errors()[0]
        finally:
            bridge3.stop()
    finally:
        os.close(far_fd)
        link.stop()


@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_sim_integration_custom_port_claim_dual_fault_conflicts_and_dynamic_peer(tmp_path, monkeypatch) -> None:
    """``Sim`` probes authored ``nexus:port``, blocks pre-start port conflicts, allows dynamic peers, and faults links."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from pymavlink.dialects.v20 import common as mavlink

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    base_port = _free_port_pair()

    # Preconditions: default port 5890 and PX4 instances 0 and 1 are free, so Sim skips instance 0 solely for base_port.
    assert port_free("0.0.0.0", DEFAULT_PORT) is True
    assert Px4Fake.instance_free(0) is True and Px4Fake.instance_free(1) is True

    radio_prim = (
        'def Scope "Radio" (\n    prepend apiSchemas = ["NexusSerialBridgeAPI"]\n)\n{\n'
        f'    int nexus:port = {base_port}\n    string nexus:portName = "{DEFAULT_PORT_NAME}"\n'
        f"    rel nexus:serial:radio = <{sv.PX4_PRIM}>\n}}\n"
    )
    (tmp_path / "single").mkdir()
    vehicle = sv.vehicle(tmp_path / "single", root=radio_prim, px4=True)
    before = {t.name for t in threading.enumerate()}

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("0.0.0.0", base_port))
        occupied.listen(1)
        with Sim(
            vehicle,
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry({"NexusPx4SitlAPI": Px4Fake}),
            run_dir=tmp_path / "run_custom",
        ) as sim:
            sim.start()
            assert port_free("0.0.0.0", base_port + 1) is False
            assert port_free("0.0.0.0", DEFAULT_PORT) is True
            proxy_port = sim.ports[DEFAULT_PORT_NAME]["port"]
            assert proxy_port != base_port + 1
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0) as client:
                assert _probe_heartbeat(client, mavlink) is True
                for link_name in ("controller", "radio"):
                    sim.inject(link_name, "off")
                    assert _probe_heartbeat(client, mavlink, timeout=0.25) is False
                    sim.inject(link_name, "ok")
                    assert _probe_heartbeat(client, mavlink) is True
                sim.inject("controller", "off")
                sim.inject("radio", "off")
                sim.inject("controller", "ok")
                assert _probe_heartbeat(client, mavlink, timeout=0.25) is False
                sim.inject("radio", "ok")
                assert _probe_heartbeat(client, mavlink) is True

    assert [t.name for t in threading.enumerate() if t.name.startswith("serial-bridge-") and t.name not in before] == []

    class _SpyPx4Fake(Px4Fake):
        starts: ClassVar[int] = 0

        def start(self) -> None:
            type(self).starts += 1
            super().start()

    # 2a. Two bridges sharing portName fail before any peer starts.
    dup_dir = tmp_path / "dup_name"
    dup_dir.mkdir()
    p1, p2 = _free_port(), _free_port()
    two_slots = sv.prim(
        "Px4Sitl",
        "NexusPx4SitlAPI",
        'string nexus:airframe = "astro_max"\nstring[] nexus:serialSlots = ["RadioA=1", "RadioB=2"]',
        kind="Scope",
    )
    dup_root = (
        two_slots
        + '    def Scope "RadioA" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {p1}\n        string nexus:portName = "rc"\n'
        + f"        rel nexus:serial:radio_a = <{sv.PX4_PRIM}>\n    }}\n"
        + '    def Scope "RadioB" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {p2}\n        string nexus:portName = "rc"\n'
        + f"        rel nexus:serial:radio_b = <{sv.PX4_PRIM}>\n    }}\n"
    )
    _SpyPx4Fake.starts = 0
    with (
        pytest.raises(ValueError, match="duplicate port name 'rc'"),
        Sim(
            sv.vehicle(dup_dir, root=dup_root, px4=False),
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry({"NexusPx4SitlAPI": _SpyPx4Fake}),
            run_dir=tmp_path / "run_dup_name",
        ) as sim,
    ):
        sim.start()
    assert _SpyPx4Fake.starts == 0

    # 2b. Two bridges with distinct names sharing the same TCP port fail before any peer starts.
    same_port_dir = tmp_path / "same_port"
    same_port_dir.mkdir()
    same_port_root = (
        two_slots
        + '    def Scope "RadioA" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {DEFAULT_PORT}\n        string nexus:portName = "controller"\n'
        + f"        rel nexus:serial:radio_a = <{sv.PX4_PRIM}>\n    }}\n"
        + '    def Scope "RadioB" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {DEFAULT_PORT}\n        string nexus:portName = "backup"\n'
        + f"        rel nexus:serial:radio_b = <{sv.PX4_PRIM}>\n    }}\n"
    )
    _SpyPx4Fake.starts = 0
    with (
        pytest.raises(ValueError, match=f"tcp {DEFAULT_PORT}.*conflicts"),
        Sim(
            sv.vehicle(same_port_dir, root=same_port_root, px4=False),
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry({"NexusPx4SitlAPI": _SpyPx4Fake}),
            run_dir=tmp_path / "run_same_port",
        ) as sim,
    ):
        sim.start()
    assert _SpyPx4Fake.starts == 0

    # 2c. A bridge configured to Companion's Ground Control Station (GCS) port (5790) fails before either peer starts.
    comp_dir = tmp_path / "comp_conflict"
    comp_dir.mkdir()
    fake_bin = tmp_path / "mavp2p"
    fake_bin.write_text("#!/bin/sh\nexit 0\n")
    fake_bin.chmod(0o755)
    comp_slots = sv.prim(
        "Px4Sitl",
        "NexusPx4SitlAPI",
        'string nexus:airframe = "astro_max"\nstring[] nexus:serialSlots = ["Companion=1", "Radio=2:noforward"]',
        kind="Scope",
    )
    comp_root = (
        comp_slots
        + '    def Scope "Companion" (\n        prepend apiSchemas = ["NexusCompanionAPI"]\n    )\n    {\n'
        + f"        rel nexus:serial:autopilot = <{sv.PX4_PRIM}>\n    }}\n"
        + '    def Scope "Radio" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {GCS_PORT}\n        string nexus:portName = "controller"\n'
        + f"        rel nexus:serial:radio = <{sv.PX4_PRIM}>\n    }}\n"
    )
    _SpyPx4Fake.starts = 0
    with (
        monkeypatch.context() as mp,
        pytest.raises(ValueError, match=f"tcp {GCS_PORT}.*conflicts"),
    ):
        mp.setenv("NEXUS_COMPANION_REF", str(fake_bin))
        with Sim(
            sv.vehicle(comp_dir, root=comp_root, px4=False),
            scene=sv.SCENE,
            device="cpu",
            rtf=1.0,
            registry=Registry({"NexusPx4SitlAPI": _SpyPx4Fake}),
            run_dir=tmp_path / "run_comp_conflict",
        ) as sim:
            sim.start()
    assert _SpyPx4Fake.starts == 0

    # 3. Reserved portName on a vehicle prim fails cleanly at build time.
    res_dir = tmp_path / "reserved"
    res_dir.mkdir()
    res_root = (
        '    def Scope "Radio" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        '        string nexus:portName = "offboard"\n'
        f"        rel nexus:serial:radio = <{sv.PX4_PRIM}>\n    }}\n"
    )
    with (
        pytest.raises(ValueError, match="reserved"),
        Sim(
            sv.vehicle(res_dir, root=res_root, px4=True),
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry({"NexusPx4SitlAPI": Px4Fake}),
            run_dir=tmp_path / "run_res",
        ) as sim,
    ):
        sim.start()

    # 4. Third-party dynamic peer whose ports() raises before start() builds and starts cleanly.
    dyn_dir = tmp_path / "dynamic_peer"
    dyn_dir.mkdir()

    class _DynamicPeer:
        name = "dynamic_radio"
        clock = "on_request"

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls()

        def __init__(self) -> None:
            self._sock: socket.socket | None = None

        def start(self) -> None:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.bind(("127.0.0.1", 0))
            self._sock.listen(1)

        def stop(self) -> None:
            if self._sock is not None:
                self._sock.close()
                self._sock = None

        def alive(self) -> bool:
            return self._sock is not None

        def ports(self) -> dict[str, dict[str, object]]:
            if self._sock is None:
                raise RuntimeError("ports() must not be called before start()")
            return {"dynamic": {"protocol": "tcp", "host": "127.0.0.1", "port": self._sock.getsockname()[1]}}

    dyn_vehicle = sv.vehicle(dyn_dir, root=sv.companion(name="DynRadio"), px4=True)
    with Sim(
        dyn_vehicle,
        scene=sv.SCENE,
        device="cpu",
        rtf=0.0,
        registry=Registry({"NexusPx4SitlAPI": Px4Fake, "StandInPeerAPI": _DynamicPeer}),
        run_dir=tmp_path / "run_dyn",
    ) as sim:
        sim.start()
        assert "dynamic" in sim.ports


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_half_close_idle_reaping_and_client_cap() -> None:
    """Half-closed clients receive delayed replies before reaping, quiet dead peers reap, and excess clients drop."""
    link, port = SerialLink("/Vehicle/Radio.nexus:serial:radio"), _free_port()
    bridge = SerialBridge(port=port, serial={"radio": link.ends[0]})
    bridge._half_close_idle_s = 0.3
    bridge._max_clients = 3
    far_fd = os.open(link.ends[1], os.O_RDWR | os.O_NOCTTY)
    tty.setraw(far_fd)
    try:
        bridge.start()

        # (a) Half-closed client receives delayed replies whose cumulative delay exceeds _half_close_idle_s
        # while each gap stays below it (exercising the idle timer refresh), then reaps once quiet.
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as half:
            half.sendall(b"req")
            half.shutdown(socket.SHUT_WR)
            assert _read_exact(far_fd, 3) == b"req"
            for part in (b"part1", b"part2", b"part3"):
                time.sleep(0.14)
                os.write(far_fd, part)
                assert _read_exact(half, 5) == part
            assert _wait_until(lambda: len(bridge._clients) == 0, timeout=2.0)
            half.settimeout(0.5)
            assert half.recv(64) == b""

        # (b) Client cap drops excess connections cleanly without harming active clients or killing the bridge.
        with (
            socket.create_connection(("127.0.0.1", port), timeout=2.0) as c1,
            socket.create_connection(("127.0.0.1", port), timeout=2.0) as c2,
            socket.create_connection(("127.0.0.1", port), timeout=2.0) as c3,
        ):
            assert _wait_until(lambda: len(bridge._clients) == 3, timeout=1.0)
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as extra:
                extra.settimeout(0.5)
                try:
                    assert extra.recv(64) == b""
                except ConnectionResetError:
                    pass
            assert bridge.alive() is True and len(bridge._clients) == 3
            os.write(far_fd, b"alive")
            assert (_read_exact(c1, 5), _read_exact(c2, 5), _read_exact(c3, 5)) == (b"alive", b"alive", b"alive")

            # When a slot holds an idle read-closed client, a fresh connection reaps it immediately even before timeout.
            bridge._half_close_idle_s = 10.0
            c1.shutdown(socket.SHUT_WR)
            time.sleep(0.03)
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as c4:
                c4.sendall(b"admit")
                assert _read_exact(far_fd, 5) == b"admit"
                assert bridge.alive() is True and len(bridge._clients) == 3
    finally:
        bridge.stop()
        os.close(far_fd)
        link.stop()


@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_repeated_disconnects_under_cut_serial_link_reap_without_leaks(tmp_path, monkeypatch) -> None:
    """Repeated connect/disconnect after cutting ``radio`` reaps half-closed clients with no leaked sockets or threads."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    from pymavlink.dialects.v20 import common as mavlink

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    port = _free_port()
    radio_prim = (
        'def Scope "Radio" (\n    prepend apiSchemas = ["NexusSerialBridgeAPI"]\n)\n{\n'
        f'    int nexus:port = {port}\n    string nexus:portName = "{DEFAULT_PORT_NAME}"\n'
        f"    rel nexus:serial:radio = <{sv.PX4_PRIM}>\n}}\n"
    )
    vehicle = sv.vehicle(tmp_path, root=radio_prim, px4=True)
    before = {t.name for t in threading.enumerate()}
    with Sim(
        vehicle,
        scene=sv.SCENE,
        device="cpu",
        rtf=0.0,
        registry=Registry({"NexusPx4SitlAPI": Px4Fake}),
        run_dir=tmp_path / "run_cut_reap",
    ) as sim:
        sim.start()
        bridges = [p for p in sim._orch.peers if isinstance(p, SerialBridge)]
        assert len(bridges) == 1
        bridge = bridges[0]
        bridge._half_close_idle_s = 0.05
        proxy_port = sim.ports[DEFAULT_PORT_NAME]["port"]
        proxy = sim._orch._port_proxies[DEFAULT_PORT_NAME]

        sim.inject("radio", "off")
        for i in range(6):
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0) as client:
                client.sendall(f"ping-{i}".encode())
                assert _wait_until(
                    lambda: (
                        len(bridge._clients) >= 1
                        and len(proxy._children) >= 1
                        and any(
                            t.name.startswith("port-proxy-controller-")
                            and not t.name.startswith("port-proxy-controller-connect-")
                            for t in threading.enumerate()
                        )
                    ),
                    timeout=2.0,
                )
        assert _wait_until(lambda: len(bridge._clients) == 0, timeout=2.0)
        assert _wait_until(lambda: len(proxy._children) == 0, timeout=2.0)
        assert _wait_until(
            lambda: not [
                t.name
                for t in threading.enumerate()
                if t.name.startswith("port-proxy-controller-") and t.name not in before
            ],
            timeout=2.0,
        )
        assert bridge.alive() is True

        sim.inject("radio", "ok")
        with socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0) as client:
            assert _probe_heartbeat(client, mavlink) is True

    assert [t.name for t in threading.enumerate() if t.name.startswith("serial-bridge-") and t.name not in before] == []


@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_prestart_port_validation_covers_hil_fakes_components_and_required_peers(tmp_path, monkeypatch) -> None:
    """Pre-start port checks block Hardware In The Loop (HIL) collisions without wiping stores, mirror fake bridges, and include required peers."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _SpyPx4Fake(Px4Fake):
        starts: ClassVar[int] = 0

        def start(self) -> None:
            type(self).starts += 1
            super().start()

    # 1a. SerialBridge authored on HIL_PORT (4560) alongside Px4Fake fails before any peer starts.
    hil_dir = tmp_path / "hil_fake"
    hil_dir.mkdir()
    hil_prim = (
        'def Scope "Radio" (\n    prepend apiSchemas = ["NexusSerialBridgeAPI"]\n)\n{\n'
        f'    int nexus:port = {HIL_PORT}\n    string nexus:portName = "{DEFAULT_PORT_NAME}"\n'
        f"    rel nexus:serial:radio = <{sv.PX4_PRIM}>\n}}\n"
    )
    hil_vehicle = sv.vehicle(hil_dir, root=hil_prim, px4=True)
    _SpyPx4Fake.starts = 0
    with (
        pytest.raises(ValueError, match=r"tcp \d+.*conflicts.*'hil'"),
        Sim(
            hil_vehicle,
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry({"NexusPx4SitlAPI": _SpyPx4Fake}),
            run_dir=tmp_path / "run_hil_fake",
        ) as sim,
    ):
        sim.start()
    assert _SpyPx4Fake.starts == 0

    # 1b. Real Px4Sitl with clean=True fails before start and never erases its persisted store.
    px4_tree = tmp_path / "px4_tree"
    px4_tree.mkdir()
    cache_dir = tmp_path / "cache"
    hil_sentinels = []
    for inst in range(4):
        store_dir = cache_dir / "px4_sitl" / "store" / "astro_max" / str(inst)
        store_dir.mkdir(parents=True)
        sentinel = store_dir / "sentinel.txt"
        sentinel.write_text("keep")
        hil_sentinels.append(sentinel)
    px4_starts = [0]

    def _fail_start(self) -> None:
        px4_starts[0] += 1
        raise AssertionError("Px4Sitl.start() must not run on a pre-start port conflict")

    with (
        monkeypatch.context() as mp,
        pytest.raises(ValueError, match=r"tcp \d+.*conflicts.*'hil'"),
    ):
        mp.setenv("NEXUS_CACHE_DIR", str(cache_dir))
        mp.setenv("NEXUS_PX4_BACKEND", "native")
        mp.setenv("NEXUS_PX4_SITL_REF", str(px4_tree))
        mp.setattr(Px4Sitl, "start", _fail_start)
        with Sim(
            hil_vehicle,
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            clean=True,
            run_dir=tmp_path / "run_hil_real",
        ) as sim:
            sim.start()
    assert px4_starts == [0] and all(s.read_text() == "keep" for s in hil_sentinels)

    # 1c. With no Px4Sitl peer (controller-only run), Px4MavlinkController.reserved_ports() still blocks a port 4560 conflict.
    no_px4_dir = tmp_path / "hil_component"
    no_px4_dir.mkdir()
    target_peer = sv.radio()

    class _SpyBridge(SerialBridge):
        starts: ClassVar[int] = 0

        def start(self) -> None:
            type(self).starts += 1
            super().start()

    no_px4_root = (
        sv.companion(name="PeerEnd")
        + '    def Scope "Radio" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {HIL_PORT}\n        string nexus:portName = "{DEFAULT_PORT_NAME}"\n'
        + "        rel nexus:serial:radio = </vehicle/PeerEnd>\n    }\n"
    )
    _SpyBridge.starts = 0
    with (
        pytest.raises(ValueError, match=r"tcp \d+.*conflicts.*'hil'"),
        Sim(
            sv.vehicle(no_px4_dir, root=no_px4_root, px4=False),
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry({"StandInPeerAPI": target_peer, "NexusSerialBridgeAPI": _SpyBridge}),
            run_dir=tmp_path / "run_hil_comp",
        ) as sim,
    ):
        sim.start()
    assert target_peer.events == [] and _SpyBridge.starts == 0

    # 2. Two NexusSerialBridgeAPI prims fail identically under SerialBridgeFake as under real SerialBridge.
    two_slots = sv.prim(
        "Px4Sitl",
        "NexusPx4SitlAPI",
        'string nexus:airframe = "astro_max"\nstring[] nexus:serialSlots = ["RadioA=1", "RadioB=2"]',
        kind="Scope",
    )
    p1, p2 = _free_port(), _free_port()
    dup_fake_dir = tmp_path / "dup_fake_name"
    dup_fake_dir.mkdir()
    dup_fake_root = (
        two_slots
        + '    def Scope "RadioA" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {p1}\n        string nexus:portName = "rc"\n'
        + f"        rel nexus:serial:radio_a = <{sv.PX4_PRIM}>\n    }}\n"
        + '    def Scope "RadioB" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {p2}\n        string nexus:portName = "rc"\n'
        + f"        rel nexus:serial:radio_b = <{sv.PX4_PRIM}>\n    }}\n"
    )
    _SpyPx4Fake.starts = 0
    with (
        pytest.raises(ValueError, match="duplicate port name 'rc'"),
        Sim(
            sv.vehicle(dup_fake_dir, root=dup_fake_root, px4=False),
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry({"NexusPx4SitlAPI": _SpyPx4Fake, "NexusSerialBridgeAPI": SerialBridgeFake}),
            run_dir=tmp_path / "run_dup_fake_name",
        ) as sim,
    ):
        sim.start()
    assert _SpyPx4Fake.starts == 0

    same_fake_dir = tmp_path / "same_fake_port"
    same_fake_dir.mkdir()
    same_fake_root = (
        two_slots
        + '    def Scope "RadioA" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {DEFAULT_PORT}\n        string nexus:portName = "controller"\n'
        + f"        rel nexus:serial:radio_a = <{sv.PX4_PRIM}>\n    }}\n"
        + '    def Scope "RadioB" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {DEFAULT_PORT}\n        string nexus:portName = "backup"\n'
        + f"        rel nexus:serial:radio_b = <{sv.PX4_PRIM}>\n    }}\n"
    )
    _SpyPx4Fake.starts = 0
    with (
        pytest.raises(ValueError, match=r"tcp \d+.*conflicts.*'controller'"),
        Sim(
            sv.vehicle(same_fake_dir, root=same_fake_root, px4=False),
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry({"NexusPx4SitlAPI": _SpyPx4Fake, "NexusSerialBridgeAPI": SerialBridgeFake}),
            run_dir=tmp_path / "run_same_fake_port",
        ) as sim,
    ):
        sim.start()
    assert _SpyPx4Fake.starts == 0

    # 3. A static_ports=True required peer conflicting with a declared SerialBridge fails before either starts.
    req_dir = tmp_path / "req_conflict"
    req_dir.mkdir()
    req_port = _free_port()

    class _SensorNeedingService(sv.StandInSensor):
        requires = ("telemetry_svc",)

    class _StaticRequiredPeer:
        name = "telemetry_svc"
        clock = "on_request"
        static_ports = True
        starts: ClassVar[int] = 0

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(instance=ctx.run_instance)

        def __init__(self, *, instance: int = 0) -> None:
            self.instance = instance

        def ports(self) -> dict[str, dict[str, object]]:
            return {"svc": {"protocol": "tcp", "host": "0.0.0.0", "port": req_port + self.instance}}

        def start(self) -> None:
            type(self).starts += 1

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    req_radio = (
        'def Scope "Radio" (\n    prepend apiSchemas = ["NexusSerialBridgeAPI"]\n)\n{\n'
        f'    int nexus:port = {req_port}\n    string nexus:portName = "{DEFAULT_PORT_NAME}"\n'
        f"    rel nexus:serial:radio = <{sv.PX4_PRIM}>\n}}\n"
    )
    req_vehicle = sv.vehicle(req_dir, sv.prim("SvcSensor", "StandInSensorAPI"), root=req_radio, px4=True)
    _SpyPx4Fake.starts = 0
    _SpyBridge.starts = 0
    _StaticRequiredPeer.starts = 0
    with (
        pytest.raises(ValueError, match=r"port 'svc' \(tcp \d+\) conflicts with /vehicle/Radio port 'controller'"),
        Sim(
            req_vehicle,
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry(
                {
                    "NexusPx4SitlAPI": _SpyPx4Fake,
                    "NexusSerialBridgeAPI": _SpyBridge,
                    "StandInSensorAPI": _SensorNeedingService,
                    "telemetry_svc": _StaticRequiredPeer,
                }
            ),
            run_dir=tmp_path / "run_req_conflict",
        ) as sim,
    ):
        sim.start()
    assert (_SpyPx4Fake.starts, _SpyBridge.starts, _StaticRequiredPeer.starts) == (0, 0, 0)

    # 4. Dual-stack Companion Hypertext Transfer Protocol (HTTP) listener under ::1 conflicts with SerialBridge on 8080.
    if companion_runner._ipv6_dual_stack_supported():
        ds_dir = tmp_path / "dual_stack_http"
        ds_dir.mkdir()
        fake_bin = tmp_path / "mavp2p_ds"
        fake_bin.write_text("#!/bin/sh\nexit 0\n")
        fake_bin.chmod(0o755)
        ds_slots = sv.prim(
            "Px4Sitl",
            "NexusPx4SitlAPI",
            'string nexus:airframe = "astro_max"\nstring[] nexus:serialSlots = ["Companion=1", "Radio=2:noforward"]',
            kind="Scope",
        )
        ds_root = (
            ds_slots
            + '    def Scope "Companion" (\n        prepend apiSchemas = ["NexusCompanionAPI"]\n    )\n    {\n'
            + f"        rel nexus:serial:autopilot = <{sv.PX4_PRIM}>\n    }}\n"
            + '    def Scope "Radio" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
            + f'        int nexus:port = {HTTP_PORT}\n        string nexus:portName = "{DEFAULT_PORT_NAME}"\n'
            + f"        rel nexus:serial:radio = <{sv.PX4_PRIM}>\n    }}\n"
        )
        _SpyPx4Fake.starts = 0
        _SpyBridge.starts = 0
        with (
            monkeypatch.context() as mp,
            pytest.raises(ValueError, match=r"tcp \d+.*conflicts.*'http'"),
        ):
            mp.setenv("NEXUS_COMPANION_REF", str(fake_bin))
            mp.setenv("NEXUS_COMPANION_HOST", "::1")
            with Sim(
                sv.vehicle(ds_dir, root=ds_root, px4=False),
                scene=sv.SCENE,
                device="cpu",
                rtf=1.0,
                registry=Registry({"NexusPx4SitlAPI": _SpyPx4Fake, "NexusSerialBridgeAPI": _SpyBridge}),
                run_dir=tmp_path / "run_dual_stack_http",
            ) as sim:
                sim.start()
        assert (_SpyPx4Fake.starts, _SpyBridge.starts) == (0, 0)

        # Dual-stack Companion reserves under key "http", so SerialBridge named "http_ipv6" or "http_ipv4" on another port succeeds.
        from nexus_uav._src.build.launch import _check_peer_ports
        from nexus_uav._src.peers.pins import PeerPin

        comp_v4 = companion_runner.Companion(
            pin=PeerPin(ref="/bin/true", source="test"),
            instance=0,
            log_dir=tmp_path / "comp_ds_v4",
            serial={"autopilot": "/dev/null"},
            advertise_host="",
        )
        comp_v6 = companion_runner.Companion(
            pin=PeerPin(ref="/bin/true", source="test"),
            instance=0,
            log_dir=tmp_path / "comp_ds_v6",
            serial={"autopilot": "/dev/null"},
            advertise_host="::1",
        )
        assert comp_v4.reserved_ports() == {"http": {"protocol": "tcp", "host": "::", "port": HTTP_PORT}}
        assert comp_v6.reserved_ports() == {"http": {"protocol": "tcp", "host": "0.0.0.0", "port": HTTP_PORT}}
        _check_peer_ports(
            [
                ("/vehicle/Companion", comp_v4),
                (
                    "/vehicle/Radio",
                    SerialBridge(port=DEFAULT_PORT, port_name="http_ipv6", serial={"radio": "/dev/null"}),
                ),
            ]
        )
        _check_peer_ports(
            [
                ("/vehicle/Companion", comp_v6),
                (
                    "/vehicle/Radio",
                    SerialBridge(port=DEFAULT_PORT, port_name="http_ipv4", serial={"radio": "/dev/null"}),
                ),
            ]
        )

    # On IPv4-only hosts without dual-stack IPv6 sockets, Companion emits no bogus dual-stack reservation.
    with monkeypatch.context() as mp:
        mp.setattr(companion_runner, "_ipv6_dual_stack_supported", lambda: False)
        from nexus_uav._src.peers.pins import PeerPin

        comp = companion_runner.Companion(
            pin=PeerPin(ref="/bin/true", source="test"),
            instance=0,
            log_dir=tmp_path / "comp_ipv4_only",
            serial={"autopilot": "/dev/null"},
        )
        assert comp.reserved_ports() == {}

    # 5. Sensor reserved_ports() and static_ports=True ports() both block SerialBridge before peers start or wipe stores.
    sensor_dir = tmp_path / "sensor_reserved"
    sensor_dir.mkdir()
    sensor_cache = tmp_path / "sensor_cache"
    sensor_sentinels = []
    for inst in range(4):
        s_store = sensor_cache / "px4_sitl" / "store" / "astro_max" / str(inst)
        s_store.mkdir(parents=True)
        s_sentinel = s_store / "sentinel.txt"
        s_sentinel.write_text("keep-sensor")
        sensor_sentinels.append(s_sentinel)

    class _PortReservingSensor(sv.StandInSensor):
        @classmethod
        def from_usd(cls, ctx, attrs):
            inst = super().from_usd(ctx, attrs)
            inst._instance = ctx.run_instance
            return inst

        def reserved_ports(self) -> dict[str, dict[str, object]]:
            return {"radar": {"protocol": "tcp", "host": "0.0.0.0", "port": DEFAULT_PORT + self._instance}}

    class _StaticPortSensor(sv.StandInSensor):
        static_ports = True

        @classmethod
        def from_usd(cls, ctx, attrs):
            inst = super().from_usd(ctx, attrs)
            inst._instance = ctx.run_instance
            return inst

        def ports(self) -> dict[str, dict[str, object]]:
            return {"radar_live": {"protocol": "tcp", "host": "0.0.0.0", "port": DEFAULT_PORT + self._instance}}

    sensor_radio = (
        'def Scope "Radio" (\n    prepend apiSchemas = ["NexusSerialBridgeAPI"]\n)\n{\n'
        f'    int nexus:port = {DEFAULT_PORT}\n    string nexus:portName = "{DEFAULT_PORT_NAME}"\n'
        f"    rel nexus:serial:radio = <{sv.PX4_PRIM}>\n}}\n"
    )
    sensor_vehicle = sv.vehicle(sensor_dir, sv.prim("Radar", "StandInSensorAPI"), root=sensor_radio, px4=True)
    for idx, (sensor_cls, key_name) in enumerate(((_PortReservingSensor, "radar"), (_StaticPortSensor, "radar_live"))):
        px4_starts[0] = 0
        _SpyBridge.starts = 0
        with (
            monkeypatch.context() as mp,
            pytest.raises(ValueError, match=rf"tcp \d+.*conflicts.*'{key_name}'"),
        ):
            mp.setenv("NEXUS_CACHE_DIR", str(sensor_cache))
            mp.setenv("NEXUS_PX4_BACKEND", "native")
            mp.setenv("NEXUS_PX4_SITL_REF", str(px4_tree))
            mp.setattr(Px4Sitl, "start", _fail_start)
            with Sim(
                sensor_vehicle,
                scene=sv.SCENE,
                device="cpu",
                rtf=0.0,
                clean=True,
                registry=Registry({"StandInSensorAPI": sensor_cls, "NexusSerialBridgeAPI": _SpyBridge}),
                run_dir=tmp_path / f"run_sensor_{idx}",
            ) as sim:
                sim.start()
        assert (
            px4_starts == [0]
            and _SpyBridge.starts == 0
            and all(s.read_text() == "keep-sensor" for s in sensor_sentinels)
        )

    # 6. Dual-stack peer publishing one key on IPv6 :: and reserving the same key on IPv4 0.0.0.0 collides pre-start.
    dual_dir = tmp_path / "dual_same_key"
    dual_dir.mkdir()
    dual_port = _free_port()

    class _DualStackSameKeyPeer:
        name = "dual_svc"
        clock = "on_request"
        static_ports = True
        starts: ClassVar[int] = 0

        @classmethod
        def from_usd(cls, ctx, attrs):
            return cls(instance=ctx.run_instance)

        def __init__(self, *, instance: int = 0) -> None:
            self.instance = instance

        def ports(self) -> dict[str, dict[str, object]]:
            return {"service": {"protocol": "tcp", "host": "::", "port": dual_port + self.instance}}

        def reserved_ports(self) -> dict[str, dict[str, object]]:
            return {"service": {"protocol": "tcp", "host": "0.0.0.0", "port": dual_port + self.instance}}

        def start(self) -> None:
            type(self).starts += 1

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    dual_root = (
        sv.companion(name="DualSvc")
        + '    def Scope "Radio" (\n        prepend apiSchemas = ["NexusSerialBridgeAPI"]\n    )\n    {\n'
        + f'        int nexus:port = {dual_port}\n        string nexus:portName = "{DEFAULT_PORT_NAME}"\n'
        + f"        rel nexus:serial:radio = <{sv.PX4_PRIM}>\n    }}\n"
    )
    _SpyPx4Fake.starts = 0
    _SpyBridge.starts = 0
    _DualStackSameKeyPeer.starts = 0
    with (
        pytest.raises(ValueError, match=r"tcp \d+.*conflicts.*'service'"),
        Sim(
            sv.vehicle(dual_dir, root=dual_root, px4=True),
            scene=sv.SCENE,
            device="cpu",
            rtf=0.0,
            registry=Registry(
                {
                    "NexusPx4SitlAPI": _SpyPx4Fake,
                    "NexusSerialBridgeAPI": _SpyBridge,
                    "StandInPeerAPI": _DualStackSameKeyPeer,
                }
            ),
            run_dir=tmp_path / "run_dual_same_key",
        ) as sim,
    ):
        sim.start()
    assert (_SpyPx4Fake.starts, _SpyBridge.starts, _DualStackSameKeyPeer.starts) == (0, 0, 0)

    # 7. Peer PortMap._missing suppresses a static_ports=True component's live port pre-start without false conflict.
    from nexus_uav._src.build.launch import _check_peer_ports
    from nexus_uav._src.core.ports import PortMap

    class _StaticOffboardComp:
        static_ports = True

        def ports(self) -> dict[str, dict[str, object]]:
            return {"offboard": {"protocol": "udp", "host": "0.0.0.0", "port": 14540}}

    class _SuppressingPeer:
        static_ports = True

        def ports(self) -> PortMap:
            return PortMap(missing={"offboard": "suppressed by fake"})

    class _ReusingUdpPeer:
        static_ports = True

        def ports(self) -> dict[str, dict[str, object]]:
            return {"custom_udp": {"protocol": "udp", "host": "0.0.0.0", "port": 14540}}

    _check_peer_ports(
        [("/vehicle/Custom", _ReusingUdpPeer()), ("/vehicle/Fake", _SuppressingPeer())],
        components=[("/vehicle/Controller", _StaticOffboardComp())],
    )
