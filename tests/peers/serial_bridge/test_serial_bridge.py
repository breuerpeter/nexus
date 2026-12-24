"""Unit and integration tests for :class:`SerialBridge` and :class:`SerialBridgeFake`."""

from __future__ import annotations

import errno
import os
import select
import socket
import threading
import time
import tty

import pytest

from nexus_uav import Registry, Sim
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.peers.serial import SerialLink
from nexus_uav._src.peers.serial_bridge import DEFAULT_PORT, DEFAULT_PORT_NAME, SerialBridge, SerialBridgeFake
from tests.usd import sensor_vehicle as sv


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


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


def test_validation_and_fake_contract() -> None:
    """Reject bad serial wiring, ports, instances, and port names; check ``SerialBridgeFake``."""
    with pytest.raises(ValueError, match="wires no serial line"):
        SerialBridge(serial={})
    with pytest.raises(ValueError, match="one wired serial line"):
        SerialBridge(serial={"a": "/dev/null", "b": "/dev/null"})
    for bad_port in (0, -1, 65536, True):
        with pytest.raises(ValueError, match="port"):
            SerialBridge(port=bad_port, serial={"link": "/dev/null"})
    with pytest.raises(ValueError, match="65535"):
        SerialBridge(port=65530, instance=10, serial={"link": "/dev/null"})
    for bad_name in ("", "   ", 123):
        with pytest.raises(ValueError, match="port_name"):
            SerialBridge(port_name=bad_name, serial={"link": "/dev/null"})  # type: ignore[arg-type]

    bridge = SerialBridge(port=6000, port_name="  radio  ", instance=2, serial={"radio": "/dev/null"}, pin=None)
    assert (bridge.port, bridge.port_name, bridge.line_name, bridge.clock) == (6002, "radio", "radio", "on_request")
    assert bridge.ports() == {"radio": {"protocol": "tcp", "host": "0.0.0.0", "port": 6002}}
    assert (bridge.artifacts(), bridge.alive()) == ({}, False)

    fake = SerialBridgeFake(port=DEFAULT_PORT, port_name="rc", serial={"radio": "/dev/pts/9"})
    assert (fake.port_name, fake.serial_end, fake.alive(), fake.artifacts()) == ("rc", "/dev/pts/9", False, {})
    assert "rc" not in fake.ports()
    fake.start()
    assert fake.alive() is True
    fake.stop()
    fake.stop()
    assert fake.alive() is False


def test_tcp_serial_roundtrip_fanout_reconnect_transient_reset_and_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bridge forwards bidirectionally, fans out to two clients, and survives reconnects and transient resets."""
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

            c1.close()
            time.sleep(0.05)
            os.write(far_fd, b"still-here")
            assert _read_exact(c2, 10) == b"still-here"
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as c3:
                c3.sendall(b"reconnected")
                assert _read_exact(far_fd, 11) == b"reconnected"
                os.write(far_fd, b"pong")
                assert (_read_exact(c2, 4), _read_exact(c3, 4)) == (b"pong", b"pong")

                real_read, injected = os.read, [False]

                def flaky_read(fd: int, n: int) -> bytes:
                    if fd == bridge._pty_fd and not injected[0]:
                        injected[0] = True
                        raise OSError(errno.EIO, "transient reset")
                    return real_read(fd, n)

                monkeypatch.setattr(os, "read", flaky_read)
                os.write(far_fd, b"after-reset")
                assert _read_exact(c3, 11) == b"after-reset" and injected[0] and bridge.alive()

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


@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_sim_integration_with_px4_fake_and_independent_fault_injection(tmp_path, monkeypatch) -> None:
    """``Sim`` wires ``NexusSerialBridgeAPI`` at ``rtf=0``, proxies ``controller``, and faults ``controller`` and ``radio``."""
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
    rc_mav = mavlink.MAVLink(None, srcSystem=255, srcComponent=mavlink.MAV_COMP_ID_MISSIONPLANNER)
    beat = rc_mav.heartbeat_encode(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0).pack(rc_mav)

    def probe_heartbeat(sock: socket.socket, timeout: float = 1.5) -> bool:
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

    with Sim(
        vehicle,
        scene=sv.SCENE,
        device="cpu",
        rtf=0.0,
        registry=Registry({"NexusPx4SitlAPI": Px4Fake}),
        run_dir=tmp_path / "run",
    ) as sim:
        sim.start()
        proxy_port = sim.ports[DEFAULT_PORT_NAME]["port"]
        assert proxy_port != port
        with socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0) as client:
            assert probe_heartbeat(client) is True
            for link_name in ("controller", "radio"):
                sim.inject(link_name, "off")
                assert probe_heartbeat(client, timeout=0.25) is False
                sim.inject(link_name, "ok")
                assert probe_heartbeat(client) is True

    assert [t.name for t in threading.enumerate() if t.name.startswith("serial-bridge-") and t.name not in before] == []
