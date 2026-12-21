"""Integration tests for exported ``sim.ports`` socket fault proxies, numeric link degradation recording,
and link fault edge cases (#466, #517).
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

import numpy as np
import pytest
import warp as wp

import nexus_uav as nx
from nexus_uav._src.build.launch import _serial_links
from nexus_uav._src.core import Component, Loop
from nexus_uav._src.core.clock import Clock
from nexus_uav._src.core.components import PeerSpec
from nexus_uav._src.core.interfaces import Stage
from nexus_uav._src.core.schema import PoseTwist
from nexus_uav._src.core.signals import Signal
from nexus_uav._src.peers.relay import LinkFaultRelay
from nexus_uav._src.peers.serial import SerialLink
from nexus_uav._src.recording import Recorder


@wp.kernel
def _noop_pose(out: wp.array(dtype=PoseTwist)):
    p = PoseTwist()
    p.position = wp.vec3(0.0, 0.0, 1.0)
    p.orientation = wp.quat_identity()
    out[0] = p


class _StubPhysics:
    base_body = "body"
    num_envs = 1

    def __init__(self) -> None:
        self.time = Signal("time", wp.float64, shape=(1,))
        self.body = Signal("body/body", PoseTwist, shape=(1,))

    def reset(self):
        return object()

    def stages(self) -> list[Stage]:
        return [
            Stage("clear", "device", lambda _tick: None),
            Stage("step", "device", lambda _tick: None),
            Stage(
                "state",
                "device",
                lambda _tick: wp.launch(_noop_pose, dim=1, inputs=(self.body.buffer,)),
                reads=(self.time,),
                writes=(self.body,),
            ),
        ]


class _NoopController(Component):
    name = "ctrl"

    def __init__(self) -> None:
        self.controls = Signal("controls", wp.float32, shape=(1, 1))

    def stages(self) -> list[Stage]:
        return [Stage("ctrl", "device", lambda _tick: None, writes=(self.controls,))]


class _TcpEchoPeer:
    """Peer owning a real Transmission Control Protocol (TCP) echo server published via ``ports()``."""

    name = "video_peer"
    clock = "stepped"

    def __init__(self, link_name: str = "video", *, host: str = "127.0.0.1", extra_ports: dict | None = None) -> None:
        self._link_name = link_name
        self._host = host
        self._extra_ports = dict(extra_ports or {})
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self._sock.settimeout(0.05)
        self.raw_port: int = self._sock.getsockname()[1]
        self._raw_entry = {"protocol": "tcp", "host": self._host, "port": self.raw_port, "codec": "h264"}
        self._stop = threading.Event()
        self._conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._serve, name="tcp-echo-peer", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self._conns.append(conn)
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        conn.settimeout(0.1)
        try:
            while not self._stop.is_set():
                try:
                    data = conn.recv(65536)
                except TimeoutError:
                    continue
                except OSError:
                    return
                if not data:
                    return
                conn.sendall(data)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def ports(self) -> dict[str, dict]:
        return {self._link_name: self._raw_entry, **self._extra_ports}

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self._sock.close()
        except OSError:
            pass
        for conn in self._conns:
            try:
                conn.close()
            except OSError:
                pass

    def alive(self) -> bool:
        return True


class _UdpEchoPeer:
    """Peer owning a User Datagram Protocol (UDP) server echo socket published via ``ports()``."""

    name = "telemetry_peer"
    clock = "stepped"

    def __init__(self, link_name: str = "telem") -> None:
        self._link_name = link_name
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.settimeout(0.05)
        self.raw_port: int = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, name="udp-echo-peer", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(65536)
            except TimeoutError:
                continue
            except OSError:
                return
            self._sock.sendto(b"echo:" + data, addr)

    def ports(self) -> dict[str, dict]:
        return {self._link_name: {"protocol": "udp", "port": self.raw_port}}

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self._sock.close()
        except OSError:
            pass

    def alive(self) -> bool:
        return True


class _UdpPushPeer:
    """Peer publishing a UDP push link (such as PX4 offboard) and sending datagrams to its raw port."""

    name = "offboard_peer"
    clock = "stepped"

    def __init__(self, link_name: str = "offboard", *, instance: int = 0) -> None:
        self._link_name = link_name
        self._instance = instance
        # Reserve an unused port that the proxy binds during SessionRunner setup.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind(("127.0.0.1", 0))
            self.raw_port = int(probe.getsockname()[1])
        self.sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sender.bind(("127.0.0.1", 0))
        self.sender.settimeout(2.0)

    def push(self, payload: bytes) -> None:
        self.sender.sendto(payload, ("127.0.0.1", self.raw_port))

    def ports(self) -> dict[str, dict]:
        return {
            self._link_name: {
                "protocol": "udp",
                "port": self.raw_port,
                "system_id": self._instance + 1,
                "direction": "push",
                "instance": self._instance,
            }
        }

    def start(self) -> None:
        pass

    def stop(self) -> None:
        try:
            self.sender.close()
        except OSError:
            pass

    def alive(self) -> bool:
        return True


def _recv_exact(sock: socket.socket, n: int, timeout: float = 2.0) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while len(buf) < n and time.monotonic() < deadline:
        sock.settimeout(max(0.01, deadline - time.monotonic()))
        chunk = sock.recv(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


@pytest.mark.usefixtures("warp_cpu")
def test_exported_ports_proxies_tcp_udp_server_udp_push_and_numeric_recording() -> None:
    """``sim.ports`` stays side-effect-free pre-start, wraps TCP, UDP server, and UDP push links on start,
    skips ``hil`` / ``faultable=False`` / non-socket protocols, and records numeric degradation parameters.
    """
    tcp_peer = _TcpEchoPeer(
        "video",
        host="0.0.0.0",
        extra_ports={
            "hil": {"protocol": "tcp", "port": 4560},
            "diag": {"protocol": "tcp", "port": 9101, "faultable": False},
            "viewer": {"protocol": "grpc", "port": 9876},
        },
    )
    udp_peer = _UdpEchoPeer("telem")
    push_peer = _UdpPushPeer("offboard", instance=2)

    loop = Loop(
        clock=Clock(dt=0.1),
        physics=_StubPhysics(),
        sensors=[],
        controllers=[_NoopController()],
        peers=[tcp_peer, udp_peer, push_peer],
        recorder=Recorder(),
    )
    with nx.Sim._from_loop(loop) as sim:
        # Before start(), sim.ports returns raw ports with zero proxies started.
        raw_ports = sim.ports
        assert raw_ports["video"]["port"] == tcp_peer.raw_port
        assert raw_ports["telem"]["port"] == udp_peer.raw_port
        assert raw_ports["offboard"]["port"] == push_peer.raw_port
        assert loop._port_proxies == {}

        sim.start()

        # After start(), the run proxies faultable links while hil, faultable=False, and grpc stay untouched.
        live_ports = sim.ports
        assert live_ports["video"]["port"] != tcp_peer.raw_port
        assert live_ports["video"]["codec"] == "h264"
        assert tcp_peer._raw_entry["port"] == tcp_peer.raw_port  # raw dict untouched
        assert live_ports["telem"]["port"] != udp_peer.raw_port
        assert live_ports["offboard"]["port"] != push_peer.raw_port
        assert live_ports["offboard"]["system_id"] == 3
        assert live_ports["offboard"]["instance"] == 2
        assert live_ports["offboard"]["direction"] == "push"
        assert live_ports["hil"]["port"] == 4560
        assert live_ports["diag"]["port"] == 9101
        assert live_ports["viewer"]["port"] == 9876
        for skipped in ("hil", "diag", "viewer"):
            with pytest.raises(KeyError):
                sim.inject(skipped, "off")

        # 1. TCP link ("video"): forwards, rate-limits, delays, rejects loss>0, cuts mid-stream, restores.
        tcp_cli = socket.create_connection(("127.0.0.1", live_ports["video"]["port"]), timeout=2.0)
        udp_cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        offboard_cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            udp_cli.settimeout(2.0)
            offboard_cli.bind(("127.0.0.1", live_ports["offboard"]["port"]))
            offboard_cli.settimeout(2.0)

            tcp_cli.sendall(b"frame0")
            assert _recv_exact(tcp_cli, 6) == b"frame0"

            with pytest.raises(ValueError, match="stream link"):
                sim.inject("video", "degrade", loss=0.2)

            sim.inject("video", "degrade", rate_kbps=800.0, delay_ms=60.0)
            sim.step()
            t0 = time.monotonic()
            tcp_cli.sendall(b"frame1")
            assert _recv_exact(tcp_cli, 6) == b"frame1"
            assert time.monotonic() - t0 >= 0.09

            sim.inject("video", "off")
            sim.step()
            tcp_cli.sendall(b"dropped")
            tcp_cli.settimeout(0.12)
            with pytest.raises(TimeoutError):
                tcp_cli.recv(64)

            sim.inject("video", "ok")
            sim.step()
            tcp_cli.sendall(b"frame2")
            assert _recv_exact(tcp_cli, 6) == b"frame2"

            # 2. UDP server link ("telem"): forwards, drops at loss=1.0, restores.
            udp_cli.sendto(b"ping", ("127.0.0.1", live_ports["telem"]["port"]))
            assert udp_cli.recvfrom(64)[0] == b"echo:ping"
            sim.inject("telem", "degrade", delay_ms=40.0, loss=1.0, rate_kbps=256.0)
            sim.step()
            udp_cli.sendto(b"lost", ("127.0.0.1", live_ports["telem"]["port"]))
            udp_cli.settimeout(0.12)
            with pytest.raises(TimeoutError):
                udp_cli.recvfrom(64)
            sim.inject("telem", "ok")
            sim.step()
            udp_cli.settimeout(2.0)
            udp_cli.sendto(b"back", ("127.0.0.1", live_ports["telem"]["port"]))
            assert udp_cli.recvfrom(64)[0] == b"echo:back"

            # 3. UDP push link ("offboard"): peer pushes to raw_port, client binds published_port, replies route back.
            push_peer.push(b"hb-live")
            got_hb, reply_addr = offboard_cli.recvfrom(64)
            assert got_hb == b"hb-live"
            offboard_cli.sendto(b"arm-cmd", reply_addr)
            assert push_peer.sender.recvfrom(64)[0] == b"arm-cmd"

            sim.inject("offboard", "off")
            sim.step()
            push_peer.push(b"hb-cut")
            offboard_cli.settimeout(0.12)
            with pytest.raises(TimeoutError):
                offboard_cli.recvfrom(64)

            sim.inject("offboard", "degrade", delay_ms=50.0, loss=0.0, rate_kbps=400.0)
            sim.step()
            offboard_cli.settimeout(2.0)
            t1 = time.monotonic()
            push_peer.push(b"hb-slow")
            assert offboard_cli.recvfrom(64)[0] == b"hb-slow"
            assert time.monotonic() - t1 >= 0.035

            sim.inject("offboard", "ok")
            sim.step()
        finally:
            tcp_cli.close()
            udp_cli.close()
            offboard_cli.close()

        # Verify recorded mode codes and numeric degradation histories are row-aligned from tick 0.
        n_body = len(sim["vehicle/body/body"].history())
        modes = sim["faults/links"].history()
        delays = sim["faults/link_delay_ms"].history()
        losses = sim["faults/link_loss"].history()
        rates = sim["faults/link_rate_kbps"].history()
        assert len(modes) == len(delays) == len(losses) == len(rates) == n_body

        # Pre-fault tick 0 holds zeros across all fault histories.
        assert int(modes["video"][0]) == 0
        assert float(delays["video"][0]) == 0.0
        assert float(losses["video"][0]) == 0.0
        assert float(rates["video"][0]) == 0.0

        # Video: degrade(delay=60, rate=800) -> off -> ok
        assert np.any(np.isclose(delays["video"], 60.0))
        assert np.any(np.isclose(rates["video"], 800.0))
        assert float(delays["video"][-1]) == 0.0
        assert float(rates["video"][-1]) == 0.0

        # Telem: degrade(delay=40, loss=1.0, rate=256) -> ok
        assert np.any(np.isclose(delays["telem"], 40.0))
        assert np.any(np.isclose(losses["telem"], 1.0))
        assert np.any(np.isclose(rates["telem"], 256.0))
        assert float(losses["telem"][-1]) == 0.0

        # Offboard: off -> degrade(delay=50, rate=400) -> ok
        assert 1 in list(modes["offboard"])
        assert np.any(np.isclose(delays["offboard"], 50.0))
        assert np.any(np.isclose(rates["offboard"], 400.0))
        assert float(delays["offboard"][-1]) == 0.0
        assert float(rates["offboard"][-1]) == 0.0

    # Teardown stops and clears all proxies.
    assert loop._port_proxies == {}


@pytest.mark.gpu
def test_cuda_port_proxy_and_numeric_degradation_recording() -> None:
    """On CUDA, link fault mode codes and numeric degradation parameters record accurately after graph re-capture."""
    peer = _UdpEchoPeer("radio")
    with wp.ScopedDevice("cuda"):
        loop = Loop(
            clock=Clock(dt=0.1),
            physics=_StubPhysics(),
            sensors=[],
            controllers=[_NoopController()],
            peers=[peer],
            recorder=Recorder(),
        )
        with nx.Sim._from_loop(loop) as sim:
            sim.start()
            assert sim._orch.engine.captured
            sim.step()
            sim.inject("radio", "degrade", delay_ms=125.0, loss=0.25, rate_kbps=512.0)
            sim.step()
            sim.inject("radio", "off")
            sim.step()
            sim.inject("radio", "ok")
            sim.step()

            modes = list(sim["faults/links"].history()["radio"])
            delays = list(sim["faults/link_delay_ms"].history()["radio"])
            losses = list(sim["faults/link_loss"].history()["radio"])
            rates = list(sim["faults/link_rate_kbps"].history()["radio"])
            assert modes[-4:] == [0, 2, 1, 0]
            assert delays[-4:] == pytest.approx([0.0, 125.0, 0.0, 0.0], abs=1e-4)
            assert losses[-4:] == pytest.approx([0.0, 0.25, 0.0, 0.0], abs=1e-4)
            assert rates[-4:] == pytest.approx([0.0, 512.0, 0.0, 0.0], abs=1e-4)


@pytest.mark.usefixtures("warp_cpu")
def test_setup_port_proxy_failure_stops_earlier_proxies_cleanly() -> None:
    """If setting up a later port proxy fails (for example, UDP bind conflict), earlier proxies still stop."""
    tcp_peer = _TcpEchoPeer("video")
    blocker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    blocker.bind(("127.0.0.1", 0))
    busy_port = blocker.getsockname()[1]

    class _ConflictingPushPeer:
        name = "busy_push"
        clock = "stepped"

        def ports(self) -> dict[str, dict]:
            return {"busy": {"protocol": "udp", "host": "127.0.0.1", "port": busy_port, "direction": "push"}}

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    try:
        loop = Loop(
            clock=Clock(dt=0.1),
            physics=_StubPhysics(),
            sensors=[],
            controllers=[_NoopController()],
            peers=[tcp_peer, _ConflictingPushPeer()],
            recorder=Recorder(),
        )
        with nx.Sim._from_loop(loop) as sim:
            with pytest.raises(OSError):
                sim.start()
        assert loop._port_proxies == {}
        assert loop._proxied_ports == {}
    finally:
        blocker.close()


@pytest.mark.usefixtures("warp_cpu")
def test_rerun_sink_records_distinct_tabs_for_link_fault_numeric_histories(tmp_path) -> None:
    """``RerunRecordingSink`` writes all four link fault histories and gives each a distinct tab under ``Faults``."""
    pytest.importorskip("rerun")
    from rerun.chunk import RrdReader

    from nexus_uav._src.logging.rerun_logging import RerunRecordingSink, _recording_tabs

    rrd_path = tmp_path / "link_faults.rrd"
    sink = RerunRecordingSink(record_to_rrd=str(rrd_path), serve=False)
    peer = _UdpEchoPeer("radio")
    loop = Loop(
        clock=Clock(dt=0.1),
        physics=_StubPhysics(),
        sensors=[],
        controllers=[_NoopController()],
        peers=[peer],
        recorder=Recorder(staging=4),
        sink=sink,
    )
    with nx.Sim._from_loop(loop) as sim:
        sim.start()
        sim.step()
        sim.inject("radio", "degrade", delay_ms=75.0, loss=0.1, rate_kbps=300.0)
        sim.step()
        sim.inject("radio", "ok")
        sim.step()
        total_rows = len(sim["faults/links"].history())

    assert sink._recording is not None
    for key in ("faults/links", "faults/link_delay_ms", "faults/link_loss", "faults/link_rate_kbps"):
        assert key in sink._recording
    tabs = _recording_tabs(sink._recording, {})
    fault_group = next(tab for tab in tabs if getattr(tab, "name", None) == "Faults")
    tab_names = {getattr(child, "name", None) for child in fault_group.contents}
    assert {"links", "link_delay_ms", "link_loss", "link_rate_kbps"}.issubset(tab_names)

    for key in ("faults/links", "faults/link_delay_ms", "faults/link_loss", "faults/link_rate_kbps"):
        entity = f"/sim/{key}/radio"
        written = sum(
            chunk.num_rows
            for chunk in RrdReader(str(rrd_path)).stream()
            if chunk.entity_path == entity and not chunk.is_static
        )
        assert written == total_rows


@pytest.mark.usefixtures("warp_cpu")
def test_round3_polish_serial_suffix_atomic_rollback_non_serial_relay_width_rollback_and_midrun_collision(
    monkeypatch,
) -> None:
    """Covers all #517 Round-3 review items:
    1. Multi-segment ``nexus:serial:`` suffixes preserved by ``SerialLink`` and ``launch._serial_links``.
    2. Atomic relay/recorder mutation in ``SessionRunner.inject`` (relay failure and record failure both roll back).
    3. ``_fault_link_registry`` unwraps ``.relay`` only for ``SerialLink`` instances, not arbitrary objects.
    4. First-fault rollback in ``TickEngine.record_link_fault`` clears widths so retries pick up new link counts.
    5. Mid-run colliding link names give both owners callable disambiguation aliases in ``aliases`` and ``ambiguous``.
    """
    # 1. Multi-segment nexus:serial: suffix preservation.
    direct = SerialLink("/vehicle/Companion.nexus:serial:bus.0:tx")
    try:
        assert direct.link_name == "bus.0:tx"
        assert "bus.0:tx" in direct.fault_links()
        assert "/vehicle/Companion.nexus:serial:bus.0:tx" in direct.fault_links()
    finally:
        direct.stop()

    declared = [
        PeerSpec("/vehicle/CompA", "StandInPeerAPI", object, {}),
        PeerSpec("/vehicle/Px4", "NexusPx4SitlAPI", object, {}),
    ]
    built_links, _ends = _serial_links(declared, {"/vehicle/CompA": {"bus:main.0": "/vehicle/Px4"}})
    try:
        assert built_links[0].link_name == "bus:main.0"
        assert "bus:main.0" in built_links[0].fault_links()
    finally:
        for link in built_links:
            link.stop()

    # 2 & 3. An arbitrary object with a .relay attribute stays unwrapped, and failing mutations never diverge.
    class _ArbitraryWithRelayAttr:
        is_stream = False

        def __init__(self) -> None:
            self.relay = "not-a-relay-object"
            self.is_cut = False
            self.delay_ms = 0.0
            self.drop_rate = 0.0
            self.rate_kbps: float | None = None
            self.fail_on_rate = False

        def cut(self) -> None:
            self.is_cut = True

        def restore(self) -> None:
            self.is_cut = False

        def set_delay_ms(self, ms: float) -> None:
            self.delay_ms = ms

        def set_drop_rate(self, rate: float) -> None:
            self.drop_rate = rate

        def set_rate_kbps(self, kbps: float | None) -> None:
            if self.fail_on_rate:
                raise RuntimeError("relay rejected rate change")
            self.rate_kbps = kbps

    custom = _ArbitraryWithRelayAttr()

    class _DynamicPeer:
        name = "dyn"
        clock = "stepped"

        def __init__(self) -> None:
            self.uart_a = LinkFaultRelay(name="uart-a")
            self.uart_b = LinkFaultRelay(name="uart-b")
            self.extra_a = LinkFaultRelay(name="extra-a")
            self.expose_extra = False
            self.expose_colliding_uart = False

        def start(self) -> None:
            pass

        def stop(self) -> None:
            self.uart_a.stop()
            self.uart_b.stop()
            self.extra_a.stop()

        def alive(self) -> bool:
            return True

        def fault_links(self) -> dict[str, Any]:
            out: dict[str, Any] = {"uart": self.uart_a}
            if self.expose_extra:
                out["extra"] = self.extra_a
            return out

    class _SecondCollidingPeer:
        name = "dyn2"
        clock = "stepped"

        def __init__(self, parent: _DynamicPeer) -> None:
            self._parent = parent

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

        def fault_links(self) -> dict[str, Any]:
            if self._parent.expose_colliding_uart:
                return {"uart": self._parent.uart_b}
            return {}

    dyn = _DynamicPeer()
    dyn2 = _SecondCollidingPeer(dyn)
    loop = Loop(
        clock=Clock(dt=0.1),
        physics=_StubPhysics(),
        sensors=[],
        controllers=[_NoopController()],
        peers=[dyn, dyn2],
        fault_links={"custom": custom},
        recorder=Recorder(),
    )
    with nx.Sim._from_loop(loop) as sim:
        sim.start()

        # 4. First-fault failure rolls back _link_modes + numeric buffers so retry with wider link set succeeds.
        orig_capture = loop.engine._capture_segments

        def _fail_capture(*args, **kwargs):
            raise RuntimeError("capture failed on first link fault")

        monkeypatch.setattr(loop.engine, "_capture_segments", _fail_capture)
        with pytest.raises(RuntimeError, match="capture failed"):
            sim.inject("custom", "degrade", delay_ms=25.0, rate_kbps=100.0)
        # Both the relay and the engine buffers/recorder roll back cleanly.
        assert custom.delay_ms == 0.0
        assert custom.rate_kbps is None
        assert custom.is_cut is False
        assert loop.engine._link_modes is None
        assert loop.engine._host_link_modes is None
        assert loop.engine._link_delay_ms is None
        assert "faults/links" not in sim
        assert "faults/link_delay_ms" not in sim
        monkeypatch.setattr(loop.engine, "_capture_segments", orig_capture)

        # Now add another link BEFORE retrying first fault -> new width must include "extra"!
        dyn.expose_extra = True
        sim.inject("custom", "degrade", delay_ms=25.0, loss=0.2, rate_kbps=100.0)
        sim.inject("extra", "degrade", delay_ms=10.0)
        sim.step()
        assert custom.delay_ms == pytest.approx(25.0)
        assert custom.drop_rate == pytest.approx(0.2)
        assert custom.rate_kbps == pytest.approx(100.0)
        # Both custom and extra land in the primary faults/links schema (no stale width from the failed try).
        assert "extra" in sim["faults/links"].history().dtype.names
        assert float(sim["faults/link_delay_ms"].history()["extra"][-1]) == pytest.approx(10.0)

        # 2. Relay mutation error mid-inject rolls back earlier relay mutations and never updates recorded state.
        custom.fail_on_rate = True
        with pytest.raises(RuntimeError, match="relay rejected rate change"):
            sim.inject("custom", "degrade", delay_ms=99.0, loss=0.9, rate_kbps=50.0)
        custom.fail_on_rate = False
        assert custom.delay_ms == pytest.approx(25.0)
        assert custom.drop_rate == pytest.approx(0.2)
        assert custom.rate_kbps == pytest.approx(100.0)
        sim.step()
        assert float(sim["faults/link_delay_ms"].history()["custom"][-1]) == pytest.approx(25.0)
        assert float(sim["faults/link_loss"].history()["custom"][-1]) == pytest.approx(0.2)
        assert float(sim["faults/link_rate_kbps"].history()["custom"][-1]) == pytest.approx(100.0)

        # 5. Mid-run colliding link name: "uart" was canonical for dyn.uart_a; now dyn2 exposes "uart" for uart_b.
        dyn.expose_colliding_uart = True
        with pytest.raises(ValueError, match="ambiguous link name 'uart'") as exc_info:
            sim.inject("uart", "off")
        aliases, _canonical, ambiguous = loop._fault_link_registry()
        suggested = ambiguous["uart"]
        assert len(suggested) == 2
        assert len(set(suggested)) == 2
        assert "uart" not in suggested
        for alias in suggested:
            assert alias in aliases
            assert alias in str(exc_info.value)

        # Both suggested aliases are directly callable and control their distinct relays.
        alias_a, alias_b = suggested
        sim.inject(alias_a, "degrade", delay_ms=33.0)
        sim.inject(alias_b, "degrade", delay_ms=44.0, rate_kbps=200.0)
        sim.step()
        assert dyn.uart_a.delay_ms == pytest.approx(33.0)
        assert dyn.uart_b.delay_ms == pytest.approx(44.0)
        assert dyn.uart_b.rate_kbps == pytest.approx(200.0)

        # Late dynamic link uart_b recorded numeric degradation in its *_extra_<slot> histories.
        slot_b = aliases[alias_b][1]
        assert int(sim[f"faults/links_extra_{slot_b}"].history()[alias_b][-1]) == 2
        assert float(sim[f"faults/link_delay_ms_extra_{slot_b}"].history()[alias_b][-1]) == pytest.approx(44.0)
        assert float(sim[f"faults/link_rate_kbps_extra_{slot_b}"].history()[alias_b][-1]) == pytest.approx(200.0)
        # Slot 0's canonical column "uart" stayed stable for uart_a.
        assert float(sim["faults/link_delay_ms"].history()["uart"][-1]) == pytest.approx(33.0)


def test_px4_replay_reads_explicit_instance_even_when_offboard_port_is_proxied(tmp_path, monkeypatch) -> None:
    """``replay.fly`` reads ``link['instance']`` when present instead of subtracting ``OFFBOARD_PORT`` from a proxied port."""
    import cyclonedds.domain
    import cyclonedds.pub
    import cyclonedds.topic

    from nexus_uav._src.peers.px4_sitl import replay as replay_mod
    from tests.peers.px4_sitl import ulog_file

    written: list[str] = []

    class _Topic:
        def __init__(self, participant, name, kind):
            self.name = name

    class _Writer:
        def __init__(self, participant, topic):
            self.topic = topic.name

        def get_matched_subscriptions(self):
            return [object()]

        def write(self, _message):
            written.append(self.topic)

    class _Run:
        def __init__(self) -> None:
            self.time = 0.0
            # Rewritten ephemeral port (51234 != 14542), explicit instance=2.
            self.ports = {"offboard": {"protocol": "udp", "port": 51234, "system_id": 3, "instance": 2}}

        def step(self) -> bool:
            self.time += 0.5
            return self.time < 3.0

    monkeypatch.setattr(cyclonedds.domain, "DomainParticipant", lambda domain: object())
    monkeypatch.setattr(cyclonedds.pub, "DataWriter", _Writer)
    monkeypatch.setattr(cyclonedds.topic, "Topic", _Topic)
    monkeypatch.setattr(replay_mod, "_message_type", lambda tree, name: name)
    monkeypatch.setattr(replay_mod, "versions", lambda tree: dict.fromkeys(replay_mod._MESSAGES, 0))
    monkeypatch.setattr(replay_mod, "_message", lambda kind, values: values)
    monkeypatch.setattr(replay_mod, "_MATCH_HOLD_S", 0.0)

    cmd_schema = [
        ("uint64_t", "timestamp"),
        ("float", "param1"),
        ("uint32_t", "command"),
        ("uint8_t", "target_system"),
        ("uint8_t", "source_system"),
        ("bool", "from_external"),
    ]
    log = replay_mod.read(
        ulog_file.write(
            tmp_path / "proxied.ulg",
            topics={"vehicle_command": (cmd_schema, [(1_000_000, 1.0, 176, 1, 255, True)])},
        )
    )
    replay_mod.fly(_Run(), log, tmp_path)
    assert written == ["rt/px4_2/fmu/in/vehicle_command"]


@pytest.mark.usefixtures("warp_cpu")
def test_port_proxy_host_rewrite_defensive_copies_and_udp_push_reserved_ports(monkeypatch) -> None:
    """``sim.ports`` rewrites specific hosts to the proxy bind or client host while preserving wildcards,
    returns defensive copies pre- and post-start, leaves non-mapping entries intact, and picks UDP push
    client ports outside reserved sibling raw ports.
    """
    from nexus_uav._src.core import loop as loop_mod

    class _BoundTcpEchoPeer(_TcpEchoPeer):
        name = "tcp_bound"

        def __init__(self, link_name: str, bind_host: str, advertised_host: str | None = None) -> None:
            self._link_name = link_name
            self._host = advertised_host if advertised_host is not None else bind_host
            self._extra_ports = {}
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.bind((bind_host, 0))
            self._sock.listen(16)
            self._sock.settimeout(0.05)
            self.raw_port = int(self._sock.getsockname()[1])
            self._raw_entry = {"protocol": "tcp", "host": self._host, "port": self.raw_port}
            self._stop = threading.Event()
            self._conns = []
            self._thread = threading.Thread(target=self._serve, name=f"tcp-echo-{link_name}", daemon=True)
            self._thread.start()

    class _BoundUdpEchoPeer(_UdpEchoPeer):
        name = "udp_bound"

        def __init__(self, link_name: str, bind_host: str, *, include_host: bool = True) -> None:
            self._link_name = link_name
            self._include_host = include_host
            self._bind_host = bind_host
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.bind((bind_host, 0))
            self._sock.settimeout(0.05)
            self.raw_port = int(self._sock.getsockname()[1])
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._serve, name=f"udp-echo-{link_name}", daemon=True)
            self._thread.start()

        def ports(self) -> dict[str, Any]:
            entry: dict[str, Any] = {"protocol": "udp", "port": self.raw_port}
            if self._include_host:
                entry["host"] = self._bind_host
            return {self._link_name: entry}

    class _BoundUdpPushPeer(_UdpPushPeer):
        name = "push_bound"

        def __init__(self, link_name: str, bind_host: str) -> None:
            self._link_name = link_name
            self._bind_host = bind_host
            self._instance = 0
            probe_host = "127.0.0.1" if bind_host == "0.0.0.0" else bind_host
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.bind((probe_host, 0))
                self.raw_port = int(probe.getsockname()[1])
            self.sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sender.bind((probe_host, 0))
            self.sender.settimeout(2.0)

        def push(self, payload: bytes) -> None:
            dst_host = "127.0.0.1" if self._bind_host == "0.0.0.0" else self._bind_host
            self.sender.sendto(payload, (dst_host, self.raw_port))

        def ports(self) -> dict[str, Any]:
            return {
                self._link_name: {
                    "protocol": "udp",
                    "host": self._bind_host,
                    "port": self.raw_port,
                    "direction": "push",
                }
            }

    class _NonMappingPortPeer:
        name = "meta_peer"
        clock = "stepped"

        def ports(self) -> dict[str, Any]:
            return {"meta_note": "opaque-scalar"}

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

    tcp_specific = _BoundTcpEchoPeer("tcp_specific", "127.0.0.2")
    tcp_local = _BoundTcpEchoPeer("tcp_local", "127.0.0.1", advertised_host="localhost")
    tcp_any = _BoundTcpEchoPeer("tcp_any", "127.0.0.1", advertised_host="0.0.0.0")
    udp_specific = _BoundUdpEchoPeer("udp_specific", "127.0.0.2", include_host=True)
    udp_no_host = _BoundUdpEchoPeer("udp_no_host", "127.0.0.1", include_host=False)
    push_specific = _BoundUdpPushPeer("push_specific", "127.0.0.2")
    push_any = _BoundUdpPushPeer("push_any", "0.0.0.0")

    # Force the first UDP-push probe to report a sibling raw port so setup must hold it open and retry.
    real_socket_cls = socket.socket
    collision_port = tcp_specific.raw_port
    probe_intercepts = {"count": 0}
    open_probes_at_retry: list[bool] = []

    class _CollidingProbeSocket(real_socket_cls):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._fake_collision = False

        def bind(self, address) -> None:
            super().bind(address)
            if (
                self.type == socket.SOCK_DGRAM
                and isinstance(address, tuple)
                and len(address) >= 2
                and address[1] == 0
                and probe_intercepts["count"] == 0
            ):
                probe_intercepts["count"] += 1
                self._fake_collision = True
                probe_intercepts["first_sock"] = self
            elif (
                self.type == socket.SOCK_DGRAM
                and isinstance(address, tuple)
                and len(address) >= 2
                and address[1] == 0
                and probe_intercepts["count"] == 1
            ):
                probe_intercepts["count"] += 1
                # First rejected probe must stay open until a non-colliding port succeeds.
                open_probes_at_retry.append(probe_intercepts["first_sock"].fileno() != -1)

        def getsockname(self):
            addr = super().getsockname()
            if self._fake_collision:
                return (addr[0], collision_port)
            return addr

    monkeypatch.setattr(loop_mod.socket, "socket", _CollidingProbeSocket)

    loop = Loop(
        clock=Clock(dt=0.1),
        physics=_StubPhysics(),
        sensors=[],
        controllers=[_NoopController()],
        peers=[
            tcp_specific,
            tcp_local,
            tcp_any,
            push_specific,
            push_any,
            udp_specific,
            udp_no_host,
            _NonMappingPortPeer(),
        ],
        recorder=Recorder(),
    )
    with nx.Sim._from_loop(loop) as sim:
        # Pre-start sim.ports returns defensive copies and leaves non-mappings untouched.
        pre = sim.ports
        assert pre["meta_note"] == "opaque-scalar"
        pre["tcp_specific"]["port"] = 1
        assert tcp_specific._raw_entry["port"] == tcp_specific.raw_port
        assert sim.ports["tcp_specific"]["port"] == tcp_specific.raw_port

        sim.start()
        assert open_probes_at_retry == [True]
        assert probe_intercepts["first_sock"].fileno() == -1  # closed once retry succeeded

        live = sim.ports
        assert live["meta_note"] == "opaque-scalar"
        # Host rewrite rules: specific/localhost -> 127.0.0.1, wildcards stay unchanged, omitted host stays omitted.
        assert live["tcp_specific"]["host"] == "127.0.0.1"
        assert live["tcp_local"]["host"] == "127.0.0.1"
        assert live["tcp_any"]["host"] == "0.0.0.0"
        assert live["udp_specific"]["host"] == "127.0.0.1"
        assert "host" not in live["udp_no_host"]
        assert live["push_specific"]["host"] == "127.0.0.1"
        assert live["push_any"]["host"] == "0.0.0.0"
        # Push ports avoid all sibling raw ports.
        raw_ports = {
            tcp_specific.raw_port,
            tcp_local.raw_port,
            tcp_any.raw_port,
            udp_specific.raw_port,
            udp_no_host.raw_port,
            push_specific.raw_port,
            push_any.raw_port,
        }
        assert live["push_specific"]["port"] not in raw_ports
        assert live["push_any"]["port"] not in raw_ports
        assert live["push_specific"]["port"] != live["push_any"]["port"]

        # Real clients reach every rewritten endpoint via (entry["host"], entry["port"]).
        tcp_cli = socket.create_connection((live["tcp_specific"]["host"], live["tcp_specific"]["port"]), timeout=2.0)
        udp_cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        push_cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            udp_cli.settimeout(2.0)
            push_cli.settimeout(2.0)
            push_cli.bind((live["push_specific"]["host"], live["push_specific"]["port"]))

            tcp_cli.sendall(b"hi-tcp")
            assert _recv_exact(tcp_cli, 6) == b"hi-tcp"

            udp_cli.sendto(b"hi-udp", (live["udp_specific"]["host"], live["udp_specific"]["port"]))
            assert udp_cli.recvfrom(64)[0] == b"echo:hi-udp"

            push_specific.push(b"hi-push")
            got, reply_addr = push_cli.recvfrom(64)
            assert got == b"hi-push"
            push_cli.sendto(b"ack-push", reply_addr)
            assert push_specific.sender.recvfrom(64)[0] == b"ack-push"
        finally:
            tcp_cli.close()
            udp_cli.close()
            push_cli.close()
