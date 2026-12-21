"""Tests for link fault injection via ``sim.inject(link_name, mode, ...)`` and ``LinkFaultRelay.set_rate_kbps`` (#466)."""

from __future__ import annotations

import os
import select
import socket
import time

import pytest
import warp as wp

import nexus_uav as nx
from nexus_uav._src.core import Component, Loop
from nexus_uav._src.core.clock import Clock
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


def _read_exact(fd: int, n: int, timeout: float = 2.0) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while len(buf) < n and time.monotonic() < deadline:
        r, _, _ = select.select([fd], [], [], max(0.0, deadline - time.monotonic()))
        if not r:
            break
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def test_relay_rate_kbps_caps_stream_throughput_and_validates_inputs() -> None:
    """``set_rate_kbps`` paces stream bytes in wall time, clears on None, and rejects invalid rates."""
    a1, b1 = socket.socketpair()
    a2, b2 = socket.socketpair()
    try:
        with LinkFaultRelay(b1, a2) as relay:
            assert relay.is_stream is True
            assert relay.rate_kbps is None
            for bad in (0, -10.0, float("nan"), float("inf"), True, "100"):
                with pytest.raises(ValueError, match="rate_kbps"):
                    relay.set_rate_kbps(bad)  # type: ignore[arg-type]

            # 2400 bytes at 64 kbps (8000 bytes/s) requires at least ~0.25 s.
            relay.set_rate_kbps(64.0)
            assert relay.rate_kbps == pytest.approx(64.0)
            payload = b"x" * 2400
            t0 = time.monotonic()
            a1.sendall(payload)
            b2.settimeout(2.0)
            got = bytearray()
            while len(got) < len(payload):
                got.extend(b2.recv(4096))
            elapsed = time.monotonic() - t0
            assert bytes(got) == payload
            assert elapsed >= 0.22

            relay.set_rate_kbps(None)
            assert relay.rate_kbps is None
    finally:
        for sock in (a1, b1, a2, b2):
            sock.close()


@pytest.mark.usefixtures("warp_cpu")
def test_sim_inject_cuts_degrades_and_restores_serial_link_and_records_history() -> None:
    """``sim.inject`` cuts, degrades, and restores a SerialLink peer and backfills ``faults/links``."""
    serial = SerialLink("/vehicle/Companion.nexus:serial:autopilot")
    fd_a = os.open(serial.ends[0], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    fd_b = os.open(serial.ends[1], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        loop = Loop(
            clock=Clock(dt=0.1),
            physics=_StubPhysics(),
            sensors=[],
            controllers=[_NoopController()],
            peers=[serial],
            recorder=Recorder(),
        )
        with nx.Sim._from_loop(loop) as sim:
            sim.start()
            assert "faults/links" not in sim
            sim.step()

            # Baseline traffic flows immediately.
            os.write(fd_a, b"ping")
            assert _read_exact(fd_b, 4) == b"ping"

            # Cut link via short Universal Scene Description (USD) name.
            sim.inject("autopilot", "off")
            assert "faults/links" in sim
            sim.step()
            os.write(fd_a, b"drop")
            assert _read_exact(fd_b, 4, timeout=0.12) == b""

            # Stream links reject non-zero packet loss.
            with pytest.raises(ValueError, match="stream link"):
                sim.inject("autopilot", "degrade", loss=0.5)

            # Degrade with delay restores forwarding after delay_ms.
            sim.inject("autopilot", "degrade", delay_ms=80.0, rate_kbps=500.0)
            sim.step()
            t0 = time.monotonic()
            os.write(fd_a, b"slow")
            assert _read_exact(fd_b, 4, timeout=1.0) == b"slow"
            assert time.monotonic() - t0 >= 0.06

            # Clear link fault.
            sim.inject("autopilot", "ok")
            sim.step()
            assert serial.relay.delay_ms == 0.0
            assert serial.relay.rate_kbps is None

            rows = sim["faults/links"].history()
            body_rows = sim["vehicle/body/body"].history()
            assert len(rows) == len(body_rows)
            modes = list(rows["autopilot"])
            assert modes[0] == 0
            assert 1 in modes and 2 in modes and modes[-1] == 0
    finally:
        os.close(fd_a)
        os.close(fd_b)


@pytest.mark.usefixtures("warp_cpu")
def test_sim_inject_degrades_udp_link_with_loss_and_rejects_mismatched_args() -> None:
    """Datagram links accept ``loss=`` under ``degrade``, and mixed signal/link kwargs raise ValueError."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        srv.bind(("127.0.0.1", 0))
        srv.settimeout(0.15)
        relay = LinkFaultRelay.udp(srv.getsockname(), seed=7)
        try:
            loop = Loop(
                clock=Clock(dt=0.1),
                physics=_StubPhysics(),
                sensors=[],
                controllers=[_NoopController()],
                fault_links={"video": relay},
                recorder=Recorder(),
            )
            with nx.Sim._from_loop(loop) as sim:
                sim.start()
                assert relay.local_addr is not None
                cli.sendto(b"ok1", relay.local_addr)
                assert srv.recvfrom(64)[0] == b"ok1"

                sim.inject("video", "degrade", loss=1.0)
                cli.sendto(b"lost", relay.local_addr)
                with pytest.raises(TimeoutError):
                    srv.recvfrom(64)

                sim.inject("video", "ok")
                cli.sendto(b"ok2", relay.local_addr)
                assert srv.recvfrom(64)[0] == b"ok2"

                with pytest.raises(ValueError, match="does not accept signal arguments"):
                    sim.inject("video", "ok", bias=1.0)
                with pytest.raises(ValueError, match="does not accept link arguments"):
                    sim.inject("vehicle/controllers/ctrl/controls", "off", delay_ms=10.0)
                with pytest.raises(KeyError):
                    sim.inject("typo_link", "degrade", delay_ms=10.0)

                # Invalid degrade args must not partially mutate the live relay.
                sim.inject("video", "degrade", delay_ms=100.0)
                with pytest.raises(ValueError, match="rate_kbps"):
                    sim.inject("video", "degrade", delay_ms=5.0, rate_kbps=-1.0)
                assert relay.delay_ms == pytest.approx(100.0)
                with pytest.raises(ValueError, match="loss"):
                    sim.inject("video", "degrade", delay_ms=5.0, loss="0.5")  # type: ignore[arg-type]
                assert relay.delay_ms == pytest.approx(100.0)
                with pytest.raises(ValueError, match="loss"):
                    sim.inject("video", "degrade", delay_ms=5.0, loss=float("nan"))
                assert relay.delay_ms == pytest.approx(100.0)

                # Datagram rate_kbps paces datagram traffic and raising rate_kbps clears prior backlog immediately.
                sim.inject("video", "degrade", rate_kbps=64.0)
                srv.settimeout(2.0)
                t0 = time.monotonic()
                for _ in range(3):
                    cli.sendto(b"u" * 800, relay.local_addr)
                for _ in range(3):
                    assert len(srv.recvfrom(2048)[0]) == 800
                assert time.monotonic() - t0 >= 0.18

                sim.inject("video", "degrade", rate_kbps=1.0)
                cli.sendto(b"b" * 1000, relay.local_addr)
                assert len(srv.recvfrom(2048)[0]) == 1000
                sim.inject("video", "degrade", rate_kbps=1000.0)
                t_fast = time.monotonic()
                cli.sendto(b"fast", relay.local_addr)
                assert srv.recvfrom(64)[0] == b"fast"
                assert time.monotonic() - t_fast < 0.5
        finally:
            relay.stop()
    finally:
        srv.close()
        cli.close()


@pytest.mark.usefixtures("warp_cpu")
def test_sim_inject_pre_start_leaves_relay_untouched_and_disambiguates_duplicate_short_names() -> None:
    """Calling ``sim.inject`` before ``start()`` leaves relays untouched, and colliding short names use full paths."""
    s1 = SerialLink("/vehicle/CompA.nexus:serial:uart")
    s2 = SerialLink("/vehicle/CompB.nexus:serial:uart")
    loop = Loop(
        clock=Clock(dt=0.1),
        physics=_StubPhysics(),
        sensors=[],
        controllers=[_NoopController()],
        peers=[s1, s2],
        recorder=Recorder(),
    )
    with nx.Sim._from_loop(loop) as sim:
        with pytest.raises(RuntimeError, match="started"):
            sim.inject("/vehicle/CompA.nexus:serial:uart", "off")
        assert s1.relay.is_cut is False

        sim.start()
        with pytest.raises(ValueError, match="ambiguous"):
            sim.inject("uart", "off")

        sim.inject("/vehicle/CompA.nexus:serial:uart", "off")
        sim.inject("/vehicle/CompB.nexus:serial:uart", "degrade", delay_ms=25.0)
        sim.step()
        rows = sim["faults/links"].history()
        assert int(rows["/vehicle/CompA.nexus:serial:uart"][-1]) == 1
        assert int(rows["/vehicle/CompB.nexus:serial:uart"][-1]) == 2


@pytest.mark.gpu
def test_sim_inject_link_fault_recaptures_cuda_record_segment_cleanly() -> None:
    """On CUDA, first link fault allocates ``faults/links`` on device, re-captures the record segment, and records modes."""
    serial = SerialLink("/vehicle/Companion.nexus:serial:autopilot")
    with wp.ScopedDevice("cuda"):
        loop = Loop(
            clock=Clock(dt=0.1),
            physics=_StubPhysics(),
            sensors=[],
            controllers=[_NoopController()],
            peers=[serial],
            recorder=Recorder(),
        )
        with nx.Sim._from_loop(loop) as sim:
            sim.start()
            assert sim._orch.engine.captured
            sim.step()
            # Even if the caller switches default device to CPU, record_link_fault places buffers on the engine device.
            with wp.ScopedDevice("cpu"):
                sim.inject("autopilot", "off")
            sim.step()
            sim.inject("autopilot", "degrade", delay_ms=10.0)
            sim.step()
            sim.inject("autopilot", "ok")
            sim.step()
            rows = sim["faults/links"].history()
            assert list(rows["autopilot"])[-4:] == [0, 1, 2, 0]
            assert len(rows) == len(sim["vehicle/body/body"].history())


@pytest.mark.usefixtures("warp_cpu")
def test_link_faults_rate_decrease_serial_loss_order_stability_disambiguated_alias_and_reserved_t() -> None:
    """Cover rate deadline preservation, SerialLink stream loss guard, stable slot assignment across
    reordered peer mappings, callable generated disambiguation names, and link name ``t``.
    """
    # 1. Keeping or lowering rate_kbps preserves the existing send deadline; raising or clearing resets it.
    r_left, r_right = socket.socketpair()
    try:
        with LinkFaultRelay(r_left, r_right, name="rate-preserve") as relay:
            relay.set_rate_kbps(10.0)
            with relay._lock:
                future = time.monotonic() + 5.0
                relay._next_send_t = [future, future]
            relay.set_rate_kbps(10.0)
            assert relay._next_send_t[0] == future
            relay.set_rate_kbps(5.0)
            assert relay._next_send_t[0] == future
            relay.set_rate_kbps(20.0)
            assert relay._next_send_t == [0.0, 0.0]
            with relay._lock:
                relay._next_send_t = [future, future]
            relay.set_rate_kbps(None)
            assert relay._next_send_t == [0.0, 0.0]
    finally:
        r_left.close()
        r_right.close()

    # 2. Explicit SerialLink rejects loss > 0; generated `#0` alias is callable; reserved `"t"` doesn't clash with timestamps.
    s_explicit = SerialLink("/vehicle/Explicit.nexus:serial:uart")
    s_peer = SerialLink("/vehicle/Peer.nexus:serial:uart")
    s_reserved = SerialLink("/vehicle/Timer.nexus:serial:t")
    unknown_stream_relay = LinkFaultRelay(name="unknown-stream")

    class _NoStreamAttrRelay:
        is_stream = None

        def cut(self) -> None:
            pass

        def restore(self) -> None:
            pass

        def set_delay_ms(self, _ms: float) -> None:
            pass

        def set_drop_rate(self, _r: float) -> None:
            pass

        def set_rate_kbps(self, _k: float | None) -> None:
            pass

    class _ReorderingPeer:
        def __init__(self) -> None:
            self.a = LinkFaultRelay(name="swap-a")
            self.b = LinkFaultRelay(name="swap-b")
            self.late = LinkFaultRelay(name="swap-late")
            self.expose_late = False
            self.flip = False

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def alive(self) -> bool:
            return True

        def fault_links(self) -> dict[str, LinkFaultRelay]:
            self.flip = not self.flip
            base = {"a": self.a, "b": self.b} if self.flip else {"b": self.b, "a": self.a}
            if self.expose_late:
                base["late"] = self.late
            return base

    swap = _ReorderingPeer()
    ctrl_path = "vehicle/controllers/ctrl/controls"
    loop = Loop(
        clock=Clock(dt=0.1),
        physics=_StubPhysics(),
        sensors=[],
        controllers=[_NoopController()],
        peers=[s_peer, swap],
        fault_links={
            "uart": s_explicit,
            "t": s_reserved,
            "peer_alias": s_peer,
            "ambig_stream": _NoStreamAttrRelay(),
            ctrl_path: unknown_stream_relay,
        },
        recorder=Recorder(),
    )
    try:
        with nx.Sim._from_loop(loop) as sim:
            sim.start()
            with pytest.raises(ValueError, match="uart#0"):
                sim.inject("uart", "off")
            # Generated fallback alias works and rejects stream loss > 0 on SerialLink and is_stream=None relays.
            with pytest.raises(ValueError, match="can't drop bytes"):
                sim.inject("uart#0", "degrade", loss=0.5)
            with pytest.raises(ValueError, match="can't drop bytes"):
                sim.inject("ambig_stream", "degrade", loss=0.5)
            sim.inject("uart#0", "off")
            assert s_explicit.relay.is_cut is True

            # SerialLink registered in both peers= and fault_links= shares one physical relay and one recording slot.
            sim.inject("peer_alias", "off")
            assert s_peer.relay.is_cut is True
            sim.inject("/vehicle/Peer.nexus:serial:uart", "ok")
            assert s_peer.relay.is_cut is False

            # Signal/link name collision raises ValueError unless disambiguated with signal: or link:.
            with pytest.raises(ValueError, match="matches both a signal and a link"):
                sim.inject(ctrl_path, "off")
            sim.inject(f"link:{ctrl_path}", "off")
            assert unknown_stream_relay.is_cut is True
            sim.inject(f"signal:{ctrl_path}", "off")

            # Reordered peer mappings keep stable recording slots for a and b.
            sim.inject("a", "off")
            sim.inject("b", "degrade", delay_ms=10.0)
            # Reserved link name "t" disambiguates to "link:t" without corrupting timestamps.
            sim.inject("t", "off")
            sim.step()
            rows = sim["faults/links"].history()
            assert int(rows["uart#0"][-1]) == 1
            assert int(rows["peer_alias"][-1]) == 0
            assert int(rows["a"][-1]) == 1
            assert int(rows["b"][-1]) == 2
            assert int(rows["link:t"][-1]) == 1
            assert float(rows["t"][-1]) == pytest.approx(sim.time, abs=1e-6)

            # Dynamic late link added after tapping faults/links records cleanly without IndexError.
            swap.expose_late = True
            sim.inject("late", "off")
            sim.step()
            assert swap.late.is_cut is True
    finally:
        s_explicit.stop()
        s_reserved.stop()
