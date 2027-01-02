"""Tests for :class:`RemoteIdResponder` (MAVLink Open Drone ID over User Datagram Protocol (UDP))."""

from __future__ import annotations

import select
import socket
import threading
import time

import pytest
from pymavlink.dialects.v20 import common as mavlink

from nexus_uav._src.peers.companion import remote_id as remote_id_mod
from nexus_uav._src.peers.companion.remote_id import DEFAULT_COMPONENT_ID, RemoteIdResponder


def _pack(msg, *, sysid: int = 1, compid: int = 1) -> bytes:
    return msg.pack(mavlink.MAVLink(None, srcSystem=sysid, srcComponent=compid))


def _decode(data: bytes) -> list:
    return mavlink.MAVLink(None).parse_buffer(data) or []


def _hb(sysid: int, compid: int = 1, mtype: int = mavlink.MAV_TYPE_QUADROTOR, ap: int = mavlink.MAV_AUTOPILOT_PX4) -> bytes:  # fmt: skip
    return _pack(mavlink.MAVLink_heartbeat_message(mtype, ap, 0, 0, 4, 3), sysid=sysid, compid=compid)


def _odid_sys(tsys: int, tcomp: int, lat: float, lon: float, alt: float, *, src_sys: int = 255) -> bytes:
    msg = mavlink.MAVLink_open_drone_id_system_message(tsys, tcomp, bytes(20), 0, 0, round(lat * 1e7), round(lon * 1e7), 1, 0, -1000.0, -1000.0, 0, 0, alt, 1)  # fmt: skip
    return _pack(msg, sysid=src_sys, compid=190)


def test_learns_system_id_sequences_and_handles_open_drone_id_system():
    """Learns autopilot system, advances MAVLink sequence numbers, tracks operator coordinates, and replies."""
    rid = RemoteIdResponder()
    ignored = (_hb(0), _hb(255), _hb(222, 190, mavlink.MAV_TYPE_GCS, 8), _hb(1, 100, mavlink.MAV_TYPE_CAMERA, 8))
    assert all(rid.handle(p) == [] for p in ignored) and rid.system_id is None and rid.heartbeat() is None
    assert rid.handle(_hb(3)) == [] and rid.system_id == 3

    hb0 = _decode(rid.heartbeat() or b"")[0]
    hb1 = _decode(rid.heartbeat() or b"")[0]
    assert (hb0.get_srcSystem(), hb0.get_srcComponent(), hb0.type, hb0.autopilot, hb0.system_status) == (
        3,
        DEFAULT_COMPONENT_ID,
        34,
        8,
        4,
    )
    assert (hb0.get_seq(), hb1.get_seq()) == (0, 1)

    assert rid.handle(_odid_sys(3, 99, 10.0, 20.0, 5.0)) == [] and rid.received_system_frames == 0
    # MAVLink reserves source system 0 for broadcast targets, so it can't pin the router or update state.
    broadcast_sender = ("127.0.0.1", 19999)
    assert rid.handle(_odid_sys(3, DEFAULT_COMPONENT_ID, 1.0, 2.0, 3.0, src_sys=0), sender=broadcast_sender) == []
    assert rid.handle(_odid_sys(0, 0, 1.0, 2.0, 3.0, src_sys=0), sender=broadcast_sender) == []
    assert rid.received_system_frames == 0 and rid.last_operator_location is None and rid._router is None
    rep1 = rid.handle(_odid_sys(3, DEFAULT_COMPONENT_ID, 47.6205, -122.3493, 125.5))
    rep2 = rid.handle(_odid_sys(0, 0, 47.6210, -122.3500, 130.0))
    assert rid.received_system_frames == 2
    assert rid.last_operator_location == pytest.approx((47.6210, -122.3500, 130.0), abs=1e-6)
    arms = [_decode(r[0])[0] for r in (rep1, rep2)]
    assert [(a.get_type(), a.status, a.error, a.get_seq()) for a in arms] == [
        ("OPEN_DRONE_ID_ARM_STATUS", 0, "", 2),
        ("OPEN_DRONE_ID_ARM_STATUS", 0, "", 3),
    ]

    rid.set_custom_mode(0x04)
    assert rid.handle(_odid_sys(3, DEFAULT_COMPONENT_ID, 47.0, -122.0, 100.0)) == [] and rid.received_system_frames == 3
    assert _decode(rid.arm_status() or b"")[0].status == mavlink.MAV_ODID_ARM_STATUS_PRE_ARM_FAIL_GENERIC
    rid.set_enabled(False)
    assert rid.arm_status() is None and rid.heartbeat() is None

    # Once handle() pins a router, omitted or mismatched senders can't mutate state or elicit replies.
    pinned = RemoteIdResponder()
    router_addr = ("127.0.0.1", 14550)
    assert pinned.handle(_hb(3), sender=router_addr) == []
    assert pinned.handle(_odid_sys(0, 0, 1.0, 2.0, 3.0)) == []
    assert pinned.handle(_odid_sys(0, 0, 1.0, 2.0, 3.0), sender=("127.0.0.1", 14551)) == []
    assert pinned.received_system_frames == 0 and pinned.last_operator_location is None
    assert len(pinned.handle(_odid_sys(0, 0, 1.0, 2.0, 3.0), sender=router_addr)) == 1
    assert pinned.received_system_frames == 1 and pinned.last_operator_location == pytest.approx((1.0, 2.0, 3.0))

    for bad in ({"component_id": 0}, {"component_id": 256}, {"custom_mode": -1}, {"enabled": 1}, {"system_id": 255}, {"heartbeat_period": 0.0}):  # fmt: skip
        with pytest.raises(ValueError):
            RemoteIdResponder(**bad)


def test_udp_heartbeats_router_pinning_and_silence_fault():
    """UDP loop advances sequences, ignores stray senders trying to hijack the router, and honors silence."""
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as router,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stray,
        RemoteIdResponder(component_id=51, heartbeat_period=0.04) as rid,
    ):
        router.bind(("127.0.0.1", 0))
        stray.bind(("127.0.0.1", 0))
        router.settimeout(1.0)
        stray.settimeout(0.12)
        rid.start()
        assert rid.port is not None
        dest = ("127.0.0.1", rid.port)
        router.sendto(_hb(1), dest)
        first = _decode(router.recv(4096))[0]
        assert (first.get_srcComponent(), first.type, first.custom_mode) == (51, 34, 0)

        # Malformed traffic, heartbeats, or broadcast SYSTEM frames from another socket can't hijack or mutate state.
        stray.sendto(b"\xfdnot-mavlink", dest)
        stray.sendto(_hb(9), dest)
        stray.sendto(_hb(1), dest)
        stray.sendto(_odid_sys(0, 0, 12.3, 45.6, 78.0), dest)
        rid.set_custom_mode(0x0A)
        deadline, seen = time.monotonic() + 1.0, None
        while time.monotonic() < deadline and seen != 0x0A:
            seen = _decode(router.recv(4096))[0].custom_mode
        assert seen == 0x0A and rid.received_system_frames == 0 and rid.last_operator_location is None
        with pytest.raises(TimeoutError):
            stray.recv(4096)

        rid.set_enabled(False)
        router.settimeout(0.02)
        with pytest.raises(TimeoutError):
            while True:
                router.recv(4096)
        router.settimeout(0.15)
        with pytest.raises(TimeoutError):
            router.recv(4096)


def test_restart_resets_auto_learned_identity_and_serializes_lifecycle(monkeypatch):
    """Stopping resets auto-learned ``system_id``, preserves configured identity, and blocks concurrent or early restarts."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as router:
        router.bind(("127.0.0.1", 0))
        router.settimeout(1.0)

        auto_rid = RemoteIdResponder(heartbeat_period=0.04)
        entered_select, release_select = threading.Event(), threading.Event()
        hold_select = False
        real_select = select.select

        def _controlled_select(rlist, wlist, xlist, timeout=None):
            if hold_select:
                entered_select.set()
                release_select.wait(2.0)
                return ([], [], [])
            return real_select(rlist, wlist, xlist, timeout)

        monkeypatch.setattr(remote_id_mod.select, "select", _controlled_select)
        try:
            auto_rid.start()
            assert auto_rid.port is not None
            router.sendto(_hb(1), ("127.0.0.1", auto_rid.port))
            assert _decode(router.recv(4096))[0].get_srcSystem() == 1 and auto_rid.system_id == 1
            router.sendto(_odid_sys(0, 0, 47.0, -122.0, 50.0), ("127.0.0.1", auto_rid.port))
            deadline = time.monotonic() + 1.0
            while auto_rid.received_system_frames < 1 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert auto_rid.received_system_frames == 1 and auto_rid.last_operator_location is not None

            # Hold the worker inside select so stop(timeout=0) deterministically exercises the live-worker restart guard.
            hold_select = True
            assert entered_select.wait(1.0)
            auto_rid.stop(timeout=0.0)
            assert auto_rid.alive()
            with pytest.raises(RuntimeError):
                auto_rid.start()
            hold_select = False
            release_select.set()
            auto_rid.stop()
            assert auto_rid.system_id is None and not auto_rid.alive()
            router.settimeout(0.01)
            try:
                while True:
                    router.recv(4096)
            except TimeoutError:
                pass
            router.settimeout(1.0)

            # Restarting clears prior operator state and re-learns a new vehicle's system ID.
            auto_rid.start()
            assert auto_rid.received_system_frames == 0 and auto_rid.last_operator_location is None
            assert auto_rid.port is not None
            router.sendto(_hb(2), ("127.0.0.1", auto_rid.port))
            assert _decode(router.recv(4096))[0].get_srcSystem() == 2 and auto_rid.system_id == 2
        finally:
            hold_select = False
            release_select.set()
            auto_rid.stop()

        # Lifecycle lock serializes concurrent start() and stop() so only one socket binds and shutdown waits cleanly.
        bind_entered, bind_release = threading.Event(), threading.Event()
        bind_calls = 0
        real_bind = remote_id_mod.bind_unclaimed_udp

        def _slow_bind(host: str):
            nonlocal bind_calls
            bind_calls += 1
            bind_entered.set()
            bind_release.wait(2.0)
            return real_bind(host)

        monkeypatch.setattr(remote_id_mod, "bind_unclaimed_udp", _slow_bind)
        fixed_rid = RemoteIdResponder(system_id=7, heartbeat_period=0.04)
        starter = threading.Thread(target=fixed_rid.start)
        second_err: list[Exception] = []

        def _second_start() -> None:
            try:
                fixed_rid.start()
            except RuntimeError as exc:
                second_err.append(exc)

        second = threading.Thread(target=_second_start)
        starter.start()
        try:
            assert bind_entered.wait(1.0)
            second.start()
            time.sleep(0.03)
            assert not second_err and bind_calls == 1
            bind_release.set()
            starter.join(timeout=2.0)
            second.join(timeout=2.0)
            assert len(second_err) == 1 and bind_calls == 1 and fixed_rid.alive()
        finally:
            bind_release.set()
            starter.join(timeout=2.0)
            second.join(timeout=2.0)
            fixed_rid.stop()

        bind_entered.clear()
        bind_release.clear()
        starter2 = threading.Thread(target=fixed_rid.start)
        stopper_done = threading.Event()

        def _run_stop() -> None:
            fixed_rid.stop()
            stopper_done.set()

        stopper = threading.Thread(target=_run_stop)
        starter2.start()
        try:
            assert bind_entered.wait(1.0)
            stopper.start()
            assert not stopper_done.wait(0.05)
            bind_release.set()
            starter2.join(timeout=2.0)
            stopper.join(timeout=2.0)
            assert stopper_done.is_set() and not fixed_rid.alive() and fixed_rid.port is None
        finally:
            bind_release.set()
            starter2.join(timeout=2.0)
            stopper.join(timeout=2.0)
            fixed_rid.stop()
        assert fixed_rid.system_id == 7
