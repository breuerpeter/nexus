"""Tests for Collective Thrust and Body Rates (CTBR) offboard streaming and open ``quad`` RL readiness."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

pytest.importorskip("pymavlink")

# Import OffboardClient before pymavlink.mavutil so it pins MAVLINK20=1 and MAVLINK_DIALECT=common first.
from nexus_uav._src.peers.px4_sitl import offboard as px4mod
from nexus_uav._src.peers.px4_sitl.offboard import OffboardClient


class _FakeMav:
    def __init__(self) -> None:
        self.att_targets: list[tuple] = []
        self.heartbeats: list[tuple] = []
        self.commands: list[tuple] = []
        self.mission_items: list[tuple] = []
        self.overlap_errors = 0
        self._active = 0
        self._guard = threading.Lock()

    def _enter(self) -> None:
        with self._guard:
            self._active += 1
            if self._active > 1:
                self.overlap_errors += 1

    def _leave(self) -> None:
        with self._guard:
            self._active -= 1

    def heartbeat_send(self, *args) -> None:
        self._enter()
        try:
            self.heartbeats.append(args)
        finally:
            self._leave()

    def set_attitude_target_send(self, *args) -> None:
        self._enter()
        try:
            self.att_targets.append(args)
        finally:
            self._leave()

    def command_long_send(self, *args) -> None:
        self._enter()
        try:
            self.commands.append(args)
        finally:
            self._leave()

    def param_set_send(self, *args) -> None:
        self._enter()
        try:
            pass
        finally:
            self._leave()

    def mission_count_send(self, *args) -> None:
        self._enter()
        try:
            pass
        finally:
            self._leave()

    def mission_item_int_send(self, *args) -> None:
        self._enter()
        try:
            self.mission_items.append(args)
        finally:
            self._leave()

    def mission_set_current_send(self, *args) -> None:
        self._enter()
        try:
            pass
        finally:
            self._leave()


class _FakeConn:
    def __init__(self, *, recv_sleep: float = 0.005) -> None:
        self.mav = _FakeMav()
        self.target_system = 1
        self.target_component = 1
        self._recv_sleep = recv_sleep

    def recv_match(self, *, blocking: bool = True, timeout: float = 0.01):
        del blocking
        time.sleep(min(timeout, self._recv_sleep))
        return None

    def close(self) -> None:
        pass


def _connected_client(*, recv_sleep: float = 0.005) -> tuple[OffboardClient, _FakeConn]:
    client = OffboardClient("udp:127.0.0.1:0")
    conn = _FakeConn(recv_sleep=recv_sleep)
    client._mav = conn
    client._sysid = 1
    client._compid = 1
    return client, conn


def test_offboard_client_streams_body_rates_and_clamps_thrust() -> None:
    """``set_body_rates`` streams ``SET_ATTITUDE_TARGET`` with attitude ignored and thrust clamped to ``[0, 1]``."""
    from pymavlink import mavutil

    client, conn = _connected_client()
    client.set_body_rates(roll_rate=0.5, pitch_rate=-0.25, yaw_rate=1.0, thrust=1.5)
    # First packet goes on the wire right away before the pump starts.
    assert len(conn.mav.att_targets) == 1

    client._thread = threading.Thread(target=client._pump, daemon=True)
    client._thread.start()
    try:
        # Idle keepalive streams at ~50 Hz: expect at least 4 pump resends within 0.2 s.
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline and len(conn.mav.att_targets) < 5:
            time.sleep(0.01)
        assert len(conn.mav.att_targets) >= 5
        _boot_ms, sysid, compid, mask, quat, rr, pr, yr, thrust = conn.mav.att_targets[-1]
        assert (sysid, compid) == (1, 1)
        assert mask == mavutil.mavlink.ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE
        assert quat == [1.0, 0.0, 0.0, 0.0]
        assert (rr, pr, yr, thrust) == pytest.approx((0.5, -0.25, 1.0, 1.0))

        # Negative thrust clamps to 0.0 and stop_body_rates halts further packets.
        client.set_body_rates(roll_rate=0.0, pitch_rate=0.0, yaw_rate=0.0, thrust=-0.4)
        assert conn.mav.att_targets[-1][-1] == pytest.approx(0.0)

        client.stop_body_rates()
        count_after_stop = len(conn.mav.att_targets)
        time.sleep(0.08)
        assert len(conn.mav.att_targets) == count_after_stop
    finally:
        client.close()


@pytest.mark.parametrize("field", ["roll_rate", "pitch_rate", "yaw_rate", "thrust"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), 1e40, -1e40])
def test_set_body_rates_rejects_non_finite_or_overflow_without_mutating_state(field: str, bad_value: float) -> None:
    """Non-finite or float32-overflowing rates or thrust raise ``ValueError`` before mutating state or sending."""
    client, conn = _connected_client()
    base = {"roll_rate": 0.2, "pitch_rate": -0.1, "yaw_rate": 0.3, "thrust": 0.45}

    # Uninitialized client stays clean when given a non-finite value.
    invalid = {**base, field: bad_value}
    with pytest.raises(ValueError, match=field):
        client.set_body_rates(**invalid)
    assert client._body_rates is None
    assert not conn.mav.att_targets

    # Active setpoint remains intact and nothing goes on the wire when a later call is non-finite.
    client.set_body_rates(**base)
    saved = client._body_rates
    sent_before = len(conn.mav.att_targets)
    with pytest.raises(ValueError, match=field):
        client.set_body_rates(**invalid)
    assert client._body_rates == saved
    assert len(conn.mav.att_targets) == sent_before


@pytest.mark.parametrize("field", ["roll_rate", "pitch_rate", "yaw_rate", "thrust"])
@pytest.mark.parametrize("bad_value", [True, False, np.bool_(True), np.bool_(False)])
def test_set_body_rates_rejects_bool_without_mutating_state(field: str, bad_value: bool | np.bool_) -> None:
    """Python and NumPy boolean rates or thrust raise ``ValueError`` before changing ``_body_rates`` or sending."""
    client, conn = _connected_client()
    base: dict[str, float | bool | np.bool_] = {"roll_rate": 0.2, "pitch_rate": -0.1, "yaw_rate": 0.3, "thrust": 0.45}

    invalid = {**base, field: bad_value}
    with pytest.raises(ValueError, match=field):
        client.set_body_rates(**invalid)  # type: ignore[arg-type]
    assert client._body_rates is None
    assert not conn.mav.att_targets

    client.set_body_rates(**base)  # type: ignore[arg-type]
    saved = client._body_rates
    sent_before = len(conn.mav.att_targets)
    with pytest.raises(ValueError, match=field):
        client.set_body_rates(**invalid)  # type: ignore[arg-type]
    assert client._body_rates == saved
    assert len(conn.mav.att_targets) == sent_before


def test_close_clears_target_ids_body_rates_and_pending_requests_across_reopen() -> None:
    """Closing the client clears target ids, active streams, and pending flight requests across reopen."""
    client, conn = _connected_client()
    assert client.connected
    client.set_body_rates(roll_rate=0.2, pitch_rate=-0.1, yaw_rate=0.0, thrust=0.9)
    client.set_mode("Offboard")
    client.arm()
    client.upload_mission(())
    client._want_restart = True
    assert len(conn.mav.att_targets) == 1

    client.close()
    assert not client.connected
    assert client._sysid is None
    assert client._compid is None
    assert client._mav is None
    assert client._body_rates is None
    assert client._rc is None
    assert client._want_mode is None
    assert client._want_arm is False
    assert client._arm_gesture is False
    assert client._active_transfer is not None and client._active_transfer.active is False
    assert client._want_restart is False
    assert client._mode_ack_seq == 0
    assert client._last_mode_ack_hb == 0

    # Reopening on a fresh connection in another mode sends zero stale body rates or flight commands.
    conn2 = _FakeConn()
    client._stop.clear()
    client._mav = conn2
    client._sysid = 1
    client._compid = 1
    client._mode = "Position"
    client._rel_alt = 0.0
    client._thread = threading.Thread(target=client._pump, daemon=True)
    client._thread.start()
    try:
        time.sleep(0.08)
        assert not conn2.mav.att_targets
        assert not conn2.mav.commands
    finally:
        client.close()

    # Buffering body rates after close updates state without sending on the closed link.
    client.set_body_rates(roll_rate=0.1, pitch_rate=0.0, yaw_rate=0.0, thrust=0.5)
    assert client._body_rates == pytest.approx((0.1, 0.0, 0.0, 0.5))
    assert not conn2.mav.att_targets


def test_set_body_rates_sends_every_update_at_once_without_pump_wait() -> None:
    """Rapid updates in unthrottled runs each go on the wire right away with monotonic timestamps."""
    client, conn = _connected_client()
    n_updates = 20
    for idx in range(n_updates):
        client.set_body_rates(
            roll_rate=0.1 * idx,
            pitch_rate=-0.05 * idx,
            yaw_rate=0.02 * idx,
            thrust=idx / n_updates,
        )

    assert len(conn.mav.att_targets) == n_updates
    boot_times = [pkt[0] for pkt in conn.mav.att_targets]
    assert boot_times == sorted(boot_times)
    sent_rolls = [pkt[5] for pkt in conn.mav.att_targets]
    assert sent_rolls == pytest.approx([0.1 * idx for idx in range(n_updates)])


def test_set_body_rates_buffers_until_connected_then_pump_streams() -> None:
    """Calling ``set_body_rates`` before connection stores the setpoint and streams once connected."""
    client = OffboardClient("udp:127.0.0.1:0")
    client.set_body_rates(roll_rate=0.25, pitch_rate=0.0, yaw_rate=-0.5, thrust=0.6)
    assert client._body_rates == pytest.approx((0.25, 0.0, -0.5, 0.6))

    conn = _FakeConn()
    client._mav = conn
    client._sysid = 1
    client._compid = 1
    client._thread = threading.Thread(target=client._pump, daemon=True)
    client._thread.start()
    try:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not conn.mav.att_targets:
            time.sleep(0.01)
        assert conn.mav.att_targets
        assert conn.mav.att_targets[0][5:9] == pytest.approx((0.25, 0.0, -0.5, 0.6))
    finally:
        client.close()


def test_set_body_rates_and_pump_serialize_mavlink_writes() -> None:
    """Concurrent ``set_body_rates`` calls and ``_pump`` never overlap MAVLink sends."""
    client, conn = _connected_client(recv_sleep=0.002)
    client._thread = threading.Thread(target=client._pump, daemon=True)
    client._thread.start()
    errors: list[BaseException] = []

    def _writer(tid: int) -> None:
        try:
            for step in range(40):
                client.set_body_rates(
                    roll_rate=0.01 * (tid + step),
                    pitch_rate=-0.01 * step,
                    yaw_rate=0.0,
                    thrust=0.5,
                )
                time.sleep(0.001)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(3)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert not errors
        assert conn.mav.overlap_errors == 0
        assert len(conn.mav.att_targets) >= 120

        client.stop_body_rates()
        count_after_stop = len(conn.mav.att_targets)
        time.sleep(0.06)
        assert len(conn.mav.att_targets) == count_after_stop
    finally:
        client.close()


def test_set_mode_new_mode_sends_without_waiting_on_prior_cooldown() -> None:
    """Switching to a different mode sends right away even within 1 s of a prior mode switch."""
    from pymavlink import mavutil

    client, conn = _connected_client()
    state = px4mod._RequestState()
    client.set_mode("Offboard")
    client._service_requests(10.0, state)
    assert len(conn.mav.commands) == 1
    assert conn.mav.commands[-1][2] == mavutil.mavlink.MAV_CMD_DO_SET_MODE

    # Telemetry confirms Offboard, then 0.2 s later caller transitions to Hold.
    client._mode = "Offboard"
    client._service_requests(10.1, state)
    client.set_mode("Hold")
    client._service_requests(10.2, state)
    assert len(conn.mav.commands) == 2
    assert conn.mav.commands[-1][2] == mavutil.mavlink.MAV_CMD_DO_SET_MODE
    assert conn.mav.commands[-1][5] == 4  # PX4 main mode auto
    assert conn.mav.commands[-1][6] == 3  # PX4 sub-mode loiter (Hold)


def test_set_mode_unconfirmed_same_mode_respects_cooldown() -> None:
    """An unconfirmed repeat of the same mode waits out the 1 s retry cooldown."""
    from pymavlink import mavutil

    client, conn = _connected_client()
    state = px4mod._RequestState()
    client.set_mode("Offboard")
    client._service_requests(10.0, state)
    assert len(conn.mav.commands) == 1
    assert conn.mav.commands[-1][2] == mavutil.mavlink.MAV_CMD_DO_SET_MODE

    # Within the 1 s cooldown and still unconfirmed, no duplicate command goes out.
    client._service_requests(10.5, state)
    assert len(conn.mav.commands) == 1

    # Once the cooldown passes while still unconfirmed, the pump retries.
    client._service_requests(11.1, state)
    assert len(conn.mav.commands) == 2
    assert conn.mav.commands[-1][5] == 6  # PX4 main mode offboard


def test_set_mode_unconfirmed_mode_change_sends_at_once() -> None:
    """Switching to a different mode while the earlier mode is still unconfirmed sends right away."""
    from pymavlink import mavutil

    client, conn = _connected_client()
    state = px4mod._RequestState()
    client.set_mode("Offboard")
    client._service_requests(10.0, state)
    assert len(conn.mav.commands) == 1
    assert conn.mav.commands[-1][5] == 6  # PX4 main mode offboard

    # Without telemetry confirming Offboard, switching to Land sends within the 1 s cooldown.
    client.set_mode("Land")
    client._service_requests(10.1, state)
    assert len(conn.mav.commands) == 2
    assert conn.mav.commands[-1][2] == mavutil.mavlink.MAV_CMD_DO_SET_MODE
    assert conn.mav.commands[-1][5] == 4  # PX4 main mode auto
    assert conn.mav.commands[-1][6] == 6  # PX4 sub-mode land


def test_set_mode_confirmation_does_not_clobber_newer_request() -> None:
    """A new ``set_mode`` lodged while an earlier mode confirms stays pending."""
    client, conn = _connected_client()
    state = px4mod._RequestState()
    client.set_mode("Offboard")
    client._service_requests(10.0, state)
    assert len(conn.mav.commands) == 1

    # Simulate a newer request arriving between snapshot and confirmation clear.
    client._mode = "Offboard"
    real_lock = client._lock
    swapped = False

    class _InterleaveLock:
        def __enter__(self):
            real_lock.acquire()
            return self

        def __exit__(self, *exc):
            nonlocal swapped
            real_lock.release()
            if not swapped:
                swapped = True
                client.set_mode("Hold")

    client._lock = _InterleaveLock()  # type: ignore[assignment]
    try:
        client._service_requests(10.1, state)
    finally:
        client._lock = real_lock

    assert client._want_mode == "Hold"
    client._service_requests(10.2, state)
    assert len(conn.mav.commands) == 2
    assert conn.mav.commands[-1][5] == 4  # PX4 main mode auto
    assert conn.mav.commands[-1][6] == 3  # PX4 sub-mode loiter (Hold)


class _FakeMsg:
    def __init__(self, msg_type: str, *, src_sys: int = 1, src_comp: int = 1, **attrs) -> None:
        self._type = msg_type
        self._src_sys = src_sys
        self._src_comp = src_comp
        for key, value in attrs.items():
            setattr(self, key, value)

    def get_type(self) -> str:
        return self._type

    def get_srcSystem(self) -> int:
        return self._src_sys

    def get_srcComponent(self) -> int:
        return self._src_comp


def _heartbeat(mode_name: str, *, armed: bool = False, src_sys: int = 1) -> _FakeMsg:
    from pymavlink import mavutil

    main_name, sub = px4mod._MODES[mode_name]
    custom_mode = (px4mod._PX4_MAIN[main_name] << 16) | (sub << 24)
    base_mode = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED if armed else 0
    return _FakeMsg("HEARTBEAT", src_sys=src_sys, base_mode=base_mode, custom_mode=custom_mode)


def _mode_ack(result: int, *, src_sys: int = 1, src_comp: int = 1) -> _FakeMsg:
    from pymavlink import mavutil

    return _FakeMsg(
        "COMMAND_ACK",
        src_sys=src_sys,
        src_comp=src_comp,
        command=mavutil.mavlink.MAV_CMD_DO_SET_MODE,
        result=result,
    )


def test_mode_cancellation_before_ack_and_heartbeat_sends_replacement_instead_of_clearing() -> None:
    """Cancelling back to the prior mode sends the replacement and waits for both replies plus a fresh heartbeat."""
    from pymavlink import mavutil

    client, conn = _connected_client()
    state = px4mod._RequestState()
    client._on_msg(_heartbeat("Hold"))

    # Request Offboard -> command goes out right away.
    client.set_mode("Offboard")
    client._service_requests(10.0, state)
    assert len(conn.mav.commands) == 1
    assert conn.mav.commands[-1][5] == 6  # OFFBOARD

    # Cancel back to Hold before Offboard confirms: stale cached _mode ("Hold") must not clear it;
    # Hold goes on the wire right away to override the in-flight Offboard.
    client.set_mode("Hold")
    client._service_requests(10.1, state)
    assert len(conn.mav.commands) == 2
    assert conn.mav.commands[-1][5] == 4  # PX4 main mode auto
    assert conn.mav.commands[-1][6] == 3  # PX4 sub-mode loiter (Hold)
    assert client._want_mode == "Hold"

    # Both commands get accepted replies, then a fresh Hold heartbeat arrives -> clears cleanly.
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    # Before a heartbeat newer than the second reply arrives, keep pending.
    client._service_requests(10.15, state)
    assert client._want_mode == "Hold"
    assert len(conn.mav.commands) == 2

    client._on_msg(_heartbeat("Hold"))
    client._service_requests(10.2, state)
    assert client._want_mode is None


def test_mode_cancellation_survives_delayed_heartbeat_and_lost_replacement() -> None:
    """A delayed pre-override heartbeat can't clear a lost replacement mode command."""
    from pymavlink import mavutil

    client, conn = _connected_client()
    state = px4mod._RequestState()
    client._on_msg(_heartbeat("Hold"))

    # Switch to Offboard, then cancel back to Hold right away; suppose the Hold packet drops.
    client.set_mode("Offboard")
    client._service_requests(10.0, state)
    client.set_mode("Hold")
    client._service_requests(10.1, state)
    assert len(conn.mav.commands) == 2

    # PX4 processes Offboard (sending reply #1) while a delayed pre-Offboard HEARTBEAT(Hold) arrives.
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(10.2, state)
    assert client._want_mode == "Hold"

    # After 1 s cooldown the pump retries Hold.
    client._service_requests(11.2, state)
    assert len(conn.mav.commands) == 3
    assert conn.mav.commands[-1][5] == 4
    assert conn.mav.commands[-1][6] == 3

    # IN_PROGRESS and rejected replies must not clear the conflict even with a Hold heartbeat.
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_IN_PROGRESS))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(11.3, state)
    assert client._want_mode == "Hold"

    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_TEMPORARILY_REJECTED))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(11.4, state)
    assert client._want_mode == "Hold"

    # A second retry succeeds and a fresh Hold heartbeat arrives -> clears.
    client._service_requests(12.3, state)
    assert len(conn.mav.commands) == 4
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(12.4, state)
    assert client._want_mode is None


def test_mode_ack_accepted_when_target_component_is_broadcast_zero() -> None:
    """Broadcast ``target_component=0`` still accepts autopilot component-1 mode replies."""
    from pymavlink import mavutil

    client, conn = _connected_client()
    conn.target_component = 0
    client._compid = 0
    state = px4mod._RequestState()
    client._on_msg(_heartbeat("Hold"))

    client.set_mode("Offboard")
    client._service_requests(10.0, state)
    client.set_mode("Hold")
    client._service_requests(10.1, state)
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED, src_comp=mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1))
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED, src_comp=mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(10.2, state)
    assert client._want_mode is None


def test_mode_override_after_prior_replies_does_not_overcount_in_flight() -> None:
    """Already answered mode sends don't inflate the reply target on a later override."""
    from pymavlink import mavutil

    client, conn = _connected_client()
    state = px4mod._RequestState()
    client._on_msg(_heartbeat("Hold"))

    # Four denied Offboard attempts all produce replies before the caller switches back to Hold.
    client.set_mode("Offboard")
    for idx in range(4):
        client._service_requests(10.0 + idx * 1.1, state)
        client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_TEMPORARILY_REJECTED))
    assert len(conn.mav.commands) == 4

    # Switching to Hold needs only Hold's own accepted reply plus a fresh heartbeat, with no extra retry.
    client.set_mode("Hold")
    client._service_requests(13.8, state)
    assert len(conn.mav.commands) == 5
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(13.9, state)
    assert client._want_mode is None


def test_close_preserves_mission_results_and_guards_stale_mission_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing keeps mission summary methods readable while gating stale ``MISSION_REQUEST_INT`` packets."""
    from pymavlink import mavutil

    from nexus_uav._src.peers.px4_sitl.qgc_plan import MissionItem, Plan

    item = MissionItem(seq=0, frame=3, command=16, autocontinue=True, params=(0, 0, 0, 0), x=0, y=0, z=5.0)
    client, _ = _connected_client()
    client.upload_mission((item,))
    client._on_msg(_FakeMsg("MISSION_ACK", type=0))
    client._reached = 0
    client.close()
    assert client.mission_uploaded() is True
    assert client.mission_ack() == 0
    assert client.mission_count() == 1
    assert client.mission_complete() is True

    # Before the first heartbeat after reopen (_sysid/_compid are None), a stale request is a safe no-op.
    conn2 = _FakeConn()
    client._mav = conn2
    client._on_msg(_FakeMsg("MISSION_REQUEST_INT", seq=0))
    assert not conn2.mav.mission_items

    # After reconnect without a new upload_mission(), stale requests stay ignored.
    client._sysid = 1
    client._compid = 1
    client._on_msg(_FakeMsg("MISSION_REQUEST_INT", seq=0))
    assert not conn2.mav.mission_items

    # Queueing upload_mission() before open() preserves the queued items across open().
    client.close()
    client.upload_mission(Plan(home=(47.0, 8.0, 400.0), items=(item,)))
    conn3 = _FakeConn()
    monkeypatch.setattr(mavutil, "mavlink_connection", lambda *a, **kw: conn3)
    client.open()
    try:
        assert client._active_transfer is not None and client._active_transfer.active is True
        assert client.mission_count() == 1
    finally:
        client.close()


def test_open_resets_navigation_cache_while_close_preserves_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """``close()`` keeps telemetry readable after exit, while ``open()`` resets the anchor and position cache."""
    from pymavlink import mavutil

    client, _ = _connected_client()
    client._armed = True
    client._mode = "Hold"
    client._lat = 47.397742
    client._lon = 8.545594
    client._amsl = 488.0
    client._rel_alt = 5.0
    client._anchor = (47.397742, 8.545594, 483.0)
    client.upload_mission(())
    client._on_msg(_FakeMsg("MISSION_ACK", type=0))

    client.close()
    assert client.mode() == "Hold"
    assert client.is_armed() is True
    assert client.mission_uploaded() is True
    assert client.mission_ack() == 0

    conn2 = _FakeConn()
    monkeypatch.setattr(mavutil, "mavlink_connection", lambda *a, **kw: conn2)
    client.open()
    try:
        assert client._anchor is None
        assert client._lat is None
        assert client._lon is None
        assert client._amsl is None
        assert client._rel_alt is None
        assert client.mode() == ""
        assert client.is_armed() is False
        assert client.mission_uploaded() is False
        assert client.mission_ack() is None
    finally:
        client.close()


@pytest.mark.usefixtures("warp_cpu")
def test_quad_catalog_vehicle_builds_rotor_propulsion_and_allocation() -> None:
    """The bundled open ``quad`` vehicle loads into ``RotorPropulsion`` with consecutive channels ``0..3``."""
    import newton

    from nexus_uav import Catalog, RotorPropulsion
    from nexus_uav.examples._lib import build_allocation

    usd_path = str(Catalog.from_yaml().fetch_vehicle("quad"))
    mb = newton.ModelBuilder()
    mb.add_usd(usd_path, floating=True)
    model = mb.finalize()
    chain = RotorPropulsion(model, usd_path)
    assert chain.num_rotors == 4
    assert [r.channel for r in chain.rotors] == [0, 1, 2, 3]
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_q = state.body_q.numpy()
    B, B_inv, spins = build_allocation(
        body_q[:, :3],
        body_q[:, 3:7],
        int(chain.rotor_bases[0, 0]),
        chain.rotor_bodies[0],
        [r.propeller["cd"] for r in chain.rotors],
    )
    assert B.shape == (4, 4) and B_inv.shape == (4, 4)
    assert np.all(np.isfinite(B)) and np.all(np.isfinite(B_inv))
    assert np.allclose(B @ B_inv, np.eye(4), atol=1e-6)
    assert np.array_equal(spins, np.array([1.0, 1.0, -1.0, -1.0]))
    assert usd_path.endswith(".usdz")


def test_cancel_mode_stops_retrying_pending_mode() -> None:
    """``cancel_mode()`` clears pending mode, restart, and arm requests, neutralizes gestures, and blocks races."""
    client, conn = _connected_client()
    client._rel_alt = 0.0
    state = px4mod._RequestState()
    client.takeoff(5.0)
    client._want_restart = True
    client._service_requests(10.0, state)
    assert len(conn.mav.commands) == 1

    client.cancel_mode()
    assert client._want_mode is None
    assert client._want_arm is False
    assert client._arm_gesture is False
    assert client._want_restart is False
    client._service_requests(25.0, state)
    assert len(conn.mav.commands) == 1

    # Active stick gesture restores neutral sticks immediately upon cancel_mode().
    client._mode = "Altitude"
    client.arm(gesture=True)
    client._service_requests(client._arm_since + 10.0, state)
    assert client._rc == (0, 0, 0, 1000)
    client.cancel_mode()
    assert client._rc == (0, 0, 500, 0)
    assert client._want_arm is False
    assert client._arm_gesture is False

    # Racing cancel_mode() before arm send sends zero arm commands.
    client._mode = "Takeoff"
    client.arm()
    real_lock = client._lock
    cancelled_arm = False

    class _CancelArmOnCheck:
        def __enter__(self):
            real_lock.acquire()
            return self

        def __exit__(self, *exc):
            nonlocal cancelled_arm
            real_lock.release()
            if not cancelled_arm:
                cancelled_arm = True
                client.cancel_mode()

    client._lock = _CancelArmOnCheck()  # type: ignore[assignment]
    try:
        client._service_requests(client._arm_since + 20.0, state)
    finally:
        client._lock = real_lock
    assert len(conn.mav.commands) == 1

    # Racing cancel_mode() between snapshot and lock reacquisition sends zero DO_SET_MODE commands.
    client.set_mode("Hold")
    cancelled = False

    class _CancelOnFirstExit:
        def __enter__(self):
            real_lock.acquire()
            return self

        def __exit__(self, *exc):
            nonlocal cancelled
            real_lock.release()
            if not cancelled:
                cancelled = True
                client.cancel_mode()

    client._lock = _CancelOnFirstExit()  # type: ignore[assignment]
    try:
        client._service_requests(30.0, state)
    finally:
        client._lock = real_lock
    assert len(conn.mav.commands) == 1


def test_peripheral_heartbeat_does_not_hijack_autopilot_component() -> None:
    """A forwarded peripheral heartbeat (component 154) doesn't hijack connection or reject autopilot replies."""
    from pymavlink import mavutil

    client = OffboardClient("udp:127.0.0.1:0", system_id=1)
    conn = _FakeConn()
    conn.target_component = 0
    client._mav = conn

    # Gimbal heartbeat on component 154 arrives first -> ignored.
    gimbal_hb = _FakeMsg("HEARTBEAT", src_sys=1, src_comp=154, base_mode=0, custom_mode=0)
    client._on_msg(gimbal_hb)
    assert not client.connected
    assert client._compid is None

    # Autopilot heartbeat on component 1 connects to component 1 and accepts component-1 mode replies.
    ap_hb = _heartbeat("Hold")
    client._on_msg(ap_hb)
    assert client.connected
    assert client._compid == mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1

    state = px4mod._RequestState()
    client.set_mode("Offboard")
    client._service_requests(10.0, state)
    client.set_mode("Hold")
    client._service_requests(10.1, state)
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED, src_comp=mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1))
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED, src_comp=mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(10.2, state)
    assert client._want_mode is None


def test_late_reply_from_prior_streak_does_not_clear_lost_override() -> None:
    """A late reply from an earlier heartbeat-settled mode can't clear a later lost override."""
    from pymavlink import mavutil

    client, conn = _connected_client()
    state = px4mod._RequestState()
    client._on_msg(_heartbeat("Position"))

    # Earlier Hold request settles by heartbeat before its reply arrives.
    client.set_mode("Hold")
    client._service_requests(10.0, state)
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(10.1, state)
    assert client._want_mode is None

    # Next streak sends Offboard; the late Hold reply arrives; caller cancels back to Hold (packet drops).
    client.set_mode("Offboard")
    client._service_requests(10.2, state)
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))  # late Hold reply (#1)
    client.set_mode("Hold")
    client._service_requests(10.3, state)

    # Offboard reply (#2) plus a delayed Hold heartbeat must not clear Hold; retry still fires.
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(10.4, state)
    assert client._want_mode == "Hold"

    # Retried Hold gets reply (#3) plus fresh heartbeat -> clears.
    client._service_requests(11.4, state)
    assert len(conn.mav.commands) == 4
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(11.5, state)
    assert client._want_mode is None


def test_unsolicited_pre_send_and_late_post_override_replies_do_not_bypass_retry() -> None:
    """Pre-send replies never count, and late prior-streak replies arriving after override can't clear lost Hold."""
    from pymavlink import mavutil

    # Unsolicited replies before connect or before any DO_SET_MODE send don't increment _mode_ack_seq.
    client = OffboardClient("udp:127.0.0.1:0", system_id=1)
    conn = _FakeConn()
    client._mav = conn
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    assert client._mode_ack_seq == 0
    client._on_msg(_heartbeat("Position"))
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    assert client._mode_ack_seq == 0

    state = px4mod._RequestState()
    # Streak 1: Hold settles by heartbeat before its reply arrives.
    client.set_mode("Hold")
    client._service_requests(10.0, state)
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(10.1, state)
    assert client._want_mode is None

    # Streak 2: Offboard goes out, caller cancels back to Hold (lost) BEFORE either earlier reply arrives.
    client.set_mode("Offboard")
    client._service_requests(10.2, state)
    client.set_mode("Hold")
    client._service_requests(10.3, state)

    # Both earlier replies (Hold #1 + Offboard #2) plus a delayed Hold heartbeat must still keep Hold pending.
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(10.4, state)
    assert client._want_mode == "Hold"

    # Retried Hold gets reply (#3) plus fresh heartbeat -> clears.
    client._service_requests(11.4, state)
    assert len(conn.mav.commands) == 4
    client._on_msg(_mode_ack(mavutil.mavlink.MAV_RESULT_ACCEPTED))
    client._on_msg(_heartbeat("Hold"))
    client._service_requests(11.5, state)
    assert client._want_mode is None
