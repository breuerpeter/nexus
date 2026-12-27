"""End-to-end MAVLink protocol tests for ``OffboardClient`` against an in-process pymavlink server.

Each test pairs a real ``OffboardClient`` (with its background pump thread over local User Datagram
Protocol (UDP) loopback) with a lightweight in-process MAVLink 2 autopilot server speaking genuine
``pymavlink`` packets, touching no Docker container or external port.
"""

from __future__ import annotations

import math
import os
import re
import socket
import struct
import threading
import time
from collections.abc import Callable

import pytest

pytest.importorskip("pymavlink")

os.environ.setdefault("MAVLINK20", "1")
os.environ.setdefault("MAVLINK_DIALECT", "common")

from pymavlink import mavutil

from nexus_uav.px4 import (
    FRAME_GLOBAL,
    NAV_FENCE_CIRCLE_EXCLUSION,
    NAV_FENCE_POLYGON_VERTEX_INCLUSION,
    NAV_RALLY_POINT,
    NAV_WAYPOINT,
    CommandError,
    MissionItem,
    OffboardClient,
    geofence_circle,
    geofence_polygon,
    rally_point,
)

ml = mavutil.mavlink


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _pack_int32_as_float(value: int) -> float:
    return struct.unpack("<f", struct.pack("<i", value))[0]


def _unpack_float_as_int32(value: float) -> int:
    return struct.unpack("<i", struct.pack("<f", value))[0]


class _FakeMavlinkAutopilot:
    """In-process MAVLink 2 autopilot over local UDP for testing ``OffboardClient`` protocol paths."""

    def __init__(self, client_port: int, *, system_id: int = 1, component_id: int = 1) -> None:
        self.client_addr = ("127.0.0.1", client_port)
        self.system_id = system_id
        self.component_id = component_id
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.settimeout(0.01)
        self._mav = ml.MAVLink(None, srcSystem=system_id, srcComponent=component_id)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        # Configurable autopilot state and fault switches.
        self.armed = False
        self.custom_mode = 0
        self.system_status = ml.MAV_STATE_STANDBY
        self.heartbeat_period = 0.03
        self.heartbeat_enabled = True
        self.boot_ms = 50_000

        # Parameters: name -> (param_type, value_as_int_or_float)
        self.params: dict[str, tuple[int, float | int]] = {
            "COM_DISARM_PRFLT": (ml.MAV_PARAM_TYPE_REAL32, 10.0),
            "MIS_TAKEOFF_ALT": (ml.MAV_PARAM_TYPE_REAL32, 5.0),
            "CA_ROTOR_COUNT": (ml.MAV_PARAM_TYPE_INT32, 4),
            "RO_PARAM": (ml.MAV_PARAM_TYPE_REAL32, 3.5),
            "CLAMP_PARAM": (ml.MAV_PARAM_TYPE_REAL32, 1.0),
        }
        self.readonly_params: set[str] = {"RO_PARAM"}
        self.clamp_max: dict[str, float] = {"CLAMP_PARAM": 2.0}

        # Command hooks and recorded wire history.
        self.command_handler: Callable[[object], tuple[int, list[tuple[int, str]], bool] | None] | None = None
        self.commands_seen: list[tuple[int, int, tuple[float, ...]]] = []

        # Mission / geofence / rally protocol state.
        self.missions: dict[int, list[object]] = {0: [], 1: [], 2: []}
        self.cleared_types: list[int] = []
        self.current_seq = 0
        self.mission_ack_override: dict[int, int] = {}
        self.drop_mission_ack: set[int] = set()
        self.send_stray_mission_ack_before: dict[int, int] = {}
        self._rx_type: int | None = None
        self._rx_expected = 0
        self._rx_items: list[object] = []

        # MAVLink shell (SERIAL_CONTROL) state.
        self.shell_enabled = True
        self.shell_prompt = "pxh> "
        self.shell_echo = True
        self.shell_split_prompt = False
        self.shell_drop_prompt = False
        self.shell_handler: Callable[[str], str] = lambda cmd: f"ran: {cmd}\n"
        self.shell_packets_seen: list[tuple[int, int, int, bytes]] = []
        self._shell_rx = bytearray()

        # Reboot behavior hooks.
        self.reboot_allowed = True
        self.reboot_mode = "gap"  # "gap" | "boot_state" | "boot_ms" | "never_down" | "never_return"
        self.reboot_gap_s = 0.25
        self.reboot_lose_param: str | None = None

    def start(self) -> _FakeMavlinkAutopilot:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="fake-mav-autopilot", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._sock.close()

    def __enter__(self) -> _FakeMavlinkAutopilot:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def send_msg(self, msg) -> None:
        with self._lock:
            raw = msg.pack(self._mav)
        self._sock.sendto(raw, self.client_addr)

    def send_heartbeat(self, *, status: int | None = None) -> None:
        base_mode = ml.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        if self.armed:
            base_mode |= ml.MAV_MODE_FLAG_SAFETY_ARMED
        msg = self._mav.heartbeat_encode(
            ml.MAV_TYPE_QUADROTOR,
            ml.MAV_AUTOPILOT_PX4,
            base_mode,
            self.custom_mode,
            self.system_status if status is None else status,
        )
        self.send_msg(msg)

    def send_statustext(self, text: str, *, severity: int = ml.MAV_SEVERITY_INFO, chunk_id: int = 0) -> None:
        raw = text.encode("utf-8")
        if chunk_id == 0:
            self.send_msg(self._mav.statustext_encode(severity, raw[:50], 0, 0))
            return
        chunks = [raw[i : i + 50] for i in range(0, len(raw), 50)] or [b""]
        if len(chunks[-1]) == 50:
            chunks.append(b"")
        for seq, chunk in enumerate(chunks):
            self.send_msg(self._mav.statustext_encode(severity, chunk, chunk_id, seq))

    def send_attitude(self, boot_ms: int) -> None:
        self.send_msg(self._mav.attitude_encode(boot_ms, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def _send_param_value(self, name: str, index: int) -> None:
        ptype, val = self.params[name]
        wire = _pack_int32_as_float(int(val)) if ptype == ml.MAV_PARAM_TYPE_INT32 else float(val)
        msg = self._mav.param_value_encode(name.encode("ascii"), wire, ptype, len(self.params), index)
        self.send_msg(msg)

    def _send_serial_reply(self, payload: bytes) -> None:
        if self.shell_split_prompt and len(payload) > 3:
            # Force a split directly inside the trailing prompt (for example "px" | "h> ").
            head = payload[:-3]
            parts = [head[i : i + 70] for i in range(0, len(head), 70)] + [payload[-3:]]
        else:
            parts = [payload[i : i + 70] for i in range(0, len(payload), 70)]
        for part in parts:
            padded = list(part.ljust(70, b"\x00"))
            msg = self._mav.serial_control_encode(
                ml.SERIAL_CONTROL_DEV_SHELL,
                ml.SERIAL_CONTROL_FLAG_REPLY,
                0,
                0,
                len(part),
                padded,
            )
            self.send_msg(msg)

    def _run_reboot_sequence(self) -> None:
        if self.reboot_mode == "never_down":
            return
        if self.reboot_mode == "gap":
            self.heartbeat_enabled = False
            time.sleep(self.reboot_gap_s)
            if self.reboot_lose_param is not None and self.reboot_lose_param in self.params:
                ptype, _ = self.params[self.reboot_lose_param]
                self.params[self.reboot_lose_param] = (ptype, 999 if ptype == ml.MAV_PARAM_TYPE_INT32 else 999.0)
            self.armed = False
            self.heartbeat_enabled = True
            self.send_heartbeat(status=ml.MAV_STATE_STANDBY)
        elif self.reboot_mode == "never_return":
            self.heartbeat_enabled = False
        elif self.reboot_mode == "boot_state":
            self.heartbeat_enabled = False
            time.sleep(0.03)
            self.send_heartbeat(status=ml.MAV_STATE_BOOT)
            time.sleep(0.01)
            self.heartbeat_enabled = True
            self.send_heartbeat(status=ml.MAV_STATE_STANDBY)
        elif self.reboot_mode == "boot_ms":
            time.sleep(0.03)
            self.boot_ms = 50
            self.send_attitude(self.boot_ms)
            self.send_heartbeat(status=ml.MAV_STATE_STANDBY)

    def _handle(self, msg) -> None:
        kind = msg.get_type()
        if kind == "COMMAND_LONG":
            params = (msg.param1, msg.param2, msg.param3, msg.param4, msg.param5, msg.param6, msg.param7)
            self.commands_seen.append((int(msg.command), int(msg.confirmation), params))
            if self.command_handler is not None:
                custom = self.command_handler(msg)
                if custom is not None:
                    result, statuses, send_in_progress = custom
                    if send_in_progress:
                        self.send_msg(self._mav.command_ack_encode(msg.command, ml.MAV_RESULT_IN_PROGRESS))
                    for sev, txt in statuses:
                        self.send_statustext(txt, severity=sev)
                    self.send_msg(self._mav.command_ack_encode(msg.command, result))
                    return
            if msg.command == ml.MAV_CMD_COMPONENT_ARM_DISARM:
                if msg.param1 > 0.5:
                    self.armed = True
                else:
                    self.armed = False
                self.send_msg(self._mav.command_ack_encode(msg.command, ml.MAV_RESULT_ACCEPTED))
            elif msg.command == ml.MAV_CMD_DO_FLIGHTTERMINATION:
                if msg.param1 > 0.5 and self.armed:
                    self.armed = False
                    self.send_statustext("Flight termination activated", severity=ml.MAV_SEVERITY_CRITICAL)
                    self.send_msg(self._mav.command_ack_encode(msg.command, ml.MAV_RESULT_ACCEPTED))
                else:
                    self.send_statustext("Termination denied: not armed", severity=ml.MAV_SEVERITY_ERROR)
                    self.send_msg(self._mav.command_ack_encode(msg.command, ml.MAV_RESULT_DENIED))
            elif msg.command == ml.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN:
                if round(msg.param1) == 1 and self.reboot_allowed and not self.armed:
                    self.send_msg(self._mav.command_ack_encode(msg.command, ml.MAV_RESULT_ACCEPTED))
                    threading.Thread(target=self._run_reboot_sequence, daemon=True).start()
                else:
                    self.send_statustext("Reboot denied while armed", severity=ml.MAV_SEVERITY_ERROR)
                    self.send_msg(self._mav.command_ack_encode(msg.command, ml.MAV_RESULT_DENIED))
        elif kind == "PARAM_REQUEST_READ":
            names = list(self.params)
            if msg.param_index >= 0:
                if msg.param_index < len(names):
                    self._send_param_value(names[msg.param_index], msg.param_index)
            else:
                pid = msg.param_id.split("\x00", 1)[0]
                if pid in self.params:
                    self._send_param_value(pid, names.index(pid))
        elif kind == "PARAM_SET":
            pid = msg.param_id.split("\x00", 1)[0]
            if pid not in self.params:
                return
            names = list(self.params)
            cur_type, _cur_val = self.params[pid]
            if pid in self.readonly_params:
                self.send_statustext(f"Parameter {pid} is read-only", severity=ml.MAV_SEVERITY_WARNING)
                self._send_param_value(pid, names.index(pid))
                return
            if msg.param_type != cur_type:
                self.send_statustext(f"Parameter {pid} type mismatch", severity=ml.MAV_SEVERITY_ERROR)
                self._send_param_value(pid, names.index(pid))
                return
            if cur_type == ml.MAV_PARAM_TYPE_INT32:
                self.params[pid] = (cur_type, _unpack_float_as_int32(msg.param_value))
            else:
                new_val = float(msg.param_value)
                if pid in self.clamp_max:
                    new_val = min(new_val, self.clamp_max[pid])
                self.params[pid] = (cur_type, new_val)
            self._send_param_value(pid, names.index(pid))
        elif kind == "MISSION_SET_CURRENT":
            seq = int(msg.seq)
            if seq < len(self.missions[ml.MAV_MISSION_TYPE_MISSION]):
                self.current_seq = seq
                self.send_msg(self._mav.mission_current_encode(seq))
            else:
                self.send_statustext("WPM: WP CURR CMD: Not in list", severity=ml.MAV_SEVERITY_CRITICAL)
        elif kind == "MISSION_CLEAR_ALL":
            mtype = int(msg.mission_type)
            self.cleared_types.append(mtype)
            self.missions[mtype] = []
            if mtype in self.drop_mission_ack:
                return
            ack_code = self.mission_ack_override.get(mtype, ml.MAV_MISSION_ACCEPTED)
            self.send_msg(self._mav.mission_ack_encode(msg.get_srcSystem(), msg.get_srcComponent(), ack_code, mtype))
        elif kind == "MISSION_COUNT":
            mtype = int(msg.mission_type)
            if mtype in self.send_stray_mission_ack_before:
                stray_type = self.send_stray_mission_ack_before.pop(mtype)
                self.send_msg(
                    self._mav.mission_ack_encode(
                        msg.get_srcSystem(), msg.get_srcComponent(), ml.MAV_MISSION_ACCEPTED, stray_type
                    )
                )
            if mtype in self.drop_mission_ack:
                return
            count = int(msg.count)
            if count == 0:
                self.missions[mtype] = []
                ack_code = self.mission_ack_override.get(mtype, ml.MAV_MISSION_ACCEPTED)
                self.send_msg(
                    self._mav.mission_ack_encode(msg.get_srcSystem(), msg.get_srcComponent(), ack_code, mtype)
                )
                return
            self._rx_type = mtype
            self._rx_expected = count
            self._rx_items = []
            self.send_msg(self._mav.mission_request_int_encode(msg.get_srcSystem(), msg.get_srcComponent(), 0, mtype))
        elif kind == "MISSION_ITEM_INT":
            mtype = int(msg.mission_type)
            if self._rx_type != mtype or int(msg.seq) != len(self._rx_items):
                return
            self._rx_items.append(msg)
            if len(self._rx_items) < self._rx_expected:
                self.send_msg(
                    self._mav.mission_request_int_encode(
                        msg.get_srcSystem(), msg.get_srcComponent(), len(self._rx_items), mtype
                    )
                )
            else:
                self.missions[mtype] = list(self._rx_items)
                self._rx_type = None
                ack_code = self.mission_ack_override.get(mtype, ml.MAV_MISSION_ACCEPTED)
                if ack_code != ml.MAV_MISSION_ACCEPTED:
                    self.send_statustext(f"Rejected transfer type {mtype}", severity=ml.MAV_SEVERITY_ERROR)
                self.send_msg(
                    self._mav.mission_ack_encode(msg.get_srcSystem(), msg.get_srcComponent(), ack_code, mtype)
                )
        elif kind == "SERIAL_CONTROL":
            raw_chunk = bytes(msg.data[: int(msg.count)])
            self.shell_packets_seen.append((int(msg.device), int(msg.flags), int(msg.count), raw_chunk))
            if not self.shell_enabled or msg.device != ml.SERIAL_CONTROL_DEV_SHELL:
                return
            if (msg.flags & ml.SERIAL_CONTROL_FLAG_RESPOND) == 0:
                self._shell_rx.clear()
                return
            self._shell_rx.extend(raw_chunk)
            while b"\n" in self._shell_rx:
                line_bytes, _, rest = self._shell_rx.partition(b"\n")
                self._shell_rx = bytearray(rest)
                cmd_str = line_bytes.decode("utf-8", errors="replace")
                out = self.shell_handler(cmd_str)
                reply = bytearray()
                if self.shell_echo:
                    reply.extend((cmd_str + "\r\n").encode("utf-8"))
                reply.extend(out.encode("utf-8"))
                if not self.shell_drop_prompt:
                    reply.extend(self.shell_prompt.encode("utf-8"))
                self._send_serial_reply(bytes(reply))

    def _run(self) -> None:
        last_hb = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if self.heartbeat_enabled and now - last_hb >= self.heartbeat_period:
                self.send_heartbeat()
                last_hb = now
            try:
                data, _addr = self._sock.recvfrom(4096)
            except TimeoutError:
                continue
            except OSError:
                break
            msgs = self._mav.parse_buffer(data) or []
            for msg in msgs:
                self._handle(msg)


def _connected_pair():
    """Return ``(autopilot, client)`` connected over local ephemeral UDP loopback."""
    port = _free_udp_port()
    ap = _FakeMavlinkAutopilot(port).start()
    client = OffboardClient(f"udpin:127.0.0.1:{port}", system_id=1).open()
    deadline = time.monotonic() + 3.0
    while not client.connected and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client.connected, "OffboardClient did not receive heartbeat from fake autopilot"
    return ap, client


# ---- STATUSTEXT buffering, chunking, and waiting -------------------------------------------------


def test_statustext_buffering_chunk_reassembly_and_wait():
    ap, client = _connected_pair()
    try:
        t0 = time.monotonic()
        ap.send_statustext("Preflight ready", severity=ml.MAV_SEVERITY_INFO)
        msg = client.wait_status_text("Preflight ready", timeout=2.0, since=t0)
        assert msg.severity == ml.MAV_SEVERITY_INFO
        assert msg.timestamp >= t0

        # MAVLink 2 chunked STATUSTEXT (>50 chars) reassembles into one StatusText entry.
        long_msg = "A" * 50 + "B" * 50 + " tail error detail"
        t1 = time.monotonic()
        ap.send_statustext(long_msg, severity=ml.MAV_SEVERITY_CRITICAL, chunk_id=7)
        matched = client.wait_status_text(re.compile(r"tail error"), timeout=2.0, since=t1)
        assert matched.text == long_msg
        assert matched.severity == ml.MAV_SEVERITY_CRITICAL

        # Exact 50-byte chunked message followed by empty terminator chunk reassembles cleanly.
        exact50 = "X" * 50
        t2 = time.monotonic()
        ap.send_statustext(exact50, severity=ml.MAV_SEVERITY_WARNING, chunk_id=9)
        matched50 = client.wait_status_text(exact50, timeout=2.0, since=t2)
        assert matched50.text == exact50

        # since= filters earlier entries out and timeout includes recent status context.
        t3 = time.monotonic()
        assert client.status_texts(since=t3) == []
        ap.send_statustext("unrelated info", severity=ml.MAV_SEVERITY_INFO)
        client.wait_status_text("unrelated info", timeout=2.0, since=t3)
        with pytest.raises(TimeoutError, match=r"unrelated info"):
            client.wait_status_text("never happens", timeout=0.15, since=t3)
        with pytest.raises(TypeError, match="pattern"):
            client.wait_status_text(123, timeout=1.0)  # type: ignore[arg-type]
    finally:
        client.close()
        ap.stop()


# ---- Command acknowledgment, arm(check=True), try_arm(), and verified param writes ---------------


def test_arm_check_and_try_arm_capture_acceptance_and_refusal_reasons():
    ap, client = _connected_pair()
    try:
        # Simulate preflight denial preceded by IN_PROGRESS and a STATUSTEXT reason.
        ap.command_handler = lambda msg: (
            (
                ml.MAV_RESULT_TEMPORARILY_REJECTED,
                [(ml.MAV_SEVERITY_CRITICAL, "Arming denied: Compass 0 uncalibrated")],
                True,
            )
            if msg.command == ml.MAV_CMD_COMPONENT_ARM_DISARM
            else None
        )
        ack = client.try_arm(timeout=2.0)
        assert not ack.accepted
        assert ack.result == ml.MAV_RESULT_TEMPORARILY_REJECTED
        assert ack.result_name == "TEMPORARILY_REJECTED"
        assert any("Compass 0 uncalibrated" in s.text for s in ack.status_texts)
        assert client.last_command_ack(ml.MAV_CMD_COMPONENT_ARM_DISARM) == ack

        with pytest.raises(CommandError, match=r"TEMPORARILY_REJECTED.*Compass 0 uncalibrated") as exc_info:
            client.arm(check=True, timeout=2.0)
        assert exc_info.value.ack.result == ml.MAV_RESULT_TEMPORARILY_REJECTED

        # Combining check=True with gesture=True fails eagerly.
        with pytest.raises(ValueError, match="gesture"):
            client.arm(gesture=True, check=True)

        # Force-arm passes PX4's 21196 magic value in param2 and succeeds when accepted.
        ap.command_handler = None
        accepted = client.arm(check=True, force=True, timeout=2.0)
        assert accepted is not None and accepted.accepted and accepted.result_name == "ACCEPTED"
        assert ap.commands_seen[-1][0] == ml.MAV_CMD_COMPONENT_ARM_DISARM
        assert ap.commands_seen[-1][2][:2] == (1.0, 21196.0)
    finally:
        client.close()
        ap.stop()


def test_param_set_and_param_set_int_verify_acceptance_rejection_and_timeout():
    ap, client = _connected_pair()
    try:
        assert client.param_set("MIS_TAKEOFF_ALT", 12.25, verify=True, timeout=2.0) == pytest.approx(12.25)
        assert client.param_set_int("CA_ROTOR_COUNT", 6, verify=True, timeout=2.0) == 6
        assert ap.params["CA_ROTOR_COUNT"] == (ml.MAV_PARAM_TYPE_INT32, 6)

        # Read-only parameter write echoes unchanged value -> RuntimeError with status reason.
        with pytest.raises(RuntimeError, match=r"rejected parameter write 'RO_PARAM'.*read-only"):
            client.param_set("RO_PARAM", 9.0, verify=True, timeout=2.0)

        # Clamped parameter write echoes clamped value -> RuntimeError.
        with pytest.raises(RuntimeError, match=r"rejected parameter write 'CLAMP_PARAM'"):
            client.param_set("CLAMP_PARAM", 5.0, verify=True, timeout=2.0)

        # Type mismatch (writing INT32 param via float param_set or vice versa) -> RuntimeError.
        with pytest.raises(RuntimeError, match=r"rejected parameter write 'CA_ROTOR_COUNT'"):
            client.param_set("CA_ROTOR_COUNT", 6.0, verify=True, timeout=2.0)
        with pytest.raises(RuntimeError, match=r"rejected parameter write 'MIS_TAKEOFF_ALT'"):
            client.param_set_int("MIS_TAKEOFF_ALT", 10, verify=True, timeout=2.0)

        # Unknown parameter gets no PARAM_VALUE -> TimeoutError.
        with pytest.raises(TimeoutError, match=r"NO_SUCH_PARAM"):
            client.param_set("NO_SUCH_PARAM", 1.0, verify=True, timeout=0.3)

        # Validation rejects booleans, out-of-range int32, and bad names before sending.
        with pytest.raises(ValueError):
            client.param_set("MIS_TAKEOFF_ALT", True, verify=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            client.param_set_int("CA_ROTOR_COUNT", 1 << 40, verify=True)
    finally:
        client.close()
        ap.stop()


# ---- Flight termination (MAV_CMD_DO_FLIGHTTERMINATION) ------------------------------------------


def test_terminate_sends_do_flighttermination_and_handles_refusal():
    ap, client = _connected_pair()
    try:
        # Denied while disarmed -> raises CommandError with DENIED and STATUSTEXT reason.
        with pytest.raises(CommandError, match=r"DENIED.*Termination denied") as exc_info:
            client.terminate(timeout=2.0)
        assert exc_info.value.ack.command == ml.MAV_CMD_DO_FLIGHTTERMINATION
        assert exc_info.value.ack.result == ml.MAV_RESULT_DENIED

        # Accepted while armed -> returns accepted CommandAck and clears pending requests.
        ap.armed = True
        client.set_mode("Hold")
        ack = client.terminate(timeout=2.0)
        assert ack.accepted
        assert ap.commands_seen[-1][0] == ml.MAV_CMD_DO_FLIGHTTERMINATION
        assert ap.commands_seen[-1][2][0] == 1.0
        assert client._want_mode is None and client._want_arm is False
    finally:
        client.close()
        ap.stop()


# ---- MISSION_SET_CURRENT -> MISSION_CURRENT confirmation ----------------------------------------


def test_set_current_mission_item_confirms_fresh_current_and_times_out_out_of_bounds():
    ap, client = _connected_pair()
    try:
        items = [
            MissionItem(seq=i, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=i, y=i, z=10.0)
            for i in range(4)
        ]
        client.upload_mission(items)
        deadline = time.monotonic() + 3.0
        while not client.mission_uploaded() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.mission_uploaded()

        # Works for non-zero seq and also waits for a fresh confirmation even when seq == 0.
        assert client.set_current_mission_item(2, timeout=2.0) == 2
        assert client.mission_current() == 2
        assert client.set_current_mission_item(0, timeout=2.0) == 0
        assert client.mission_current() == 0

        # Out-of-bounds seq receives no MISSION_CURRENT and includes PX4's STATUSTEXT on timeout.
        with pytest.raises(TimeoutError, match=r"seq 9.*Not in list"):
            client.set_current_mission_item(9, timeout=0.3)

        with pytest.raises(ValueError, match="seq"):
            client.set_current_mission_item(-1)
        with pytest.raises(ValueError, match="seq"):
            client.set_current_mission_item(True)  # type: ignore[arg-type]
    finally:
        client.close()
        ap.stop()


# ---- Shared mission-protocol uploads: geofence and rally points ---------------------------------


def test_upload_and_clear_geofence_and_rally_share_mission_protocol():
    ap, client = _connected_pair()
    try:
        # Upload a mission first to verify fence and rally uploads keep mission state intact.
        wp = MissionItem(seq=0, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=1, y=2, z=15.0)
        client.upload_mission([wp])
        deadline = time.monotonic() + 3.0
        while not client.mission_uploaded() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.mission_uploaded() and client.mission_count() == 1

        # Geofence: combine a 4-vertex inclusion polygon with an exclusion circle, plus a stray
        # mission-type acknowledgment injected mid-transfer that the client ignores.
        verts = [(47.397, 8.545), (47.398, 8.545), (47.398, 8.546), (47.397, 8.546)]
        fence_items = [
            *geofence_polygon(verts, inclusion=True),
            geofence_circle(47.3975, 8.5455, 25.0, inclusion=False),
        ]
        ap.send_stray_mission_ack_before[ml.MAV_MISSION_TYPE_FENCE] = ml.MAV_MISSION_TYPE_MISSION
        assert client.upload_geofence(fence_items, timeout=3.0) == ml.MAV_MISSION_ACCEPTED
        assert client.geofence_ack() == ml.MAV_MISSION_ACCEPTED
        assert client.geofence_count() == 5

        received_fence = ap.missions[ml.MAV_MISSION_TYPE_FENCE]
        assert len(received_fence) == 5
        assert [m.seq for m in received_fence] == [0, 1, 2, 3, 4]
        assert all(m.mission_type == ml.MAV_MISSION_TYPE_FENCE for m in received_fence)
        assert all(m.current == 0 for m in received_fence)
        assert [m.command for m in received_fence] == [
            NAV_FENCE_POLYGON_VERTEX_INCLUSION,
            NAV_FENCE_POLYGON_VERTEX_INCLUSION,
            NAV_FENCE_POLYGON_VERTEX_INCLUSION,
            NAV_FENCE_POLYGON_VERTEX_INCLUSION,
            NAV_FENCE_CIRCLE_EXCLUSION,
        ]
        assert received_fence[0].param1 == pytest.approx(4.0)
        assert received_fence[4].param1 == pytest.approx(25.0)
        assert received_fence[4].frame == FRAME_GLOBAL

        # Clear geofence via MISSION_CLEAR_ALL with MAV_MISSION_TYPE_FENCE.
        assert client.clear_geofence(timeout=3.0) == ml.MAV_MISSION_ACCEPTED
        assert ml.MAV_MISSION_TYPE_FENCE in ap.cleared_types
        assert ap.missions[ml.MAV_MISSION_TYPE_FENCE] == []

        # Rally points: accept both (lat, lon, alt) tuples and MissionItem instances.
        rally_pts = [(47.3972, 8.5452, 30.0), rally_point(47.3978, 8.5458, 45.0, frame=FRAME_GLOBAL)]
        assert client.upload_rally_points(rally_pts, timeout=3.0) == ml.MAV_MISSION_ACCEPTED
        assert client.rally_ack() == ml.MAV_MISSION_ACCEPTED
        assert client.rally_count() == 2

        received_rally = ap.missions[ml.MAV_MISSION_TYPE_RALLY]
        assert len(received_rally) == 2
        assert [m.seq for m in received_rally] == [0, 1]
        assert all(m.mission_type == ml.MAV_MISSION_TYPE_RALLY for m in received_rally)
        assert all(m.command == NAV_RALLY_POINT for m in received_rally)
        assert all(m.current == 0 for m in received_rally)
        assert (received_rally[0].x, received_rally[0].y, received_rally[0].z) == (473972000, 85452000, 30.0)
        assert (received_rally[1].frame, received_rally[1].z) == (FRAME_GLOBAL, 45.0)

        # Clear rally points via MISSION_CLEAR_ALL with MAV_MISSION_TYPE_RALLY.
        assert client.clear_rally_points(timeout=3.0) == ml.MAV_MISSION_ACCEPTED
        assert ml.MAV_MISSION_TYPE_RALLY in ap.cleared_types
        assert ap.missions[ml.MAV_MISSION_TYPE_RALLY] == []

        # Mission state from earlier upload remained intact throughout fence and rally operations.
        assert client.mission_uploaded() and client.mission_count() == 1

        # Rejection and timeout handling.
        ap.mission_ack_override[ml.MAV_MISSION_TYPE_FENCE] = ml.MAV_MISSION_INVALID_PARAM1
        with pytest.raises(RuntimeError, match=r"INVALID_PARAM1.*Rejected transfer type 1"):
            client.upload_geofence([geofence_circle(47.397, 8.545, 50.0)], timeout=2.0)
        ap.mission_ack_override.clear()

        ap.drop_mission_ack.add(ml.MAV_MISSION_TYPE_RALLY)
        with pytest.raises(TimeoutError, match="rally point upload"):
            client.upload_rally_points([(47.397, 8.545, 20.0)], timeout=0.3)
        assert client._active_transfer is not None and not client._active_transfer.active
    finally:
        client.close()
        ap.stop()


# ---- MAVLink shell (SERIAL_CONTROL) -------------------------------------------------------------


def test_shell_command_chunked_io_ansi_stripping_and_disabled_timeout():
    ap, client = _connected_pair()
    try:
        # Multi-chunk output (>70 bytes) with terminal escape codes and a prompt split across chunks.
        long_output = "\x1b[32mline1\x1b[0m\r\n" + ("0123456789" * 12) + "\r\nend\r\n"
        ap.shell_handler = lambda cmd: long_output if cmd.startswith("ver") else f"echo={cmd}\n"
        ap.shell_split_prompt = True

        # Send a long command (>70 bytes) to exercise outgoing multi-chunk SERIAL_CONTROL as well.
        long_cmd = "ver " + ("a" * 80)
        out = client.shell_command(long_cmd, timeout=3.0)
        assert out == "line1\n" + ("0123456789" * 12) + "\nend"

        expected_flags = (
            ml.SERIAL_CONTROL_FLAG_RESPOND | ml.SERIAL_CONTROL_FLAG_EXCLUSIVE | ml.SERIAL_CONTROL_FLAG_MULTI
        )
        assert len(ap.shell_packets_seen) == 2  # 85 bytes split into 70 + 15 byte chunks
        assert all(
            dev == ml.SERIAL_CONTROL_DEV_SHELL and flg == expected_flags for dev, flg, _, _ in ap.shell_packets_seen
        )
        assert [cnt for _, _, cnt, _ in ap.shell_packets_seen] == [70, 15]

        # Empty command output (for example `param save`) returns empty string cleanly.
        ap.shell_split_prompt = False
        ap.shell_prompt = "nsh> \x1b[K"
        ap.shell_handler = lambda _cmd: ""
        assert client.shell_command("param save", timeout=2.0) == ""

        # Partial output without a prompt raises a descriptive TimeoutError.
        ap.shell_drop_prompt = True
        ap.shell_handler = lambda _cmd: "still running..."
        with pytest.raises(TimeoutError, match=r"before prompt.*still running"):
            client.shell_command("hang", timeout=0.25)

        # Shell turned off (no SERIAL_CONTROL replies at all) raises a clear shell-off timeout.
        ap.shell_enabled = False
        ap.shell_drop_prompt = False
        with pytest.raises(TimeoutError, match=r"shell may be disabled"):
            client.shell_command("ver all", timeout=0.25)

        with pytest.raises(ValueError, match="empty"):
            client.shell_command("   ")
        with pytest.raises(TypeError, match="str"):
            client.shell_command(42)  # type: ignore[arg-type]
    finally:
        client.close()
        ap.stop()


# ---- Reboot preserving parameters (MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN) ---------------------------


def test_reboot_gap_boot_state_boot_ms_and_parameter_persistence():
    ap, client = _connected_pair()
    try:
        # 1. Refused while armed -> CommandError immediately.
        ap.armed = True
        with pytest.raises(CommandError, match=r"DENIED.*Reboot denied"):
            client.reboot(timeout=3.0, heartbeat_gap=0.15)
        ap.armed = False

        # 2. Heartbeat-gap reboot preserves an earlier verified parameter write automatically.
        assert client.param_set("MIS_TAKEOFF_ALT", 18.5, verify=True, timeout=2.0) == pytest.approx(18.5)
        assert client.param_set_int("CA_ROTOR_COUNT", 6, verify=True, timeout=2.0) == 6
        ap.reboot_mode = "gap"
        ap.reboot_gap_s = 0.25
        ack = client.reboot(timeout=3.0, heartbeat_gap=0.15)
        assert ack.accepted
        assert ap.commands_seen[-1][0] == ml.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN
        assert ap.commands_seen[-1][2][0] == 1.0

        # 3. Detects a parameter that didn't survive reboot.
        ap.reboot_lose_param = "MIS_TAKEOFF_ALT"
        with pytest.raises(RuntimeError, match=r"MIS_TAKEOFF_ALT.*did not persist across reboot"):
            client.reboot(timeout=3.0, heartbeat_gap=0.15)
        ap.reboot_lose_param = None
        ap.params["MIS_TAKEOFF_ALT"] = (ml.MAV_PARAM_TYPE_REAL32, 18.5)

        # 4. Detects fast reboot via MAV_STATE_BOOT and explicit verify_params.
        ap.reboot_mode = "boot_state"
        ack_boot = client.reboot(timeout=3.0, heartbeat_gap=1.0, verify_params={"COM_DISARM_PRFLT": 10.0})
        assert ack_boot.accepted

        # 5. Detects fast reboot via backwards time_boot_ms jump.
        ap.send_attitude(50_000)
        time.sleep(0.05)
        ap.reboot_mode = "boot_ms"
        ack_ms = client.reboot(timeout=3.0, heartbeat_gap=1.0, verify_params={})
        assert ack_ms.accepted

        # 6. Times out cleanly if autopilot never drops heartbeats or never returns.
        ap.reboot_mode = "never_down"
        with pytest.raises(TimeoutError, match=r"did not drop heartbeats"):
            client.reboot(timeout=0.4, heartbeat_gap=0.15, verify_params={})

        ap.reboot_mode = "never_return"
        with pytest.raises(TimeoutError, match=r"did not resume heartbeats"):
            client.reboot(timeout=0.45, heartbeat_gap=0.15, verify_params={})

        with pytest.raises(ValueError, match="heartbeat_gap"):
            client.reboot(timeout=1.0, heartbeat_gap=1.0)
    finally:
        client.close()
        ap.stop()


def test_reboot_without_prior_writes_probes_parameter_service_responsiveness():
    ap, client = _connected_pair()
    try:
        ap.reboot_mode = "gap"
        ap.reboot_gap_s = 0.2
        ack = client.reboot(timeout=3.0, heartbeat_gap=0.12)
        assert ack.accepted
    finally:
        client.close()
        ap.stop()


# ---- Sim-stepped waiting mode verification -------------------------------------------------------


def test_new_sync_methods_step_attached_sim_clock():
    """Verify the new blocking helpers step an attached ``Sim`` (lockstep mode) rather than sleeping."""

    class _StepSim:
        def __init__(self) -> None:
            self.time = 0.0
            self.steps = 0

        def wait_until(self, predicate, sim_timeout: float) -> None:
            t0 = self.time
            while True:
                self.steps += 1
                self.time += 0.05
                time.sleep(0.005)
                if predicate():
                    return
                if self.time - t0 >= sim_timeout:
                    raise TimeoutError(f"sim timeout {sim_timeout}s")

    ap, client = _connected_pair()
    sim = _StepSim()
    client._sim = sim
    try:
        ap.armed = True
        ack = client.terminate(timeout=5.0)
        assert ack.accepted and sim.steps > 0

        steps_before = sim.steps
        assert client.upload_geofence([geofence_circle(47.397, 8.545, 40.0)], timeout=5.0) == ml.MAV_MISSION_ACCEPTED
        assert sim.steps > steps_before

        steps_before = sim.steps
        out = client.shell_command("ver", timeout=5.0)
        assert out == "ran: ver" and sim.steps > steps_before
    finally:
        client.close()
        ap.stop()


def test_edge_cases_retries_empty_uploads_conflicts_close_and_disconnected_guards():
    # Disconnected client fails cleanly across every synchronous helper.
    cold = OffboardClient()
    for call in (
        lambda: cold.terminate(timeout=1.0),
        lambda: cold.try_arm(timeout=1.0),
        lambda: cold.set_current_mission_item(0, timeout=1.0),
        lambda: cold.upload_geofence([], timeout=1.0),
        lambda: cold.clear_geofence(timeout=1.0),
        lambda: cold.upload_rally_points([], timeout=1.0),
        lambda: cold.clear_rally_points(timeout=1.0),
        lambda: cold.shell_command("ver", timeout=1.0),
        lambda: cold.reboot(timeout=2.0, heartbeat_gap=0.5),
        lambda: cold.param_set("MIS_TAKEOFF_ALT", 5.0, verify=True, timeout=1.0),
        lambda: cold.param_set_int("CA_ROTOR_COUNT", 4, verify=True, timeout=1.0),
    ):
        with pytest.raises(RuntimeError, match="not connected"):
            call()

    ap, client = _connected_pair()
    try:
        # Empty fence/rally upload sends MISSION_COUNT 0 and settles cleanly.
        assert client.upload_geofence([], timeout=2.0) == ml.MAV_MISSION_ACCEPTED
        assert client.upload_rally_points([], timeout=2.0) == ml.MAV_MISSION_ACCEPTED

        # Starting a different mission type while a mission transfer is still active raises.
        ap.drop_mission_ack.add(ml.MAV_MISSION_TYPE_MISSION)
        wp = MissionItem(seq=0, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=1, y=2, z=10.0)
        client.upload_mission([wp])
        with pytest.raises(RuntimeError, match="already in progress"):
            client.upload_geofence([], timeout=1.0)
        # Clear active flag so later tests proceed cleanly.
        assert client._active_transfer is not None
        client._active_transfer.active = False
        ap.drop_mission_ack.clear()

        # Retransmission of COMMAND_LONG increments `confirmation` (0 -> 1) when the server drops try 1.
        seen_attempts = [0]
        orig_handle = ap._handle

        def filtered_handle(msg):
            if msg.get_type() == "COMMAND_LONG" and msg.command == ml.MAV_CMD_DO_FLIGHTTERMINATION:
                ap.commands_seen.append((int(msg.command), int(msg.confirmation), (msg.param1,)))
                seen_attempts[0] += 1
                if seen_attempts[0] == 1:
                    return
                ap.send_msg(ap._mav.command_ack_encode(msg.command, ml.MAV_RESULT_ACCEPTED))
                return
            orig_handle(msg)

        ap._handle = filtered_handle  # type: ignore[method-assign]
        ack = client.send_command(ml.MAV_CMD_DO_FLIGHTTERMINATION, 1.0, timeout=2.5)
        assert ack.accepted
        term_cmds = [c for c in ap.commands_seen if c[0] == ml.MAV_CMD_DO_FLIGHTTERMINATION]
        assert [conf for _, conf, _ in term_cmds[-2:]] == [0, 1]
        ap._handle = orig_handle  # type: ignore[method-assign]

        # Validation guards on send_command, upload_geofence, upload_rally_points, and reboot.
        with pytest.raises(ValueError, match="command"):
            client.send_command(-1)
        with pytest.raises(ValueError, match="at most 7"):
            client.send_command(400, 1, 2, 3, 4, 5, 6, 7, 8)
        with pytest.raises(ValueError, match="param1"):
            client.send_command(400, True)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="MissionItem"):
            client.upload_geofence(["not-an-item"])  # type: ignore[list-item]
        with pytest.raises(TypeError, match="rally point"):
            client.upload_rally_points(["bad"])  # type: ignore[list-item]
        with pytest.raises(TypeError, match="verify_params"):
            client.reboot(timeout=2.0, heartbeat_gap=0.5, verify_params=["bad"])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="finite"):
            client.reboot(timeout=2.0, heartbeat_gap=0.5, verify_params={"FOO": math.nan})

        # Closing after shell_command sends a 0-byte SERIAL_CONTROL with flags=0 to close PX4's shell.
        assert client.shell_command("ver", timeout=2.0) == "ran: ver"
        packets_before_close = len(ap.shell_packets_seen)
        client.close()
        deadline = time.monotonic() + 1.0
        while len(ap.shell_packets_seen) == packets_before_close and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(ap.shell_packets_seen) > packets_before_close
        dev, flg, cnt, _ = ap.shell_packets_seen[-1]
        assert (dev, flg, cnt) == (ml.SERIAL_CONTROL_DEV_SHELL, 0, 0)
    finally:
        client.close()
        ap.stop()
