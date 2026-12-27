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
        # Match PX4 STATUSTEXT.hpp: exact multiples of 50 bytes stop without an empty trailing chunk.
        chunks = [raw[i : i + 50] for i in range(0, len(raw), 50)] or [b""]
        for seq, chunk in enumerate(chunks):
            self.send_msg(self._mav.statustext_encode(severity, chunk, chunk_id, seq))

    def send_attitude(self, boot_ms: int) -> None:
        self.send_msg(self._mav.attitude_encode(boot_ms, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def send_global_position(self, boot_ms: int) -> None:
        self.send_msg(self._mav.global_position_int_encode(boot_ms, 473977420, 85455940, 488000, 0, 0, 0, 0, 0))

    def send_command_ack(
        self,
        command: int,
        result: int,
        *,
        target_system: int = 255,
        target_component: int = 240,
    ) -> None:
        self.send_msg(self._mav.command_ack_encode(command, result, 0, 0, target_system, target_component))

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
            time.sleep(0.02)
            self.send_heartbeat(status=ml.MAV_STATE_STANDBY)

    def _handle(self, msg) -> None:
        kind = msg.get_type()
        if kind == "COMMAND_LONG":
            params = (msg.param1, msg.param2, msg.param3, msg.param4, msg.param5, msg.param6, msg.param7)
            src_sys, src_comp = msg.get_srcSystem(), msg.get_srcComponent()
            self.commands_seen.append((int(msg.command), int(msg.confirmation), params))
            if self.command_handler is not None:
                custom = self.command_handler(msg)
                if custom is not None:
                    result, statuses, send_in_progress = custom
                    if send_in_progress:
                        self.send_command_ack(
                            msg.command, ml.MAV_RESULT_IN_PROGRESS, target_system=src_sys, target_component=src_comp
                        )
                    for sev, txt in statuses:
                        self.send_statustext(txt, severity=sev)
                    self.send_command_ack(msg.command, result, target_system=src_sys, target_component=src_comp)
                    return
            if msg.command == ml.MAV_CMD_COMPONENT_ARM_DISARM:
                if msg.param1 > 0.5:
                    self.armed = True
                else:
                    self.armed = False
                self.send_command_ack(
                    msg.command, ml.MAV_RESULT_ACCEPTED, target_system=src_sys, target_component=src_comp
                )
            elif msg.command == ml.MAV_CMD_DO_FLIGHTTERMINATION:
                if msg.param1 > 0.5 and self.armed:
                    self.armed = False
                    self.send_statustext("Flight termination activated", severity=ml.MAV_SEVERITY_CRITICAL)
                    self.send_command_ack(
                        msg.command, ml.MAV_RESULT_ACCEPTED, target_system=src_sys, target_component=src_comp
                    )
                else:
                    self.send_statustext("Termination denied: not armed", severity=ml.MAV_SEVERITY_ERROR)
                    self.send_command_ack(
                        msg.command, ml.MAV_RESULT_DENIED, target_system=src_sys, target_component=src_comp
                    )
            elif msg.command == ml.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN:
                if round(msg.param1) == 1 and self.reboot_allowed and not self.armed:
                    self.send_command_ack(
                        msg.command, ml.MAV_RESULT_ACCEPTED, target_system=src_sys, target_component=src_comp
                    )
                    threading.Thread(target=self._run_reboot_sequence, daemon=True).start()
                else:
                    self.send_statustext("Reboot denied while armed", severity=ml.MAV_SEVERITY_ERROR)
                    self.send_command_ack(
                        msg.command, ml.MAV_RESULT_DENIED, target_system=src_sys, target_component=src_comp
                    )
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
                out = self.shell_handler(cmd_str) if cmd_str.strip() else ""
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
        # First packet is the initial sync probe (" \n"), followed by the 70 + 15 byte command chunks.
        assert len(ap.shell_packets_seen) == 3
        assert all(
            dev == ml.SERIAL_CONTROL_DEV_SHELL and flg == expected_flags for dev, flg, _, _ in ap.shell_packets_seen
        )
        assert [cnt for _, _, cnt, _ in ap.shell_packets_seen] == [2, 70, 15]

        # Empty command output (for example `param save`) returns empty string cleanly.
        ap.shell_split_prompt = False
        ap.shell_prompt = "nsh> \x1b[K"
        ap.shell_handler = lambda _cmd: ""
        assert client.shell_command("param save", timeout=2.0) == ""

        # Partial output without a prompt raises TimeoutError and marks the shell for recovery.
        ap.shell_drop_prompt = True
        ap.shell_handler = lambda _cmd: "still running..."
        with pytest.raises(TimeoutError, match=r"before prompt.*still running"):
            client.shell_command("hang", timeout=0.25)

        # Next command after timeout resyncs cleanly and ignores stale late output from the timed-out call.
        ap.shell_drop_prompt = False
        ap._send_serial_reply(b"late output from hang\r\nnsh> ")
        ap.shell_handler = lambda cmd: f"fresh:{cmd}\n"
        assert client.shell_command("ver", timeout=2.0) == "fresh:ver"

        # Separately delivered startup prompt before first command can't complete echo-mode shell_command.
        ap._send_serial_reply(b"nsh> ")
        client._shell_synced = False
        assert client.shell_command("status", timeout=2.0) == "fresh:status"

        # Non-echoing custom shell works when caller opts into echo=False.
        ap.shell_echo = False
        client._shell_synced = False
        assert client.shell_command("ping", timeout=2.0, echo=False) == "fresh:ping"
        ap.shell_echo = True

        # Shell turned off (no SERIAL_CONTROL replies at all) raises a clear shell-off timeout.
        ap.shell_enabled = False
        ap.shell_drop_prompt = False
        client._shell_synced = False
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
    """Verify every new blocking helper steps an attached ``Sim`` (lockstep mode) and honors sim deadlines."""

    class _StepSim:
        def __init__(self, dt: float = 0.05) -> None:
            self.time = 0.0
            self.steps = 0
            self._dt = dt

        def wait_until(self, predicate, sim_timeout: float) -> None:
            t0 = self.time
            while True:
                self.steps += 1
                self.time += self._dt
                time.sleep(0.005)
                if predicate():
                    return
                if self.time - t0 >= sim_timeout:
                    raise TimeoutError(f"sim timeout {sim_timeout}s")

    ap, client = _connected_pair()
    sim = _StepSim()
    client._sim = sim
    try:
        # 1. wait_status_text steps sim and attaches sim_time.
        t0 = time.monotonic()
        ap.send_statustext("sim status check", severity=ml.MAV_SEVERITY_INFO)
        st = client.wait_status_text("sim status check", timeout=5.0, since=t0)
        assert st.sim_time is not None and sim.steps > 0

        # 2. try_arm & arm(check=True) step sim.
        steps_before = sim.steps
        ack = client.try_arm(timeout=5.0)
        assert ack.accepted and sim.steps > steps_before
        ap.armed = False
        steps_before = sim.steps
        ack2 = client.arm(check=True, timeout=5.0)
        assert ack2 is not None and ack2.accepted and sim.steps > steps_before

        # 3. param_set(..., verify=True) & param_set_int(..., verify=True) step sim.
        steps_before = sim.steps
        assert client.param_set("MIS_TAKEOFF_ALT", 14.0, verify=True, timeout=5.0) == pytest.approx(14.0)
        assert sim.steps > steps_before
        steps_before = sim.steps
        assert client.param_set_int("CA_ROTOR_COUNT", 6, verify=True, timeout=5.0) == 6
        assert sim.steps > steps_before

        # 4. terminate steps sim.
        steps_before = sim.steps
        t_ack = client.terminate(timeout=5.0)
        assert t_ack.accepted and sim.steps > steps_before

        # 5. set_current_mission_item steps sim.
        wps = [
            MissionItem(seq=i, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=i, y=i, z=10.0)
            for i in range(3)
        ]
        client.upload_mission(wps)
        sim.wait_until(client.mission_uploaded, sim_timeout=5.0)
        steps_before = sim.steps
        assert client.set_current_mission_item(2, timeout=5.0) == 2
        assert sim.steps > steps_before

        # 6. upload/clear geofence & rally points step sim.
        steps_before = sim.steps
        assert client.upload_geofence([geofence_circle(47.397, 8.545, 40.0)], timeout=5.0) == ml.MAV_MISSION_ACCEPTED
        assert client.clear_geofence(timeout=5.0) == ml.MAV_MISSION_ACCEPTED
        assert client.upload_rally_points([(47.397, 8.545, 20.0)], timeout=5.0) == ml.MAV_MISSION_ACCEPTED
        assert client.clear_rally_points(timeout=5.0) == ml.MAV_MISSION_ACCEPTED
        assert sim.steps > steps_before

        # 7. shell_command steps sim.
        steps_before = sim.steps
        out = client.shell_command("ver", timeout=5.0)
        assert out == "ran: ver" and sim.steps > steps_before

        # 8. reboot steps sim and checks verified params across sim-clock gap.
        ap.armed = False
        ap.reboot_mode = "gap"
        ap.reboot_gap_s = 0.25
        steps_before = sim.steps
        r_ack = client.reboot(timeout=10.0, heartbeat_gap=0.15)
        assert r_ack.accepted and sim.steps > steps_before
    finally:
        client.close()
        ap.stop()


def test_review_hardening_protocol_edge_cases():
    """Verify chunk integrity, target filtering, progress handling, transfer interlocks, and deadline guards."""
    ap, client = _connected_pair()
    try:
        # 1. Missing-chunk STATUSTEXT stays unpublished; out-of-order contiguous chunks reassemble cleanly.
        t0 = time.monotonic()
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_ERROR, b"0" * 50, 41, 0))
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_ERROR, b"end", 41, 2))  # missing chunk 1
        time.sleep(0.05)
        assert client.status_texts(since=t0) == []
        # Out-of-order contiguous chunks (0, 2, 1) emit once chunk 1 fills the gap.
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_WARNING, b"A" * 50, 42, 0))
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_WARNING, b"tail", 42, 2))
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_WARNING, b"B" * 50, 42, 1))
        reassembled = client.wait_status_text("tail", timeout=2.0, since=t0)
        assert reassembled.text == ("A" * 50) + ("B" * 50) + "tail"

        # 2. Foreign-targeted COMMAND_ACK and MISSION_ACK don't settle this client's requests.
        ap.armed = False
        orig_handle = ap._handle

        def foreign_then_real(msg):
            if msg.get_type() == "COMMAND_LONG" and msg.command == ml.MAV_CMD_DO_FLIGHTTERMINATION:
                # Another ground station (component 190) receives ACCEPTED while this client (component 240) receives DENIED.
                ap.send_command_ack(msg.command, ml.MAV_RESULT_ACCEPTED, target_system=255, target_component=190)
                ap.send_command_ack(msg.command, ml.MAV_RESULT_DENIED, target_system=255, target_component=240)
                return
            orig_handle(msg)

        ap._handle = foreign_then_real  # type: ignore[method-assign]
        with pytest.raises(CommandError, match="DENIED"):
            client.terminate(timeout=2.0)
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 3. MAV_RESULT_IN_PROGRESS stops send_command retransmissions while continuing to wait.
        in_progress_cmds: list[int] = []

        def slow_progress_handle(msg):
            if msg.get_type() == "COMMAND_LONG" and msg.command == ml.MAV_CMD_COMPONENT_ARM_DISARM:
                in_progress_cmds.append(int(msg.confirmation))
                ap.send_command_ack(msg.command, ml.MAV_RESULT_IN_PROGRESS)
                if len(in_progress_cmds) == 1:
                    threading.Timer(
                        1.15,
                        lambda: ap.send_command_ack(msg.command, ml.MAV_RESULT_ACCEPTED),
                    ).start()
                return
            orig_handle(msg)

        ap._handle = slow_progress_handle  # type: ignore[method-assign]
        ack_prog = client.send_command(ml.MAV_CMD_COMPONENT_ARM_DISARM, 1.0, timeout=3.0)
        assert ack_prog.accepted and in_progress_cmds == [0]
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 4. Superseding arm(gesture=True) with try_arm() or arm(check=True) restores neutral sticks.
        client.arm(gesture=True)
        client.set_rc(roll=0.0, pitch=0.0, throttle=0.0, yaw=1.0)
        assert client._rc == (0, 0, 0, 1000)
        assert client.try_arm(timeout=2.0).accepted
        assert client._rc == (0, 0, 500, 0)

        # 5. Background refusal populates last_command_ack().status_texts.
        ap.send_statustext("Preflight Fail: Baro missing", severity=ml.MAV_SEVERITY_CRITICAL)
        time.sleep(0.03)
        ap.send_command_ack(ml.MAV_CMD_COMPONENT_ARM_DISARM, ml.MAV_RESULT_TEMPORARILY_REJECTED)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            cached = client.last_command_ack(ml.MAV_CMD_COMPONENT_ARM_DISARM)
            if cached is not None and cached.result == ml.MAV_RESULT_TEMPORARILY_REJECTED:
                break
            time.sleep(0.01)
        cached = client.last_command_ack(ml.MAV_CMD_COMPONENT_ARM_DISARM)
        assert cached is not None and any("Baro missing" in s.text for s in cached.status_texts)

        # 6. set_current_mission_item cancels start_mission()'s pending arm interlock.
        wps = [
            MissionItem(seq=i, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=i, y=i, z=10.0)
            for i in range(3)
        ]
        client.upload_mission(wps)
        deadline = time.monotonic() + 2.0
        while not client.mission_uploaded() and time.monotonic() < deadline:
            time.sleep(0.01)
        client.start_mission()
        assert client._want_restart is True and client._want_arm is True
        with pytest.raises(TimeoutError):
            client.set_current_mission_item(99, timeout=0.2)
        assert client._want_restart is False and client._want_arm is False

        # 7. terminate() cancels any active mission upload and cancel_transfer() wakes sync waiters.
        ap.drop_mission_ack.add(ml.MAV_MISSION_TYPE_MISSION)
        client.upload_mission(wps)
        assert client._active_transfer is not None and client._active_transfer.active
        ap.armed = True
        assert client.terminate(timeout=2.0).accepted
        assert not client._active_transfer.active
        ap.drop_mission_ack.clear()

        # 8. Concurrent same-type geofence transfer conflicts and cancel_transfer unblocks the waiter.
        ap.drop_mission_ack.add(ml.MAV_MISSION_TYPE_FENCE)
        sync_error: list[BaseException] = []

        def run_blocked_fence() -> None:
            try:
                client.upload_geofence([geofence_circle(47.397, 8.545, 50.0)], timeout=5.0)
            except BaseException as exc:
                sync_error.append(exc)

        t = threading.Thread(target=run_blocked_fence, daemon=True)
        t.start()
        deadline = time.monotonic() + 2.0
        while (client._active_transfer is None or not client._active_transfer.active) and time.monotonic() < deadline:
            time.sleep(0.01)
        with pytest.raises(RuntimeError, match="already in progress"):
            client.clear_geofence(timeout=1.0)
        client.cancel_transfer()
        t.join(timeout=2.0)
        assert len(sync_error) == 1 and isinstance(sync_error[0], RuntimeError) and "cancelled" in str(sync_error[0])
        ap.drop_mission_ack.clear()

        # 9. Cross-stream ATTITUDE and GLOBAL_POSITION_INT jitter never triggers a false reboot, and
        #    fire-and-forget param_set invalidates stale _verified_params expectations.
        ap.armed = False
        assert client.param_set("MIS_TAKEOFF_ALT", 7.0, verify=True, timeout=2.0) == pytest.approx(7.0)
        client.param_set("MIS_TAKEOFF_ALT", 15.0)  # fire-and-forget invalidates cached 7.0 expectation
        assert "MIS_TAKEOFF_ALT" not in client._verified_params

        ap.send_attitude(60_000)
        ap.send_global_position(59_990)
        time.sleep(0.05)
        assert client._boot_reset_count == 0
        ap.send_attitude(59_500)  # 500 ms jitter below 1000 ms margin
        time.sleep(0.05)
        assert client._boot_reset_count == 0
        ap.send_attitude(200)  # credible >1 s drop on ATTITUDE stream
        deadline = time.monotonic() + 1.0
        while client._boot_reset_count == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client._boot_reset_count == 1

        # 10. Slow multi-item geofence transfer (>1.1 s total) never restarts MISSION_COUNT mid-pull.
        slow_fence_counts = [0]

        def slow_fence_handle(msg):
            if msg.get_type() == "MISSION_COUNT" and msg.mission_type == ml.MAV_MISSION_TYPE_FENCE:
                slow_fence_counts[0] += 1
            if msg.get_type() == "MISSION_ITEM_INT" and msg.mission_type == ml.MAV_MISSION_TYPE_FENCE:
                time.sleep(0.11)  # 12 items * 0.11 s > 1.3 s (> 1 s kick interval)
            orig_handle(msg)

        ap._handle = slow_fence_handle  # type: ignore[method-assign]
        ring = [(47.397 + 0.0001 * i, 8.545 + 0.0001 * (i % 4)) for i in range(12)]
        assert client.upload_geofence(geofence_polygon(ring), timeout=5.0) == ml.MAV_MISSION_ACCEPTED
        assert slow_fence_counts[0] == 1 and len(ap.missions[ml.MAV_MISSION_TYPE_FENCE]) == 12
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 11. _wait() never sends a late retry at or past the deadline.
        late_sends: list[int] = []

        def count_sends(msg):
            if msg.get_type() == "COMMAND_LONG" and msg.command == ml.MAV_CMD_DO_FLIGHTTERMINATION:
                late_sends.append(int(msg.confirmation))
                return
            orig_handle(msg)

        ap._handle = count_sends  # type: ignore[method-assign]
        with pytest.raises(TimeoutError):
            client.send_command(ml.MAV_CMD_DO_FLIGHTTERMINATION, 1.0, timeout=0.6)
        assert late_sends == [0]
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 12. Foreign-targeted MISSION_ACK for another component (190) doesn't settle this fence upload.
        def foreign_mission_ack_then_real(msg):
            if msg.get_type() == "MISSION_COUNT" and msg.mission_type == ml.MAV_MISSION_TYPE_FENCE:
                ap.send_msg(ap._mav.mission_ack_encode(255, 190, ml.MAV_MISSION_ACCEPTED, ml.MAV_MISSION_TYPE_FENCE))
                ap.send_msg(ap._mav.mission_ack_encode(255, 240, ml.MAV_MISSION_DENIED, ml.MAV_MISSION_TYPE_FENCE))
                return
            orig_handle(msg)

        ap._handle = foreign_mission_ack_then_real  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="DENIED"):
            client.upload_geofence([], timeout=2.0)
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 13. Duplicate chunk_seq=0 drops the unfinished earlier message instead of emitting a prefix.
        t_dup = time.monotonic()
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_ERROR, b"P" * 50, 55, 0))
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_ERROR, b"fresh complete", 55, 0))
        got_dup = client.wait_status_text("fresh complete", timeout=2.0, since=t_dup)
        assert got_dup.text == "fresh complete"
        assert not any("P" * 10 in s.text for s in client.status_texts(since=t_dup))
    finally:
        client.close()
        ap.stop()


def test_sim_lockstep_drain_and_deadline_guards_prevent_stale_and_late_replies():
    """Under lockstep ``Sim``, unarmed command and mission-current waiters ignore stale step-1 packets
    and never send a retry on the final expiring tick.
    """
    from nexus_uav._src.peers.px4_sitl import offboard as px4mod

    class _MockMav:
        def __init__(self) -> None:
            self.cmds: list[tuple] = []
            self.mc_sends: list[int] = []

        def command_long_send(self, *args) -> None:
            self.cmds.append(args)

        def mission_set_current_send(self, _sys, _comp, seq: int) -> None:
            self.mc_sends.append(seq)

    class _MockConn:
        def __init__(self) -> None:
            self.mav = _MockMav()
            self.source_system = 255
            self.source_component = 240

    class _FakeMsg:
        def __init__(self, msg_type: str, **fields) -> None:
            self._type = msg_type
            self.__dict__.update(fields)

        def get_type(self) -> str:
            return self._type

        def get_srcSystem(self) -> int:
            return 1

        def get_srcComponent(self) -> int:
            return 1

    # 1. Final sim tick at t == timeout doesn't retransmit a timed-out command.
    client = px4mod.OffboardClient()
    conn = _MockConn()
    client._mav = conn
    client._sysid, client._compid = 1, 1

    class _ExactDeadlineSim:
        def __init__(self, dt: float) -> None:
            self.time = 0.0
            self._dt = dt

        def wait_until(self, predicate, sim_timeout: float) -> None:
            t0 = self.time
            while True:
                self.time += self._dt
                if predicate():
                    return
                if self.time - t0 >= sim_timeout:
                    raise TimeoutError("timed out")

    with pytest.raises(TimeoutError):
        client.send_command(ml.MAV_CMD_COMPONENT_ARM_DISARM, 1.0, timeout=1.0, sim=_ExactDeadlineSim(dt=0.5))
    # Initial send at t=0.0, tick at t=0.5 (elapsed 0.5 < 1.0), tick at t=1.0 == deadline (no retry!).
    assert [c[3] for c in conn.mav.cmds] == [0]

    # 2. Unarmed command waiter ignores a delayed disarm ACCEPTED ack until the pump arms it.
    conn.mav.cmds.clear()
    pending_cmd = px4mod._PendingCommand(
        command=ml.MAV_CMD_COMPONENT_ARM_DISARM, send_fn=lambda c: conn.mav.command_long_send(1, 1, 400, c), armed=False
    )
    client._cmd_waiters.append(pending_cmd)
    client._on_msg(_FakeMsg("COMMAND_ACK", command=ml.MAV_CMD_COMPONENT_ARM_DISARM, result=ml.MAV_RESULT_ACCEPTED))
    assert pending_cmd.ack is None  # stale disarm ack ignored while unarmed
    pending_cmd.armed = True
    client._on_msg(_FakeMsg("COMMAND_ACK", command=ml.MAV_CMD_COMPONENT_ARM_DISARM, result=ml.MAV_RESULT_DENIED))
    assert pending_cmd.ack is not None and pending_cmd.ack.result == ml.MAV_RESULT_DENIED
    client._cmd_waiters.clear()

    # 3. Periodic MISSION_CURRENT before set_current_mission_item can't complete an atomic baseline.
    client._on_msg(_FakeMsg("MISSION_CURRENT", seq=2))

    class _NoReplySim(_ExactDeadlineSim):
        pass

    with pytest.raises(TimeoutError):
        client.set_current_mission_item(2, timeout=0.5, sim=_NoReplySim(dt=0.25))
    assert conn.mav.mc_sends == [2]  # sent once at t=0.0, no retry at deadline t=0.5


def test_round2_hardening_concurrency_transfers_chunks_and_deadlines():
    """Verify round-2 protocol fixes across termination, transfers, chunks, params, shell, and sim clocks."""
    from nexus_uav._src.peers.px4_sitl import offboard as px4mod

    ap, client = _connected_pair()
    try:
        orig_handle = ap._handle

        # 1. Out-of-order STATUSTEXT (1, 0) completes cleanly, and a dropped-tail failure chunk still refreshes _last_fail.
        t0 = time.monotonic()
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_WARNING, b"second half", 61, 1))
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_WARNING, b"A" * 50, 61, 0))
        got_10 = client.wait_status_text("second half", timeout=2.0, since=t0)
        assert got_10.text == ("A" * 50) + "second half"

        client._last_fail = 0.0
        t_drop = time.monotonic()
        # Orphaned non-zero chunk (missing chunk 0) still refreshes _last_fail without entering status_texts().
        ap.send_msg(ap._mav.statustext_encode(ml.MAV_SEVERITY_CRITICAL, b"Preflight Fail: missing head", 62, 1))
        deadline = time.monotonic() + 1.0
        while client._last_fail == 0.0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client._last_fail > 0.0
        assert client.status_texts(since=t_drop) == []  # incomplete message stays out of public buffer

        # 2. Failed verified rewrite invalidates the earlier _verified_params expectation.
        assert client.param_set("CLAMP_PARAM", 1.0, verify=True, timeout=2.0) == pytest.approx(1.0)
        assert client._verified_params["CLAMP_PARAM"] == pytest.approx(1.0)
        with pytest.raises(RuntimeError, match=r"rejected parameter write 'CLAMP_PARAM'"):
            client.param_set("CLAMP_PARAM", 5.0, verify=True, timeout=2.0)
        assert "CLAMP_PARAM" not in client._verified_params

        # 3. set_current_mission_item cancels start_mission()'s pending arm even after MISSION_CURRENT(0).
        wps = [
            MissionItem(seq=i, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=i, y=i, z=10.0)
            for i in range(3)
        ]
        client.upload_mission(wps)
        deadline = time.monotonic() + 2.0
        while not client.mission_uploaded() and time.monotonic() < deadline:
            time.sleep(0.01)
        client.start_mission()
        ap.send_msg(ap._mav.mission_current_encode(0))
        deadline = time.monotonic() + 1.0
        while client._want_restart and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not client._want_restart and client._want_arm and client._mission_arm_pending
        with pytest.raises(TimeoutError):
            client.set_current_mission_item(99, timeout=0.2)
        assert not client._want_arm and not client._mission_arm_pending

        # 4. Stale ACCEPTED before PX4 pulls items can't prematurely settle a non-empty geofence upload.
        stale_injected = [False]

        def stale_fence_ack_handle(msg):
            if (
                msg.get_type() == "MISSION_COUNT"
                and msg.mission_type == ml.MAV_MISSION_TYPE_FENCE
                and not stale_injected[0]
            ):
                stale_injected[0] = True
                # Inject a stale ACCEPTED right before starting the normal item pull.
                ap.send_msg(
                    ap._mav.mission_ack_encode(
                        msg.get_srcSystem(),
                        msg.get_srcComponent(),
                        ml.MAV_MISSION_ACCEPTED,
                        ml.MAV_MISSION_TYPE_FENCE,
                    )
                )
            orig_handle(msg)

        ap._handle = stale_fence_ack_handle  # type: ignore[method-assign]
        assert client.upload_geofence([geofence_circle(47.397, 8.545, 30.0)], timeout=3.0) == ml.MAV_MISSION_ACCEPTED
        assert len(ap.missions[ml.MAV_MISSION_TYPE_FENCE]) == 1
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 5. Concurrent same-command send_command fails, and terminate() cancels an in-flight command waiter.
        def drop_arm_ack(msg):
            if msg.get_type() == "COMMAND_LONG" and msg.command == ml.MAV_CMD_COMPONENT_ARM_DISARM:
                return
            orig_handle(msg)

        ap._handle = drop_arm_ack  # type: ignore[method-assign]
        arm_err: list[BaseException] = []

        def run_blocked_arm() -> None:
            try:
                client.try_arm(timeout=5.0)
            except BaseException as exc:
                arm_err.append(exc)

        t_arm = threading.Thread(target=run_blocked_arm, daemon=True)
        t_arm.start()
        deadline = time.monotonic() + 2.0
        while not client._cmd_waiters and time.monotonic() < deadline:
            time.sleep(0.01)
        with pytest.raises(RuntimeError, match="already in progress"):
            client.arm(check=True, force=True, timeout=1.0)
        ap.armed = True
        assert client.terminate(timeout=2.0).accepted
        t_arm.join(timeout=2.0)
        assert len(arm_err) == 1 and isinstance(arm_err[0], RuntimeError) and "cancelled" in str(arm_err[0])
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 6. Overlapping same-parameter verified write raises RuntimeError.
        def drop_param(msg):
            if msg.get_type() == "PARAM_SET" and msg.param_id.split("\x00", 1)[0] == "MIS_TAKEOFF_ALT":
                return
            orig_handle(msg)

        ap._handle = drop_param  # type: ignore[method-assign]
        param_err: list[BaseException] = []

        def run_blocked_param() -> None:
            try:
                client.param_set("MIS_TAKEOFF_ALT", 9.0, verify=True, timeout=0.6)
            except BaseException as exc:
                param_err.append(exc)

        t_param = threading.Thread(target=run_blocked_param, daemon=True)
        t_param.start()
        deadline = time.monotonic() + 1.0
        while not client._param_waiters and time.monotonic() < deadline:
            time.sleep(0.01)
        with pytest.raises(RuntimeError, match="already in progress"):
            client.param_set("MIS_TAKEOFF_ALT", 12.0, verify=True, timeout=0.5)
        t_param.join(timeout=2.0)
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 7. Stale queued STATUSTEXT before send_command isn't attached to its refusal diagnostics.
        ap.send_statustext("Arming denied: Stale reason", severity=ml.MAV_SEVERITY_CRITICAL)
        time.sleep(0.05)
        ap.command_handler = lambda msg: (
            (ml.MAV_RESULT_DENIED, [], False) if msg.command == ml.MAV_CMD_COMPONENT_ARM_DISARM else None
        )
        ack_clean = client.try_arm(timeout=2.0)
        assert not ack_clean.accepted
        assert not any("Stale reason" in s.text for s in ack_clean.status_texts)
        ap.command_handler = None
    finally:
        client.close()
        ap.stop()

    # 8. Replacing an opened async upload_mission ignores stale item pulls until the new MISSION_COUNT goes out.
    class _SpyMav:
        def __init__(self) -> None:
            self.counts: list[int] = []
            self.items: list[tuple] = []

        def mission_count_send(self, _s, _c, count: int, _t: int) -> None:
            self.counts.append(count)

        def mission_item_int_send(self, *args) -> None:
            self.items.append(args)

    class _SpyConn:
        def __init__(self) -> None:
            self.mav = _SpyMav()
            self.source_system = 255
            self.source_component = 240

    class _ReqMsg:
        def __init__(self, seq: int) -> None:
            self.seq = seq
            self.mission_type = ml.MAV_MISSION_TYPE_MISSION

        def get_type(self) -> str:
            return "MISSION_REQUEST_INT"

        def get_srcSystem(self) -> int:
            return 1

        def get_srcComponent(self) -> int:
            return 1

    c_async = px4mod.OffboardClient()
    c_async._mav = _SpyConn()
    c_async._sysid, c_async._compid = 1, 1
    m_a = [
        MissionItem(seq=i, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=10 + i, y=0, z=5.0)
        for i in range(2)
    ]
    m_b = [
        MissionItem(seq=i, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=20 + i, y=0, z=5.0)
        for i in range(2)
    ]
    c_async.upload_mission(m_a)
    st = px4mod._RequestState()
    c_async._service_requests(100.0, st)
    assert c_async._mav.mav.counts == [2]
    c_async.upload_mission(m_b)
    # Stale pull for seq 1 from mission A arrives before mission B's MISSION_COUNT goes out -> ignored.
    c_async._on_msg(_ReqMsg(1))
    assert c_async._mav.mav.items == []
    # Once B's opening MISSION_COUNT goes out, pulls for B succeed.
    c_async._service_requests(102.0, st)
    assert c_async._mav.mav.counts == [2, 2]
    c_async._on_msg(_ReqMsg(0))
    assert len(c_async._mav.mav.items) == 1 and c_async._mav.mav.items[0][11] == 20

    # 9. Synchronous fence retries run on the attached Sim clock and stop strictly before the deadline.
    c_sim = px4mod.OffboardClient()
    c_sim._mav = _SpyConn()
    c_sim._sysid, c_sim._compid = 1, 1

    class _ClockSim:
        def __init__(self, dt: float) -> None:
            self.time = 0.0
            self._dt = dt

        def wait_until(self, predicate, sim_timeout: float) -> None:
            t0 = self.time
            while True:
                self.time += self._dt
                if predicate():
                    return
                if self.time - t0 >= sim_timeout:
                    raise TimeoutError("sim timeout")

    with pytest.raises(TimeoutError):
        c_sim.upload_geofence([geofence_circle(47.397, 8.545, 30.0)], timeout=2.0, sim=_ClockSim(dt=0.5))
    # Opening send at t=0.0, first retry at t=1.5 (1.0 s after first on_tick baseline at t=0.5), no send at t=2.0.
    assert c_sim._mav.mav.counts == [1, 1]

    # 10. shell_command checks remaining timeout before sending command payload after sync.
    c_sh = px4mod.OffboardClient()
    sent_payloads: list[bytes] = []

    class _ShMav:
        def serial_control_send(self, _dev, _flg, _to, _baud, cnt: int, data) -> None:
            sent_payloads.append(bytes(data[:cnt]))

    class _ShConn:
        mav = _ShMav()
        source_system = 255
        source_component = 240

    class _ExpiringSyncSim:
        def __init__(self) -> None:
            self.time = 0.0

        def wait_until(self, predicate, sim_timeout: float) -> None:
            self.time += sim_timeout
            c_sh._shell_buf.extend(b" \r\npxh> ")
            assert predicate()

    c_sh._mav = _ShConn()
    c_sh._sysid, c_sh._compid = 1, 1
    with pytest.raises(TimeoutError):
        c_sh.shell_command("param save", timeout=1.0, sim=_ExpiringSyncSim())
    # Only the sync probe (" \n") went out; "param save\n" never went out after budget expired.
    assert sent_payloads == [b" \n"]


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
        client.cancel_transfer()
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


def test_round3_hardening_reboot_gap_close_latch_exclusion_gesture_and_chunks():
    """Verify round-3 fixes: reboot gap edge, integral float checks, close/session binding, mission-current
    latching, param_get exclusion, disarm cancelling arm waiters, atomic gesture with cancel, transfer
    require_open across cancel/replace, verified param cache gen guard, exact-50 STATUSTEXT flush, and
    wire bounds checks.
    """
    from nexus_uav._src.peers.px4_sitl import offboard as px4mod

    # 1. reboot() evaluates the completed heartbeat gap before resetting last_seen_at (poll at 1.99 s, return at 2.01 s).
    rb_cmds: list[int] = []

    class _RebootSpyMav:
        def command_long_send(self, _s, _c, cmd, _conf, *_p) -> None:
            rb_cmds.append(int(cmd))

    class _RebootSpyConn:
        mav = _RebootSpyMav()
        source_system = 255
        source_component = 240

    class _GapBoundarySim:
        def __init__(self) -> None:
            self.time = 0.0
            self._acked = False
            self._schedule = [0.5, 1.99, 2.02, 2.5]
            self._idx = 0

        def wait_until(self, predicate, sim_timeout: float) -> None:
            t0 = self.time
            while True:
                if not self._acked and ml.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN in rb_cmds:
                    self._acked = True
                    c_rb._on_msg(
                        type(
                            "_Ack",
                            (),
                            {
                                "command": ml.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN,
                                "result": ml.MAV_RESULT_ACCEPTED,
                                "result_param2": 0,
                                "target_system": 255,
                                "target_component": 240,
                                "get_type": lambda self: "COMMAND_ACK",
                                "get_srcSystem": lambda self: 1,
                                "get_srcComponent": lambda self: 1,
                            },
                        )()
                    )
                if predicate():
                    return
                if self._idx < len(self._schedule):
                    self.time = self._schedule[self._idx]
                    self._idx += 1
                    if self.time >= 2.01 and c_rb._hb_seq == 1:
                        # Returning heartbeat arrived at sim_time=2.01 s right after the 1.99 s poll.
                        c_rb._sim.time = 2.01
                        c_rb._on_msg(
                            type(
                                "_Hb",
                                (),
                                {
                                    "base_mode": 0,
                                    "custom_mode": 0,
                                    "system_status": ml.MAV_STATE_STANDBY,
                                    "get_type": lambda self: "HEARTBEAT",
                                    "get_srcSystem": lambda self: 1,
                                    "get_srcComponent": lambda self: 1,
                                },
                            )()
                        )
                        c_rb._sim.time = 2.02
                else:
                    self.time += 0.5
                if predicate():
                    return
                if self.time - t0 >= sim_timeout:
                    raise TimeoutError("sim timeout")

    c_rb = px4mod.OffboardClient()
    rb_sim = _GapBoundarySim()
    c_rb._mav = _RebootSpyConn()
    c_rb._sim = rb_sim
    c_rb._sysid, c_rb._compid = 1, 1
    c_rb._on_msg(
        type(
            "_Hb0",
            (),
            {
                "base_mode": 0,
                "custom_mode": 0,
                "system_status": ml.MAV_STATE_STANDBY,
                "get_type": lambda self: "HEARTBEAT",
                "get_srcSystem": lambda self: 1,
                "get_srcComponent": lambda self: 1,
            },
        )()
    )
    assert c_rb.reboot(timeout=5.0, heartbeat_gap=2.0, verify_params={}, sim=rb_sim).accepted

    # 2. close() marks _cmd_waiters cancelled BEFORE clearing, and session_id stops retries after close+reopen.
    c_close = px4mod.OffboardClient()
    sent_sessions: list[int] = []

    class _SessionMav:
        def __init__(self, sid: int) -> None:
            self.sid = sid

        def command_long_send(self, *_a) -> None:
            sent_sessions.append(self.sid)

    class _SessionConn:
        def __init__(self, sid: int) -> None:
            self.mav = _SessionMav(sid)
            self.source_system = 255
            self.source_component = 240

        def close(self) -> None:
            pass

    c_close._mav = _SessionConn(1)
    c_close._sysid, c_close._compid = 1, 1
    w_probe = px4mod._PendingCommand(command=400, send_fn=lambda _c: None, armed=True, session_id=c_close._session_id)
    c_close._cmd_waiters.append(w_probe)
    c_close.close()
    assert w_probe.cancelled is True
    assert c_close._cmd_waiters == []

    # Suspended send_command across close() + immediate reopen raises instead of retrying on the new session.
    c_close._mav = _SessionConn(1)
    c_close._sysid, c_close._compid = 1, 1

    class _ReopenMidWaitSim:
        def __init__(self) -> None:
            self.time = 0.0
            self.did_reopen = False

        def wait_until(self, predicate, sim_timeout: float) -> None:
            del sim_timeout
            if not self.did_reopen:
                self.did_reopen = True
                c_close.close()
                c_close._session_id += 1
                c_close._mav = _SessionConn(2)
                c_close._sysid, c_close._compid = 1, 1
            self.time += 1.5
            predicate()

    with pytest.raises(RuntimeError, match="closed while waiting"):
        c_close.send_command(400, 1.0, timeout=5.0, sim=_ReopenMidWaitSim())
    assert sent_sessions == [1]

    # 3. set_current_mission_item latches confirmation on waiter even if PX4 immediately advances 2 -> 3.
    c_mc = px4mod.OffboardClient()
    mc_sent: list[int] = []

    class _McMav:
        def mission_set_current_send(self, _s, _c, seq: int) -> None:
            mc_sent.append(seq)

    class _McConn:
        mav = _McMav()
        source_system = 255
        source_component = 240

    class _McAdvanceSim:
        time = 0.0

        def wait_until(self, predicate, sim_timeout: float) -> None:
            del sim_timeout
            assert mc_sent == [2]
            for reported in (2, 3):
                c_mc._on_msg(
                    type(
                        "_Mc",
                        (),
                        {
                            "seq": reported,
                            "get_type": lambda self: "MISSION_CURRENT",
                            "get_srcSystem": lambda self: 1,
                            "get_srcComponent": lambda self: 1,
                        },
                    )()
                )
            assert predicate()

    class _OneStepSim:
        time = 0.0

        def wait_until(self, predicate, sim_timeout: float) -> None:
            del sim_timeout
            assert predicate()

    c_mc._mav = _McConn()
    c_mc._sysid, c_mc._compid = 1, 1
    assert c_mc.set_current_mission_item(2, timeout=2.0, sim=_McAdvanceSim()) == 2
    assert mc_sent == [2]
    assert c_mc.mission_current() == 3

    # 4. _record_status_text_locked never rewinds _last_fail backwards when a chunked failure completes.
    c_st = px4mod.OffboardClient()
    c_st._mav = _McConn()
    c_st._sysid, c_st._compid = 1, 1
    c_st._on_msg(
        type(
            "_St0",
            (),
            {
                "text": "P" * 50,
                "severity": ml.MAV_SEVERITY_CRITICAL,
                "id": 77,
                "chunk_seq": 0,
                "get_type": lambda self: "STATUSTEXT",
                "get_srcSystem": lambda self: 1,
                "get_srcComponent": lambda self: 1,
            },
        )()
    )
    # Age chunk 0's stored first_ts by 5 s to simulate a delayed final chunk containing "denied".
    key = (1, 1, 77)
    first_ts, last_ts, sev, parts, end_seq = c_st._status_chunks[key]
    old_ts = first_ts - 5.0
    c_st._status_chunks[key] = (old_ts, last_ts, sev, parts, end_seq)
    before_tail = time.monotonic()
    c_st._on_msg(
        type(
            "_St1",
            (),
            {
                "text": " arming denied",
                "severity": ml.MAV_SEVERITY_CRITICAL,
                "id": 77,
                "chunk_seq": 1,
                "get_type": lambda self: "STATUSTEXT",
                "get_srcSystem": lambda self: 1,
                "get_srcComponent": lambda self: 1,
            },
        )()
    )
    assert c_st._last_fail >= before_tail

    # 5. Atomic gesture check with cancel_mode()/terminate() never overwrites neutral sticks with _GESTURE_RC.
    c_g = px4mod.OffboardClient()
    c_g._mav = _McConn()
    c_g._sysid, c_g._compid = 1, 1
    c_g._rel_alt = 0.0
    c_g._mode = "Altitude"
    c_g.arm(gesture=True)
    real_lock = c_g._lock
    exits = [0]

    class _CancelAfterSnapshot:
        def __enter__(self):
            real_lock.acquire()
            return self

        def __exit__(self, *exc):
            real_lock.release()
            exits[0] += 1
            if exits[0] == 2:  # right after snapshot of want_arm/arm_gesture, before gesture-set lock
                c_g.cancel_mode()

    c_g._lock = _CancelAfterSnapshot()  # type: ignore[assignment]
    try:
        c_g._service_requests(c_g._arm_since + 10.0, px4mod._RequestState())
    finally:
        c_g._lock = real_lock
    assert c_g._rc == (0, 0, 500, 0)

    # 6. cancel_transfer() + upload_mission() and A -> B -> C preserve require_open against delayed MISSION_ACK.
    c_tr = px4mod.OffboardClient()
    tr_counts: list[int] = []

    class _TrMav:
        def mission_count_send(self, _s, _c, cnt: int, _t: int) -> None:
            tr_counts.append(cnt)

    class _TrConn:
        mav = _TrMav()
        source_system = 255
        source_component = 240

    c_tr._mav = _TrConn()
    c_tr._sysid, c_tr._compid = 1, 1
    item_a = MissionItem(seq=0, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=1, y=0, z=5.0)
    item_b = MissionItem(seq=0, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=2, y=0, z=5.0)
    item_c = MissionItem(seq=0, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=3, y=0, z=5.0)
    st_tr = px4mod._RequestState()
    c_tr.upload_mission([item_a])
    c_tr._service_requests(100.0, st_tr)
    assert tr_counts == [1]
    c_tr.cancel_transfer()
    c_tr.upload_mission([item_b])
    delayed_ack = type(
        "_MAck",
        (),
        {
            "type": ml.MAV_MISSION_ACCEPTED,
            "mission_type": ml.MAV_MISSION_TYPE_MISSION,
            "target_system": 255,
            "target_component": 240,
            "get_type": lambda self: "MISSION_ACK",
            "get_srcSystem": lambda self: 1,
            "get_srcComponent": lambda self: 1,
        },
    )()
    c_tr._on_msg(delayed_ack)
    assert not c_tr.mission_uploaded()
    # Replace B with C before B even opens -> C still guards against delayed reply for A.
    c_tr.upload_mission([item_c])
    c_tr._on_msg(delayed_ack)
    assert not c_tr.mission_uploaded()
    c_tr._service_requests(102.0, st_tr)
    assert tr_counts == [1, 1]
    c_tr._on_msg(delayed_ack)
    assert c_tr.mission_uploaded()

    # 7. Live UDP checks: disarm cancels active try_arm, param_get with param_set exclusion,
    #    _verified_params gen guard, reboot integral float check, exact-50 STATUSTEXT flush, wire bounds.
    ap, client = _connected_pair()
    try:
        orig_handle = ap._handle

        # 7a. disarm() cancels an active synchronous try_arm() waiter so no retry re-arms after disarm.
        def drop_arm_only(msg):
            if msg.get_type() == "COMMAND_LONG" and msg.command == ml.MAV_CMD_COMPONENT_ARM_DISARM and msg.param1 > 0.5:
                return
            orig_handle(msg)

        ap._handle = drop_arm_only  # type: ignore[method-assign]
        arm_exc: list[BaseException] = []

        def run_try_arm() -> None:
            try:
                client.try_arm(timeout=5.0)
            except BaseException as exc:
                arm_exc.append(exc)

        t_arm = threading.Thread(target=run_try_arm, daemon=True)
        t_arm.start()
        deadline = time.monotonic() + 2.0
        while not client._cmd_waiters and time.monotonic() < deadline:
            time.sleep(0.01)
        client.disarm()
        t_arm.join(timeout=2.0)
        assert len(arm_exc) == 1 and isinstance(arm_exc[0], RuntimeError) and "cancelled" in str(arm_exc[0])
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 7b. param_get() enforces the same-parameter waiter exclusion with param_set(verify=True).
        def drop_alt_param(msg):
            if msg.get_type() == "PARAM_SET" and msg.param_id.split("\x00", 1)[0] == "MIS_TAKEOFF_ALT":
                return
            orig_handle(msg)

        ap._handle = drop_alt_param  # type: ignore[method-assign]
        t_pw = threading.Thread(
            target=lambda: pytest.raises(
                TimeoutError, client.param_set, "MIS_TAKEOFF_ALT", 7.0, verify=True, timeout=0.4
            ),
            daemon=True,
        )
        t_pw.start()
        deadline = time.monotonic() + 1.0
        while not client._param_waiters and time.monotonic() < deadline:
            time.sleep(0.01)
        with pytest.raises(RuntimeError, match="already in progress"):
            client.param_get("MIS_TAKEOFF_ALT", sim=_OneStepSim(), timeout=0.5)
        t_pw.join(timeout=2.0)
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 7c. Intervening fire-and-forget param_set invalidates _verified_params even if earlier verified write resumes after.
        orig_wait_param = client._wait_param_reply

        def _interleave_fire_and_forget(*args, **kwargs):
            res = orig_wait_param(*args, **kwargs)
            client.param_set("MIS_TAKEOFF_ALT", 15.0)
            return res

        client._wait_param_reply = _interleave_fire_and_forget  # type: ignore[method-assign]
        try:
            assert client.param_set("MIS_TAKEOFF_ALT", 7.0, verify=True, timeout=2.0) == pytest.approx(7.0)
        finally:
            client._wait_param_reply = orig_wait_param  # type: ignore[method-assign]
        assert "MIS_TAKEOFF_ALT" not in client._verified_params

        # 7.4 reboot() accepts integral float in verify_params for INT32 parameter and rejects non-integral / overflow.
        ap.reboot_mode = "boot_state"
        assert client.reboot(timeout=5.0, heartbeat_gap=1.0, verify_params={"CA_ROTOR_COUNT": 4.0}).accepted
        with pytest.raises(RuntimeError, match="did not persist"):
            client.reboot(timeout=5.0, heartbeat_gap=1.0, verify_params={"CA_ROTOR_COUNT": 4.5})
        with pytest.raises(ValueError, match="32-bit float"):
            client.reboot(timeout=5.0, heartbeat_gap=1.0, verify_params={"MIS_TAKEOFF_ALT": 1e40})

        # 7e. Exact-50-byte and exact-100-byte chunked STATUSTEXT without empty terminator flush cleanly.
        t_exact = time.monotonic()
        exact50 = "E" * 50
        ap.send_statustext(exact50, severity=ml.MAV_SEVERITY_INFO, chunk_id=88)
        # Next message from same source flushes exact50 immediately in arrival order.
        ap.send_statustext("after50", severity=ml.MAV_SEVERITY_INFO, chunk_id=89)
        got_after = client.wait_status_text("after50", timeout=2.0, since=t_exact)
        seen_texts = [s.text for s in client.status_texts(since=t_exact)]
        assert exact50 in seen_texts and seen_texts.index(exact50) < seen_texts.index(got_after.text)

        # Standalone exact-100-byte chunked STATUSTEXT with no follow-up flushes after idle timeout.
        t_idle = time.monotonic()
        exact100 = "F" * 50 + "G" * 50
        ap.send_statustext(exact100, severity=ml.MAV_SEVERITY_WARNING, chunk_id=90)
        got_100 = client.wait_status_text(exact100, timeout=2.0, since=t_idle)
        assert got_100.text == exact100 and got_100.severity == ml.MAV_SEVERITY_WARNING

        # 7f. Wire-bounds validation rejects float32 overflow / inf in send_command and bad MissionItem fields upfront.
        with pytest.raises(ValueError, match="32-bit float"):
            client.send_command(400, 1e40)
        with pytest.raises(ValueError, match="32-bit float"):
            client.send_command(400, math.inf)
        # NaN remains permitted in COMMAND_LONG params as MAVLink's "unchanged/ignore" sentinel.
        ap.command_handler = lambda msg: (ml.MAV_RESULT_ACCEPTED, [], False) if msg.command == 192 else None
        assert client.send_command(192, math.nan, timeout=2.0).accepted
        ap.command_handler = None
        bad_frame_item = MissionItem(
            seq=0, frame=256, command=5003, autocontinue=True, params=(10.0, 0.0, 0.0, 0.0), x=0, y=0, z=0.0
        )
        with pytest.raises(ValueError, match="frame"):
            client.upload_geofence([bad_frame_item], timeout=1.0)
        bad_z_item = MissionItem(
            seq=0, frame=3, command=5100, autocontinue=True, params=(0.0, 0.0, 0.0, 0.0), x=0, y=0, z=1e40
        )
        with pytest.raises(ValueError, match="32-bit float"):
            client.upload_rally_points([bad_z_item], timeout=1.0)
    finally:
        client.close()
        ap.stop()


def test_round4_hardening_superseded_writes_selection_reboot_clock_ack_flush_shell_and_reopen(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify round-4 fixes: superseded verified param retries, start_mission/upload_mission cancelling
    set_current_mission_item waiters, reboot(sim=...) clock on an open() client, immediate exact-50
    STATUSTEXT flush before COMMAND_ACK, shell_command bounded wait and session binding, open()
    clearing prior settled geofence/rally results, and mid-pull geofence stall retry keeping sent_seqs.
    """
    from pymavlink import mavutil

    from nexus_uav._src.peers.px4_sitl import offboard as px4mod

    # 1. reboot(sim=...) on an open() client (_sim is None) stamps heartbeat arrivals on the explicit
    #    Sim clock so continuous 1 Hz heartbeats during a slow reply never invent a fake reboot gap.
    c_rb = px4mod.OffboardClient()
    rb_cmds: list[int] = []

    class _RbMav:
        def command_long_send(self, _s, _c, cmd: int, _conf: int, *_p) -> None:
            rb_cmds.append(int(cmd))

    class _RbConn:
        mav = _RbMav()
        source_system = 255
        source_component = 240

    def _hb_msg() -> object:
        return type(
            "_Hb",
            (),
            {
                "base_mode": 0,
                "custom_mode": 0,
                "system_status": ml.MAV_STATE_STANDBY,
                "get_type": lambda self: "HEARTBEAT",
                "get_srcSystem": lambda self: 1,
                "get_srcComponent": lambda self: 1,
            },
        )()

    class _ContinuousHbSim:
        def __init__(self) -> None:
            self.time = 0.0
            self._acked = False
            self._last_hb = 0.0

        def wait_until(self, predicate, sim_timeout: float) -> None:
            t0 = self.time
            while True:
                if predicate():
                    return
                self.time = round(self.time + 0.5, 4)
                if self.time - self._last_hb >= 1.0:
                    self._last_hb = self.time
                    c_rb._on_msg(_hb_msg())
                if not self._acked and ml.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN in rb_cmds and self.time >= 2.5:
                    self._acked = True
                    c_rb._on_msg(
                        type(
                            "_Ack",
                            (),
                            {
                                "command": ml.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN,
                                "result": ml.MAV_RESULT_ACCEPTED,
                                "result_param2": 0,
                                "target_system": 255,
                                "target_component": 240,
                                "get_type": lambda self: "COMMAND_ACK",
                                "get_srcSystem": lambda self: 1,
                                "get_srcComponent": lambda self: 1,
                            },
                        )()
                    )
                if predicate():
                    return
                if self.time - t0 >= sim_timeout:
                    raise TimeoutError("sim timeout")

    c_rb._mav = _RbConn()
    c_rb._sysid, c_rb._compid = 1, 1
    c_rb._on_msg(_hb_msg())  # initial heartbeat before reboot, _sim is None
    with pytest.raises(TimeoutError, match="did not drop heartbeats"):
        c_rb.reboot(timeout=5.0, heartbeat_gap=2.0, verify_params={}, sim=_ContinuousHbSim())
    assert c_rb._hb_sim_clock is None

    # 2. Mid-pull stall retry on a multi-item geofence upload preserves sent_seqs when the peer keeps its place.
    c_f = px4mod.OffboardClient()
    f_counts: list[int] = []
    f_items: list[int] = []

    class _FenceMav:
        def mission_count_send(self, _s, _c, count: int, _t: int) -> None:
            f_counts.append(count)

        def mission_item_int_send(self, _s, _c, seq: int, *_rest) -> None:
            f_items.append(seq)

    class _FenceConn:
        mav = _FenceMav()
        source_system = 255
        source_component = 240

    class _StallResumeSim:
        def __init__(self) -> None:
            self.time = 0.0
            self._phase = 0

        def wait_until(self, predicate, sim_timeout: float) -> None:
            t0 = self.time
            while True:
                if predicate():
                    return
                if self._phase == 0:
                    # Peer pulls items 0 and 1, then stalls for 3.5 s so a stall retry fires.
                    for seq in (0, 1):
                        c_f._on_msg(
                            type(
                                "_Req",
                                (),
                                {
                                    "seq": seq,
                                    "mission_type": ml.MAV_MISSION_TYPE_FENCE,
                                    "target_system": 255,
                                    "target_component": 240,
                                    "get_type": lambda self: "MISSION_REQUEST_INT",
                                    "get_srcSystem": lambda self: 1,
                                    "get_srcComponent": lambda self: 1,
                                },
                            )()
                        )
                    self.time = 0.5
                    self._phase = 1
                elif self._phase == 1:
                    self.time = 4.0  # > _MISSION_STALL_RETRY_S after progress at 0.5 s -> triggers stall retry
                    self._phase = 2
                elif self._phase == 2:
                    assert len(f_counts) == 2
                    # Peer kept its place and pulls only item 2, then sends MAV_MISSION_ACCEPTED.
                    c_f._on_msg(
                        type(
                            "_Req2",
                            (),
                            {
                                "seq": 2,
                                "mission_type": ml.MAV_MISSION_TYPE_FENCE,
                                "target_system": 255,
                                "target_component": 240,
                                "get_type": lambda self: "MISSION_REQUEST_INT",
                                "get_srcSystem": lambda self: 1,
                                "get_srcComponent": lambda self: 1,
                            },
                        )()
                    )
                    c_f._on_msg(
                        type(
                            "_Ack",
                            (),
                            {
                                "type": ml.MAV_MISSION_ACCEPTED,
                                "mission_type": ml.MAV_MISSION_TYPE_FENCE,
                                "target_system": 255,
                                "target_component": 240,
                                "get_type": lambda self: "MISSION_ACK",
                                "get_srcSystem": lambda self: 1,
                                "get_srcComponent": lambda self: 1,
                            },
                        )()
                    )
                    self.time = 4.5
                    self._phase = 3
                else:
                    self.time += 0.5
                if predicate():
                    return
                if self.time - t0 >= sim_timeout:
                    raise TimeoutError("sim timeout")

    c_f._mav = _FenceConn()
    c_f._sysid, c_f._compid = 1, 1
    poly3 = geofence_polygon([(47.397, 8.545), (47.398, 8.545), (47.398, 8.546)])
    assert c_f.upload_geofence(poly3, timeout=10.0, sim=_StallResumeSim()) == ml.MAV_MISSION_ACCEPTED
    assert f_items == [0, 1, 2]

    # 3. Reopening with a queued flight mission wipes settled geofence/rally results from the earlier session.
    ap, client = _connected_pair()
    try:
        assert client.upload_geofence([geofence_circle(47.397, 8.545, 25.0)], timeout=2.0) == ml.MAV_MISSION_ACCEPTED
        assert client.geofence_ack() == ml.MAV_MISSION_ACCEPTED
        assert client.geofence_count() == 1
        client.close()

        wp0 = MissionItem(seq=0, frame=3, command=NAV_WAYPOINT, autocontinue=True, params=(0, 0, 0, 0), x=1, y=2, z=5.0)
        client.upload_mission([wp0])
        dummy_mav = type(
            "_DummyMav",
            (),
            {"heartbeat_send": lambda self, *a: None, "mission_count_send": lambda self, *a: None},
        )()
        dummy_conn = type(
            "_DummyConn",
            (),
            {
                "mav": dummy_mav,
                "recv_match": lambda self, **kw: time.sleep(0.01) or None,
                "close": lambda self: None,
            },
        )()
        with monkeypatch.context() as mp:
            mp.setattr(mavutil, "mavlink_connection", lambda *a, **kw: dummy_conn)
            client.open()
            assert client.mission_count() == 1
            assert client.geofence_ack() is None
            assert client.geofence_count() == 0
            client.close()
    finally:
        client.close()
        ap.stop()

    # 4. Live UDP tests: superseded verified param retry, start_mission cancelling set_current_mission_item,
    #    exact-50 refusal flushed before COMMAND_ACK, and shell_command bounded wait + session binding.
    ap, client = _connected_pair()
    try:
        orig_handle = ap._handle

        # 4a. Unverified param_set supersedes a waiting verified write so its 0.5 s retry never overwrites the new value.
        param_sets_seen: list[tuple[str, float]] = []

        def drop_first_two_alt(msg):
            if msg.get_type() == "PARAM_SET" and msg.param_id.split("\x00", 1)[0] == "MIS_TAKEOFF_ALT":
                param_sets_seen.append((msg.param_id.split("\x00", 1)[0], float(msg.param_value)))
                return  # drop both replies so the verified write would retry after 0.5 s if not superseded
            orig_handle(msg)

        ap._handle = drop_first_two_alt  # type: ignore[method-assign]
        pw_exc: list[BaseException] = []

        def run_verified_write() -> None:
            try:
                client.param_set("MIS_TAKEOFF_ALT", 7.0, verify=True, timeout=2.0)
            except BaseException as exc:
                pw_exc.append(exc)

        t_pw = threading.Thread(target=run_verified_write, daemon=True)
        t_pw.start()
        deadline = time.monotonic() + 2.0
        while not param_sets_seen and time.monotonic() < deadline:
            time.sleep(0.01)
        client.param_set("MIS_TAKEOFF_ALT", 15.0)
        t_pw.join(timeout=2.0)
        assert len(pw_exc) == 1 and isinstance(pw_exc[0], RuntimeError) and "superseded" in str(pw_exc[0])
        time.sleep(0.65)
        assert [round(v, 1) for _, v in param_sets_seen] == [7.0, 15.0]
        assert "MIS_TAKEOFF_ALT" not in client._verified_params
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 4b. start_mission() cancels a pending set_current_mission_item() waiter so it never retries the old seq.
        mc_seen: list[int] = []

        def drop_mc_3(msg):
            if msg.get_type() == "MISSION_SET_CURRENT":
                mc_seen.append(int(msg.seq))
                if int(msg.seq) == 3:
                    return
            orig_handle(msg)

        ap._handle = drop_mc_3  # type: ignore[method-assign]
        mc_exc: list[BaseException] = []

        def run_select_3() -> None:
            try:
                client.set_current_mission_item(3, timeout=3.0)
            except BaseException as exc:
                mc_exc.append(exc)

        t_mc = threading.Thread(target=run_select_3, daemon=True)
        t_mc.start()
        deadline = time.monotonic() + 2.0
        while 3 not in mc_seen and time.monotonic() < deadline:
            time.sleep(0.01)
        client.start_mission()
        t_mc.join(timeout=2.0)
        assert len(mc_exc) == 1 and isinstance(mc_exc[0], RuntimeError) and "superseded" in str(mc_exc[0])
        client.cancel_mode()
        count_3 = mc_seen.count(3)
        time.sleep(0.65)
        assert mc_seen.count(3) == count_3
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 4.3 Exact-50-byte chunked STATUSTEXT refusal followed immediately by COMMAND_ACK lands in CommandError.
        exact_reason = "Arming denied: exact fifty byte refusal message!!!"
        assert len(exact_reason) == 50

        def exact50_refusal(msg):
            if msg.get_type() == "COMMAND_LONG" and msg.command == ml.MAV_CMD_COMPONENT_ARM_DISARM:
                ap.send_statustext(exact_reason, severity=ml.MAV_SEVERITY_CRITICAL, chunk_id=95)
                ap.send_command_ack(
                    msg.command,
                    ml.MAV_RESULT_DENIED,
                    target_system=msg.get_srcSystem(),
                    target_component=msg.get_srcComponent(),
                )
                return
            orig_handle(msg)

        ap._handle = exact50_refusal  # type: ignore[method-assign]
        with pytest.raises(CommandError) as exc_info:
            client.arm(check=True, timeout=2.0)
        assert exact_reason in str(exc_info.value)
        assert any(s.text == exact_reason for s in exc_info.value.ack.status_texts)
        ap._handle = orig_handle  # type: ignore[method-assign]

        # 4.4 shell_command respects its timeout while another command holds the shell, and fails if closed while waiting.
        release_slow = threading.Event()
        slow_entered = threading.Event()

        def slow_shell(cmd: str) -> str:
            if cmd == "slow":
                slow_entered.set()
                release_slow.wait(timeout=3.0)
                return "done\r\n"
            return f"ran: {cmd}\r\n"

        ap.shell_handler = slow_shell
        # Prime shell sync once so the first thread enters slow_shell immediately.
        assert client.shell_command("warmup", timeout=2.0) == "ran: warmup"
        slow_err: list[BaseException] = []

        def run_slow_shell() -> None:
            try:
                client.shell_command("slow", timeout=4.0)
            except BaseException as exc:
                slow_err.append(exc)

        t_slow = threading.Thread(target=run_slow_shell, daemon=True)
        t_slow.start()
        assert slow_entered.wait(timeout=2.0)
        t_start = time.monotonic()
        with pytest.raises(TimeoutError, match="MAVLink shell busy"):
            client.shell_command("fast", timeout=0.2)
        assert time.monotonic() - t_start < 1.0

        # Closing while queued behind a busy shell wakes and raises instead of executing on a later session.
        queued_err: list[BaseException] = []

        def run_queued_shell() -> None:
            try:
                client.shell_command("after_close", timeout=5.0)
            except BaseException as exc:
                queued_err.append(exc)

        t_q = threading.Thread(target=run_queued_shell, daemon=True)
        t_q.start()
        time.sleep(0.05)
        release_slow.set()
        client.close()
        t_q.join(timeout=2.0)
        t_slow.join(timeout=3.0)
        assert len(queued_err) == 1 and isinstance(queued_err[0], RuntimeError) and "closed" in str(queued_err[0])
    finally:
        client.close()
        ap.stop()
