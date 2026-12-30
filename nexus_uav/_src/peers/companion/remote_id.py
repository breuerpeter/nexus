"""MAVLink Open Drone ID responder for the companion peer over User Datagram Protocol (UDP)."""

from __future__ import annotations

import contextlib
import math
import select
import socket
import threading
import time

from nexus_uav._src.core import logger
from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.core.locks import bind_unclaimed_udp

try:
    from pymavlink.dialects.v20 import common as mavlink
except ImportError as exc:
    raise MissingExtraError("Companion peer requires the companion extra; install nexus-uav[companion]") from exc

DEFAULT_COMPONENT_ID, HEARTBEAT_PERIOD, _MAX_CUSTOM_MODE, _GCS_SYSID, _MAX_READS_PER_PASS = (
    156,
    1.0,
    0xFFFFFFFF,
    255,
    32,
)


def _check_uint(label: str, val: int, low: int, high: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or not low <= val <= high:
        raise ValueError(f"{label} must be in {low}..{high}, got {val!r}")
    return val


class RemoteIdResponder:
    """MAVLink Open Drone ID responder emitting 1 Hz heartbeats and handling ``OPEN_DRONE_ID_SYSTEM``."""

    def __init__(
        self,
        *,
        component_id: int = DEFAULT_COMPONENT_ID,
        custom_mode: int = 0,
        enabled: bool = True,
        system_id: int | None = None,
        heartbeat_period: float = HEARTBEAT_PERIOD,
        name: str = "companion-remote-id",
    ) -> None:
        self.component_id = _check_uint("component_id", component_id, 1, 255)
        self.custom_mode = _check_uint("custom_mode", custom_mode, 0, _MAX_CUSTOM_MODE)
        self._configured_system_id = None if system_id is None else _check_uint("system_id", system_id, 1, 254)
        self.system_id = self._configured_system_id
        if not isinstance(enabled, bool):
            raise ValueError(f"enabled must be a bool, got {enabled!r}")
        if (
            isinstance(heartbeat_period, bool)
            or not isinstance(heartbeat_period, int | float)
            or not math.isfinite(heartbeat_period)
            or heartbeat_period <= 0.0
        ):
            raise ValueError(f"invalid heartbeat_period: {heartbeat_period!r}")
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self.enabled, self._heartbeat_period, self._name = enabled, float(heartbeat_period), name
        self._mav = mavlink.MAVLink(None, srcSystem=self.system_id or 0, srcComponent=self.component_id)
        self.last_operator_location: tuple[float, float, float] | None = None
        self.received_system_frames = 0
        self.port: int | None = None
        self._sock: socket.socket | None = None
        self._router: tuple[str, int] | None = None
        self._session_stop: threading.Event | None = None
        self._thread: threading.Thread | None = None

    def set_custom_mode(self, custom_mode: int) -> None:
        checked = _check_uint("custom_mode", custom_mode, 0, _MAX_CUSTOM_MODE)
        with self._lock:
            self.custom_mode = checked

    def set_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise ValueError(f"enabled must be a bool, got {enabled!r}")
        with self._lock:
            self.enabled = enabled

    def _pack_locked(self, msg: mavlink.MAVLink_message) -> bytes:
        raw = msg.pack(self._mav)
        self._mav.seq = (self._mav.seq + 1) % 256
        return raw

    def _pack_hb_locked(self) -> bytes | None:
        if not self.enabled or self.system_id is None:
            return None
        msg = mavlink.MAVLink_heartbeat_message(
            mavlink.MAV_TYPE_ODID, mavlink.MAV_AUTOPILOT_INVALID, 0, self.custom_mode, mavlink.MAV_STATE_ACTIVE, 3
        )
        return self._pack_locked(msg)

    def _pack_arm_locked(self) -> bytes | None:
        if not self.enabled or self.system_id is None:
            return None
        if self.custom_mode == 0:
            st, err = mavlink.MAV_ODID_ARM_STATUS_GOOD_TO_ARM, b""
        else:
            st, err = mavlink.MAV_ODID_ARM_STATUS_PRE_ARM_FAIL_GENERIC, f"fault 0x{self.custom_mode:x}".encode()
        return self._pack_locked(mavlink.MAVLink_open_drone_id_arm_status_message(st, err))

    def heartbeat(self) -> bytes | None:
        """Return one packed ``MAV_TYPE_ODID`` ``HEARTBEAT``, or ``None`` when silenced or unlatched."""
        with self._lock:
            return self._pack_hb_locked()

    def arm_status(self) -> bytes | None:
        """Return one packed ``OPEN_DRONE_ID_ARM_STATUS``, or ``None`` when silenced or unlatched."""
        with self._lock:
            return self._pack_arm_locked()

    def _handle_locked(self, data: bytes, sender: tuple[str, int] | None = None) -> list[bytes]:
        if self._router is not None and sender != self._router:
            return []
        parser = mavlink.MAVLink(None)
        parser.robust_parsing = True
        replies: list[bytes] = []
        for msg in parser.parse_buffer(data) or ():
            if msg.get_type() == "BAD_DATA" or msg.get_msgId() == mavlink.MAVLINK_MSG_ID_UNKNOWN:
                continue
            src = msg.get_srcSystem()
            if src <= 0:
                continue
            if isinstance(msg, mavlink.MAVLink_heartbeat_message):
                if (
                    src != _GCS_SYSID
                    and msg.get_srcComponent() == mavlink.MAV_COMP_ID_AUTOPILOT1
                    and msg.type != mavlink.MAV_TYPE_GCS
                    and msg.autopilot != mavlink.MAV_AUTOPILOT_INVALID
                ):
                    if self.system_id is None:
                        self.system_id = self._mav.srcSystem = src
                    if src == self.system_id and self._router is None and sender is not None:
                        self._router = sender
            elif isinstance(msg, mavlink.MAVLink_open_drone_id_system_message) and self.system_id is not None:
                if msg.target_system not in (0, self.system_id) or msg.target_component not in (0, self.component_id):
                    continue
                if self._router is None and sender is not None:
                    self._router = sender
                self.last_operator_location = (
                    msg.operator_latitude / 1e7,
                    msg.operator_longitude / 1e7,
                    float(msg.operator_altitude_geo),
                )
                self.received_system_frames += 1
                if self.enabled and self.custom_mode == 0 and (reply := self._pack_arm_locked()) is not None:
                    replies.append(reply)
        return replies

    def handle(self, data: bytes, *, sender: tuple[str, int] | None = None) -> list[bytes]:
        """Process one MAVLink datagram and return any reply datagrams."""
        with self._lock:
            return self._handle_locked(data, sender)

    def _cleanup_session_locked(
        self, *, expected_sock: socket.socket | None = None, clear_thread: bool = False
    ) -> socket.socket | None:
        if expected_sock is not None and self._sock is not expected_sock:
            return None
        sock, self._sock = self._sock, None
        self.port = None
        self._router = None
        self.system_id = self._configured_system_id
        self._mav.srcSystem = self._configured_system_id or 0
        self._session_stop = None
        if clear_thread:
            self._thread = None
        return sock

    def start(self) -> None:
        """Bind a loopback UDP socket and start the background heartbeat and reply loop."""
        with self._lifecycle_lock:
            with self._lock:
                if self._thread is not None and self._thread.is_alive():
                    raise RuntimeError("responder is already running")
                stale_sock = self._cleanup_session_locked(clear_thread=True)
                self.last_operator_location = None
                self.received_system_frames = 0
            if stale_sock is not None:
                with contextlib.suppress(OSError):
                    stale_sock.close()
            session_stop = threading.Event()
            sock: socket.socket | None = None
            try:
                sock = bind_unclaimed_udp("127.0.0.1")
                sock.setblocking(False)
                port = int(sock.getsockname()[1])
                thread = threading.Thread(target=self._serve, args=(session_stop, sock), name=self._name, daemon=True)
                with self._lock:
                    self._sock, self.port, self._session_stop, self._thread = sock, port, session_stop, thread
                thread.start()
            except BaseException:
                session_stop.set()
                with self._lock:
                    owned = self._cleanup_session_locked(expected_sock=sock, clear_thread=True)
                for candidate in (owned, sock):
                    if candidate is not None:
                        with contextlib.suppress(OSError):
                            candidate.close()
                raise

    def alive(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def stop(self, *, timeout: float = 5.0) -> None:
        """Stop the responder thread and close its UDP socket. Idempotent."""
        with self._lifecycle_lock:
            with self._lock:
                if self._session_stop is not None:
                    self._session_stop.set()
                t = self._thread
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(timeout=timeout)
            with self._lock:
                if self._thread is not None and self._thread.is_alive():
                    return
                sock = self._cleanup_session_locked(clear_thread=True)
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.close()

    def _serve(self, session_stop: threading.Event, sock: socket.socket) -> None:
        next_beat = 0.0
        try:
            while not session_stop.is_set():
                now = time.monotonic()
                wait_s = min(0.02, max(0.0, next_beat - now)) if next_beat > now else 0.02
                try:
                    ready = select.select([sock], [], [], wait_s)[0]
                except (OSError, ValueError) as exc:
                    if not session_stop.is_set():
                        logger.warning("companion: Remote ID select failed (%s); stopping loop", exc)
                    return
                if ready and not session_stop.is_set():
                    for _ in range(_MAX_READS_PER_PASS):
                        try:
                            data, sender = sock.recvfrom(65536)
                        except OSError:
                            break
                        with self._lock:
                            if session_stop.is_set() or self._sock is not sock:
                                return
                            replies = self._handle_locked(data, sender)
                            if self.enabled:
                                for reply in replies:
                                    with contextlib.suppress(OSError):
                                        sock.sendto(reply, sender)
                now = time.monotonic()
                if now >= next_beat:
                    with self._lock:
                        if session_stop.is_set() or self._sock is not sock:
                            return
                        if self._router is not None and (hb := self._pack_hb_locked()) is not None:
                            with contextlib.suppress(OSError):
                                sock.sendto(hb, self._router)
                            next_beat = now + self._heartbeat_period
        finally:
            with self._lock:
                owned = self._cleanup_session_locked(expected_sock=sock)
            if owned is not None:
                with contextlib.suppress(OSError):
                    owned.close()

    def __enter__(self) -> RemoteIdResponder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


__all__ = ["DEFAULT_COMPONENT_ID", "HEARTBEAT_PERIOD", "RemoteIdResponder"]
