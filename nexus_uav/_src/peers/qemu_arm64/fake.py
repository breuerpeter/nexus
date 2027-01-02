"""In-process test fake for :class:`~nexus_uav._src.peers.qemu_arm64.runner.QemuArm64Peer`.

Implements the exact same peer contract (including ``clock = "free"`` so runs enforce ``--rtf 1``) without
launching Quick Emulator (QEMU) or requiring an ARM64 guest image on disk. On a wired flight-controller
Universal Asynchronous Receiver-Transmitter (UART) serial link, :class:`QemuArm64Fake` loops received bytes back
in-process using only the Python standard library (or exchanges MAVLink heartbeats when ``heartbeat=True``).
"""

from __future__ import annotations

import collections
import contextlib
import errno
import os
import select
import threading
import time
import tty
from collections.abc import Mapping
from typing import Any, ClassVar

from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.core.ports import PortMap
from nexus_uav._src.peers import check_peer_attrs
from nexus_uav._src.peers.instance import COUNT, check_instance
from nexus_uav._src.peers.pins import PeerPin, sanitize_pin_ref

from .runner import (
    BOOT_TIMEOUT,
    LINE,
    NAME,
    SSH_PORT,
    PortForward,
    _check_boot_timeout,
    _check_instance_port,
    _check_optional_label,
    _check_optional_pathlike,
    _check_optional_str,
    _check_serial_end,
    forwards,
    parse_forwards,
)

HEARTBEAT_PERIOD = 1.0
"""Seconds between MAVLink heartbeats when ``heartbeat=True``."""
_RETRY = frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR})


def _write_all(fd: int, data: bytes, stop: threading.Event) -> int:
    """Write all bytes of ``data`` to non-blocking ``fd``, polling with ``select`` until writable or ``stop`` sets."""
    view = memoryview(data)
    written = 0
    while written < len(view) and not stop.is_set():
        try:
            n = os.write(fd, view[written:])
        except OSError as exc:
            if exc.errno in _RETRY:
                try:
                    select.select([], [fd], [], 0.05)
                except (OSError, ValueError):
                    break
                continue
            raise
        if n <= 0:
            break
        written += n
    return written


class QemuArm64Fake:
    """In-process stand-in for :class:`QemuArm64Peer` on the peer contract without launching QEMU.

    Matches :class:`QemuArm64Peer`'s ``name = "qemu_arm64"`` and ``clock = "free"`` (enforcing ``--rtf 1``),
    checks configured TCP port forwards identically, binds no host sockets, and serves a wired ``autopilot`` UART
    pseudo-terminal in-process with byte loopback (``loopback=True``) or optional MAVLink heartbeat exchange
    (``heartbeat=True``).

    Args:
        image: Optional image path or reference recorded without inspecting disk or fetching archives.
        pin: Optional resolved :class:`~nexus_uav.sdk.PeerPin` recorded without checking disk or network.
        instance: Run instance index offsetting validated port forward bounds.
        log_dir: Optional run output directory (unused; the fake writes no files).
        serial: Optional wired serial endpoint mapping; serves ``serial["autopilot"]`` when present.
        autopilot: Optional target flight controller peer name requested via :meth:`peer_serial_links` (defaults to
            ``None`` for standalone runs; pass ``"px4_sitl"`` to wire a serial link to PX4 or a stand-in peer).
        label: Optional label identifying this peer on sibling peers' serial slot maps.
        forwards: Optional TCP port forward mapping validated with :func:`parse_forwards`.
        ssh_port: Base host SSH port included in forward validation (default :data:`SSH_PORT`, ``2222``).
        boot_timeout: Validated boot timeout in seconds accepted for preset compatibility with :class:`QemuArm64Peer`.
        loopback: When true (the default) and ``heartbeat`` is false, echo bytes received on the wired UART back
            onto the same serial link while recording them in :attr:`received_bytes`.
        heartbeat: When true, send periodic MAVLink onboard-computer heartbeats over the wired UART and count
            received MAVLink messages in :attr:`received` and :attr:`last` (requires ``nexus-uav[companion]``).
    """

    name = NAME
    clock = "free"
    static_ports = True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset(
        {"autopilot", "label", "forwards", "ssh_port", "boot_timeout", "loopback", "heartbeat", "instance"}
    )
    preset_forbidden_kwargs: ClassVar[frozenset[str]] = frozenset({"serial", "image"})

    @staticmethod
    def check_pin(pin: PeerPin) -> PeerPin:
        """Accept any resolved peer pin without checking local images or remote archives."""
        return pin

    @classmethod
    def default_serial_links(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, str]:
        """Return requested serial links for a preset or command-line fake QEMU ARM64 peer."""
        target = _check_optional_str(dict(attrs or {}).get("autopilot", "px4_sitl"), label="autopilot")
        return {LINE: target} if target else {}

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> QemuArm64Fake:
        """Construct the fake peer from its :class:`~nexus_uav.BuildContext` and run attributes."""
        check_peer_attrs(cls, attrs)
        merged: dict[str, Any] = {
            **attrs,
            "pin": ctx.pin,
            "instance": ctx.run_instance,
            "log_dir": ctx.run_dir,
            "serial": dict(ctx.serial),
        }
        return cls(**merged)

    def peer_serial_links(self) -> dict[str, str]:
        """Return the flight-controller serial link requested by this fake peer."""
        return {LINE: self.autopilot} if self.autopilot else {}

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> QemuArm64Fake:
        """Bind a Python-constructed :class:`QemuArm64Fake` atomically to the run's pin, instance, and serial link."""
        if self.alive() or self._up:
            raise RuntimeError(f"cannot rebind a running {type(self).__name__}")
        bound = check_instance(ctx.run_instance, owner=NAME)
        if bound is None:
            raise ValueError(f"{NAME} instance must be an integer in 0..{COUNT - 1}, got None")
        for link_name, fwd in self._forwards.items():
            _check_instance_port(fwd.host_port, bound, label=f"forward {link_name!r} host_port")
        if self._init_pin is not None:
            new_pin = ctx.pin if ctx.pin is not None else self._init_pin
        elif self._init_image is not None:
            new_pin = None
        else:
            new_pin = ctx.pin
        if new_pin is not None and not isinstance(new_pin, PeerPin):
            raise TypeError(f"pin must be a PeerPin or None, got {type(new_pin).__name__}")
        new_serial = dict(ctx.serial) if ctx.serial else dict(self._init_serial)
        new_serial_end = _check_serial_end(new_serial.get(LINE)) if LINE in new_serial else None
        self.instance = bound
        self.pin = new_pin
        self.image = new_pin.ref if new_pin is not None else self._init_image
        self.serial = new_serial
        self.serial_end = new_serial_end
        return self

    def __init__(
        self,
        image: str | os.PathLike[str] | None = None,
        *,
        pin: PeerPin | None = None,
        instance: int | None = None,
        log_dir: str | os.PathLike[str] | None = None,
        serial: Mapping[str, str] | None = None,
        autopilot: str | None = None,
        label: str | None = None,
        forwards: Mapping[str, Any] | None = None,
        ssh_port: int | None = SSH_PORT,
        boot_timeout: float = BOOT_TIMEOUT,
        loopback: bool = True,
        heartbeat: bool = False,
    ) -> None:
        del log_dir
        if pin is not None and not isinstance(pin, PeerPin):
            raise TypeError(f"pin must be a PeerPin or None, got {type(pin).__name__}")
        if not isinstance(loopback, bool):
            raise ValueError(f"loopback must be a bool, got {loopback!r}")
        if not isinstance(heartbeat, bool):
            raise ValueError(f"heartbeat must be a bool, got {heartbeat!r}")
        self._explicit_instance = check_instance(instance, owner=NAME)
        resolved_instance = 0 if self._explicit_instance is None else self._explicit_instance
        self._init_image: str | None = _check_optional_pathlike(image, label="image")
        self._init_pin: PeerPin | None = pin
        self._init_serial: dict[str, str] = dict(serial or ())
        self._init_ssh_port: int | None = ssh_port
        self.image: str | None = pin.ref if pin is not None else self._init_image
        self.pin: PeerPin | None = pin
        self.instance = resolved_instance
        self.autopilot: str | None = _check_optional_str(autopilot, label="autopilot")
        self.label: str | None = _check_optional_label(label)
        self.boot_timeout: float = _check_boot_timeout(boot_timeout)
        self._forwards: dict[str, PortForward] = parse_forwards(forwards, ssh_port=ssh_port)
        for link_name, fwd in self._forwards.items():
            _check_instance_port(fwd.host_port, self.instance, label=f"forward {link_name!r} host_port")
        self.serial: dict[str, str] = dict(self._init_serial)
        self.serial_end: str | None = _check_serial_end(self.serial.get(LINE)) if LINE in self.serial else None
        self.loopback = loopback
        self._heartbeat = heartbeat
        self.received: collections.Counter[str] = collections.Counter()
        """Count of MAVLink messages received on the UART when ``heartbeat=True``, keyed by message type."""
        self.last: dict[str, Any] = {}
        """Most recent MAVLink message received on the UART when ``heartbeat=True``, keyed by message type."""
        self._lock = threading.Lock()
        self._rx_chunks: list[bytes] = []
        self._rx_buf = bytearray()
        self._fd: int | None = None
        self._up = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def port_forwards(self) -> dict[str, PortForward]:
        """Configured TCP port forwards validated by this fake peer."""
        return dict(self._forwards)

    @property
    def forwards(self) -> dict[str, dict[str, Any]]:
        """Plain JSON-serializable summary of configured host-to-guest TCP port forwards."""
        return {
            name: {
                "host_port": fwd.host_port,
                "guest_port": fwd.guest_port,
                "host": fwd.host,
                "faultable": fwd.faultable,
            }
            for name, fwd in self._forwards.items()
        }

    @property
    def ssh_port(self) -> int | None:
        """Configured base host TCP port for SSH forwarding, or ``None`` when omitted."""
        ssh = self._forwards.get("ssh")
        return ssh.host_port if ssh is not None else None

    @property
    def heartbeat(self) -> bool:
        """Whether this fake peer runs in MAVLink heartbeat mode."""
        return self._heartbeat

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive fake ARM64 QEMU peer settings for ``TestedConfig`` receipts."""
        out: dict[str, Any] = {
            "forwards": self.forwards,
            "boot_timeout": self.boot_timeout,
            "loopback": self.loopback,
            "heartbeat": self.heartbeat,
        }
        if self.image is not None:
            out["image"] = sanitize_pin_ref(self.image)
        if self.autopilot is not None:
            out["autopilot"] = self.autopilot
        if self.label is not None:
            out["label"] = self.label
        if self.ssh_port is not None:
            out["ssh_port"] = self.ssh_port
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        return out

    @property
    def received_bytes(self) -> bytes:
        """All raw bytes received on the wired UART since the last :meth:`start`."""
        with self._lock:
            return bytes(self._rx_buf)

    @property
    def received_chunks(self) -> list[bytes]:
        """Ordered list of raw byte chunks read from the wired UART since the last :meth:`start`."""
        with self._lock:
            return list(self._rx_chunks)

    def ports(self) -> PortMap:
        """Return no live forwarded ports, naming why on lookup."""
        reason = "this run flies QemuArm64Fake, which launches no QEMU emulator"
        return PortMap(missing=dict.fromkeys(self._forwards, reason))

    def reserved_ports(self) -> dict[str, dict[str, Any]]:
        """Return validated host TCP forwards reserved for pre-start port conflict checking."""
        return forwards(self.instance, self._forwards)

    def artifacts(self) -> dict[str, str]:
        """Return no artifacts: the fake launches no guest and writes no console log."""
        return {}

    def send_uart(self, data: bytes) -> int:
        """Write raw bytes onto the fake guest's wired UART endpoint.

        Raises:
            RuntimeError: The fake isn't started or has no wired UART serial device.
        """
        with self._lock:
            fd = self._fd
        if not self._up or fd is None:
            raise RuntimeError("QemuArm64Fake has no open UART device; start() it with a wired autopilot serial link")
        return _write_all(fd, data, self._stop)

    def start(self) -> None:
        """Mark the fake running and open the wired UART loopback or MAVLink worker thread. Idempotent."""
        if self._up:
            return
        self._stop.clear()
        with self._lock:
            self._rx_chunks.clear()
            self._rx_buf.clear()
        self.received.clear()
        self.last.clear()
        if self.serial_end:
            mavlink_mod: Any = None
            if self._heartbeat:
                try:
                    from pymavlink.dialects.v20 import common as mavlink_mod
                except ImportError as exc:
                    raise MissingExtraError(
                        "QemuArm64Fake(heartbeat=True) requires the companion extra; install nexus-uav[companion]"
                    ) from exc
            fd = os.open(self.serial_end, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            try:
                if os.isatty(fd):
                    tty.setraw(fd)
            except BaseException:
                os.close(fd)
                raise
            with self._lock:
                self._fd = fd
            target = self._serve_mavlink if self._heartbeat else self._serve_loopback
            args: tuple[Any, ...] = (fd, mavlink_mod) if self._heartbeat else (fd,)
            self._thread = threading.Thread(
                target=target,
                args=args,
                name=f"qemu-arm64-fake-{self.instance}",
                daemon=True,
            )
            self._thread.start()
        self._up = True

    def stop(self) -> None:
        """Stop the UART worker thread and close its serial descriptor. Idempotent."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5.0)
            self._thread = None
        with self._lock:
            fd, self._fd = self._fd, None
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        self._up = False

    def alive(self) -> bool:
        """Return whether the fake (and its UART thread when wired) is running."""
        if not self._up:
            return False
        return self._thread.is_alive() if self._thread is not None else True

    def _serve_loopback(self, fd: int) -> None:
        try:
            while not self._stop.is_set():
                try:
                    ready = select.select([fd], [], [], 0.05)[0]
                except (OSError, ValueError):
                    break
                if not ready:
                    continue
                try:
                    chunk = os.read(fd, 65536)
                except OSError as exc:
                    if exc.errno in _RETRY:
                        continue
                    break
                if not chunk:
                    self._stop.wait(0.02)
                    continue
                with self._lock:
                    self._rx_chunks.append(chunk)
                    self._rx_buf.extend(chunk)
                if self.loopback:
                    _write_all(fd, chunk, self._stop)
        except OSError:
            pass
        finally:
            close_here = False
            with self._lock:
                if self._fd == fd:
                    self._fd = None
                    close_here = True
            if close_here:
                with contextlib.suppress(OSError):
                    os.close(fd)

    def _serve_mavlink(self, fd: int, mavlink: Any) -> None:
        mav = mavlink.MAVLink(
            None,
            srcSystem=self.instance + 1,
            srcComponent=mavlink.MAV_COMP_ID_ONBOARD_COMPUTER,
        )
        mav.robust_parsing = True
        next_hb = 0.0
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now >= next_hb:
                    hb_bytes = mav.heartbeat_encode(
                        mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                        mavlink.MAV_AUTOPILOT_INVALID,
                        0,
                        0,
                        mavlink.MAV_STATE_ACTIVE,
                    ).pack(mav)
                    mav.seq = (mav.seq + 1) & 0xFF
                    _write_all(fd, hb_bytes, self._stop)
                    next_hb = now + HEARTBEAT_PERIOD
                try:
                    ready = select.select([fd], [], [], 0.05)[0]
                except (OSError, ValueError):
                    break
                if not ready:
                    continue
                try:
                    chunk = os.read(fd, 65536)
                except OSError as exc:
                    if exc.errno in _RETRY:
                        continue
                    break
                if not chunk:
                    self._stop.wait(0.02)
                    continue
                with self._lock:
                    self._rx_chunks.append(chunk)
                    self._rx_buf.extend(chunk)
                try:
                    msgs = mav.parse_buffer(chunk) or []
                except mavlink.MAVError:
                    msgs = []
                for msg in msgs:
                    kind = msg.get_type()
                    if kind == "BAD_DATA":
                        continue
                    self.received[kind] += 1
                    self.last[kind] = msg
        except OSError:
            pass
        finally:
            close_here = False
            with self._lock:
                if self._fd == fd:
                    self._fd = None
                    close_here = True
            if close_here:
                with contextlib.suppress(OSError):
                    os.close(fd)


__all__ = ["HEARTBEAT_PERIOD", "QemuArm64Fake"]
