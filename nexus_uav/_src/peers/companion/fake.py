"""In-process fake for the companion peer: speaks the peer contract with no external binaries or processes.

A test passes :class:`CompanionFake` directly via ``Sim(..., peers=[CompanionFake(...)])`` to verify
vehicle wiring, serial links, and camera frame delivery at any real-time factor without starting ``mavp2p``,
``mediamtx``, or ``ffmpeg``.
"""

from __future__ import annotations

import collections
import dataclasses
import os
import select
import threading
import time
import tty
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np

from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.core.ports import PortMap
from nexus_uav._src.peers import check_peer_attrs
from nexus_uav._src.peers.instance import check_instance

if TYPE_CHECKING:
    from nexus_uav._src.peers.pins import PeerPin


def _snapshot(value: Any) -> Any:
    """Copy mutable pixel buffers so producer reuse never mutates recorded frames."""
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    pixels = getattr(value, "pixels", None)
    if isinstance(pixels, np.ndarray) and dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(value, pixels=np.array(pixels, copy=True))
    return value


class CompanionFake:
    """In-process stand-in for :class:`~nexus_uav._src.peers.companion.runner.Companion` on the peer contract.

    Accepts ``serial={"autopilot": ...}`` and ``inputs={"camera": ...}``, records delivered values in
    :attr:`received` and :attr:`last`, and starts no external processes. Set ``heartbeat=True`` to exchange MAVLink
    heartbeats over the wired autopilot serial line while running.

    Args:
        instance: Run instance index handed by the builder.
        serial: Mapping from serial line name to host terminal path; uses ``"autopilot"`` when ``heartbeat=True``.
        inputs: Mapping from input signal name to ordered writer instance names.
        pin: Resolved peer pin, recorded without validating external host binaries.
        device: Runtime compute device chosen for the run.
        heartbeat: When true, start an in-process thread sending MAVLink Ground Control Station (GCS) heartbeats
            over ``serial["autopilot"]`` and counting incoming autopilot heartbeats in :attr:`heartbeats`.
        **run: Extra schema attributes or run context values ignored by the fake.
    """

    name = "companion"
    clock = "on_request"
    static_ports = True
    allowed_attrs: ClassVar[frozenset[str]] = frozenset(
        {"codec", "advertise_host", "overlay_clock", "max_captures", "heartbeat", "cameras", "autopilot", "label"}
    )

    @staticmethod
    def check_pin(pin: PeerPin) -> PeerPin:
        """Accept any resolved peer pin without checking external binaries."""
        return pin

    @classmethod
    def default_serial_links(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, str]:
        """Return requested serial links for a preset or command-line fake companion peer."""
        target = dict(attrs or {}).get("autopilot", "px4_sitl")
        return {"autopilot": str(target)} if target else {}

    @classmethod
    def default_sensor_inputs(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, tuple[str, ...]]:
        """Return requested camera sensor targets for a preset or command-line fake companion peer."""
        raw = dict(attrs or {}).get("cameras", ())
        if isinstance(raw, str):
            raw = (raw,)
        cams = tuple(str(c) for c in (raw or ()))
        return {"camera": cams} if cams else {}

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> CompanionFake:
        """Construct the fake companion peer from its :class:`~nexus_uav.BuildContext` and run attributes."""
        check_peer_attrs(cls, attrs)
        merged: dict[str, Any] = {
            **attrs,
            "pin": ctx.pin,
            "instance": ctx.run_instance,
            "log_dir": ctx.run_dir,
            "serial": dict(ctx.serial),
            "inputs": ctx.input_names,
            "device": getattr(ctx, "device", None),
        }
        return cls(**merged)

    def peer_serial_links(self) -> dict[str, str]:
        """Return the autopilot serial link requested by this fake companion peer."""
        return {"autopilot": self.autopilot} if self.autopilot else {}

    def peer_sensor_inputs(self) -> dict[str, tuple[str, ...]]:
        """Return requested camera sensor targets for this fake companion peer."""
        return {"camera": self.cameras} if self.cameras else {}

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> CompanionFake:
        """Bind a Python-constructed :class:`CompanionFake` to the run's instance, serial links, and sensor inputs."""
        bound = check_instance(ctx.run_instance, owner="companion")
        assert bound is not None
        self.instance = bound
        self.pin = ctx.pin if ctx.pin is not None else self._init_pin
        self.device = self._init_device if self._init_device is not None else getattr(ctx, "device", None)
        self.serial = dict(ctx.serial) if ctx.serial else dict(self._init_serial)
        self.serial_end = self.serial.get("autopilot")
        self.inputs = dict(ctx.input_names) if ctx.input_names else dict(self._init_inputs)
        return self

    @classmethod
    def configured(cls, **overrides: Any) -> type[CompanionFake]:
        """Return a subclass applying ``overrides`` to every constructed fake for registry mapping."""

        def _init(self: CompanionFake, **run: Any) -> None:
            cls.__init__(self, **{**run, **overrides})

        return cast(type[CompanionFake], type(f"Configured{cls.__name__}", (cls,), {"__init__": _init}))

    def __init__(
        self,
        *,
        instance: int | None = None,
        serial: Mapping[str, str] | None = None,
        inputs: Mapping[str, tuple[str, ...]] | None = None,
        cameras: Sequence[str] | str = (),
        autopilot: str | None = None,
        label: str | None = None,
        pin: PeerPin | None = None,
        device: str | None = None,
        overlay_clock: bool = False,
        heartbeat: bool = False,
        **run: Any,
    ) -> None:
        self._explicit_instance = check_instance(instance, owner="companion")
        resolved_instance = 0 if self._explicit_instance is None else self._explicit_instance
        if not isinstance(overlay_clock, bool):
            raise ValueError(f"overlay_clock must be a bool, got {overlay_clock!r}")
        if not isinstance(heartbeat, bool):
            raise ValueError(f"heartbeat must be a bool, got {heartbeat!r}")
        self.cameras: tuple[str, ...] = (cameras,) if isinstance(cameras, str) else tuple(str(c) for c in cameras)
        self.autopilot: str | None = None if autopilot is None else str(autopilot).strip() or None
        self.label: str | None = None if label is None else (str(label).strip() or None)
        self._init_pin = pin
        self._init_device = device
        self._init_serial = dict(serial or ())
        self._init_inputs = dict(inputs or ())
        self.instance = resolved_instance
        self.pin = pin
        self.device = device
        self._overlay_clock = overlay_clock
        self.serial: dict[str, str] = dict(serial or ())
        self.serial_end: str | None = self.serial.get("autopilot")
        self.inputs: dict[str, tuple[str, ...]] = dict(inputs or ())
        self.received: collections.Counter[tuple[str, str]] = collections.Counter()
        """Count of values delivered to :meth:`take`, keyed by ``(signal, writer)``."""
        self.last: dict[tuple[str, str], Any] = {}
        """Most recent value delivered to :meth:`take`, keyed by ``(signal, writer)``."""
        self.heartbeats = 0
        """Autopilot heartbeats received over the serial line when ``heartbeat=True``."""
        self._heartbeat = heartbeat
        self._up = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def ports(self) -> PortMap:
        """Return no live GCS, Real Time Streaming Protocol (RTSP), or Hypertext Transfer Protocol (HTTP) servers."""
        reason = "this run flies CompanionFake, which starts no MAVLink router, RTSP server, or HTTP server"
        return PortMap(missing={"gcs": reason, "rtsp": reason, "http": reason})

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive fake companion settings for ``TestedConfig`` receipts."""
        out: dict[str, Any] = {
            "cameras": list(self.cameras),
            "overlay_clock": self._overlay_clock,
            "heartbeat": self._heartbeat,
        }
        if self.autopilot is not None:
            out["autopilot"] = self.autopilot
        if self.label is not None:
            out["label"] = self.label
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        return out

    def start(self) -> None:
        """Mark the fake running and optionally start the serial MAVLink heartbeat responder. Idempotent."""
        if self._up:
            return
        self._stop.clear()
        if self._heartbeat and self.serial_end:
            try:
                from pymavlink.dialects.v20 import common as mavlink
            except ImportError as exc:
                raise MissingExtraError(
                    "CompanionFake(heartbeat=True) requires the companion extra; install nexus-uav[companion]"
                ) from exc
            fd = os.open(self.serial_end, os.O_RDWR | os.O_NOCTTY)
            try:
                if os.isatty(fd):
                    tty.setraw(fd)
            except BaseException:
                os.close(fd)
                raise
            self._thread = threading.Thread(
                target=self._serve_serial,
                args=(fd, mavlink),
                name=f"companion-fake-{self.instance}",
                daemon=True,
            )
            self._thread.start()
        self._up = True

    def stop(self) -> None:
        """Stop any serial heartbeat thread and mark the fake stopped. Idempotent."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._up = False

    def alive(self) -> bool:
        """Return whether the fake is running and any serial responder thread stays alive."""
        return self._up and (self._thread is None or self._thread.is_alive())

    def take(self, signal: str, writer: str, value: Any) -> None:
        """Record a snapshot of one delivered input sample without starting an encoder."""
        key = (signal, writer)
        self.received[key] += 1
        self.last[key] = _snapshot(value)

    def _serve_serial(self, fd: int, mavlink: Any) -> None:
        try:
            out = os.fdopen(fd, "wb", buffering=0, closefd=False)
            mav = mavlink.MAVLink(out, srcSystem=255, srcComponent=mavlink.MAV_COMP_ID_MISSIONPLANNER)
            mav.robust_parsing = True
            next_beat = 0.0
            while not self._stop.is_set():
                now = time.monotonic()
                if now >= next_beat:
                    mav.heartbeat_send(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                    next_beat = now + 0.2
                if not select.select([fd], [], [], 0.05)[0]:
                    continue
                for msg in mav.parse_buffer(os.read(fd, 65536)) or []:
                    if (
                        msg.get_type() == "HEARTBEAT"
                        and msg.get_srcComponent() == mavlink.MAV_COMP_ID_AUTOPILOT1
                        and msg.autopilot != mavlink.MAV_AUTOPILOT_INVALID
                        and msg.type != mavlink.MAV_TYPE_GCS
                    ):
                        self.heartbeats += 1
        except OSError:
            pass
        finally:
            os.close(fd)


__all__ = ["CompanionFake"]
