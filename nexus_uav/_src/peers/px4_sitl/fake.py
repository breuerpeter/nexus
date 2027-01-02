"""The fake PX4 Software In The Loop (SITL) peer: a stand-in that speaks the Hardware In The Loop (HIL) link and
starts no process.

It dials the run's HIL port as PX4 does and answers each ``HIL_SENSOR`` with one fixed
``HIL_ACTUATOR_CONTROLS`` of an armed PX4, over the same MAVLink lockstep. So the controller and the loop run
exactly as they do against PX4, and a test proves their side of the link, its encoding, its stage
order and its error paths, with no PX4 tree, no image and no container. On each serial link the run
hands it, it opens its end and answers a ``HEARTBEAT`` with its own, as PX4's MAVLink instance on
that device does. It proves nothing about PX4 itself, and it answers no other link: a run against it
has no offboard link, and its port map lists none.

A test passes ``Px4Fake()`` directly via ``Sim(..., preset="sitl", peers=[Px4Fake()])`` or
``Sim(..., components=[Px4MavlinkController()], peers=[Px4Fake()])`` with no registry overrides.
"""

from __future__ import annotations

import collections
import os
import select
import socket
import threading
import tty
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from nexus_uav._src.core.errors import MissingExtraError

# Set the MAVLink dialect before importing mavutil, as the controller does.
os.environ.setdefault("MAVLINK20", "1")
os.environ.setdefault("MAVLINK_DIALECT", "common")

try:
    from pymavlink import mavutil
except ImportError as exc:
    raise MissingExtraError("MAVLink support requires the px4 extra; install nexus-uav[px4]") from exc

from nexus_uav._src.core.ports import PortMap
from nexus_uav._src.peers import check_peer_attrs
from nexus_uav._src.peers.instance import COUNT as _INSTANCE_COUNT

from . import HIL_PORT, bind_serial_slots, checkout, has_declared_battery, parse_params
from .instance import hil_free, payload_free

HOVER = 0.5
# The mode of each answer: an armed PX4 in a custom mode, so the controller takes the command and not no output.
ARMED = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED | mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
"""The command on every channel: a fixed throttle, not tuned to the vehicle's weight."""


class Px4Fake:
    """A stand-in for one run's PX4 SITL container, on the peer contract.

    Args:
        instance: The run's instance: the fake dials the HIL port ``HIL_PORT + instance`` and speaks
            as system ``instance + 1``, as PX4 does.
        serial: The path of the fake's end of each serial line a peer's prim wires to the fake's, by that prim's name.
        serial_slots: Explicit slot bindings for wired serial peers, validated with the same rules as
            :class:`~nexus_uav._src.peers.px4_sitl.runner.Px4Sitl`.
        params: Boot parameters, validated with the same rules as
            :class:`~nexus_uav._src.peers.px4_sitl.runner.Px4Sitl`.
        **run: The schema's airframe and the run's other values, its pin and its folder, which the fake
            needs none of.
    """

    name = checkout.NAME
    check_pin = staticmethod(checkout.check)
    clock = "stepped"
    static_ports = True
    vehicle_metadata_kwargs: ClassVar[Mapping[str, str]] = {"px4_airframe": "airframe", "px4_params": "params"}
    preset_forbidden_kwargs: ClassVar[frozenset[str]] = frozenset({"backend", "ptrace", "serial", "clean"})
    allowed_attrs: ClassVar[frozenset[str]] = frozenset({"airframe", "params", "serial_slots", "backend", "ptrace"})

    @staticmethod
    def instance_free(instance: int) -> bool:
        """Whether ``instance`` is free for the fake: no process holds its HIL or onboard payload port."""
        return hil_free(instance) and payload_free(instance)

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the fake PX4 peer from its :class:`~nexus_uav.BuildContext` and attributes."""
        check_peer_attrs(cls, attrs)
        has_bat = ctx.has_battery if getattr(ctx, "has_battery", None) is not None else has_declared_battery(ctx.stage)
        extra: dict[str, object] = {
            "pin": ctx.pin,
            "instance": ctx.run_instance,
            "log_dir": ctx.run_dir,
            "cache_dir": ctx.cache_dir,
            "clean": ctx.clean,
            "has_battery": has_bat,
        }
        if ctx.serial:
            extra["serial"] = dict(ctx.serial)
        merged = {**attrs, **extra}
        return cls(**merged)

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> Px4Fake:
        """Bind a Python-constructed :class:`Px4Fake` to the run's instance, serial links, and vehicle metadata."""
        bound_instance = ctx.run_instance
        if (
            isinstance(bound_instance, bool)
            or not isinstance(bound_instance, int)
            or not 0 <= bound_instance < _INSTANCE_COUNT
        ):
            raise ValueError(
                f"px4_sitl instance must be an integer in 0..{_INSTANCE_COUNT - 1}, got {bound_instance!r}"
            )
        self.instance = bound_instance
        self.has_battery = (
            ctx.has_battery if getattr(ctx, "has_battery", None) is not None else has_declared_battery(ctx.stage)
        )
        raw_params = self._init_params or tuple(ctx.vehicle_metadata.get("px4_params") or ())
        self.params = parse_params(raw_params)
        raw_serial = dict(ctx.serial) if ctx.serial else dict(self._init_serial)
        self.serial_slots = bind_serial_slots(raw_serial, self._init_serial_slots)
        self.serial = {binding.name: binding.path for binding in self.serial_slots.values()}
        return self

    def __init__(
        self,
        *,
        instance: int | None = None,
        serial: Mapping[str, str] = (),
        serial_slots: Sequence[str] = (),
        params: Sequence[str] = (),
        has_battery: bool = False,
        **run: Any,
    ) -> None:
        if instance is not None and (
            isinstance(instance, bool) or not isinstance(instance, int) or not 0 <= instance < _INSTANCE_COUNT
        ):
            raise ValueError(f"px4_sitl instance must be an integer in 0..{_INSTANCE_COUNT - 1}, got {instance!r}")
        if not isinstance(has_battery, bool):
            raise ValueError(f"has_battery must be a bool, got {has_battery!r}")
        self._explicit_instance: int | None = instance
        self.instance = 0 if instance is None else instance
        self._init_serial = dict(serial)
        self._init_serial_slots = tuple(serial_slots)
        self._init_params = tuple(params)
        self.serial_slots = bind_serial_slots(serial, serial_slots)
        self.serial = {binding.name: binding.path for binding in self.serial_slots.values()}
        self.params = parse_params(params)
        self.has_battery = has_battery
        self.received: collections.Counter[str] = collections.Counter()
        """How many of each MAVLink message the fake received, by type."""
        self.last: dict[str, object] = {}
        """The last MAVLink message of each type the fake received, by type."""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._serial_threads: list[threading.Thread] = []

    def ports(self) -> PortMap:
        """No offboard link: the fake answers the HIL link alone, so a lookup of the offboard link says why."""
        return PortMap(missing={"offboard": "this run flies the fake PX4, which answers only the HIL link"})

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive fake PX4 settings for ``TestedConfig`` receipts."""
        out: dict[str, Any] = {
            "params": dict(self.params),
            "has_battery": self.has_battery,
        }
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        if self.serial_slots:
            out["serial_slots"] = {
                str(slot): {"name": b.name, "forward": bool(b.forward)} for slot, b in self.serial_slots.items()
            }
        return out

    def reserved_ports(self) -> dict[str, dict[str, object]]:
        """Return the internal HIL Transmission Control Protocol (TCP) port reserved for this instance."""
        return {"hil": {"protocol": "tcp", "host": "127.0.0.1", "port": HIL_PORT + self.instance}}

    def start(self) -> None:
        """Start dialing the HIL port in the background, and open each serial link; the fake answers once the run
        listens.
        """
        self._stop.clear()
        fds: list[tuple[str, int]] = []
        try:
            for name, path in self.serial.items():
                fd = os.open(path, os.O_RDWR | os.O_NOCTTY)
                tty.setraw(fd)
                fds.append((name, fd))
        except BaseException:
            for _, fd in fds:
                os.close(fd)
            raise
        self._thread = threading.Thread(target=self._serve, name=f"px4-fake-{self.instance}", daemon=True)
        self._thread.start()
        self._serial_threads = [
            threading.Thread(
                target=self._serve_serial, args=(fd,), name=f"px4-fake-{self.instance}-{name}", daemon=True
            )
            for name, fd in fds
        ]
        for thread in self._serial_threads:
            thread.start()

    def alive(self) -> bool:
        """Whether the fake still serves the link."""
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        """Hang up the link and end the fake. Idempotent."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        for thread in self._serial_threads:
            thread.join(timeout=5.0)
        self._serial_threads = []

    def _dial(self) -> socket.socket | None:
        """A socket connected to the run's HIL port, dialing again until the run listens or the fake stops."""
        while not self._stop.is_set():
            try:
                return socket.create_connection(("127.0.0.1", HIL_PORT + self.instance), timeout=1.0)
            except OSError:
                self._stop.wait(0.05)
        return None

    def _serve(self) -> None:
        sock = self._dial()
        if sock is None:
            return
        mav = mavutil.mavlink.MAVLink(sock.makefile("wb", buffering=0), srcSystem=self.instance + 1, srcComponent=1)
        try:
            while not self._stop.is_set():
                if not select.select([sock], [], [], 0.1)[0]:
                    continue
                data = sock.recv(65536)
                if not data:
                    return  # the run closed the link
                for msg in mav.parse_buffer(data) or []:
                    kind = msg.get_type()
                    self.received[kind] += 1
                    self.last[kind] = msg
                    if kind == "HIL_SENSOR":
                        mav.hil_actuator_controls_send(msg.time_usec, [HOVER] * 16, ARMED, 0)
        except OSError:
            pass
        finally:
            sock.close()

    def _serve_serial(self, fd: int) -> None:
        mav = mavutil.mavlink.MAVLink(
            os.fdopen(fd, "wb", buffering=0, closefd=False), srcSystem=self.instance + 1, srcComponent=1
        )
        try:
            while not self._stop.is_set():
                if not select.select([fd], [], [], 0.1)[0]:
                    continue
                for msg in mav.parse_buffer(os.read(fd, 65536)) or []:
                    kind = msg.get_type()
                    self.received[kind] += 1
                    self.last[kind] = msg
                    if kind == "HEARTBEAT":
                        mav.heartbeat_send(
                            mavutil.mavlink.MAV_TYPE_QUADROTOR,
                            mavutil.mavlink.MAV_AUTOPILOT_PX4,
                            0,
                            0,
                            mavutil.mavlink.MAV_STATE_STANDBY,
                        )
        except OSError:
            pass
        finally:
            os.close(fd)
