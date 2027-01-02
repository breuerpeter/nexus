"""The PX4 Software In The Loop (SITL) peer, on the peer contract of :mod:`nexus_uav._src.peers`.

The run hands the peer its instance, ``px4 -i``, and PX4 numbers every link from it with its own
compiled base ports, which :mod:`nexus_uav._src.peers.px4_sitl` mirrors. This module passes PX4
``PX4_UXRCE_DDS_PORT`` for the Micro XRCE-DDS bridge and no MAVLink port. The peer selects between
two backends through ``NEXUS_PX4_BACKEND``, ``auto``, ``docker``, or ``native``: the Docker
container backend, default on Linux, runs on host networking with a per-run container name so one
run's stop never touches another's; the native host backend in :mod:`.native`, default on macOS,
runs PX4 directly on the host through :class:`~nexus_uav._src.peers.process.ProcessPeer` without a
container runtime. On both backends, ports are the host's ports, and two runs on one machine take
two instances.

On the container backend, the image is the px4-sitl build toolchain, built on this machine from
``image/`` beside this module, package data, and tagged with a hash of that folder, building into
``tree/build/px4_sitl_default``. On the native backend, the peer configures and builds out-of-tree
under ``<cache_root>/px4_sitl/native_build/`` with ``cmake`` and stages a per-run startup overlay
under the peer's folder, leaving the tree and any container build untouched. The PX4 tree comes from
:mod:`.checkout`: the pinned commit fetched into a cache folder, or a checkout the pin names.
``start`` builds the tree incrementally before it launches, since a launch must reach the sim inside
its 30 s preroll window and a cold build never does. PX4 works in a store outside the tree, one per
airframe and instance, and boots with the parameters and the mission an earlier run there stored, as
a real vehicle does across a reboot. A run that starts clean empties the store first.

This module is the one definition of the PX4 SITL peer. It used to be one of three: a compose
service and a CI shell script held their own copies, which drifted, see GH #86. So a change to the
mounts, overlays, the user or the environment belongs here and nowhere else.

PX4 keeps its own record of the flight, the ULog it writes into the peer's folder. The peer's
``record`` adds it to the run's recording after the stop, through ``ulog_rrd``, under
``px4_sitl/logs``: the vehicle PX4 estimated, in 3D beside the sim's, its text log and every topic
as a series. PX4's clock is the sim's, the Hardware In The Loop (HIL) stamps, so the rows sit on the
run's timeline unchanged.

No flight logic lives here: the flight is always a script against ``nexus_uav.px4.OffboardClient``; see
:mod:`nexus_uav.examples.controllers.px4.flight`.
"""

from __future__ import annotations

import math
import numbers
import os
import re
import shlex
import shutil
import stat
import subprocess
import threading
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, ClassVar

from nexus_uav._src.core import logger
from nexus_uav._src.core.cache_root import cache_root
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.peers import LABEL, check_peer_attrs, containers, pins
from nexus_uav._src.peers.containers import ContainerPeer, ensure_image, run_container
from nexus_uav._src.peers.instance import COUNT as _INSTANCE_COUNT
from nexus_uav._src.peers.pins import PeerPin
from nexus_uav._src.peers.xrce_agent import AGENT_PORT

from . import HIL_PORT, bind_serial_slots, checkout, has_declared_battery, native, parse_params, replay
from .instance import hil_free, offboard_free, payload_free
from .native import BACKEND_ENV, BACKENDS, resolve_backend

IMAGE = "nexus-px4-sitl"
NAME = checkout.NAME  # the peer's kind: its label, its container's name and its folder in the run's folder
CCACHE_ENV = "NEXUS_PX4_CCACHE"
PTRACE_ENV = "NEXUS_PX4_PTRACE"
_CCACHE_MOUNT = "/ccache"
_CCACHE_DISABLED = frozenset({"0", "false", "no", "off"})
_PTRACE_ENABLED = frozenset({"1", "true", "yes"})
_APPLET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_EXEC_DOCKER_GRACE_S = 2.0
_CCACHE_BUILD_ERROR = re.compile(
    r"ccache:[^\n]*(?:/ccache[^\n]*(?:permission denied|read-only file system|operation not permitted)"
    r"|(?:permission denied|read-only file system|operation not permitted)[^\n]*/ccache)",
    re.IGNORECASE,
)
_ISOLATED_BUILD_LOCK = threading.Lock()
_ISOLATED_BUILD_TREES: dict[Path, int] = {}
_INSTANCE = "nexus.px4.instance"  # the label that carries the container's PX4 instance
_OWNER = "nexus.owner"  # the label that carries the process that started the container
IMAGE_DIR = Path(__file__).with_name("image")
_GCS_START = re.compile(r'^\s*mavlink\s+start\b.*\s-u\s+"?\$\{?udp_gcs_port_local\}?"?(?:\s|$)', re.DOTALL)
_GCS_STREAM = re.compile(r'^\s*mavlink\s+stream\b.*\s-u\s+"?\$\{?udp_gcs_port_local\}?"?(?:\s|$)', re.DOTALL)
_GCS_PORT_REF = re.compile(r"\$\{?udp_gcs_port_local\}?(?![A-Za-z0-9_])")
_BAT_SIM_START = re.compile(r"^\s*battery_simulator\s+start(?:\s.*)?$", re.DOTALL)
_BAT_SIM_REF = re.compile(r"\bbattery_simulator\b")
_SHELL_COMPOUND = re.compile(r"[;&|`()<>#]")
# Seconds PX4 gets to stop on its own: the logger closes the ULog on the way out, and a forced removal
# would cut the file where the last write landed.
STOP_GRACE_S = 10.0
# PX4's world, north-east-down, in the sim's, north-west-up: a half turn about north, as a quaternion
# (x, y, z, w). The sim's geodetic kernel in sensors.py maps world +x to north and +y to west. One
# transform at the peer's root, which the viewer applies to every row below.
ULOG_TO_WORLD = (1.0, 0.0, 0.0, 0.0)
COMPARISON_PREFIX = f"{NAME}/comparison"
ESTIMATE_POSITION_ENTITY = f"{COMPARISON_PREFIX}/estimate_position"
SETPOINT_POSITION_ENTITY = f"{COMPARISON_PREFIX}/setpoint_position"
FLIGHT_MODE_ENTITY = f"{COMPARISON_PREFIX}/flight_mode"


def _check_exec_timeout(timeout: float) -> float:
    """Check ``exec_command`` wall-clock ``timeout`` as a finite positive float."""
    if isinstance(timeout, bool) or not isinstance(timeout, numbers.Real) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")
    return float(timeout)


def _parse_px4_command(command: str | Sequence[str]) -> tuple[str, list[str]]:
    """Parse and normalize a PX4 daemon command into ``('px4-<applet>', args)``."""
    if isinstance(command, str):
        tokens = shlex.split(command)
    elif isinstance(command, bytes) or not isinstance(command, Sequence):
        raise TypeError(f"PX4 command must be a string or sequence of strings, got {type(command).__name__}")
    else:
        tokens = list(command)
        if not all(isinstance(part, str) for part in tokens):
            raise TypeError("PX4 command sequence elements must all be strings")
    if not tokens:
        raise ValueError("PX4 command must not be empty")
    raw = tokens[0]
    applet = raw[4:] if raw.startswith("px4-") else raw
    if not _APPLET_NAME.fullmatch(applet):
        raise ValueError(f"invalid PX4 applet {raw!r}; expected a plain applet name")
    return f"px4-{applet}", tokens[1:]


def _container_kwargs(tree: Path) -> dict:
    """The shared run kwargs for a PX4 SITL container over ``tree``: image, user, mounts, workdir.
    Callers add naming and the command on top.

    The user is the checkout's owner, not this process: a process running as root, building as
    uid 0, would leave the checkout's ``build/`` tree root-owned and break the next build as its
    owner. For a process the owner runs, that's the same value ``os.getuid()`` would give.
    """
    st = tree.stat() if tree.exists() else None
    uid, gid = (st.st_uid, st.st_gid) if st is not None else (os.getuid(), os.getgid())
    return {
        "image": ensure_image(IMAGE_DIR, IMAGE),
        "user": f"{uid}:{gid}",
        "environment": {"HOME": "/tmp"},
        "working_dir": str(tree),
        "volumes": {str(tree): {"bind": str(tree), "mode": "rw"}},
    }


def _dir_writable_by(path: Path, uid: int, gid: int) -> bool:
    """Return whether container ``uid:gid`` has write and search permissions on directory ``path``."""
    try:
        st = path.stat()
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    mode = stat.S_IMODE(st.st_mode)
    if st.st_uid == uid:
        allowed = bool(mode & stat.S_IWUSR) and bool(mode & stat.S_IXUSR)
    elif st.st_gid == gid:
        allowed = bool(mode & stat.S_IWGRP) and bool(mode & stat.S_IXGRP)
    else:
        allowed = bool(mode & stat.S_IWOTH) and bool(mode & stat.S_IXOTH)
    return allowed and (os.access(path, os.W_OK | os.X_OK) if (uid, gid) == (os.getuid(), os.getgid()) else True)


def _docker_ccache_dir(uid: int, gid: int) -> Path | None:
    """Resolve and check the persistent host ``ccache`` folder for container builds as ``uid:gid``."""
    if (os.environ.get(CCACHE_ENV) or "").strip().lower() in _CCACHE_DISABLED:
        logger.debug(f"skipping persistent Docker ccache ({CCACHE_ENV}={os.environ.get(CCACHE_ENV)!r})")
        return None
    ccache_dir = cache_root() / NAME / "ccache"
    try:
        if ccache_dir.is_symlink():
            logger.warning(f"skipping persistent Docker ccache at {ccache_dir}: path is a symlink")
            return None
        if uid == os.getuid():
            ccache_dir.mkdir(parents=True, exist_ok=True)
        elif not ccache_dir.exists():
            logger.warning(
                f"skipping persistent Docker ccache at {ccache_dir}: build runs as user {uid}, not {os.getuid()}"
            )
            return None
        if ccache_dir.is_symlink() or not _dir_writable_by(ccache_dir, uid, gid):
            logger.warning(f"skipping persistent Docker ccache at {ccache_dir}: not writable by container user {uid}")
            return None
    except OSError as exc:
        logger.warning(f"skipping persistent Docker ccache at {ccache_dir}: {exc}")
        return None
    return ccache_dir


@contextmanager
def isolate_build_cache(tree: Path) -> Generator[None]:
    """Keep Docker builds for ``tree`` isolated from the shared host ``ccache`` inside this scope."""
    key = tree.resolve()
    with _ISOLATED_BUILD_LOCK:
        _ISOLATED_BUILD_TREES[key] = _ISOLATED_BUILD_TREES.get(key, 0) + 1
    try:
        yield
    finally:
        with _ISOLATED_BUILD_LOCK:
            remaining = _ISOLATED_BUILD_TREES.get(key, 0) - 1
            if remaining > 0:
                _ISOLATED_BUILD_TREES[key] = remaining
            else:
                _ISOLATED_BUILD_TREES.pop(key, None)


def _build_cache_isolated(tree: Path) -> bool:
    """Return whether ``tree`` stays out of the shared host ``ccache``."""
    key = tree.resolve()
    with _ISOLATED_BUILD_LOCK:
        return key in _ISOLATED_BUILD_TREES


def _is_ccache_error(exc: BaseException, ccache_dir: Path) -> bool:
    """Return whether ``exc`` is a Docker bind rejection or ``ccache`` permission failure for ``/ccache``."""
    try:
        from docker.errors import APIError, ContainerError
    except ImportError:
        return False
    if isinstance(exc, APIError):
        return str(ccache_dir) in str(exc) or _CCACHE_MOUNT in str(exc)
    if isinstance(exc, ContainerError):
        raw = exc.stderr
        text = raw.decode(errors="replace") if isinstance(raw, bytes) else (raw or str(exc))
        return bool(_CCACHE_BUILD_ERROR.search(text))
    return False


def build(tree: Path, *, backend: str | None = None, ccache: bool = True) -> None:
    """Build PX4 SITL over ``tree`` for ``backend`` (container or native host), with no launch.

    Incremental on both backends, so a second call fits the sim's preroll window while a cold build takes minutes.
    Container builds mount a persistent host ``ccache`` folder under ``<cache_root>/px4_sitl/ccache`` when
    ``ccache`` is true unless turned off with ``NEXUS_PX4_CCACHE=0`` or unwritable by the container user.

    Raises:
        ValueError: ``backend`` (or :data:`BACKEND_ENV`) isn't a supported backend.
        RuntimeError: There is no PX4 tree at ``tree``, the native build failed, or the docker daemon is unreachable.
        docker.errors.ContainerError: The container build itself failed.
    """
    if resolve_backend(backend) == "native":
        native.build_native(tree)
        return
    if not (tree / "Makefile").is_file():
        # Without this, docker creates the empty mount and `make` reports "No rule to make target
        # 'px4_sitl'" as the error, which reads as a broken image rather than a missing checkout.
        raise RuntimeError(f"no PX4 tree at {tree}: point the PX4 pin at a checkout, or at a commit to fetch")
    logger.info(f"building PX4 SITL in {tree} (incremental; a cold build takes minutes) …")
    # `--rm` on a FOREGROUND run is the client removing the container after it exits, which is what
    # `remove` is. The daemon-side `auto_remove` races the client here: the container disappears
    # before the client can read its logs, and every build, passing or failing, dies on a 404 instead.
    base_kwargs = _container_kwargs(tree)
    uid_str, gid_str = base_kwargs["user"].split(":", 1)
    use_ccache = ccache and not _build_cache_isolated(tree)
    ccache_dir = _docker_ccache_dir(int(uid_str), int(gid_str)) if use_ccache else None
    if ccache_dir is not None:
        build_kwargs = {
            **base_kwargs,
            "environment": {**base_kwargs["environment"], "CCACHE_DIR": _CCACHE_MOUNT},
            "volumes": {**base_kwargs["volumes"], str(ccache_dir): {"bind": _CCACHE_MOUNT, "mode": "rw"}},
        }
        try:
            out = run_container(command=["make", "px4_sitl"], detach=False, remove=True, **build_kwargs)
        except Exception as exc:
            if not _is_ccache_error(exc, ccache_dir):
                raise
            logger.warning(f"retrying PX4 build without persistent Docker ccache at {ccache_dir}: {exc}")
            out = run_container(command=["make", "px4_sitl"], detach=False, remove=True, **base_kwargs)
    else:
        out = run_container(command=["make", "px4_sitl"], detach=False, remove=True, **base_kwargs)
    if out:  # the build log, as `subprocess.run` used to stream it; a failure raises with both stdout and stderr
        print(out.decode(errors="replace"), flush=True)


def _is_untrusted_pin(pin: PeerPin | None) -> bool:
    """Return whether ``pin`` comes from a flight log or untrusted project source and stays off shared ``ccache``."""
    if pin is None:
        return False
    return replay.is_log_pin(pin) or (pin.from_project and not pins.project_pins_trusted())


def prepare(pin: PeerPin | None = None, *, backend: str | None = None) -> Path:
    """Resolve the PX4 tree and build it, the way a run's first use does, and return the tree.

    For a caller that wants the cold work done outside a run's own budget: the CI harness before a
    timed example, or a machine's first setup. ``None`` takes the pin with no project catalog.
    """
    if pin is not None:
        replay.check_backend_for_pin(pin, backend=backend)
    tree = checkout.tree(pin)
    if tree is None:
        raise RuntimeError("PX4 pin resolved to no checkout directory")
    build(tree, backend=backend, ccache=not _is_untrusted_pin(pin))
    return tree


def _px4_instance_free(instance: int, *, backend: str | None = None) -> bool:
    """Return whether ``instance`` is free for PX4 on ``backend``."""
    resolved = resolve_backend(backend)
    if not hil_free(instance) or not offboard_free(instance) or not payload_free(instance):
        return False
    if not native.native_lock_free(instance):
        return False
    if resolved == "native":
        return True
    held = containers.client().containers.list(
        all=True, filters={"label": [f"{LABEL}={NAME}", f"{_INSTANCE}={instance}"]}
    )
    return not any((owner := int(c.labels.get(_OWNER) or 0)) and _alive(owner) for c in held)


class _InstanceFreeDescriptor:
    """Descriptor exposing ``instance_free`` on both :class:`Px4Sitl` and its instances."""

    def __get__(self, obj: Px4Sitl | None, owner: type[Px4Sitl] | None = None):
        default_backend = None if obj is None else obj.backend

        def instance_free(instance: int, *, backend: str | None = None) -> bool:
            return _px4_instance_free(instance, backend=default_backend if backend is None else backend)

        return instance_free


class Px4Sitl(ContainerPeer):
    """One PX4 SITL autopilot for one run, running in a container or natively on the host.

    Args:
        airframe: The airframe's make target without PX4's ``none_`` prefix, such as ``astro_max``;
            defaults to the vehicle catalog's ``px4_airframe`` metadata when omitted.
        pin: The peer's pin, checked by :meth:`check_pin`; the start resolves the PX4 tree from it
            through :func:`checkout.tree`.
        instance: The run's instance, which numbers PX4's ports and its system id.
        log_dir: The run's folder: the peer's files live under ``px4_sitl/`` there, PX4's console as
            ``console.log``, the ``px4_log`` artifact, and its ULog as ``<date>/<time>.ulg``, the ``ulog`` artifact.
        serial: The path of PX4's end of each serial line a peer's prim wires to PX4's, by that prim's name. On the
            container backend, PX4 bind-mounts each line at ``/dev/serial/<name>``; on the native host backend,
            ``<airframe>.post`` opens each host pseudo-terminal path directly. Each line starts a MAVLink instance at
            3 Mbaud with MAVLink's file transfer, the link stock SITL doesn't start. Each instance reads its mode and
            data rate from PX4's own parameters for its slot: ``MAV_0_MODE`` and ``MAV_0_RATE`` for slot 0,
            ``MAV_1_MODE`` and ``MAV_1_RATE`` for slot 1, and ``MAV_2_MODE`` and ``MAV_2_RATE`` for slot 2. A single
            wired line binds to slot 1 by default; two or three wired lines require ``serial_slots``. On a clean store,
            PX4's airframe defaults apply per slot; a persisted store keeps prior parameter writes unless ``clean`` is
            true. Each instance forwards (``-f``) by default, as PX4's network links do, so a ground station on the
            line gets the messages of each device behind PX4, such as a gimbal, once it has sent PX4 a message of its
            own; suffixing a ``serial_slots`` entry with ``:noforward`` omits ``-f`` on that slot so traffic on it
            isn't forwarded onto other links. With a line, the run overlays a filtered ``px4-rc.mavlink`` that omits
            PX4's stock User Datagram Protocol (UDP) ground-station link to port 14550, so PX4 never opens it. The
            offboard link stays active, and ``OffboardClient`` on it still sends ``MAV_TYPE_GCS`` heartbeats at 1 Hz.
        serial_slots: Explicit slot bindings for wired serial peers, each ``name=slot`` or ``name=slot:noforward``
            with slot ``0``, ``1``, or ``2``. Required when two or three serial lines wire to PX4 so enabling or
            disabling peers keeps each peer on its assigned ``MAV_0``, ``MAV_1``, or ``MAV_2`` slot. The peer skips
            entries for inactive or unwired peers.
        params: Optional PX4 parameters set at boot, each formatted as ``name=value``.
        has_battery: Whether the vehicle declares an active ``NexusBatteryAPI`` pack. When true and ``params``
            doesn't override ``SIM_BAT_DRAIN``, the run overlays a filtered ``rcS`` that omits
            ``battery_simulator start`` for this run alone without persisting any parameter change to the store.
        clean: Whether the run starts clean: the start empties the store of the airframe and the instance, so PX4
            boots with no parameter and no mission an earlier run stored.
        backend: Execution backend selector (``"auto"``, ``"docker"``, or ``"native"``), or ``None`` to read
            :data:`BACKEND_ENV` and fall back to ``"auto"`` (``"native"`` on macOS, ``"docker"`` elsewhere).
        **run: The run's other values, which the peer needs none of.

    Raises:
        ValueError: The vehicle authors no airframe, one that holds a path, invalid ``params``, ``serial_slots``, or
            ``backend``, two or more serial lines without ``serial_slots``, or more than three serial lines; raised as
            the build makes the peer, before any peer starts.
    """

    name = NAME
    check_pin = staticmethod(checkout.check)
    clock = "stepped"
    static_ports = True
    stop_grace = STOP_GRACE_S
    recording_file_only = True
    vehicle_metadata_kwargs: ClassVar[Mapping[str, str]] = {"px4_airframe": "airframe", "px4_params": "params"}
    preset_forbidden_kwargs: ClassVar[frozenset[str]] = frozenset({"backend", "ptrace", "serial", "clean"})
    allowed_attrs: ClassVar[frozenset[str]] = frozenset({"airframe", "params", "serial_slots", "backend", "ptrace"})

    @classmethod
    def check_launch_trust(cls, pin: PeerPin | None, attrs: Mapping[str, Any] | None = None) -> None:
        """Refuse unapproved log-selected or project-selected native PX4 builds before any peer starts."""
        if pin is None:
            return
        backend = (attrs or {}).get("backend")
        try:
            replay.check_backend_for_pin(pin, backend=backend)
        except ValueError as exc:
            raise RunError(str(exc)) from exc

    @classmethod
    def instance_free_for(cls, attrs: Mapping[str, Any]):
        """Return an instance-availability check honoring ``attrs['backend']`` so native presets avoid Docker."""
        resolved = resolve_backend(attrs.get("backend"))
        return lambda instance: _px4_instance_free(instance, backend=resolved)

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the PX4 SITL peer from its :class:`~nexus_uav.BuildContext` and run attributes."""
        check_peer_attrs(cls, attrs)
        has_bat = ctx.has_battery if getattr(ctx, "has_battery", None) is not None else has_declared_battery(ctx.stage)
        return super().from_usd(ctx, {**attrs, "has_battery": has_bat})

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def bind_run(self, ctx: Any) -> Px4Sitl:
        """Bind a Python-constructed :class:`Px4Sitl` to the run's pin, instance, log dir, serial links, and metadata."""
        init_state = (
            self._init_airframe,
            self._init_pin,
            self._init_serial,
            self._init_serial_slots,
            self._init_clean,
            self._init_params,
            self._init_backend,
            self._init_ptrace,
            self._explicit_instance,
        )
        airframe = self._init_airframe or str(ctx.vehicle_metadata.get("px4_airframe") or "")
        params = self._init_params or tuple(ctx.vehicle_metadata.get("px4_params") or ())
        pin = ctx.pin if ctx.pin is not None else self._init_pin
        if pin is None:
            raise ValueError("px4_sitl peer has no resolved pin")
        clean = self._init_clean if self._init_clean is not None else bool(ctx.clean)
        serial = dict(ctx.serial) if ctx.serial else dict(self._init_serial)
        has_bat = ctx.has_battery if getattr(ctx, "has_battery", None) is not None else has_declared_battery(ctx.stage)
        self.__init__(
            airframe=airframe,
            pin=pin,
            instance=int(ctx.run_instance),
            log_dir=ctx.run_dir,
            serial=serial,
            serial_slots=self._init_serial_slots,
            clean=clean,
            params=params,
            has_battery=has_bat,
            backend=self._init_backend,
            ptrace=self._init_ptrace,
        )
        (
            self._init_airframe,
            self._init_pin,
            self._init_serial,
            self._init_serial_slots,
            self._init_clean,
            self._init_params,
            self._init_backend,
            self._init_ptrace,
            self._explicit_instance,
        ) = init_state
        return self

    def __init__(
        self,
        *,
        airframe: str = "",
        pin: PeerPin | None = None,
        instance: int | None = None,
        log_dir: Path | None = None,
        serial: Mapping[str, str] = (),
        serial_slots: Sequence[str] = (),
        clean: bool | None = None,
        params: Sequence[str] = (),
        has_battery: bool = False,
        backend: str | None = None,
        ptrace: bool | None = None,
        **run: Any,
    ) -> None:
        if instance is not None and (
            isinstance(instance, bool) or not isinstance(instance, int) or not 0 <= instance < _INSTANCE_COUNT
        ):
            raise ValueError(f"px4_sitl instance must be an integer in 0..{_INSTANCE_COUNT - 1}, got {instance!r}")
        self._explicit_instance: int | None = instance
        resolved_instance = 0 if instance is None else instance
        if not isinstance(airframe, str):
            raise ValueError(f"px4_sitl airframe must be a string, got {airframe!r}")
        if clean is not None and not isinstance(clean, bool):
            raise ValueError(f"clean must be a bool or None, got {clean!r}")
        if not isinstance(has_battery, bool):
            raise ValueError(f"has_battery must be a bool, got {has_battery!r}")
        self._init_airframe = airframe
        self._init_pin = pin
        self._init_params = (
            tuple(params) if not isinstance(params, (str, bytes, Mapping)) and isinstance(params, Sequence) else ()
        )
        self._init_serial_slots = (
            tuple(serial_slots)
            if not isinstance(serial_slots, (str, bytes, Mapping)) and isinstance(serial_slots, Sequence)
            else ()
        )
        self._init_serial = dict(serial)
        self._init_clean = clean
        self._init_backend = backend
        self._init_ptrace = ptrace
        self._raw_backend = backend
        if ptrace is not None and not isinstance(ptrace, bool):
            raise ValueError(f"ptrace must be a bool or None, got {ptrace!r}")
        backend_mode = native.backend_mode(backend)
        resolved_backend = resolve_backend(backend_mode)
        if airframe and ("/" in airframe or airframe in (".", "..")):
            raise ValueError(
                f"px4_sitl airframe {airframe!r} is not a valid airframe name; name the PX4 SITL airframe to boot, "
                "such as astro_max"
            )
        parsed_params = parse_params(params)
        bound_slots = bind_serial_slots(serial, serial_slots)
        if log_dir is not None:
            if not airframe:
                raise ValueError(
                    "px4_sitl has no airframe; set px4_airframe in catalog metadata or pass airframe=... to Px4Sitl"
                )
            super().__init__(instance=resolved_instance, log_dir=log_dir)
        else:
            self.instance = resolved_instance
            self.dir = None
            self.log_path = None
            self._container = None
            self._log_file = None
        self.pin = pin
        self._backend_mode = backend_mode
        self.backend = resolved_backend
        self._ptrace = ptrace
        self.tree: Path | None = None  # resolved at start, which can fetch it
        self.airframe = airframe
        self.serial_slots = bound_slots
        self.serial = {binding.name: binding.path for binding in self.serial_slots.values()}
        self.clean = clean if clean is not None else False
        self.params = parsed_params
        self.has_battery = has_battery
        self._process: native.NativePx4Process | None = None
        self._native_build_dir: Path | None = None
        self._native_work_dir: Path | None = None

    @property
    def ptrace(self) -> bool | None:
        """Whether the container launches with ptrace enabled for gdb debugging."""
        return self._ptrace

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive PX4 launch settings for ``TestedConfig`` receipts."""
        out: dict[str, Any] = {
            "airframe": self.airframe,
            "params": dict(self.params),
            "clean": self.clean,
            "backend": self.backend,
            "has_battery": self.has_battery,
        }
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        if self._ptrace is not None:
            out["ptrace"] = self._ptrace
        if self.serial_slots:
            out["serial_slots"] = {
                str(slot): {"name": b.name, "forward": bool(b.forward)} for slot, b in self.serial_slots.items()
            }
        return out

    def reserved_ports(self) -> dict[str, dict[str, object]]:
        """Return the internal HIL Transmission Control Protocol (TCP) port reserved for this instance."""
        return {"hil": {"protocol": "tcp", "host": "127.0.0.1", "port": HIL_PORT + self.instance}}

    def start(self) -> None:
        """Fetch the PX4 tree, build if needed for the active backend, and launch PX4 in the background.

        Raises:
            RuntimeError: A live process holds this instance, or there is no PX4 tree, or the build failed,
                or the docker daemon is unreachable, or this process can't make PX4's user the owner of a serial end.
            RunError: The native PX4 subprocess exited before startup completed.
            docker.errors.ContainerError: The container PX4 build failed.
        """
        if self.backend == "native":
            self._start_native()
            return
        self._clear_leftovers()
        self.tree = checkout.tree(self.pin)
        if self.tree is None:
            raise RuntimeError("PX4 pin resolved to no checkout directory")
        build(self.tree, backend="docker", ccache=not _is_untrusted_pin(self.pin))
        logger.info(
            f"launching PX4 SITL {self.container} (none_{self.airframe}, instance {self.instance}) -> {self.log_path}"
        )
        super().start()

    def _stage_native(self, build_dir: Path) -> tuple[Path, Path, dict[str, str]]:
        """Stage the native store, log symlink, per-run startup overlay, and launch environment for ``build_dir``."""
        store_root = cache_root() / NAME
        work = native.prepare_work_dir(
            store_root / "store" / self.airframe / str(self.instance),
            log_dir=self.dir,
            storage_root=_storage_root_from_build(build_dir),
            clean=self.clean,
            store_root=store_root,
        )
        source_etc = build_dir / "etc"
        overlays: dict[Path, str] = {}
        use_param_env = False
        if self.params:
            if (source_etc / "init.d-posix" / "px4-rc.params").exists():
                overlays[Path("init.d-posix/px4-rc.params")] = "#!/bin/sh\n" + "".join(
                    f"param set {k} {v}\n" for k, v in self.params.items()
                )
            else:
                use_param_env = True
        if self.has_battery and "SIM_BAT_DRAIN" not in self.params:
            overlays[Path("init.d-posix/rcS")] = _strip_battery_simulator(source_etc / "init.d-posix" / "rcS")
        if self.serial_slots:
            overlays[Path("init.d-posix/px4-rc.mavlink")] = _strip_gcs_mavlink(
                source_etc / "init.d-posix" / "px4-rc.mavlink"
            )
            post_name = f"{_airframe_file_in(build_dir, self.airframe).name}.post"
            overlays[Path("init.d-posix/airframes") / post_name] = "".join(
                _serial_mavlink_command(binding.path, slot, forward=binding.forward)
                for slot, binding in self.serial_slots.items()
            )
        staged_etc = native.stage_etc(source_etc, self.dir / "etc", overlays)
        env = native.build_native_env(
            airframe=self.airframe, instance=self.instance, params=self.params, use_param_env=use_param_env
        )
        return work, staged_etc, env

    def _ensure_native_lock_free(self) -> None:
        if not native.native_lock_free(self.instance):
            lock_path = native.native_lock_dir() / f"px4_lock-{self.instance}"
            raise RuntimeError(
                f"PX4 instance {self.instance} is unavailable on the host "
                f"(lock held or unreadable at {lock_path}): stop any orphaned `px4` process or clear a stale "
                f"lock at {lock_path}, or start this run again so it claims the next free instance"
            )

    def _start_native(self) -> None:
        if self._process is not None and self._process.alive():
            raise RuntimeError(f"{NAME} is already running")
        replay.check_backend_for_pin(self.pin, backend=self._backend_mode)
        self._ensure_native_lock_free()
        tree = checkout.tree(self.pin)
        if tree is None:
            raise RuntimeError("PX4 pin resolved to no checkout directory")
        self.tree = tree
        build_dir = native.build_native(tree)
        binary = native.px4_binary(build_dir)
        lock_ctx = (
            native.native_build_lock(build_dir, exclusive=False)
            if (tree / "CMakeLists.txt").is_file()
            else nullcontext()
        )
        with lock_ctx:
            self._ensure_native_lock_free()
            work, staged_etc, env = self._stage_native(build_dir)
            cmd = [
                str(binary.resolve()),
                "-i",
                str(self.instance),
                "-d",
                "-w",
                str(work.resolve()),
                str(staged_etc.resolve()),
            ]
            grace = STOP_GRACE_S if self.stop_grace is None else float(self.stop_grace)
            self._process = native.NativePx4Process(
                instance=self.instance,
                log_dir=self.dir.parent,
                cmd=cmd,
                cwd=work.resolve(),
                env=env,
                stop_grace=grace,
            )
            logger.info(
                f"launching native PX4 SITL (none_{self.airframe}, instance {self.instance}) -> {self.log_path}"
            )
            try:
                self._process.start()
            except RunError as exc:
                if errs := self.errors():
                    raise RunError(f"{exc}{''.join(f'\n{NAME}: {line}' for line in errs)}") from exc
                raise
            self._native_build_dir, self._native_work_dir = build_dir.resolve(), work.resolve()

    def stop(self) -> None:
        """Stop the PX4 container or native host subprocess after ``stop_grace``. Idempotent."""
        if self.backend == "native":
            if self._process is not None:
                self._process.stop()
            self._native_build_dir = self._native_work_dir = None
            return
        super().stop()

    def exec_command(self, command: str | Sequence[str], *, timeout: float = 10.0) -> str:
        """Run one PX4 client applet against this running ``px4 -d`` daemon and return its output."""
        seconds, (binary_name, args) = _check_exec_timeout(timeout), _parse_px4_command(command)
        display = " ".join([binary_name, *args])
        if self.backend == "native":
            if not self.alive() or self._native_build_dir is None or self._native_work_dir is None:
                raise RuntimeError("PX4 SITL peer is not running")
            argv = [str(self._native_build_dir / "bin" / binary_name), "--instance", str(self.instance), *args]
            try:
                proc = subprocess.run(
                    argv,
                    cwd=self._native_work_dir,
                    stdin=subprocess.DEVNULL,
                    timeout=seconds,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(f"PX4 command {display!r} timed out after {seconds:g}s") from exc
            except FileNotFoundError as exc:
                raise RuntimeError(f"PX4 applet {binary_name!r} not found in {self._native_build_dir / 'bin'}") from exc
            exit_code, text = proc.returncode, proc.stdout
            detail = "\n".join(p for s in (proc.stdout, proc.stderr) if (p := s.strip()))
        else:
            if not self.alive() or self._container is None or self.tree is None:
                raise RuntimeError("PX4 SITL peer is not running")
            build_dir = self.tree / "build/px4_sitl_default"
            argv = [str(build_dir / "bin" / binary_name), "--instance", str(self.instance), *args]
            workdir = str(build_dir / "rootfs" / str(self.instance))
            try:
                exit_code, raw_stdout, raw_stderr = containers.exec_container(
                    self._container, argv, workdir=workdir, timeout=seconds, grace=_EXEC_DOCKER_GRACE_S
                )
            except TimeoutError as exc:
                raise TimeoutError(f"PX4 command {display!r} timed out after {seconds:g}s") from exc
            except Exception as exc:
                raise RuntimeError(f"PX4 command {display!r} failed: {exc}") from exc
            text = raw_stdout.decode(errors="replace")
            err_text = raw_stderr.decode(errors="replace")
            detail = "\n".join(p for s in (text, err_text) if (p := s.strip()))
        if exit_code != 0:
            raise RuntimeError(
                f"PX4 command {display!r} failed (exit code {exit_code}){f': {detail}' if detail else ''}"
            )
        return text

    def alive(self) -> bool:
        """Return whether the PX4 container or native host subprocess is still running, without blocking."""
        if self.backend == "native":
            return self._process is not None and self._process.alive()
        return super().alive()

    def confirm_alive(self, timeout: float | None = None) -> bool:
        """Confirm PX4 liveness before declaring a run cleanly complete."""
        return self.alive() if self.backend == "native" else super().confirm_alive(timeout=timeout)

    def run_options(self) -> dict:
        """PX4's binary on its instance over the built tree, on host networking, with the store of its airframe and
        instance and the peer's folder mounted over PX4's own.
        """
        kwargs = _container_kwargs(self.tree)
        # PX4's own `make px4_sitl none_<airframe>` runs the binary with the airframe in its
        # environment; the instance is what that target can't take, so the peer runs the binary
        # itself the way PX4's multi-instance script does. `-d` runs with no pxh shell: at the end of
        # an unattended stdin that shell spin-loops printing its prompt and starves PX4.
        kwargs["environment"]["PX4_SIM_MODEL"] = f"none_{self.airframe}"
        # PX4's bridge client dials the agent's port of this run's instance, where a declared agent listens.
        kwargs["environment"]["PX4_UXRCE_DDS_PORT"] = str(AGENT_PORT + self.instance)
        # PX4 names the topic prefix of an instance other than 0 itself, `px4_<instance>` on one commit and
        # `uav_<instance>` on another. The peer names it, so a writer on the bridge finds the topics by one name.
        if self.instance:
            kwargs["environment"]["PX4_UXRCE_DDS_NS"] = f"px4_{self.instance}"
        # PX4 works in its instance's folder of the tree, where it stores the parameters and the mission a run
        # sets and loads them at its next boot. The store of the airframe and the instance mounts there instead,
        # which this run holds with the instance, so the tree keeps nothing of this run's. PX4 wipes its stored
        # parameters at a boot on another airframe, so each airframe keeps a store of its own. A clean start
        # empties the store, so a run killed before its stop leaves a clean run nothing either.
        store_root = cache_root() / NAME
        work = store_root / "store" / self.airframe / str(self.instance)
        storage_root = _storage_root(self.tree)
        self._ensure_native_lock_free()
        native.validate_work_dir(work, store_root=store_root)
        native.resolve_log_path(work, storage_root)
        if self.clean:
            try:
                shutil.rmtree(work)
            except FileNotFoundError:
                pass
        work.mkdir(parents=True, exist_ok=True)
        # PX4 links the store to the tree at each boot, but keeps a link at ./test_data that points into a tree
        # since removed and then fails to make its own. It makes both again, so the start removes every link.
        for entry in work.iterdir():
            if entry.is_symlink():
                entry.unlink()
        if not self.clean:
            native.migrate_store_layout(work, storage_root)
        instance_dir = self.tree / "build" / "px4_sitl_default" / "rootfs" / str(self.instance)
        instance_dir.mkdir(parents=True, exist_ok=True)
        kwargs["volumes"][str(work)] = {"bind": str(instance_dir), "mode": "rw"}
        # PX4 writes its ULog to the log folder of its storage root there, as <date>/<time>.ulg. The peer's
        # folder mounts there in turn, so it holds this run's ULog alone, beside the console. This process makes
        # each mount point, so docker makes none as root.
        log_dir = native.resolve_log_path(work, storage_root)
        log_rel = log_dir.relative_to(work.resolve())
        log_dir.parent.mkdir(parents=True, exist_ok=True)
        if log_dir.is_symlink():
            log_dir.unlink()
        log_dir.mkdir(parents=True, exist_ok=True)
        kwargs["volumes"][str(self.dir)] = {"bind": str(instance_dir / log_rel), "mode": "rw"}
        if self.params:
            # PX4's own boot hook sets each parameter before any module starts. A tree whose startup folder
            # holds `px4-rc.params` sources that file, so a file of this run's mounts over it. Any other tree
            # reads each `PX4_PARAM_<name>` of its environment.
            hook = self.tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "px4-rc.params"
            if hook.exists():
                boot = work / "px4-rc.params"
                boot.write_text("#!/bin/sh\n" + "".join(f"param set {k} {v}\n" for k, v in self.params.items()))
                kwargs["volumes"][str(boot)] = {"bind": str(hook), "mode": "ro"}
            else:
                kwargs["environment"].update({f"PX4_PARAM_{k}": v for k, v in self.params.items()})
        filtered_rcs = work / "rcS"
        if self.has_battery and "SIM_BAT_DRAIN" not in self.params:
            # Suppress PX4's synthetic battery_simulator for this run alone by bind-mounting a filtered rcS over the
            # tree's copy, leaving the persisted parameter store untouched for later battery-less runs.
            rc_s = self.tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "rcS"
            filtered_rcs.write_text(_strip_battery_simulator(rc_s))
            kwargs["volumes"][str(filtered_rcs)] = {"bind": str(rc_s), "mode": "ro"}
        else:
            filtered_rcs.unlink(missing_ok=True)
        if self.serial:
            # Suppress PX4's stock UDP ground-station link before it ever starts by bind-mounting a run-owned copy of
            # `px4-rc.mavlink` over the tree's copy with the `$udp_gcs_port_local` link and its streams removed,
            # leaving the offboard, payload, gimbal and `sihsim` links untouched.
            mavlink_rc = self.tree / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "px4-rc.mavlink"
            filtered = work / "px4-rc.mavlink"
            filtered.write_text(_strip_gcs_mavlink(mavlink_rc))
            kwargs["volumes"][str(filtered)] = {"bind": str(mavlink_rc), "mode": "ro"}
            # Each serial link's device, and PX4's own hook for commands after its airframe and its network links,
            # `<airframe>.post` beside the airframe file: a file of this run's, mounted over the tree's copy inside
            # the container, so the host tree keeps nothing of this run's. A bind mount of the device keeps the
            # kernel's lookup of the pseudo-terminal, which a device node made inside the container would lose.
            post = work / "serial.post"
            post.write_text(
                "".join(
                    _serial_mavlink_command(f"/dev/serial/{binding.name}", slot, forward=binding.forward)
                    for slot, binding in self.serial_slots.items()
                )
            )
            # The tree has no `.post` of its own, so this process makes the mount point, and docker makes none as
            # root. The start leaves one already there alone: touching a file another user owns fails.
            hook = Path(f"{_airframe_file(self.tree, self.airframe)}.post")
            if not hook.exists():
                hook.parent.mkdir(parents=True, exist_ok=True)
                hook.touch()
            kwargs["volumes"][str(post)] = {"bind": str(hook), "mode": "ro"}
            uid = int(kwargs["user"].split(":")[0])
            for name, path in self.serial.items():
                _give(path, uid)
                kwargs["volumes"][path] = {"bind": f"/dev/serial/{name}", "mode": "rw"}
        options = {
            "command": ["build/px4_sitl_default/bin/px4", "-i", str(self.instance), "-d"],
            "network_mode": "host",
            # No auto-remove: a PX4 that exits at once, on an airframe the tree lacks, would leave before its
            # console reached the log, and the console names why. The peer's stop removes the container.
            "labels": {_INSTANCE: str(self.instance), _OWNER: str(os.getpid())},
            **kwargs,
        }
        ptrace = (
            self._ptrace
            if self._ptrace is not None
            else (os.environ.get(PTRACE_ENV) or "").strip().lower() in _PTRACE_ENABLED
        )
        if ptrace:
            options["cap_add"] = ["SYS_PTRACE"]
            options["security_opt"] = ["seccomp=unconfined"]
        return options

    instance_free = _InstanceFreeDescriptor()

    def _clear_leftovers(self) -> None:
        """Remove a PX4 container of this instance whose process has exited, and fail while a live one
        holds the instance.

        PX4 SITL outlives a run killed without its teardown, a closed terminal or a harness's
        timeout, and keeps dialing the sim's port. Each run's container has a name of its own, so no
        later start would clear it by name. Two live PX4s on one instance would share every port, so
        a live holder fails this start instead of losing its autopilot.
        """
        # Through the module, not a name imported here, so a stand-in daemon a test patches in reaches it.
        held = containers.client().containers.list(
            all=True, filters={"label": [f"{LABEL}={NAME}", f"{_INSTANCE}={self.instance}"]}
        )
        for other in held:
            owner = int(other.labels.get(_OWNER) or 0)
            if owner and _alive(owner):
                raise RuntimeError(
                    f"PX4 instance {self.instance} is in use by process {owner}, container {other.name}: "
                    "another run took it as this one started; start this run again"
                )
            logger.info(f"removing the leftover PX4 container {other.name}: process {owner} has exited")
            try:
                other.remove(force=True)
            except Exception as exc:
                try:
                    from docker.errors import NotFound
                except ImportError:
                    NotFound = ()  # type: ignore[assignment]
                if not isinstance(exc, NotFound):
                    raise

    def errors(self) -> list[str]:
        """PX4's own error lines so far: each console line that starts with PX4's error tag, such as the
        line PX4 prints for an airframe its tree lacks, plus any container watcher errors; none before PX4 starts or
        when its console is empty.

        The console comes from the container, which stays until the peer's stop, so a PX4 that exits at once
        gives its lines whole before the log pump has written them to ``console.log``. Once the peer's stop has
        removed the container, or if the daemon is unreachable, the console is that file.
        """
        return [*super().errors(), *(line.strip() for line in self._console().splitlines() if line.startswith("ERROR"))]

    def _console(self) -> str:
        """Everything PX4 has printed: a bounded container read while the daemon is reachable, else its log file."""
        import threading

        if self._container is not None and self.lost_reason is None:
            try:
                from docker.errors import DockerException

                read_errors: tuple[type[BaseException], ...] = (DockerException, OSError)
            except ImportError:
                read_errors = (OSError,)
            container = self._container
            done = threading.Event()
            out: list[str] = []

            def fetch() -> None:
                try:
                    out.append(container.logs().decode(errors="replace"))
                except read_errors:
                    pass
                finally:
                    done.set()

            threading.Thread(target=fetch, daemon=True, name=f"nexus-logs-{self.container}").start()
            if done.wait(timeout=1.0) and out:
                return out[0]
        try:
            return self.log_path.read_text(errors="replace")
        except FileNotFoundError:
            return ""

    def artifacts(self) -> dict:
        """The PX4 console log of this run, the ``px4_log`` artifact the PX4 warnings gate reads, and
        the ULog PX4 wrote for it, the ``ulog`` artifact: the newest ``.ulg`` under the peer's folder, or
        ``None`` when PX4 wrote none.
        """
        ulogs = sorted(self.dir.glob("**/*.ulg"), key=lambda p: p.stat().st_mtime)
        return {"px4_log": str(self.log_path), "ulog": str(ulogs[-1]) if ulogs else None}

    @classmethod
    def check_recording(cls, *, log: bool, view: bool) -> None:
        """Fail before peer startup when file recording needs ``ulog-rrd`` and it isn't installed."""
        del view
        if not log:
            return
        try:
            import ulog_rrd  # noqa: F401
        except ImportError as exc:
            from nexus_uav._src.core.errors import MissingExtraError

            raise MissingExtraError("merging PX4 ULogs into Rerun recordings needs nexus-uav[rerun]") from exc

    def record(
        self,
        rrd: str,
        *,
        application_id: str,
        recording_id: str,
        timeline: str,
        origin: tuple[float, float, float] | None = None,
    ) -> None:
        """Append PX4's flight log to the run's recording, under ``px4_sitl/logs``: the vehicle PX4
        estimated, in 3D in the sim's world, its text log and every topic as a series, on the run's
        timeline. After the stop: the log is whole once PX4 has stopped.

        Args:
            rrd: The recording's file.
            application_id: The recording's ``application_id``, which the rows carry to join it.
            recording_id: The recording's id.
            timeline: The recording's timeline, which PX4's stamps sit on unchanged.
            origin: Where the vehicle started, in world metres: PX4's local frame has its origin where
                its estimator started, which is there. ``None`` puts it at the world's origin.
        """
        ulog = self.artifacts()["ulog"]
        if ulog is None:
            logger.info("PX4 left no flight log to add to the recording")
            return
        append_ulog_to_rrd(
            ulog,
            rrd,
            entity_path_prefix=f"{NAME}/logs",
            application_id=application_id,
            recording_id=recording_id,
            timeline=timeline,
            origin=origin,
        )

    def recording_scene_exclusions(self) -> tuple[str, ...]:
        """Keep non-spatial PX4 log subtrees out of the shared 3D Scene view."""
        sub = ("logs/log", "logs/timeseries/**", "logs/params/**", "logs/info/**", "logs/header/**", "comparison/**")
        return tuple(f"- /{NAME}/{p}" for p in sub)

    def recording_blueprint_tabs(self, *, base_body: str | None = None) -> tuple[dict[str, object], ...]:
        """Return the PX4 tab pairing sim truth against PX4 estimate, setpoint, mode, and ULog views."""
        try:
            import ulog_rrd

            ulog_views = list(ulog_rrd.views(f"{NAME}/logs"))
        except ImportError:
            return ()
        clean_body = base_body.strip("/") if base_body else ""
        truth = [f"+ /sim/vehicle/body/{clean_body}/position"] if clean_body else []
        pos_entities = [*truth, f"+ /{ESTIMATE_POSITION_ENTITY}", f"+ /{SETPOINT_POSITION_ENTITY}"]
        pos = {"kind": "time_series", "name": "Position (Truth vs. PX4)", "origin": "/", "contents": pos_entities}
        mode = {"kind": "time_series", "name": "Flight Mode", "origin": f"/{FLIGHT_MODE_ENTITY}", "contents": ["+ $origin"]}  # fmt: skip
        tabs: list[object] = [{"kind": "vertical", "name": "Truth vs. PX4", "row_shares": [3, 1], "contents": [pos, mode]}]  # fmt: skip
        if ulog_views:
            tabs.append({"kind": "vertical", "name": "ULog", "row_shares": [3, 1], "contents": ulog_views})
        return ({"kind": "tabs", "name": "PX4", "contents": tabs},)

    def recording_series(self, *, origin: tuple[float, float, float] | None = None) -> list[dict[str, object]]:
        """Extract world-frame estimate, setpoint, and flight mode series from the ULog."""
        if (ulog := self.artifacts()["ulog"]) is None:
            return []
        try:
            import numpy as np
            import ulog_rrd
        except ImportError:
            return []
        logs = ulog_rrd.read(ulog_rrd.convert(Path(ulog).read_bytes(), scalars=True))
        if not logs:
            return []
        topics = {(t.name, t.instance): t for t in logs[0].topics}
        out: list[dict[str, object]] = []
        if est := _ned_to_world_columns(topics.get(("vehicle_local_position", 0)), ("x", "y", "z"), origin):
            out.append({"entity": ESTIMATE_POSITION_ENTITY, "times": est[0], "values": est[1], "names": ["est_x", "est_y", "est_z"]})  # fmt: skip
        sp_cols = None
        for topic_name, keys in (("vehicle_local_position_setpoint", ("x", "y", "z")), ("trajectory_setpoint", ("position[0]", "position[1]", "position[2]"))):  # fmt: skip
            if cand := _ned_to_world_columns(topics.get((topic_name, 0)), keys, origin):
                if sp_cols is None or np.isfinite(cand[1]).any():
                    sp_cols = cand
                if np.isfinite(cand[1]).any():
                    break
        if sp_cols:
            out.append({"entity": SETPOINT_POSITION_ENTITY, "times": sp_cols[0], "values": sp_cols[1], "names": ["sp_x", "sp_y", "sp_z"]})  # fmt: skip
        if (status := topics.get(("vehicle_status", 0))) is not None and status.timestamps_us:
            if fields := [k for k in ("nav_state", "arming_state") if k in status.columns]:
                t = np.asarray(status.timestamps_us, dtype=np.float64) * 1e-6
                v = np.column_stack([np.asarray(status.columns[k], dtype=np.float64) for k in fields])
                out.append({"entity": FLIGHT_MODE_ENTITY, "times": t, "values": v, "names": fields, "interpolation": "step_after"})  # fmt: skip
        return out


def _ned_to_world_columns(
    topic: object, keys: tuple[str, str, str], origin: tuple[float, float, float] | None
) -> tuple[object, object] | None:
    """Convert three local North-East-Down (NED) ULog columns to world North-West-Up (NWU) coordinates."""
    import numpy as np

    timestamps, columns = getattr(topic, "timestamps_us", None), getattr(topic, "columns", None)
    if not timestamps or not isinstance(columns, Mapping) or not all(k in columns for k in keys):
        return None
    ox, oy, oz = (0.0, 0.0, 0.0) if origin is None else (float(origin[0]), float(origin[1]), float(origin[2]))
    x, y, z = (np.asarray(columns[k], dtype=np.float64) for k in keys)
    return np.asarray(timestamps, dtype=np.float64) * 1e-6, np.column_stack((ox + x, oy - y, oz - z))


def append_ulog_to_rrd(
    ulog: str | os.PathLike,
    rrd: str,
    *,
    entity_path_prefix: str,
    application_id: str,
    recording_id: str,
    timeline: str,
    origin: tuple[float, float, float] | None = None,
) -> None:
    """Append a PX4 ULog to an existing Rerun ``.rrd`` recording under ``entity_path_prefix``.

    Args:
        ulog: Path to the ``.ulg`` file to append.
        rrd: Target ``.rrd`` recording file.
        entity_path_prefix: Rerun entity prefix, such as ``px4_sitl/logs`` or ``real/logs``.
        application_id: The recording's ``application_id``, which rows carry to join it.
        recording_id: The recording's id.
        timeline: The recording's timeline, which the ULog stamps sit on unchanged.
        origin: Vehicle start position in world metres, or ``None`` for the world origin.

    Raises:
        MissingExtraError: The optional ``nexus-uav[rerun]`` dependency ``ulog-rrd`` isn't installed.
    """
    try:
        import ulog_rrd
    except ImportError as exc:
        from nexus_uav._src.core.errors import MissingExtraError

        raise MissingExtraError("merging PX4 ULogs into Rerun recordings needs nexus-uav[rerun]") from exc
    ulog_rrd.append(
        str(ulog),
        rrd,
        application_id=application_id,
        recording_id=recording_id,
        entity_path_prefix=entity_path_prefix,
        timeline=timeline,
        translation=origin,
        rotation=ULOG_TO_WORLD,
        scalars=True,
    )
    logger.info(f"Rerun: flight log {Path(ulog).name} added under {entity_path_prefix}")


def _serial_mavlink_command(device: str, slot: int, *, forward: bool) -> str:
    """Return one PX4 ``mavlink start`` command line for serial ``slot`` on ``device``."""
    flags = "-x -f" if forward else "-x"
    return f"mavlink start -d {shlex.quote(device)} -b 3000000 -m p:MAV_{slot}_MODE -r p:MAV_{slot}_RATE {flags}\n"


def _logical_shell_commands(text: str) -> list[str]:
    """Group backslash-continued lines into complete shell commands while preserving raw line endings."""
    commands: list[str] = []
    current: list[str] = []
    for line in text.splitlines(keepends=True):
        if not current and line.lstrip().startswith("#"):
            commands.append(line)
            continue
        current.append(line)
        if not line.rstrip("\r\n").endswith("\\"):
            commands.append("".join(current))
            current = []
    if current:
        commands.append("".join(current))
    return commands


def _strip_gcs_mavlink(source: Path) -> str:
    """Return PX4's ``px4-rc.mavlink`` with its stock UDP ground-station link and streams removed.

    Raises:
        RuntimeError: ``source`` is missing, holds no ``mavlink start`` for ``$udp_gcs_port_local``, or retains
            any unstripped or compound command referencing ``$udp_gcs_port_local``, so suppressing the stock link
            can never silently leak UDP 14550 traffic or drop unrelated commands.
    """
    if not source.is_file():
        raise RuntimeError(
            f"PX4 tree lacks {source}: cannot suppress PX4's stock UDP ground-station link for a vehicle with serial lines"
        )
    kept: list[str] = []
    stripped_start = False
    for raw_cmd in _logical_shell_commands(source.read_text()):
        if raw_cmd.lstrip().startswith("#"):
            kept.append(raw_cmd)
            continue
        joined = re.sub(r"\\\r?\n", "", raw_cmd)
        indent = raw_cmd[: len(raw_cmd) - len(raw_cmd.lstrip(" \t"))]
        if not _SHELL_COMPOUND.search(joined):
            if _GCS_START.match(joined):
                stripped_start = True
                kept.append(f"{indent}:\n")
                continue
            if _GCS_STREAM.match(joined):
                kept.append(f"{indent}:\n")
                continue
        if _GCS_PORT_REF.search(joined):
            raise RuntimeError(
                f"{source} retains unhandled `$udp_gcs_port_local` command {raw_cmd.strip()!r}: "
                "cannot guarantee PX4's stock UDP ground-station link is suppressed"
            )
        kept.append(raw_cmd)
    if not stripped_start:
        raise RuntimeError(
            f"{source} has no `mavlink start` for `$udp_gcs_port_local`: cannot suppress PX4's stock UDP ground-station link"
        )
    return "".join(kept)


def _strip_battery_simulator(source: Path) -> str:
    """Return PX4's ``rcS`` with ``battery_simulator start`` replaced by a shell no-op for a battery-equipped run.

    Raises:
        RuntimeError: ``source`` is missing, holds no ``battery_simulator start``, or retains any unhandled or
            compound command referencing ``battery_simulator``.
    """
    if not source.is_file():
        raise RuntimeError(
            f"PX4 tree lacks {source}: cannot suppress PX4's synthetic battery_simulator for a battery-equipped vehicle"
        )
    kept: list[str] = []
    stripped_start = False
    for raw_cmd in _logical_shell_commands(source.read_text()):
        if raw_cmd.lstrip().startswith("#"):
            kept.append(raw_cmd)
            continue
        joined = re.sub(r"\\\r?\n", "", raw_cmd)
        indent = raw_cmd[: len(raw_cmd) - len(raw_cmd.lstrip(" \t"))]
        if not _SHELL_COMPOUND.search(joined) and _BAT_SIM_START.match(joined):
            stripped_start = True
            kept.append(f"{indent}:\n")
            continue
        if _BAT_SIM_REF.search(joined):
            raise RuntimeError(
                f"{source} retains unhandled `battery_simulator` command {raw_cmd.strip()!r}: "
                "cannot guarantee PX4's synthetic battery_simulator is suppressed"
            )
        kept.append(raw_cmd)
    if not stripped_start:
        raise RuntimeError(
            f"{source} has no `battery_simulator start`: cannot suppress PX4's synthetic battery_simulator"
        )
    return "".join(kept)


def _storage_root_from_build(build_dir: Path) -> str:
    """PX4's storage root inside its working folder from ``build_dir/boardconfig``; ``.`` when missing."""
    try:
        board = (build_dir / "boardconfig").read_text()
    except FileNotFoundError:
        return "."
    stated = re.search(r'^CONFIG_BOARD_ROOT_PATH="(.*)"$', board, re.MULTILINE)
    return stated.group(1) if stated else "."


def _storage_root(tree: Path) -> str:
    """PX4's storage root inside its working folder, where it keeps its logs and its parameters: the
    ``CONFIG_BOARD_ROOT_PATH`` the built tree's board states, ``.`` or ``./fs`` by the PX4 commit; ``.`` when the
    tree states none.
    """
    return _storage_root_from_build(tree / "build" / "px4_sitl_default")


def _airframe_file_in(build_dir: Path, airframe: str) -> Path:
    """The file in ``build_dir``'s startup folder that PX4 runs for ``airframe``."""
    airframes = build_dir / "etc" / "init.d-posix" / "airframes"
    found = sorted(airframes.glob(f"*_none_{airframe}"))
    return found[0] if found else airframes / f"0_none_{airframe}"


def _airframe_file(tree: Path, airframe: str) -> Path:
    """The file in the built tree's startup folder that PX4 runs for `airframe`, ``<id>_none_<airframe>``, and reads
    ``.post`` beside; with none built, a name PX4 never reads, so PX4's own `Unknown model` line names the fault.
    """
    return _airframe_file_in(tree / "build" / "px4_sitl_default", airframe)


def _give(path: str, uid: int) -> None:
    """Make `uid`, the user PX4 runs as, the owner of the serial end `path` when another user owns it: the run made
    the end as this process, and the container runs as the tree's owner, which differ under a root launcher.

    Raises:
        RuntimeError: This process can't change the end's owner; the message names the end and the user.
    """
    owner = os.stat(path).st_uid
    if owner == uid:
        return
    try:
        os.chown(path, uid, -1)
    except OSError as exc:
        raise RuntimeError(
            f"PX4 runs as user {uid}, the tree's owner, and its serial end {path} belongs to user {owner}, which this "
            f"process can't change: {exc.strerror}"
        ) from exc


def _alive(pid: int) -> bool:
    """Whether process ``pid`` runs on this machine; one of another user's counts."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


__all__ = [
    "BACKENDS",
    "BACKEND_ENV",
    "CCACHE_ENV",
    "COMPARISON_PREFIX",
    "ESTIMATE_POSITION_ENTITY",
    "FLIGHT_MODE_ENTITY",
    "IMAGE",
    "IMAGE_DIR",
    "PTRACE_ENV",
    "SETPOINT_POSITION_ENTITY",
    "Px4Sitl",
    "append_ulog_to_rrd",
    "build",
    "isolate_build_cache",
    "prepare",
    "resolve_backend",
]
