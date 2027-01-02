"""The one Rerun recording the whole sim logs to.

This package owns the entire Rerun stack so the rest of the framework stays
logging-agnostic:

* **the histories**: :class:`RerunRecordingSink` writes the recording from the Recorder's histories, in blocks. Each
  time the loop drains the staging buffers it hands the sink the drained rows, and the sink
  appends them as columns: every declared quantity's series, the base body's pose, the scene's
  instance poses and the flown path. The last rows go out at teardown.
* **the scene**: the sink logs each mesh once, at start, through
  :func:`~nexus_uav._src.logging.scene.extract_scene`, which reads Newton's public shape arrays into
  meshes and instanced batches. Each body's pose then rides the histories as columns, so the scene
  costs nothing per tick and a static scene costs one write.
* **events**: a `TextLog` handler attached to the ``newton`` logger, the one every
  component already uses via ``from nexus_uav._src.core import logger``, routes all log
  records into the same recording, each at ``sim/logs/<module>``. Components need no changes:
  they keep calling ``logger.info(...)``.

A row's entity path names who wrote it: the process, ``sim`` here or a peer's folder name, then the
component's role folder, then the instance. A component never spells that path: the loop
hands it a :class:`ScopedLogger`, which puts the component's path before each row's name.

The recording, app ID ``nexus`` and recording ID ``nexus``, either serves
over gRPC on :9876, where a native Rerun viewer connects with
``rerun --connect rerun+http://127.0.0.1:9876/proxy``, or goes to an
``.rrd`` file for replay/forensics. Every producer writes through this one sink,
in-process, so serve and file mode carry the same content: no second producer, no sidecar files, no
merge. Sensor frames flow through :meth:`RerunRecordingSink.log_frame`, while components that draw
custom overlays, such as a guidance's markers, use the :class:`ScopedLogger` the loop hands them.
The sink is output-only and so can't perturb determinism.
"""

from __future__ import annotations

import copy
import logging
import os
import queue
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from nexus_uav._src.core import logger
from nexus_uav._src.core.cache_root import cache_root
from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.core.labels import leaf_keys
from nexus_uav._src.core.schema import Image, PointCloud

from .scene import ShapeBatch, extract_scene

try:
    import rerun as rr
    import rerun.blueprint as rrb
    from rerun.archetypes import TextLog
except ImportError:
    rr = None  # type: ignore[assignment]
    rrb = None  # type: ignore[assignment]
    TextLog = None  # type: ignore[assignment]

_LVL2NAME = {
    logging.CRITICAL: "CRITICAL",
    logging.ERROR: "ERROR",
    logging.WARNING: "WARN",
    logging.INFO: "INFO",
    logging.DEBUG: "DEBUG",
}


def require_rerun() -> None:
    """Raise :class:`MissingExtraError` when the optional ``rerun`` extra isn't installed."""
    if rr is None or rrb is None or TextLog is None:
        raise MissingExtraError("Rerun recording requires the rerun extra; install nexus-uav[rerun]")


_require_rerun = require_rerun


APP_ID = "nexus"
RECORDING_ID = "nexus"
TIMELINE = "time"  # the one timeline, duration-typed, which every producer stamps
GRPC_PORT = 9876
SERVER_URI = f"rerun+http://127.0.0.1:{GRPC_PORT}/proxy"
# The sim's root: every row this process writes sits under it. A peer writes under the name of its
# folder in nexus_uav/_src/peers/.
ROOT = "sim"
LOG_ENTITY = f"{ROOT}/logs"  # a log record lands at <LOG_ENTITY>/<module>
RTF_ENTITY = f"{ROOT}/run/rtf"  # live real-time-factor readout: a small markdown doc, re-logged ~1 Hz
SETTINGS_ENTITY = f"{ROOT}/run/settings"  # the run's effective config: one static markdown doc
PROFILE_ENTITY = f"{ROOT}/run/profile"  # end-of-run stats: steps, Real Time Factor (RTF), the loop profiler's breakdown
# RerunRecordingSink writes each declared quantity of a history at sim/<key>/<field>, a Scalars time series, one
# block of columns at a time, so a series costs nothing per tick: a key is the plant's instance path,
# or a signal's writer path then the signal's name, so the quantities sit beside a component's own rows.
# The flown path: one segment per row of the base body's history, from the row before to it, which the
# Scene view accumulates from the start of the run to the time cursor, so the trail grows with the
# vehicle and its data grows linearly with the run.
TRAJECTORY_ENTITY = f"{ROOT}/vehicle/trajectory"
TRAIL_COLOR = (40, 160, 255)
# The base body's pose, a Transform3D every tick, as columns with each block. A camera sits at its own
# entity, under SENSORS_ENTITY, and rides this pose through one static transform that names BODY_FRAME
# as its parent: no transform row per tick, and no camera-rate world transform, which visibly lags the mesh.
BODY_ENTITY = f"{ROOT}/vehicle/body"
BODY_FRAME = f"tf#/{BODY_ENTITY}"  # Rerun's name for the transform frame of BODY_ENTITY
SENSORS_ENTITY = f"{ROOT}/vehicle/sensors"  # a sensor's rows sit at <SENSORS_ENTITY>/<name>
# Lossless steady-state on-disk budget per simulated second for RerunRecordingSink at 250 Hz with
# default 4096-row Recorder staging drains on a quadrotor carrying ~60 analytic/scalar series (zero
# dropped rows), rigid airframe shapes, spinning rotors, and trajectory; excludes one-time static
# meshes, live camera/lidar log_frame feeds, and post-close peer ULog appends. Enforced by
# regression tests in tests/logging/test_rerun_logger.py.
RECORDING_BYTES_PER_SECOND_BOUND = 480_000
# Debug coordinate-axis triads: the base body, index 0, gets a longer triad so it stands out; the other
# bodies, the actuator links, get a shorter one. Shaft radius is the rerun default, the same for every body.
DEBUG_BASE_AXIS_LENGTH = 0.3  # m: base-body triad length
DEBUG_LIMB_AXIS_LENGTH = 0.16  # m: other bodies' triad length, a bit shorter
DEBUG_LABEL_RADIUS = 0.02  # m: the body-name label marker, a dot at each body origin, same for every body


def _series_names(field: str, width: int) -> list[str]:
    """Legend names for a multi-column quantity's series, one per column: kinematic vectors get
    their conventional component names; anything else gets an index.
    """
    if field in ("position", "linear_velocity"):
        return ["x", "y", "z"]
    if field == "angular_velocity":
        return ["wx", "wy", "wz"]
    if field == "orientation":
        return ["qx", "qy", "qz", "qw"]
    return [f"{field}[{i}]" for i in range(width)]


def _default_rrd_path() -> str:
    from nexus_uav._src.core.run_folder import run_folder

    return str(run_folder() / "nexus.rrd")


def recording_path(name: str) -> str:
    """Stable path for a named recording, for examples and CI artifacts, under ``recordings/`` in the
    cache root, which keeps ``.rrd`` files out of the working tree. ``RerunRecordingSink`` creates the parent dir.
    """
    return str(cache_root() / "recordings" / f"{name}.rrd")


# The vehicle's mesh entity in the scene, named by ``extract_scene``: shape_0 is the ground plane,
# excluded; shape_1 is the base body. The 3D eye tracks it so the vehicle stays centered.
VEHICLE_SHAPE_ENTITY = f"/{ROOT}/model/shapes/shape_1"


# A history key's role segment → the debug group tab title. Any other role a future component
# records under, for example actuators/, becomes its own capitalized group tab automatically.
_GROUP_TITLES = {"body": "Physics", "joints": "Physics", "sensors": "Sensors"}


def _under_root(name: str) -> str:
    """``name`` as an entity path under the sim's root; a name already under it stays unchanged."""
    path = name.strip("/")
    return path if path == ROOT or path.startswith(f"{ROOT}/") else f"{ROOT}/{path}"


def _peer_roots() -> list[str]:
    """The root each peer writes under: the name of its folder in ``nexus_uav/_src/peers/``."""
    import pkgutil

    import nexus_uav._src.peers as peers

    return sorted(module.name for module in pkgutil.iter_modules(peers.__path__) if module.ispkg)


def _recording_tabs(recording: dict | None, cameras: dict | None) -> list:
    """The component-kind debug tab tree, group ▸ instance ▸ quantity, derived from the Recorder's
    histories' paths, ``vehicle/body/<name>``, ``vehicle/sensors/<name>``, and so on, so the tabs mirror the
    access surface: ``sim["vehicle/body/body_frd"]`` → Physics ▸ body_frd; ``sim["vehicle/sensors/imu/imu"]`` → Sensors ▸ imu.

    ``recording`` maps a history's key → ``(path, source, [field names])``, from the sink's first block:
    the writer's path, whose folder before the instance names the group, and the writing class. Each
    quantity tab is a ``TimeSeriesView`` on its ``sim/<key>/<field>`` entity. ``cameras`` maps a
    registered camera's entity → its source class: cameras are sensors whose one "quantity" is the live
    feed, since frames can't ride the device ring, they're already logged at sensor rate, so each becomes
    an instance tab under Sensors holding its 2D view.
    """
    groups: dict[str, dict[str, object]] = {}
    for key, (path, source, fields) in (recording or {}).items():
        parts = path.split("/")
        role = parts[-2] if len(parts) > 1 else parts[0]
        group = _GROUP_TITLES.get(role, role.capitalize())
        # Sensor instance tabs carry the impl class, as in imu followed by ImuSensor in parentheses:
        # provenance without a click layer; physics instances are all the one plant, so the suffix
        # would be noise there.
        if len(parts) == 1 and "/" in key:
            title = key.split("/", 1)[1]
        else:
            title = f"{parts[-1]} ({source})" if group == "Sensors" and source else parts[-1]
        inst = groups.setdefault(group, {})
        if title in inst:  # a body and a joint sharing a leaf name: disambiguate by the role segment
            title = f"{parts[-1]} ({role})"
        inst[title] = rrb.Tabs(
            *[rrb.TimeSeriesView(origin=f"{ROOT}/{key}/{f}", name=f) for f in fields],
            name=title,
        )
    for entity, source in (cameras or {}).items():
        name = entity.rsplit("/", 1)[-1]
        title = f"{name} ({source})" if source else name
        groups.setdefault("Sensors", {})[title] = rrb.Spatial2DView(origin=entity, name=title)
    order = ["Physics", "Sensors"]
    titles = [g for g in order if g in groups] + sorted(g for g in groups if g not in order)
    return [rrb.Tabs(*groups[g].values(), name=g) for g in titles]


_INTERPOLATION_MODES = {
    "linear": "Linear",
    "step_after": "StepAfter",
    "step_before": "StepBefore",
    "step_mid": "StepMid",
}


def _scope_entity(entity: str, scope: str | None) -> str:
    """Resolve ``entity`` under a component's ``sim/<path>`` scope, leaving peer-owned roots unchanged."""
    clean = entity.strip("/")
    if not scope:
        return clean
    if not clean:
        return scope
    return clean if clean == scope or clean.startswith(f"{scope}/") else f"{scope}/{clean}"


def _scope_blueprint_rule(rule: str, scope: str | None) -> str:
    """Resolve a relative ``ViewContents`` rule under ``scope``, preserving absolute and ``$origin`` rules."""
    if not scope or not isinstance(rule, str):
        return rule
    stripped = rule.strip()
    sign = ""
    if stripped.startswith(("+", "-")):
        sign, rest = stripped[0], stripped[1:].strip()
    else:
        rest = stripped
    if not rest or rest.startswith(("/", "$origin")):
        return rule
    resolved = f"/{_scope_entity(rest, scope)}"
    return f"{sign} {resolved}" if sign else resolved


def _scope_blueprint_node(node: Any, scope: str | None) -> Any:
    """Return a copy of prebuilt ``node`` with relative origins and content rules resolved under ``scope``."""
    if not scope:
        return node
    copied = copy.deepcopy(node)
    if isinstance(copied, rrb.Container):
        copied.contents = tuple(_scope_blueprint_node(child, scope) for child in copied.contents)
        return copied
    if isinstance(copied, rrb.View):
        raw_origin = getattr(copied, "origin", None)
        if raw_origin is not None:
            origin_str = str(raw_origin)
            if not origin_str.startswith(("/", "$origin")):
                copied.origin = f"/{_scope_entity(origin_str, scope)}"
        if hasattr(copied, "contents"):
            raw_contents = copied.contents
            if isinstance(raw_contents, Sequence) and not isinstance(raw_contents, str):
                copied.contents = [_scope_blueprint_rule(r, scope) for r in raw_contents]
            elif isinstance(raw_contents, str):
                copied.contents = _scope_blueprint_rule(raw_contents, scope)
    return copied


def _build_blueprint_item(item: Any, *, scope: str | None = None) -> Any:
    """Convert a prebuilt Rerun blueprint node or declarative layout mapping into a blueprint item."""
    _require_rerun()
    if isinstance(item, rrb.View | rrb.Container):
        return _scope_blueprint_node(item, scope)
    if not isinstance(item, Mapping):
        raise ValueError(f"unsupported blueprint item type {type(item).__name__}")
    kind, name = item.get("kind"), item.get("name")
    if kind in ("tabs", "vertical", "horizontal"):
        kids = [_build_blueprint_item(c, scope=scope) for c in item.get("contents", ())]
        kw = {k: item[k] for k in ("row_shares", "column_shares") if k in item}
        return {"tabs": rrb.Tabs, "vertical": rrb.Vertical, "horizontal": rrb.Horizontal}[kind](*kids, name=name, **kw)
    raw_origin = item.get("origin", "/" if scope is None else "")
    origin = (
        f"/{_scope_entity(raw_origin, scope)}"
        if scope and isinstance(raw_origin, str) and not raw_origin.startswith(("/", "$origin"))
        else raw_origin
    )
    if cls := {
        "time_series": rrb.TimeSeriesView,
        "spatial3d": rrb.Spatial3DView,
        "spatial2d": rrb.Spatial2DView,
        "text_log": rrb.TextLogView,
    }.get(str(kind)):
        raw_contents = item.get("contents", "$origin/**")
        contents = (
            [_scope_blueprint_rule(r, scope) for r in raw_contents]
            if isinstance(raw_contents, Sequence) and not isinstance(raw_contents, str)
            else _scope_blueprint_rule(raw_contents, scope)
        )
        return cls(origin=origin, contents=contents, name=name)
    if kind == "text_document":
        return rrb.TextDocumentView(origin=origin, name=name)
    raise ValueError(f"unknown blueprint item kind {kind!r}")


def _blueprint(
    exclude: list[str] | None = None,
    cameras: dict[str, str | None] | None = None,
    *,
    recording: dict | None = None,
    has_settings: bool = False,
    has_profile: bool = False,
    tracking_entity: str = VEHICLE_SHAPE_ENTITY,
    extra_tabs: Sequence[Any] = (),
    extra_scene_exclusions: Sequence[str] = (),
) -> rrb.Blueprint:
    """Two rows: [RTF-over-Scene | Logs|Settings] on top, the full-width debug tab tree below.

    The top row is two equal columns: the left stacks the one-line live RTF readout over the 3D
    scene, with [1, 8] shares, proportional, since rerun has no fixed-pixel rows, so the RTF row is
    "about one line of markdown" tall; the right holds the event log + the run-settings doc, when
    provided, as tabs. The bottom row is the component-kind debug tab tree, see :func:`_recording_tabs`,
    at full viewer width: time series are wide, so they get the whole span. Camera feeds live there from
    registration; every recorded quantity joins after the end-of-run dump. Each camera view's origin
    sits AT its pinhole entity, the camera's own: a 2D view whose root sits higher in the tree than
    a Pinhole makes rerun refuse the image with "Can't visualize 2D content with a pinhole ancestor
    that's embedded within the 2D view" as the error. Registrations arrive over the run, via
    ``log_camera`` and ``show_recording``, so the sink re-sends the blueprint then; before any, a plain
    First Person View (FPV) placeholder keeps the layout for the standalone path. The scene's 3D eye
    TRACKS the vehicle mesh, so the flight stays centered, and the flown path's entity shows every
    segment from the start of the run to the time cursor, so the trail grows with the vehicle.
    """
    _require_rerun()
    tabs = [*_recording_tabs(recording, cameras), *(_build_blueprint_item(t) for t in extra_tabs)]
    bottom = rrb.Tabs(*tabs) if tabs else rrb.Spatial2DView(origin=SENSORS_ENTITY, name="FPV")
    log_tabs: list = [
        rrb.TextLogView(
            origin="/",
            name="Logs",
            # One pane gathers the sim's log rows, any replayed real-flight rows, and each peer's.
            # The EntityPath column says who wrote a row: sim/logs/<module>, real/logs, or <peer>/logs.
            contents=[f"+ /{root}/logs/**" for root in (ROOT, "real", *_peer_roots())],
            columns=rrb.TextLogColumns(text_log_columns=["entitypath", "loglevel", "body"]),
        )
    ]
    if has_settings:
        log_tabs.append(rrb.TextDocumentView(origin=SETTINGS_ENTITY, name="Settings"))
    if has_profile:  # teardown-only: the loop profiler's stats exist once the run ended
        log_tabs.append(rrb.TextDocumentView(origin=PROFILE_ENTITY, name="Profile"))
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Vertical(
                    rrb.TextDocumentView(origin=RTF_ENTITY, name="RTF"),
                    # Static, world-attached shapes, chiefly the ground plane, are large flat
                    # sheets that occlude the vehicle; exclude them from the Scene view. Their entity
                    # names differ per runtime, by batch ordinals, so the exclusions come from the
                    # extracted static batches. The run docs and every history's series are non-spatial,
                    # so they're scoped out too, each history's subtree by its key.
                    rrb.Spatial3DView(
                        origin="/",
                        name="Scene",
                        contents=[
                            "+ $origin/**",
                            *(exclude if exclude is not None else [f"- /{ROOT}/model/shapes/shape_0"]),
                            *(f"- /{ROOT}/{key}/**" for key in (recording or {})),
                            f"- /{ROOT}/run/**",
                            *extra_scene_exclusions,
                        ],
                        eye_controls=rrb.archetypes.EyeControls3D(tracking_entity=tracking_entity),
                        overrides={
                            f"/{TRAJECTORY_ENTITY}": [
                                rrb.VisibleTimeRanges(
                                    timeline="time",
                                    start=rrb.TimeRangeBoundary.infinite(),
                                    end=rrb.TimeRangeBoundary.cursor_relative(),
                                )
                            ]
                        },
                    ),
                    row_shares=[1, 8],
                ),
                rrb.Tabs(*log_tabs),
                column_shares=[1, 1],
            ),
            bottom,
            row_shares=[1, 1],
        ),
        rrb.TimePanel(state="collapsed"),
        collapse_panels=True,
    )


def scene_only_blueprint() -> rrb.Blueprint:
    """Just the 3D scene: no event-log panel, side panels collapsed. A clean layout for
    docs/example recordings where the timeline scene is the whole story.
    """
    _require_rerun()
    return rrb.Blueprint(
        rrb.Spatial3DView(origin="/", name="Scene"),
        collapse_panels=True,
    )


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product ``a ⊗ b`` of two ``(N, 4)`` quaternion arrays in x, y, z, w order."""
    ax, ay, az, aw = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx, by, bz, bw = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=1,
    )


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Each of the ``(N, 3)`` vectors rotated by its ``(N, 4)`` quaternion, x, y, z, w order."""
    u, w = q[:, :3], q[:, 3:4]
    return v + 2.0 * w * np.cross(u, v) + 2.0 * np.cross(u, np.cross(u, v))


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([-1.0, -1.0, -1.0, 1.0], dtype=q.dtype)


def _time_column(t: np.ndarray) -> Any:
    """Build a duration-typed ``time`` column with exact rounded integer nanoseconds."""
    ns = np.rint(np.asarray(t, dtype=np.float64) * 1e9).astype(np.int64).view("timedelta64[ns]")
    return rr.TimeColumn(TIMELINE, duration=ns)


class _RerunHandler(logging.Handler):
    """Route the stdlib ``newton`` logger into the recording: each record lands at
    ``sim/logs/<module>``, the module that emitted it, and its text is the bare message.
    """

    def __init__(self, entity_path: str = LOG_ENTITY) -> None:
        super().__init__()
        self._entity_path = entity_path

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "console_only", False):
            return  # for example the profiler/RTF end-of-run reports: the Profile tab carries them in-viewer
        _require_rerun()
        level = rr.components.TextLogLevel(_LVL2NAME.get(record.levelno, record.levelname))
        rr.log(f"{self._entity_path}/{record.module}", TextLog(record.getMessage(), level=level))


def attach_log_handler() -> None:
    """Tee the ``newton`` logger into the active recording; idempotent. Call after
    the recording exists; ``RerunRecordingSink`` does this for you.
    """
    _require_rerun()
    if not any(isinstance(h, _RerunHandler) for h in logger.handlers):
        logger.addHandler(_RerunHandler(LOG_ENTITY))


class RerunRecordingSink:
    """Rerun :class:`~nexus_uav.RecordingSink` for scene geometry, histories, frames, and logs.

    Owns one Rerun recording (live gRPC on ``:9876`` or an ``.rrd`` file, never both), extracts
    visible scene meshes via :func:`~nexus_uav._src.logging.scene.extract_scene`, writes Recorder
    history blocks as columns, encodes sensor frames off-thread, and tees ``nexus_uav.logger``.

    Args:
        model: Finalized Newton ``Model`` to visualize, or ``None`` for events and series only.
        base: Index of the vehicle's base rigid body in ``model``.
        serve: ``True`` serves live on ``:9876``; ``False`` writes an ``.rrd`` file.
        record_to_rrd: Output ``.rrd`` path when ``serve=False``; defaults to cache logs folder.
        blueprint: Optional Rerun ``Blueprint`` overriding the default layout.
        debug: When ``True``, logs coordinate triads per body instead of scene meshes.
        settings: Optional run configuration mapping or markdown string for the Settings tab.
        visible_worlds: Optional world indices to extract and animate for multi-world models.
            ``None`` records environment zero for multi-world models and all worlds otherwise.
    """

    def __init__(
        self,
        model: Any = None,
        *,
        base: int = 0,
        serve: bool = True,
        record_to_rrd: str | None = None,
        blueprint: rrb.Blueprint | None = None,
        debug: bool = False,
        settings: Any = None,
        visible_worlds: Sequence[int] | None = None,
    ):
        _require_rerun()
        # Camera frames: the producing SENSOR owns the rate, by sim-time decimation; log_image just hands
        # the frame to a background encode worker: the JPEG compress, ~10-20 ms at 720p, must never run
        # on the lockstep thread, and a per-entity bounded mailbox drops stale frames per camera only.
        self._img_log_warned = False
        self._sim_time: float | None = None
        self._img_cond = threading.Condition()
        self._img_pending: dict[str, deque[tuple[np.ndarray, float | None]]] = {}
        self._img_closed = False
        self._img_worker = None
        self._serve = serve
        # serve or file, never both: a live gRPC server and a *complete* .rrd can't both come out of
        # one process. Rerun's serve and file sinks are mutually exclusive: `set_sinks` replaces
        # `serve_grpc`, and a serving endpoint isn't a `set_sinks` sink. So serve=True serves only;
        # serve=False writes the .rrd. To keep a file of a live session, save it from the connected viewer.
        self._rrd_path: str | None = None
        self._rrd_abs_path: str | None = None
        self._closed = False
        self._blueprint = blueprint  # None -> built after scene extraction, excluding static batches
        self._auto_blueprint = blueprint is None
        self._exclusions: list[str] | None = None
        self._tracking_entity = VEHICLE_SHAPE_ENTITY
        # Registered RTX cameras, entity -> impl class: instance tabs under Sensors, see _recording_tabs.
        self._cameras: dict[str, str | None] = {}
        self._frustum_logged: set[str] = set()
        self._recording: dict | None = None  # the end-of-run dump's tab tree, from show_recording
        self._layout_sources: list[Any] = []
        self._layout_scopes: dict[int, str] = {}
        self._layout_warned: set[tuple[int, str]] = set()
        self._base_body_hint: str | None = None
        self._has_settings = settings is not None
        self._has_profile = False  # set by log_profile at teardown, when the Profile tab shows up
        # Debug, axes-only, mode: log each body's coordinate-frame triad instead of its mesh. The meshes make
        # up nearly the whole of an .rrd's size, the astro-max geometry, so a debug recording is a small
        # fraction the size, for quick flight-shape inspection where the frames tell the story. This skips
        # the scene, so no geometry gets registered, and each block writes a Red Green Blue (RGB) axis
        # triad's pose per body from the histories, in _write_axes.
        self._debug = bool(debug)
        # Each body's label: its key on the Recorder, the leaf of Newton's ``body_label``, so the sink
        # finds a body's history, and a body's debug frame sits at the entity its series hang off.
        # Multi-world models record environment zero, matching Outputs' per-environment body keys.
        world_count = max(int(getattr(model, "world_count", 1)), 1) if model is not None else 1
        raw_labels = [str(k) for k in (getattr(model, "body_label", None) or [])]
        body_worlds = (
            model.body_world.numpy() if model is not None and getattr(model, "body_world", None) is not None else None
        )
        self._per_world_bodies: dict[int, list[int]] = {}
        self._body_world_slot: dict[int, tuple[int, int]] | None = None
        if world_count > 1 and raw_labels:
            if body_worlds is not None:
                for i, w in enumerate(body_worlds):
                    wi = int(w)
                    if wi >= 0:
                        self._per_world_bodies.setdefault(wi, []).append(i)
            else:
                per_env = len(raw_labels) // world_count
                for wi in range(world_count):
                    self._per_world_bodies[wi] = list(range(wi * per_env, (wi + 1) * per_env))
            env0_indices = self._per_world_bodies.get(0, [])
            self._body_labels = leaf_keys([raw_labels[i] for i in env0_indices])
            self._body_slot: dict[int, int] | None = {b: slot for slot, b in enumerate(env0_indices)}
            self._body_world_slot = {
                b: (wi, slot) for wi, indices in self._per_world_bodies.items() for slot, b in enumerate(indices)
            }
        else:
            self._body_labels = leaf_keys(raw_labels)
            self._body_slot = None
        self._visible_worlds: tuple[int, ...] | None = (
            tuple(int(w) for w in visible_worlds) if visible_worlds is not None else None
        )
        self._base = int(base)
        self._raw_base = (
            self._per_world_bodies[0][self._base]
            if self._body_slot is not None
            and 0 in self._per_world_bodies
            and 0 <= self._base < len(self._per_world_bodies[0])
            else self._base
        )
        self._body_parented = self._visible_worlds is None and 0 <= self._base < len(self._body_labels)
        self._written: dict[str, bool] = {}  # the histories whose legend went out, by key
        self._axes_static_done = False
        self._trail_static_done = False
        self._trail_end: np.ndarray | None = None  # the last position written: where the next segment starts
        self._origin: np.ndarray | None = None  # the first position written: where the vehicle started
        self._static_base_entities: set[str] = set()
        self._dynamic: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []  # batches posed per block
        self._state_dynamic: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []  # raw model-body batches
        # The blocks wait here for the writer thread, which encodes and sends them: a block's send takes
        # tens of milliseconds, a stall the lockstep thread must not take every drain.
        self._writes: queue.Queue | None = None
        self._writer = None

        # The one recording: app and recording IDs fixed, so every producer in the process shares it.
        # The one timeline is duration-typed, so it reads as 14.2 s rather than an epoch date, and every
        # producer stamps it.
        rr.init(APP_ID, recording_id=RECORDING_ID)
        if serve:
            # The in-process gRPC server alone, for a native viewer: the web viewer is too slow at
            # these data rates.
            rr.serve_grpc(grpc_port=GRPC_PORT)
        else:
            self._rrd_path = record_to_rrd or _default_rrd_path()
            self._rrd_abs_path = os.path.abspath(self._rrd_path)
            if parent := os.path.dirname(self._rrd_path):
                os.makedirs(parent, exist_ok=True)
            rr.save(self._rrd_path)
        self._stream = rr.get_global_data_recording()
        rr.set_time("time", duration=0.0)

        self._batches: list[ShapeBatch] = []
        self._raw_batches: list[ShapeBatch] = []
        if model is not None and not self._debug:
            visible = (
                tuple(int(w) for w in visible_worlds)
                if visible_worlds is not None
                else ((0,) if world_count > 1 else None)
            )
            raw_batches = extract_scene(model, visible_worlds=visible)
            if self._body_slot is not None:
                remap_to_env0 = visible_worlds is None
                allowed_parents = self._body_slot if remap_to_env0 else self._body_world_slot
                assert allowed_parents is not None
                remapped: list[ShapeBatch] = []
                raw_kept: list[ShapeBatch] = []
                for batch in raw_batches:
                    if batch.static:
                        remapped.append(batch)
                        raw_kept.append(batch)
                        continue
                    keep = [k for k, p in enumerate(batch.parents) if int(p) in allowed_parents]
                    if not keep:
                        continue
                    idx = np.asarray(keep, dtype=np.int32)
                    kept = ShapeBatch(
                        name=batch.name,
                        mesh=batch.mesh,
                        static=False,
                        parents=batch.parents[idx],
                        xforms=batch.xforms[idx],
                        scales=batch.scales[idx],
                        colors=batch.colors[idx],
                        opacities=batch.opacities[idx],
                        materials=batch.materials[idx],
                    )
                    raw_kept.append(kept)
                    remapped.append(
                        ShapeBatch(
                            name=kept.name,
                            mesh=kept.mesh,
                            static=False,
                            parents=np.asarray([self._body_slot[int(p)] for p in kept.parents], dtype=np.int32),
                            xforms=kept.xforms,
                            scales=kept.scales,
                            colors=kept.colors,
                            opacities=kept.opacities,
                            materials=kept.materials,
                        )
                        if remap_to_env0
                        else kept
                    )
                self._batches = remapped
                self._raw_batches = raw_kept
            else:
                self._batches = raw_batches
                self._raw_batches = raw_batches
            self._log_scene()  # each mesh once, and each static batch's poses once
        if settings is not None:
            self._log_settings(settings)  # one static markdown doc: the Settings tab's content
        if self._blueprint is None:
            self._exclusions = _static_exclusions(self._batches) if model is not None and not self._debug else None
            tracking_base = self._base
            if self._visible_worlds:
                first_bodies = self._per_world_bodies.get(self._visible_worlds[0], [])
                if 0 <= self._base < len(first_bodies):
                    tracking_base = first_bodies[self._base]
            self._tracking_entity = _vehicle_shape_entity(self._batches, tracking_base)
            self._blueprint = _blueprint(
                self._exclusions, has_settings=self._has_settings, tracking_entity=self._tracking_entity
            )
        rr.send_blueprint(self._blueprint, make_active=True)
        attach_log_handler()  # all later `newton` logger events land under sim/logs

        if serve:
            logger.info(f"Rerun: serving on :{GRPC_PORT}, native viewer: `rerun --connect {SERVER_URI}`")
        else:
            logger.info(f"Rerun: recording to {self._rrd_path}")

    @property
    def rrd_path(self) -> str | None:
        """The ``.rrd`` written this run; ``None`` in serve mode, since serve and a full file are
        mutually exclusive; save a live session from the viewer.
        """
        return self._rrd_path

    @property
    def application_id(self) -> str:
        """The recording's ``application_id``, which rows another process appends must carry to join it."""
        return APP_ID

    @property
    def recording_id(self) -> str:
        """The recording's id, which rows another process appends must carry to join it."""
        return RECORDING_ID

    @property
    def timeline(self) -> str:
        """The one timeline every row sits on."""
        return TIMELINE

    @property
    def origin(self) -> tuple[float, float, float] | None:
        """Where the vehicle started, in world metres: the base body's first recorded position, where
        an autopilot's own frame has its origin. ``None`` until the first block of rows went out.
        """
        return None if self._origin is None else tuple(float(v) for v in self._origin)

    def _log_scene(self) -> None:
        """Log each extracted shape batch's mesh once, static, under the sim's root, and each
        static batch's poses once. A batch whose instances carry distinct colors splits into one
        sub-entity per RGB color so Rerun preserves every color. In single-world recordings,
        base-body batches (and leaf all-base color sub-entities) attach statically to
        ``BODY_FRAME`` with one static ``InstancePoses3D``; non-base dynamic batches keep their
        local transforms and :meth:`write_block` poses them in world frame.
        """
        for batch, raw_batch in zip(self._batches, self._raw_batches, strict=True):
            base_entity = _under_root(batch.name)
            mesh = batch.mesh
            batch_all_base = (
                not batch.static
                and self._body_parented
                and len(batch.parents) > 0
                and bool(np.all(batch.parents == self._base))
            )
            for group_idx, (color_rgb, keep) in enumerate(_color_groups(batch.colors)):
                entity = base_entity if group_idx == 0 else f"{base_entity}/color_{group_idx}"
                idx = np.asarray(keep, dtype=np.int32)
                rgb = np.tile(np.asarray(color_rgb, dtype=np.uint8), (len(mesh.points), 1))
                rr.log(
                    entity,
                    rr.Mesh3D(
                        vertex_positions=mesh.points,
                        triangle_indices=mesh.indices,
                        vertex_normals=mesh.normals,
                        vertex_colors=rgb,
                    ),
                    static=True,
                )
                if batch.static:
                    rr.log(
                        entity,
                        rr.InstancePoses3D(
                            translations=batch.xforms[idx, :3],
                            quaternions=batch.xforms[idx, 3:7],
                            scales=batch.scales[idx],
                        ),
                        static=True,
                    )
                else:
                    parents = batch.parents[idx].astype(int)
                    xforms = batch.xforms[idx]
                    scales = batch.scales[idx]
                    # Group 0 is the parent entity of any /color_k sub-entities, so attach BODY_FRAME
                    # to group 0 only when the whole batch belongs to the base body; a leaf /color_k
                    # sub-entity can ride BODY_FRAME whenever its own parents are all the base body.
                    if (
                        self._body_parented
                        and len(parents) > 0
                        and bool(np.all(parents == self._base))
                        and (group_idx > 0 or batch_all_base)
                    ):
                        rr.log(entity, rr.Transform3D(parent_frame=BODY_FRAME), static=True)
                        rr.log(
                            entity,
                            rr.InstancePoses3D(
                                translations=xforms[:, :3],
                                quaternions=xforms[:, 3:7],
                                scales=scales,
                            ),
                            static=True,
                        )
                        self._static_base_entities.add(entity)
                    else:
                        rr.log(entity, rr.InstancePoses3D(scales=scales), static=True)
                    self._dynamic.append((entity, parents, xforms, scales))
                    self._state_dynamic.append(
                        (entity, raw_batch.parents[idx].astype(int), raw_batch.xforms[idx], raw_batch.scales[idx])
                    )

    def log_state(self, sim_time: float, state: Any) -> None:
        """Log dynamic scene poses for one frame directly from ``state.body_q`` at ``sim_time``.

        In single-world recordings, updates ``BODY_ENTITY`` (which drives static base-body shape
        batches) and logs world-frame ``InstancePoses3D`` for non-base dynamic batches.

        Args:
            sim_time: Frame timestamp on the ``time`` duration timeline, in seconds.
            state: Live Newton ``State`` exposing ``body_q`` as a ``(B, 7)`` transform array.
        """
        if not self._state_dynamic or getattr(state, "body_q", None) is None:
            return
        body_q = state.body_q.numpy()
        if len(body_q) == 0:
            return
        rr.set_time(TIMELINE, duration=float(sim_time))
        if self._body_parented and 0 <= self._raw_base < len(body_q):
            rr.log(
                BODY_ENTITY,
                rr.Transform3D(
                    translation=body_q[self._raw_base, :3].astype(np.float32),
                    quaternion=body_q[self._raw_base, 3:7].astype(np.float32),
                ),
            )
        for entity, parents, xforms, _scales in self._state_dynamic:
            if len(parents) == 0 or entity in self._static_base_entities:
                continue
            bp = body_q[parents, :3].astype(np.float64)
            bq = body_q[parents, 3:7].astype(np.float64)
            tr = (bp + _quat_rotate(bq, xforms[:, :3].astype(np.float64))).astype(np.float32)
            qu = _quat_mul(bq, xforms[:, 3:7].astype(np.float64)).astype(np.float32)
            rr.log(entity, rr.InstancePoses3D(translations=tr, quaternions=qu))

    # ----- RecordingSink lifecycle -----------------------------------------------------------
    def on_start(self, *, settings: Mapping[str, Any] | None = None, sensors: Sequence[Mapping[str, Any]] = ()) -> None:
        """Log static sensor mounts, camera frustums, and deferred run settings once connected."""
        if settings is not None and not self._has_settings:
            self._has_settings = True
            self._log_settings(settings)
            if self._auto_blueprint:
                self._send_blueprint()
        for sensor in sensors:
            path = _under_root(sensor["path"])
            if sensor.get("kind") == "cameras":
                if not sensor.get("defer_frustum", False):
                    self._ensure_camera_frustum(path, sensor)
            elif self._debug and "local_translation" in sensor and "local_mat3_rows" in sensor:
                try:
                    self.log_static_frame(
                        f"{path}/frame", sensor["local_translation"], sensor["local_mat3_rows"], label=sensor.get("name")
                    )  # fmt: skip
                except Exception as exc:
                    src, name = sensor.get("source", "Sensor"), sensor.get("name", path)
                    logger.warning(f"{src} {name}: static frame logging unavailable: {exc!r}")

    def _ensure_camera_frustum(
        self, entity: str, metadata: Mapping[str, Any], *, size: tuple[int, int] | None = None
    ) -> None:
        """Log a camera's static Pinhole and mount transform once; fault-isolated."""
        if entity in self._frustum_logged:
            return
        try:
            raw_w, raw_h = size if size is not None else (metadata.get("width"), metadata.get("height"))
            w = int(raw_w) if raw_w is not None else 0
            h = int(raw_h) if raw_h is not None else 0
            if w <= 0 or h <= 0:
                return
            self._frustum_logged.add(entity)
            self.log_camera(
                entity, width=w, height=h, focal_length_mm=float(metadata.get("focal_length_mm", 12.0)),
                h_aperture_mm=float(metadata.get("h_aperture_mm", 36.0)), v_aperture_mm=metadata.get("v_aperture_mm"),
                h_aperture_offset_mm=float(metadata.get("h_aperture_offset_mm", 0.0)),
                v_aperture_offset_mm=float(metadata.get("v_aperture_offset_mm", 0.0)),
                local_translation=metadata.get("local_translation"), local_quat_xyzw=metadata.get("local_quat_xyzw"),
                source=metadata.get("source"),
                register_feed=bool(metadata.get("image_feed", True)),
            )  # fmt: skip
        except Exception as exc:
            self._frustum_logged.add(entity)
            src, name = metadata.get("source", "Camera"), metadata.get("name", entity)
            logger.warning(f"{src} {name}: pinhole logging unavailable: {exc!r}")

    def log_frame(self, path: str, frame: Image | PointCloud, *, metadata: Mapping[str, Any] | None = None) -> None:
        """Record one camera :class:`~nexus_uav.Image` or lidar :class:`~nexus_uav.PointCloud`."""
        entity = _under_root(path)
        if isinstance(frame, Image):
            if metadata is not None:
                sensor_entity = _under_root(metadata["path"]) if "path" in metadata else entity.rsplit("/", 1)[0]
                self._ensure_camera_frustum(
                    sensor_entity, metadata, size=(frame.pixels.shape[1], frame.pixels.shape[0])
                )
            self.log_image(entity, frame.pixels, sim_time=frame.time)
        elif isinstance(frame, PointCloud):
            pts = frame.points[:: len(frame.points) // 20000 + 1] if len(frame.points) > 20000 else frame.points
            prev_time = self._sim_time
            self.log_points(entity, np.asarray(pts, dtype=np.float32), radii=0.02, sim_time=frame.time)
            if prev_time is not None:
                self.set_time(prev_time)

    def on_stop(self, *, stats: Mapping[str, Any] | None = None, sim_time: float | None = None) -> None:
        """Record final stats and profile documents, then flush and close the recording."""
        if stats and stats.get("rtf") and sim_time is not None:
            self.set_time(sim_time)
            self.log_rtf(float(stats["rtf"]))
        if stats:
            self.log_profile(stats)
        self.close()

    def artifacts(self) -> dict[str, Any]:
        """Return ``{"rrd": path}`` for this recording."""
        return {"rrd": self._rrd_path}

    def register_blueprint_sources(
        self,
        sources: Sequence[Any],
        *,
        base_body: str | None = None,
        scopes: Mapping[int, str] | None = None,
    ) -> None:
        """Register components or peers contributing extra blueprint tabs or scene exclusions."""
        body_changed = bool(base_body) and self._base_body_hint != base_body
        if base_body:
            self._base_body_hint = base_body
        if scopes:
            self._layout_scopes.update({sid: _under_root(path) for sid, path in scopes.items()})
        seen = {id(s) for s in self._layout_sources}
        hooks = ("recording_blueprint_tabs", "recording_scene_exclusions")
        new = [s for s in sources if id(s) not in seen and any(callable(getattr(s, h, None)) for h in hooks)]
        if new:
            self._layout_sources.extend(new)
        if (new or body_changed) and self._auto_blueprint:
            tabs, excl = self._collect_layout_extensions()
            if tabs or excl:
                self._send_blueprint(extra_tabs=tabs, extra_exclusions=excl)

    def _base_body_name(self) -> str | None:
        if 0 <= self._base < len(self._body_labels):
            return self._body_labels[self._base]
        return self._base_body_hint

    def _collect_layout_extensions(self) -> tuple[list[Any], list[str]]:
        tabs, exclusions, base_body = [], [], self._base_body_name()
        for source in self._layout_sources:
            if self._serve and getattr(source, "recording_file_only", False):
                continue
            sid, scope = id(source), self._layout_scopes.get(id(source))
            if callable(tabs_fn := getattr(source, "recording_blueprint_tabs", None)):
                try:
                    built = [_build_blueprint_item(item, scope=scope) for item in (tabs_fn(base_body=base_body) or ())]
                    tabs.extend(built)
                except Exception as exc:
                    if (sid, "tabs") not in self._layout_warned:
                        self._layout_warned.add((sid, "tabs"))
                        logger.warning(f"recording layout tabs on {type(source).__name__} failed ({exc})")
            if callable(excl_fn := getattr(source, "recording_scene_exclusions", None)):
                try:
                    built_excl = [_scope_blueprint_rule(str(rule), scope) for rule in (excl_fn() or ())]
                    exclusions.extend(built_excl)
                except Exception as exc:
                    if (sid, "exclusions") not in self._layout_warned:
                        self._layout_warned.add((sid, "exclusions"))
                        logger.warning(f"recording scene exclusions on {type(source).__name__} failed ({exc})")
        return tabs, exclusions

    def record_peers(self, peers: Sequence[Any]) -> None:
        """Append peer-owned logs and derived scalar series to the closed ``.rrd`` recording; no-op in serve mode."""
        if self._rrd_path is None:
            return
        extra_series: list[tuple[Mapping[str, Any], str | None]] = []
        for peer in peers:
            if (record := getattr(peer, "record", None)) is not None:
                try:
                    record(self._rrd_path, application_id=APP_ID, recording_id=RECORDING_ID, timeline=TIMELINE, origin=self.origin)  # fmt: skip
                except Exception as exc:
                    logger.warning(f"adding a peer's rows to the recording failed ({exc})")
            if callable(series_fn := getattr(peer, "recording_series", None)):
                try:
                    extra_series.extend((entry, None) for entry in (series_fn(origin=self.origin) or ()))
                except Exception as exc:
                    logger.warning(f"reading a peer's derived series failed ({exc})")
        if extra_series:
            try:
                self._append_scalar_series(extra_series)
            except Exception as exc:
                logger.warning(f"adding a peer's derived series to the recording failed ({exc})")

    def record_component_series(self, components: Sequence[Any], *, scopes: Mapping[int, str] | None = None) -> None:
        """Append scoped scalar series from components to the closed ``.rrd`` recording; no-op in serve mode."""
        if self._rrd_path is None:
            return
        extra_series: list[tuple[Mapping[str, Any], str | None]] = []
        for component in components:
            if callable(series_fn := getattr(component, "recording_series", None)):
                raw_scope = (scopes or {}).get(id(component))
                scope = _under_root(raw_scope) if raw_scope else self._layout_scopes.get(id(component))
                try:
                    extra_series.extend((entry, scope) for entry in (series_fn(origin=self.origin) or ()))
                except Exception as exc:
                    logger.warning(f"reading a component's derived series failed ({exc})")
        if extra_series:
            try:
                self._append_scalar_series(extra_series)
            except Exception as exc:
                logger.warning(f"adding a component's derived series to the recording failed ({exc})")

    def scoped(self, path: str) -> ScopedLogger:
        """A component's view of this sink: every row it logs lands under ``sim/<path>``.

        The loop calls this once per component, when it wires the component, so a row costs
        no path lookup.

        Args:
            path: The component's path under the sim's root: its role folder, then its instance,
                as in ``vehicle/sensors/imu``.
        """
        return ScopedLogger(self, _under_root(path))

    # ----- shared log calls: components pass data; RerunRecordingSink owns all rerun interaction -----
    def set_time(self, sim_time: float) -> None:
        """Set the shared ``time`` timeline for this tick, duration-typed: the viewer renders sim
        seconds, not an epoch date. The loop calls it once at tick start,
        so every component's later overlay lands at the timestamp the scene mesh is on. Components
        never call this; they just log their data.
        """
        self._sim_time = float(sim_time)
        rr.set_time("time", duration=self._sim_time)

    def _send_blueprint(self, *, extra_tabs: Sequence[Any] | None = None, extra_exclusions: Sequence[str] | None = None) -> None:  # fmt: skip
        """Rebuild and activate the default blueprint from current logger state."""
        if extra_tabs is None or extra_exclusions is None:
            extra_tabs, extra_exclusions = self._collect_layout_extensions()
        self._blueprint = _blueprint(
            self._exclusions, cameras=self._cameras, recording=self._recording, has_settings=self._has_settings,
            has_profile=self._has_profile, tracking_entity=self._tracking_entity, extra_tabs=extra_tabs,
            extra_scene_exclusions=extra_exclusions,
        )  # fmt: skip
        rr.send_blueprint(self._blueprint, make_active=True)

    @property
    def debug(self) -> bool:
        """True in axes-only debug mode: sensors add their own debug overlays, axes triads, when set."""
        return self._debug

    def _log_settings(self, settings) -> None:
        """One static markdown ``TextDocument`` at ``run/settings``: the Settings tab's content.

        A mapping renders as one flat dotted-path table, see :func:`_settings_markdown`,
        after a JSON round-trip with ``default=str``, where Paths, numpy scalars, tuples all become
        plain values; a string counts as pre-rendered markdown.
        """
        try:
            import json

            if isinstance(settings, str):
                md = settings
            else:
                md = _settings_markdown(json.loads(json.dumps(settings, default=str)))
            rr.log(SETTINGS_ENTITY, rr.TextDocument(md, media_type=rr.MediaType.MARKDOWN), static=True)
        except Exception as exc:
            self._has_settings = False
            logger.warning(f"Rerun settings doc disabled: {exc}")

    def log_profile(self, stats) -> None:
        """One static markdown table at ``run/profile``: the run's end-of-run stats, meaning control steps,
        steady/full RTF, the always-on loop profiler's per-phase breakdown, rendered the same way as the
        Settings tab. Called at teardown by the loop, since the stats only exist once the loop
        ended; rebuilds the blueprint so the Profile tab shows up.
        """
        try:
            import json

            md = _settings_markdown(json.loads(json.dumps(stats, default=str)), key_header="Property")
            rr.log(PROFILE_ENTITY, rr.TextDocument(md, media_type=rr.MediaType.MARKDOWN), static=True)
            self._has_profile = True
            if self._auto_blueprint:
                self._send_blueprint()
        except Exception as exc:
            logger.warning(f"Rerun profile doc disabled: {exc}")

    def log_rtf(self, rtf: float) -> None:
        """Log the live real-time factor as a one-line markdown doc at ``run/rtf``, stamped on the
        timeline, so the viewer's RTF row always shows the value AT the timeline cursor and scrubbing
        replays it. The loop calls this ~1 Hz wall-clock from its per-tick log fan-out; the
        timeline is already set.
        """
        try:
            rr.log(RTF_ENTITY, rr.TextDocument(f"RTF: {rtf:.2f}", media_type=rr.MediaType.MARKDOWN))
        except Exception as exc:
            if not getattr(self, "_rtf_log_warned", False):
                self._rtf_log_warned = True
                logger.warning(f"Rerun RTF logging disabled: {exc}")

    def show_recording(self, tree) -> None:
        """Show the histories in the viewer: the debug tab tree, Physics ▸ instance ▸ quantity,
        Sensors ▸ …, rebuilt into the blueprint. ``tree`` maps a history's key → ``(path, source, [field
        names])``; :meth:`write` builds it from the histories' schemas on the first block.
        """
        if not tree:
            return
        self._recording = tree
        if self._auto_blueprint:
            self._send_blueprint()

    def log_static_frame(self, entity: str, local_translation, local_mat3_rows, *, label: str | None = None) -> None:
        """One STATIC coordinate frame at *entity*, fixed to the base body: a fixed local
        ``Transform3D`` whose parent is the body's frame, with fixed-length dedicated frame axes plus
        an origin dot carrying the centered label.

        Logged once at setup: the body's entity gets a ``Transform3D`` every tick, and this
        frame names it as its parent, so a rigidly mounted sensor frame needs no re-logging.
        ``local_mat3_rows`` is the row-vector local rotation, with rows = axes in the parent frame.
        """
        import numpy as np

        rr.log(
            entity,
            _transform3d(
                np.asarray(local_translation, dtype=np.float32),
                np.asarray(local_mat3_rows, dtype=np.float32).T,  # rerun wants column-vector
                DEBUG_LIMB_AXIS_LENGTH,
                parent_frame=BODY_FRAME,
            ),
            static=True,
        )
        _log_frame_axes(entity, DEBUG_LIMB_AXIS_LENGTH)
        rr.log(
            entity,
            rr.Points3D(
                [[0.0, 0.0, 0.0]],
                labels=[label or entity.rsplit("/", 1)[-1]],
                show_labels=True,
                radii=[DEBUG_LABEL_RADIUS],
            ),
            static=True,
        )

    def log_camera(
        self,
        entity: str,
        *,
        width: int,
        height: int,
        focal_length_mm: float,
        h_aperture_mm: float,
        v_aperture_mm: float | None = None,
        h_aperture_offset_mm: float = 0.0,
        v_aperture_offset_mm: float = 0.0,
        local_translation=None,
        local_quat_xyzw=None,
        source: str | None = None,
        register_feed: bool = True,
    ) -> None:
        """Log the camera's ``Pinhole`` at *entity*, the frustum and Field Of View (FOV)
        visualization: once per camera, static.

        With ``local_translation``/``local_quat_xyzw``, the authored mount relative to the base
        body, the camera also gets one static ``Transform3D`` whose parent is the body's frame: it
        then rides the body's per-tick pose with zero per-frame transform traffic, though its entity
        sits outside the body's. ``source`` names the registering sensor class: the camera's
        instance tab under Sensors carries it, as every recorded sensor's does. Set
        ``register_feed=False`` when the camera emits device buffers without a host image feed so
        the blueprint skips adding an empty 2D image tab.

        USD cameras look down -Z with +Y up = Rerun's Right Up Back (RUB) view coordinates. Pixel focal lengths:
        ``fx = width * focalLength / horizontalAperture`` and ``fy = height * focalLength /
        verticalAperture``, passed separately so a camera with an independently authored vertical
        aperture, non-square pixels, still gets the right vertical FOV.
        """
        if local_translation is not None and local_quat_xyzw is not None:
            rr.log(
                entity,
                rr.Transform3D(
                    translation=[float(v) for v in local_translation],
                    rotation=rr.Quaternion(xyzw=[float(v) for v in local_quat_xyzw]),
                    parent_frame=BODY_FRAME,
                ),
                static=True,
            )
        if register_feed and self._auto_blueprint and entity not in self._cameras:
            self._cameras[entity] = source
            self._send_blueprint()
        _log_frame_axes(entity, DEBUG_LIMB_AXIS_LENGTH)  # fixed-length camera frame axes
        fx = float(width) * float(focal_length_mm) / float(h_aperture_mm)
        v_ap = float(v_aperture_mm) if v_aperture_mm else float(h_aperture_mm) * height / width
        fy = float(height) * float(focal_length_mm) / v_ap
        cx = float(width) * (0.5 - float(h_aperture_offset_mm) / float(h_aperture_mm))
        cy = float(height) * (0.5 + float(v_aperture_offset_mm) / v_ap)
        rr.log(
            entity,
            rr.Pinhole(
                focal_length=[fx, fy],
                principal_point=[cx, cy],
                resolution=[int(width), int(height)],
                camera_xyz=rr.ViewCoordinates.RUB,
                image_plane_distance=0.3,
            ),
            static=True,
        )

    def log_transform(self, entity: str, translation, mat3_rows, *, sim_time: float | None = None) -> None:
        """Log a world-frame ``Transform3D`` for *entity*, which places a Pinhole frustum at the sensor pose.

        ``mat3_rows`` is the row-vector rotation, with rows = the frame axes in world; Rerun wants
        column-vector, so this transposes it. ``sim_time`` stamps the pose at its render epoch; pass the
        same time as the paired image, else the frustum lags the frame when scrubbing.
        """
        import numpy as np

        if sim_time is not None:
            rr.set_time("time", duration=sim_time)
        rr.log(
            entity,
            _transform3d(
                np.asarray(translation, dtype=np.float32),
                np.asarray(mat3_rows, dtype=np.float32).T,
                DEBUG_LIMB_AXIS_LENGTH,
            ),
        )

    def log_points(self, entity: str, positions, *, colors=None, radii=None, labels=None, sim_time=None) -> None:
        """Log marker points, for example the guidance's waypoint spheres, at the current timeline time.
        ``sim_time`` stamps the thread-local timeline first: pass it when logging off the lockstep
        thread, as with ``log_transform``.
        """
        if sim_time is not None:
            rr.set_time("time", duration=float(sim_time))
        rr.log(
            entity, rr.Points3D(positions, colors=colors, radii=radii, labels=labels, show_labels=labels is not None)
        )

    def log_arrows(self, entity: str, vectors, *, origins=None, colors=None, labels=None, sim_time=None) -> None:
        """Log 3D arrows at *entity*: body-frame overlays, such as a magnetometer vector or an axis
        triad, logged under a posed parent entity ride its transform.
        ``sim_time`` as in :meth:`log_points`.
        """
        if sim_time is not None:
            rr.set_time("time", duration=float(sim_time))
        rr.log(
            entity,
            rr.Arrows3D(vectors=vectors, origins=origins, colors=colors, labels=labels, show_labels=labels is not None),
        )

    def log_text(self, entity: str, text: str, *, level=None, sim_time=None) -> None:
        """One ``TextLog`` row at *entity*: the framework's own events land under ``sim/logs`` in the
        Logs pane, and another producer's adapter writes its rows through the same call.
        ``level`` is a rerun ``TextLogLevel`` name in Rerun's uppercase spelling; ``sim_time`` as in :meth:`log_points`.
        """
        if sim_time is not None:
            rr.set_time("time", duration=float(sim_time))
        rr.log(entity, TextLog(text, level=level))

    def log_strip(self, entity: str, points, *, color=None, radius=None) -> None:
        """Log one polyline, a reference path or a Model Predictive Control (MPC) horizon, at the current
        timeline time. Rerun keeps the newest value per entity path at each time, so re-logging the same
        entity just replaces it.
        """
        rr.log(entity, rr.LineStrips3D([points], colors=None if color is None else [color], radii=radius))

    # ----- the recording's rows: the Recorder's histories, a block at a time -----
    def write_block(self, histories: Mapping[str, Any], start: int, stop: int | None = None) -> None:
        """Write the rows ``[start, stop)`` of every history into the recording, as columns.

        The loop calls this each time the Recorder's staging buffers drain, with the drained block, and
        once more at teardown with the rows still staged. This reads the rows on the calling thread
        and hands them to the writer thread, which sends them and flushes the sink, so the loop never
        waits on the encode. One block is in flight at a time: this waits for the block before, so a
        SIGKILL loses the rows since the last drain plus that block, sent within tens of milliseconds
        of its drain unless the sink stalls; :meth:`close` waits for every block. Each history's
        declared quantities go out as series at
        ``sim/<key>/<field>``; the base body's rows pose it at ``sim/vehicle/body``, pose the
        scene's batches, or its debug frames, and extend the flown path by one segment per row. The
        first block builds the debug tab tree. Fault-isolated: a write that fails warns once and never
        costs the run.

        Args:
            histories: The Recorder's histories, by key.
            start: The first row to write.
            stop: One past the last row to write; ``None`` writes to the newest row.
        """
        try:
            block: list[
                tuple[str, str, str | None, tuple, dict[str, np.ndarray], dict[int, dict[str, np.ndarray]]]
            ] = []
            primary_world = self._visible_worlds[0] if self._visible_worlds else 0
            for key, h in histories.items():
                fields = getattr(h, "fields", None)
                if not fields:
                    continue  # no declared schema: nothing to plot
                h_envs = int(getattr(h, "num_envs", 1))
                per_world_arrays: dict[int, dict[str, np.ndarray]] = {}
                if h_envs > 1:
                    primary = primary_world if 0 <= primary_world < h_envs else 0
                    if key.startswith("vehicle/body/") and self._visible_worlds is not None:
                        # Read the batched history once and materialize compact copies for only the selected worlds,
                        # releasing the full (T, N, ...) allocation before moving on.
                        full = h.arrays(start, stop)
                        t_arr = np.array(full["t"], copy=True)
                        if t_arr.size == 0:
                            continue

                        def _slice_env(env_idx: int, _full=full, _t=t_arr) -> dict[str, np.ndarray]:
                            return {
                                "t": _t,
                                **{k: np.array(v[:, env_idx], copy=True) for k, v in _full.items() if k != "t"},
                            }

                        for w in self._visible_worlds:
                            if 0 <= w < h_envs and w not in per_world_arrays:
                                per_world_arrays[w] = _slice_env(w)
                        arrays = per_world_arrays.get(primary) or _slice_env(primary)
                    else:
                        arrays = h.arrays(start, stop, env=primary)
                        if np.asarray(arrays["t"]).size == 0:
                            continue
                else:
                    arrays = h.arrays(start, stop)
                    if np.asarray(arrays["t"]).size == 0:
                        continue
                    if (
                        key.startswith("vehicle/body/")
                        and self._visible_worlds is not None
                        and 0 in self._visible_worlds
                    ):
                        per_world_arrays[0] = arrays
                # The tab tree groups a history by its instance's path, the writer's for a component's signal.
                # The plant's outputs name their instance in the signal, `body/<label>`, so their key is it.
                path = key if "/" in (getattr(h, "row", None) or "") else getattr(h, "path", None) or key
                block.append((key, path, getattr(h, "source", None), tuple(fields), arrays, per_world_arrays))
            if not block:
                return
            new_meta = {key: (path, source, [n for n, _ in fields]) for key, path, source, fields, _, _ in block}
            if self._recording is None:
                self.show_recording(new_meta)
            elif any(k not in self._recording for k in new_meta):
                self.show_recording({**self._recording, **new_meta})
            if self._writer is None:
                self._writes = queue.Queue()
                self._writer = threading.Thread(target=self._write_loop, name="rrd-write", daemon=True)
                self._writer.start()
            self._writes.join()  # the block before is in the file: at most one in flight
            self._writes.put(block)
        except Exception as exc:
            self._warn_write(exc)

    def _warn_write(self, exc: Exception) -> None:
        if not getattr(self, "_write_warned", False):
            self._write_warned = True
            logger.warning(f"Rerun recording write failed: {exc}")

    def _write_loop(self) -> None:
        while True:
            block = self._writes.get()
            try:
                if block is None:
                    return
                self._send_block(block)
            except Exception as exc:
                self._warn_write(exc)
            finally:
                self._writes.task_done()

    def _send_block(self, block) -> None:
        """Send one block, on the writer thread: each history's series, then the poses, then a flush,
        so the block is in the file before the next one.
        """
        bodies: dict[str, dict[str, np.ndarray]] = {}
        bodies_by_world: dict[int, dict[str, dict[str, np.ndarray]]] = {}
        for key, _path, _source, fields, arrays, per_world_arrays in block:
            t = np.asarray(arrays["t"], dtype=np.float64)
            time_col = _time_column(t)
            for name, width in fields:
                entity = f"{ROOT}/{key}/{name}"
                if width > 1 and not self._written.get(key):  # one series per column, named once for the legend
                    rr.log(entity, rr.SeriesLines(names=_series_names(name, width)), static=True)
                rr.send_columns(
                    entity,
                    indexes=[time_col],
                    columns=rr.Scalars.columns(scalars=arrays[name]),
                )
            self._written[key] = True
            if key.startswith("vehicle/body/"):
                # The label after the prefix: a leaf when unique, else the full model label, with its
                # slashes, as the Recorder keys it and as `_body_labels` names it.
                label = key[len("vehicle/body/") :]
                bodies[label] = {**arrays, "t": t}
                for w, w_arrays in per_world_arrays.items():
                    bodies_by_world.setdefault(w, {})[label] = {
                        **w_arrays,
                        "t": np.asarray(w_arrays["t"], dtype=np.float64),
                    }
        self._write_poses(bodies, bodies_by_world)
        rr.get_global_data_recording().flush()

    def _drain_writes(self) -> None:
        """Wait for the writer thread to send every block handed to it, then end it."""
        if self._writer is not None:
            self._writes.put(None)
            self._writer.join()
            self._writer = None

    def _write_poses(
        self,
        bodies: dict[str, dict[str, np.ndarray]],
        bodies_by_world: dict[int, dict[str, dict[str, np.ndarray]]] | None = None,
    ) -> None:
        """Pose the scene from the bodies' rows: the base body's ``Transform3D`` columns at
        ``sim/vehicle/body``, which cameras and single-world static base-body shapes reference via
        ``BODY_FRAME``, non-base dynamic batches as world-frame ``InstancePoses3D`` columns, in
        debug mode each body's frame instead, and the flown path's segments.
        """
        primary_bodies = (
            bodies_by_world.get(self._visible_worlds[0], bodies)
            if (self._visible_worlds and bodies_by_world)
            else bodies
        )
        rows = [primary_bodies.get(label) for label in self._body_labels]
        base = rows[self._base] if 0 <= self._base < len(rows) else None
        if base is None:
            if (
                self._origin is None
                and self._base_body_hint
                and (hint := primary_bodies.get(self._base_body_hint)) is not None
                and len(hint["position"])
            ):
                self._origin = hint["position"][0].astype(np.float32)
            return
        t = base["t"]
        if len(t) == 0:
            return
        time_col = _time_column(t)
        pos, quat = base["position"].astype(np.float32), base["orientation"].astype(np.float32)
        rr.send_columns(
            BODY_ENTITY,
            indexes=[time_col],
            columns=rr.Transform3D.columns(translation=pos, quaternion=quat),
        )
        if self._debug:
            self._write_axes(rows, base, time_col)
        for entity, parents, xforms, _scales in self._dynamic:
            n = len(parents)
            if n == 0 or entity in self._static_base_entities:
                continue
            tr = np.zeros((len(t) * n, 3), dtype=np.float32)
            qu = np.zeros((len(t) * n, 4), dtype=np.float32)
            qu[:, 3] = 1.0
            for k, (parent, xf) in enumerate(zip(parents, xforms, strict=True)):
                if self._visible_worlds is not None and self._body_world_slot is not None:
                    mapping = self._body_world_slot.get(int(parent))
                    if mapping is None or bodies_by_world is None:
                        continue
                    w, slot = mapping
                    body = bodies_by_world.get(w, {}).get(self._body_labels[slot])
                else:
                    body = rows[parent] if 0 <= parent < len(rows) else None
                if body is None:
                    continue
                bp, bq = body["position"].astype(np.float64), body["orientation"].astype(np.float64)
                sp = np.broadcast_to(xf[:3].astype(np.float64), (len(t), 3))
                sq = np.broadcast_to(xf[3:7].astype(np.float64), (len(t), 4))
                tr[k::n] = bp + _quat_rotate(bq, sp)
                qu[k::n] = _quat_mul(bq, sq)
            rr.send_columns(
                entity,
                indexes=[time_col],
                columns=rr.InstancePoses3D.columns(translations=tr, quaternions=qu).partition([n] * len(t)),
            )
        self._write_trail(t, pos)

    def _write_axes(
        self,
        rows: list,
        base: dict[str, np.ndarray],
        time_col: Any = None,
    ) -> None:
        """Debug scene: one fixed-length RGB coordinate frame per body, at ``sim/vehicle/body/<label>``.

        The frame visual, the dedicated axes archetype + an origin dot with the body's label, logs once,
        statically, at each body's entity; per block only each body's ``Transform3D`` columns move it.
        Every body's entity sits under the base body's, ``sim/vehicle/body``, which
        :meth:`_write_poses` poses in the world. So the base body's own frame needs no transform, and
        every other body gets its pose RELATIVE to the base: rerun composes parent∘child, so its world
        pose is exact. No mesh geometry ⇒ the recording is a small fraction of the full-mesh scene.
        """
        paths = [f"{BODY_ENTITY}/{label.strip('/')}" for label in self._body_labels]
        if not self._axes_static_done:
            self._axes_static_done = True
            for i, path in enumerate(paths):
                # the DEDICATED axes archetype draws the fixed-length RGB frame, see _log_frame_axes;
                # the origin dot carries the centered body-name label
                _log_frame_axes(path, DEBUG_BASE_AXIS_LENGTH if i == self._base else DEBUG_LIMB_AXIS_LENGTH)
                rr.log(
                    path,
                    rr.Points3D(
                        [[0.0, 0.0, 0.0]],
                        labels=[self._body_labels[i].rsplit("/", 1)[-1]],
                        show_labels=True,
                        radii=[DEBUG_LABEL_RADIUS],
                    ),
                    static=True,
                )
        bp, bq = base["position"].astype(np.float64), base["orientation"].astype(np.float64)
        inv = _quat_conj(bq)
        if time_col is None:
            time_col = _time_column(base["t"])
        for i, path in enumerate(paths):
            if i == self._base or rows[i] is None:
                continue
            p, q = rows[i]["position"].astype(np.float64), rows[i]["orientation"].astype(np.float64)
            rel_tr = _quat_rotate(inv, p - bp).astype(np.float32)
            rel_qu = _quat_mul(inv, q).astype(np.float32)
            rr.send_columns(
                path,
                indexes=[time_col],
                columns=rr.Transform3D.columns(translation=rel_tr, quaternion=rel_qu),
            )

    def _write_trail(self, t: np.ndarray, pos: np.ndarray) -> None:
        """Extend the flown path: one two-point segment per row, from the row before to it, at the
        row's time. The Scene view accumulates the segments up to the time cursor, so the trail grows
        with the vehicle, and the data grows linearly with the run. The first row of a run starts the
        path and draws no segment.
        """
        if not len(pos):
            return
        if self._trail_end is None:
            if self._origin is None:
                self._origin = pos[0]
            self._trail_end = pos[-1]
            starts, t, pos = pos[:-1], t[1:], pos[1:]
        else:
            starts = np.vstack([self._trail_end, pos[:-1]])
            self._trail_end = pos[-1]
        if not len(pos):
            return
        if not self._trail_static_done:
            self._trail_static_done = True
            rr.log(TRAJECTORY_ENTITY, rr.LineStrips3D.from_fields(colors=[list(TRAIL_COLOR)]), static=True)
        n = len(pos)
        rr.send_columns(
            TRAJECTORY_ENTITY,
            indexes=[_time_column(t)],
            columns=rr.LineStrips3D.columns(strips=np.stack([starts, pos], axis=1)).partition([1] * n),
        )

    def log_image(self, entity: str, rgb, *, sim_time: float | None = None) -> None:
        """Log one rendered frame, an (H,W,3) uint8 RGB array, to *entity*, the camera's own.

        The producing sensor owns the rate, by sim-time decimation; this call is cheap on the lockstep
        thread: copy the frame + current sim time into a per-entity bounded mailbox so concurrent
        cameras never evict each other. A background worker does the JPEG compress, q=85,
        ~30x smaller than raw, since raw 720p ballooned .rrds into the GBs, and the ``rr.log`` with an
        explicit timeline stamp, because rerun timelines are thread-local. Fault-isolated.
        """
        if self._img_log_warned:
            return
        try:
            frame = (np.array(rgb, copy=True, order="C"), self._sim_time if sim_time is None else float(sim_time))
            with self._img_cond:
                if self._img_worker is None:
                    self._img_closed = False
                    self._img_worker = threading.Thread(target=self._img_encode_loop, name="rrd-img", daemon=True)
                    self._img_worker.start()
                slot = self._img_pending.get(entity)
                if slot is None:
                    slot = deque(maxlen=2)
                    self._img_pending[entity] = slot
                slot.append(frame)
                self._img_cond.notify()
        except Exception as exc:
            if not self._img_log_warned:
                self._img_log_warned = True
                logger.warning(f"Rerun image logging disabled: {exc}")

    def _img_encode_loop(self) -> None:
        while True:
            with self._img_cond:
                while not self._img_pending and not self._img_closed:
                    self._img_cond.wait()
                if not self._img_pending:
                    return
                entity = next(iter(self._img_pending))
                slot = self._img_pending[entity]
                rgb, sim_time = slot.popleft()
                if not slot:
                    del self._img_pending[entity]
                else:
                    self._img_pending[entity] = self._img_pending.pop(entity)
            try:
                if sim_time is not None:
                    rr.set_time("time", duration=float(sim_time))  # thread-local timeline
                rr.log(entity, rr.Image(rgb).compress(jpeg_quality=85))
            except Exception as exc:
                if not self._img_log_warned:
                    self._img_log_warned = True
                    logger.warning(f"Rerun image logging disabled: {exc}")
                with self._img_cond:
                    self._img_pending.clear()
                return

    def _drain_images(self) -> None:
        if self._img_worker is not None:
            with self._img_cond:
                self._img_closed = True
                self._img_cond.notify_all()
            try:
                self._img_worker.join(timeout=5.0)
            except Exception:
                pass
            self._img_worker = None

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has finalized and disconnected this recording."""
        return self._closed

    def log_outcome(
        self,
        entity: str,
        text: str,
        *,
        level: str = "ERROR",
        sim_time: float | None = None,
    ) -> None:
        """Write one outcome ``TextLog`` row to this recording, whether still open or already closed."""
        _require_rerun()
        if not self._closed:
            if sim_time is not None:
                self._stream.set_time(TIMELINE, duration=float(sim_time))
            self._stream.log(entity, TextLog(text, level=rr.components.TextLogLevel(level)))
            return
        self._append_text_log(entity, text, level=level, sim_time=sim_time)

    def _merge_delta_chunks(self, write_delta: Any) -> None:
        """Write delta chunks via a temporary stream and merge them into the closed ``.rrd`` losslessly."""
        target = self._rrd_abs_path
        if not target or not os.path.isfile(target):
            return
        stem = f"{target}.{os.getpid()}.{threading.get_ident()}"
        delta_path, merged_path = f"{stem}.delta.rrd", f"{stem}.merged.rrd"
        stream = rr.RecordingStream(
            application_id=APP_ID,
            recording_id=RECORDING_ID,
            make_default=False,
            make_thread_default=False,
        )
        try:
            try:
                stream.save(delta_path)
                write_delta(stream)
            finally:
                stream.disconnect()
            chunks = [c for c in rr.chunk.RrdReader(delta_path).stream() if c.entity_path != "/__properties"]
            if not chunks:
                return
            rr.chunk.ChunkStore.from_chunks(chunks).write_rrd(
                delta_path, application_id=APP_ID, recording_id=RECORDING_ID
            )
            subprocess.run(
                [sys.executable, "-m", "rerun", "rrd", "merge", "-o", merged_path, target, delta_path],
                check=True,
                capture_output=True,
            )
            os.replace(merged_path, target)
        finally:
            for path in (delta_path, merged_path):
                if os.path.exists(path):
                    os.unlink(path)

    def _append_text_log(
        self,
        entity: str,
        text: str,
        *,
        level: str = "ERROR",
        sim_time: float | None = None,
    ) -> None:
        """Append one ``TextLog`` row to a closed ``.rrd`` while preserving all chunks, properties, and layouts."""

        def _write(stream: Any) -> None:
            if sim_time is not None:
                stream.set_time(TIMELINE, duration=float(sim_time))
            stream.log(entity, TextLog(text, level=rr.components.TextLogLevel(level)))

        self._merge_delta_chunks(_write)

    def _append_scalar_series(self, series: Sequence[tuple[Mapping[str, Any], str | None]]) -> None:
        """Append derived scalar time series to the closed ``.rrd`` while preserving layouts and chunks."""

        def _write(stream: Any) -> None:
            for entry, scope in series:
                try:
                    raw_entity = str(entry["entity"]).strip("/")
                    if not raw_entity:
                        raise ValueError("series entity must be non-empty")
                    entity = _scope_entity(raw_entity, scope)
                    times, values = np.asarray(entry["times"], dtype=np.float64), np.asarray(entry["values"], dtype=np.float64)  # fmt: skip
                    if times.size == 0 or values.size == 0:
                        continue
                    values = values[:, None] if values.ndim == 1 else values
                    if times.ndim != 1 or values.shape[0] != times.size:
                        raise ValueError(f"series {entity!r} length mismatch: times {times.shape} vs values {values.shape}")  # fmt: skip
                    style: dict[str, Any] = {}
                    if names := entry.get("names"):
                        style["names"] = [str(n) for n in names]
                    if mode_attr := _INTERPOLATION_MODES.get(str(entry.get("interpolation") or "").lower()):
                        style["interpolation_mode"] = getattr(rr.components.InterpolationMode, mode_attr)
                    cols = rr.Scalars.columns(scalars=values)
                    idx = [_time_column(times)]
                    if style:
                        stream.log(entity, rr.SeriesLines(**style), static=True)
                    stream.send_columns(entity, indexes=idx, columns=cols)
                except Exception as exc:
                    logger.warning(f"skipping invalid derived series entry ({exc})")

        self._merge_delta_chunks(_write)

    def close(self) -> None:
        """Close the recording: wait for the writer thread's blocks, drain the image encoder, then
        flush and close the sink, the ``.rrd`` or the server. Every row written before this call is in
        the file when it returns.
        """
        self._drain_writes()
        self._drain_images()
        self._closed = True
        try:
            rr.disconnect()
        except Exception:
            pass
        if self._rrd_path:
            logger.info(f"Rerun: session saved to {self._rrd_path}")


class ScopedLogger:
    """A component's view of :class:`RerunRecordingSink`: every row the component logs lands under its path.

    The component names only its own overlay row, such as ``horizon`` or ``waypoints/wp_0``. Shared
    calls that name no entity, such as the timeline, pass through to the sink.

    Args:
        sink: The run's :class:`RerunRecordingSink`.
        path: The component's entity path, the sim's root included.
    """

    def __init__(self, sink: RerunRecordingSink, path: str):
        self._logger = sink
        self.path = path

    def _entity(self, name: str) -> str:
        return f"{self.path}/{name}" if name else self.path

    @property
    def debug(self) -> bool:
        """True in axes-only debug mode, as :attr:`RerunRecordingSink.debug`."""
        return self._logger.debug

    def set_time(self, sim_time: float) -> None:
        """Set the shared timeline, as :meth:`RerunRecordingSink.set_time`."""
        self._logger.set_time(sim_time)

    def log_points(self, name: str, positions, **kwargs) -> None:
        """Log marker points at the row ``name``, as :meth:`RerunRecordingSink.log_points`."""
        self._logger.log_points(self._entity(name), positions, **kwargs)

    def log_strip(self, name: str, points, **kwargs) -> None:
        """Log one polyline at the row ``name``, as :meth:`RerunRecordingSink.log_strip`."""
        self._logger.log_strip(self._entity(name), points, **kwargs)

    def log_image(self, name: str, rgb, **kwargs) -> None:
        """Log one rendered frame at the row ``name``, as :meth:`RerunRecordingSink.log_image`."""
        self._logger.log_image(self._entity(name), rgb, **kwargs)

    def log_camera(self, name: str = "", **kwargs) -> None:
        """Log a camera's frustum and static transform at ``name``, as :meth:`RerunRecordingSink.log_camera`."""
        self._logger.log_camera(self._entity(name), **kwargs)

    def log_static_frame(self, name: str, local_translation, local_mat3_rows, **kwargs) -> None:
        """Log one static frame fixed to the base body at ``name``, as :meth:`RerunRecordingSink.log_static_frame`."""
        self._logger.log_static_frame(self._entity(name), local_translation, local_mat3_rows, **kwargs)


def _settings_markdown(data: dict, key_header: str = "Setting") -> str:
    """Render a settings mapping as one flat two-column table: every leaf keyed by its fully dotted
    config path, such as ``runtime.solver``, with the value code-styled. A config is tabular
    data, not prose: heading-per-nest-level read poorly, since rerun's renderer compresses heading sizes,
    so adjacent levels looked the same, while the dotted path carries the nesting exactly.
    Scalar lists print inline comma-separated; a list of mappings inlines each entry,
    ``;``-separated. Values arrive JSON-sanitized, by ``_log_settings``, so only dict/list/scalar
    occur.
    """
    rows: list[tuple[str, str]] = []

    def leaf(value) -> str:
        if isinstance(value, list):
            if any(isinstance(item, dict) for item in value):  # entries ;-separated, their pairs inlined
                return "; ".join(
                    ", ".join(f"{k}: {v}" for k, v in item.items()) if isinstance(item, dict) else str(item)
                    for item in value
                )
            return ", ".join(str(item) for item in value) or "(none)"
        return str(value)

    def walk(path: str, value) -> None:
        if isinstance(value, dict):
            if not value:  # keep an empty section visible: the receipt stays complete
                rows.append((path, "(empty)"))
            for k, v in value.items():
                walk(f"{path}.{k}" if path else str(k), v)
        else:
            rows.append((path, leaf(value)))

    walk("", data)
    esc = lambda t: t.replace("|", "\\|")  # a pipe in a cell would split the table column  # noqa: E731
    body = "\n".join(f"| {esc(k)} | {esc(v)} |" for k, v in rows)
    return f"| {key_header} | Value |\n|---|---|\n" + body  # the Profile tab passes "Property"


def _transform3d(translation, mat3x3, axis_length: float, *, parent_frame: str | None = None):
    """A ``Transform3D`` whose entity shows fixed-length RGB frame axes, per SDK generation.

    rerun >= 0.28 split the axes visualization out of ``Transform3D`` into the dedicated
    ``TransformAxes3D`` archetype, which :func:`_log_frame_axes` logs separately; older SDKs
    before 0.28 carried ``axis_length`` on ``Transform3D`` itself.
    ``parent_frame`` names the transform frame this one hangs off; ``None`` is the entity's parent.
    """
    if hasattr(rr, "TransformAxes3D"):
        return rr.Transform3D(translation=translation, mat3x3=mat3x3, parent_frame=parent_frame)
    return rr.Transform3D(translation=translation, mat3x3=mat3x3, axis_length=axis_length)


def _log_frame_axes(entity: str, axis_length: float) -> None:
    """Log the dedicated fixed-length axes archetype once, static: rerun >= 0.28 only; on older
    SDKs the length rides on every ``Transform3D``, see :func:`_transform3d`.
    """
    if hasattr(rr, "TransformAxes3D"):
        rr.log(entity, rr.TransformAxes3D(axis_length=float(axis_length)), static=True)


def _color_groups(colors: np.ndarray) -> list[tuple[tuple[int, int, int], list[int]]]:
    """Group instance indices by quantized 8-bit RGB color, preserving first-seen order."""
    colors_u8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    groups: dict[tuple[int, int, int], list[int]] = {}
    for k, row in enumerate(colors_u8):
        groups.setdefault((int(row[0]), int(row[1]), int(row[2])), []).append(k)
    return list(groups.items())


def _static_exclusions(batches: Sequence[ShapeBatch]) -> list[str]:
    """Blueprint exclusions for every static shape batch, chiefly the ground plane."""
    out: list[str] = []
    for batch in batches:
        if not batch.static:
            continue
        base = _under_root(batch.name)
        for group_idx in range(len(_color_groups(batch.colors))):
            entity = base if group_idx == 0 else f"{base}/color_{group_idx}"
            out.append(f"- /{entity}")
    return out


def _vehicle_shape_entity(batches: Sequence[ShapeBatch], base: int) -> str:
    """Return the visible dynamic batch entity holding ``base``, or ``VEHICLE_SHAPE_ENTITY``."""
    for batch in batches:
        if not batch.static and base in batch.parents:
            base_entity = _under_root(batch.name)
            for group_idx, (_, keep) in enumerate(_color_groups(batch.colors)):
                if any(int(batch.parents[k]) == base for k in keep):
                    return f"/{base_entity}" if group_idx == 0 else f"/{base_entity}/color_{group_idx}"
    return VEHICLE_SHAPE_ENTITY


def build_rerun_sink(
    model,
    *,
    viewer: bool,
    base: int = 0,
    record_to_rrd: str | None = None,
    debug: bool = False,
    sink=None,
    settings=None,
):
    """The one Rerun-sink factory: every runtime/loop builds its recording sink here instead of
    inlining ``RerunRecordingSink(...)``, so the serve-or-file and axes-only-``debug`` policy lives in a single
    place, which used to be a copy-paste across the loop builders. Call it inside the builder's
    ``if rerun:`` guard, which keeps the optional ``rerun`` dependency lazily imported; headless/CI never
    pulls it.

    Returns a caller-supplied ``sink`` untouched, since a runtime can inject its own, else a fresh
    :class:`RerunRecordingSink`: ``serve=viewer`` serves on :9876 when viewing, else writes the ``.rrd``; ``debug`` →
    axes-only, small .rrd; ``settings`` → the run's effective config, shown in the viewer's Settings tab.
    """
    if sink is not None:
        return sink
    return RerunRecordingSink(
        model, base=base, serve=viewer, record_to_rrd=record_to_rrd, debug=debug, settings=settings
    )


def write_scalar_series_rrd(
    path: str | os.PathLike[str],
    series: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    recording_name: str = "nexus_comparison",
    timeline: str = "time",
):
    """Write named scalar time series ``(entity_path, times_s, values)`` to a standalone Rerun ``.rrd`` file.

    Keeps direct ``rerun`` imports confined to this module so callers outside ``logging`` stay
    Rerun-free until the recording is actually written.
    """
    from pathlib import Path

    require_rerun()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream(recording_name)
    rec.save(str(out))
    for entity, times_s, values in series:
        t = np.asarray(times_s, dtype=np.float64)
        vals = np.asarray(values, dtype=np.float64)
        if t.size == 0:
            continue
        rec.send_columns(
            entity,
            indexes=[rr.TimeColumn(timeline, duration=t)],
            columns=rr.Scalars.columns(scalars=vals),
        )
    rec.flush()
    return out
