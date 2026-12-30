"""PX4's public names: what a script that commands PX4 imports.

:class:`OffboardClient` is the host end of the PX4 Software In The Loop (SITL) peer's offboard link.
The run owns the link's address and names it in its port map, so a script connects the client
itself once the sim has started. ``OffboardClient.connect`` steps the sim while it waits for PX4's
heartbeat, since PX4 runs on the sim's clock, and raises :class:`nexus_uav.RunError` when none
comes. So does any wait once the run loses PX4, which separates a broken run from a failed check::

    with nx.Sim("astro_max_base", scene="empty") as sim:
        sim.start()
        with OffboardClient.connect(sim, 10.0) as op:
            op.takeoff(2.0)
            sim.wait_until(op.at_target, sim_timeout=60.0)

:class:`Plan`, :class:`MissionItem` and :func:`read_plan` describe the mission ``upload_mission``
hands PX4, with the ``NAV_*`` and ``FRAME_*`` MAVLink constants an item names. Each lives in the
peer's folder; this module re-exports them, so the generic top level, ``nexus_uav``, names nothing
of PX4.

:class:`Px4Fake` stands in for the PX4 SITL container in tests, answering Hardware In The Loop (HIL)
and serial heartbeats in-process without starting PX4.

:func:`replay` flies PX4 on the inputs a real flight's ULog holds. It builds its own run, so it sits here,
over ``Sim``, and its parts live in the peer's folder.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nexus_uav._src.api.sim import Sim

from nexus_uav._src.peers import pins as _pins
from nexus_uav._src.peers.px4_sitl import checkout as _checkout
from nexus_uav._src.peers.px4_sitl import replay as _replay
from nexus_uav._src.peers.px4_sitl.fake import Px4Fake
from nexus_uav._src.peers.px4_sitl.offboard import CommandAck, CommandError, OffboardClient, StatusText
from nexus_uav._src.peers.px4_sitl.qgc_plan import (
    FRAME_GLOBAL,
    FRAME_GLOBAL_RELATIVE_ALT,
    NAV_FENCE_CIRCLE_EXCLUSION,
    NAV_FENCE_CIRCLE_INCLUSION,
    NAV_FENCE_POLYGON_VERTEX_EXCLUSION,
    NAV_FENCE_POLYGON_VERTEX_INCLUSION,
    NAV_RALLY_POINT,
    NAV_RETURN_TO_LAUNCH,
    NAV_TAKEOFF,
    NAV_WAYPOINT,
    MissionItem,
    Plan,
    geofence_circle,
    geofence_polygon,
    rally_point,
    read_plan,
)

__all__ = [
    "FRAME_GLOBAL",
    "FRAME_GLOBAL_RELATIVE_ALT",
    "NAV_FENCE_CIRCLE_EXCLUSION",
    "NAV_FENCE_CIRCLE_INCLUSION",
    "NAV_FENCE_POLYGON_VERTEX_EXCLUSION",
    "NAV_FENCE_POLYGON_VERTEX_INCLUSION",
    "NAV_RALLY_POINT",
    "NAV_RETURN_TO_LAUNCH",
    "NAV_TAKEOFF",
    "NAV_WAYPOINT",
    "CommandAck",
    "CommandError",
    "MissionItem",
    "OffboardClient",
    "Plan",
    "Px4Fake",
    "StatusText",
    "geofence_circle",
    "geofence_polygon",
    "px4_command",
    "rally_point",
    "read_plan",
    "replay",
]


def px4_command(sim: Sim, command: str | Sequence[str], *, timeout: float = 10.0) -> str:
    """Run a PX4 shell applet against the running PX4 Software In The Loop (SITL) peer of ``sim``.

    Args:
        sim: Active :class:`nexus_uav.Sim` run with a started PX4 SITL peer.
        command: Shell-style string or argument sequence (for example ``"listener vehicle_local_position -n 1"``
            or ``["param", "show", "MPC_XY_VEL_MAX"]``), with or without the ``px4-`` prefix.
        timeout: Wall-clock timeout in seconds. Defaults to ``10.0``.

    Returns:
        Captured text output from the PX4 command.

    Raises:
        ValueError: ``command`` or ``timeout`` is invalid.
        TypeError: ``command`` isn't a string or sequence of strings.
        TimeoutError: The command didn't finish within ``timeout`` seconds.
        RuntimeError: ``sim`` isn't entered, has no running ``Px4Sitl`` peer, or the command exited non-zero.
    """
    orch = getattr(sim, "_orch", None)
    if orch is None:
        raise RuntimeError("enter the Sim context first (`with nx.Sim(...) as sim:`)")
    from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl

    peer = next((p for p in getattr(orch, "peers", ()) if isinstance(p, Px4Sitl)), None)
    if peer is None:
        raise RuntimeError("no running PX4 SITL peer on this Sim (requires a managed Px4Sitl peer)")
    return peer.exec_command(command, timeout=timeout)


def replay(
    ulog: str | os.PathLike,
    vehicle: str,
    *,
    scene: str,
    params: Mapping[str, float] | None = None,
    px4: str | None = None,
    **sim: Any,
) -> dict[str, str]:
    """Replay the flight ``ulog`` holds into PX4 SITL on ``vehicle`` in ``scene``, to the log's end.

    The run flies the PX4 commit the log names, boots it on the log's parameters, and sends each stick row,
    external command and link status row of the log at its logged time, over PX4's bridge to the Data
    Distribution Service (DDS). The replay changes nothing in PX4, and the log is the only source of what it
    sends. It leaves out what the bridge lacks: the switches, the gimbal command and the air traffic::

        from nexus_uav.px4 import replay

        artifacts = replay("flight.ulg", "astro_max_base", scene="empty", params={"MPC_XY_VEL_MAX": 5.0})
        print(artifacts["ulog"])  # PX4's own log of the replayed flight

    Args:
        ulog: The flight's ULog.
        vehicle: The vehicle the run flies, a catalog name or a vehicle file's path. It declares the PX4 SITL peer.
        scene: The scene the run flies in.
        params: PX4 parameters that differ from the log's, by name.
        px4: The PX4 to fly, ``repo@sha`` or a checkout's path; the log's own commit when ``None``.
        **sim: More keywords of :class:`nexus_uav.Sim`, such as ``run_dir`` or ``layer``. The run starts PX4 from
            nothing an earlier run stored, unless ``clean`` is ``False``.

    Returns:
        The run's artifacts, PX4's own ULog among them as ``ulog``. When ``log=True``, the recording ``rrd``
        holds both the replayed flight under ``px4_sitl/logs`` and the source flight under ``real/logs``.

    Raises:
        ImportError: The extra ``nexus-uav[replay]`` isn't installed.
        ValueError: The fetch of the log's commit failed, the log names none, the vehicle declares no
            PX4 SITL peer, or a log-selected commit would run natively under ``backend="auto"`` without
            an explicit ``NEXUS_PX4_BACKEND=native`` opt-in.
        nexus_uav.RunError: The run failed.
    """
    from nexus_uav._src.api.sim import _UNSET, Sim, apply_output_overrides
    from nexus_uav._src.config import LaunchConfig, resolve
    from nexus_uav._src.config.catalog import (
        CatalogError,
        PresetPeer,
        catalog_sources,
        load_sources,
    )
    from nexus_uav._src.core.plugins import canonical_peer_name
    from nexus_uav._src.peers.pins import PeerPin
    from nexus_uav._src.peers.px4_sitl import runner as _runner

    sim.setdefault("clean", True)  # what an earlier run stored would boot PX4 on other parameters than the log's
    under = sim.pop("layer", None)
    under_layers = sim.pop("layers", None)
    if under_layers is not None and isinstance(under_layers, (str, bytes, os.PathLike)):
        raise TypeError(
            "replay(layers=): expected a sequence of layer names or paths, not a single string or path; "
            "use layer= for one layer"
        )
    if under is not None and under_layers:
        raise ValueError("replay: pass `layer` or `layers`, not both")
    raw_peers = sim.pop("peers", None)
    if raw_peers is not None and not isinstance(raw_peers, Mapping):
        raise TypeError(f"peers must be a mapping, got {type(raw_peers).__name__}")
    caller_peers = LaunchConfig._check_peers(dict(raw_peers) if raw_peers is not None else {})
    pin_source = "the replay's px4"
    if _checkout.NAME in caller_peers:
        peer_ref = caller_peers[_checkout.NAME]
        if peer_ref is None:
            raise ValueError(f"replay requires {_checkout.NAME!r}; cannot disable it via peers")
        if px4 is not None and ("\n" in px4 or "\r" in px4 or px4.strip() != peer_ref):
            raise ValueError(f"conflicting PX4 overrides: px4={px4!r} and peers[{_checkout.NAME!r}]={peer_ref!r}")
        if px4 is None:
            pin_source = "launch"
        px4 = peer_ref
    log = _replay.read(ulog)
    launch = LaunchConfig()
    launch.set_vehicle(vehicle)
    launch.set_scene(scene)
    launch.catalog = sim.get("catalog")
    preset_name = sim.get("preset")
    sources = catalog_sources(launch.catalog)
    loaded_catalog = load_sources(sources)
    preset_pin = None
    if preset_name is not None:
        if preset_name not in loaded_catalog.presets:
            raise CatalogError(f"unknown preset {preset_name!r}; catalog presets: {list(loaded_catalog.presets)}")
        preset_spec = loaded_catalog.presets[preset_name]
        matched_preset_peers = [
            val for key, val in preset_spec.peers.items() if canonical_peer_name(key) == _checkout.NAME
        ]
        if len(matched_preset_peers) > 1:
            raise CatalogError(f"preset {preset_name!r}: duplicate peer entries for {_checkout.NAME!r}")
        if matched_preset_peers:
            preset_peer = matched_preset_peers[0]
            if preset_peer is None and _checkout.NAME not in caller_peers and px4 is None:
                raise ValueError(f"replay requires {_checkout.NAME!r}; cannot disable it via preset {preset_name!r}")
        else:
            preset_peer = None
        preset_ref: str | None = None
        if isinstance(preset_peer, str):
            preset_ref = preset_peer
        elif isinstance(preset_peer, PresetPeer):
            forbidden = set(_runner.Px4Sitl.preset_forbidden_kwargs)
            blocked = sorted(forbidden & set(preset_peer.kwargs))
            if blocked:
                raise ValueError(
                    f"preset {preset_name!r}: peer {_checkout.NAME!r} can't set restricted keyword(s) "
                    f"{', '.join(repr(k) for k in blocked)}"
                )
            preset_allowed = set(_runner.Px4Sitl.allowed_attrs) - forbidden
            unknown = sorted(set(preset_peer.kwargs) - preset_allowed)
            if unknown:
                bad = ", ".join(repr(k) for k in unknown)
                supported = ", ".join(repr(k) for k in sorted(preset_allowed))
                raise ValueError(
                    f"preset {preset_name!r}: peer {_checkout.NAME!r} received unsupported keyword(s) {bad}; "
                    f"supported keywords: {supported}"
                )
            preset_ref = preset_peer.ref
        if preset_ref is not None:
            origin_kind = loaded_catalog.origin_kinds.get(("preset", preset_name), "project")
            origin_name = loaded_catalog.origins.get(("preset", preset_name), "catalog")
            origin_label = f"plugin {origin_name}" if origin_kind == "plugin" else origin_kind
            preset_pin = (preset_ref, f"preset {preset_name} ({origin_label})", origin_kind, origin_name)
    if px4 is not None:
        pin = _checkout.check(PeerPin(ref=px4.strip(), source=pin_source))
    else:
        pin_sources = loaded_catalog.sources or sources
        resolved_default = (
            _pins.resolve(_checkout.NAME, pin_sources, preset_pin=preset_pin)
            if preset_pin is not None
            else _pins.resolve(_checkout.NAME, pin_sources)
        )
        default = _checkout.check(resolved_default)
        pin = _replay.log_pin(log, ulog, None, default)
    _replay.check_backend_for_pin(pin)
    tree = _replay.tree(pin)  # the fetch of the log's commit fails here, before any peer starts
    caller_layers: list[str] = []
    if under is not None:
        caller_layers = [
            os.path.abspath(os.path.expanduser(os.fspath(under))) if isinstance(under, os.PathLike) else under
        ]
    elif under_layers is not None:
        caller_layers = [
            os.path.abspath(os.path.expanduser(os.fspath(item))) if isinstance(item, os.PathLike) else item
            for item in under_layers
        ]
    if caller_layers:
        launch.layers = caller_layers
    if preset_name is not None:
        launch.set_preset(preset_name)
    if "max_steps" in sim:
        launch.runtime.max_steps = None if sim["max_steps"] is None else int(sim["max_steps"])
    if "clean" in sim:
        launch.runtime.clean = (os.environ.get("NEXUS_CLEAN") == "1") if sim["clean"] is None else sim["clean"]
    apply_output_overrides(
        launch.output,
        log=sim["log"] if "log" in sim else _UNSET,
        view=sim["view"] if "view" in sim else _UNSET,
        debug=sim["debug"] if "debug" in sim else _UNSET,
        sink=sim.get("sink"),
        caller="replay",
    )
    caller_peers[_checkout.NAME] = pin.ref
    cache_scope = _runner.isolate_build_cache(tree) if _replay.is_log_pin(pin) else nullcontext()
    with tempfile.TemporaryDirectory(prefix="nexus-replay-") as folder, cache_scope:
        resolved = resolve(launch, catalog=loaded_catalog, cache_dir=sim.get("cache_dir"))
        replay_layer = _replay.layer(
            Path(folder),
            resolved.vehicle_usd_path,
            _replay.log_params(log, params),
            None,
            cache_dir=sim.get("cache_dir"),
        )
        if not caller_layers:
            layer_kw: dict[str, Any] = {"layer": replay_layer}
        else:
            layer_kw = {"layers": [replay_layer, *caller_layers]}
        effective_capped = resolved.tested_config.runtime.max_steps is not None
        effective_log = resolved.effective_output.log if resolved.effective_output is not None else launch.output.log
        run = Sim(vehicle, scene=scene, peers=caller_peers, **layer_kw, **sim)
        if pin.source and hasattr(run, "_launch"):
            run._launch.set_peer_pin_source(_checkout.NAME, pin.source)
        try:
            with run:
                run.start()
                _replay.fly(run, log, tree, capped=effective_capped)
        finally:
            if effective_log:
                orch = getattr(run, "_orch", None)
                sink = getattr(orch, "sink", None)
                record_peers = getattr(sink, "record_peers", None)
                if callable(record_peers):
                    try:
                        record_peers([_replay.SourceLogRecord(ulog)])
                    except Exception as exc:
                        from nexus_uav._src.core import logger

                        logger.warning(f"adding the source flight log to the recording failed ({exc})")
        return run.artifacts()
