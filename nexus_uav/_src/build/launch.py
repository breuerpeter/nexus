"""The run's builder: a ``LaunchConfig`` → a running ``Loop``, the one path every run builds through.

Resolves the launch against the catalog, sha-verifying every asset, wraps the vehicle Universal Scene
Description (USD) file in a :class:`VehicleUsd`, threads the resolved scene, its USD plus start, into the
scenario cfg, and builds the run from the vehicle's declarations. The registry maps each applied schema to its
class, so the builder names no component and no peer: it builds each controller, estimator and guidance
by the role their schemas state, the sensors, the command elements, the actuators and the force elements in the assembly, and each
peer the vehicle declares, a schema whose class is a peer. What a component's class requires by name, such as
the render stage an RTX sensor requires, it makes and starts once, by that name.

A component's schema attributes are its class's keyword arguments, and so are a peer's. What only the run
knows reaches a peer as keywords beside them: its pin, the run's instance, the run's folder, the files the
run reads, the vehicle's and the scene's root files by role and the scene's start, the asset cache, whether the
run starts clean, for a peer with a serial line, the path of each of its ends and, for a peer with an input,
each input's writers. Every component and peer builds uniformly via ``from_usd(ctx, attrs)`` from one
:class:`~nexus_uav.BuildContext`. The run claims one instance on this machine when it
starts a declared peer, which every address its peers use counts from, and instance 0 when it starts none,
for an autopilot started elsewhere.

A serial line between two peers, as a companion computer's line to the flight controller, is wiring on the
vehicle, so the declared peer's prim declares it: a relationship ``nexus:serial:<line>`` its schema defines,
which targets the prim of the peer at the other end, as a component's prim declares its inputs. The run owns
the link as it owns every port: it makes one :class:`~nexus_uav._src.peers.serial.SerialLink` per line before
any peer starts, hands each of the two peers the path of its end in the keyword ``serial``, the declaring peer
by the line's name and the other by the declaring prim's name, and stops the links with the peers at the run's
end.

A peer's input, a relationship ``nexus:inputs:<signal>``, is wiring on the vehicle too. The build hands a peer
whose prim wires one the keyword ``inputs``: each input's signal to its writers' instance names, in the order
the relationship targets them. ``take`` later hands the peer the same names, so the peer knows its writers
before it starts and before any of them writes.

Before any peer starts, the build resolves and checks the pin of each peer it starts, through
:mod:`nexus_uav._src.peers.pins` and the peer's own ``check_pin``, builds physics and every declared component,
and validates static and reserved ports across components and peers; the receipt records each started peer's pin
and each declaration with the class it resolved to. Required peers then start before declared peers so render
stages populate before declared peers launch.
"""

from __future__ import annotations

import ast
import inspect
import logging
import os
import pathlib
import sys
from collections.abc import Mapping, Sequence
from types import MappingProxyType, ModuleType
from typing import Any

import warp as wp

from nexus_uav._src.assets.resolver import default_cache
from nexus_uav._src.config import (
    Catalog,
    CatalogValueError,
    LaunchConfig,
    PresetPeer,
    PresetSpec,
    ResolvedLaunch,
    Runtime,
    resolve,
)
from nexus_uav._src.core import BuildContext, Loop, SeedTree
from nexus_uav._src.core.components import ComponentSpec, PeerSpec, is_peer, resolve_declarations
from nexus_uav._src.core.errors import PluginImportError, RunError
from nexus_uav._src.core.plugins import (
    BUNDLED_PLUGIN,
    canonical_peer_name,
    check_plugin_peer_aliases,
    discover_plugins,
    merged_peer_names,
)
from nexus_uav._src.core.ports import hosts_overlap, port_endpoint
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.core.run_folder import run_folder
from nexus_uav._src.peers import CLOCKS, Peer, instance, peer_allowed_attrs, pins
from nexus_uav._src.peers.files import run_files
from nexus_uav._src.peers.pins import PeerPin
from nexus_uav._src.peers.serial import SerialLink
from nexus_uav._src.physics import VehicleUsd
from nexus_uav._src.usd import peer_schemas
from nexus_uav._src.usd.reader import (
    authored_keywords,
    open_stage,
    read_connections,
    read_declarations,
    read_serial_lines,
    read_stage,
)
from nexus_uav._src.usd.reader import roles as schema_roles

from .assembly import assemble, build_component, build_loop, build_physics, build_scenario, resolve_wiring
from .components import SCOPE_ROLES, scope_specs

logger = logging.getLogger("nexus")
_PRESET_FORBIDDEN_PEER_KWARGS = frozenset({"serial", "clean"})


def _stop_all(items) -> None:
    """Stop each started peer, serial link, or instance claim independently on failed build cleanup so one timeout
    or error never skips remaining cleanups or masks the original build failure.
    """
    for item in items:
        try:
            item.stop()
        except Exception as exc:
            logger.warning(f"stopping {type(item).__name__} during failed build cleanup failed ({exc})")


def resolve_vehicle_usd(
    launch: LaunchConfig,
    catalog: Catalog | None = None,
    *,
    cache_dir: str | pathlib.Path | None = None,
) -> tuple[VehicleUsd, ResolvedLaunch]:
    """Resolve *launch*, fetching and sha-verifying assets, and wrap the vehicle USD in a VehicleUsd.

    The receipt records the device the run picks: ``cpu`` for an explicit ``cpu`` or a machine with no CUDA
    device, else ``cuda``. The pick sits here, not in ``resolve``, so a caller that only resolves an asset path
    never starts Warp.
    """
    resolved = resolve(launch, catalog, cache_dir=cache_dir)
    rt = resolved.tested_config.runtime
    picked = "cpu" if rt.device == "cpu" or not wp.is_cuda_available() else "cuda"
    resolved.tested_config.runtime = rt.model_copy(update={"device": picked})
    vehicle_cfg: dict[str, Any] = {"usd_path": resolved.vehicle_usd_path}
    if cache_dir is not None:
        vehicle_cfg["cache_dir"] = str(pathlib.Path(cache_dir))
    vehicle_usd = VehicleUsd(vehicle_cfg, resolved=resolved)
    return vehicle_usd, resolved


def _effective_device(cfg: dict) -> str:
    """Return the resolved runtime compute device (``"cpu"`` or ``"cuda"``) matching :func:`resolve_device`."""
    return "cpu" if cfg.get("physics", {}).get("force_cpu") or not wp.is_cuda_available() else "cuda"


def _scenario_from_receipt(rt: Runtime) -> dict:
    """Map the receipt's runtime fields onto the scenario cfg dict, so the run applies what its receipt
    records: dt, device, solver, rtf and seed. ``max_steps`` goes to the loop.
    """
    cfg = build_scenario()
    cfg["physics"]["dt"] = rt.dt
    # The receipt names the device the run picked, "cpu" or "cuda".
    cfg["physics"]["force_cpu"] = rt.device == "cpu"
    cfg["physics"]["solver"] = rt.solver  # mujoco, the default | semi_implicit | featherstone
    cfg["physics"]["rtf"] = rt.rtf  # 0 = unthrottled; 1.0 = pace to wall-clock, for interactive flying
    cfg["seed"] = rt.seed  # honored by build_loop's SeedTree
    return cfg


def _thread_scene(cfg: dict, resolved: ResolvedLaunch) -> None:
    """Thread the resolved scene into the cfg, uniformly, for every run.

    The physics model build loads the scene USD plus its start point exactly the same way as the
    vehicle USD: physics takes the UsdPhysics-authored prims, see ``scene.add_scene``, and the
    importer reads the geodetic origin the scene's ``PhysicsScene`` prim authors into the model,
    which anchors *both* the render world and the sensors: the scene is the single source of the
    "where on Earth" answer, so the Ground Control Station (GCS) minimap and the camera feed agree.
    When the vehicle renders, the render stage opens the same file, shifted by the same start.
    """
    cfg["scene_usd_path"] = resolved.scene_usd_path
    cfg["scene_start"] = resolved.tested_config.scene_start


def resolve_scenario(
    launch: LaunchConfig,
    *,
    catalog: Catalog | None = None,
    cache_dir: str | pathlib.Path | None = None,
) -> tuple[VehicleUsd, ResolvedLaunch, dict]:
    """Resolve *launch* to ``(vehicle_usd, resolved, scenario cfg)``: the shared front half of
    any loop assembly. ``build_from_launch`` builds the vehicle's declarations on it; a
    self-assembled example, with its own controller plus actuator plus physics, starts from this and
    hands the built loop to ``Sim._from_loop``.
    """
    vehicle_usd, resolved = resolve_vehicle_usd(launch, catalog, cache_dir=cache_dir)
    cfg = _scenario_from_receipt(resolved.tested_config.runtime)
    _thread_scene(cfg, resolved)
    if cache_dir is not None:
        cfg["cache_dir"] = str(pathlib.Path(cache_dir))
    return vehicle_usd, resolved, cfg


def build_from_launch(
    launch: LaunchConfig,
    *,
    catalog: Catalog | None = None,
    cache_dir: str | pathlib.Path | None = None,
    cfg: dict | None = None,
    preroll_timeout: float = 30.0,
    components: Registry | None = None,
    run_dir: str | pathlib.Path | None = None,
    sink=None,
) -> Loop:
    """Resolve *launch* and build the run the vehicle declares around its controllers.

    ``components`` is the registry that resolves each name the run resolves to its class: each schema the
    vehicle applies, a component's or a peer's, and the name a class requires a peer by. Its own rows answer
    first and the install answers the rest; ``None`` takes the install alone. A test sends a peer to its fake
    with a row of its own. ``run_dir`` is the folder the run writes its files to, see
    :func:`~nexus_uav._src.core.run_folder.run_folder`; ``None`` takes a new one.

    Raises:
        ValueError: The caller passes ``sink`` alongside ``launch.output.log`` or ``launch.output.view``, the vehicle
            declares no controller, a controller, an estimator or a guidance off its
            ``Scope`` or two on one, a schema no class claims, a component schema that states no role or two, a
            declared peer whose class ``name`` disagrees with its schema's ``nexusPeer``, a peer that
            fails its own check of the values its schema authors, or a class requires a peer no class
            claims, or a peer's serial line targets a prim that declares no other peer, or two lines reach one
            peer from prims of one name, or a catalog pin names no peer, or a peer's pin isn't in
            its form; raised before any peer starts.
        FileNotFoundError: The launch names an override layer with no file behind it.
        FileExistsError: ``run_dir`` holds files already; raised before any peer starts.
        RunError: A peer couldn't start, the render stage for RTX sensors or the PX4 peer among them; the
            message names the peer and its error.
    """
    if sink is not None and (launch.output.log or launch.output.view):
        raise ValueError("build_from_launch(sink=): pass a custom sink or launch.output.log/view, not both")
    vehicle_usd, resolved = resolve_vehicle_usd(launch, catalog, cache_dir=cache_dir)
    effective_output = resolved.effective_output or launch.output
    if sink is not None and (effective_output.log or effective_output.view):
        raise ValueError(
            "build_from_launch(sink=): pass a custom sink or launch.output.log/view (including preset output), not both"
        )
    effective_runtime = resolved.tested_config.runtime
    if cfg is None:
        cfg = _scenario_from_receipt(effective_runtime)
    _thread_scene(cfg, resolved)
    label = resolved.tested_config.vehicle or "vehicle"
    registry = components if components is not None else Registry()
    resolved_cache = pathlib.Path(cache_dir) if cache_dir is not None else default_cache()
    cfg.setdefault("cache_dir", str(resolved_cache))
    usd = resolved.vehicle_usd_path
    stage = open_stage(usd, cache_dir=resolved_cache)
    stage_data = read_stage(stage)
    vehicle_usd.stage = stage
    vehicle_usd.stage_data = stage_data
    try:
        launch_overrides = LaunchConfig._check_peers(resolved.effective_peers) if resolved.effective_peers else {}
        preset_spec = resolved.preset_spec
        preset_name = resolved.tested_config.preset or ""
        schema_peers = peer_schemas()
        check_plugin_peer_aliases(schema_peers)
        launch_override_canonicals = {canonical_peer_name(k, schema_peers) for k in launch_overrides} | set(
            launch_overrides
        )
        explicit_enabled = {
            canonical_peer_name(k, schema_peers) for k, ref in launch_overrides.items() if ref is not None
        } | {k for k, ref in launch_overrides.items() if ref is not None}
        preset_disabled = (
            {
                canonical_peer_name(name, schema_peers)
                for name, val in preset_spec.peers.items()
                if val is None
                and name not in launch_overrides
                and canonical_peer_name(name, schema_peers) not in launch_override_canonicals
            }
            if preset_spec is not None
            else set()
        )
        requested_disabled = (
            {canonical_peer_name(name, schema_peers) for name, ref in launch_overrides.items() if ref is None}
            | {name for name, ref in launch_overrides.items() if ref is None}
            | preset_disabled
        )
        skipped_prims: dict[tuple[str, str], str] = {}
        skip_schemas: set[str] = set()
        if requested_disabled:
            for prim, schema, _kwargs in read_declarations(stage_data):
                peer_entry = schema_peers.get(schema)
                peer_name = peer_entry[0] if peer_entry is not None else None
                if not (isinstance(peer_name, str) and peer_name and peer_name in requested_disabled):
                    continue
                candidates = [schema, peer_name]
                for alias_schema, (alias_peer, _) in schema_peers.items():
                    if alias_peer == peer_name and alias_schema not in candidates:
                        candidates.append(alias_schema)
                if any(key in registry for key in candidates) and not schema_roles(schema):
                    skipped_prims[(prim, schema)] = peer_name
                    skip_schemas.add(schema)
        specs, all_declared = resolve_declarations(stage_data, registry, skip_schemas=skip_schemas)
        added_preset_controllers: list[ComponentSpec] = []
        controller_preset_kwarg_keys: dict[tuple[str, str], frozenset[str]] = {}
        if preset_spec is not None and preset_spec.controllers:
            specs, added_preset_controllers, controller_preset_kwarg_keys = _resolve_preset_controllers(
                preset_name, preset_spec, stage, registry, specs
            )
        deactivated_schemas = _deactivated_peer_schemas(stage, schema_peers)
        pre_preset_peer_keys = {(s.prim, s.schema) for s in all_declared}
        preset_kwarg_keys: dict[tuple[str, str], frozenset[str]] = {}
        if preset_spec is not None and preset_spec.peers:
            all_declared, preset_kwarg_keys = _resolve_preset_peers(
                preset_name,
                preset_spec,
                stage,
                registry,
                schema_peers,
                all_declared,
                requested_disabled,
                skipped_prims,
                deactivated_schemas=deactivated_schemas,
                explicit_enabled=explicit_enabled,
            )
        preset_peer_keys = set(preset_kwarg_keys) | {
            (s.prim, s.schema) for s in all_declared if (s.prim, s.schema) not in pre_preset_peer_keys
        }
        preset_controller_keys = set(controller_preset_kwarg_keys) | {
            (s.prim, s.schema) for s in added_preset_controllers
        }
        all_declared, metadata_peer_keys = _apply_vehicle_metadata(
            all_declared, resolved.tested_config.vehicle_metadata
        )
        catalog_peer_keys = preset_peer_keys | metadata_peer_keys
        _check_peer_names(all_declared, schema_peers)
        roles = {
            role: scope_specs(
                stage_data,
                role,
                registry,
                specs=specs,
                allow_empty_controller=bool(added_preset_controllers),
            )
            for role in SCOPE_ROLES
        }
        if added_preset_controllers:
            roles["controller"] = [*roles["controller"], *added_preset_controllers]
            specs = [*specs, *added_preset_controllers]
        required_peers = _required(specs, registry, schema_peers)
        required_peer_names = {cls.name for cls in required_peers.values()} | set(required_peers)
        declared_peer_names = {s.cls.name for s in all_declared} | set(skipped_prims.values())
        if preset_spec is not None and preset_spec.peers:
            _check_preset_disabled_peers(
                preset_name,
                preset_spec,
                registry,
                schema_peers,
                declared_peer_names,
                required_peer_names,
            )
        applied_overrides = {
            **{name: None for name in preset_disabled if name in (declared_peer_names | required_peer_names)},
            **launch_overrides,
        }
        declared, disabled_prims, disabled_names, peer_overrides = _apply_peer_overrides(
            all_declared,
            required_peers,
            applied_overrides,
            skipped_prims=skipped_prims,
            preset_only_overrides={name for name in preset_disabled if name not in launch_overrides},
        )
        # Merge declared peers that match component-required peers (such as preset-configured ovrtx or
        # USD-declared peers) so the build constructs, configures, starts, and links one shared instance.
        required_declared: dict[str, PeerSpec] = {}
        standalone_declared: list[PeerSpec] = []
        for spec in declared:
            matched_req_keys = [req_key for req_key, req_cls in required_peers.items() if spec.cls is req_cls]
            if matched_req_keys:
                for req_key in matched_req_keys:
                    if req_key in required_declared:
                        raise ValueError(
                            f"{spec.prim}: duplicate {req_key!r} peer declaration, "
                            f"already declared by {required_declared[req_key].prim}"
                        )
                    required_declared[req_key] = spec
            else:
                standalone_declared.append(spec)
        if deactivated_schemas:
            for req_key, req_cls in required_peers.items():
                if req_key in required_declared:
                    continue
                req_canonical = canonical_peer_name(req_key, schema_peers)
                if _is_peer_deactivated(
                    req_key,
                    req_canonical,
                    req_key,
                    req_cls,
                    deactivated_schemas,
                    registry,
                    schema_peers,
                ):
                    raise CatalogValueError(
                        f"cannot deactivate required peer {req_cls.name!r} via active = false; "
                        "a component in this run requires it"
                    )
        # Every catalog pin names a peer the install knows, one shipped, one whose schema the registry
        # maps, or one the vehicle declares or requires, and the pin of each peer the run starts is in its form,
        # before any peer starts, so a stale or broken pin fails each run, not only the runs of its peer.
        pin_layers = resolved.pin_sources or resolved.tested_config.catalogs
        all_classes: list[type] = []
        seen_classes: set[type] = set()
        for spec in standalone_declared:
            if spec.cls not in seen_classes:
                seen_classes.add(spec.cls)
                all_classes.append(spec.cls)
        for req_name, req_cls in required_peers.items():
            eff_cls = required_declared[req_name].cls if req_name in required_declared else req_cls
            if eff_cls not in seen_classes:
                seen_classes.add(eff_cls)
                all_classes.append(eff_cls)
        classes_by_name: dict[str, list[type]] = {}
        for cls in all_classes:
            classes_by_name.setdefault(cls.name, []).append(cls)
        normalized_preset_pins = _check_catalog_pins(
            pin_layers,
            schema_peers,
            registry,
            extra_known=(
                *(s.cls.name for s in all_declared),
                *skipped_prims.values(),
                *classes_by_name,
            ),
            preset_pins=resolved.preset_peer_pins,
            preset_origin_kind=resolved.preset_origin_kind,
            preset_origin_name=resolved.preset_origin_name,
        )
        found: dict[str, tuple[list[type], Any]] = {}
        for peer_name, impls in classes_by_name.items():
            preset_pin = None
            if peer_name in normalized_preset_pins and resolved.preset_origin_kind is not None:
                origin_label = (
                    f"plugin {resolved.preset_origin_name}"
                    if resolved.preset_origin_kind == "plugin"
                    else resolved.preset_origin_kind
                )
                preset_pin = (
                    normalized_preset_pins[peer_name],
                    f"preset {preset_name} ({origin_label})",
                    resolved.preset_origin_kind,
                    resolved.preset_origin_name,
                )
            try:
                resolved_pin = _resolve_peer_pin(
                    peer_name,
                    pin_layers,
                    peer_overrides,
                    preset_pin=preset_pin,
                    pin_sources_override=resolved.peer_pin_sources,
                )
            except ValueError as exc:
                if not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise
            found[peer_name] = (impls, resolved_pin)
        peer_pins: dict[str, Any] = {}
        peer_pins_by_cls: dict[type, Any] = {}
        for name, (impls, pin) in found.items():
            if pin is None:
                peer_pins[name] = None
                for cls in impls:
                    peer_pins_by_cls[cls] = None
            else:
                checked_list = []
                for cls in impls:
                    if not callable(getattr(cls, "check_pin", None)):
                        raise CatalogValueError(
                            f"peer {name!r} does not accept pin overrides (got {pin.ref!r} from {pin.source})"
                        )
                    try:
                        checked = cls.check_pin(pin)
                    except ValueError as exc:
                        if not isinstance(exc, CatalogValueError):
                            raise CatalogValueError(str(exc)) from exc
                        raise
                    if pin.from_project and hasattr(checked, "with_project_origin") and not checked.from_project:
                        checked = checked.with_project_origin(True)
                    peer_pins_by_cls[cls] = checked
                    checked_list.append(checked)
                peer_pins[name] = _merge_checked_pins(name, checked_list)
        try:
            _check_clocks(all_classes, effective_runtime.rtf)
        except ValueError as exc:
            if preset_spec is not None and not isinstance(exc, CatalogValueError):
                raise CatalogValueError(str(exc)) from exc
            raise
        # Fail missing optional recording extras before creating run dirs, claiming instances, or starting peers
        # (so ``clean=True`` never wipes a peer's stored parameters or mission before aborting).
        if sink is None and (effective_output.log or effective_output.view):
            from nexus_uav._src.logging import require_rerun

            require_rerun()
            for cls in all_classes:
                if callable(check := getattr(cls, "check_recording", None)):
                    check(log=effective_output.log, view=effective_output.view)
        # Build specs for purely component-required peers (not already declared in USD or preset)
        # with catalog vehicle metadata fallbacks applied before probing instances or constructing peers.
        pure_required_specs: list[tuple[str, PeerSpec]] = []
        seen_pure_cls: dict[type, PeerSpec] = {}
        for req_name, req_cls in required_peers.items():
            if req_name in required_declared:
                continue
            if req_cls not in seen_pure_cls:
                raw_spec = PeerSpec(f"required:{req_name}", req_name, req_cls, {})
                (enriched_spec,), req_meta_keys = _apply_vehicle_metadata(
                    [raw_spec], resolved.tested_config.vehicle_metadata
                )
                catalog_peer_keys |= req_meta_keys
                seen_pure_cls[req_cls] = enriched_spec
                pure_required_specs.append((req_name, enriched_spec))
        # Check host-execution trust for every active peer pin before creating run folders, claiming instances,
        # or starting any peer (so clean=True never wipes an earlier peer's store before aborting).
        for spec in (*declared, *(req_spec for _, req_spec in pure_required_specs)):
            if callable(check_trust := getattr(spec.cls, "check_launch_trust", None)):
                check_trust(peer_pins_by_cls.get(spec.cls), spec.kwargs)
        # Build instance-availability probes before creating run folders so invalid authored ports fail first.
        probes = [
            _instance_probe(spec, from_catalog=(spec.prim, spec.schema) in catalog_peer_keys)
            for spec in declared
            if getattr(spec.cls, "uses_instance", True)
        ]
        declared_classes = {spec.cls for spec in declared}
        for _, req_spec in pure_required_specs:
            if req_spec.cls in declared_classes or not getattr(req_spec.cls, "uses_instance", True):
                continue
            probes.append(_instance_probe(req_spec, from_catalog=(req_spec.prim, req_spec.schema) in catalog_peer_keys))
        # Every file the run writes lands in one folder: the recording and each peer's logs.
        logs = run_folder(run_dir)
        # The run numbers every address its peers use from one instance; with none, an autopilot started
        # elsewhere dials instance 0's.
        claim = instance.claim_instance(probes) if probes else None
        run_instance = claim.instance if claim is not None else 0
        effective_device = _effective_device(cfg)
        if resolved.tested_config.runtime.device != effective_device:
            resolved.tested_config.runtime = resolved.tested_config.runtime.model_copy(
                update={"device": effective_device}
            )
        base_ctx = BuildContext(
            stage=stage,
            run_instance=run_instance,
            run_dir=logs,
            cache_dir=resolved_cache,
            clean=effective_runtime.clean,
            pins=dict(peer_pins),
            files=tuple(run_files(usd, resolved.scene_usd_path)),
            vehicle_file=usd,
            scene_file=resolved.scene_usd_path,
            scene_start=resolved.tested_config.scene_start,
            device=effective_device,
        )
        resolved.tested_config.peers = {name: pin for name, pin in peer_pins.items() if pin is not None}
        resolved.tested_config.disabled_peers = disabled_names
        resolved.tested_config.declarations = [
            _declaration(spec) for spec in [*specs, *declared, *(req_spec for _, req_spec in pure_required_specs)]
        ]
        started: list = []
        links: list = []
        try:
            disabled_set = set(disabled_names)
            disabled_schemas_by_prim: dict[str, set[str]] = {}
            for spec in all_declared:
                if spec.cls.name in disabled_set:
                    disabled_schemas_by_prim.setdefault(spec.prim, set()).add(spec.schema)
            for (prim, schema), name in skipped_prims.items():
                if name in disabled_set:
                    disabled_schemas_by_prim.setdefault(prim, set()).add(schema)
            # Every serial link exists before any peer starts, so each end's path is a device when its peer opens it.
            try:
                links, ends = _serial_links(
                    declared,
                    read_serial_lines(stage_data),
                    disabled_schemas_by_prim=disabled_schemas_by_prim,
                )
            except ValueError as exc:
                if (preset_disabled or preset_peer_keys) and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise
            active_schemas_by_prim: dict[str, set[str]] = {}
            for spec in (*specs, *declared):
                active_schemas_by_prim.setdefault(spec.prim, set()).add(spec.schema)
            connections = _filter_active_connections(
                read_connections(stage_data),
                disabled_prims=disabled_prims,
                disabled_schemas_by_prim=disabled_schemas_by_prim,
                active_schemas_by_prim=active_schemas_by_prim,
            )
            # The build makes each peer before any starts, so a peer that fails its own check fails the run first.
            made = [
                _make_peer(
                    spec.cls,
                    base_ctx.for_prim(
                        spec.prim,
                        instance_name=spec.cls.name,
                        inputs=connections.get(spec.prim, {}),
                        serial=ends.get((spec.prim, spec.schema), {}),
                        pin=peer_pins_by_cls[spec.cls],
                        preset_kwargs=preset_kwarg_keys.get((spec.prim, spec.schema), frozenset()),
                    ),
                    spec.kwargs,
                    from_catalog=(spec.prim, spec.schema) in catalog_peer_keys,
                )
                for spec in standalone_declared
            ]
            declared_peers: dict[tuple[str, str], Any] = {
                (spec.prim, spec.schema): peer for spec, peer in zip(standalone_declared, made, strict=True)
            }
            needed: dict[str, Any] = {}
            pure_required_entries: list[tuple[str, Any]] = []
            pure_required_by_cls: dict[type, Any] = {}
            for name, cls in required_peers.items():
                if name in required_declared:
                    spec = required_declared[name]
                    spec_key = (spec.prim, spec.schema)
                    if spec_key not in declared_peers:
                        declared_peers[spec_key] = _make_peer(
                            spec.cls,
                            base_ctx.for_prim(
                                spec.prim,
                                instance_name=spec.cls.name,
                                inputs=connections.get(spec.prim, {}),
                                serial=ends.get(spec_key, {}),
                                pin=peer_pins_by_cls[spec.cls],
                                preset_kwargs=preset_kwarg_keys.get(spec_key, frozenset()),
                            ),
                            spec.kwargs,
                            from_catalog=spec_key in catalog_peer_keys,
                        )
                    needed[name] = declared_peers[spec_key]
                else:
                    if cls not in pure_required_by_cls:
                        req_spec = seen_pure_cls[cls]
                        peer = _make_peer(
                            req_spec.cls,
                            base_ctx.for_prim(
                                None, instance_name=req_spec.cls.name, pin=peer_pins_by_cls[req_spec.cls]
                            ),
                            dict(req_spec.kwargs),
                            from_catalog=(req_spec.prim, req_spec.schema) in catalog_peer_keys,
                        )
                        pure_required_by_cls[cls] = peer
                        pure_required_entries.append((req_spec.prim, peer))
                    needed[name] = pure_required_by_cls[cls]
            peer_entries: list[tuple[str, object]] = [
                *((spec.prim, declared_peers[(spec.prim, spec.schema)]) for spec in declared),
                *pure_required_entries,
            ]
            all_peer_specs = [*declared, *(req_spec for _, req_spec in pure_required_specs)]
            all_peer_objs = [
                *(declared_peers[(spec.prim, spec.schema)] for spec in declared),
                *(peer for _, peer in pure_required_entries),
            ]
            try:
                _check_unique_peers(all_peer_specs, all_peer_objs)
                _check_deferred_hooks(peer_entries)
                _check_peer_ports(peer_entries)
            except ValueError as exc:
                if (preset_spec is not None or catalog_peer_keys) and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise
            # Build physics and construct all components (scope roles plus sensors and elements) before starting
            # any peer so invalid vehicles, attributes, authored targets, or component-to-peer port conflicts
            # fail before any peer starts or clean=True wipes a peer's store.
            physics = build_physics(label, cfg, vehicle_usd)
            seedtree = SeedTree(cfg.get("seed", 42))
            role_ctx = base_ctx.with_model(physics.model) if physics is not None else base_ctx
            built = {
                role: [
                    _build_role_component(
                        spec,
                        role_ctx.for_prim(
                            spec.prim,
                            seed=seedtree.seed_for(spec.prim),
                            inputs=connections.get(spec.prim, {}),
                            preset_kwargs=controller_preset_kwarg_keys.get((spec.prim, spec.schema), frozenset()),
                        ),
                        from_preset=(spec.prim, spec.schema) in preset_controller_keys,
                    )
                    for spec in role_specs
                ]
                for role, role_specs in roles.items()
            }
            _check_connection_targets(connections, specs, declared, physics, stage)
            settings = resolved.tested_config.model_dump(mode="json")
            prims_map = {
                spec.prim: component
                for role, role_specs in roles.items()
                for spec, component in zip(role_specs, built[role], strict=True)
            }
            peer_inputs_map: dict[str, Any] = {}
            peers_per_prim: dict[str, list[PeerSpec]] = {}
            for spec in declared:
                peers_per_prim.setdefault(spec.prim, []).append(spec)
            for prim_path, prim_specs in peers_per_prim.items():
                if len(prim_specs) == 1:
                    only = prim_specs[0]
                    peer_inputs_map[prim_path] = declared_peers[(only.prim, only.schema)]
                elif prim_path in connections:
                    from pxr import Usd

                    schema_reg = Usd.SchemaRegistry()
                    owners: list[PeerSpec] = []
                    for candidate in prim_specs:
                        defn = schema_reg.FindAppliedAPIPrimDefinition(candidate.schema)
                        if defn is not None and any(
                            bool(defn.GetRelationshipDefinition(f"nexus:inputs:{sig}"))
                            for sig in connections[prim_path]
                        ):
                            owners.append(candidate)
                    if len(owners) == 1:
                        peer_inputs_map[prim_path] = declared_peers[(owners[0].prim, owners[0].schema)]
                    else:
                        names = ", ".join(s.schema for s in prim_specs)
                        raise ValueError(
                            f"{prim_path}: multiple peers ({names}) share one Scope with nexus:inputs:* connections; "
                            "place peers with wired inputs on separate Scopes"
                        )
            assembled = (
                assemble(
                    physics,
                    vehicle_usd,
                    cfg,
                    controllers=built["controller"],
                    rerun=False,
                    viewer=effective_output.view,
                    debug=effective_output.debug,
                    components=registry,
                    settings=settings,
                    record_to_rrd=str(logs / "nexus.rrd"),
                    sink=sink,
                    instance=run_instance,
                    specs=specs,
                    stage_data=stage_data,
                    build_ctx=base_ctx,
                    connections=connections,
                    seedtree=seedtree,
                )
                if physics is not None
                else None
            )
            wiring = (
                resolve_wiring(
                    assembled,
                    prims=prims_map,
                    peer_inputs=peer_inputs_map,
                    connections=connections,
                    physics=physics,
                )
                if assembled is not None
                else None
            )
            component_entries: list[tuple[str, object]] = [
                (spec.prim, component)
                for role, role_specs in roles.items()
                for spec, component in zip(role_specs, built[role], strict=True)
            ]
            if assembled is not None:
                component_entries.extend(
                    (prim, component) for prim, comps in assembled.prims.items() for component in comps
                )
            try:
                _check_peer_ports(peer_entries, components=component_entries)
            except ValueError as exc:
                if (preset_spec is not None or catalog_peer_keys) and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise
            # Required pass-one peers start before standalone declared pass-one peers so render stages populate first.
            # Pass-two peers keep their original USD declaration order, followed by purely required pass-two peers,
            # so SessionRunner delivers live sibling ports sequentially before calling start().
            started_pass1_ids: set[int] = set()
            for peer in needed.values():
                if not callable(getattr(peer, "set_peer_ports", None)) and id(peer) not in started_pass1_ids:
                    started_pass1_ids.add(id(peer))
                    _start(peer, started)
            for spec in standalone_declared:
                peer = declared_peers[(spec.prim, spec.schema)]
                if not callable(getattr(peer, "set_peer_ports", None)) and id(peer) not in started_pass1_ids:
                    started_pass1_ids.add(id(peer))
                    _start(peer, started)
            pass2: list[Any] = []
            pass2_ids: set[int] = set()
            for spec in declared:
                peer = declared_peers[(spec.prim, spec.schema)]
                if callable(getattr(peer, "set_peer_ports", None)) and id(peer) not in pass2_ids:
                    pass2_ids.add(id(peer))
                    pass2.append(peer)
            for _, peer in pure_required_entries:
                if callable(getattr(peer, "set_peer_ports", None)) and id(peer) not in pass2_ids:
                    pass2_ids.add(id(peer))
                    pass2.append(peer)
            # output.log/view → the Rerun sink, which writes the .rrd or serves :9876; neither → no recording.
            return build_loop(
                label,
                cfg,
                vehicle_usd=vehicle_usd,
                controllers=built["controller"],
                estimators=built["estimator"],
                guidances=built["guidance"],
                specs=specs,
                stage_data=stage_data,
                build_ctx=base_ctx,
                instance=run_instance,
                # The serial links close with the peers, and the run's instance stays held until the loop has stopped
                # every peer.
                peers=[*started, *links, *([claim] if claim is not None else [])],
                deferred_peers=pass2,
                peer_links=needed,
                peer_inputs=peer_inputs_map,
                connections=connections,
                prims=prims_map,
                rerun=sink is None and (effective_output.log or effective_output.view),
                viewer=effective_output.view,
                debug=effective_output.debug,
                sink=sink,
                preroll_timeout=preroll_timeout,
                exchange_timeout=effective_runtime.exchange_timeout,
                max_steps=effective_runtime.max_steps,
                # The viewer's Settings tab shows the tested-config receipt, "every input that affects the
                # simulation" per config.receipt, so a recording says what produced it.
                settings=settings,
                components=registry,
                record_to_rrd=str(logs / "nexus.rrd"),
                physics=physics,
                **({"assembly": assembled, "wiring": wiring} if assembled is not None else {}),
            )
        except BaseException:
            # The loop never took the peers over, so they stop here, and the instance is free again.
            _stop_all([*started, *links, *([claim] if claim is not None else [])])
            raise
    finally:
        # Release build-only stage references so OpenUSD doesn't cache live file-backed layers across runs.
        vehicle_usd.stage = None
        vehicle_usd.stage_data = None


def _freeze_port_value(value: Any) -> Any:
    """Return a deeply immutable view of port-map metadata matching ``SessionRunner``."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_port_value(v) for k, v in value.items()})
    return tuple(_freeze_port_value(v) for v in value) if isinstance(value, (list, tuple)) else value


def _freeze_sibling_ports(
    started_peers: Sequence[object],
    *,
    components: Sequence[object] = (),
) -> Mapping[str, Mapping[str, Any]]:
    """Collect a frozen snapshot of live and non-suppressed reserved ports for a pass-two peer."""
    comp_live: dict[str, dict[str, Any]] = {}
    for comp in components:
        ports_fn = getattr(comp, "ports", None)
        if callable(ports_fn) and isinstance(mapping := ports_fn(), Mapping):
            for key, entry in mapping.items():
                if isinstance(entry, Mapping):
                    comp_live[key] = dict(entry)
    peer_live: dict[str, dict[str, Any]] = {}
    suppressed: set[str] = set()
    for peer in started_peers:
        ports_fn = getattr(peer, "ports", None)
        if callable(ports_fn) and isinstance(mapping := ports_fn(), Mapping):
            suppressed.update(getattr(mapping, "_missing", ()))
            for key, entry in mapping.items():
                if isinstance(entry, Mapping):
                    peer_live[key] = dict(entry)
    merged: dict[str, dict[str, Any]] = {k: v for k, v in comp_live.items() if k not in suppressed}
    merged.update(peer_live)
    reserved: dict[str, dict[str, Any]] = {}
    for source in (*components, *started_peers):
        res_fn = getattr(source, "reserved_ports", None)
        if callable(res_fn) and isinstance(res := res_fn(), Mapping):
            for key, entry in res.items():
                if isinstance(entry, Mapping):
                    reserved[key] = dict(entry)
    for key, entry in reserved.items():
        if key not in merged and key not in suppressed:
            merged[key] = entry
    return _freeze_port_value(merged)


def _run_required(
    vehicle_usd,
    cfg: dict,
    *,
    components: Registry | None = None,
    stage_data=None,
    resolved: ResolvedLaunch | None = None,
    physics=None,
    build_sensors_flag: bool = False,
) -> tuple[list, dict, list]:
    """Shared implementation for :func:`required` and :func:`required_sensors`.

    Enforces the same peer disables, Universal Scene Description (USD) deactivation, pin checks,
    launch-trust preflight, clock checks, instance probing and locking, unique/deferred/port checks,
    and two-pass deferred startup lifecycle as :func:`build_from_launch`.
    """
    from nexus_uav._src.config.catalog import catalog_sources
    from nexus_uav._src.vehicle.sensors.declared import build_sensors, sensor_specs

    registry = components if components is not None else Registry()
    usd = vehicle_usd.cfg["usd_path"]
    cfg_cache = cfg.get("cache_dir") or vehicle_usd.cfg.get("cache_dir")
    data = (
        stage_data
        if stage_data is not None
        else read_stage(
            getattr(vehicle_usd, "stage_data", None) or getattr(vehicle_usd, "stage", None) or usd,
            cache_dir=cfg_cache,
        )
    )
    specs = [spec for spec in sensor_specs(data, registry) if spec.cls.requires]
    if not specs:
        return [], {}, []
    resolved_launch = resolved if resolved is not None else getattr(vehicle_usd, "resolved", None)
    schema_peers = peer_schemas()
    check_plugin_peer_aliases(schema_peers)
    req_peers = _required(specs, registry, schema_peers)
    launch_overrides: dict[str, str | None] = {}
    preset_spec: PresetSpec | None = None
    pin_layers: Sequence[Any]
    preset_name = ""
    preset_origin_kind: str | None = None
    preset_origin_name: str | None = None
    preset_peer_pins: Mapping[str, str] = {}
    pin_sources_override: Mapping[str, str] | None = None
    vehicle_metadata: Mapping[str, Any] = {}
    clean = False
    if resolved_launch is not None:
        launch_overrides = (
            LaunchConfig._check_peers(resolved_launch.effective_peers) if resolved_launch.effective_peers else {}
        )
        preset_spec = resolved_launch.preset_spec
        pin_layers = resolved_launch.pin_sources or resolved_launch.tested_config.catalogs
        preset_peer_pins = resolved_launch.preset_peer_pins
        preset_name = resolved_launch.tested_config.preset or ""
        preset_origin_kind = resolved_launch.preset_origin_kind
        preset_origin_name = resolved_launch.preset_origin_name
        pin_sources_override = resolved_launch.peer_pin_sources
        vehicle_metadata = resolved_launch.tested_config.vehicle_metadata
        clean = resolved_launch.tested_config.runtime.clean
    else:
        pin_layers = catalog_sources()

    launch_override_canonicals = {canonical_peer_name(k, schema_peers) for k in launch_overrides} | set(
        launch_overrides
    )
    preset_disabled = (
        {
            canonical_peer_name(name, schema_peers)
            for name, val in preset_spec.peers.items()
            if val is None
            and name not in launch_overrides
            and canonical_peer_name(name, schema_peers) not in launch_override_canonicals
        }
        if preset_spec is not None
        else set()
    )
    requested_disabled = (
        {canonical_peer_name(name, schema_peers) for name, ref in launch_overrides.items() if ref is None}
        | {name for name, ref in launch_overrides.items() if ref is None}
        | preset_disabled
    )

    # Match active USD peer declarations for required peers without importing unrelated declared peers.
    req_classes = set(req_peers.values())
    req_canonicals = {cls.name for cls in req_classes} | {canonical_peer_name(k, schema_peers) for k in req_peers}
    required_declared: dict[str, PeerSpec] = {}
    usd_declared_order: list[type] = []
    usd_declared_peer_names: set[str] = set()
    other_peer_schemas_by_prim: dict[str, set[str]] = {}
    for prim, schema, kwargs in read_declarations(data):
        if schema_roles(schema):
            continue
        canonical = canonical_peer_name(schema, schema_peers)
        if canonical != schema:
            usd_declared_peer_names.add(canonical)
        if canonical not in req_canonicals or canonical in requested_disabled:
            other_peer_schemas_by_prim.setdefault(prim, set()).add(schema)
            continue
        best_key = _best_peer_registry_key(schema, registry, schema_peers)
        if best_key is None:
            other_peer_schemas_by_prim.setdefault(prim, set()).add(schema)
            continue
        # Resolve active USD declarations by actual class identity so runtime rebinding never misclassifies a sibling.
        try:
            resolved_active = registry.resolve(best_key)
        except PluginImportError:
            resolved_active = None
        matched_req_cls = resolved_active if resolved_active in req_classes else None
        if matched_req_cls is None:
            other_peer_schemas_by_prim.setdefault(prim, set()).add(schema)
            continue
        spec = PeerSpec(prim, schema, matched_req_cls, kwargs)
        for req_key, req_cls in req_peers.items():
            if req_cls is matched_req_cls:
                if req_key in required_declared:
                    raise ValueError(
                        f"{prim}: duplicate {req_key!r} peer declaration, "
                        f"already declared by {required_declared[req_key].prim}"
                    )
                required_declared[req_key] = spec
        if matched_req_cls not in usd_declared_order:
            usd_declared_order.append(matched_req_cls)

    # Reject explicit or preset disables and USD active = false overrides on required peers before startup.
    for req_cls in req_peers.values():
        if req_cls.name in launch_overrides and launch_overrides[req_cls.name] is None:
            raise ValueError(f"cannot turn off required peer {req_cls.name!r}; a component in this run requires it")
        if req_cls.name in preset_disabled:
            raise CatalogValueError(
                f"cannot turn off required peer {req_cls.name!r}; a component in this run requires it"
            )
    deactivated_schemas = _deactivated_peer_schemas(data.stage, schema_peers)
    if deactivated_schemas:
        for req_key, req_cls in req_peers.items():
            if req_key in required_declared:
                continue
            req_canonical = canonical_peer_name(req_key, schema_peers)
            if _is_peer_deactivated(
                req_key,
                req_canonical,
                req_key,
                req_cls,
                deactivated_schemas,
                registry,
                schema_peers,
            ):
                raise CatalogValueError(
                    f"cannot deactivate required peer {req_cls.name!r} via active = false; "
                    "a component in this run requires it"
                )

    # Run catalog & plugin pin checks (including mixed plugin pins and preset ref collisions) before overrides.
    normalized_preset_pins = _check_catalog_pins(
        pin_layers,
        schema_peers,
        registry,
        extra_known=(*(cls.name for cls in req_classes), *usd_declared_peer_names),
        preset_pins=preset_peer_pins,
        preset_origin_kind=preset_origin_kind,
        preset_origin_name=preset_origin_name,
    )

    # Resolve pins, merge preset kwargs and vehicle metadata, and run launch-trust preflight before creating run_folder.
    resolved_pins: dict[type, Any] = {}
    req_specs_by_cls: dict[type, PeerSpec] = {}
    req_has_usd_prim: dict[type, bool] = {}
    preset_kwarg_keys: dict[tuple[str, str], frozenset[str]] = {}
    catalog_peer_keys: set[tuple[str, str]] = set()
    for name, cls in req_peers.items():
        if cls in resolved_pins:
            continue
        preset_pin: tuple[str, str, str, str | None] | None = None
        if cls.name in normalized_preset_pins and preset_origin_kind is not None:
            origin_label = f"plugin {preset_origin_name}" if preset_origin_kind == "plugin" else preset_origin_kind
            preset_pin = (
                normalized_preset_pins[cls.name],
                f"preset {preset_name} ({origin_label})",
                preset_origin_kind,
                preset_origin_name,
            )
        try:
            pin = _resolve_peer_pin(
                cls.name,
                pin_layers,
                launch_overrides,
                preset_pin=preset_pin,
                pin_sources_override=pin_sources_override,
            )
        except ValueError as exc:
            if resolved_launch is not None and not isinstance(exc, CatalogValueError):
                raise CatalogValueError(str(exc)) from exc
            raise
        if pin is not None:
            if not callable(getattr(cls, "check_pin", None)):
                err_cls = CatalogValueError if resolved_launch is not None else ValueError
                raise err_cls(f"peer {cls.name!r} does not accept pin overrides (got {pin.ref!r} from {pin.source})")
            try:
                checked = cls.check_pin(pin)
            except ValueError as exc:
                if resolved_launch is not None and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise
            if pin.from_project and hasattr(checked, "with_project_origin") and not checked.from_project:
                checked = checked.with_project_origin(True)
        else:
            checked = None

        if name in required_declared:
            base_spec = required_declared[name]
            has_usd_prim = True
        else:
            base_spec = PeerSpec(f"required:{name}", name, cls, {})
            has_usd_prim = False

        merged_kwargs = dict(base_spec.kwargs)
        spec_key = (base_spec.prim, base_spec.schema)
        if preset_spec is not None and preset_spec.peers:
            authored = authored_keywords(data.stage, base_spec.prim) if has_usd_prim else frozenset()
            for peer_name, peer_val in preset_spec.peers.items():
                if peer_val is None or not isinstance(peer_val, PresetPeer) or not peer_val.kwargs:
                    continue
                if canonical_peer_name(peer_name, schema_peers) not in req_canonicals:
                    continue
                best_key = _best_peer_registry_key(peer_name, registry, schema_peers)
                if best_key is None:
                    continue
                try:
                    resolved_preset_cls = registry.resolve(best_key)
                except PluginImportError:
                    resolved_preset_cls = None
                if resolved_preset_cls is not cls:
                    continue
                _check_preset_peer_kwargs(preset_name, peer_name, cls, peer_val.kwargs)
                applied_keys: set[str] = set()
                for k, v in peer_val.kwargs.items():
                    if k not in authored:
                        merged_kwargs[k] = v
                        applied_keys.add(k)
                if applied_keys:
                    preset_kwarg_keys[spec_key] = preset_kwarg_keys.get(spec_key, frozenset()) | frozenset(applied_keys)
                    catalog_peer_keys.add(spec_key)

        spec_with_preset = PeerSpec(base_spec.prim, base_spec.schema, cls, merged_kwargs)
        (enriched_spec,), meta_keys = _apply_vehicle_metadata([spec_with_preset], vehicle_metadata)
        catalog_peer_keys |= meta_keys
        if callable(check_trust := getattr(cls, "check_launch_trust", None)):
            check_trust(checked, enriched_spec.kwargs)
        resolved_pins[cls] = checked
        req_specs_by_cls[cls] = enriched_spec
        req_has_usd_prim[cls] = has_usd_prim

    # Reject distinct required peer implementations sharing one canonical name when checked pins disagree.
    checked_by_peer_name: dict[str, list[Any]] = {}
    for cls, checked in resolved_pins.items():
        if checked is not None:
            checked_by_peer_name.setdefault(cls.name, []).append(checked)
    for peer_name, checked_list in checked_by_peer_name.items():
        if len(checked_list) > 1:
            _merge_checked_pins(peer_name, checked_list)

    effective_rtf = float(
        cfg.get("physics", {}).get(
            "rtf",
            resolved_launch.tested_config.runtime.rtf if resolved_launch is not None else cfg.get("rtf", 0.0),
        )
    )
    try:
        _check_clocks(list(req_specs_by_cls), effective_rtf)
    except ValueError as exc:
        if preset_spec is not None and not isinstance(exc, CatalogValueError):
            raise CatalogValueError(str(exc)) from exc
        raise

    probes = [
        _instance_probe(spec, from_catalog=(spec.prim, spec.schema) in catalog_peer_keys)
        for spec in req_specs_by_cls.values()
        if getattr(spec.cls, "uses_instance", True)
    ]
    claim = instance.claim_instance(probes) if probes else None
    run_instance = claim.instance if claim is not None else 0
    started: list = []
    links: list = []
    needed: dict[str, Any] = {}
    built_sensors: list = []
    try:
        effective_cache = pathlib.Path(cfg_cache) if cfg_cache is not None else default_cache()
        effective_device = _effective_device(cfg)
        base_ctx = BuildContext(
            stage=data.stage,
            model=physics.model if physics is not None else None,
            run_instance=run_instance,
            run_dir=run_folder(),
            cache_dir=effective_cache,
            clean=clean,
            files=tuple(run_files(usd, cfg.get("scene_usd_path"))),
            vehicle_file=usd,
            scene_file=cfg.get("scene_usd_path"),
            scene_start=cfg.get("scene_start"),
            device=effective_device,
        )
        ordered_classes: list[type] = list(usd_declared_order)
        for cls in req_peers.values():
            if cls not in ordered_classes:
                ordered_classes.append(cls)
        usd_req_specs = [req_specs_by_cls[cls] for cls in ordered_classes if req_has_usd_prim[cls]]
        links, ends = _serial_links(
            usd_req_specs,
            read_serial_lines(data),
            disabled_schemas_by_prim=other_peer_schemas_by_prim,
        )
        active_schemas_by_prim: dict[str, set[str]] = {}
        for spec in (*specs, *usd_req_specs):
            active_schemas_by_prim.setdefault(spec.prim, set()).add(spec.schema)
        connections = _filter_active_connections(
            read_connections(data),
            disabled_prims=set(),
            disabled_schemas_by_prim=other_peer_schemas_by_prim,
            active_schemas_by_prim=active_schemas_by_prim,
        )
        made_by_cls: dict[type, Any] = {}
        made_specs: list[PeerSpec] = []
        made_peers: list[Any] = []
        peer_entries: list[tuple[str, Any]] = []
        for cls in ordered_classes:
            req_spec = req_specs_by_cls[cls]
            spec_key = (req_spec.prim, req_spec.schema)
            has_usd_prim = req_has_usd_prim[cls]
            prim_arg = req_spec.prim if has_usd_prim else None
            peer = _make_peer(
                cls,
                base_ctx.for_prim(
                    prim_arg,
                    instance_name=cls.name,
                    inputs=connections.get(req_spec.prim, {}) if has_usd_prim else {},
                    serial=ends.get(spec_key, {}) if has_usd_prim else {},
                    pin=resolved_pins[cls],
                    preset_kwargs=preset_kwarg_keys.get(spec_key, frozenset()),
                ),
                dict(req_spec.kwargs),
                from_catalog=spec_key in catalog_peer_keys,
            )
            made_by_cls[cls] = peer
            made_specs.append(req_spec)
            made_peers.append(peer)
            peer_entries.append((req_spec.prim, peer))
        for name, cls in req_peers.items():
            needed[name] = made_by_cls[cls]

        component_entries: list[tuple[str, object]] = []
        if build_sensors_flag:
            sensor_ctx = BuildContext(
                stage=data.stage,
                model=physics.model,
                run_instance=run_instance,
                cache_dir=effective_cache,
                vehicle_file=usd,
                device=effective_device,
            )
            built_sensors = build_sensors(specs, build_ctx=sensor_ctx, seedtree=SeedTree(cfg.get("seed", 42)))
            component_entries = [(spec.prim, sensor) for spec, sensor in zip(specs, built_sensors, strict=True)]

        def _check_ports_checked(live: set[int] | frozenset[int] = frozenset()) -> None:
            try:
                _check_peer_ports(peer_entries, components=component_entries, live_ids=live)
            except ValueError as exc:
                if (preset_spec is not None or catalog_peer_keys) and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise

        try:
            _check_unique_peers(made_specs, made_peers)
            _check_deferred_hooks(peer_entries)
        except ValueError as exc:
            if (preset_spec is not None or catalog_peer_keys) and not isinstance(exc, CatalogValueError):
                raise CatalogValueError(str(exc)) from exc
            raise
        _check_ports_checked()

        pass1 = [peer for peer in made_peers if not callable(getattr(peer, "set_peer_ports", None))]
        pass2 = [peer for peer in made_peers if callable(getattr(peer, "set_peer_ports", None))]
        live_ids: set[int] = set()
        for peer in pass1:
            _start(peer, started)
            live_ids.add(id(peer))
            _check_ports_checked(live_ids)
        for peer in pass2:
            live_peers = [p for p in started if id(p) in live_ids]
            snapshot = _freeze_sibling_ports(live_peers, components=built_sensors)
            # Track peer before set_peer_ports so failure stops resources acquired before start() and stops pass-two first.
            started.insert(0, peer)
            peer.set_peer_ports(snapshot)
            # Check static/reserved ports plus already-started peers only; never call ports() on unstarted dynamic peers.
            _check_ports_checked(live_ids)
            try:
                peer.start()
            except RunError:
                raise
            except Exception as exc:
                peer_label = getattr(peer, "name", None) or type(peer).__name__
                raise RunError(f"the {peer_label} peer couldn't start: {exc}") from exc
            live_ids.add(id(peer))
            _check_ports_checked(live_ids)
    except BaseException:
        _stop_all([*started, *links, *([claim] if claim is not None else [])])
        raise
    started.extend(links)
    if claim is not None:
        # Append the instance claim last so forward teardown stops every peer and serial link before releasing the lock.
        started.append(claim)
    return built_sensors, needed, started


def required(
    vehicle_usd,
    cfg: dict,
    *,
    components: Registry | None = None,
    stage_data=None,
    resolved: ResolvedLaunch | None = None,
) -> tuple[dict, list]:
    """What the vehicle's sensors require by name, made and started once as :func:`build_from_launch` does, such
    as the render stage the RTX sensors require, for an assembly that builds its own loop.

    The assembly hands the loop the first value as its ``links`` and the second among its ``peers``, which the
    loop stops when the run ends. The examples build through the one builder once #35 lands, and this goes.

    Args:
        vehicle_usd: The vehicle's ``VehicleUsd``, whose file declares the sensors.
        cfg: The scenario config, carrying the resolved scene and its start.
        components: The registry that resolves the vehicle's schemas and the names a class requires; ``None`` takes
            the install's.
        stage_data: Optional pre-parsed :class:`~nexus_uav._src.usd.reader.StageData` for single-pass reuse.
        resolved: Optional :class:`~nexus_uav._src.config.ResolvedLaunch` supplying loaded catalog pin sources,
            selected preset peer pins, launch overrides, and vehicle metadata; defaults to
            ``getattr(vehicle_usd, "resolved", None)``.

    Returns:
        What the sensors require, by name, and what the run started, to stop with it; both empty for a vehicle
        whose sensors require nothing.

    Raises:
        RunError: What a class requires couldn't start; the message names it and its error.
    """
    _, needed, started = _run_required(
        vehicle_usd,
        cfg,
        components=components,
        stage_data=stage_data,
        resolved=resolved,
    )
    return needed, started


def required_sensors(
    physics,
    vehicle_usd,
    cfg: dict,
    *,
    components: Registry | None = None,
    resolved: ResolvedLaunch | None = None,
) -> tuple[list, dict, list]:
    """The sensors the vehicle declares whose class requires something by name, built over `physics`'s model, and
    what they require, made and started by :func:`required`, for an example assembly that builds its own sensors.

    Returns:
        The sensors, then what :func:`required` returns.

    Raises:
        RunError: What a class requires couldn't start; the message names it and its error.
    """
    return _run_required(
        vehicle_usd,
        cfg,
        components=components,
        resolved=resolved,
        physics=physics,
        build_sensors_flag=True,
    )


def _schema_input_signals(schema_name: str, schema_reg: Any) -> set[str]:
    """Return the signal names declared as ``nexus:inputs:<signal>`` relationships by *schema_name*."""
    defn = schema_reg.FindAppliedAPIPrimDefinition(schema_name)
    if defn is None:
        return set()
    return {
        name.removeprefix("nexus:inputs:")
        for name in defn.GetPropertyNames()
        if name.startswith("nexus:inputs:") and bool(defn.GetRelationshipDefinition(name))
    }


def _filter_active_connections(
    raw_connections: Mapping[str, dict[str, list[str]]],
    *,
    disabled_prims: set[str],
    disabled_schemas_by_prim: Mapping[str, set[str]],
    active_schemas_by_prim: Mapping[str, set[str]],
) -> dict[str, dict[str, list[str]]]:
    """Drop connections owned strictly by turned-off peer schemas, including on Scopes shared with active peers."""
    if not raw_connections:
        return {}
    schema_reg = None
    filtered: dict[str, dict[str, list[str]]] = {}
    for prim, inputs in raw_connections.items():
        if prim in disabled_prims:
            continue
        disabled_schemas = disabled_schemas_by_prim.get(prim)
        if not disabled_schemas:
            filtered[prim] = inputs
            continue
        if schema_reg is None:
            from pxr import Usd

            schema_reg = Usd.SchemaRegistry()
        disabled_signals: set[str] = set()
        for schema in disabled_schemas:
            disabled_signals.update(_schema_input_signals(schema, schema_reg))
        active_signals: set[str] = set()
        for schema in active_schemas_by_prim.get(prim, ()):
            active_signals.update(_schema_input_signals(schema, schema_reg))
        dropped = disabled_signals - active_signals
        kept = {sig: targets for sig, targets in inputs.items() if sig not in dropped}
        if kept:
            filtered[prim] = kept
    return filtered


def _apply_peer_overrides(
    declared: list[PeerSpec],
    required_peers: dict[str, type],
    overrides: dict[str, str | None],
    *,
    skipped_prims: dict[tuple[str, str], str] | None = None,
    preset_only_overrides: set[str] | None = None,
) -> tuple[list[PeerSpec], set[str], list[str], dict[str, str | None]]:
    """Revalidate ``launch.peers`` overrides and drop declared peers turned off before launch."""
    if not overrides:
        return declared, set(), [], {}
    cleaned = LaunchConfig._check_peers(overrides)
    skipped = skipped_prims or {}
    preset_only = preset_only_overrides or set()
    declared_names = {spec.cls.name for spec in declared} | set(skipped.values())
    required_names = {cls.name for cls in required_peers.values()}
    pinnable_names = {
        cls.name
        for cls in [*(spec.cls for spec in declared), *required_peers.values()]
        if callable(getattr(cls, "check_pin", None))
    }
    available = sorted(declared_names | required_names)
    disabled_names: list[str] = []
    for name, ref in sorted(cleaned.items()):
        err_cls: type[ValueError] = CatalogValueError if name in preset_only else ValueError
        if name not in declared_names and name not in required_names:
            known = ", ".join(available) if available else "none"
            raise err_cls(f"unknown peer {name!r} in peers; this vehicle's peers are: {known}")
        if ref is None:
            if name in required_names or name not in declared_names:
                raise err_cls(f"cannot disable required peer {name!r}; only declared peers can be disabled")
            disabled_names.append(name)
        elif name not in pinnable_names:
            raise err_cls(f"peer {name!r} does not accept pin overrides")
    disabled_set = set(disabled_names)
    active = [spec for spec in declared if spec.cls.name not in disabled_set]
    active_prims = {spec.prim for spec in active}
    candidate_disabled_prims = {spec.prim for spec in declared if spec.cls.name in disabled_set} | {
        prim for (prim, _schema), name in skipped.items() if name in disabled_set
    }
    disabled_prims = {prim for prim in candidate_disabled_prims if prim not in active_prims}
    return active, disabled_prims, disabled_names, cleaned


def _resolve_preset_controllers(
    preset_name: str,
    preset_spec: PresetSpec,
    stage: Any,
    registry: Registry,
    existing_specs: list[ComponentSpec],
) -> tuple[list[ComponentSpec], list[ComponentSpec], dict[tuple[str, str], frozenset[str]]]:
    """Resolve ``preset_spec.controllers`` into existing spec updates, synthesized specs, and preset kwarg keys."""
    default = stage.GetDefaultPrim()
    root = str(default.GetPath()) if (default and default.IsValid()) else ""
    updated = list(existing_specs)
    added: list[ComponentSpec] = []
    preset_kwarg_keys: dict[tuple[str, str], frozenset[str]] = {}
    resolved_entries: list[tuple[int, Any, type]] = []
    class_counts: dict[type, int] = {}
    for idx, ctrl in enumerate(preset_spec.controllers):
        cls = registry.resolve(ctrl.name)
        if cls is None:
            raise CatalogValueError(
                f"preset {preset_name!r}: unknown controller {ctrl.name!r}; "
                "register it in Registry or NexusPlugin.components"
            )
        if is_peer(cls):
            raise CatalogValueError(
                f"preset {preset_name!r}: controller {ctrl.name!r} resolves to peer {cls.__name__}, "
                "expected a controller component"
            )
        stated = schema_roles(ctrl.name)
        if len(stated) > 1:
            raise CatalogValueError(
                f"preset {preset_name!r}: controller {ctrl.name!r} states {len(stated)} roles, "
                f"{' and '.join(stated)}; a component schema states one"
            )
        if stated and stated[0] != "controller":
            raise CatalogValueError(
                f"preset {preset_name!r}: controller {ctrl.name!r} has role {stated[0]!r}, expected 'controller'"
            )
        resolved_entries.append((idx, ctrl, cls))
        class_counts[cls] = class_counts.get(cls, 0) + 1

    for idx, ctrl, cls in resolved_entries:
        matching_indices = [
            i
            for i, spec in enumerate(updated)
            if spec.role == "controller" and (spec.schema == ctrl.name or spec.cls is cls)
        ]
        if matching_indices:
            if len(matching_indices) > 1 or class_counts[cls] > 1:
                prims = ", ".join(updated[i].prim for i in matching_indices)
                raise CatalogValueError(
                    f"preset {preset_name!r}: ambiguous controller {ctrl.name!r} ({cls.__name__}): "
                    f"preset lists {class_counts[cls]} entry/entries while vehicle already declares "
                    f"{len(matching_indices)} matching controller prim(s) ({prims})"
                )
            matched_idx = matching_indices[0]
            if ctrl.kwargs:
                existing = updated[matched_idx]
                authored = authored_keywords(stage, existing.prim)
                merged_kwargs = dict(existing.kwargs)
                applied_keys: set[str] = set()
                for k, v in ctrl.kwargs.items():
                    if k not in authored:
                        merged_kwargs[k] = v
                        applied_keys.add(k)
                updated[matched_idx] = ComponentSpec(
                    existing.prim, existing.schema, existing.cls, merged_kwargs, existing.role
                )
                if applied_keys:
                    key = (existing.prim, existing.schema)
                    preset_kwarg_keys[key] = preset_kwarg_keys.get(key, frozenset()) | frozenset(applied_keys)
            continue
        prim = f"{root}/PresetController_{idx}" if root else f"/PresetController_{idx}"
        added.append(ComponentSpec(prim, ctrl.name, cls, dict(ctrl.kwargs), "controller"))
        if ctrl.kwargs:
            preset_kwarg_keys[(prim, ctrl.name)] = frozenset(ctrl.kwargs)
    return updated, added, preset_kwarg_keys


def _best_peer_registry_key(
    peer_name: str,
    registry: Registry,
    schema_peers: Mapping[str, tuple[str, str]],
) -> str | None:
    """Return the highest-tier registry key answering *peer_name* across itself, its canonical name, and sibling schemas."""
    canonical = canonical_peer_name(peer_name, schema_peers)
    candidates: list[str] = [peer_name]
    if canonical not in candidates:
        candidates.append(canonical)
    for schema, (p_name, _) in schema_peers.items():
        if p_name == canonical and schema not in candidates:
            candidates.append(schema)
    best_tier = -1
    best_key: str | None = None
    for key in candidates:
        tier = registry.source_tier(key)
        if tier > best_tier:
            best_tier = tier
            best_key = key
    return best_key


def _resolve_preset_peer_key(
    peer_name: str,
    registry: Registry,
    schema_peers: Mapping[str, tuple[str, str]],
) -> tuple[str, type] | None:
    """Resolve *peer_name* across itself, its canonical peer name, and sibling schemas by precedence tier.

    Prefer *peer_name* on ties (matching :func:`resolve_declarations`) so an explicitly named schema
    implementation wins without importing a same-tier canonical alias.
    """
    best_key = _best_peer_registry_key(peer_name, registry, schema_peers)
    if best_key is None:
        return None
    cls = registry.resolve(best_key)
    return (best_key, cls) if cls is not None else None


def _check_preset_disabled_peers(
    preset_name: str,
    preset_spec: PresetSpec,
    registry: Registry,
    schema_peers: Mapping[str, tuple[str, str]],
    declared_peer_names: set[str],
    required_peer_names: set[str],
) -> None:
    """Check every turned-off peer key in ``preset_spec.peers`` without importing peer modules."""
    known_peer_keys: set[str] = (
        merged_peer_names(schema_peers)
        | set(pins.shipped())
        | set(BUNDLED_PLUGIN.peers)
        | {key for loaded in discover_plugins() for key in loaded.plugin.peers}
        | declared_peer_names
        | required_peer_names
    )
    for schema, (p_name, _) in schema_peers.items():
        if not schema_roles(schema) and (schema in registry or (bool(p_name) and p_name in registry)):
            known_peer_keys.add(schema)
            if p_name:
                known_peer_keys.add(p_name)
    for raw_name, peer_val in preset_spec.peers.items():
        if peer_val is not None:
            continue
        canonical = canonical_peer_name(raw_name, schema_peers)
        if raw_name in known_peer_keys or canonical in known_peer_keys:
            continue
        if schema_roles(raw_name):
            raise CatalogValueError(
                f"preset {preset_name!r}: peer {raw_name!r} is a component schema, expected a Peer class"
            )
        resolved_entry = _resolve_preset_peer_key(raw_name, registry, schema_peers)
        if resolved_entry is None:
            raise CatalogValueError(
                f"preset {preset_name!r}: unknown peer {raw_name!r}; register it in Registry or NexusPlugin.peers"
            )
        _, peer_cls = resolved_entry
        if not is_peer(peer_cls):
            raise CatalogValueError(
                f"preset {preset_name!r}: peer {raw_name!r} resolves to {peer_cls.__name__}, expected a Peer class"
            )


def _deactivated_peer_schemas(stage: Any, schema_peers: Mapping[str, tuple[str, str]]) -> set[str]:
    """Return peer API schema names on defined prims explicitly deactivated via ``active = false``.

    When any defined non-abstract prim is inactive, reactivates it on an isolated anonymous probe
    stage layered over ``stage``'s root layer (preserving its ``Ar.ResolverContext``) so OpenUSD
    composes referenced, payloaded, variant, and nested descendants beneath inactive ancestors
    without mutating ``stage``.
    """
    from pxr import Ar, Sdf, Usd

    inactive_roots: list[Any] = []
    deactivated: set[str] = set()
    for prim in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if prim.IsActive() or prim.IsAbstract() or not prim.IsDefined():
            continue
        for schema in prim.GetAppliedSchemas():
            if schema in schema_peers:
                deactivated.add(schema)
        if not prim.IsInstanceProxy():
            inactive_roots.append(prim.GetPath())
    if not inactive_roots:
        return deactivated

    probe_layer = Sdf.Layer.CreateAnonymous(".usda")
    session_layer = stage.GetSessionLayer()
    if session_layer is not None and not session_layer.empty:
        probe_layer.subLayerPaths.append(session_layer.identifier)
    probe_layer.subLayerPaths.append(stage.GetRootLayer().identifier)

    def _activate(prim_path: Any) -> None:
        spec = Sdf.CreatePrimInLayer(probe_layer, prim_path)
        spec.specifier = Sdf.SpecifierOver
        spec.active = True

    reactivated: set[Any] = set()
    for path in inactive_roots:
        if not path.IsAbsoluteRootPath():
            _activate(path)
            reactivated.add(path)

    resolver_ctx = stage.GetPathResolverContext()
    with Ar.ResolverContextBinder(resolver_ctx):
        probe_stage = Usd.Stage.Open(probe_layer, resolver_ctx, Usd.Stage.LoadAll)
        while True:
            newly_found: list[Any] = []
            for root_path in inactive_roots:
                probe_root = probe_stage.GetPrimAtPath(root_path)
                if not probe_root or not probe_root.IsValid():
                    continue
                for desc in Usd.PrimRange(probe_root, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
                    if not desc.IsActive() and not desc.IsAbstract() and desc.IsDefined():
                        dpath = desc.GetPath()
                        if dpath not in reactivated and not desc.IsInstanceProxy():
                            newly_found.append(dpath)
            if not newly_found:
                break
            for dpath in newly_found:
                _activate(dpath)
                reactivated.add(dpath)

        for root_path in inactive_roots:
            probe_root = probe_stage.GetPrimAtPath(root_path)
            if not probe_root or not probe_root.IsValid():
                continue
            for desc in Usd.PrimRange(probe_root, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
                if desc.IsAbstract() or not desc.IsDefined():
                    continue
                for schema in desc.GetAppliedSchemas():
                    if schema in schema_peers:
                        deactivated.add(schema)
    return deactivated


def _peek_loaded_target(target: object) -> type | None:
    """Return the class object when *target* is already a class or lives in an already-imported module's static dict."""
    if isinstance(target, type):
        return target
    if not isinstance(target, str) or ":" not in target:
        return None
    mod_name, attr_path = target.split(":", 1)
    obj: Any = sys.modules.get(mod_name)
    if obj is None:
        return None
    for part in attr_path.split("."):
        if isinstance(obj, ModuleType):
            obj = obj.__dict__.get(part)
        else:
            try:
                obj = inspect.getattr_static(obj, part)
            except AttributeError:
                return None
        if obj is None:
            return None
    return obj if isinstance(obj, type) else None


def _locate_module_source(mod_name: str) -> tuple[pathlib.Path, bool] | None:
    """Locate *mod_name*'s Python source file on disk without importing *mod_name* or any unloaded parent package."""
    parts = [part for part in mod_name.split(".") if part]
    if not parts:
        return None
    search_roots: list[pathlib.Path] | None = None
    remaining: list[str] = parts
    for depth in range(len(parts) - 1, 0, -1):
        parent_name = ".".join(parts[:depth])
        parent_mod = sys.modules.get(parent_name)
        parent_paths = parent_mod.__dict__.get("__path__") if isinstance(parent_mod, ModuleType) else None
        if parent_paths is not None:
            search_roots = [pathlib.Path(entry) for entry in parent_paths if isinstance(entry, (str, os.PathLike))]
            remaining = parts[depth:]
            break
    if search_roots is None:
        search_roots = [pathlib.Path(entry or ".") for entry in sys.path if isinstance(entry, (str, os.PathLike))]
    for root in search_roots:
        parent_dir = root.joinpath(*remaining[:-1]) if len(remaining) > 1 else root
        if not parent_dir.is_dir():
            continue
        pkg_init = parent_dir / remaining[-1] / "__init__.py"
        if pkg_init.is_file():
            return pkg_init, True
        mod_file = parent_dir / f"{remaining[-1]}.py"
        if mod_file.is_file():
            return mod_file, False
    return None


def _resolve_relative_module(current_mod: str, is_package: bool, level: int, target_mod: str | None) -> str | None:
    """Resolve a Python ``from ... import`` module path statically against *current_mod*."""
    if level == 0:
        return target_mod
    pkg_parts = current_mod.split(".") if is_package else current_mod.split(".")[:-1]
    if level > len(pkg_parts):
        return None
    base_parts = pkg_parts[: len(pkg_parts) - (level - 1)]
    tail_parts = target_mod.split(".") if target_mod else []
    combined = [*base_parts, *tail_parts]
    return ".".join(combined) if combined else None


def _ast_dotted_name(node: ast.AST) -> list[str] | None:
    """Return dotted identifier segments for a simple ``Name`` or nested ``Attribute`` expression."""
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    parts.append(cur.id)
    parts.reverse()
    return parts


def _merge_checked_pins(name: str, checked_list: list[Any]) -> Any:
    """Merge checked pins across implementations sharing canonical peer *name*, rejecting disagreements."""
    if len(checked_list) == 1:
        return checked_list[0]
    first_checked = checked_list[0]
    first_ref = getattr(first_checked, "ref", None)
    merged_commit = getattr(first_checked, "commit", None)
    merged_artifacts: dict[str, str] = {}
    for checked in checked_list:
        if getattr(checked, "ref", None) != first_ref:
            raise CatalogValueError(
                f"peer {name!r}: distinct implementations disagree on pin ref "
                f"({first_ref!r} and {getattr(checked, 'ref', None)!r})"
            )
        checked_commit = getattr(checked, "commit", None)
        if checked_commit is not None:
            if merged_commit is not None and merged_commit != checked_commit:
                raise CatalogValueError(
                    f"peer {name!r}: distinct implementations disagree on pin commit "
                    f"({merged_commit!r} and {checked_commit!r})"
                )
            merged_commit = checked_commit
        for art_key, art_val in (getattr(checked, "artifacts", None) or {}).items():
            if art_key in merged_artifacts and merged_artifacts[art_key] != art_val:
                raise CatalogValueError(f"peer {name!r}: distinct implementations disagree on pin artifact {art_key!r}")
            merged_artifacts[art_key] = art_val
    if hasattr(first_checked, "model_copy"):
        updates: dict[str, Any] = {}
        if merged_artifacts:
            updates["artifacts"] = merged_artifacts
        if merged_commit != getattr(first_checked, "commit", None):
            updates["commit"] = merged_commit
        return first_checked.model_copy(update=updates) if updates else first_checked
    return first_checked


def _resolve_maybe_relative_module(
    raw_mod: str,
    *,
    current_mod: str | None = None,
    is_package: bool = False,
) -> str | None:
    """Resolve an absolute or leading-dot relative module string statically against *current_mod*."""
    if not raw_mod:
        return None
    if not raw_mod.startswith("."):
        return raw_mod
    if not current_mod:
        return None
    stripped = raw_mod.lstrip(".")
    level = len(raw_mod) - len(stripped)
    return _resolve_relative_module(current_mod, is_package, level, stripped or None)


def _is_valid_dotted_ident(text: str) -> bool:
    """Return whether *text* is a non-empty dot-separated sequence of Python identifiers."""
    return bool(text) and all(part.isidentifier() for part in text.split("."))


def _parse_lazy_export_entry(
    key: str,
    raw: object,
    *,
    current_mod: str | None = None,
    is_package: bool = False,
) -> tuple[str, str] | None:
    """Decode one static lazy-export mapping entry (``(mod, attr)``, ``"mod:attr"``, or ``"mod"``)."""
    if isinstance(raw, tuple) and len(raw) == 2 and all(isinstance(part, str) and part for part in raw):
        mod = _resolve_maybe_relative_module(raw[0], current_mod=current_mod, is_package=is_package)
        if mod and _is_valid_dotted_ident(mod) and _is_valid_dotted_ident(raw[1]):
            return (mod, raw[1])
        return None
    if isinstance(raw, str) and raw:
        if ":" in raw:
            raw_mod, attr = raw.split(":", 1)
            mod = _resolve_maybe_relative_module(raw_mod, current_mod=current_mod, is_package=is_package)
            if mod and _is_valid_dotted_ident(mod) and _is_valid_dotted_ident(attr):
                return (mod, attr)
            return None
        mod = _resolve_maybe_relative_module(raw, current_mod=current_mod, is_package=is_package)
        if (
            mod
            and _is_valid_dotted_ident(mod)
            and (raw.startswith(".") or "." in raw or mod in sys.modules or _locate_module_source(mod) is not None)
        ):
            return (mod, key)
    return None


def _ast_lazy_exports(
    dict_node: ast.Dict,
    *,
    current_mod: str | None = None,
    is_package: bool = False,
) -> dict[str, tuple[str, str]]:
    """Extract static string-literal lazy export mappings from an ``ast.Dict`` without executing code."""
    entries: dict[str, tuple[str, str]] = {}
    for key_node, val_node in zip(dict_node.keys, dict_node.values, strict=True):
        if not (isinstance(key_node, ast.Constant) and isinstance(key_node.value, str) and key_node.value):
            continue
        key = key_node.value
        parsed: tuple[str, str] | None = None
        if isinstance(val_node, ast.Tuple) and len(val_node.elts) == 2:
            if all(isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value for elt in val_node.elts):
                parsed = _parse_lazy_export_entry(
                    key,
                    (val_node.elts[0].value, val_node.elts[1].value),  # type: ignore[union-attr]
                    current_mod=current_mod,
                    is_package=is_package,
                )
        elif isinstance(val_node, ast.Constant) and isinstance(val_node.value, str) and val_node.value:
            parsed = _parse_lazy_export_entry(key, val_node.value, current_mod=current_mod, is_package=is_package)
        if parsed is not None:
            entries[key] = parsed
    return entries


def _ast_referenced_mapping_names(fn: ast.FunctionDef, param_name: str) -> list[str]:
    """Return module-level mapping variable names indexed or queried with *param_name* inside *fn*."""
    found: list[str] = []
    for node in ast.walk(fn):
        candidate: str | None = None
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and isinstance(node.slice, ast.Name)
            and node.slice.id == param_name
        ):
            candidate = node.value.id
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == param_name
        ):
            candidate = node.func.value.id
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == param_name
            and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and isinstance(node.comparators[0], ast.Name)
        ):
            candidate = node.comparators[0].id
        if candidate is not None and candidate not in found:
            found.append(candidate)
    return found


def _ast_match_param_condition(test: ast.expr, param_name: str, attr_name: str) -> bool | None:
    """Check a simple ``name == 'X'`` / ``name != 'X'`` / ``name in (...)`` condition statically."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = _ast_match_param_condition(test.operand, param_name, attr_name)
        return None if inner is None else (not inner)
    if isinstance(test, ast.BoolOp):
        vals = [_ast_match_param_condition(v, param_name, attr_name) for v in test.values]
        if isinstance(test.op, ast.Or):
            if any(v is True for v in vals):
                return True
            return False if all(v is False for v in vals) else None
        if isinstance(test.op, ast.And):
            if any(v is False for v in vals):
                return False
            return True if all(v is True for v in vals) else None
        return None
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return None
    op = test.ops[0]
    left, right = test.left, test.comparators[0]
    if isinstance(op, (ast.Eq, ast.NotEq)):
        const_val: str | None = None
        if (
            isinstance(left, ast.Name)
            and left.id == param_name
            and isinstance(right, ast.Constant)
            and isinstance(right.value, str)
        ):
            const_val = right.value
        elif (
            isinstance(right, ast.Name)
            and right.id == param_name
            and isinstance(left, ast.Constant)
            and isinstance(left.value, str)
        ):
            const_val = left.value
        if const_val is None:
            return None
        eq = attr_name == const_val
        return eq if isinstance(op, ast.Eq) else (not eq)
    if isinstance(op, (ast.In, ast.NotIn)) and isinstance(left, ast.Name) and left.id == param_name:
        if isinstance(right, (ast.Tuple, ast.List, ast.Set)) and all(
            isinstance(elt, ast.Constant) and isinstance(elt.value, str) for elt in right.elts
        ):
            present = attr_name in {elt.value for elt in right.elts}  # type: ignore[union-attr]
            return present if isinstance(op, ast.In) else (not present)
    return None


def _ast_import_module_call(
    call: ast.Call,
    *,
    current_mod: str,
    is_package: bool,
) -> str | None:
    """Resolve ``importlib.import_module('mod')`` or ``import_module('.sub', __package__)`` statically."""
    func = call.func
    is_imp = (isinstance(func, ast.Name) and func.id == "import_module") or (
        isinstance(func, ast.Attribute) and func.attr == "import_module"
    )
    if not is_imp or not call.args:
        return None
    first = call.args[0]
    if not (isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value):
        return None
    return _resolve_maybe_relative_module(first.value, current_mod=current_mod, is_package=is_package)


def _ast_resolve_expr(
    expr: ast.expr | None,
    *,
    param_name: str,
    attr_name: str,
    current_mod: str,
    is_package: bool,
    sym_bindings: Mapping[str, tuple[str, str] | None],
    mod_bindings: Mapping[str, str],
) -> tuple[str, str] | None:
    """Resolve a simple returned or assigned expression inside ``def __getattr__`` statically."""
    if expr is None:
        return None
    if isinstance(expr, ast.Name):
        return sym_bindings.get(expr.id)
    if isinstance(expr, ast.Call):
        # Match getattr(mod_expr, "Attr") or getattr(mod_expr, param_name).
        if isinstance(expr.func, ast.Name) and expr.func.id == "getattr" and len(expr.args) >= 2:
            target_obj, attr_arg = expr.args[0], expr.args[1]
            resolved_attr: str | None = None
            if isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str) and attr_arg.value:
                resolved_attr = attr_arg.value
            elif isinstance(attr_arg, ast.Name) and attr_arg.id == param_name:
                resolved_attr = attr_name
            if resolved_attr is not None:
                mod: str | None = None
                if isinstance(target_obj, ast.Call):
                    mod = _ast_import_module_call(target_obj, current_mod=current_mod, is_package=is_package)
                elif isinstance(target_obj, ast.Name):
                    mod = mod_bindings.get(target_obj.id)
                if mod is not None:
                    return (mod, resolved_attr)
        return None
    if isinstance(expr, ast.Attribute):
        # Match importlib.import_module("...").Attr directly.
        if isinstance(expr.value, ast.Call):
            mod = _ast_import_module_call(expr.value, current_mod=current_mod, is_package=is_package)
            if mod is not None:
                return (mod, expr.attr)
        parts = _ast_dotted_name(expr)
        if parts is not None:
            root = parts[0]
            if root in mod_bindings:
                mod_prefix = mod_bindings[root]
                idx = 1
                while idx < len(parts) - 1:
                    cand_mod = f"{mod_prefix}.{parts[idx]}"
                    if cand_mod in sys.modules or _locate_module_source(cand_mod) is not None:
                        mod_prefix = cand_mod
                        idx += 1
                    else:
                        break
                return (mod_prefix, ".".join(parts[idx:]))
            if root in sym_bindings and sym_bindings[root] is not None:
                t_mod, t_attr = sym_bindings[root]
                return (t_mod, f"{t_attr}.{'.'.join(parts[1:])}")
    return None


def _ast_eval_getattr_body(
    stmts: Sequence[ast.stmt],
    *,
    param_name: str,
    attr_name: str,
    current_mod: str,
    is_package: bool,
    sym_bindings: dict[str, tuple[str, str] | None],
    mod_bindings: dict[str, str],
) -> tuple[bool, tuple[str, str] | None]:
    """Trace statements inside ``def __getattr__`` for *attr_name*, returning ``(terminated, resolved_target)``."""
    for node in stmts:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    mod_bindings[alias.asname] = alias.name
                    sym_bindings.pop(alias.asname, None)
                else:
                    top = alias.name.split(".", 1)[0]
                    mod_bindings[top] = top
                    sym_bindings.pop(top, None)
        elif isinstance(node, ast.ImportFrom):
            src_mod = _resolve_relative_module(current_mod, is_package, node.level, node.module)
            if not src_mod:
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                sub_mod = f"{src_mod}.{alias.name}"
                if sub_mod in sys.modules or _locate_module_source(sub_mod) is not None:
                    mod_bindings[bound] = sub_mod
                else:
                    mod_bindings.pop(bound, None)
                sym_bindings[bound] = (src_mod, alias.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            imp_mod = (
                _ast_import_module_call(node.value, current_mod=current_mod, is_package=is_package)
                if isinstance(node.value, ast.Call)
                else None
            )
            rhs = (
                None
                if imp_mod is not None
                else _ast_resolve_expr(
                    node.value,
                    param_name=param_name,
                    attr_name=attr_name,
                    current_mod=current_mod,
                    is_package=is_package,
                    sym_bindings=sym_bindings,
                    mod_bindings=mod_bindings,
                )
            )
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    if imp_mod is not None:
                        mod_bindings[tgt.id] = imp_mod
                        sym_bindings.pop(tgt.id, None)
                    else:
                        mod_bindings.pop(tgt.id, None)
                        sym_bindings[tgt.id] = rhs
        elif isinstance(node, ast.If):
            cond = _ast_match_param_condition(node.test, param_name, attr_name)
            if cond is True:
                terminated, found = _ast_eval_getattr_body(
                    node.body,
                    param_name=param_name,
                    attr_name=attr_name,
                    current_mod=current_mod,
                    is_package=is_package,
                    sym_bindings=sym_bindings,
                    mod_bindings=mod_bindings,
                )
                if terminated:
                    return True, found
            elif cond is False and node.orelse:
                terminated, found = _ast_eval_getattr_body(
                    node.orelse,
                    param_name=param_name,
                    attr_name=attr_name,
                    current_mod=current_mod,
                    is_package=is_package,
                    sym_bindings=sym_bindings,
                    mod_bindings=mod_bindings,
                )
                if terminated:
                    return True, found
        elif isinstance(node, ast.Match) and isinstance(node.subject, ast.Name) and node.subject.id == param_name:
            for case in node.cases:
                if case.guard is None and _ast_match_case_matches(case.pattern, attr_name):
                    terminated, found = _ast_eval_getattr_body(
                        case.body,
                        param_name=param_name,
                        attr_name=attr_name,
                        current_mod=current_mod,
                        is_package=is_package,
                        sym_bindings=sym_bindings,
                        mod_bindings=mod_bindings,
                    )
                    if terminated:
                        return True, found
                    break
        elif isinstance(node, ast.Return):
            return True, _ast_resolve_expr(
                node.value,
                param_name=param_name,
                attr_name=attr_name,
                current_mod=current_mod,
                is_package=is_package,
                sym_bindings=sym_bindings,
                mod_bindings=mod_bindings,
            )
        elif isinstance(node, ast.Raise):
            return True, None
    return False, None


def _ast_match_case_matches(pattern: ast.pattern, attr_name: str) -> bool:
    """Return whether a ``match name:`` case pattern matches string literal *attr_name*."""
    if isinstance(pattern, ast.MatchValue):
        return isinstance(pattern.value, ast.Constant) and pattern.value.value == attr_name
    if isinstance(pattern, ast.MatchOr):
        return any(_ast_match_case_matches(sub, attr_name) for sub in pattern.patterns)
    return False


def _ast_extract_dict_literal(
    value: ast.expr | None,
    *,
    current_mod: str,
    is_package: bool,
) -> dict[str, tuple[str, str]]:
    """Extract lazy-export entries from an ``ast.Dict`` or single-dict wrapper call such as ``MappingProxyType({...})``."""
    dict_node: ast.Dict | None = None
    if isinstance(value, ast.Dict):
        dict_node = value
    elif isinstance(value, ast.Call) and len(value.args) == 1 and isinstance(value.args[0], ast.Dict):
        dict_node = value.args[0]
    if dict_node is None:
        return {}
    return _ast_lazy_exports(dict_node, current_mod=current_mod, is_package=is_package)


def _ast_getattr_reexport(
    fn: ast.FunctionDef,
    attr_name: str,
    *,
    current_mod: str,
    is_package: bool,
    top_dicts: Mapping[str, Mapping[str, tuple[str, str]]],
    sym_bindings: Mapping[str, tuple[str, str] | None],
    mod_bindings: Mapping[str, str],
    loaded_mod: ModuleType | None = None,
) -> tuple[str, str] | None:
    """Inspect a module's Python Enhancement Proposal (PEP) 562 ``def __getattr__(name)`` statically without running code."""
    if not fn.args.args:
        return None
    param_name = fn.args.args[0].arg
    local_dicts: dict[str, Mapping[str, tuple[str, str]]] = dict(top_dicts)
    for node in ast.walk(fn):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            parsed_local = _ast_extract_dict_literal(node.value, current_mod=current_mod, is_package=is_package)
            if parsed_local:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Name):
                        local_dicts[tgt.id] = parsed_local
    # Pattern A: any mapping table indexed or queried with param_name inside __getattr__.
    for table_name in _ast_referenced_mapping_names(fn, param_name):
        if loaded_mod is not None:
            rt_table = loaded_mod.__dict__.get(table_name)
            if isinstance(rt_table, Mapping) and attr_name in rt_table:
                parsed = _parse_lazy_export_entry(
                    attr_name, rt_table[attr_name], current_mod=current_mod, is_package=is_package
                )
                if parsed is not None:
                    return parsed
        if table_name in local_dicts and attr_name in local_dicts[table_name]:
            return local_dicts[table_name][attr_name]
    # Pattern B: conditional if/elif or match branches inside __getattr__.
    _, resolved = _ast_eval_getattr_body(
        fn.body,
        param_name=param_name,
        attr_name=attr_name,
        current_mod=current_mod,
        is_package=is_package,
        sym_bindings=dict(sym_bindings),
        mod_bindings=dict(mod_bindings),
    )
    return resolved


def _ast_reexport_step(
    source_path: pathlib.Path,
    current_mod: str,
    is_package: bool,
    attr_path: str,
    *,
    loaded_mod: ModuleType | None = None,
) -> tuple[str, str] | None:
    """Follow one static re-export or PEP 562 ``__getattr__`` hop for *attr_path* without running code."""
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return None
    sym_bindings: dict[str, tuple[str, str] | None] = {}
    mod_bindings: dict[str, str] = {}
    top_dicts: dict[str, dict[str, tuple[str, str]]] = {}
    local_classes: set[str] = set()
    getattr_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            local_classes.add(node.name)
            sym_bindings[node.name] = None
            mod_bindings.pop(node.name, None)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                getattr_fn = node
            local_classes.discard(node.name)
            sym_bindings[node.name] = None
            mod_bindings.pop(node.name, None)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    mod_bindings[alias.asname] = alias.name
                    sym_bindings.pop(alias.asname, None)
                    local_classes.discard(alias.asname)
                else:
                    top = alias.name.split(".", 1)[0]
                    mod_bindings[top] = top
                    sym_bindings.pop(top, None)
                    local_classes.discard(top)
        elif isinstance(node, ast.ImportFrom):
            src_mod = _resolve_relative_module(current_mod, is_package, node.level, node.module)
            if not src_mod:
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                local_classes.discard(bound)
                sub_mod = f"{src_mod}.{alias.name}"
                if sub_mod in sys.modules or _locate_module_source(sub_mod) is not None:
                    mod_bindings[bound] = sub_mod
                else:
                    mod_bindings.pop(bound, None)
                sym_bindings[bound] = (src_mod, alias.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            parsed_dict = _ast_extract_dict_literal(node.value, current_mod=current_mod, is_package=is_package)
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    if parsed_dict:
                        top_dicts[tgt.id] = parsed_dict
                    else:
                        top_dicts.pop(tgt.id, None)
            rhs: tuple[str, str] | None = None
            if node.value is not None and (parts := _ast_dotted_name(node.value)) is not None:
                root = parts[0]
                if len(parts) == 1:
                    if root in sym_bindings and sym_bindings[root] is not None:
                        rhs = sym_bindings[root]
                    elif root in local_classes:
                        rhs = (current_mod, root)
                elif root in mod_bindings:
                    # Walk longest module prefix so both `import a.b; X = a.b.C` and `import a.b as b; X = b.C` resolve.
                    mod_prefix = mod_bindings[root]
                    idx = 1
                    while idx < len(parts) - 1:
                        cand_mod = f"{mod_prefix}.{parts[idx]}"
                        if cand_mod in sys.modules or _locate_module_source(cand_mod) is not None:
                            mod_prefix = cand_mod
                            idx += 1
                        else:
                            break
                    rhs = (mod_prefix, ".".join(parts[idx:]))
                elif root in sym_bindings and sym_bindings[root] is not None:
                    t_mod, t_attr = sym_bindings[root]
                    rhs = (t_mod, f"{t_attr}.{'.'.join(parts[1:])}")
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    local_classes.discard(tgt.id)
                    mod_bindings.pop(tgt.id, None)
                    sym_bindings[tgt.id] = rhs

    head, dot, tail = attr_path.partition(".")
    if dot:
        if head in mod_bindings:
            return (mod_bindings[head], tail)
        resolved_head = sym_bindings.get(head)
        if resolved_head is None and head not in sym_bindings and getattr_fn is not None:
            resolved_head = _ast_getattr_reexport(
                getattr_fn,
                head,
                current_mod=current_mod,
                is_package=is_package,
                top_dicts=top_dicts,
                sym_bindings=sym_bindings,
                mod_bindings=mod_bindings,
                loaded_mod=loaded_mod,
            )
        if resolved_head is not None:
            return (resolved_head[0], f"{resolved_head[1]}.{tail}")
        return None
    if head in sym_bindings:
        return sym_bindings[head]
    if getattr_fn is not None:
        return _ast_getattr_reexport(
            getattr_fn,
            head,
            current_mod=current_mod,
            is_package=is_package,
            top_dicts=top_dicts,
            sym_bindings=sym_bindings,
            mod_bindings=mod_bindings,
            loaded_mod=loaded_mod,
        )
    return None


def _canonical_target_coords(target: object) -> tuple[str, str] | None:
    """Return ``(module, qualname)`` for a class or lazy ``module:Symbol`` target without executing unloaded modules."""
    if isinstance(target, type):
        return (target.__module__, target.__qualname__)
    if not isinstance(target, str) or ":" not in target:
        return None
    mod_name, attr_path = target.split(":", 1)
    seen: set[tuple[str, str]] = set()
    for _ in range(8):
        if (mod_name, attr_path) in seen:
            break
        seen.add((mod_name, attr_path))
        loaded = _peek_loaded_target(f"{mod_name}:{attr_path}")
        if loaded is not None:
            return (loaded.__module__, loaded.__qualname__)
        loaded_mod = sys.modules.get(mod_name)
        if loaded_mod is not None:
            if not isinstance(loaded_mod, ModuleType):
                break
            raw_file = loaded_mod.__dict__.get("__file__")
            if not isinstance(raw_file, (str, os.PathLike)):
                break
            source_path = pathlib.Path(raw_file)
            if source_path.suffix != ".py" or not source_path.is_file():
                break
            is_pkg = "__path__" in loaded_mod.__dict__ or source_path.name == "__init__.py"
            step = _ast_reexport_step(source_path, mod_name, is_pkg, attr_path, loaded_mod=loaded_mod)
            if step is None:
                break
            mod_name, attr_path = step
            continue
        found = _locate_module_source(mod_name)
        if found is None:
            break
        source_path, is_pkg = found
        step = _ast_reexport_step(source_path, mod_name, is_pkg, attr_path)
        if step is None:
            break
        mod_name, attr_path = step
    return (mod_name, attr_path)


def _targets_match(target_a: object, target_b: object) -> bool:
    """Return whether two registry targets resolve to one class without executing unloaded modules."""
    if target_a is None or target_b is None:
        return False
    if target_a is target_b or target_a == target_b:
        return True
    cls_a = _peek_loaded_target(target_a)
    cls_b = _peek_loaded_target(target_b)
    if cls_a is not None and cls_b is not None:
        return cls_a is cls_b
    coords_a = _canonical_target_coords(target_a)
    coords_b = _canonical_target_coords(target_b)
    return coords_a is not None and coords_a == coords_b


def _is_peer_deactivated(
    peer_name: str,
    canonical: str,
    peer_schema: str,
    peer_cls: type,
    deactivated_schemas: set[str],
    registry: Registry,
    schema_peers: Mapping[str, tuple[str, str]],
) -> bool:
    """Return whether a USD override deactivated a Scope matching *peer_cls* without importing inactive siblings."""
    if not deactivated_schemas:
        return False
    if peer_schema in deactivated_schemas or peer_name in deactivated_schemas:
        return True
    active_key = _best_peer_registry_key(peer_name, registry, schema_peers)
    for deact_schema in deactivated_schemas:
        if canonical_peer_name(deact_schema, schema_peers) != canonical:
            continue
        deact_key = _best_peer_registry_key(deact_schema, registry, schema_peers)
        if deact_key is None:
            continue
        if deact_key == active_key or deact_key == peer_schema:
            return True
        if _targets_match(registry.peek_target(deact_key), peer_cls):
            return True
    return False


def _is_unambiguously_deactivated_before_import(
    peer_name: str,
    canonical: str,
    deactivated_schemas: set[str],
    declared: Sequence[PeerSpec],
    registry: Registry,
    schema_peers: Mapping[str, tuple[str, str]],
) -> bool:
    """Return whether *peer_name* matches a deactivated USD Scope without importing its peer module.

    Returns ``False`` if any active peer declaration in *declared* matches *peer_name* or *canonical*
    so preset defaults still apply to active Scopes alongside an inactive sibling.
    """
    if not deactivated_schemas:
        return False
    if any(
        spec.schema == peer_name
        or spec.cls.name == canonical
        or canonical_peer_name(spec.schema, schema_peers) == canonical
        for spec in declared
    ):
        return False
    if peer_name in deactivated_schemas:
        return True
    active_key = _best_peer_registry_key(peer_name, registry, schema_peers)
    if active_key is None:
        return False
    active_target = registry.peek_target(active_key)
    for deact_schema in deactivated_schemas:
        if canonical_peer_name(deact_schema, schema_peers) != canonical:
            continue
        deact_key = _best_peer_registry_key(deact_schema, registry, schema_peers)
        if deact_key is None:
            continue
        if deact_key == active_key or _targets_match(registry.peek_target(deact_key), active_target):
            return True
    return False


def _check_preset_peer_kwargs(
    preset_name: str,
    peer_name: str,
    peer_cls: type,
    preset_kwargs: Mapping[str, Any],
) -> None:
    """Reject restricted or unsupported preset keywords for ``peer_cls`` before instance claim or startup."""
    if not preset_kwargs:
        return
    forbidden = _PRESET_FORBIDDEN_PEER_KWARGS | frozenset(getattr(peer_cls, "preset_forbidden_kwargs", ()))
    blocked = sorted(forbidden & set(preset_kwargs))
    if blocked:
        raise CatalogValueError(
            f"preset {preset_name!r}: peer {peer_name!r} can't set restricted keyword(s) "
            f"{', '.join(repr(k) for k in blocked)}"
        )
    allowed = peer_allowed_attrs(peer_cls)
    if allowed is not None:
        preset_allowed = allowed - forbidden
        unknown = sorted(set(preset_kwargs) - preset_allowed)
        if unknown:
            bad = ", ".join(repr(k) for k in unknown)
            if preset_allowed:
                supported = ", ".join(repr(k) for k in sorted(preset_allowed))
                raise CatalogValueError(
                    f"preset {preset_name!r}: peer {peer_name!r} received unsupported keyword(s) {bad}; "
                    f"supported keywords: {supported}"
                )
            raise CatalogValueError(
                f"preset {preset_name!r}: peer {peer_name!r} accepts no configuration keywords, got {bad}"
            )


def _resolve_preset_peers(
    preset_name: str,
    preset_spec: PresetSpec,
    stage: Any,
    registry: Registry,
    schema_peers: Mapping[str, tuple[str, str]],
    existing_declared: list[PeerSpec],
    requested_disabled: set[str],
    skipped_prims: dict[tuple[str, str], str],
    *,
    deactivated_schemas: set[str] | None = None,
    explicit_enabled: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[PeerSpec], dict[tuple[str, str], frozenset[str]]]:
    """Resolve ``preset_spec.peers`` without duplicating USD-declared peers and forwarding ``kwargs``.

    Explicitly authored Universal Scene Description (USD) layer attributes (such as replay overrides)
    always take precedence over preset peer ``kwargs``. Applies preset defaults to every matching
    USD declaration independently of Scope order, and skips synthesizing a peer whose Scope a
    stronger USD layer explicitly turned off with ``active = false``. Returns
    ``(declared_peers, preset_kwarg_keys)``.
    """
    default = stage.GetDefaultPrim()
    root = str(default.GetPath()) if (default and default.IsValid()) else ""
    declared = list(existing_declared)
    preset_kwarg_keys: dict[tuple[str, str], frozenset[str]] = {}
    deactivated = _deactivated_peer_schemas(stage, schema_peers) if deactivated_schemas is None else deactivated_schemas
    for peer_name, peer_val in preset_spec.peers.items():
        canonical = canonical_peer_name(peer_name, schema_peers)
        if peer_val is None and canonical not in explicit_enabled and peer_name not in explicit_enabled:
            continue
        if canonical in requested_disabled or peer_name in requested_disabled:
            prim = f"{root}/PresetPeer_{canonical}" if root else f"/PresetPeer_{canonical}"
            skipped_prims.setdefault((prim, canonical), canonical)
            continue
        preset_kwargs = dict(peer_val.kwargs) if isinstance(peer_val, PresetPeer) else {}
        if _is_unambiguously_deactivated_before_import(
            peer_name, canonical, deactivated, declared, registry, schema_peers
        ):
            blocked = sorted(_PRESET_FORBIDDEN_PEER_KWARGS & set(preset_kwargs))
            if blocked:
                raise CatalogValueError(
                    f"preset {preset_name!r}: peer {peer_name!r} can't set restricted keyword(s) "
                    f"{', '.join(repr(k) for k in blocked)}"
                )
            continue
        resolved_entry = _resolve_preset_peer_key(peer_name, registry, schema_peers)
        if resolved_entry is None:
            raise CatalogValueError(
                f"preset {preset_name!r}: unknown peer {peer_name!r}; register it in Registry or NexusPlugin.peers"
            )
        peer_schema, peer_cls = resolved_entry
        if not is_peer(peer_cls):
            raise CatalogValueError(
                f"preset {preset_name!r}: peer {peer_name!r} resolves to {peer_cls.__name__}, expected a Peer class"
            )
        _check_direct_peer_key(
            peer_schema,
            peer_cls,
            schema_peers,
            where=f"preset {preset_name!r}: peer {peer_name!r}",
            requested_canonical=canonical,
            require_canonical_match=(
                isinstance(peer_val, str) or (isinstance(peer_val, PresetPeer) and peer_val.ref is not None)
            ),
            error_cls=CatalogValueError,
        )
        matched_indices = [i for i, spec in enumerate(declared) if spec.cls is peer_cls or spec.schema == peer_schema]
        if matched_indices:
            for matched_idx in matched_indices:
                existing = declared[matched_idx]
                existing_tier = max(registry.source_tier(existing.schema), registry.source_tier(existing.cls.name))
                eff_cls = peer_cls if registry.source_tier(peer_schema) > existing_tier else existing.cls
                _check_preset_peer_kwargs(preset_name, peer_name, eff_cls, preset_kwargs)
                authored = authored_keywords(stage, existing.prim)
                merged_kwargs = dict(existing.kwargs)
                applied_keys: set[str] = set()
                for k, v in preset_kwargs.items():
                    if k not in authored:
                        merged_kwargs[k] = v
                        applied_keys.add(k)
                if eff_cls is not existing.cls or applied_keys:
                    declared[matched_idx] = PeerSpec(existing.prim, existing.schema, eff_cls, merged_kwargs)
                if applied_keys:
                    spec_key = (existing.prim, existing.schema)
                    preset_kwarg_keys[spec_key] = preset_kwarg_keys.get(spec_key, frozenset()) | frozenset(applied_keys)
            continue
        _check_preset_peer_kwargs(preset_name, peer_name, peer_cls, preset_kwargs)
        if _is_peer_deactivated(peer_name, canonical, peer_schema, peer_cls, deactivated, registry, schema_peers):
            continue
        prim = f"{root}/PresetPeer_{peer_cls.name}" if root else f"/PresetPeer_{peer_cls.name}"
        declared.append(PeerSpec(prim, peer_schema, peer_cls, dict(preset_kwargs)))
        if preset_kwargs:
            preset_kwarg_keys[(prim, peer_schema)] = frozenset(preset_kwargs)
    return declared, preset_kwarg_keys


def _apply_vehicle_metadata(
    declared: list[PeerSpec],
    vehicle_metadata: Mapping[str, Any],
) -> tuple[list[PeerSpec], set[tuple[str, str]]]:
    """Fill unset peer keyword arguments from catalog ``vehicle_metadata`` via each peer's ``vehicle_metadata_kwargs``."""
    if not vehicle_metadata:
        return declared, set()
    out: list[PeerSpec] = []
    changed_keys: set[tuple[str, str]] = set()
    for spec in declared:
        meta_map = getattr(spec.cls, "vehicle_metadata_kwargs", None)
        if not isinstance(meta_map, Mapping) or not meta_map:
            out.append(spec)
            continue
        kwargs = dict(spec.kwargs)
        changed = False
        for meta_key, kw_name in meta_map.items():
            if meta_key in vehicle_metadata and vehicle_metadata[meta_key] is not None:
                if kw_name not in kwargs or kwargs[kw_name] in (None, ""):
                    kwargs[kw_name] = vehicle_metadata[meta_key]
                    changed = True
        if changed:
            changed_keys.add((spec.prim, spec.schema))
            out.append(PeerSpec(spec.prim, spec.schema, spec.cls, kwargs))
        else:
            out.append(spec)
    return out, changed_keys


def _check_catalog_pins(
    pin_layers: Sequence[Any],
    schema_peers: Mapping[str, tuple[str, str]],
    registry: Registry,
    *,
    extra_known: Sequence[str] | set[str] | tuple[str, ...] = (),
    preset_pins: Mapping[str, str] | None = None,
    preset_origin_kind: str | None = None,
    preset_origin_name: str | None = None,
) -> dict[str, str]:
    """Check catalog and preset peer pin entries and return canonicalized ``preset_pins``."""
    registered = merged_peer_names(schema_peers) | {
        peer for schema, (peer, _) in schema_peers.items() if schema in registry or (bool(peer) and peer in registry)
    }
    known_peers = sorted({*pins.shipped(), *registered, *extra_known})
    normalized_preset_pins = {
        canonical_peer_name(peer_key, schema_peers): ref for peer_key, ref in (preset_pins or {}).items()
    }
    try:
        pins.check(
            pin_layers,
            known_peers,
            preset_pins=normalized_preset_pins,
            preset_origin_kind=preset_origin_kind,
            preset_origin_name=preset_origin_name,
        )
    except ValueError as exc:
        if not isinstance(exc, CatalogValueError):
            raise CatalogValueError(str(exc)) from exc
        raise
    return normalized_preset_pins


def _resolve_peer_pin(
    name: str,
    layers,
    overrides: dict[str, str | None],
    *,
    preset_pin: tuple[str, str, str] | tuple[str, str, str, str | None] | None = None,
    pin_sources_override: Mapping[str, str] | None = None,
) -> PeerPin | None:
    """Resolve peer ``name``'s pin, giving an explicit ``launch.peers`` ref precedence over env vars and catalogs."""
    if name in overrides and (ref := overrides[name]) is not None:
        source = (pin_sources_override or {}).get(name, "launch")
        return PeerPin(ref=ref.strip(), source=source)
    return pins.resolve(name, layers, preset_pin=preset_pin)


def _required(
    specs: list[ComponentSpec],
    registry: Registry,
    schema_peers: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, type]:
    """Each peer a declared component's class requires, by the name it requires it by, to the class that answers
    that name, resolving canonical peer names and schema aliases by registry precedence tier.

    Raises:
        ValueError: No class answers a name a class requires; the message names the class and the name.
    """
    resolved_schema_peers = peer_schemas() if schema_peers is None else schema_peers
    required: dict[str, type] = {}
    for spec in specs:
        for name in getattr(spec.cls, "requires", ()):
            resolved = _resolve_preset_peer_key(name, registry, resolved_schema_peers)
            if resolved is None:
                raise ValueError(
                    f"{spec.prim}: {spec.cls.__name__} requires the peer {name!r}, and no class claims it; map it "
                    "with register or a NexusPlugin entry point"
                )
            resolved_key, cls = resolved
            _check_direct_peer_key(
                resolved_key,
                cls,
                resolved_schema_peers,
                where=f"{spec.prim}: {spec.cls.__name__} requires peer {name!r}",
                requested_canonical=canonical_peer_name(name, resolved_schema_peers),
            )
            required[name] = cls
    return dict(sorted(required.items()))


def _schema_claims_serial(schema_name: str, line: str, schema_reg: Any, open_serial: set[str]) -> bool:
    """Return whether *schema_name* declares ``nexus:serial:<line>`` or accepts open serial relationships."""
    if schema_name in open_serial:
        return True
    defn = schema_reg.FindAppliedAPIPrimDefinition(schema_name)
    return defn is not None and bool(defn.GetRelationshipDefinition(f"nexus:serial:{line}"))


def _serial_links(
    declared: list[PeerSpec],
    lines: dict[str, dict[str, str]],
    *,
    disabled_schemas_by_prim: Mapping[str, set[str]] | None = None,
) -> tuple[list[SerialLink], dict[tuple[str, str], dict[str, str]]]:
    """One serial link per line a declared peer's prim wires, `lines` by prim as :func:`read_serial_lines` reads
    them, and each peer's ends by ``(prim, schema)``: ``ends[(prim, schema)][line]`` is the path of the end of
    the peer whose schema owns `line`, and ``ends[(target, target_schema)][name]`` the path of the other peer's
    end, by the name of the prim that wires it.

    Checks every line before it makes any link, so a line the build rejects leaks no device.

    Raises:
        ValueError: A line targets a prim that declares no other peer this run starts, two lines reach one peer
            from prims of one name, or a serial line is ambiguous across two or more active peers on one Scope;
            the message names the prim and the line.
    """
    peers_by_prim: dict[str, list[PeerSpec]] = {}
    for spec in declared:
        peers_by_prim.setdefault(spec.prim, []).append(spec)
    schema_reg = None
    open_serial: set[str] = set()
    wanted: list[tuple[PeerSpec, str, PeerSpec]] = []
    taken: dict[tuple[str, str], str] = {}  # the line that named an end of `target` `name`
    disabled_map = disabled_schemas_by_prim or {}
    for prim, prim_specs in peers_by_prim.items():
        prim_lines = lines.get(prim)
        if not prim_lines:
            continue
        disabled_here = disabled_map.get(prim)
        for line, target in sorted(prim_lines.items()):
            if len(prim_specs) == 1 and not disabled_here:
                owner = prim_specs[0]
            else:
                if schema_reg is None:
                    from pxr import Plug, Usd

                    schema_reg = Usd.SchemaRegistry()
                    open_serial = {
                        info["schemaIdentifier"]
                        for plugin in Plug.Registry().GetAllPlugins()
                        for info in (plugin.metadata.get("Types") or {}).values()
                        if info.get("nexusOpenSerial")
                    }
                owners = [s for s in prim_specs if _schema_claims_serial(s.schema, line, schema_reg, open_serial)]
                if len(owners) > 1:
                    names = ", ".join(s.schema for s in owners)
                    raise ValueError(
                        f"{prim}: nexus:serial:{line} is ambiguous across multiple active peers ({names}) "
                        "sharing one Scope; place serial peers on separate Scopes"
                    )
                if not owners:
                    if disabled_here and any(
                        _schema_claims_serial(s, line, schema_reg, open_serial) for s in disabled_here
                    ):
                        continue
                    if len(prim_specs) == 1:
                        owner = prim_specs[0]
                    else:
                        names = ", ".join(s.schema for s in prim_specs)
                        raise ValueError(
                            f"{prim}: nexus:serial:{line} is ambiguous across multiple active peers ({names}) "
                            "sharing one Scope; place serial peers on separate Scopes"
                        )
                else:
                    owner = owners[0]
            if target not in peers_by_prim or target == prim:
                raise ValueError(
                    f"{prim}: nexus:serial:{line} targets {target}, which declares no other peer this run starts"
                )
            target_specs = peers_by_prim[target]
            if len(target_specs) > 1:
                names = ", ".join(s.schema for s in target_specs)
                raise ValueError(
                    f"{prim}: nexus:serial:{line} targets {target}, which declares multiple active peers ({names}); "
                    "place serial targets on a Scope of their own"
                )
            name = prim.rsplit("/", 1)[-1]
            if (target, name) in taken:
                raise ValueError(
                    f"{prim}: nexus:serial:{line} and {taken[target, name]} both reach {target} from a prim "
                    f"named {name}, so {target} can't tell their ends apart"
                )
            taken[target, name] = f"{prim}.nexus:serial:{line}"
            wanted.append((owner, line, target_specs[0]))
    links: list[SerialLink] = []
    ends: dict[tuple[str, str], dict[str, str]] = {}
    for owner, line, target_owner in wanted:
        link = SerialLink(f"{owner.prim}.nexus:serial:{line}", link_name=line)
        links.append(link)
        ends.setdefault((owner.prim, owner.schema), {})[line] = link.ends[0]
        ends.setdefault((target_owner.prim, target_owner.schema), {})[owner.prim.rsplit("/", 1)[-1]] = link.ends[1]
    return links, ends


def _check_direct_peer_key(
    resolved_key: str,
    peer_cls: type,
    schema_peers: Mapping[str, tuple[str, str]],
    *,
    where: str,
    requested_canonical: str | None = None,
    require_canonical_match: bool = False,
    error_cls: type[ValueError] = ValueError,
) -> None:
    """Reject a peer class whose ``name`` disagrees with its direct registry key or schema ``nexusPeer``."""
    class_name = getattr(peer_cls, "name", None)
    entry = schema_peers.get(resolved_key)
    if entry is not None:
        schema_peer, plugin = entry
        if class_name != schema_peer:
            raise error_cls(
                f"{where}: {resolved_key} in plugin {plugin!r} declares nexusPeer {schema_peer!r}, "
                f"but {peer_cls.__name__}.name is {class_name!r}"
            )
        return
    from pxr import Usd

    is_usd_schema = Usd.SchemaRegistry().FindAppliedAPIPrimDefinition(resolved_key) is not None
    if not is_usd_schema:
        if class_name != resolved_key:
            raise error_cls(
                f"{where}: registered peer key {resolved_key!r} resolves to {peer_cls.__name__} whose name is "
                f"{class_name!r}; register it under {class_name!r} or a USD schema declaring nexusPeer={class_name!r}"
            )
        if requested_canonical is not None and class_name != requested_canonical:
            raise error_cls(
                f"{where}: requested peer {requested_canonical!r} resolves to {peer_cls.__name__} whose name is "
                f"{class_name!r}"
            )
    elif require_canonical_match and requested_canonical is not None and class_name != requested_canonical:
        raise error_cls(
            f"{where}: USD schema {resolved_key!r} declares no nexusPeer matching {peer_cls.__name__}.name "
            f"({class_name!r}); reference the peer by {class_name!r} or declare nexusPeer in plugInfo.json"
        )


def _check_peer_names(declared: Sequence[PeerSpec], schema_peers: Mapping[str, tuple[str, str]]) -> None:
    """Fail before any peer starts when a declared peer's class ``name`` disagrees with its schema or direct key.

    Raises:
        ValueError: A declared peer schema states an invalid ``nexusPeer`` in its plugin's ``plugInfo.json``,
            its resolved class's ``name`` differs from ``nexusPeer``, or a direct non-schema registration key
            differs from the peer class's ``name``; the message names the prim, the schema or key, and both names.
    """
    for spec in declared:
        entry = schema_peers.get(spec.schema)
        if entry is None:
            _check_direct_peer_key(spec.schema, spec.cls, schema_peers, where=spec.prim)
            continue
        schema_peer, plugin = entry
        class_name = getattr(spec.cls, "name", None)
        if (
            not isinstance(schema_peer, str)
            or not schema_peer.strip()
            or schema_peer != schema_peer.strip()
            or "\n" in schema_peer
            or "\r" in schema_peer
        ):
            raise ValueError(
                f"{spec.prim}: {spec.schema} in plugin {plugin!r} declares invalid nexusPeer {schema_peer!r} "
                f"({spec.cls.__name__}.name is {class_name!r}); expected a non-empty single-line string "
                "with no leading or trailing whitespace"
            )
        if class_name != schema_peer:
            raise ValueError(
                f"{spec.prim}: {spec.schema} in plugin {plugin!r} declares nexusPeer {schema_peer!r}, "
                f"but {spec.cls.__name__}.name is {class_name!r}"
            )


def _check_clocks(classes: list[type], rtf: float) -> None:
    """Fail a run that can't keep a peer's time, before any peer starts: a free-running peer keeps its own wall
    clock, which agrees with sim time only at a real-time factor of 1.

    Raises:
        RunError: A peer class states no ``clock``, or one outside the three, or runs free at an `rtf` other than 1;
            the message names the peer and the value or the factor.
    """
    for cls in classes:
        clock = getattr(cls, "clock", None)
        if clock not in CLOCKS:
            stated = "no clock" if clock is None else f"the clock {clock!r}"
            raise RunError(
                f"the {cls.name} peer states {stated}; a peer class states how it keeps time in `clock`, one of {CLOCKS}"
            )
        if clock == "free" and rtf != 1:
            raise RunError(
                f"the {cls.name} peer runs free on its own clock, and this run paces at a real-time factor of "
                f"{rtf:g}; pass --rtf 1 to fly it"
            )


def _start(peer, started: list) -> None:
    """Start `peer` and add it to `started`, the peers a failed build stops again.

    Raises:
        RunError: The peer couldn't start, such as PX4 with no tree or no docker daemon; the message names the
            peer and its error, which it chains. A peer's own ``RunError`` passes through unchanged.
    """
    try:
        peer.start()
    except RunError:
        raise
    except Exception as exc:
        name = getattr(peer, "name", None) or type(peer).__name__
        raise RunError(f"the {name} peer couldn't start: {exc}") from exc
    started.append(peer)


def _check_connection_targets(connections: dict, specs: list, declared: list, physics, stage) -> None:
    """Reject authored connections with missing readers or targets before declared peers start."""
    if not connections:
        return
    reader_prims = {spec.prim for spec in (*specs, *declared)}
    writer_prims = {spec.prim for spec in specs}
    output_prims = set(physics.outputs.by_label) if physics is not None else None
    for reader, inputs in connections.items():
        if reader not in reader_prims:
            names = ", ".join(repr(s) for s in inputs)
            raise ValueError(f"{reader} connects {names}, and declares no component itself")
        for signal, writers in inputs.items():
            for writer in writers:
                if writer in writer_prims:
                    continue
                if output_prims is not None:
                    if writer in output_prims:
                        continue
                elif stage is not None and stage.GetPrimAtPath(writer).IsValid() and writer not in reader_prims:
                    continue
                raise ValueError(
                    f"{reader} connects {signal!r} to {writer}, which declares no component and is no "
                    "body or joint of the model"
                )


def _instance_probe(spec: PeerSpec, *, from_catalog: bool = False) -> type:
    """Return a probe class for ``claim_instance`` honoring optional ``instance_free_for(attrs)``."""
    factory = getattr(spec.cls, "instance_free_for", None)
    if callable(factory):
        try:
            check = factory(spec.kwargs)
        except (ValueError, TypeError) as exc:
            if from_catalog:
                raise CatalogValueError(f"{spec.prim}: {exc}") from exc
            if isinstance(exc, ValueError):
                raise ValueError(f"{spec.prim}: {exc}") from exc
            raise
        return type("_InstanceProbe", (), {"instance_free": staticmethod(check)})
    return spec.cls


def _static_port_entries(
    obj: object,
    *,
    live_ready: bool = False,
) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]], set[str]]:
    """Return ``(live_entries, reserved_entries, missing_keys)`` from ``ports()`` and optional ``reserved_ports()``.

    ``ports()`` runs when ``live_ready`` or ``static_ports`` is truthy on ``obj``. ``reserved_ports()``
    deduplicates against ``ports()`` by ``(key, port_endpoint(entry))`` so a dual-stack peer publishing one
    key on IPv6 and reserving the same key on IPv4 keeps both endpoints.
    """
    live: list[tuple[str, Any]] = []
    reserved: list[tuple[str, Any]] = []
    missing: set[str] = set()
    if live_ready or getattr(obj, "static_ports", False):
        ports_fn = getattr(obj, "ports", None)
        if callable(ports_fn):
            mapping = ports_fn()
            if isinstance(mapping, Mapping):
                missing.update(getattr(mapping, "_missing", ()))
                live.extend(mapping.items())
    reserved_fn = getattr(obj, "reserved_ports", None)
    if callable(reserved_fn):
        res_map = reserved_fn()
        if isinstance(res_map, Mapping):
            seen_live = {(k, port_endpoint(e)) for k, e in live}
            for key, entry in res_map.items():
                if (key, port_endpoint(entry)) not in seen_live:
                    reserved.append((key, entry))
    return live, reserved, missing


def _check_peer_ports(
    peers: Sequence[tuple[str, object]],
    *,
    components: Sequence[tuple[str, object]] = (),
    live_ids: set[int] | frozenset[int] = frozenset(),
) -> None:
    """Reject duplicate port names or overlapping listener endpoints across components and peers before start.

    Both components and peers (declared and required) contribute live ``ports()`` when ``static_ports`` is true
    or their object id sits in *live_ids*, plus optional ``reserved_ports()``. Peer ``PortMap._missing``
    suppressions and live peer overrides remove matching component live ``ports()`` keys before overlap checks
    while never erasing sibling peer entries or ``reserved_ports()``. Keys must be unique within each group,
    while a peer sharing one key name with a component represents the paired end of the same link. Any
    overlapping ``(protocol, port, host)`` endpoints across distinct same-group owners or distinct keys fail
    before any peer starts.
    """
    peer_data = [(label, obj, *_static_port_entries(obj, live_ready=id(obj) in live_ids)) for label, obj in peers]
    suppressed_comp_live: set[str] = set()
    for _, obj, p_live, _, p_missing in peer_data:
        if callable(getattr(obj, "set_peer_ports", None)):
            continue
        suppressed_comp_live.update(p_missing)
        suppressed_comp_live.update(key for key, _ in p_live)

    comp_data = [(label, obj, *_static_port_entries(obj)) for label, obj in components]
    comp_keys = {key: label for label, _, live, res, _ in comp_data for key, _ in (*live, *res)}
    peer_keys: dict[str, tuple[str, object]] = {}
    for label, obj, live, res, _ in peer_data:
        for key, _ in (*live, *res):
            peer_keys.setdefault(key, (label, obj))
    for label, obj, live, res, missing in peer_data:
        if not callable(getattr(obj, "set_peer_ports", None)):
            continue
        for key, _ in (*live, *res):
            if key in comp_keys:
                raise ValueError(
                    f"{label}: deferred peer cannot override component port {key!r} owned by {comp_keys[key]}"
                )
        for key in missing:
            if key in comp_keys:
                raise ValueError(
                    f"{label}: deferred peer cannot suppress component port {key!r} owned by {comp_keys[key]}"
                )
            if (other := peer_keys.get(key)) is not None and other[1] is not obj:
                raise ValueError(f"{label}: deferred peer cannot suppress peer port {key!r} owned by {other[0]}")
    endpoints_by_key: dict[str, list[tuple[int, str, object, str, int, str]]] = {}

    for group_idx, group_rows in enumerate((comp_data, peer_data)):
        group_owners: dict[str, tuple[str, object]] = {}
        for label, obj, live_entries, reserved_entries, _ in group_rows:
            active_live = (
                [(k, e) for k, e in live_entries if k not in suppressed_comp_live] if group_idx == 0 else live_entries
            )
            for key, _entry in (*live_entries, *reserved_entries):
                if key in group_owners and group_owners[key][1] is not obj:
                    raise ValueError(
                        f"{label}: duplicate port name {key!r}, already published by {group_owners[key][0]}"
                    )
                group_owners[key] = (label, obj)
            for key, entry in (*active_live, *reserved_entries):
                if (ep := port_endpoint(entry)) is None:
                    continue
                proto, port, host = ep
                for other_key, existing in endpoints_by_key.items():
                    for o_group, o_label, o_obj, o_proto, o_port, o_host in existing:
                        if o_obj is obj:
                            continue
                        if other_key == key and o_group != group_idx:
                            continue
                        if o_proto == proto and o_port == port and hosts_overlap(o_host, host):
                            raise ValueError(
                                f"{label}: port {key!r} ({proto} {port}) conflicts with {o_label} port {other_key!r}"
                            )
                endpoints_by_key.setdefault(key, []).append((group_idx, label, obj, proto, port, host))


def _check_deferred_hooks(peers: Sequence[tuple[str, object]]) -> None:
    """Reject deferred peers that also define ``warm_up`` before any peer starts."""
    for label, peer in peers:
        if callable(getattr(peer, "set_peer_ports", None)) and callable(getattr(peer, "warm_up", None)):
            name = getattr(peer, "name", "") or type(peer).__name__
            raise ValueError(
                f"{label}: deferred peer {name} cannot define both set_peer_ports and warm_up: "
                "warm_up runs before deferred peers start"
            )


def _check_unique_peers(declared: Sequence[PeerSpec], made: Sequence[object]) -> None:
    """Reject duplicate declarations of peers marked ``unique_per_run`` before any peer starts."""
    seen: dict[str, str] = {}
    for spec, peer in zip(declared, made, strict=True):
        if not getattr(peer, "unique_per_run", False):
            continue
        name = getattr(peer, "name", "") or type(peer).__name__
        if name in seen:
            raise ValueError(f"{spec.prim}: duplicate {name!r} peer declaration, already declared by {seen[name]}")
        seen[name] = spec.prim


def _build_role_component(spec: ComponentSpec, ctx: BuildContext, *, from_preset: bool = False) -> Any:
    """Build one scope-role component, translating preset-supplied validation errors into :class:`CatalogValueError`."""
    try:
        return build_component(spec, ctx)
    except (ValueError, TypeError) as exc:
        if from_preset or bool(getattr(ctx, "preset_kwargs", ())):
            raise CatalogValueError(f"{spec.prim}: {exc}") from exc
        raise


def _make_peer(cls: type, ctx: BuildContext, attrs: dict, *, from_catalog: bool = False):
    """Construct a peer uniformly via ``cls.from_usd(ctx, attrs)``.

    Raises:
        TypeError: The peer class doesn't define ``from_usd(ctx, attrs)``.
        ValueError: The peer rejects its schema attributes; message includes ``ctx.prim_path``.
    """
    factory = getattr(cls, "from_usd", None)
    if not callable(factory) or getattr(factory, "__func__", factory) is Peer.from_usd.__func__:
        who = f"{ctx.prim_path}: " if ctx.prim_path else ""
        raise TypeError(f"{who}{cls.__name__} must define from_usd(ctx, attrs) per the Peer contract")
    try:
        return factory(ctx, attrs)
    except (ValueError, TypeError) as exc:
        msg = f"{ctx.prim_path}: {exc}" if ctx.prim_path else str(exc)
        if from_catalog or bool(getattr(ctx, "preset_kwargs", ())):
            raise CatalogValueError(msg) from exc
        if isinstance(exc, ValueError):
            raise ValueError(msg) from exc
        raise


def _declaration(spec: ComponentSpec | PeerSpec) -> dict:
    """The receipt's record of one declaration: its prim, its schema, its class and its attributes' values."""
    cls = spec.cls
    return {
        "prim": spec.prim,
        "schema": spec.schema,
        "class": f"{cls.__module__}:{cls.__qualname__}",
        "values": {name: _plain(value) for name, value in spec.kwargs.items()},
    }


def _plain(value):
    """`value` as plain data the receipt holds: a number, a string, a bool, or a list/dict of them."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    try:
        return [_plain(v) for v in value]
    except TypeError:
        return str(value)
