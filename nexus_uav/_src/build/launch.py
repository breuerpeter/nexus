"""The run's builder: a ``LaunchConfig`` → a running ``Loop``, the one path every run builds through.

Resolves the launch against the catalog, sha-verifying every asset, wraps the vehicle Pure Plant
Universal Scene Description (USD) file in a :class:`VehicleUsd`, threads the resolved scene into the
scenario config, and builds physical USD components alongside Python-supplied components and explicitly
configured peers.

No peer ever starts implicitly from USD. Every peer enters explicitly via ``--preset``, ``--peer``,
``Sim(peers=[...])``, or component ``requires`` (such as ``ovrtx`` for RTX sensors). Every component's
tick-ring placement comes from its Python ``Component.role`` attribute.
"""

from __future__ import annotations

import logging
import math
import pathlib
import re
import typing
from collections.abc import Mapping, Sequence
from types import MappingProxyType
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
from nexus_uav._src.config.receipt import is_sensitive_key, sanitize_receipt_value
from nexus_uav._src.core import BuildContext, Clock, Loop, SeedTree
from nexus_uav._src.core.components import ComponentSpec, PeerSpec, is_peer, resolve_components
from nexus_uav._src.core.errors import MissingExtraError, PluginImportError, RunError
from nexus_uav._src.core.interfaces import TICK_ROLES, Component, component_role
from nexus_uav._src.core.plugins import (
    BUNDLED_PLUGIN,
    canonical_peer_name,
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
from nexus_uav._src.usd.reader import authored_keywords, open_stage, read_connections, read_stage

from .assembly import (
    Assembly,
    _output,
    _read_signal,
    _reads,
    assemble,
    build_component,
    build_loop,
    build_physics,
    build_scenario,
    resolve_wiring,
)
from .components import SCOPE_ROLES, scope_specs

logger = logging.getLogger("nexus")
_PRESET_FORBIDDEN_PEER_KWARGS = frozenset({"serial", "clean"})
_SERIAL_LABEL_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _constructor_pin(inst: Any) -> Any:
    """Return the explicit constructor ``pin`` override on a peer instance, ignoring prior ``bind_run()`` state."""
    if inst is None:
        return None
    if hasattr(inst, "_init_pin"):
        return inst._init_pin
    return getattr(inst, "pin", None)


def _instance_has_explicit_image(inst: Any) -> bool:
    """Return whether an explicit Python peer instance selected its own container image via ``image=``."""
    if inst is None:
        return False
    return bool(getattr(inst, "_raw_image", "") or getattr(inst, "_init_image", ""))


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
    """Resolve *launch*, fetching and sha-verifying assets, and wrap the vehicle USD in a VehicleUsd."""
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
    """Map the receipt's runtime fields onto the scenario cfg dict."""
    cfg = build_scenario()
    cfg["physics"]["dt"] = rt.dt
    cfg["physics"]["force_cpu"] = rt.device == "cpu"
    cfg["physics"]["solver"] = rt.solver
    cfg["physics"]["rtf"] = rt.rtf
    cfg["seed"] = rt.seed
    return cfg


def _thread_scene(cfg: dict, resolved: ResolvedLaunch) -> None:
    """Thread the resolved scene into the cfg, uniformly, for every run."""
    cfg["scene_usd_path"] = resolved.scene_usd_path
    cfg["scene_start"] = resolved.tested_config.scene_start


def normalize_spawn(spawn: Sequence[float] | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalize an initial vehicle pose argument into a physics pose dictionary."""
    if spawn is None:
        return None
    if isinstance(spawn, Mapping):
        return dict(spawn)
    if isinstance(spawn, Sequence) and not isinstance(spawn, (str, bytes)):
        coords = list(spawn)
        if len(coords) != 3 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in coords
        ):
            raise ValueError(f"spawn sequence must be 3 finite numbers (x, y, z), got {spawn!r}")
        return {"pos": [float(v) for v in coords]}
    raise TypeError(f"spawn must be a 3-float sequence, a mapping, or None, got {type(spawn).__name__}")


def resolve_scenario(
    launch: LaunchConfig,
    *,
    catalog: Catalog | None = None,
    cache_dir: str | pathlib.Path | None = None,
) -> tuple[VehicleUsd, ResolvedLaunch, dict]:
    """Resolve *launch* to ``(vehicle_usd, resolved, scenario cfg)``."""
    vehicle_usd, resolved = resolve_vehicle_usd(launch, catalog, cache_dir=cache_dir)
    cfg = _scenario_from_receipt(resolved.tested_config.runtime)
    _thread_scene(cfg, resolved)
    if cache_dir is not None:
        cfg["cache_dir"] = str(pathlib.Path(cache_dir))
    return vehicle_usd, resolved, cfg


def _validate_extra_components(extra_components: Sequence[Any]) -> list[tuple[Component, str, str]]:
    """Check Python-constructed components passed to ``Sim(..., components=[...])``."""
    validated: list[tuple[Component, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for comp in extra_components:
        if isinstance(comp, type):
            raise TypeError(f"Sim(components=): expected a Component instance, got class {comp.__name__}")
        if is_peer(type(comp)):
            raise TypeError(
                f"Sim(components=): {type(comp).__name__} is a Peer, not a Component; pass peers in Sim(peers=[...])"
            )
        if not isinstance(comp, Component):
            raise TypeError(f"Sim(components=): expected a Component instance, got {type(comp).__name__}")
        role = component_role(comp)
        if role not in TICK_ROLES:
            valid = ", ".join(sorted(TICK_ROLES))
            raise ValueError(f"Sim(components=): {type(comp).__name__} has role {role!r}; expected one of {valid}")
        key_name = (comp.name or type(comp).__name__).lower()
        if (role, key_name) in seen:
            raise ValueError(
                f"Sim(components=): duplicate component for role {role!r} and name {key_name!r}; "
                "set distinct `.name` values when attaching multiple components of the same class"
            )
        seen.add((role, key_name))
        validated.append((comp, role, key_name))
    return validated


def _validate_peer_instances(peer_instances: Sequence[Any]) -> list[PeerSpec]:
    """Check explicit Python ``Peer`` instances passed to ``Sim(..., peers=[...])``."""
    specs: list[PeerSpec] = []
    for idx, peer in enumerate(peer_instances):
        if isinstance(peer, type):
            raise TypeError(f"Sim(peers=): expected a Peer instance, got class {peer.__name__}")
        if isinstance(peer, Component):
            raise TypeError(
                f"Sim(peers=): {type(peer).__name__} is a Component, not a Peer; "
                "pass components in Sim(components=[...])"
            )
        if not is_peer(type(peer)):
            raise TypeError(
                f"Sim(peers=): expected a Peer instance (with start, stop, alive), got {type(peer).__name__}"
            )
        peer_name = str(getattr(peer, "name", None) or type(peer).__name__.lower())
        prim = f"peer:{idx}:{peer_name}"
        specs.append(PeerSpec(prim=prim, name=peer_name, cls=type(peer), kwargs={}, instance=peer))
    return specs


def _peer_label(spec: PeerSpec, instance_obj: Any = None) -> str:
    """Return the human/serial label identifying *spec* to sibling peers (such as ``Px4Sitl.serial_slots``)."""
    obj = instance_obj if instance_obj is not None else spec.instance
    label = getattr(obj, "label", None) if obj is not None else None
    if isinstance(label, str) and label.strip():
        return label.strip()
    kw_label = spec.kwargs.get("label")
    if isinstance(kw_label, str) and kw_label.strip():
        return kw_label.strip()
    return spec.name


def _requested_serial_links(spec: PeerSpec) -> dict[str, str]:
    """Return ``{line_name: target_peer_name}`` requested by *spec* or its peer instance."""
    if spec.instance is not None:
        fn = getattr(spec.instance, "peer_serial_links", None)
        if callable(fn):
            return {str(k): str(v) for k, v in fn().items()}
        return {}
    default_fn = getattr(spec.cls, "default_serial_links", None)
    if callable(default_fn):
        return {str(k): str(v) for k, v in default_fn(spec.kwargs).items()}
    return {}


def _requested_sensor_inputs(spec: PeerSpec) -> dict[str, tuple[str, ...]]:
    """Return ``{signal_name: (target_spec, ...)}`` requested by *spec* or its peer instance."""
    if spec.instance is not None:
        fn = getattr(spec.instance, "peer_sensor_inputs", None)
        if callable(fn):
            return {str(k): tuple(str(t) for t in v) for k, v in fn().items()}
        return {}
    default_fn = getattr(spec.cls, "default_sensor_inputs", None)
    if callable(default_fn):
        return {str(k): tuple(str(t) for t in v) for k, v in default_fn(spec.kwargs).items()}
    return {}


def _match_signal_target(
    owner_label: str,
    signal: str,
    target: str,
    writers: Sequence[tuple[str, Any]],
    *,
    kind: str = "sensor",
) -> tuple[str, Any]:
    """Resolve one explicit or wildcard (``"*"``) signal target to ``(prim_path, writer_component)``."""
    if target == "*":
        if len(writers) == 1:
            return writers[0]
        if not writers:
            raise ValueError(f"{owner_label} requires a {signal!r} {kind} on the vehicle, but none was found")
        found_paths = ", ".join(p for p, _ in writers)
        raise ValueError(
            f"{owner_label} found multiple {signal!r} {kind}s ({found_paths}); "
            f"specify {signal}=<{kind} name or prim path>"
        )
    exact = [(p, comp) for p, comp in writers if p == target]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        names = ", ".join(str(getattr(c, "name", None) or type(c).__name__) for _, c in exact)
        raise ValueError(
            f"{owner_label} {kind} target {target!r} for {signal!r} is ambiguous "
            f"(shared prim has writers: {names}); pass the component's name"
        )
    leaf_lower = target.lower()
    name_matches = [(p, comp) for p, comp in writers if str(getattr(comp, "name", "") or "").lower() == leaf_lower]
    if len(name_matches) == 1:
        return name_matches[0]
    if len(name_matches) > 1:
        found = ", ".join(f"{p} ({getattr(c, 'name', None) or type(c).__name__})" for p, c in name_matches)
        raise ValueError(
            f"{owner_label} {kind} target {target!r} for {signal!r} is ambiguous ({found}); pass the full prim path"
        )
    leaf_matches = [(p, comp) for p, comp in writers if p.rsplit("/", 1)[-1].lower() == leaf_lower]
    if len(leaf_matches) == 1:
        return leaf_matches[0]
    if len(leaf_matches) > 1:
        found = ", ".join(f"{p} ({getattr(c, 'name', None) or type(c).__name__})" for p, c in leaf_matches)
        raise ValueError(
            f"{owner_label} {kind} target {target!r} for {signal!r} is ambiguous ({found}); pass the full prim path"
        )
    avail = ", ".join(p for p, _ in writers) or "none"
    raise ValueError(f"{owner_label} {kind} target {target!r} for {signal!r} matched no {kind} (available: {avail})")


def _resolve_peer_sensor_inputs(
    peers: Sequence[PeerSpec],
    by_prim: Mapping[str, list[Any]],
) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[str, list[tuple[str, Any]]]]]:
    """Resolve each peer's named/automatic sensor inputs to prim paths and exact matched writer components."""
    prim_resolved: dict[str, dict[str, list[str]]] = {}
    target_resolved: dict[str, dict[str, list[tuple[str, Any]]]] = {}
    for spec in peers:
        requests = _requested_sensor_inputs(spec)
        if not requests:
            continue
        peer_label = f"peer {_peer_label(spec)!r}"
        peer_prims: dict[str, list[str]] = {}
        peer_targets: dict[str, list[tuple[str, Any]]] = {}
        for signal, targets in requests.items():
            writers = [
                (prim, comp) for prim, comps in by_prim.items() for comp in comps if _output(comp, signal) is not None
            ]
            chosen = [_match_signal_target(peer_label, signal, target, writers, kind="sensor") for target in targets]
            if chosen:
                peer_prims[signal] = [prim for prim, _ in chosen]
                peer_targets[signal] = chosen
        if peer_prims:
            prim_resolved[spec.prim] = peer_prims
            target_resolved[spec.prim] = peer_targets
    return prim_resolved, target_resolved


def _resolve_peer_input_names(
    peer_targets: Mapping[str, Mapping[str, Sequence[tuple[str, Any]]]],
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Resolve exact writer instance names matching ``signals._owner`` for each wired peer input."""
    out: dict[str, dict[str, tuple[str, ...]]] = {}
    for peer_prim, sig_map in peer_targets.items():
        resolved_sigs: dict[str, tuple[str, ...]] = {}
        for signal, targets in sig_map.items():
            names = [str(getattr(writer, "name", None) or type(writer).__name__) for _, writer in targets]
            resolved_sigs[signal] = tuple(names)
        if resolved_sigs:
            out[peer_prim] = resolved_sigs
    return out


def _resolve_component_inputs(
    by_prim: Mapping[str, list[Any]],
    *,
    preset_prims: set[str] | frozenset[str] = frozenset(),
) -> list[tuple[str, Any, str, list[tuple[str, Any]]]]:
    """Resolve Python-configured ``component_inputs()`` preserving both reader and matched writer identity."""
    resolved: list[tuple[str, Any, str, list[tuple[str, Any]]]] = []
    for prim, comps in by_prim.items():
        for comp in comps:
            fn = getattr(comp, "component_inputs", None)
            if not callable(fn):
                continue
            try:
                requests = fn()
            except (ValueError, TypeError) as exc:
                if prim in preset_prims and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise
            if not requests:
                continue
            owner_label = f"component {getattr(comp, 'name', None) or type(comp).__name__!r}"
            try:
                items = list(requests.items())
            except (AttributeError, TypeError) as exc:
                if prim in preset_prims:
                    raise CatalogValueError(f"{owner_label} component_inputs() must return a mapping") from exc
                raise
            for signal, targets in items:
                sig_name = str(signal)
                writers = [
                    (w_prim, w_comp)
                    for w_prim, w_comps in by_prim.items()
                    for w_comp in w_comps
                    if w_comp is not comp and _output(w_comp, sig_name) is not None
                ]
                try:
                    read_sig = _read_signal(comp, sig_name)
                    if read_sig is None:
                        raise ValueError(f"{owner_label} requests {sig_name!r} input, which it does not read")
                    chosen = [
                        _match_signal_target(owner_label, sig_name, str(target), writers, kind="component")
                        for target in targets
                    ]
                    if len(chosen) > 1 and typing.get_origin(read_sig.type) is not list:
                        chosen_prims = " and ".join(p for p, _ in chosen)
                        raise ValueError(
                            f"{owner_label} on {prim} connects {sig_name!r} to {chosen_prims}: "
                            "a connection on an input of one value names one writer, and a list input takes several"
                        )
                except (ValueError, TypeError) as exc:
                    if prim in preset_prims and not isinstance(exc, CatalogValueError):
                        raise CatalogValueError(str(exc)) from exc
                    raise
                if chosen:
                    resolved.append((prim, comp, sig_name, chosen))
    return resolved


def _plan_extra_replacements(
    specs: list[ComponentSpec],
    validated_extra: list[tuple[Component, str, str]],
) -> tuple[list[ComponentSpec], dict[int, str], dict[int, int]]:
    """Match Python ``components=`` replacements against USD/preset specs before computing required peers.

    Returns ``(effective_specs, replaced_prims_by_comp_id, replaced_slots_by_comp_id)`` omitting replaced specs from
    ``effective_specs`` so their ``requires`` (such as ``ovrtx`` on a replaced RTX camera) never trigger, while
    preserving each replaced component's original 0-based slot index within its role bucket.
    """
    seen_explicit: dict[tuple[str, str], str] = {}
    for comp, role, _key_name in validated_extra:
        explicit_prim = getattr(comp, "prim_path", None) or getattr(comp, "path", None)
        if isinstance(explicit_prim, str) and explicit_prim:
            key = (role, explicit_prim)
            label = comp.name or type(comp).__name__
            if key in seen_explicit:
                raise ValueError(
                    f"conflicting Python components for role {role!r} at {explicit_prim!r}: "
                    f"{seen_explicit[key]!r} and {label!r}"
                )
            seen_explicit[key] = label

    role_counts: dict[str, int] = {}
    spec_role_slots: list[int] = []
    for spec in specs:
        slot = role_counts.get(spec.role, 0)
        spec_role_slots.append(slot)
        role_counts[spec.role] = slot + 1

    replaced_by_idx: dict[int, str] = {}
    replaced_prims: dict[int, str] = {}
    replaced_slots: dict[int, int] = {}
    for comp, role, _key_name in validated_extra:
        explicit_prim = getattr(comp, "prim_path", None) or getattr(comp, "path", None)
        comp_label = comp.name or type(comp).__name__
        matched_idx: int | None = None
        if isinstance(explicit_prim, str) and explicit_prim:
            prim_matches = [idx for idx, spec in enumerate(specs) if spec.role == role and spec.prim == explicit_prim]
            if len(prim_matches) > 1:
                schemas = ", ".join(specs[i].schema for i in prim_matches)
                raise ValueError(
                    f"ambiguous replacement for {role!r} at {explicit_prim!r}: "
                    f"prim declares multiple {role!r} schemas ({schemas}); "
                    "split declarations onto distinct prims before replacing one"
                )
            if len(prim_matches) == 1:
                matched_idx = prim_matches[0]
        if matched_idx is None and comp.name is not None:
            want = comp.name.lower()
            matches: list[int] = []
            for idx, spec in enumerate(specs):
                if spec.role != role:
                    continue
                leaf = spec.prim.rsplit("/", 1)[-1].lower()
                if want == leaf:
                    matches.append(idx)
            if len(matches) > 1:
                unique_prims = {specs[i].prim for i in matches}
                if len(unique_prims) == 1:
                    prim = next(iter(unique_prims))
                    schemas = ", ".join(specs[i].schema for i in matches)
                    raise ValueError(
                        f"ambiguous replacement for {role!r} component name {comp.name!r} at {prim!r}: "
                        f"prim declares multiple {role!r} schemas ({schemas}); "
                        "split declarations onto distinct prims before replacing one"
                    )
                prims = ", ".join(specs[i].prim for i in matches)
                raise ValueError(
                    f"ambiguous replacement for {role!r} component name {comp.name!r}: "
                    f"matches multiple prims ({prims}); set prim_path on {type(comp).__name__} to select one"
                )
            if len(matches) == 1:
                matched_idx = matches[0]
        if matched_idx is not None:
            if matched_idx in replaced_by_idx:
                raise ValueError(
                    f"conflicting Python components replacing {role!r} at {specs[matched_idx].prim!r}: "
                    f"{replaced_by_idx[matched_idx]!r} and {comp_label!r}"
                )
            replaced_by_idx[matched_idx] = comp_label
            replaced_prims[id(comp)] = specs[matched_idx].prim
            replaced_slots[id(comp)] = spec_role_slots[matched_idx]
    effective_specs = [spec for idx, spec in enumerate(specs) if idx not in replaced_by_idx]
    return effective_specs, replaced_prims, replaced_slots


def _apply_extra_components(
    extra: list[tuple[Component, str, str]],
    *,
    role_buckets: dict[str, list[Any]],
    prims_by_role: dict[str, list[str]],
    assembled: Any,
    role_ctx: BuildContext,
    usd_controller_prims: frozenset[str] = frozenset(),
    replaced_prims: Mapping[int, str] | None = None,
    replaced_slots: Mapping[int, int] | None = None,
    surviving_slots: Mapping[str, Sequence[int]] | None = None,
    seedtree: SeedTree | None = None,
    usd_connections: Mapping[str, Mapping[str, list[str]]] | None = None,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]], list[tuple[str, str, Component]], set[str]]:
    """Bind Python-supplied components via ``bind(ctx)`` and merge them into role buckets (replace or add)."""
    by_prim: dict[str, list[Any]] = {prim: list(comps) for prim, comps in assembled.prims.items()}
    scope_prims: dict[str, list[Any]] = {}
    for role in SCOPE_ROLES:
        for prim, comp in zip(prims_by_role[role], role_buckets[role], strict=True):
            scope_prims.setdefault(prim, []).append(comp)
            by_prim.setdefault(prim, []).append(comp)

    role_lists: dict[str, list[Any]] = {
        "sensor": assembled.sensors,
        "command": assembled.commands,
        "actuator": assembled.actuators,
        "force": assembled.forces,
        "controller": role_buckets["controller"],
        "estimator": role_buckets["estimator"],
        "guidance": role_buckets["guidance"],
    }
    slot_positions: dict[str, list[int | None]] = {}
    for r_name, r_list in role_lists.items():
        raw_slots = (surviving_slots or {}).get(r_name)
        if raw_slots is not None and len(raw_slots) == len(r_list):
            slot_positions[r_name] = list(raw_slots)
        else:
            slot_positions[r_name] = [None] * len(r_list)
    placed_extra: list[tuple[str, str, Component]] = []
    replaced_prim_set: set[str] = set()
    seen_role_prims: dict[tuple[str, str], str] = {}

    for comp, role, key_name in extra:
        planned_prim = (replaced_prims or {}).get(id(comp))
        planned_slot = (replaced_slots or {}).get(id(comp))
        explicit_prim = planned_prim or getattr(comp, "prim_path", None) or getattr(comp, "path", None)
        target_list = role_lists[role]
        target_slots = slot_positions[role]

        replaced_idx: int | None = None
        replaced_prim: str | None = None
        if planned_prim is None:
            if isinstance(explicit_prim, str) and explicit_prim in by_prim:
                prim_matches = [idx for idx, existing in enumerate(target_list) if existing in by_prim[explicit_prim]]
                if len(prim_matches) > 1:
                    raise ValueError(
                        f"ambiguous replacement for {role!r} at {explicit_prim!r}: "
                        f"prim holds {len(prim_matches)} {role!r} components"
                    )
                if len(prim_matches) == 1:
                    replaced_idx = prim_matches[0]
                    replaced_prim = explicit_prim
            if replaced_idx is None and comp.name is not None:
                want = comp.name.lower()
                name_matches = [
                    idx
                    for idx, existing in enumerate(target_list)
                    if (getattr(existing, "name", None) or "").lower() == want
                ]
                if len(name_matches) > 1:
                    raise ValueError(
                        f"ambiguous replacement for {role!r} component name {comp.name!r}: "
                        f"matches {len(name_matches)} components; set prim_path on {type(comp).__name__} to select one"
                    )
                if len(name_matches) == 1:
                    replaced_idx = name_matches[0]
                    existing = target_list[replaced_idx]
                    for prim, comps in by_prim.items():
                        if existing in comps:
                            replaced_prim = prim
                            break

        effective_prim = (
            planned_prim
            or replaced_prim
            or (
                explicit_prim
                if isinstance(explicit_prim, str) and explicit_prim
                else f"/Python/{role}/{comp.name or key_name}"
            )
        )
        role_prim_key = (role, effective_prim)
        comp_label = comp.name or type(comp).__name__
        if role_prim_key in seen_role_prims:
            raise ValueError(
                f"conflicting Python components for role {role!r} at {effective_prim!r}: "
                f"{seen_role_prims[role_prim_key]!r} and {comp_label!r}"
            )
        seen_role_prims[role_prim_key] = comp_label
        ctx_prim = (
            planned_prim
            or replaced_prim
            or (explicit_prim if isinstance(explicit_prim, str) and explicit_prim else None)
        )
        comp_seed = seedtree.seed_for(effective_prim) if seedtree is not None else None
        comp_inputs = (usd_connections or {}).get(effective_prim, {})
        comp_ctx = role_ctx.for_prim(
            ctx_prim,
            instance_name=comp.name or key_name,
            seed=comp_seed,
            inputs=comp_inputs,
        )
        comp.bind(comp_ctx)

        if replaced_idx is not None:
            old_comp = target_list[replaced_idx]
            target_list[replaced_idx] = comp
            final_prim = replaced_prim or effective_prim
            if replaced_prim is not None:
                replaced_prim_set.add(replaced_prim)
                by_prim[replaced_prim] = [comp if c is old_comp else c for c in by_prim[replaced_prim]]
                if replaced_prim in assembled.prims:
                    assembled.prims[replaced_prim] = list(by_prim[replaced_prim])
                if replaced_prim in scope_prims:
                    scope_prims[replaced_prim] = [comp if c is old_comp else c for c in scope_prims[replaced_prim]]
            placed_extra.append((final_prim, role, comp))
        else:
            if planned_prim is not None and planned_slot is not None:
                insert_at = next(
                    (i for i, slot in enumerate(target_slots) if slot is None or slot > planned_slot),
                    len(target_list),
                )
                target_list.insert(insert_at, comp)
                target_slots.insert(insert_at, planned_slot)
            elif role == "controller" and usd_controller_prims:
                insert_at = next(
                    (
                        i
                        for i, existing in enumerate(target_list)
                        if any(existing in by_prim.get(p, ()) for p in usd_controller_prims)
                    ),
                    len(target_list),
                )
                target_list.insert(insert_at, comp)
                target_slots.insert(insert_at, None)
            else:
                target_list.append(comp)
                target_slots.append(None)
            if planned_prim is not None:
                replaced_prim_set.add(planned_prim)
            by_prim.setdefault(effective_prim, []).append(comp)
            if role in SCOPE_ROLES:
                scope_prims.setdefault(effective_prim, []).append(comp)
            else:
                assembled.prims.setdefault(effective_prim, []).append(comp)
            placed_extra.append((effective_prim, role, comp))

    assembled.controllers = list(role_buckets["controller"])
    return by_prim, scope_prims, placed_extra, replaced_prim_set


def build_from_launch(
    launch: LaunchConfig,
    *,
    catalog: Catalog | None = None,
    cache_dir: str | pathlib.Path | None = None,
    cfg: dict | None = None,
    preroll_timeout: float = 30.0,
    components: Registry | None = None,
    extra_components: Sequence[Component] = (),
    peer_instances: Sequence[Any] = (),
    spawn: Sequence[float] | Mapping[str, Any] | None = None,
    run_dir: str | pathlib.Path | None = None,
    sink=None,
) -> Loop:
    """Resolve *launch* and build the run around Pure Plant USD components, Python components, and explicit peers."""
    if sink is not None and (launch.output.log or launch.output.view):
        raise ValueError("build_from_launch(sink=): pass a custom sink or launch.output.log/view, not both")
    normalized_spawn = normalize_spawn(spawn)
    validated_extra = _validate_extra_components(extra_components)
    explicit_peer_specs = _validate_peer_instances(peer_instances)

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
    if normalized_spawn is not None:
        cfg["physics"]["spawn"] = normalized_spawn
        resolved.tested_config.spawn = _plain(normalized_spawn)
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
        launch_override_canonicals = {canonical_peer_name(k) for k in launch_overrides} | set(launch_overrides)
        explicit_enabled = {canonical_peer_name(k) for k, ref in launch_overrides.items() if ref is not None} | {
            k for k, ref in launch_overrides.items() if ref is not None
        }
        preset_disabled = (
            {
                canonical_peer_name(name)
                for name, val in preset_spec.peers.items()
                if val is None
                and name not in launch_overrides
                and canonical_peer_name(name) not in launch_override_canonicals
            }
            if preset_spec is not None
            else set()
        )
        explicit_peer_names = {spec.name for spec in explicit_peer_specs}
        effective_preset_disabled = preset_disabled - explicit_peer_names
        requested_disabled = (
            {
                canonical_peer_name(name)
                for name, ref in launch_overrides.items()
                if ref is None and canonical_peer_name(name) not in explicit_peer_names
            }
            | {
                name
                for name, ref in launch_overrides.items()
                if ref is None and canonical_peer_name(name) not in explicit_peer_names
            }
            | effective_preset_disabled
        )

        specs = resolve_components(stage_data, registry)
        added_preset_controllers: list[ComponentSpec] = []
        controller_preset_kwarg_keys: dict[tuple[str, str], frozenset[str]] = {}
        if preset_spec is not None and preset_spec.controllers:
            specs, added_preset_controllers, controller_preset_kwarg_keys = _resolve_preset_controllers(
                preset_name, preset_spec, stage, registry, specs
            )
        # Explicit peers enter strictly from presets, --peer / Sim(peers={...}), Sim(peers=[...]), and Component.requires.
        # Check preset peer entries before scope_specs checks controllers so invalid preset peer config surfaces
        # cleanly as CatalogValueError even when the vehicle declares no controller yet.
        preset_kwarg_keys: dict[str, frozenset[str]] = {}
        configured_peers: list[PeerSpec] = []
        skipped_peer_names: set[str] = set()
        if preset_spec is not None and preset_spec.peers:
            configured_peers, preset_kwarg_keys, skipped_preset = _resolve_preset_peers(
                preset_name,
                preset_spec,
                stage,
                registry,
                requested_disabled,
                explicit_peer_names,
                explicit_enabled=explicit_enabled,
            )
            skipped_peer_names.update(skipped_preset)
        preset_peer_keys = set(preset_kwarg_keys) | {s.prim for s in configured_peers}
        preset_controller_keys = set(controller_preset_kwarg_keys) | {
            (s.prim, s.schema) for s in added_preset_controllers
        }
        has_extra_controller = any(role == "controller" for _, role, _ in validated_extra)
        orig_usd_specs = list(specs)
        orig_usd_slots_by_id: dict[int, int] = {}
        _role_slot_counts: dict[str, int] = {}
        for _spec in orig_usd_specs:
            _slot = _role_slot_counts.get(_spec.role, 0)
            orig_usd_slots_by_id[id(_spec)] = _slot
            _role_slot_counts[_spec.role] = _slot + 1
        preset_ctrl_count = len(added_preset_controllers)
        orig_preset_slots_by_id = {id(_spec): idx for idx, _spec in enumerate(added_preset_controllers)}

        effective_usd_specs, replaced_usd_prims, replaced_usd_slots = _plan_extra_replacements(
            orig_usd_specs, validated_extra
        )
        remaining_extra = [item for item in validated_extra if id(item[0]) not in replaced_usd_prims]
        effective_preset_controllers, replaced_preset_prims, replaced_preset_slots = _plan_extra_replacements(
            added_preset_controllers, remaining_extra
        )
        replaced_extra_prims = {**replaced_usd_prims, **replaced_preset_prims}
        replaced_extra_slots: dict[int, int] = {}
        for comp, role, _ in validated_extra:
            cid = id(comp)
            if cid in replaced_preset_slots:
                replaced_extra_slots[cid] = replaced_preset_slots[cid]
            elif cid in replaced_usd_slots:
                offset = preset_ctrl_count if role == "controller" else 0
                replaced_extra_slots[cid] = replaced_usd_slots[cid] + offset
        roles = {
            role: scope_specs(
                stage_data,
                role,
                registry,
                specs=effective_usd_specs,
                allow_empty_controller=bool(effective_preset_controllers) or has_extra_controller,
            )
            for role in SCOPE_ROLES
        }
        usd_controller_prims = frozenset(spec.prim for spec in roles["controller"])
        if effective_preset_controllers:
            roles["controller"] = [*effective_preset_controllers, *roles["controller"]]
            specs = [*effective_usd_specs, *effective_preset_controllers]
        else:
            specs = effective_usd_specs
        surviving_role_slots: dict[str, list[int]] = {}
        for _spec in effective_usd_specs:
            if _spec.role not in SCOPE_ROLES:
                surviving_role_slots.setdefault(_spec.role, []).append(orig_usd_slots_by_id[id(_spec)])
        for _role in SCOPE_ROLES:
            if _role == "controller":
                surviving_role_slots[_role] = [
                    orig_preset_slots_by_id[id(_spec)]
                    if id(_spec) in orig_preset_slots_by_id
                    else orig_usd_slots_by_id[id(_spec)] + preset_ctrl_count
                    for _spec in roles[_role]
                ]
            else:
                surviving_role_slots[_role] = [orig_usd_slots_by_id[id(_spec)] for _spec in roles[_role]]

        # Launch ``--peer name`` / ``--peer name=ref`` entries add peers not already in preset or explicit instances.
        configured_peers = _apply_launch_peer_entries(
            configured_peers,
            launch_overrides,
            registry,
            explicit_peer_names,
        )

        # Explicit Python Peer instances replace any preset/launch peer with the same canonical name.
        configured_peers = [spec for spec in configured_peers if spec.name not in explicit_peer_names]
        configured_peers.extend(explicit_peer_specs)

        raw_vehicle_metadata = resolved.raw_vehicle_metadata or resolved.tested_config.vehicle_metadata
        configured_peers, metadata_peer_keys = _apply_vehicle_metadata(configured_peers, raw_vehicle_metadata)
        launch_peer_keys = {s.prim for s in configured_peers if s.prim.startswith("launch:")}
        catalog_peer_keys = preset_peer_keys | metadata_peer_keys | launch_peer_keys

        required_peers = _required(
            specs,
            [comp for comp, _, _ in validated_extra],
            registry,
            explicit_peers=explicit_peer_specs,
        )
        required_peer_names = {cls.name for cls in required_peers.values()} | set(required_peers)
        configured_peer_names = {s.name for s in configured_peers} | skipped_peer_names

        if preset_spec is not None and preset_spec.peers:
            _check_preset_disabled_peers(
                preset_name,
                preset_spec,
                registry,
                configured_peer_names,
                required_peer_names,
            )

        applied_overrides = {
            **{
                name: None
                for name in effective_preset_disabled
                if name in (configured_peer_names | required_peer_names)
            },
            **launch_overrides,
        }
        active_peers, disabled_names, peer_overrides = _apply_peer_overrides(
            configured_peers,
            required_peers,
            applied_overrides,
            skipped_names=skipped_peer_names,
            preset_only_overrides={name for name in effective_preset_disabled if name not in launch_overrides},
        )

        # Merge configured peers that match component-required peers (such as preset-configured ovrtx).
        required_declared: dict[str, PeerSpec] = {}
        standalone_peers: list[PeerSpec] = []
        for spec in active_peers:
            matched_req_keys = [
                req_key
                for req_key, req_cls in required_peers.items()
                if spec.cls is req_cls
                or (
                    spec.instance is not None
                    and spec.name in (req_key, req_cls.name, canonical_peer_name(req_key))
                    and (
                        not getattr(req_cls, "internal_service", False) or getattr(spec.cls, "internal_service", False)
                    )
                )
            ]
            if matched_req_keys:
                for req_key in matched_req_keys:
                    if req_key in required_declared:
                        raise ValueError(
                            f"{spec.prim}: duplicate {req_key!r} peer declaration, "
                            f"already declared by {required_declared[req_key].prim}"
                        )
                    required_declared[req_key] = spec
            else:
                standalone_peers.append(spec)

        # Refuse quiet launches of managed external peers: only internal services (such as ovrtx) auto-start.
        for req_name, req_cls in required_peers.items():
            if req_name in required_declared:
                continue
            if not getattr(req_cls, "internal_service", False):
                err_cls = CatalogValueError if preset_spec is not None else ValueError
                raise err_cls(
                    f"component requires external peer {req_cls.name!r}, which is not attached to this run; "
                    f"attach it explicitly via --preset, --peer {req_cls.name}, or Sim(peers=[...])"
                )

        pure_required_specs: list[tuple[str, PeerSpec]] = []
        seen_pure_cls: dict[type, PeerSpec] = {}
        for req_name, req_cls in required_peers.items():
            if req_name in required_declared:
                continue
            if req_cls not in seen_pure_cls:
                raw_spec = PeerSpec(f"required:{req_name}", req_cls.name, req_cls, {})
                (enriched_spec,), req_meta_keys = _apply_vehicle_metadata([raw_spec], raw_vehicle_metadata)
                catalog_peer_keys |= req_meta_keys
                seen_pure_cls[req_cls] = enriched_spec
                pure_required_specs.append((req_name, enriched_spec))

        pin_layers = resolved.pin_sources or resolved.tested_config.catalogs
        all_pin_specs: list[PeerSpec] = [*active_peers, *(req_spec for _, req_spec in pure_required_specs)]
        all_classes: list[type] = []
        seen_classes: set[type] = set()
        specs_by_name: dict[str, list[PeerSpec]] = {}
        for spec in all_pin_specs:
            if spec.cls not in seen_classes:
                seen_classes.add(spec.cls)
                all_classes.append(spec.cls)
            specs_by_name.setdefault(spec.name, []).append(spec)
        normalized_preset_pins = _check_catalog_pins(
            pin_layers,
            extra_known=(
                *(s.name for s in configured_peers),
                *skipped_peer_names,
                *specs_by_name,
            ),
            preset_pins=resolved.preset_peer_pins,
            preset_origin_kind=resolved.preset_origin_kind,
            preset_origin_name=resolved.preset_origin_name,
        )
        peer_pins: dict[str, PeerPin | None] = {}
        peer_pins_by_prim: dict[str, PeerPin | None] = {}
        for name, name_specs in specs_by_name.items():
            preset_pin = None
            if name in normalized_preset_pins and resolved.preset_origin_kind is not None:
                origin_label = (
                    f"plugin {resolved.preset_origin_name}"
                    if resolved.preset_origin_kind == "plugin"
                    else resolved.preset_origin_kind
                )
                preset_pin = (
                    normalized_preset_pins[name],
                    f"preset {preset_name} ({origin_label})",
                    resolved.preset_origin_kind,
                    resolved.preset_origin_name,
                )
            resolved_for_name: list[PeerPin | None] = []
            for spec in name_specs:
                inst = spec.instance
                inst_pin = _constructor_pin(inst)
                if inst_pin is not None:
                    if callable(check_fn := getattr(spec.cls, "check_pin", None)):
                        checked_inst = check_fn(inst_pin)
                    else:
                        checked_inst = inst_pin
                    if (
                        getattr(inst_pin, "from_project", False)
                        and hasattr(checked_inst, "with_project_origin")
                        and not checked_inst.from_project
                    ):
                        checked_inst = checked_inst.with_project_origin(True)
                    peer_pins_by_prim[spec.prim] = checked_inst
                    resolved_for_name.append(checked_inst)
                    continue
                if inst is not None and _instance_has_explicit_image(inst):
                    peer_pins_by_prim[spec.prim] = None
                    resolved_for_name.append(None)
                    continue
                try:
                    pin = _resolve_peer_pin(
                        name,
                        pin_layers,
                        peer_overrides,
                        preset_pin=preset_pin,
                        pin_sources_override=resolved.peer_pin_sources,
                    )
                except ValueError as exc:
                    if not isinstance(exc, CatalogValueError):
                        raise CatalogValueError(str(exc)) from exc
                    raise
                if pin is None:
                    peer_pins_by_prim[spec.prim] = None
                    resolved_for_name.append(None)
                else:
                    if not callable(getattr(spec.cls, "check_pin", None)):
                        raise CatalogValueError(
                            f"peer {name!r} does not accept pin overrides (got {pin.ref!r} from {pin.source})"
                        )
                    try:
                        checked = spec.cls.check_pin(pin)
                    except ValueError as exc:
                        if not isinstance(exc, CatalogValueError):
                            raise CatalogValueError(str(exc)) from exc
                        raise
                    if pin.from_project and hasattr(checked, "with_project_origin") and not checked.from_project:
                        checked = checked.with_project_origin(True)
                    peer_pins_by_prim[spec.prim] = checked
                    resolved_for_name.append(checked)
            non_none_pins = [p for p in resolved_for_name if p is not None]
            if non_none_pins and len(non_none_pins) != len(resolved_for_name):
                raise ValueError(
                    f"peer {name!r}: conflicting pins across multiple instances "
                    f"(pinned to {non_none_pins[0].ref!r} and unpinned)"
                )
            peer_pins[name] = _merge_checked_pins(name, non_none_pins) if non_none_pins else None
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

        # Check host-execution trust for every active peer pin before creating run folders, claiming instances,
        # or starting any peer (so clean=True never wipes an earlier peer's store before aborting).
        for spec in all_pin_specs:
            if callable(check_trust := getattr(spec.cls, "check_launch_trust", None)):
                trust_attrs = dict(spec.kwargs)
                if spec.instance is not None and "backend" not in trust_attrs:
                    inst_backend = getattr(spec.instance, "_raw_backend", None)
                    if inst_backend is not None:
                        trust_attrs["backend"] = inst_backend
                check_trust(peer_pins_by_prim.get(spec.prim), trust_attrs)

        # Coordinate explicit component-to-peer instance requirements before claiming locks
        # so managed peers share that exact instance or fail fast when busy.
        explicit_peer_instances: set[int] = set()
        requested_from_preset = False
        for comp, _, _ in validated_extra:
            req_fn = getattr(comp, "peer_instance_requirement", None)
            if callable(req_fn) and (req := req_fn()) is not None:
                req_peer, req_inst = req
                if req_peer in specs_by_name:
                    explicit_peer_instances.add(int(req_inst))
        for spec in effective_preset_controllers:
            preset_req_fn = getattr(spec.cls, "preset_peer_instance_requirement", None)
            if callable(preset_req_fn):
                try:
                    req = preset_req_fn(spec.kwargs)
                except ValueError as exc:
                    if not isinstance(exc, CatalogValueError):
                        raise CatalogValueError(f"{spec.prim}: {exc}") from exc
                    raise
                if req is not None:
                    req_peer, req_inst = req
                    if req_peer in specs_by_name:
                        explicit_peer_instances.add(int(req_inst))
                        requested_from_preset = True
        if len(explicit_peer_instances) > 1:
            err_cls = CatalogValueError if requested_from_preset else ValueError
            raise err_cls(f"conflicting explicit peer instance requirements: {sorted(explicit_peer_instances)}")
        requested_instance: int | None = next(iter(explicit_peer_instances), None)
        if requested_instance is not None and not 0 <= requested_instance < instance.COUNT:
            err_cls = CatalogValueError if requested_from_preset else ValueError
            raise err_cls(f"instance must be an integer in 0..{instance.COUNT - 1}, got {requested_instance!r}")

        # Check stage rotor declarations, device selection, and run file paths BEFORE claiming an instance
        # lock or creating run folders so invalid vehicles fail fast without leaking locks.
        from nexus_uav._src.vehicle.rotors import NoRotor
        from nexus_uav._src.vehicle.rotors import rotors as read_rotors

        try:
            stage_rotors: tuple[Any, ...] = tuple(read_rotors(stage_data))
        except NoRotor:
            stage_rotors = ()
        vehicle_usd.rotors = stage_rotors
        effective_device = _effective_device(cfg)
        stage_run_files = tuple(run_files(usd, resolved.scene_usd_path))

        # Build instance-availability probes before creating run folders so invalid authored ports fail first.
        probes = [
            _instance_probe(spec, from_catalog=spec.prim in catalog_peer_keys)
            for spec in active_peers
            if getattr(spec.cls, "uses_instance", True)
        ]
        active_classes = {spec.cls for spec in active_peers}
        for _, req_spec in pure_required_specs:
            if req_spec.cls in active_classes or not getattr(req_spec.cls, "uses_instance", True):
                continue
            probes.append(_instance_probe(req_spec, from_catalog=req_spec.prim in catalog_peer_keys))
        logs = run_folder(run_dir)
        try:
            claim = instance.claim_instance(probes, instance=requested_instance) if probes else None
        except ValueError as exc:
            if requested_from_preset and not isinstance(exc, CatalogValueError):
                raise CatalogValueError(str(exc)) from exc
            raise
        except RuntimeError as exc:
            if isinstance(exc, RunError):
                raise
            raise RunError(str(exc)) from exc
        started: list = []
        links: list = []
        try:
            run_instance = claim.instance if claim is not None else (requested_instance or 0)
            if resolved.tested_config.runtime.device != effective_device:
                resolved.tested_config.runtime = resolved.tested_config.runtime.model_copy(
                    update={"device": effective_device}
                )
            active_peer_names_tuple = tuple(sorted(specs_by_name))
            base_ctx = BuildContext(
                stage=stage,
                run_instance=run_instance,
                run_dir=logs,
                cache_dir=resolved_cache,
                clean=effective_runtime.clean,
                pins=dict(peer_pins),
                files=stage_run_files,
                vehicle_file=usd,
                scene_file=resolved.scene_usd_path,
                scene_start=resolved.tested_config.scene_start,
                device=effective_device,
                dt=float(effective_runtime.dt),
                vehicle_metadata=raw_vehicle_metadata,
                peers=active_peer_names_tuple,
                rotors=stage_rotors,
            )
            resolved.tested_config.peers = {name: pin for name, pin in peer_pins.items() if pin is not None}
            resolved.tested_config.disabled_peers = disabled_names
            # 1. Build physics and all USD + preset + Python components before constructing or starting any peer.
            physics = build_physics(label, cfg, vehicle_usd)
            seedtree = SeedTree(cfg.get("seed", 42))
            role_ctx = base_ctx.with_model(physics.model, physics=physics) if physics is not None else base_ctx
            usd_connections = read_connections(stage_data)
            built = {
                role: [
                    _build_role_component(
                        spec,
                        role_ctx.for_prim(
                            spec.prim,
                            seed=seedtree.seed_for(spec.prim),
                            inputs=usd_connections.get(spec.prim, {}),
                            preset_kwargs=controller_preset_kwarg_keys.get((spec.prim, spec.schema), frozenset()),
                        ),
                        from_preset=(spec.prim, spec.schema) in preset_controller_keys,
                    )
                    for spec in role_specs
                ]
                for role, role_specs in roles.items()
            }
            prims_by_role = {role: [spec.prim for spec in role_specs] for role, role_specs in roles.items()}
            if physics is not None:
                assembled = assemble(
                    physics,
                    vehicle_usd,
                    cfg,
                    controllers=built["controller"],
                    rerun=False,
                    viewer=effective_output.view,
                    debug=effective_output.debug,
                    components=registry,
                    settings=None,
                    record_to_rrd=str(logs / "nexus.rrd"),
                    sink=sink,
                    instance=run_instance,
                    specs=specs,
                    stage_data=stage_data,
                    build_ctx=role_ctx,
                    connections=usd_connections,
                    seedtree=seedtree,
                )
            else:
                assembled = Assembly(
                    clock=Clock(float(effective_runtime.dt), rtf=float(effective_runtime.rtf)),
                    physics=None,
                    commands=[],
                    actuators=[],
                    forces=[],
                    sensors=[],
                    controllers=list(built["controller"]),
                    sink=sink,
                    prims={},
                )
            by_prim, prims_map, placed_extra, replaced_prim_set = _apply_extra_components(
                validated_extra,
                role_buckets=built,
                prims_by_role=prims_by_role,
                assembled=assembled,
                role_ctx=role_ctx,
                usd_controller_prims=usd_controller_prims,
                replaced_prims=replaced_extra_prims,
                replaced_slots=replaced_extra_slots,
                surviving_slots=surviving_role_slots,
                seedtree=seedtree,
                usd_connections=usd_connections,
            )

            # 2. Resolve explicit component inputs, peer serial links, and peer sensor inputs against built components.
            try:
                links, serial_ends = _serial_links(active_peers)
            except (ValueError, TypeError) as exc:
                if (
                    effective_preset_disabled or preset_peer_keys or catalog_peer_keys or launch_overrides
                ) and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise
            preset_comp_prims = {prim for prim, _ in preset_controller_keys}
            comp_connections = _resolve_component_inputs(by_prim, preset_prims=preset_comp_prims)
            try:
                peer_connections, peer_target_connections = _resolve_peer_sensor_inputs(active_peers, by_prim)
            except (ValueError, TypeError) as exc:
                if (preset_spec is not None or catalog_peer_keys or launch_overrides) and not isinstance(
                    exc, CatalogValueError
                ):
                    raise CatalogValueError(str(exc)) from exc
                raise
            effective_usd_connections: dict[str, dict[str, list[str]]] = {}
            for prim, sigs in usd_connections.items():
                if prim in replaced_prim_set and prim in by_prim:
                    kept = {
                        sig: targets
                        for sig, targets in sigs.items()
                        if any(_reads(comp, sig) for comp in by_prim[prim])
                    }
                    if kept:
                        effective_usd_connections[prim] = kept
                else:
                    effective_usd_connections[prim] = dict(sigs)
            all_connections: dict[str, dict[str, list[str]]] = {
                prim: dict(sigs) for prim, sigs in effective_usd_connections.items()
            }

            # 3. Construct / bind all active and required peers with full stage + model + serial + sensor inputs.
            effective_has_battery: bool | None = (
                any(_output(comp, "bus_voltage") is not None for comps in by_prim.values() for comp in comps)
                if physics is not None
                else None
            )
            peer_input_names = _resolve_peer_input_names(peer_target_connections)
            peers_by_key: dict[str, Any] = {}
            for spec in standalone_peers:
                peer_ctx = role_ctx.for_prim(
                    spec.prim,
                    instance_name=spec.name,
                    seed=seedtree.seed_for(spec.prim),
                    inputs=peer_connections.get(spec.prim, {}),
                    input_names=peer_input_names.get(spec.prim, {}),
                    serial=serial_ends.get(spec.prim, {}),
                    pin=peer_pins_by_prim[spec.prim],
                    preset_kwargs=preset_kwarg_keys.get(spec.prim, frozenset()),
                    has_battery=effective_has_battery,
                )
                peers_by_key[spec.prim] = _make_or_bind_peer(
                    spec, peer_ctx, from_catalog=spec.prim in catalog_peer_keys
                )

            needed: dict[str, Any] = {}
            pure_required_entries: list[tuple[str, Any]] = []
            pure_required_by_cls: dict[type, Any] = {}
            for name, cls in required_peers.items():
                if name in required_declared:
                    spec = required_declared[name]
                    if spec.prim not in peers_by_key:
                        peer_ctx = role_ctx.for_prim(
                            spec.prim,
                            instance_name=spec.name,
                            seed=seedtree.seed_for(spec.prim),
                            inputs=peer_connections.get(spec.prim, {}),
                            input_names=peer_input_names.get(spec.prim, {}),
                            serial=serial_ends.get(spec.prim, {}),
                            pin=peer_pins_by_prim[spec.prim],
                            preset_kwargs=preset_kwarg_keys.get(spec.prim, frozenset()),
                            has_battery=effective_has_battery,
                        )
                        peers_by_key[spec.prim] = _make_or_bind_peer(
                            spec, peer_ctx, from_catalog=spec.prim in catalog_peer_keys
                        )
                    needed[name] = peers_by_key[spec.prim]
                else:
                    if cls not in pure_required_by_cls:
                        req_spec = seen_pure_cls[cls]
                        req_ctx = role_ctx.for_prim(
                            None,
                            instance_name=req_spec.name,
                            pin=peer_pins_by_prim[req_spec.prim],
                            has_battery=effective_has_battery,
                        )
                        peer = _make_or_bind_peer(req_spec, req_ctx, from_catalog=req_spec.prim in catalog_peer_keys)
                        pure_required_by_cls[cls] = peer
                        pure_required_entries.append((req_spec.prim, peer))
                    needed[name] = pure_required_by_cls[cls]

            all_managed_peers = [
                *peers_by_key.values(),
                *(peer for _, peer in pure_required_entries),
            ]
            for comps in by_prim.values():
                for comp in comps:
                    req_fn = getattr(comp, "peer_instance_requirement", None)
                    if not callable(req_fn) or (req := req_fn()) is None:
                        continue
                    req_peer, req_inst = req
                    for peer in all_managed_peers:
                        if getattr(peer, "name", None) != req_peer:
                            continue
                        peer_inst = getattr(peer, "instance", None)
                        if peer_inst is not None and int(req_inst) != int(peer_inst):
                            raise ValueError(
                                f"{type(comp).__name__} instance {req_inst} does not match managed "
                                f"{req_peer} peer instance {peer_inst}"
                            )

            resolved.tested_config.declarations = [
                *(_declaration(spec) for spec in specs),
                *(_extra_component_declaration(prim, role, comp) for prim, role, comp in placed_extra),
                *(_peer_declaration(spec, peers_by_key[spec.prim]) for spec in active_peers),
                *(
                    _peer_declaration(req_spec, pure_required_by_cls[req_spec.cls])
                    for _, req_spec in pure_required_specs
                ),
            ]
            settings = resolved.tested_config.model_dump(mode="json")

            peer_entries: list[tuple[str, object]] = [
                *((spec.prim, peers_by_key[spec.prim]) for spec in active_peers),
                *pure_required_entries,
            ]
            all_peer_specs = [*active_peers, *(req_spec for _, req_spec in pure_required_specs)]
            all_peer_objs = [
                *(peers_by_key[spec.prim] for spec in active_peers),
                *(peer for _, peer in pure_required_entries),
            ]
            try:
                _check_unique_peers(all_peer_specs, all_peer_objs)
                _check_deferred_hooks(peer_entries)
            except ValueError as exc:
                if (preset_spec is not None or catalog_peer_keys) and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise
            _check_connection_targets(effective_usd_connections, specs, physics, stage, extra_prims=by_prim)

            peer_inputs_map = dict(peers_by_key)
            wiring = resolve_wiring(
                assembled,
                prims=prims_map,
                peer_inputs=peer_inputs_map,
                connections=all_connections,
                peer_connections=peer_target_connections,
                component_connections=comp_connections,
                physics=physics,
            )
            component_entries: list[tuple[str, object]] = [
                (prim, comp) for prim, comps in by_prim.items() for comp in comps
            ]
            try:
                _check_peer_ports(peer_entries, components=component_entries)
            except ValueError as exc:
                if (preset_spec is not None or catalog_peer_keys) and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(str(exc)) from exc
                raise

            # 4. Start pass-one peers (required peers first, then standalone active peers); collect pass-two peers.
            started_pass1_ids: set[int] = set()
            for peer in needed.values():
                if not callable(getattr(peer, "set_peer_ports", None)) and id(peer) not in started_pass1_ids:
                    started_pass1_ids.add(id(peer))
                    _start(peer, started)
            for spec in standalone_peers:
                peer = peers_by_key[spec.prim]
                if not callable(getattr(peer, "set_peer_ports", None)) and id(peer) not in started_pass1_ids:
                    started_pass1_ids.add(id(peer))
                    _start(peer, started)
            pass2: list[Any] = []
            pass2_ids: set[int] = set()
            for spec in active_peers:
                peer = peers_by_key[spec.prim]
                if callable(getattr(peer, "set_peer_ports", None)) and id(peer) not in pass2_ids:
                    pass2_ids.add(id(peer))
                    pass2.append(peer)
            for _, peer in pure_required_entries:
                if callable(getattr(peer, "set_peer_ports", None)) and id(peer) not in pass2_ids:
                    pass2_ids.add(id(peer))
                    pass2.append(peer)

            return build_loop(
                label,
                cfg,
                vehicle_usd=vehicle_usd,
                controllers=built["controller"],
                estimators=built["estimator"],
                guidances=built["guidance"],
                specs=specs,
                stage_data=stage_data,
                build_ctx=role_ctx,
                instance=run_instance,
                peers=[*started, *links, *([claim] if claim is not None else [])],
                deferred_peers=pass2,
                peer_links=needed,
                peer_inputs=peer_inputs_map,
                connections=all_connections,
                prims=prims_map,
                rerun=sink is None and (effective_output.log or effective_output.view),
                viewer=effective_output.view,
                debug=effective_output.debug,
                sink=sink,
                preroll_timeout=preroll_timeout,
                exchange_timeout=effective_runtime.exchange_timeout,
                max_steps=effective_runtime.max_steps,
                settings=settings,
                components=registry,
                record_to_rrd=str(logs / "nexus.rrd"),
                physics=physics,
                assembly=assembled,
                wiring=wiring,
            )
        except BaseException:
            _stop_all([*started, *links, *([claim] if claim is not None else [])])
            raise
    finally:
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

    Enforces the same peer disables, pin checks, launch-trust preflight, clock checks, instance
    probing and locking, unique/deferred/port checks, and two-pass deferred startup lifecycle as
    :func:`build_from_launch`.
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
    req_peers = _required(specs, (), registry)
    launch_overrides: dict[str, str | bool | None] = {}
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
        vehicle_metadata = resolved_launch.raw_vehicle_metadata or resolved_launch.tested_config.vehicle_metadata
        clean = resolved_launch.tested_config.runtime.clean
    else:
        pin_layers = catalog_sources()

    launch_override_canonicals = {canonical_peer_name(k) for k in launch_overrides} | set(launch_overrides)
    preset_disabled = (
        {
            canonical_peer_name(name)
            for name, val in preset_spec.peers.items()
            if val is None
            and name not in launch_overrides
            and canonical_peer_name(name) not in launch_override_canonicals
        }
        if preset_spec is not None
        else set()
    )
    req_classes = set(req_peers.values())
    req_canonicals = {cls.name for cls in req_classes} | {canonical_peer_name(k) for k in req_peers}

    # Reject explicit or preset disables on required peers before startup.
    for req_cls in req_peers.values():
        if req_cls.name in launch_overrides and launch_overrides[req_cls.name] is None:
            raise ValueError(f"cannot turn off required peer {req_cls.name!r}; a component in this run requires it")
        if req_cls.name in preset_disabled:
            raise CatalogValueError(
                f"cannot turn off required peer {req_cls.name!r}; a component in this run requires it"
            )

    # Refuse quiet launches of managed external peers in required() / required_sensors(): only internal services
    # (such as ovrtx) auto-start without explicit selection via preset or launch peer overrides.
    for req_name, req_cls in req_peers.items():
        if getattr(req_cls, "internal_service", False):
            continue
        selected_by_launch = any(
            val is not None and (k == req_name or canonical_peer_name(k) == req_cls.name)
            for k, val in launch_overrides.items()
        )
        selected_by_preset = False
        if preset_spec is not None and preset_spec.peers:
            for p_key, p_val in preset_spec.peers.items():
                if p_val is None:
                    continue
                p_canon = canonical_peer_name(p_key)
                if p_key != req_name and p_canon != req_cls.name:
                    continue
                target_key = p_key if p_key in registry else p_canon
                if target_key in registry:
                    try:
                        if registry.resolve(target_key) is not req_cls:
                            continue
                    except PluginImportError:
                        continue
                selected_by_preset = True
                break
        if not (selected_by_launch or selected_by_preset):
            err_cls = CatalogValueError if preset_spec is not None else ValueError
            raise err_cls(
                f"component requires external peer {req_cls.name!r}, which is not attached to this run; "
                f"attach it explicitly via --preset, --peer {req_cls.name}, or Sim(peers=[...])"
            )

    # Run catalog & plugin pin checks (including mixed plugin pins and preset ref collisions) before overrides.
    normalized_preset_pins = _check_catalog_pins(
        pin_layers,
        extra_known=tuple(cls.name for cls in req_classes),
        preset_pins=preset_peer_pins,
        preset_origin_kind=preset_origin_kind,
        preset_origin_name=preset_origin_name,
    )

    # Resolve pins, merge preset kwargs and vehicle metadata, and run launch-trust preflight before creating run_folder.
    resolved_pins: dict[type, Any] = {}
    req_specs_by_cls: dict[type, PeerSpec] = {}
    preset_kwarg_keys: dict[str, frozenset[str]] = {}
    catalog_peer_keys: set[str] = set()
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

        base_spec = PeerSpec(f"required:{name}", cls.name, cls, {})
        merged_kwargs: dict[str, Any] = {}
        spec_key = base_spec.prim
        if preset_spec is not None and preset_spec.peers:
            for peer_name, peer_val in preset_spec.peers.items():
                if peer_val is None or not isinstance(peer_val, PresetPeer) or not peer_val.kwargs:
                    continue
                canonical = canonical_peer_name(peer_name)
                if canonical not in req_canonicals:
                    continue
                target_key = peer_name if peer_name in registry else canonical
                if target_key not in registry:
                    continue
                try:
                    resolved_preset_cls = registry.resolve(target_key)
                except PluginImportError:
                    resolved_preset_cls = None
                if resolved_preset_cls is not cls:
                    continue
                _check_preset_peer_kwargs(preset_name, peer_name, cls, peer_val.kwargs)
                merged_kwargs.update(peer_val.kwargs)
                preset_kwarg_keys[spec_key] = preset_kwarg_keys.get(spec_key, frozenset()) | frozenset(peer_val.kwargs)
                catalog_peer_keys.add(spec_key)

        spec_with_preset = PeerSpec(base_spec.prim, base_spec.name, cls, merged_kwargs)
        (enriched_spec,), meta_keys = _apply_vehicle_metadata([spec_with_preset], vehicle_metadata)
        catalog_peer_keys |= meta_keys
        if callable(check_trust := getattr(cls, "check_launch_trust", None)):
            check_trust(checked, enriched_spec.kwargs)
        resolved_pins[cls] = checked
        req_specs_by_cls[cls] = enriched_spec

    # Merge checked pins by canonical peer name, rejecting distinct implementations whose checked pins disagree.
    checked_by_peer_name: dict[str, list[Any]] = {}
    peer_pins: dict[str, PeerPin | None] = {}
    for cls, checked in resolved_pins.items():
        if checked is not None:
            checked_by_peer_name.setdefault(cls.name, []).append(checked)
        else:
            peer_pins.setdefault(cls.name, None)
    for peer_name, checked_list in checked_by_peer_name.items():
        peer_pins[peer_name] = _merge_checked_pins(peer_name, checked_list)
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
        _instance_probe(spec, from_catalog=spec.prim in catalog_peer_keys)
        for spec in req_specs_by_cls.values()
        if getattr(spec.cls, "uses_instance", True)
    ]
    try:
        claim = instance.claim_instance(probes) if probes else None
    except RuntimeError as exc:
        if isinstance(exc, RunError):
            raise
        raise RunError(str(exc)) from exc
    run_instance = claim.instance if claim is not None else 0
    started: list = []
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
            pins=dict(peer_pins),
            files=tuple(run_files(usd, cfg.get("scene_usd_path"))),
            vehicle_file=usd,
            scene_file=cfg.get("scene_usd_path"),
            scene_start=cfg.get("scene_start"),
            device=effective_device,
        )
        ordered_classes: list[type] = []
        for cls in req_peers.values():
            if cls not in ordered_classes:
                ordered_classes.append(cls)
        made_by_cls: dict[type, Any] = {}
        made_specs: list[PeerSpec] = []
        made_peers: list[Any] = []
        peer_entries: list[tuple[str, Any]] = []
        for cls in ordered_classes:
            req_spec = req_specs_by_cls[cls]
            spec_key = req_spec.prim
            peer = _make_peer(
                cls,
                base_ctx.for_prim(
                    None,
                    instance_name=cls.name,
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
                pins=dict(peer_pins),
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
        _stop_all([*started, *([claim] if claim is not None else [])])
        raise
    if claim is not None:
        # Append the instance claim last so forward teardown stops every peer before releasing the lock.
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
    loop stops when the run ends. This helper supports hand-built :class:`~nexus_uav._src.core.Loop` tests and
    custom assemblies.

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
    """Build sensors requiring external services and start those required peers."""
    return _run_required(
        vehicle_usd,
        cfg,
        components=components,
        resolved=resolved,
        physics=physics,
        build_sensors_flag=True,
    )


def _apply_launch_peer_entries(
    configured: list[PeerSpec],
    launch_overrides: Mapping[str, str | bool | None],
    registry: Registry,
    explicit_peer_names: set[str],
) -> list[PeerSpec]:
    """Add peers explicitly requested via ``--peer name`` or ``--peer name=ref`` when not already configured."""
    out = list(configured)
    existing_names = {spec.name for spec in out} | explicit_peer_names
    for raw_name, val in launch_overrides.items():
        if val is None:
            continue
        name = canonical_peer_name(raw_name)
        if name in existing_names:
            continue
        peer_cls = registry.resolve(name)
        if peer_cls is None:
            known = ", ".join(sorted(merged_peer_names()))
            raise CatalogValueError(f"unknown peer {name!r} in peers; registered peers: {known}")
        if not is_peer(peer_cls):
            raise CatalogValueError(f"peer {name!r} resolves to {peer_cls.__name__}, expected a Peer class")
        _check_direct_peer_key(
            name,
            peer_cls,
            where=f"peer {raw_name!r}",
            error_cls=CatalogValueError,
        )
        peer_name = str(getattr(peer_cls, "name", None) or name)
        out.append(PeerSpec(prim=f"launch:{peer_name}", name=peer_name, cls=peer_cls, kwargs={}))
        existing_names.add(peer_name)
        existing_names.add(name)
    return out


def _apply_peer_overrides(
    configured: list[PeerSpec],
    required_peers: dict[str, type],
    overrides: dict[str, str | bool | None],
    *,
    skipped_names: set[str] | None = None,
    preset_only_overrides: set[str] | None = None,
) -> tuple[list[PeerSpec], list[str], dict[str, str | bool | None]]:
    """Re-check ``launch.peers`` overrides and drop turned-off peers before launch."""
    if not overrides:
        return configured, [], {}
    del preset_only_overrides
    cleaned = LaunchConfig._check_peers(overrides)
    skipped = skipped_names or set()
    configured_names = {spec.name for spec in configured} | skipped
    required_names = {cls.name for cls in required_peers.values()} | set(required_peers)
    known_registered = merged_peer_names() | configured_names | required_names
    pinnable_names = {spec.name for spec in configured if callable(getattr(spec.cls, "check_pin", None))} | {
        cls.name for cls in required_peers.values() if callable(getattr(cls, "check_pin", None))
    }
    disabled_names: list[str] = []
    for name, ref in sorted(cleaned.items()):
        if name not in known_registered:
            known = ", ".join(sorted(known_registered)) if known_registered else "none"
            raise CatalogValueError(f"unknown peer {name!r} in peers; known peers are: {known}")
        if ref is None:
            if name in required_names:
                raise CatalogValueError(f"cannot disable required peer {name!r}; only configured peers can be disabled")
            if name in configured_names:
                disabled_names.append(name)
        elif isinstance(ref, str) and name not in pinnable_names:
            raise CatalogValueError(f"peer {name!r} does not accept pin overrides")
    disabled_set = set(disabled_names)
    active = [spec for spec in configured if spec.name not in disabled_set]
    return active, disabled_names, cleaned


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
        role = getattr(cls, "role", None)
        if role != "controller":
            raise CatalogValueError(
                f"preset {preset_name!r}: controller {ctrl.name!r} has role {role!r}, expected 'controller'"
            )
        resolved_entries.append((idx, ctrl, cls))
        class_counts[cls] = class_counts.get(cls, 0) + 1

    used_prims = {spec.prim for spec in updated}
    used_names = {spec.prim.rsplit("/", 1)[-1].lower() for spec in updated}
    for _idx, ctrl, cls in resolved_entries:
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
        suffix = 0
        while True:
            prim_name = "Controller" if suffix == 0 else f"Controller_{suffix}"
            prim = f"{root}/{prim_name}" if root else f"/{prim_name}"
            stage_taken = stage is not None and bool(stage.GetPrimAtPath(prim) and stage.GetPrimAtPath(prim).IsValid())
            if prim not in used_prims and prim_name.lower() not in used_names and not stage_taken:
                used_prims.add(prim)
                used_names.add(prim_name.lower())
                break
            suffix += 1
        added.append(ComponentSpec(prim, ctrl.name, cls, dict(ctrl.kwargs), "controller"))
        if ctrl.kwargs:
            preset_kwarg_keys[(prim, ctrl.name)] = frozenset(ctrl.kwargs)
    return updated, added, preset_kwarg_keys


def _check_preset_disabled_peers(
    preset_name: str,
    preset_spec: PresetSpec,
    registry: Registry,
    configured_peer_names: set[str],
    required_peer_names: set[str],
) -> None:
    """Check every turned-off peer key in ``preset_spec.peers`` without importing peer modules."""
    known_peer_keys: set[str] = (
        merged_peer_names()
        | set(pins.shipped())
        | set(BUNDLED_PLUGIN.peers)
        | {key for loaded in discover_plugins() for key in loaded.plugin.peers}
        | configured_peer_names
        | required_peer_names
    )
    for raw_name, peer_val in preset_spec.peers.items():
        if peer_val is not None:
            continue
        canonical = canonical_peer_name(raw_name)
        if raw_name in known_peer_keys or canonical in known_peer_keys:
            continue
        peer_cls = registry.resolve(canonical)
        if peer_cls is None:
            raise CatalogValueError(
                f"preset {preset_name!r}: unknown peer {raw_name!r}; register it in Registry or NexusPlugin.peers"
            )
        if not is_peer(peer_cls):
            raise CatalogValueError(
                f"preset {preset_name!r}: peer {raw_name!r} resolves to {peer_cls.__name__}, expected a Peer class"
            )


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
    requested_disabled: set[str],
    explicit_peer_names: set[str],
    *,
    explicit_enabled: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[PeerSpec], dict[str, frozenset[str]], set[str]]:
    """Resolve ``preset_spec.peers`` into :class:`PeerSpec` records and preset-supplied kwarg sets."""
    default = stage.GetDefaultPrim()
    root = str(default.GetPath()) if (default and default.IsValid()) else ""
    declared: list[PeerSpec] = []
    preset_kwarg_keys: dict[str, frozenset[str]] = {}
    skipped: set[str] = set()
    for peer_name, peer_val in preset_spec.peers.items():
        canonical = canonical_peer_name(peer_name)
        if peer_val is None and canonical not in explicit_enabled and peer_name not in explicit_enabled:
            continue
        if canonical in requested_disabled or peer_name in requested_disabled:
            skipped.add(canonical)
            continue
        if canonical in explicit_peer_names:
            continue
        peer_cls = registry.resolve(canonical)
        if peer_cls is None:
            raise CatalogValueError(
                f"preset {preset_name!r}: unknown peer {peer_name!r}; register it in Registry or NexusPlugin.peers"
            )
        if not is_peer(peer_cls):
            raise CatalogValueError(
                f"preset {preset_name!r}: peer {peer_name!r} resolves to {peer_cls.__name__}, expected a Peer class"
            )
        _check_direct_peer_key(
            canonical,
            peer_cls,
            where=f"preset {preset_name!r}: peer {peer_name!r}",
            error_cls=CatalogValueError,
        )
        preset_kwargs = dict(peer_val.kwargs) if isinstance(peer_val, PresetPeer) else {}
        _check_preset_peer_kwargs(preset_name, peer_name, peer_cls, preset_kwargs)
        resolved_name = str(getattr(peer_cls, "name", None) or canonical)
        prim = f"{root}/PresetPeer_{resolved_name}" if root else f"/PresetPeer_{resolved_name}"
        declared.append(PeerSpec(prim=prim, name=resolved_name, cls=peer_cls, kwargs=dict(preset_kwargs)))
        if preset_kwargs:
            preset_kwarg_keys[prim] = frozenset(preset_kwargs)
    return declared, preset_kwarg_keys, skipped


def _apply_vehicle_metadata(
    declared: list[PeerSpec],
    vehicle_metadata: Mapping[str, Any],
) -> tuple[list[PeerSpec], set[str]]:
    """Fill unset peer keyword arguments from catalog ``vehicle_metadata`` via each peer's ``vehicle_metadata_kwargs``."""
    if not vehicle_metadata:
        return declared, set()
    out: list[PeerSpec] = []
    changed_keys: set[str] = set()
    for spec in declared:
        meta_map = getattr(spec.cls, "vehicle_metadata_kwargs", None)
        if not isinstance(meta_map, Mapping) or not meta_map:
            out.append(spec)
            continue
        if spec.instance is not None:
            for meta_key, kw_name in meta_map.items():
                if meta_key in vehicle_metadata and vehicle_metadata[meta_key] is not None:
                    if getattr(spec.instance, kw_name, None) in (None, "", (), []):
                        changed_keys.add(spec.prim)
                        break
            out.append(spec)
            continue
        kwargs = dict(spec.kwargs)
        changed = False
        for meta_key, kw_name in meta_map.items():
            if meta_key in vehicle_metadata and vehicle_metadata[meta_key] is not None:
                if kw_name not in kwargs or kwargs[kw_name] in (None, "", (), []):
                    kwargs[kw_name] = vehicle_metadata[meta_key]
                    changed = True
        if changed:
            changed_keys.add(spec.prim)
            out.append(PeerSpec(spec.prim, spec.name, spec.cls, kwargs))
        else:
            out.append(spec)
    return out, changed_keys


def _check_catalog_pins(
    pin_layers: Sequence[Any],
    *,
    extra_known: Sequence[str] | set[str] | tuple[str, ...] = (),
    preset_pins: Mapping[str, str] | None = None,
    preset_origin_kind: str | None = None,
    preset_origin_name: str | None = None,
) -> dict[str, str]:
    """Check catalog and preset peer pin entries and return canonicalized ``preset_pins``."""
    known_peers = sorted({*pins.shipped(), *merged_peer_names(), *extra_known})
    normalized_preset_pins = {canonical_peer_name(peer_key): ref for peer_key, ref in (preset_pins or {}).items()}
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
    overrides: dict[str, str | bool | None],
    *,
    preset_pin: tuple[str, str, str] | tuple[str, str, str, str | None] | None = None,
    pin_sources_override: Mapping[str, str] | None = None,
) -> PeerPin | None:
    """Resolve peer ``name``'s pin, giving an explicit string ``launch.peers`` ref precedence over env vars and catalogs."""
    if name in overrides and isinstance(ref := overrides[name], str):
        source = (pin_sources_override or {}).get(name, "launch")
        return PeerPin(ref=ref.strip(), source=source)
    return pins.resolve(name, layers, preset_pin=preset_pin)


def _required(
    specs: list[ComponentSpec],
    extra_components: Sequence[Component],
    registry: Registry,
    *,
    explicit_peers: Sequence[PeerSpec] = (),
) -> dict[str, type]:
    """Each peer a component class requires (such as ``ovrtx``), mapped to its resolved class."""
    explicit_by_name = {spec.name: spec.cls for spec in explicit_peers}
    required_map: dict[str, type] = {}

    def _resolve_required(name: str, where: str, owner: str) -> type:
        try:
            cls = registry.resolve(name)
        except MissingExtraError:
            if name in explicit_by_name:
                return explicit_by_name[name]
            raise
        from_registry = cls is not None
        if cls is None:
            cls = explicit_by_name.get(name)
        if cls is None:
            raise ValueError(
                f"{owner} requires the peer {name!r}, and no class claims it; map it "
                "with register or a NexusPlugin entry point"
            )
        if from_registry:
            _check_direct_peer_key(name, cls, where=where)
        return cls

    for spec in specs:
        for name in getattr(spec.cls, "requires", ()):
            required_map[name] = _resolve_required(
                name,
                f"{spec.prim}: {spec.cls.__name__} requires peer {name!r}",
                f"{spec.prim}: {spec.cls.__name__}",
            )
    for comp in extra_components:
        for name in getattr(comp, "requires", ()):
            required_map[name] = _resolve_required(
                name,
                f"{type(comp).__name__} requires peer {name!r}",
                type(comp).__name__,
            )
    return dict(sorted(required_map.items()))


def _serial_links(active_peers: list[PeerSpec]) -> tuple[list[SerialLink], dict[str, dict[str, str]]]:
    """Create one :class:`SerialLink` per serial connection requested between active peers.

    Returns ``(links, ends_by_peer_key)`` where ``ends[source_key][line] = end0`` and
    ``ends[target_key][source_label] = end1``.
    """
    wanted: list[tuple[str, str, str, str]] = []  # (src_key, line, target_key, src_label)
    taken: dict[tuple[str, str], str] = {}
    for spec in active_peers:
        req = _requested_serial_links(spec)
        if not req:
            continue
        src_label = _peer_label(spec)
        if not _SERIAL_LABEL_RE.fullmatch(src_label):
            raise ValueError(
                f"peer {src_label!r}: serial label is invalid; use only ASCII letters, digits, '_' and '-'"
            )
        for line, target_name in sorted(req.items()):
            candidates = [
                other
                for other in active_peers
                if other.prim != spec.prim
                and (
                    _peer_label(other) == target_name
                    or _peer_label(other).lower() == target_name.lower()
                    or other.name == target_name
                )
            ]
            if not candidates:
                raise ValueError(
                    f"peer {src_label!r}: serial line {line!r} targets {target_name!r}, which is not active in this run"
                )
            if len(candidates) > 1:
                raise ValueError(
                    f"peer {src_label!r}: serial line {line!r} target {target_name!r} is ambiguous "
                    f"({', '.join(_peer_label(c) for c in candidates)})"
                )
            target_spec = candidates[0]
            if (target_spec.prim, src_label) in taken:
                raise ValueError(
                    f"peer {src_label!r}: serial line {line!r} and {taken[target_spec.prim, src_label]} both reach "
                    f"{_peer_label(target_spec)!r} with label {src_label!r}; pass distinct `label=` values"
                )
            taken[target_spec.prim, src_label] = f"{src_label}.{line}"
            wanted.append((spec.prim, line, target_spec.prim, src_label))

    links: list[SerialLink] = []
    ends: dict[str, dict[str, str]] = {}
    for src_key, line, target_key, src_label in wanted:
        link = SerialLink(f"{src_label}.serial.{line}", link_name=line)
        links.append(link)
        ends.setdefault(src_key, {})[line] = link.ends[0]
        ends.setdefault(target_key, {})[src_label] = link.ends[1]
    return links, ends


def _check_direct_peer_key(
    resolved_key: str,
    peer_cls: type,
    *,
    where: str,
    error_cls: type[ValueError] = ValueError,
) -> None:
    """Reject a peer class whose ``name`` disagrees with its registered peer key."""
    class_name = getattr(peer_cls, "name", None)
    if class_name != resolved_key:
        raise error_cls(
            f"{where}: registered peer key {resolved_key!r} resolves to {peer_cls.__name__} whose name is "
            f"{class_name!r}; register it under {class_name!r}"
        )


def _check_clocks(classes: list[type], rtf: float) -> None:
    """Fail a run that can't keep a peer's time, before any peer starts."""
    for cls in classes:
        peer_label = getattr(cls, "name", None) or cls.__name__
        clock = getattr(cls, "clock", None)
        if clock not in CLOCKS:
            stated = "no clock" if clock is None else f"the clock {clock!r}"
            raise RunError(
                f"the {peer_label} peer states {stated}; a peer class states how it keeps time in `clock`, one of {CLOCKS}"
            )
        if clock == "free" and rtf != 1:
            raise RunError(
                f"the {peer_label} peer runs free on its own clock, and this run paces at a real-time factor of "
                f"{rtf:g}; pass --rtf 1 to fly it"
            )


def _start(peer, started: list) -> None:
    """Start `peer` and add it to `started`, the peers a failed build stops again."""
    try:
        peer.start()
    except RunError:
        raise
    except Exception as exc:
        name = getattr(peer, "name", None) or type(peer).__name__
        raise RunError(f"the {name} peer couldn't start: {exc}") from exc
    started.append(peer)


def _check_connection_targets(
    connections: dict, specs: list, physics, stage, *, extra_prims: Sequence[str] | Mapping[str, Any] = ()
) -> None:
    """Reject authored USD connections with missing readers or targets before peers start."""
    if not connections:
        return
    known_prims = {spec.prim for spec in specs} | set(extra_prims)
    output_prims = set(physics.outputs.by_label) if physics is not None else None
    for reader, inputs in connections.items():
        if reader not in known_prims:
            names = ", ".join(repr(s) for s in inputs)
            raise ValueError(f"{reader} connects {names}, and declares no component itself")
        for signal, writers in inputs.items():
            for writer in writers:
                if writer in known_prims:
                    continue
                if output_prims is not None:
                    if writer in output_prims:
                        continue
                elif stage is not None and stage.GetPrimAtPath(writer).IsValid() and writer not in known_prims:
                    continue
                raise ValueError(
                    f"{reader} connects {signal!r} to {writer}, which declares no component and is no "
                    "body or joint of the model"
                )


def _instance_probe(spec: PeerSpec, *, from_catalog: bool = False) -> type:
    """Return a probe class for ``claim_instance`` honoring instance or class ``instance_free`` hooks."""
    if spec.instance is not None:
        inst_free = getattr(spec.instance, "instance_free", None)
        if callable(inst_free):
            return type("_InstanceProbe", (), {"instance_free": staticmethod(inst_free)})
        return spec.cls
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

    Both components and peers (configured and required) contribute live ``ports()`` when ``static_ports`` is
    true or their object id sits in *live_ids*, plus optional ``reserved_ports()``. Peer ``PortMap._missing``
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


def _make_or_bind_peer(spec: PeerSpec, ctx: BuildContext, *, from_catalog: bool = False):
    """Bind an explicit Python peer instance via ``bind_run(ctx)``, or construct via ``from_usd(ctx, attrs)``."""
    if spec.instance is not None:
        bind_run = getattr(spec.instance, "bind_run", None)
        if callable(bind_run):
            try:
                bound = bind_run(ctx)
            except (ValueError, TypeError) as exc:
                msg = f"{spec.prim}: {exc}"
                if from_catalog and not isinstance(exc, CatalogValueError):
                    raise CatalogValueError(msg) from exc
                if isinstance(exc, ValueError):
                    raise ValueError(msg) from exc
                raise
            return spec.instance if bound is None else bound
        return spec.instance
    return _make_peer(spec.cls, ctx, spec.kwargs, from_catalog=from_catalog)


def _declaration(spec: ComponentSpec | PeerSpec) -> dict:
    """The receipt's record of one declaration: its prim, its schema/name, its class, and sanitized values."""
    cls = spec.cls
    schema_or_name = spec.schema if isinstance(spec, ComponentSpec) else spec.name
    return {
        "prim": spec.prim,
        "schema": schema_or_name,
        "class": f"{cls.__module__}:{cls.__qualname__}",
        "values": sanitize_receipt_value(spec.kwargs),
    }


def _is_plain_receipt_value(value: Any, *, _seen: frozenset[int] = frozenset()) -> bool:
    """Return whether ``value`` is acyclic plain JSON-serializable config data safe for receipts."""
    if value is None or isinstance(value, bool | int | float | str | pathlib.Path):
        return True
    obj_id = id(value)
    if obj_id in _seen or len(_seen) >= 32:
        return False
    next_seen = _seen | {obj_id}
    if isinstance(value, Mapping):
        return all(isinstance(k, str | int) and _is_plain_receipt_value(v, _seen=next_seen) for k, v in value.items())
    if isinstance(value, list | tuple | set | frozenset):
        return all(_is_plain_receipt_value(v, _seen=next_seen) for v in value)
    return False


def _extra_component_declaration(prim: str, role: str, comp: Component) -> dict:
    """Build the receipt record for a Python-supplied component without scraping arbitrary instance attributes."""
    cls = type(comp)
    values: dict[str, Any] = {"role": role}
    if comp.name:
        values["name"] = str(comp.name)
    cfg_fn = getattr(comp, "receipt_config", None)
    if callable(cfg_fn):
        raw = cfg_fn()
        if isinstance(raw, Mapping):
            for attr, val in sorted(raw.items()):
                key = str(attr)
                if key in values or is_sensitive_key(key):
                    continue
                if _is_plain_receipt_value(val):
                    values[key] = _plain(val)
    return {
        "prim": prim,
        "schema": f"python:{role}",
        "class": f"{cls.__module__}:{cls.__qualname__}",
        "values": values,
    }


def _peer_declaration(spec: PeerSpec, bound_peer: Any = None) -> dict:
    """Build the receipt record for an active or required peer from preset kwargs or ``receipt_config()``."""
    record = _declaration(spec)
    values = dict(record["values"])
    if bound_peer is not None and spec.instance is not None:
        cfg_fn = getattr(bound_peer, "receipt_config", None)
        if callable(cfg_fn):
            raw = cfg_fn()
            if isinstance(raw, Mapping):
                for attr, val in sorted(raw.items()):
                    key = str(attr)
                    if key in values or val is None or is_sensitive_key(key):
                        continue
                    if _is_plain_receipt_value(val):
                        values[key] = _plain(val)
    record["values"] = values
    return record


def _plain(value):
    """`value` as sanitized plain receipt data with sensitive keys omitted recursively at every depth."""
    return sanitize_receipt_value(value)
