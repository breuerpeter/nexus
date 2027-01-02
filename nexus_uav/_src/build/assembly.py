"""The core loop assembly, shared by every run, per §12.

Controller-agnostic by construction: the assembly wires the plant, ``NewtonPhysics`` from nexus_uav's
own ModelBuilder + solvers, every command element and force element the vehicle declares, each rotor's ESC and
propeller among them, around the Newton motors physics steps, the sensor suite authored in
Universal Scene Description (USD) over the model's sites and world values, and the Rerun sink around
**caller- or preset-supplied controllers**. The registry builds each physical element from its Pure Plant USD
declaration; the assembly names no class. Which controllers fly is a decision one layer up: callers pass Python
components straight to ``Sim(..., components=[...])`` or select a catalog preset (such as ``preset="sitl"``).

What a class requires by name, a peer's link or the render stage the RTX sensors require, enters through
``peer_links``: the loop hands each component what its class requires at ``connect``.
"""

from __future__ import annotations

import copy
import typing
from dataclasses import dataclass
from typing import Any

import warp as wp

from nexus_uav._src.config import CatalogValueError
from nexus_uav._src.core import BuildContext, Clock, Loop, SeedTree, logger
from nexus_uav._src.core.components import ComponentSpec, check_siblings, resolve_components
from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.core.peer_inputs import PeerInputs
from nexus_uav._src.physics import NewtonPhysics
from nexus_uav._src.recording import Recorder
from nexus_uav._src.usd.reader import StageData, read_stage
from nexus_uav._src.vehicle.rotors import NoRotor, base_body_index, single_controller_rotors


@dataclass(slots=True)
class Assembly:
    """The shared component bundle: everything but the run loop."""

    clock: Any
    physics: Any
    commands: list  # the command elements the vehicle declares, each rotor's ESC among them
    actuators: list  # the actuators the vehicle declares, each rotor's motor among them
    forces: list  # the force elements the vehicle declares, each rotor's propeller among them
    sensors: list
    controllers: list
    sink: Any  # the recording sink, or None for no recording
    prims: dict  # the declared components on each prim, by the prim's path, for the vehicle's connections


# The roles the vehicle declares per part, in the order their stages run each substep: the chain's direction.
ELEMENT_ROLES = ("command", "actuator", "force")


def build_component(spec: ComponentSpec, ctx: BuildContext):
    """Construct one declared component uniformly via ``spec.cls.from_usd(ctx, spec.kwargs)``."""
    component = spec.cls.from_usd(ctx, spec.kwargs)
    component.name = ctx.instance_name
    return component


def declared_elements(
    physics,
    source,
    components,
    instance: int,
    *,
    specs: list[ComponentSpec] | None = None,
    build_ctx: BuildContext | None = None,
    connections: dict | None = None,
    seedtree: SeedTree | None = None,
) -> list[tuple]:
    """Every command element, actuator and force element the vehicle declares, built via ``from_usd(ctx, attrs)``.

    Returns each spec with its component, in the order of the prims.

    Raises:
        ValueError: A class names another schema in ``siblings``, since a component reads only its own schema's
            attributes; the message names the prim and both schemas.
    """
    data = read_stage(source)
    all_specs = (
        specs if specs is not None else resolve_components(data, components, only_roles=frozenset(ELEMENT_ROLES))
    )
    elements = [spec for spec in all_specs if spec.role in ELEMENT_ROLES]
    num_envs = int(getattr(physics, "num_envs", 1))
    base_ctx = (
        build_ctx.with_model(physics.model, num_envs=num_envs)
        if build_ctx is not None
        else BuildContext(
            stage=data.stage,
            model=physics.model,
            num_envs=num_envs,
            run_instance=instance,
        )
    )
    conns = connections if connections is not None else data.connections
    built = []
    for spec in elements:
        check_siblings(spec)
        seed = seedtree.seed_for(spec.prim) if seedtree is not None else None
        prim_ctx = base_ctx.for_prim(spec.prim, seed=seed, inputs=conns.get(spec.prim, {}))
        component = build_component(spec, prim_ctx)
        built.append((spec, component))
    return built


def elements(
    physics, vehicle_usd, components=None, instance: int = 0, *, seed: int | None = None
) -> tuple[list, list, list, list]:
    """The command elements, the actuators and the force elements the vehicle declares, each rotor's ESC, motor
    and propeller among them, as the three lists a loop takes, then the same-prim and authored element connections:
    what an example's own assembly builds beside its controller.
    """
    source = (
        getattr(vehicle_usd, "stage_data", None) or getattr(vehicle_usd, "stage", None) or vehicle_usd.cfg["usd_path"]
    )
    data = read_stage(source)
    try:
        single_controller_rotors(data, consumer="elements")
    except NoRotor:
        pass
    run_seed = seed if seed is not None else getattr(physics, "cfg", {}).get("seed", 42)
    built = declared_elements(physics, data, components, instance, seedtree=SeedTree(run_seed))
    lists = [[component for spec, component in built if spec.role == role] for role in ELEMENT_ROLES]
    by_prim = _by_prim((spec.prim, component) for spec, component in built)
    declared_non_elements = {prim for prim, _, _ in data.declarations if prim not in by_prim}
    element_conns: dict[str, dict[str, list[str]]] = {}
    for reader_prim, inputs in data.connections.items():
        if reader_prim not in by_prim:
            continue
        kept = {
            sig: targets
            for sig, targets in inputs.items()
            if not (targets and all(t in declared_non_elements for t in targets))
        }
        if kept:
            element_conns[reader_prim] = kept
    links = same_prim_links(by_prim, element_conns)
    links.extend(_resolve_authored_links(by_prim, element_conns, physics))
    return (*lists, links)


def assemble(
    physics,
    vehicle_usd,
    cfg: dict,
    *,
    controllers,
    rerun: bool = False,
    viewer: bool = True,
    debug: bool = False,
    components=None,
    settings: dict | None = None,
    record_to_rrd: str | None = None,
    sink=None,
    instance: int = 0,
    specs: list[ComponentSpec] | None = None,
    stage_data: StageData | None = None,
    build_ctx: BuildContext | None = None,
    connections: dict | None = None,
    seedtree: SeedTree | None = None,
) -> Assembly:
    """Assemble the shared core components around the constructed ``physics`` and the
    caller-supplied ``controllers``; which controllers fly is the launch layer's decision.
    ``components`` is the registry that resolves each sensor's schema, ``None`` for the default one.
    ``settings`` is the run's effective configuration for the viewer's Settings tab; the launch
    glue passes the tested-config receipt. ``record_to_rrd`` is where the recording goes when the run
    writes one, ``None`` for a new run folder of its own. ``instance`` is the run's instance, handed
    to components on :class:`~nexus_uav.BuildContext`.
    """
    from nexus_uav._src.vehicle.sensors.declared import build_sensors, sensor_specs

    dt = cfg["physics"]["dt"]
    rtf = cfg["physics"].get("rtf", 0)
    usd_path = vehicle_usd.cfg["usd_path"]
    data = (
        stage_data
        if stage_data is not None
        else read_stage(
            getattr(vehicle_usd, "stage_data", None) or getattr(vehicle_usd, "stage", None) or usd_path,
            cache_dir=cfg.get("cache_dir") or vehicle_usd.cfg.get("cache_dir"),
        )
    )
    num_envs = int(getattr(physics, "num_envs", 1))
    model_ctx = (
        build_ctx.with_model(physics.model, num_envs=num_envs)
        if build_ctx is not None
        else BuildContext(
            stage=data.stage, model=physics.model, num_envs=num_envs, run_instance=instance, vehicle_file=usd_path
        )
    )
    resolved_seedtree = seedtree if seedtree is not None else SeedTree(cfg.get("seed", 42))
    resolved_specs = (
        specs
        if specs is not None
        else resolve_components(data, components, only_roles=frozenset((*ELEMENT_ROLES, "sensor")))
    )
    built = declared_elements(
        physics,
        data,
        components,
        instance,
        specs=resolved_specs,
        build_ctx=model_ctx,
        connections=connections,
        seedtree=resolved_seedtree,
    )
    commands, actuators, forces = (
        [component for spec, component in built if spec.role == role] for role in ELEMENT_ROLES
    )

    s_specs = (
        [spec for spec in resolved_specs if spec.role == "sensor"]
        if specs is not None
        else sensor_specs(data, components)
    )
    sensors = build_sensors(
        s_specs,
        usd_path=usd_path,
        stage=data.stage,
        model=physics.model,
        seedtree=resolved_seedtree,
        instance=instance,
        build_ctx=model_ctx,
        connections=connections,
    )
    # The central Rerun recording, §10: built here because it needs the physics Model; the import is
    # lazy so rerun is only pulled in when logging is on. Resilient: a logging stack that fails to
    # build must never block the flight; warn and fly without the sink.
    if sink is None and rerun:
        try:
            from nexus_uav._src.logging import build_rerun_sink

            sink = build_rerun_sink(
                physics.model, viewer=viewer, base=physics.base_index, record_to_rrd=record_to_rrd, debug=debug,
                settings=settings,
            )  # fmt: skip
        except MissingExtraError:
            raise
        except Exception as exc:
            from nexus_uav._src.core import logger

            logger.warning(f"Rerun recording disabled (logging stack unavailable): {exc}")

    return Assembly(
        clock=Clock(dt, rtf=rtf),
        physics=physics,
        commands=commands,
        actuators=actuators,
        forces=forces,
        sensors=sensors,
        controllers=list(controllers),
        sink=sink,
        prims=_by_prim([*zip([spec.prim for spec in s_specs], sensors, strict=True), *((s.prim, c) for s, c in built)]),
    )


def _by_prim(placed) -> dict[str, list]:
    """The components on each prim, by the prim's path, from `placed`, pairs of a prim's path and its component in
    build order: a rotor's body holds its ESC, its motor and its propeller.
    """
    out: dict[str, list] = {}
    for prim, component in placed:
        out.setdefault(prim, []).append(component)
    return out


def same_prim_links(
    by_prim: dict[str, list],
    authored: dict | None = None,
    *,
    connected_readers: set[tuple[int, str]] | frozenset[tuple[int, str]] | None = None,
) -> list[tuple]:
    """The connections a reader takes from its own prim with nothing authored: for each input of one value that
    another component on the reader's prim writes, that writer, so a rotor's motor reads the voltage of the ESC on
    its body. `by_prim` holds the components on each prim, by the prim's path, so two prims that share a name
    stay apart. `authored` are the vehicle's connections by prim: a connection on the reader's prim wins for the
    component it connects, the one :func:`_reader` picks. `connected_readers` skips specific ``(id(reader), signal)``
    pairs wired through explicit Python ``component_inputs()`` without hijacking sibling components on the prim.
    """
    links: dict[tuple[int, str], tuple] = {}
    for prim, components in by_prim.items():
        # Each authored input by its reader, so a reader with two keeps both.
        connected = {(id(_reader(by_prim, prim, signal)), signal) for signal in (authored or {}).get(prim, {})}
        if connected_readers:
            connected |= set(connected_readers)
        for reader in components:
            for stage in reader.stages():
                for signal in stage.reads:
                    if (id(reader), signal.name) in connected or typing.get_origin(signal.type) is list:
                        continue
                    writer = next(
                        (c for c in components if c is not reader and _output(c, signal.name) is not None), None
                    )
                    if writer is not None:
                        links[id(reader), signal.name] = (reader, signal.name, writer, signal.name)
    return list(links.values())


def _reader(by_prim: dict, prim: str, signal: str):
    """The component on `prim` a connection of `signal` on that prim connects: the first that reads the signal,
    else the prim's first, which an error names.
    """
    return next((c for c in by_prim[prim] if _reads(c, signal)), by_prim[prim][0])


def _writer(by_prim: dict, prim: str, signal: str, *, exclude: Any = None):
    """The component on `prim` whose stages write `signal`, or ``None``: the one a connection to that prim names."""
    return next((c for c in by_prim.get(prim, []) if c is not exclude and _output(c, signal) is not None), None)


# Default scenario. No sensor entry, by design: the scene's PhysicsScene authors its geodetic origin
# and the world's values, which the model holds, and the sensor suite, which sensors exist + their
# noise/mount params, lives in the vehicle USD as applied sensor schemas, the same as the rotors.
DEFAULT_SCENARIO = {
    "physics": {"enabled": True, "dt": 0.004, "force_cpu": False, "rtf": 0, "solver": "mujoco"},
    # No rotor entry, by design. Each rotor's values, its channel, its ESC's duty map and bus, its motor's
    # constants and its propeller's coefficients, live in the vehicle USD, declared on its body, and
    # nexus_uav._src.vehicle.rotors.rotors() reads them; since the USD is content-hashed, the vehicle hash pins the rotors, not any config.
}


def build_scenario() -> dict:
    return copy.deepcopy(DEFAULT_SCENARIO)


def _link_ends(
    peers: dict,
    connections: dict,
    by_prim: dict,
    *,
    peer_targets: dict[str, dict[str, list[tuple[str, Any]]]] | None = None,
) -> dict:
    """The loop end of each configured peer's wired inputs, by the peer's prim: for each connection on a peer's prim,
    the outputs its targets' components declare under the signal's name, from which the end declares what it reads.
    A peer whose prim wires nothing has no end.

    Raises:
        ValueError: A target declares no component, or its component writes no signal of that name; the message
            names the peer's prim, the signal and the target.
    """
    ends = {}
    for prim, peer in peers.items():
        inputs = {}
        if peer_targets and prim in peer_targets:
            for signal, targets in peer_targets[prim].items():
                outputs = []
                for target_prim, component in targets:
                    output = _output(component, signal) if component is not None else None
                    if output is None:
                        raise ValueError(
                            f"{prim} connects {signal!r} to {target_prim}, which writes no {signal!r}: a peer's "
                            "input targets the components that write the signal"
                        )
                    outputs.append(output)
                inputs[signal] = outputs
        else:
            for signal, targets in connections.get(prim, {}).items():
                outputs = []
                for target in targets:
                    component = _writer(by_prim, target, signal)
                    output = _output(component, signal) if component is not None else None
                    if output is None:
                        what = "declares no component" if target not in by_prim else f"writes no {signal!r}"
                        raise ValueError(
                            f"{prim} connects {signal!r} to {target}, which {what}: a peer's input targets the prims "
                            "whose components write the signal"
                        )
                    outputs.append(output)
                inputs[signal] = outputs
        if inputs:
            ends[prim] = PeerInputs(peer, inputs)
    return ends


def _output(component, name: str):
    """The signal `name` among the outputs the stages of `component` declare, or ``None``."""
    return next((signal for stage in component.stages() for signal in stage.writes if signal.name == name), None)


def _reads(component, name: str) -> bool:
    """Whether a stage of `component` reads the signal `name`."""
    return _read_signal(component, name) is not None


def _read_signal(component, name: str):
    """The signal `name` among the inputs the stages of `component` declare, or ``None``."""
    return next((signal for stage in component.stages() for signal in stage.reads if signal.name == name), None)


def resolve_device(cfg: dict) -> str:
    """Select + activate the Warp device for this build, returning its name. ``physics.force_cpu``
    forces CPU, the bit-exact determinism authority; otherwise prefer CUDA when available so
    the live sim runs on the GPU and the captured strategy can engage, falling
    back to CPU when there is no CUDA device. Must run *before* ``NewtonPhysics`` builds the model, as
    the model + state live on the active device. Newton's own default device is CPU, so a non-CPU
    run must set CUDA explicitly here, not rely on the Warp default.
    """
    if cfg["physics"].get("force_cpu") or not wp.is_cuda_available():
        wp.set_device("cpu")
        return "cpu"
    wp.set_device("cuda:0")
    return "cuda:0"


def build_physics(vehicle: str, cfg: dict, vehicle_usd):
    """Select the Warp device and build the plant of `vehicle` from its resolved USD: what :func:`build_loop`
    builds first, and what the run's builder builds before it for a declared class that needs the model.

    Raises:
        ValueError: `vehicle_usd` is ``None`` or the stage holds a malformed rotor declaration.
    """
    logger.info(f"device: {resolve_device(cfg)}")
    if vehicle_usd is None:
        raise ValueError(f"vehicle_usd is required for {vehicle!r} (resolve it with resolve_vehicle_usd)")
    physics = NewtonPhysics(vehicle_usd=vehicle_usd, cfg=cfg)
    rotor_source = vehicle_usd.rotors if getattr(vehicle_usd, "rotors", None) is not None else vehicle_usd
    physics.set_base_index(base_body_index(physics.model, rotor_source))
    return physics


def _resolve_reader_links(
    by_prim: dict[str, list],
    reader: str,
    reading: Any,
    signal: str,
    writers: list[Any],
    physics: Any,
    phys_outputs: dict,
) -> list[tuple]:
    """Resolve explicit target prim paths or ``(prim, component)`` pairs for one specific ``reading`` component."""
    links: list[tuple] = []
    read_sig = _read_signal(reading, signal)
    is_list = read_sig is not None and typing.get_origin(read_sig.type) is list
    if read_sig is not None and len(writers) > 1 and not is_list:
        reader_name = getattr(reading, "name", None) or type(reading).__name__
        writer_labels = " and ".join(w[0] if isinstance(w, tuple) else str(w) for w in writers)
        raise ValueError(
            f"{reader_name} on {reader} connects {signal!r} to {writer_labels}: a connection on an "
            "input of one value names one writer, and a list input takes several"
        )
    expected_type = typing.get_args(read_sig.type)[0] if is_list else (read_sig.type if read_sig is not None else None)
    for entry in writers:
        if isinstance(entry, tuple):
            writer, explicit_comp = entry
            if explicit_comp is not None and _output(explicit_comp, signal) is not None:
                links.append((reading, signal, explicit_comp, signal))
                continue
            target_name = getattr(explicit_comp, "name", None) or type(explicit_comp).__name__
            reader_name = getattr(reading, "name", None) or type(reading).__name__
            raise ValueError(
                f"{reader_name} on {reader} connects {signal!r} to {target_name} on {writer}, which writes no {signal!r}"
            )
        writer = entry
        component = _writer(by_prim, writer, signal, exclude=reading)
        if component is not None:
            links.append((reading, signal, component, signal))
        elif writer in phys_outputs and (expected_type is None or phys_outputs[writer].type is expected_type):
            links.append((reading, signal, physics, phys_outputs[writer].name))
        elif writer in by_prim:
            target_comp = by_prim[writer][0]
            target_name = getattr(target_comp, "name", None) or type(target_comp).__name__
            reader_name = getattr(reading, "name", None) or type(reading).__name__
            raise ValueError(
                f"{reader_name} on {reader} connects {signal!r} to {target_name} on {writer}, which writes no {signal!r}"
            )
        elif writer in phys_outputs:
            reader_name = getattr(reading, "name", None) or type(reading).__name__
            out_type = phys_outputs[writer].type
            raise ValueError(
                f"{reader_name} on {reader} connects {signal!r} to {writer}, whose output is "
                f"{getattr(out_type, '__name__', out_type)}, not {getattr(expected_type, '__name__', expected_type)}"
            )
        else:
            who = type(reading).__name__
            raise ValueError(
                f"{who} on {reader} connects {signal!r} to {writer}, which declares no component and is no "
                "body or joint of the model"
            )
    return links


def _resolve_authored_links(
    by_prim: dict[str, list],
    connections: dict | None,
    physics: Any,
    *,
    skip_readers: set[tuple[int, str]] | frozenset[tuple[int, str]] | None = None,
) -> list[tuple]:
    """Resolve authored ``nexus:inputs:*`` connections against built components and physics outputs."""
    links: list[tuple] = []
    phys_outputs = getattr(getattr(physics, "outputs", None), "by_label", {})
    for reader, inputs in (connections or {}).items():
        for signal, writers in inputs.items():
            if reader not in by_prim:
                raise ValueError(
                    f"{reader} connects {signal!r} to {' and '.join(writers)}, and declares no component itself"
                )
            reading = _reader(by_prim, reader, signal)
            if skip_readers and (id(reading), signal) in skip_readers:
                continue
            links.extend(_resolve_reader_links(by_prim, reader, reading, signal, writers, physics, phys_outputs))
    return links


def _resolve_component_links(
    by_prim: dict[str, list],
    component_connections: list[tuple[str, Any, str, list[Any]]] | None,
    physics: Any,
) -> list[tuple]:
    """Resolve explicit per-component ``component_inputs()`` targets without hijacking sibling components."""
    if not component_connections:
        return []
    links: list[tuple] = []
    phys_outputs = getattr(getattr(physics, "outputs", None), "by_label", {})
    for reader_prim, reading, signal, writers in component_connections:
        links.extend(_resolve_reader_links(by_prim, reader_prim, reading, signal, writers, physics, phys_outputs))
    return links


def resolve_wiring(
    assembly: Assembly,
    *,
    prims: dict | None = None,
    peer_inputs: dict | None = None,
    connections: dict | None = None,
    peer_connections: dict[str, dict[str, list[tuple[str, Any]]]] | None = None,
    component_connections: list[tuple[str, Any, str, list[Any]]] | None = None,
    physics: Any = None,
) -> tuple[dict, list[tuple]]:
    """Resolve peer input ends, same-prim links, authored ``nexus:inputs:*`` connections, and flight-controller defaults."""
    by_prim: dict[str, list[Any]] = {prim: list(comps) for prim, comps in assembly.prims.items()}
    for prim, entry in (prims or {}).items():
        bucket = by_prim.setdefault(prim, [])
        items = entry if isinstance(entry, list | tuple) else (entry,)
        for component in items:
            if component not in bucket:
                bucket.append(component)
    ends = _link_ends(peer_inputs or {}, connections or {}, by_prim, peer_targets=peer_connections)
    for prim, end in ends.items():
        bucket = by_prim.setdefault(prim, [])
        if end not in bucket:
            bucket.append(end)
    resolved_comp_conns: list[tuple[str, Any, str, list[Any]]] = list(component_connections or ())
    if peer_connections:
        for prim, end in ends.items():
            for sig, targets in peer_connections.get(prim, {}).items():
                resolved_comp_conns.append((prim, end, sig, targets))
    connected_readers = {(id(comp), sig) for _, comp, sig, _ in resolved_comp_conns}
    links = same_prim_links(by_prim, connections, connected_readers=connected_readers)
    links.extend(_resolve_authored_links(by_prim, connections, physics, skip_readers=connected_readers))
    links.extend(_resolve_component_links(by_prim, resolved_comp_conns, physics))
    # Auto-bind unwired command elements reading ``controls`` (such as Pure Plant rotor ESCs with no
    # authored ``nexus:inputs:controls``) to the run's flight controller, skipping auxiliary controllers
    # that opt out with ``auto_wire_controls = False`` (such as GimbalController).
    wired_controls = {id(reader) for reader, signal, *_ in links if signal == "controls"}
    unwired_cmds = [cmd for cmd in assembly.commands if _reads(cmd, "controls") and id(cmd) not in wired_controls]
    if unwired_cmds and assembly.controllers:
        controls_writers = [c for c in assembly.controllers if _output(c, "controls") is not None]
        flight_ctrls = [c for c in controls_writers if getattr(c, "auto_wire_controls", True)]
        if len(flight_ctrls) == 1:
            target_ctrl = flight_ctrls[0]
            for cmd in unwired_cmds:
                links.append((cmd, "controls", target_ctrl, "controls"))
        elif len(flight_ctrls) == 0 and controls_writers:
            raise CatalogValueError(
                "unwired rotor ESCs have no flight controller (only auxiliary controllers with "
                "auto_wire_controls=False, such as a gimbal, are present); pass --preset sitl or "
                "Sim(..., components=[...])"
            )
        elif len(flight_ctrls) > 1:
            names = ", ".join(c.name or type(c).__name__ for c in flight_ctrls)
            readers = ", ".join(cmd.name or type(cmd).__name__ for cmd in unwired_cmds)
            raise ValueError(
                f"ambiguous flight controllers writing 'controls' ({names}) for unwired command element(s) "
                f"{readers}; pass only one flight controller, drop the conflicting --preset, or wire "
                "nexus:inputs:controls explicitly"
            )
    return ends, links


def build_loop(
    vehicle: str,
    cfg: dict,
    vehicle_usd=None,
    *,
    controllers,
    estimators=(),
    guidances=(),
    specs: list[ComponentSpec] | None = None,
    stage_data: StageData | None = None,
    build_ctx: BuildContext | None = None,
    rerun: bool = False,
    viewer: bool = True,
    debug: bool = False,
    peers=(),
    deferred_peers=(),
    peer_links=None,
    peer_inputs=None,
    connections=None,
    prims=None,
    preroll_timeout: float = 30.0,
    exchange_timeout: float | None = 2.0,
    max_steps: int | None = None,
    settings: dict | None = None,
    components=None,
    record_to_rrd: str | None = None,
    sink=None,
    instance: int = 0,
    physics=None,
    assembly: Assembly | None = None,
    wiring: tuple[dict, list[tuple]] | None = None,
) -> Loop:
    """The core loop: the one ``NewtonPhysics`` + the one shared assembly around the
    caller-supplied ``controllers``, ``estimators`` and ``guidances``.

    Args:
        vehicle: The vehicle's label, named in error messages and logs.
        cfg: The scenario dictionary with ``physics`` settings, scene path, and seed.
        vehicle_usd: Resolved :class:`~nexus_uav._src.physics.vehicle.VehicleUsd` for the vehicle.
        controllers: Constructed controllers to pass to :class:`~nexus_uav._src.core.loop.Loop`.
        estimators: Constructed estimators to pass to :class:`~nexus_uav._src.core.loop.Loop`.
        guidances: Constructed guidances to pass to :class:`~nexus_uav._src.core.loop.Loop`.
        specs: Optional pre-resolved component specs from single-pass stage reading.
        stage_data: Optional pre-parsed :class:`~nexus_uav._src.usd.reader.StageData`.
        build_ctx: Optional run-level :class:`~nexus_uav.BuildContext`.
        rerun: When true and ``sink`` is ``None``, create the default Rerun recording sink after
            authored connection validation succeeds.
        viewer: Open the live Rerun viewer when ``rerun`` is true.
        debug: Enable verbose Rerun logging when ``rerun`` is true.
        peers: Peers already started by the caller, owned and stopped by the returned loop.
        deferred_peers: Pass-two peers defining ``set_peer_ports`` started after components connect and proxies bind.
        peer_links: Required peers by name, such as ``ovrtx``, handed to components at ``connect``.
        peer_inputs: Configured peers by key whose sensor inputs wire into the loop.
        connections: Authored ``nexus:inputs:*`` map of reader prim to signal name to target prim paths.
        prims: Mapping of already-constructed scope prim paths to component instances.
        preroll_timeout: Seconds to wait for peers to dial in and answer on the first tick.
        exchange_timeout: Per-tick timeout in seconds waiting for a lockstep controller's reply, or ``None`` to wait indefinitely.
        max_steps: Optional tick limit; ``None`` runs until a controller or guidance ends the run.
        settings: Tested-config receipt recorded with the run and displayed in the viewer.
        components: Optional :class:`~nexus_uav._src.core.registry.Registry` overriding the install's.
        record_to_rrd: Output ``.rrd`` path when ``rerun`` is true.
        sink: Optional caller-owned :class:`~nexus_uav.RecordingSink`.
        instance: Run instance index threaded into :class:`~nexus_uav.BuildContext`.
        physics: Optional pre-built :class:`~nexus_uav._src.physics.NewtonPhysics`; built here when ``None``.
        assembly: Optional pre-built :class:`Assembly` reused instead of constructing sensors and elements twice.
        wiring: Optional pre-resolved ``(peer_input_ends, connection_links)`` tuple from :func:`resolve_wiring`.

    Returns:
        The assembled :class:`~nexus_uav._src.core.loop.Loop`.

    Raises:
        ValueError: An authored connection names a missing reader or target prim, targets a component
            that doesn't write the requested signal, targets a physics body or joint output of an
            incompatible type, or connects two or more writers to a non-list input.
    """
    if physics is None:
        physics = build_physics(vehicle, cfg, vehicle_usd)
    seedtree = SeedTree(cfg.get("seed", 42))
    prims_map = dict(prims or {})

    a = (
        assembly
        if assembly is not None
        else assemble(
            physics, vehicle_usd, cfg,
            controllers=controllers, rerun=False, viewer=viewer, debug=debug, components=components, settings=settings,
            record_to_rrd=record_to_rrd, sink=sink, instance=instance, specs=specs, stage_data=stage_data,
            build_ctx=build_ctx, connections=connections, seedtree=seedtree,
        )
    )  # fmt: skip
    cmd_ids = {id(c) for c in a.commands if _reads(c, "controls")}
    explicitly_wired_prims = {
        prim
        for prim, sigs in (connections or {}).items()
        if sigs.get("controls") and all(t in prims_map for t in sigs["controls"])
    }
    unmatched_cmds = {
        id(c)
        for prim, comps in a.prims.items()
        if prim not in explicitly_wired_prims
        for c in comps
        if id(c) in cmd_ids
    }
    if unmatched_cmds and (stage_data is not None or vehicle_usd is not None):
        data = (
            stage_data
            if stage_data is not None
            else read_stage(
                getattr(vehicle_usd, "stage_data", None)
                or getattr(vehicle_usd, "stage", None)
                or vehicle_usd.cfg["usd_path"],
                cache_dir=vehicle_usd.cfg.get("cache_dir"),
            )
        )
        authored_controllers = sorted(
            {
                target
                for prim, comps in a.prims.items()
                if any(id(c) in cmd_ids for c in comps)
                for target in data.connections.get(prim, {}).get("controls", ())
            }
        )
        if len(authored_controllers) > 1:
            raise ValueError(
                f"build_loop does not support rotors driven by multiple controllers ({authored_controllers}); "
                "fly the vehicle through Sim with its declared controllers"
            )
    ends, links = (
        wiring
        if wiring is not None
        else resolve_wiring(a, prims=prims_map, peer_inputs=peer_inputs, connections=connections, physics=physics)
    )
    active_sink = a.sink
    owned_sink = False
    if active_sink is None and rerun:
        try:
            from nexus_uav._src.logging import build_rerun_sink

            active_sink = build_rerun_sink(
                physics.model, viewer=viewer, base=physics.base_index, record_to_rrd=record_to_rrd, debug=debug,
                settings=settings,
            )  # fmt: skip
            owned_sink = True
        except MissingExtraError:
            raise
        except Exception as exc:
            logger.warning(f"Rerun recording disabled (logging stack unavailable): {exc}")
    try:
        return Loop(
            clock=a.clock,
            physics=a.physics,
            commands=a.commands,
            actuators=a.actuators,
            forces=a.forces,
            sensors=a.sensors,
            controllers=a.controllers,
            estimators=estimators,
            guidances=guidances,
            sink=active_sink,
            recorder=Recorder(),
            links=dict(peer_links or {}),
            peers=peers,
            deferred_peers=deferred_peers,
            peer_inputs=list(ends.values()),
            connections=links,
            preroll_timeout=preroll_timeout,
            exchange_timeout=exchange_timeout,
            max_steps=max_steps,
            num_envs=int(getattr(a.physics, "num_envs", 1)),
            settings=settings,
        )
    except BaseException:
        if owned_sink and active_sink is not None and callable(close := getattr(active_sink, "close", None)):
            close()
        raise
