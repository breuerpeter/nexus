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
each input's writers. A component whose
class states ``needs_instance`` takes the instance too. The run claims one instance on this machine when it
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
:mod:`nexus_uav._src.peers.pins` and the peer's own ``check_pin``, and the receipt records each started
peer's pin and each declaration with the class it resolved to. What a class requires starts first, so the render
stage populates while the declared peers, PX4 among them, build and the physics compiles.
"""

from __future__ import annotations

import pathlib

import warp as wp

from nexus_uav._src.assets.resolver import default_cache
from nexus_uav._src.config import Catalog, LaunchConfig, ResolvedLaunch, Runtime, resolve
from nexus_uav._src.core import Loop
from nexus_uav._src.core.components import ComponentSpec, PeerSpec, instance_name, resolve_declarations, run_keywords
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.registry import Registry
from nexus_uav._src.core.run_folder import run_folder
from nexus_uav._src.peers import CLOCKS, instance, pins
from nexus_uav._src.peers.files import run_files
from nexus_uav._src.peers.serial import SerialLink
from nexus_uav._src.physics import VehicleUsd
from nexus_uav._src.usd import peer_names
from nexus_uav._src.usd.reader import read_connections, read_serial_lines

from .assembly import build_loop, build_physics, build_scenario
from .components import SCOPE_ROLES, scope_specs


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
    vehicle_usd = VehicleUsd({"usd_path": resolved.vehicle_usd_path})
    return vehicle_usd, resolved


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


def _known_peers(registry: Registry, extra_classes=()) -> list[str]:
    """Peer names valid for ``nexus.<name>.ref`` pin files: shipped peers, registered peer schemas,
    and any peers in ``extra_classes``.
    """
    registered = {peer for schema, peer in peer_names().items() if schema in registry}
    return sorted({*pins.shipped(), *registered, *(cls.name for cls in extra_classes)})


def _vehicle_peer_classes(usd: str, registry: Registry) -> list[type]:
    """Peer classes declared on `usd` or required by its declared components that `registry` resolves."""
    from nexus_uav._src.core.components import is_peer
    from nexus_uav._src.usd.reader import read_declarations

    classes: list[type] = []
    for _prim, schema, _kwargs in read_declarations(usd):
        cls = registry.resolve(schema)
        if cls is None:
            continue
        if is_peer(cls):
            classes.append(cls)
            continue
        for name in getattr(cls, "requires", ()):
            peer_cls = registry.resolve(name)
            if peer_cls is not None:
                classes.append(peer_cls)
    return classes


def _catalog_sources(cfg: dict, catalogs=None):
    """The catalog sources a self-assembled run loaded: explicit `catalogs`, else `cfg["catalogs"]`
    threaded by :func:`resolve_scenario`, else the catalogs :func:`catalog_sources` discovers.
    """
    from nexus_uav._src.config.catalog import CatalogSource, catalog_sources

    raw = catalogs if catalogs is not None else (cfg["catalogs"] if "catalogs" in cfg else catalog_sources())
    return [item if isinstance(item, CatalogSource) else CatalogSource.model_validate(item) for item in raw]


def resolve_scenario(
    launch: LaunchConfig,
    *,
    catalog: Catalog | None = None,
    cache_dir: str | pathlib.Path | None = None,
    components: Registry | None = None,
) -> tuple[VehicleUsd, ResolvedLaunch, dict]:
    """Resolve *launch* to ``(vehicle_usd, resolved, scenario cfg)``: the shared front half of
    any loop assembly. ``build_from_launch`` builds the vehicle's declarations on it; a
    self-assembled example, with its own controller plus actuator plus physics, starts from this and
    hands the built loop to ``Sim._from_loop``.

    Checks every ``nexus.<name>.ref`` pin file beside the catalogs this run loaded so a stale pin file
    fails self-assembled runs as loudly as ``build_from_launch``, and threads those catalog sources as
    plain dicts into ``cfg["catalogs"]`` for :func:`required_sensors` and :func:`required`.
    """
    vehicle_usd, resolved = resolve_vehicle_usd(launch, catalog, cache_dir=cache_dir)
    registry = components if components is not None else Registry()
    known = _known_peers(registry, _vehicle_peer_classes(resolved.vehicle_usd_path, registry))
    pins.check(resolved.tested_config.catalogs, known)
    cfg = _scenario_from_receipt(resolved.tested_config.runtime)
    _thread_scene(cfg, resolved)
    cfg["catalogs"] = [source.model_dump(mode="json") for source in resolved.tested_config.catalogs]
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
) -> Loop:
    """Resolve *launch* and build the run the vehicle declares around its controllers.

    ``components`` is the registry that resolves each name the run resolves to its class: each schema the
    vehicle applies, a component's or a peer's, and the name a class requires a peer by. Its own rows answer
    first and the install answers the rest; ``None`` takes the install alone. A test sends a peer to its fake
    with a row of its own. ``run_dir`` is the folder the run writes its files to, see
    :func:`~nexus_uav._src.core.run_folder.run_folder`; ``None`` takes a new one.

    Raises:
        ValueError: The vehicle declares no controller, a controller, an estimator or a guidance off its
            ``Scope`` or two on one, a schema no class claims, a component schema that states no role or two, a peer that
            fails its own check of the values its schema authors, or a class requires a peer no class
            claims, or a peer's serial line targets a prim that declares no other peer, or two lines reach one
            peer from prims of one name, or a pin file beside a catalog names no peer, or a peer's pin isn't in
            its form; raised before any peer starts.
        FileNotFoundError: The launch names an override layer with no file behind it.
        FileExistsError: ``run_dir`` holds files already; raised before any peer starts.
        RunError: A peer couldn't start, the render stage for RTX sensors or the PX4 peer among them; the
            message names the peer and its error.
    """
    vehicle_usd, resolved = resolve_vehicle_usd(launch, catalog, cache_dir=cache_dir)
    if cfg is None:
        cfg = _scenario_from_receipt(resolved.tested_config.runtime)
    _thread_scene(cfg, resolved)
    label = resolved.tested_config.vehicle or "vehicle"
    registry = components if components is not None else Registry()
    usd = resolved.vehicle_usd_path
    specs, declared = resolve_declarations(usd, registry)
    roles = {role: scope_specs(usd, role, registry) for role in SCOPE_ROLES}
    required = _required(specs, registry)
    # Every pin file beside a catalog names a peer the install knows, one shipped, one whose schema the registry
    # maps, or one the run starts, and the pin of each peer the run starts is in its form, before any peer starts,
    # so a stale or broken pin file fails each run, not only the runs of its peer.
    layers = resolved.tested_config.catalogs
    classes = [spec.cls for spec in declared] + list(required.values())
    pins.check(layers, _known_peers(registry, classes))
    found = {cls.name: (cls, pins.resolve(cls.name, layers)) for cls in classes}
    peer_pins = {name: cls.check_pin(pin) if pin is not None else None for name, (cls, pin) in found.items()}
    _check_clocks(classes, launch.runtime.rtf)
    # Every file the run writes lands in one folder: the recording and each peer's logs.
    logs = run_folder(run_dir)
    # The run numbers every address its declared peers use from one instance; with none, an autopilot started
    # elsewhere dials instance 0's.
    claim = instance.claim(spec.cls for spec in declared) if declared else None
    run = {
        "instance": claim.instance if claim is not None else 0,
        "log_dir": logs,
        "files": run_files(usd, resolved.scene_usd_path),
        # The two root files by role, and where the scene sits, for what draws the run: the render stage.
        "vehicle_file": usd,
        "scene_file": resolved.scene_usd_path,
        "scene_start": resolved.tested_config.scene_start,
        "cache_dir": cache_dir or default_cache(),
        "clean": launch.runtime.clean,
    }
    resolved.tested_config.peers = {name: pin for name, pin in peer_pins.items() if pin is not None}
    resolved.tested_config.declarations = [_declaration(spec) for spec in [*specs, *declared]]
    started: list = []
    links: list = []
    try:
        # Every serial link exists before any peer starts, so each end's path is a device when its peer opens it.
        links, ends = _serial_links(declared, read_serial_lines(usd))
        connections = read_connections(usd)
        # The build makes each peer before any starts, so a peer that fails its own check fails the run first.
        made = [
            _peer(spec.cls, spec.kwargs, peer_pins[spec.cls.name], run, spec.prim, ends, connections.get(spec.prim, {}))
            for spec in declared
        ]
        needed = {name: _peer(cls, {}, peer_pins[cls.name], run, None, ends) for name, cls in required.items()}
        # What a class requires starts first: the render stage populates while the declared peers build and the
        # physics compiles.
        for peer in needed.values():
            _start(peer, started)
        # A declared class that needs the model has the physics built here, before any declared peer starts, so
        # a declaration the model fails stops the run before PX4 boots. A run with no such class builds the
        # physics in the assembly, while its peers boot.
        modelled = any(_needs_model(spec) for specs in roles.values() for spec in specs)
        physics = build_physics(label, cfg, vehicle_usd) if modelled else None
        built = {
            role: [_component(spec, run["instance"], physics, connections) for spec in specs]
            for role, specs in roles.items()
        }
        # A declared peer starts here, before the assembly: PX4's start builds PX4 incrementally, which must
        # stay outside the sim's preroll window, GH #39, and PX4 boots while the physics compiles.
        for peer in made:
            _start(peer, started)
        # output.log/view → the Logger, which writes the .rrd or serves :9876; neither → no recording.
        return build_loop(
            label,
            cfg,
            vehicle_usd=vehicle_usd,
            controllers=built["controller"],
            instance=run["instance"],
            estimators=built["estimator"],
            guidances=built["guidance"],
            # The serial links close with the peers, and the run's instance stays held until the loop has stopped
            # every peer.
            peers=[*started, *links, *([claim] if claim is not None else [])],
            peer_links=needed,
            peer_inputs={spec.prim: peer for spec, peer in zip(declared, made, strict=True)},
            connections=connections,
            prims={
                spec.prim: component
                for role, specs in roles.items()
                for spec, component in zip(specs, built[role], strict=True)
            },
            rerun=launch.output.log or launch.output.view,
            viewer=launch.output.view,
            debug=launch.output.debug,
            preroll_timeout=preroll_timeout,
            max_steps=launch.runtime.max_steps,
            # The viewer's Settings tab shows the tested-config receipt, "every input that affects the
            # simulation" per config.receipt, so a recording says what produced it.
            settings=resolved.tested_config.model_dump(mode="json"),
            components=registry,
            record_to_rrd=str(logs / "nexus.rrd"),
            physics=physics,
        )
    except BaseException:
        # The loop never took the peers over, so they stop here, and the instance is free again.
        for peer in [*started, *links]:
            peer.stop()
        if claim is not None:
            claim.stop()
        raise


def required(vehicle_usd, cfg: dict, *, components: Registry | None = None, catalogs=None) -> tuple[dict, list]:
    """What the vehicle's sensors require by name, made and started once as :func:`build_from_launch` does, such
    as the render stage the RTX sensors require, for an assembly that builds its own loop.

    The assembly hands the loop the first value as its ``links`` and the second among its ``peers``, which the
    loop stops when the run ends. The examples build through the one builder once #35 lands, and this goes.

    Args:
        vehicle_usd: The vehicle's ``VehicleUsd``, whose file declares the sensors.
        cfg: The scenario config, carrying the resolved scene and its start.
        components: The registry that resolves the vehicle's schemas and the names a class requires; ``None`` takes
            the install's.
        catalogs: Optional catalog sources for pin validation and resolution; defaults to ``cfg["catalogs"]``
            when set by :func:`resolve_scenario`, else the catalogs discovered from the working directory.

    Returns:
        What the sensors require, by name, and what the run started, to stop with it; both empty for a vehicle
        whose sensors require nothing.

    Raises:
        RunError: What a class requires couldn't start; the message names it and its error.
    """
    from nexus_uav._src.vehicle.sensors.declared import sensor_specs

    registry = components if components is not None else Registry()
    sources = _catalog_sources(cfg, catalogs)
    usd = vehicle_usd.cfg["usd_path"]
    specs = [spec for spec in sensor_specs(usd, registry) if spec.cls.requires]
    req_map = _required(specs, registry) if specs else {}
    pins.check(sources, _known_peers(registry, [*_vehicle_peer_classes(usd, registry), *req_map.values()]))
    if not req_map:
        return {}, []
    _check_clocks(list(req_map.values()), cfg.get("physics", {}).get("rtf", 0))
    # Resolve and check every required peer's pin before constructing or starting any peer.
    peer_pins = {
        name: cls.check_pin(pin) if (pin := pins.resolve(cls.name, sources)) is not None else None
        for name, cls in req_map.items()
    }
    run = {
        "instance": 0,
        "log_dir": run_folder(),
        "files": run_files(usd, cfg.get("scene_usd_path")),
        "vehicle_file": usd,
        "scene_file": cfg.get("scene_usd_path"),
        "scene_start": cfg.get("scene_start"),
        "cache_dir": default_cache(),
        "clean": False,
    }
    needed = {name: _peer(cls, {}, peer_pins[name], run, None, {}) for name, cls in req_map.items()}
    started: list = []
    try:
        for peer in needed.values():
            _start(peer, started)
    except BaseException:
        for peer in started:
            peer.stop()
        raise
    return needed, started


def required_sensors(
    physics, vehicle_usd, cfg: dict, *, components: Registry | None = None, catalogs=None
) -> tuple[list, dict, list]:
    """The sensors the vehicle declares whose class requires something by name, built over `physics`'s model, and
    what they require, made and started by :func:`required`, for an example assembly that builds its own sensors.

    Returns:
        The sensors, then what :func:`required` returns.

    Raises:
        RunError: What a class requires couldn't start; the message names it and its error.
    """
    from nexus_uav._src.core import SeedTree
    from nexus_uav._src.vehicle.sensors.declared import build_sensors, sensor_specs

    registry = components if components is not None else Registry()
    sources = _catalog_sources(cfg, catalogs)
    usd = vehicle_usd.cfg["usd_path"]
    specs = [spec for spec in sensor_specs(usd, registry) if spec.cls.requires]
    if not specs:
        pins.check(sources, _known_peers(registry, _vehicle_peer_classes(usd, registry)))
        return [], {}, []
    sensors = build_sensors(specs, usd_path=usd, model=physics.model, seedtree=SeedTree(cfg.get("seed", 42)))
    needed, started = required(vehicle_usd, cfg, components=registry, catalogs=sources)
    return sensors, needed, started


def _required(specs: list[ComponentSpec], registry: Registry) -> dict[str, type]:
    """Each peer a declared component's class requires, by the name it requires it by, to the class that answers
    that name.

    Raises:
        ValueError: No class answers a name a class requires; the message names the class and the name.
    """
    required = {}
    for spec in specs:
        for name in getattr(spec.cls, "requires", ()):
            cls = registry.resolve(name)
            if cls is None:
                raise ValueError(
                    f"{spec.prim}: {spec.cls.__name__} requires the peer {name!r}, and no class claims it; map it "
                    "with register or a nexus.registry entry point"
                )
            required[name] = cls
    return dict(sorted(required.items()))


def _serial_links(
    declared: list[PeerSpec], lines: dict[str, dict[str, str]]
) -> tuple[list[SerialLink], dict[str, dict[str, str]]]:
    """One serial link per line a declared peer's prim wires, `lines` by prim as :func:`read_serial_lines` reads
    them, and each peer's ends by its prim: ``ends[prim][line]`` is the path of the end of the peer whose prim wires
    `line`, and ``ends[target][name]`` the path of the other peer's end, by the name of the prim that wires it.

    Checks every line before it makes any link, so a line the build rejects leaks no device.

    Raises:
        ValueError: A line targets a prim that declares no other peer this run starts, or two lines reach one peer
            from prims of one name, which couldn't tell their ends apart; the message names the prim and the line.
    """
    peers = {spec.prim for spec in declared}
    wanted: list[tuple[str, str, str]] = []
    taken: dict[tuple[str, str], str] = {}  # the line that named an end of `target` `name`
    for spec in declared:
        for line, target in sorted(lines.get(spec.prim, {}).items()):
            if target not in peers or target == spec.prim:
                raise ValueError(
                    f"{spec.prim}: nexus:serial:{line} targets {target}, which declares no other peer this run starts"
                )
            name = spec.prim.rsplit("/", 1)[-1]
            if (target, name) in taken:
                raise ValueError(
                    f"{spec.prim}: nexus:serial:{line} and {taken[target, name]} both reach {target} from a prim "
                    f"named {name}, so {target} can't tell their ends apart"
                )
            taken[target, name] = f"{spec.prim}.nexus:serial:{line}"
            wanted.append((spec.prim, line, target))
    links: list[SerialLink] = []
    ends: dict[str, dict[str, str]] = {}
    for prim, line, target in wanted:
        link = SerialLink(f"{prim}.nexus:serial:{line}")
        links.append(link)
        ends.setdefault(prim, {})[line] = link.ends[0]
        ends.setdefault(target, {})[prim.rsplit("/", 1)[-1]] = link.ends[1]
    return links, ends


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


def _peer(
    cls: type,
    kwargs: dict,
    pin,
    run: dict,
    prim: str | None,
    ends: dict[str, dict[str, str]],
    wired: dict[str, list[str]] | None = None,
):
    """The peer `cls` makes from its schema's attributes, `kwargs`, its checked `pin`, the run's values, when
    `prim` has an end of a serial line, the keyword ``serial``, its ends by name, and when `prim` wires inputs,
    `wired` by signal, the keyword ``inputs``, each input's writers by instance name in the order its
    relationship targets them.

    Raises:
        ValueError: The peer fails its own check of its values; the message names its prim.
    """
    serial = {"serial": ends[prim]} if prim in ends else {}
    names = {signal: tuple(instance_name(target) for target in targets) for signal, targets in (wired or {}).items()}
    inputs = {"inputs": names} if names else {}
    try:
        return cls(**kwargs, pin=pin, **run, **serial, **inputs)
    except ValueError as exc:
        raise ValueError(f"{prim}: {exc}" if prim else str(exc)) from exc


def _needs_model(spec: ComponentSpec) -> bool:
    """Whether the class of `spec` states ``needs_model``."""
    return bool(getattr(spec.cls, "needs_model", False))


def _component(spec: ComponentSpec, run_instance: int, physics=None, connections: dict | None = None):
    """The component `spec` declares: its class with its schema's attributes, the run's instance when the class
    needs it, and, when the class needs the model, the model of `physics`, its own prim's path and the prims its
    connections target, by input, from `connections`. Named after its prim.
    """
    keywords = run_keywords(spec.cls, run_instance)
    if _needs_model(spec):
        keywords |= {"model": physics.model, "path": spec.prim, "inputs": (connections or {}).get(spec.prim, {})}
    component = spec.cls(**spec.kwargs, **keywords)
    component.name = instance_name(spec.prim)
    return component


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
    """`value` as plain data the receipt holds: a number, a string, a bool, or a list of them."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, pathlib.Path):
        return str(value)
    try:
        return [_plain(v) for v in value]
    except TypeError:
        return str(value)
