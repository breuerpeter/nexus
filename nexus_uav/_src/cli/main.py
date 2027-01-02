"""Command-line entry point for the ``nexus`` tool: ``run``, ``list``, ``gen-schema``, and ``sim2real``.

``run`` builds a :class:`~nexus_uav._src.api.sim.Sim` from the shared ``sim_argparser`` flags and
drives it to completion. A vehicle whose Universal Scene Description (USD) file declares RTX sensors
renders them in the run's own process, through its render stage. ``list`` prints the merged catalog's
vehicles, layers, scenes, and presets without starting a simulation or fetching assets. ``gen-schema``
renders and validates OpenUSD ``plugInfo.json`` and ``generatedSchema.usda`` files from typed Python
:class:`~nexus_uav.sdk.Schema` classes. ``sim2real`` scores open-loop PX4 ULog flight gaps and
calibrates bounded aerodynamic parameters into reusable ``.usda`` overlay layers.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.parse
from collections.abc import Sequence
from typing import TYPE_CHECKING

from nexus_uav._src.api.args import (
    add_catalog_arg,
    add_sim_args,
    parse_peer_args,
)  # import-light: parses before the run builds

if TYPE_CHECKING:
    from nexus_uav._src.config.catalog import Catalog, LayerSpec, PresetSpec, VehicleVariant
    from nexus_uav._src.config.models import AssetRef


def _step_count(sim, fallback: int) -> int:
    orch = getattr(sim, "_orch", None)
    clock = getattr(orch, "clock", None)
    if clock is not None and callable(getattr(clock, "now", None)):
        return int(clock.now().step_index)
    return fallback


def _run_with_control(sim, control) -> None:
    """Step ``sim`` while draining queued control requests between ticks until done or stopped."""
    orch = getattr(sim, "_orch", None)
    prev_on_tick = getattr(orch, "on_tick", None) if orch is not None else None
    track_tick = None
    if orch is not None:
        orch.on_teardown_start = control.mark_stopping
        control.set_stop_callback(orch.stop)

        def _track_tick(state, t, count) -> None:
            control.update_progress(sim_time=float(t.sim_time), steps=int(t.step_index))
            if prev_on_tick is not None:
                prev_on_tick(state, t, count)

        track_tick = _track_tick
        orch.on_tick = track_tick
    try:
        if not control.stop_requested and sim.step():
            steps = 1
            step_count = _step_count(sim, steps)
            control.update_progress(sim_time=sim.time, steps=step_count)
            if not getattr(orch, "_terminal", False):
                control.mark_running(ports=sim.ports, sim_time=sim.time, steps=step_count)
                while not control.stop_requested:
                    control.drain(sim)
                    if control.stop_requested or not sim.step():
                        break
                    steps += 1
                    control.update_progress(sim_time=sim.time, steps=_step_count(sim, steps))
                    if getattr(orch, "_terminal", False):
                        control.mark_stopping()
                        break
    finally:
        control.set_stop_callback(None)
        if orch is not None:
            if getattr(orch, "on_teardown_start", None) == control.mark_stopping:
                orch.on_teardown_start = None
            if getattr(orch, "on_tick", None) is track_tick:
                orch.on_tick = prev_on_tick
        control.mark_stopping()


def _run(args) -> None:
    """Build a ``Sim`` from the shared args and drive it to completion. A PX4 run feeds the peer
    until the run hits ``max_steps`` or Ctrl-C; a peer that stops answering ends it with a ``RunError``.
    """
    from nexus_uav._src.api.sim import Sim

    if (control_port := getattr(args, "control_port", None)) is None:
        with Sim.from_args(args) as sim:
            sim.run()  # drives setup, which binds the lockstep port PX4 dials, and then every tick, on this thread
        return

    from nexus_uav._src.cli.control import LOOPBACK_HOST, ControlServer
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.core.interrupts import stop_signals

    try:
        control = ControlServer(port=control_port)
    except OSError as exc:
        raise RunError(f"cannot bind control server on {LOOPBACK_HOST}:{control_port}: {exc}") from exc
    with stop_signals(), control, Sim.from_args(args) as sim:
        _run_with_control(sim, control)


def _asset_label(ref: AssetRef) -> str:
    """Short human-readable name for a catalog asset ref: its filename, else its URL basename."""
    if ref.filename:
        return ref.filename
    try:
        path = urllib.parse.urlparse(ref.url).path
    except ValueError:
        return ref.url
    name = pathlib.PurePosixPath(urllib.parse.unquote(path)).name
    return name or ref.url


def _format_vehicle(entry: VehicleVariant) -> str:
    """Format one catalog vehicle entry: its flat USD file, or its base and layers."""
    if entry.usd is not None:
        return f"usd: {_asset_label(entry.usd)}"
    parts = [f"base: {entry.base}"]
    if entry.layers:
        labels = [layer if isinstance(layer, str) else _asset_label(layer) for layer in entry.layers]
        parts.append(f"layers: {', '.join(labels)}")
    return "  ".join(parts)


def _format_layer(entry: LayerSpec) -> str:
    """Format one named layer entry: its USD file plus optional mount prim target."""
    parts = [f"usd: {_asset_label(entry.usd)}"]
    if entry.mount is not None:
        parts.append(f"mount: {entry.mount}")
    return "  ".join(parts)


def _format_kwargs(kwargs: dict) -> str:
    from nexus_uav._src.config.receipt import is_sensitive_key, redact_sensitive_value

    parts: list[str] = []
    for k, v in sorted(kwargs.items()):
        if is_sensitive_key(str(k)):
            parts.append(f"{k}=<redacted>")
        else:
            parts.append(f"{k}={redact_sensitive_value(v)!r}")
    return ", ".join(parts)


def _format_preset_peer(name: str, val: object) -> str:
    """Format one peer entry inside ``nexus list`` preset output, preserving off state, refs, and kwargs."""
    from nexus_uav._src.peers.pins import sanitize_pin_ref

    if val is None:
        return f"{name}=off"
    if isinstance(val, str):
        return f"{name}={sanitize_pin_ref(val)}"
    ref = getattr(val, "ref", None)
    safe_ref = sanitize_pin_ref(ref) if isinstance(ref, str) else ref
    kwargs = getattr(val, "kwargs", None) or {}
    if safe_ref is not None and kwargs:
        return f"{name}={safe_ref}({_format_kwargs(kwargs)})"
    if safe_ref is not None:
        return f"{name}={safe_ref}"
    if kwargs:
        return f"{name}({_format_kwargs(kwargs)})"
    return name


def _format_preset(entry: PresetSpec) -> str:
    """Format one catalog preset entry: its controllers, peers, layers, runtime and output overrides, and description."""
    parts: list[str] = []
    if entry.controllers:
        ctrls = [
            f"{ctrl.name}({_format_kwargs(ctrl.kwargs)})" if ctrl.kwargs else ctrl.name for ctrl in entry.controllers
        ]
        parts.append(f"controllers: {', '.join(ctrls)}")
    if entry.peers:
        peers = [_format_preset_peer(name, val) for name, val in sorted(entry.peers.items())]
        parts.append(f"peers: {', '.join(peers)}")
    if entry.layers:
        labels = [layer if isinstance(layer, str) else _asset_label(layer) for layer in entry.layers]
        parts.append(f"layers: {', '.join(labels)}")
    for field in ("device", "solver", "rtf", "max_steps", "seed", "dt", "clean", "exchange_timeout"):
        if field in entry.runtime.model_fields_set:
            parts.append(f"{field}: {getattr(entry.runtime, field)}")
    for field in ("log", "view", "debug"):
        if field in entry.output.model_fields_set:
            val = getattr(entry.output, field)
            parts.append(field if val is True else f"{field}=false")
    if entry.description:
        parts.append(entry.description)
    return "  ".join(parts) or "(empty)"


def _format_section(
    title: str,
    kind: str,
    items: dict,
    formatter,
    origins: dict[tuple[str, str], str],
) -> list[str]:
    """Render one aligned section of ``nexus list`` output with optional ``[origin]`` tags."""
    lines = [f"{title}:"]
    if not items:
        lines.append("  (none)")
        return lines
    names = sorted(items)
    width = max(len(name) for name in names)
    for name in names:
        detail = formatter(items[name])
        origin = origins.get((kind, name))
        suffix = f"  [{origin}]" if origin else ""
        lines.append(f"  {name:<{width}}  {detail}{suffix}")
    return lines


def format_catalog(catalog: Catalog) -> str:
    """Format a catalog's vehicles, layers, scenes, and presets as aligned text for ``nexus list``."""
    origins = catalog.origins
    sections = [
        _format_section("Vehicles", "vehicle", catalog.vehicles, _format_vehicle, origins),
        _format_section("Layers", "layer", catalog.layers, _format_layer, origins),
        _format_section("Scenes", "scene", catalog.scenes, lambda s: f"usd: {_asset_label(s.usd)}", origins),
        _format_section("Presets", "preset", catalog.presets, _format_preset, origins),
    ]
    return "\n\n".join("\n".join(section) for section in sections)


def _list(args: argparse.Namespace) -> None:
    """Load the merged catalog without fetching assets and print its vehicles, layers, scenes, and presets."""
    import yaml
    from pydantic import ValidationError

    from nexus_uav._src.config.catalog import CatalogError, load_catalog
    from nexus_uav._src.core.errors import RunError
    from nexus_uav._src.usd.snapshot import UsdAssetResolutionError

    try:
        catalog = load_catalog(args.catalog)
    except (
        AttributeError,
        CatalogError,
        ImportError,
        OSError,
        RunError,
        TypeError,
        UnicodeDecodeError,
        UsdAssetResolutionError,
        ValidationError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        raise SystemExit(f"nexus: {exc}") from None
    print(format_catalog(catalog))


def _gen_schema(args: argparse.Namespace) -> None:
    """Generate or verify ``plugInfo.json`` and ``generatedSchema.usda`` from typed Python schemas."""
    from nexus_uav._src.usd.schema_gen import generate_schema_files

    source = args.source or "nexus_uav._src.usd.schemas"
    try:
        plug_path, usda_path = generate_schema_files(
            source,
            output_dir=args.output,
            plugin_name=args.plugin_name,
            check=args.check,
            validate=not args.no_validate,
        )
    except (ImportError, OSError, SyntaxError, TypeError, ValueError) as exc:
        raise SystemExit(f"nexus: {exc}") from None
    verb = "Verified" if args.check else "Wrote"
    print(f"{verb} {plug_path} and {usda_path}")


def _sim2real(args: argparse.Namespace) -> None:
    """Run ``nexus sim2real score`` or ``nexus sim2real calibrate`` with clean error exit handling."""
    import yaml
    from pydantic import ValidationError

    from nexus_uav._src.cli.sim2real import dispatch_sim2real
    from nexus_uav._src.config.catalog import CatalogError
    from nexus_uav._src.core.errors import MissingExtraError, RunError
    from nexus_uav._src.usd.snapshot import UsdAssetResolutionError

    try:
        rc = dispatch_sim2real(args)
    except (
        RunError,
        MissingExtraError,
        CatalogError,
        UsdAssetResolutionError,
        yaml.YAMLError,
        ValidationError,
        FileNotFoundError,
        OSError,
        ValueError,
    ) as exc:
        raise SystemExit(f"nexus: {exc}") from None
    if rc != 0:
        raise SystemExit(rc)


def _build_parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Build the top-level ``nexus`` parser with its ``run``, ``list``, ``gen-schema``, and ``sim2real`` subcommands."""
    from nexus_uav._src.api.args import _TrackingArgumentParser
    from nexus_uav._src.cli.sim2real import add_sim2real_subparser

    parser = _TrackingArgumentParser(
        prog="nexus",
        description="Fly vehicles, inspect the catalog, generate OpenUSD schemas, and run sim2real scoring.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.allow_abbrev = False
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="{run,list,gen-schema,sim2real}")

    run_parser = subparsers.add_parser(
        "run",
        help="fly a vehicle in a scene",
        description="Fly a vehicle in a scene.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_parser.allow_abbrev = False
    add_sim_args(run_parser)
    run_parser.add_argument(
        "--control-port",
        type=int,
        default=None,
        metavar="PORT",
        help="bind a loopback HTTP control server on 127.0.0.1:PORT (0 picks a free port)",
    )

    list_parser = subparsers.add_parser(
        "list",
        help="print the catalog's vehicles, layers, scenes, and presets",
        description="Print the vehicles, layers, scenes, and presets in the catalog.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    list_parser.allow_abbrev = False
    add_catalog_arg(list_parser)

    gen_parser = subparsers.add_parser(
        "gen-schema",
        help="generate and validate OpenUSD plugInfo.json and generatedSchema.usda from Python schemas",
        description="Generate deterministic OpenUSD codeless schema plugin files from typed Python Schema classes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    gen_parser.allow_abbrev = False
    gen_parser.add_argument(
        "source",
        nargs="?",
        default=None,
        help="Python module path (or .py file) defining Schema subclasses; defaults to core nexus schemas",
    )
    gen_parser.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="DIR",
        help="output directory for plugInfo.json and generatedSchema.usda (defaults to the source module's directory)",
    )
    gen_parser.add_argument(
        "--plugin-name",
        default=None,
        metavar="NAME",
        help="OpenUSD plugin Name in plugInfo.json (defaults to module PLUGIN_NAME or output directory name)",
    )
    gen_parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing files match generated output byte-for-byte without modifying them",
    )
    gen_parser.add_argument(
        "--no-validate",
        action="store_true",
        help="skip OpenUSD Plug.Registry and Usd.SchemaRegistry subprocess validation",
    )
    add_sim2real_subparser(subparsers)
    return parser, run_parser


def _normalize_argv(argv: Sequence[str]) -> list[str]:
    """Treat leading flags other than top-level help as an implicit ``run`` subcommand."""
    args = list(argv)
    if args and args[0].startswith("-") and args[0] not in ("-", "--", "-h", "--help"):
        return ["run", *args]
    return args


def main(argv: Sequence[str] | None = None) -> None:
    parser, run_parser = _build_parser()
    raw_argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(_normalize_argv(raw_argv))

    if args.command == "list":
        _list(args)
        return
    if args.command == "gen-schema":
        _gen_schema(args)
        return
    if args.command == "sim2real":
        _sim2real(args)
        return

    if args.log and args.view:  # serve or file, never both: a live server and a complete .rrd can't coexist in-process
        run_parser.error("--log (write .rrd) and --view (serve viewer) are mutually exclusive, pick one")
    if args.control_port is not None and not (0 <= args.control_port <= 65535):
        run_parser.error(f"--control-port must be between 0 and 65535, got {args.control_port}")
    try:
        parse_peer_args(getattr(args, "peer", ()), getattr(args, "no_peer", ()))
    except ValueError as exc:
        run_parser.error(str(exc))

    import yaml
    from pydantic import ValidationError

    from nexus_uav._src.config.catalog import CatalogError
    from nexus_uav._src.core.errors import MissingExtraError, RunError
    from nexus_uav._src.usd.snapshot import UsdAssetResolutionError

    try:
        _run(args)
    except (
        RunError,
        MissingExtraError,
        CatalogError,
        UsdAssetResolutionError,
        yaml.YAMLError,
        ValidationError,
    ) as exc:
        raise SystemExit(f"nexus: {exc}") from None


if __name__ == "__main__":
    main()
