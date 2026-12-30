"""The shared command-line arg surface, import-light BY DESIGN and stdlib only.

The ``nexus`` command-line tool parses args before the run builds, so the parser must not live with
``Sim``, whose module pulls the whole physics stack: this module imports nothing but the stdlib. ``Sim``-side
consumers get these via ``nexus_uav._src.api`` / ``nx.sim_argparser`` as before.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from nexus_uav._src.diagnostics import add_diagnostics_args  # stdlib-only, as is this module

if TYPE_CHECKING:
    from .sim import Sim


TRACKED_SIM_DEFAULTS: dict[str, object] = {
    "device": "auto",
    "solver": None,
    "max_steps": None,
    "rtf": 0.0,
    "exchange_timeout": 2.0,
    "clean": False,
    "log": False,
    "view": False,
    "debug": False,
}


_ACTIVE_PARSE_DEPTH: dict[int, int] = {}


class _TrackingNamespace(argparse.Namespace):
    """``argparse.Namespace`` subclass recording post-parse attribute mutations in ``_explicit_args``."""

    def __setattr__(self, name: str, value: object) -> None:
        if name == "_explicit_args":
            existing = self.__dict__.get("_explicit_args")
            if isinstance(existing, set) and isinstance(value, set) and _ACTIVE_PARSE_DEPTH.get(id(self), 0) > 0:
                existing.update(value)
                return
            super().__setattr__(name, value)
            return
        super().__setattr__(name, value)
        if _ACTIVE_PARSE_DEPTH.get(id(self), 0) == 0:
            explicit = self.__dict__.get("_explicit_args")
            if isinstance(explicit, set):
                explicit.add(name)


def _enter_tracked_parse(
    namespace: argparse.Namespace | None, explicit_defaults: set[str]
) -> tuple[argparse.Namespace, set[str]]:
    prepopulated: set[str] = set()
    if namespace is None:
        namespace = _TrackingNamespace()
    key = id(namespace)
    depth = _ACTIVE_PARSE_DEPTH.get(key, 0)
    if depth == 0 and not hasattr(namespace, "_explicit_args"):
        prepopulated = {name for name in TRACKED_SIM_DEFAULTS if hasattr(namespace, name)}
    _ACTIVE_PARSE_DEPTH[key] = depth + 1
    if not hasattr(namespace, "_explicit_args"):
        object.__setattr__(namespace, "_explicit_args", set())
    namespace._explicit_args.update(explicit_defaults)
    namespace._explicit_args.update(prepopulated)
    return namespace, set(namespace._explicit_args)


def _leave_tracked_parse(namespace: argparse.Namespace, preserved_explicit: set[str]) -> None:
    explicit = getattr(namespace, "_explicit_args", None)
    if isinstance(explicit, set):
        explicit.update(preserved_explicit)
    else:
        object.__setattr__(namespace, "_explicit_args", set(preserved_explicit))
    key = id(namespace)
    remaining = _ACTIVE_PARSE_DEPTH.get(key, 1) - 1
    if remaining > 0:
        _ACTIVE_PARSE_DEPTH[key] = remaining
    else:
        _ACTIVE_PARSE_DEPTH.pop(key, None)


class _TrackingArgumentParser(argparse.ArgumentParser):
    """``ArgumentParser`` subclass that seeds ``namespace._explicit_args`` on every parse."""

    def set_defaults(self, **kwargs):
        explicit_defaults = getattr(self, "_explicit_defaults", None)
        if explicit_defaults is None:
            explicit_defaults = set()
            self._explicit_defaults = explicit_defaults
        explicit_defaults.update(k for k in kwargs if k in TRACKED_SIM_DEFAULTS)
        return super().set_defaults(**kwargs)

    def parse_known_args(self, args=None, namespace=None):
        tracked, preserved = _enter_tracked_parse(namespace, getattr(self, "_explicit_defaults", set()))
        try:
            ns, extras = super().parse_known_args(args, tracked)
        finally:
            _leave_tracked_parse(tracked, preserved)
        return ns, extras


def _ensure_explicit_tracking(parser: argparse.ArgumentParser) -> None:
    """Ensure ``parser.parse_known_args`` seeds a fresh ``_explicit_args`` set on every parse."""
    if isinstance(parser, _TrackingArgumentParser) or getattr(parser, "_tracks_explicit_args", False):
        return
    orig_parse = parser.parse_known_args
    orig_set_defaults = parser.set_defaults
    explicit_defaults: set[str] = set()

    def _tracked_set_defaults(**kwargs):
        explicit_defaults.update(k for k in kwargs if k in TRACKED_SIM_DEFAULTS)
        return orig_set_defaults(**kwargs)

    def _tracked_parse_known_args(args=None, namespace=None):
        tracked, preserved = _enter_tracked_parse(namespace, explicit_defaults)
        try:
            ns, extras = orig_parse(args, tracked)
        finally:
            _leave_tracked_parse(tracked, preserved)
        return ns, extras

    parser.set_defaults = _tracked_set_defaults  # type: ignore[method-assign]
    parser.parse_known_args = _tracked_parse_known_args  # type: ignore[method-assign]
    parser._tracks_explicit_args = True  # type: ignore[attr-defined]


class _TrackStoreAction(argparse._StoreAction):
    """Store option value and record its destination in ``namespace._explicit_args``."""

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        explicit = getattr(namespace, "_explicit_args", None)
        if explicit is None:
            explicit = set()
            namespace._explicit_args = explicit
        explicit.add(self.dest)


class _TrackStoreTrueAction(argparse._StoreTrueAction):
    """Store ``True`` and record its destination in ``namespace._explicit_args``."""

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        explicit = getattr(namespace, "_explicit_args", None)
        if explicit is None:
            explicit = set()
            namespace._explicit_args = explicit
        explicit.add(self.dest)


def parse_exchange_timeout(raw: str) -> float | None:
    """Parse ``--exchange-timeout``: finite positive seconds, or ``0`` / ``none`` for no timeout."""
    text = raw.strip()
    if text.lower() == "none":
        return None
    err = f"invalid --exchange-timeout {raw!r}; expected a positive number, 0, or none"
    try:
        seconds = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(err) from None
    if not math.isfinite(seconds) or seconds < 0.0 or (seconds == 0.0 and text.startswith("-")):
        raise argparse.ArgumentTypeError(err)
    return None if seconds == 0.0 else seconds


def add_catalog_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register the shared ``--catalog`` flag on an ``argparse`` parser."""
    parser.add_argument(
        "--catalog", default=None,
        help="path to a catalog that extends the bundled and installed ones; omit to take the nearest\n"
        "nexus.catalog.yaml at or above the working directory, else only the bundled and installed ones",
    )  # fmt: skip
    return parser


def add_sim_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register the shared ``Sim.from_args`` flags on an ``argparse`` parser."""
    _ensure_explicit_tracking(parser)
    parser.add_argument(
        "--vehicle", required=True,
        help="catalog vehicle NAME (e.g. astro_max_fpv) or a local .usd path",
    )  # fmt: skip
    add_catalog_arg(parser)
    parser.add_argument(
        "--preset", default=None, metavar="NAME",
        help="named run preset from the catalog bundling controllers, peers, layers, and runtime settings",
    )  # fmt: skip
    parser.add_argument(
        "--device", action=_TrackStoreAction, default="auto", choices=["cpu", "cuda", "auto"],
        help="compute device (cpu=deterministic)",
    )  # fmt: skip
    parser.add_argument(
        "--scene", required=True,
        help="catalog scene NAME (e.g. 'empty', 'slalom', or 'powerline') or a local scene .usdz path\n"
        "(flown as the visual world)",
    )  # fmt: skip
    parser.add_argument(
        "--solver", action=_TrackStoreAction, default=None, choices=["mujoco", "semi_implicit", "featherstone"],
        help="physics integrator (default: catalog default, mujoco)",
    )  # fmt: skip
    parser.add_argument(
        "--max-steps", action=_TrackStoreAction, type=int, default=None, help="cap the run at N control steps"
    )
    parser.add_argument(
        "--rtf", action=_TrackStoreAction, type=float, default=0.0,
        help="real-time-factor throttle: 0 = unthrottled (default); 1.0 = pace to wall-clock for interactive flying, "
        "which a vehicle with a free-running peer needs",
    )  # fmt: skip
    parser.add_argument(
        "--exchange-timeout", action=_TrackStoreAction, type=parse_exchange_timeout, default=2.0, metavar="SECONDS",
        help="per-tick timeout in seconds waiting for a lockstep controller's reply; 0 or none waits indefinitely "
        "(for debugger breakpoints)",
    )  # fmt: skip
    parser.add_argument(
        "--layer", action="append", default=None, metavar="NAME_OR_PATH",
        help="override layer or mountable payload (named layer or local USD path, repeatable, strongest first)",
    )  # fmt: skip
    parser.add_argument(
        "--peer", action="append", default=[], metavar="NAME=REF",
        help="override peer NAME's pin for this run (repeatable), such as a local checkout path or commit;\n"
        "wins over environment variables and catalog pins",
    )  # fmt: skip
    parser.add_argument(
        "--no-peer", action="append", default=[], metavar="NAME",
        help="skip launching declared peer NAME for this run (repeatable) so an external process stands behind it",
    )  # fmt: skip
    parser.add_argument(
        "--clean", action=_TrackStoreTrueAction, default=False,
        help="start every peer from nothing an earlier run stored, such as PX4's parameters and mission; without it\n"
        "PX4 boots with what the last run on its airframe and instance stored, unless $NEXUS_CLEAN is 1",
    )  # fmt: skip
    parser.add_argument("--log", action=_TrackStoreTrueAction, default=False, help="write the Rerun .rrd to disk")
    parser.add_argument(
        "--view", action=_TrackStoreTrueAction, default=False, help="serve the live Rerun viewer on :9876"
    )
    parser.add_argument(
        "--debug", action=_TrackStoreTrueAction, default=False,
        help="axes-only scene: log each body's coordinate-frame triad instead of its mesh (much smaller .rrd)",
    )  # fmt: skip
    parser.add_argument("--stats-json", default=None, help="write the run's stats dict to this JSON path")
    parser.add_argument("--rrd-out", default=None, help="copy the run's .rrd here (e.g. for a docs page)")
    add_diagnostics_args(parser)  # the shared --profile and --trace flags; Sim.from_args reads them
    return parser


def sim_argparser(description: str | None = None) -> argparse.ArgumentParser:
    """The shared argument parser for ``Sim``-driven scripts and the ``nexus`` command-line tool.

    Carries the common flags :meth:`Sim.from_args` reads, ``--vehicle`` / ``--preset`` / ``--device``
    / ``--scene`` / ``--layer`` / ``--max-steps`` / ``--log`` / ``--view``, so the command-line tool
    and any Sim-driven script share one arg surface.
    """
    p = _TrackingArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    return add_sim_args(p)


def parse_peer_args(peers: Sequence[str] = (), no_peers: Sequence[str] = ()) -> dict[str, str | None]:
    """Parse repeatable ``--peer name=ref`` and ``--no-peer name`` flags into ``LaunchConfig.peers``.

    Args:
        peers: Values passed to ``--peer``, each ``name=ref``.
        no_peers: Peer names passed to ``--no-peer``.

    Returns:
        Mapping from peer name to pin override string, or ``None`` for skipped peers.

    Raises:
        ValueError: An entry lacks ``=``, names an empty peer, or specifies one peer more than once.
    """
    out: dict[str, str | None] = {}
    for raw in peers:
        if "\n" in raw or "\r" in raw:
            raise ValueError(f"invalid --peer entry {raw!r}; expected single-line NAME=REF")
        name, sep, ref = raw.partition("=")
        name = name.strip()
        ref = ref.strip()
        if not sep or not name or not ref:
            raise ValueError(f"invalid --peer entry {raw!r}; expected NAME=REF")
        if name in out:
            raise ValueError(f"duplicate peer argument for {name!r}")
        out[name] = ref
    for raw in no_peers:
        if "\n" in raw or "\r" in raw:
            raise ValueError(f"invalid --no-peer entry {raw!r}; expected a single-line peer name")
        name = raw.strip()
        if not name:
            raise ValueError(f"invalid --no-peer entry {raw!r}; expected a peer name")
        if name in out:
            raise ValueError(f"conflicting or duplicate peer argument for {name!r}")
        out[name] = None
    return out


def save_run_artifacts(sim: Sim, args: argparse.Namespace, stats: dict | None = None) -> None:
    """Honor the shared ``--stats-json`` / ``--rrd-out`` flags after a run.

    Writes ``stats``, if given, to ``args.stats_json`` and copies the run's ``.rrd`` to ``args.rrd_out``.
    Call it after the ``Sim`` context exits: the close flushes the ``.rrd``, and ``sim.artifacts()``
    then reports its path. A no-op for flags the caller didn't set.
    """
    import json
    import shutil

    if stats is not None and getattr(args, "stats_json", None):
        with open(args.stats_json, "w") as f:
            json.dump(stats, f, indent=2)
    dest = getattr(args, "rrd_out", None)
    if dest:
        rrd = (sim.artifacts() or {}).get("rrd")
        if rrd:
            shutil.copy2(rrd, dest)
