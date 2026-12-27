"""The shared command-line arg surface, import-light BY DESIGN and stdlib only.

The ``nexus`` command-line tool parses args before the run builds, so the parser must not live with
``Sim``, whose module pulls the whole physics stack: this module imports nothing but the stdlib. ``Sim``-side consumers get these via
``nexus_uav._src.api`` / ``nx.sim_argparser`` as before.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from nexus_uav._src.diagnostics import add_diagnostics_args  # stdlib-only, as is this module

if TYPE_CHECKING:
    from .sim import Sim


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
    parser.add_argument(
        "--vehicle", required=True,
        help="catalog vehicle NAME (e.g. astro_max_fpv) or a local .usd path",
    )  # fmt: skip
    add_catalog_arg(parser)
    parser.add_argument(
        "--device", default="auto", choices=["cpu", "cuda", "auto"], help="compute device (cpu=deterministic)"
    )
    parser.add_argument(
        "--scene", required=True,
        help="catalog scene NAME (e.g. 'empty', 'slalom', or 'powerline') or a local scene .usdz path\n"
        "(flown as the visual world)",
    )  # fmt: skip
    parser.add_argument(
        "--solver", default=None, choices=["mujoco", "semi_implicit", "featherstone"],
        help="physics integrator (default: catalog default, mujoco)",
    )  # fmt: skip
    parser.add_argument("--max-steps", type=int, default=None, help="cap the run at N control steps")
    parser.add_argument(
        "--rtf", type=float, default=0.0,
        help="real-time-factor throttle: 0 = unthrottled (default); 1.0 = pace to wall-clock for interactive flying, "
        "which a vehicle with a free-running peer needs",
    )  # fmt: skip
    parser.add_argument(
        "--exchange-timeout", type=parse_exchange_timeout, default=2.0, metavar="SECONDS",
        help="per-tick timeout in seconds waiting for a lockstep controller's reply; 0 or none waits indefinitely "
        "(for debugger breakpoints)",
    )  # fmt: skip
    parser.add_argument(
        "--layer", default=None, metavar="PATH",
        help="an override layer, a local USD file composed over the vehicle and the scene: it changes a\n"
        "declared value, such as the scene's nexus:geodeticOrigin, selects a variant, or drops a declaration",
    )  # fmt: skip
    parser.add_argument(
        "--peer", action="append", default=[], metavar="NAME=REF",
        help="override peer NAME's pin for this run (repeatable), such as a local checkout path or commit;\n"
        "wins over environment variables and pin files",
    )  # fmt: skip
    parser.add_argument(
        "--no-peer", action="append", default=[], metavar="NAME",
        help="skip launching declared peer NAME for this run (repeatable) so an external process stands behind it",
    )  # fmt: skip
    parser.add_argument(
        "--clean", action="store_true",
        help="start every peer from nothing an earlier run stored, such as PX4's parameters and mission; without it\n"
        "PX4 boots with what the last run on its airframe and instance stored, unless $NEXUS_CLEAN is 1",
    )  # fmt: skip
    parser.add_argument("--log", action="store_true", help="write the Rerun .rrd to disk")
    parser.add_argument("--view", action="store_true", help="serve the live Rerun viewer on :9876")
    parser.add_argument(
        "--debug", action="store_true",
        help="axes-only scene: log each body's coordinate-frame triad instead of its mesh (much smaller .rrd)",
    )  # fmt: skip
    parser.add_argument("--stats-json", default=None, help="write the run's stats dict to this JSON path")
    parser.add_argument("--rrd-out", default=None, help="copy the run's .rrd here (e.g. for a docs page)")
    add_diagnostics_args(parser)  # the shared --profile and --trace flags; Sim.from_args reads them
    return parser


def sim_argparser(description: str | None = None) -> argparse.ArgumentParser:
    """The shared argument parser for ``Sim``-driven scripts and the ``nexus`` command-line tool.

    Carries the common flags :meth:`Sim.from_args` reads, ``--vehicle`` / ``--device``
    / ``--scene`` / ``--layer`` / ``--max-steps`` / ``--log`` / ``--view``, so the
    command-line tool and any Sim-driven script share one arg surface. The bundled examples are zero-arg by design, and their configuration
    lives in the script; this parser serves the ``nexus`` command-line tool.
    """
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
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
