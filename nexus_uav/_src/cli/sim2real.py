"""Import-light argument parser registration for ``nexus sim2real score`` and ``nexus sim2real calibrate``."""

from __future__ import annotations

import argparse
from pathlib import Path

from nexus_uav._src.api.args import add_catalog_arg


def _parse_horizons(text: str) -> tuple[float, ...]:
    vals = tuple(float(tok.strip()) for tok in text.split(",") if tok.strip())
    if not vals or any(v <= 0.0 for v in vals):
        raise argparse.ArgumentTypeError(f"Horizons must be positive numbers, got {text!r}")
    return vals


def add_sim2real_subparser(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Register the ``sim2real`` subcommand group (``score`` and ``calibrate``) without importing heavy extras."""
    sim2real_parser = subparsers.add_parser(
        "sim2real",
        help="score or calibrate a vehicle USD against PX4 ULog flight logs",
        description="Score open-loop rollout gaps or calibrate bounded aerodynamic parameters from PX4 ULog files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sim2real_parser.allow_abbrev = False
    actions = sim2real_parser.add_subparsers(dest="sim2real_command", required=True, metavar="{score,calibrate}")

    score_p = actions.add_parser(
        "score",
        help="score open-loop rollout errors of a vehicle USD against PX4 ULog files",
        description="Score one or more PX4 .ulg flight logs against a vehicle USD via batched open-loop rollouts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    score_p.allow_abbrev = False
    score_p.add_argument("inputs", nargs="+", help="One or more .ulg files or directories containing .ulg files.")
    score_p.add_argument("--vehicle", required=True, help="Catalog vehicle name or local vehicle USD path.")
    score_p.add_argument("--scene", default="empty", help="Scene name or local scene USD path.")
    add_catalog_arg(score_p)
    score_p.add_argument(
        "--layer",
        action="append",
        default=None,
        help="Optional override layer (named layer from catalog or local USD path); repeatable, strongest first.",
    )
    score_p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"), help="Warp rollout device.")
    score_p.add_argument("--dt", type=float, default=0.005, help="Rollout control tick in seconds.")
    score_p.add_argument("--substeps", type=int, default=2, help="Physics substeps per control tick.")
    score_p.add_argument(
        "--horizons",
        type=_parse_horizons,
        default=(0.1, 0.25, 0.5, 1.0),
        help="Comma-separated horizons in seconds.",
    )
    score_p.add_argument("--stride", type=float, default=1.0, help="Window start stride in seconds.")
    score_p.add_argument(
        "--max-windows", type=int, default=64, help="Maximum windows scored per flight (0 for unlimited)."
    )
    score_p.add_argument("--batch-size", type=int, default=64, help="Maximum windows per rollout_open_loop batch.")
    score_p.add_argument(
        "--bus-voltage",
        default="all",
        choices=("battery", "nominal", "measured", "all"),
        help="Bus-voltage mode for open-loop rollouts.",
    )
    score_p.add_argument(
        "--weighed-mass-kg",
        type=float,
        default=None,
        help="Optional pre-flight scale mass in kilograms for single-flight runs.",
    )
    score_p.add_argument(
        "--no-nuisance-adjust", action="store_true", help="Skip mass, CG, and air-density adjusted rollouts."
    )
    score_p.add_argument(
        "--include-non-free-flight", action="store_true", help="Attempt rollouts even on flagged non-free-flight logs."
    )
    score_p.add_argument(
        "--allow-rotor-count-mismatch",
        action="store_true",
        help="Score logs even when CA_ROTOR_COUNT disagrees with the vehicle USD.",
    )
    score_p.add_argument(
        "--pwm-prefix",
        action="append",
        default=None,
        help="Optional PX4 PWM parameter prefix (repeatable; defaults to PWM_MAIN, PWM_AUX).",
    )
    score_p.add_argument(
        "--held-out-fraction", type=float, default=0.25, help="Fraction of flights assigned to held_out."
    )
    score_p.add_argument(
        "--min-mtime-age",
        type=float,
        default=2.0,
        help="Skip directory .ulg files modified more recently than this many seconds.",
    )
    score_p.add_argument("--json-out", type=Path, default=None, help="Optional output path for the JSON report.")
    score_p.add_argument(
        "--markdown-out", type=Path, default=None, help="Optional output path for the Markdown summary."
    )
    score_p.add_argument(
        "--rrd",
        type=Path,
        default=None,
        help="Optional Rerun .rrd path logging worst and best windows of the first scored flight.",
    )

    cal_p = actions.add_parser(
        "calibrate",
        help="fit bounded analytical aerodynamic parameters and emit a .usda overlay layer",
        description="Calibrate NexusDragAPI and NexusPropellerAPI parameters against PX4 ULog flight logs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    cal_p.allow_abbrev = False
    cal_p.add_argument("--vehicle", required=True, help="Catalog vehicle name or local vehicle USD path.")
    cal_p.add_argument("--train", nargs="+", type=Path, required=True, help="Training .ulg flight logs.")
    cal_p.add_argument("--held-out", nargs="*", type=Path, default=[], help="Optional held-out .ulg flight logs.")
    cal_p.add_argument("--scene", default="empty", help="Scene name or local scene USD path.")
    add_catalog_arg(cal_p)
    cal_p.add_argument(
        "--layer",
        action="append",
        default=None,
        help="Optional base override layer applied beneath calibration overrides; repeatable, strongest first.",
    )
    cal_p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"), help="Warp rollout device.")
    cal_p.add_argument("--dt", type=float, default=0.005, help="Rollout control tick in seconds.")
    cal_p.add_argument("--substeps", type=int, default=2, help="Physics substeps per control tick.")
    cal_p.add_argument(
        "--horizons",
        type=_parse_horizons,
        default=(0.1, 0.25, 0.5, 1.0),
        help="Comma-separated horizons in seconds.",
    )
    cal_p.add_argument("--stride", type=float, default=1.0, help="Window start stride in seconds.")
    cal_p.add_argument("--max-windows", type=int, default=64, help="Maximum windows sliced per flight.")
    cal_p.add_argument("--batch-size", type=int, default=64, help="Maximum windows per rollout batch.")
    cal_p.add_argument(
        "--bus-voltage",
        default="nominal",
        choices=("nominal", "battery", "measured"),
        help="Bus-voltage mode for calibration rollouts.",
    )
    cal_p.add_argument(
        "--method", default="Powell", choices=("Powell", "Nelder-Mead"), help="SciPy bounded optimizer method."
    )
    cal_p.add_argument("--maxfev", type=int, default=40, help="Maximum optimizer objective evaluations.")
    cal_p.add_argument(
        "--optimize-aero-h", action="store_true", help="Include non-negative propeller aeroH in optimization."
    )
    cal_p.add_argument(
        "--no-translational-lift",
        action="store_true",
        help="Hold propeller translationalLift fixed during calibration.",
    )
    cal_p.add_argument(
        "--no-axial-inflow", action="store_true", help="Hold propeller axialInflow fixed during calibration."
    )
    cal_p.add_argument(
        "--no-warm-start", action="store_true", help="Skip Stage-1 convex instantaneous force warm start."
    )
    cal_p.add_argument(
        "--include-non-free-flight", action="store_true", help="Allow calibration on flagged non-free-flight logs."
    )
    cal_p.add_argument(
        "--pwm-prefix",
        action="append",
        default=None,
        help="Optional PX4 PWM parameter prefix (repeatable; defaults to PWM_MAIN, PWM_AUX).",
    )
    cal_p.add_argument("--layer-out", type=Path, default=None, help="Optional .usda output path for the fitted layer.")
    cal_p.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path.")

    return sim2real_parser


def dispatch_sim2real(args: argparse.Namespace) -> int:
    """Lazily dispatch ``nexus sim2real`` to :mod:`nexus_uav._src.sim2real`."""
    from nexus_uav._src.sim2real import run_calibrate, run_score

    if args.sim2real_command == "score":
        return run_score(args)
    if args.sim2real_command == "calibrate":
        return run_calibrate(args)
    raise ValueError(f"Unknown sim2real subcommand: {args.sim2real_command!r}")
