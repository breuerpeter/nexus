"""Command-line execution handlers for ``nexus sim2real score`` and ``nexus sim2real calibrate``."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

from nexus_uav._src.sim2real.calibrate import (
    CalibrationConfig,
    _import_scipy_optimize,
    build_calibration_layer_usda,
    fit_analytical_parameters,
)
from nexus_uav._src.sim2real.config import DEFAULT_PWM_PREFIXES, _require_pyulog, load_vehicle_spec
from nexus_uav._src.sim2real.report import (
    build_benchmark_report,
    format_markdown_report,
    write_comparison_rrd,
    write_json_report,
)
from nexus_uav._src.sim2real.scorer import ScorerConfig, evaluate_flight, flight_identifier, split_flights


def _collect_ulogs(inputs: list[str], *, min_mtime_age_s: float = 2.0) -> list[Path]:
    """Expand positional file and directory arguments into canonical, deduplicated ``.ulg`` paths."""
    found: list[Path] = []
    seen: set[str] = set()
    now = time.time()

    def _add(path: Path) -> None:
        fid = flight_identifier(path)
        if fid not in seen:
            seen.add(fid)
            found.append(Path(fid))

    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.glob("*.ulg")):
                if min_mtime_age_s > 0.0 and (now - child.stat().st_mtime) < min_mtime_age_s:
                    print(f"Skipping active download (<{min_mtime_age_s:.0f}s old): {child.name}", file=sys.stderr)
                    continue
                _add(child)
        elif p.is_file():
            _add(p)
        else:
            raise FileNotFoundError(f"Input path does not exist: {p}")
    return found


def run_score(args: argparse.Namespace) -> int:
    """Run the ``nexus sim2real score`` pipeline from parsed command-line arguments."""
    _require_pyulog()
    if args.rrd is not None:
        from nexus_uav._src.logging import require_rerun

        require_rerun()
    ulog_paths = _collect_ulogs(args.inputs, min_mtime_age_s=args.min_mtime_age)
    if not ulog_paths:
        print("No .ulg files found.", file=sys.stderr)
        return 1
    if args.weighed_mass_kg is not None and len(ulog_paths) > 1:
        print("--weighed-mass-kg applies to a single .ulg file; pass one input log at a time.", file=sys.stderr)
        return 2

    scorer_cfg = ScorerConfig(
        dt_s=args.dt,
        substeps=args.substeps,
        horizons_s=args.horizons,
        stride_s=args.stride,
        max_windows=args.max_windows,
        batch_size=args.batch_size,
        device=args.device,
    )
    bus_modes = ("battery", "nominal", "measured") if args.bus_voltage == "all" else (args.bus_voltage,)
    splits = split_flights(ulog_paths, held_out_fraction=args.held_out_fraction)
    pwm_prefixes = tuple(args.pwm_prefix) if getattr(args, "pwm_prefix", None) else DEFAULT_PWM_PREFIXES

    layers = list(args.layer) if args.layer else None
    spec = load_vehicle_spec(args.vehicle, catalog=args.catalog, layers=layers)

    evaluations = []
    rrd_written = False
    for path in ulog_paths:
        ev, windows, trajectories = evaluate_flight(
            path,
            vehicle=args.vehicle,
            spec=spec,
            scene=args.scene,
            catalog=args.catalog,
            layers=layers,
            scorer=scorer_cfg,
            split=splits[flight_identifier(path)],
            bus_voltage_modes=bus_modes,
            include_nuisance_adjusted=not args.no_nuisance_adjust,
            require_free_flight=not args.include_non_free_flight,
            require_matching_rotor_count=not args.allow_rotor_count_mismatch,
            weighed_mass_kg=args.weighed_mass_kg,
            pwm_prefixes=pwm_prefixes,
        )
        evaluations.append(ev)
        if args.rrd is not None and not rrd_written and windows is not None and ev.rollouts:
            pref_label = "nuisance_adjusted" if "nuisance_adjusted" in ev.rollouts else next(iter(ev.rollouts))
            roll_ev = ev.rollouts[pref_label]
            picks = sorted({i for i in (roll_ev.best_window_index, roll_ev.worst_window_index) if i is not None})
            if picks:
                write_comparison_rrd(
                    args.rrd,
                    windows,
                    trajectories[pref_label],
                    picks,
                    label=pref_label,
                    com_offset_frd_m=roll_ev.com_offset_frd_m,
                    imu_position_frd_m=spec.imu_position_frd_m,
                )
                rrd_written = True
        del windows, trajectories
        gc.collect()

    report = build_benchmark_report(evaluations)
    md = format_markdown_report(report)
    print(md)
    if args.json_out is not None:
        write_json_report(report, args.json_out)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    return 0


def run_calibrate(args: argparse.Namespace) -> int:
    """Run the ``nexus sim2real calibrate`` pipeline from parsed command-line arguments."""
    _require_pyulog()
    _import_scipy_optimize()
    layers = list(args.layer) if args.layer else None
    pwm_prefixes = tuple(args.pwm_prefix) if getattr(args, "pwm_prefix", None) else DEFAULT_PWM_PREFIXES
    spec = load_vehicle_spec(args.vehicle, catalog=args.catalog, layers=layers)
    cfg = CalibrationConfig(
        scorer=ScorerConfig(
            dt_s=args.dt,
            substeps=args.substeps,
            horizons_s=args.horizons,
            stride_s=args.stride,
            max_windows=args.max_windows,
            batch_size=args.batch_size,
            device=args.device,
        ),
        optimize_translational_lift=not args.no_translational_lift,
        optimize_axial_inflow=not args.no_axial_inflow,
        optimize_aero_h=args.optimize_aero_h,
        warm_start=not args.no_warm_start,
        require_free_flight=not args.include_non_free_flight,
        method=args.method,
        bus_voltage_mode=args.bus_voltage,
        maxfev=args.maxfev,
    )
    result = fit_analytical_parameters(
        args.train,
        vehicle=args.vehicle,
        held_out_ulogs=args.held_out,
        spec=spec,
        scene=args.scene,
        catalog=args.catalog,
        layers=layers,
        config=cfg,
        pwm_prefixes=pwm_prefixes,
    )

    print(
        f"Fitted analytical params (evals={result.eval_count}, train_loss {result.baseline_train_loss:.4f} -> "
        f"{result.fitted_train_loss:.4f}): {result.params.to_dict()}"
    )
    if args.layer_out is not None:
        args.layer_out.parent.mkdir(parents=True, exist_ok=True)
        args.layer_out.write_text(
            build_calibration_layer_usda(result.params, spec, active_params=result.active_params),
            encoding="utf-8",
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"analytical": result.to_dict()}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return 0
