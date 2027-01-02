"""JSON, Markdown, and optional Rerun visual comparison outputs for sim2real scoring."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nexus_uav._src.api.rollout import RolloutResult
from nexus_uav._src.sim2real.config import RPM_PER_RAD_S
from nexus_uav._src.sim2real.scorer import (
    FlightEvaluation,
    WindowBatch,
    _specific_force_at_imu,
    quat_geodesic_deg,
    velocity_at_com,
)


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregated sim2real benchmark report across one or more PX4 ULog flights."""

    flights: tuple[FlightEvaluation, ...]
    aggregates: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete benchmark report to a JSON-compatible dictionary."""
        return {
            "flights": [f.to_dict() for f in self.flights],
            "aggregates": self.aggregates,
        }


def _aggregate_group(flights: Sequence[FlightEvaluation]) -> dict[str, Any]:
    """Compute mean horizon metrics and contributing counts per rollout label across a flight cohort."""
    by_label: dict[str, list[tuple[str, dict[float, dict[str, float | None]]]]] = {}
    for flight in flights:
        for label, ev in flight.rollouts.items():
            h_map = {h.horizon_s: h.to_dict() for h in ev.horizons}
            by_label.setdefault(label, []).append((flight.flight_id, h_map))

    summary: dict[str, Any] = {
        "flight_count": len(flights),
        "flights": [f.flight_id for f in flights],
        "mode_flight_counts": {label: len(entries) for label, entries in by_label.items()},
        "mode_flights": {label: [fid for fid, _ in entries] for label, entries in by_label.items()},
        "rollouts": {},
    }
    metric_keys = (
        "position_rmse_m",
        "position_p95_m",
        "velocity_rmse_m_s",
        "velocity_p95_m_s",
        "specific_force_rmse_m_s2",
        "specific_force_p95_m_s2",
        "attitude_rmse_deg",
        "attitude_p95_deg",
        "body_rate_rmse_rad_s",
        "body_rate_p95_rad_s",
        "rotor_rpm_rmse",
        "rotor_rpm_p95",
    )
    for label, entries in by_label.items():
        horizons = sorted({h for _, m in entries for h in m})
        rows = []
        for h in horizons:
            row: dict[str, Any] = {
                "horizon_s": h,
                "contributing_flights": sum(1 for _, m in entries if h in m),
            }
            for key in metric_keys:
                vals = [float(v) for _, m in entries if h in m and (v := m[h][key]) is not None]
                row[key] = round(float(np.mean(vals)), 6) if vals else None
            rows.append(row)
        summary["rollouts"][label] = rows
    return summary


def build_benchmark_report(flights: Sequence[FlightEvaluation], *, bare_payload_tol_kg: float = 0.4) -> BenchmarkReport:
    """Build a structured benchmark report with inferred bare-mass, payload, and split aggregates."""
    scored = [f for f in flights if f.skipped_reason is None and f.rollouts]

    def _mass_delta(flight: FlightEvaluation) -> float | None:
        base = flight.hover.base_mass_kg
        if base is None:
            return None
        mass = flight.weighed_mass_kg if flight.weighed_mass_kg is not None else flight.hover.mass_kg
        return None if mass is None else (mass - base)

    bare = [f for f in scored if (delta := _mass_delta(f)) is not None and abs(delta) <= bare_payload_tol_kg]
    payload = [f for f in scored if (delta := _mass_delta(f)) is not None and delta > bare_payload_tol_kg]
    unclassified = [f for f in scored if f not in bare and f not in payload]
    held_out = [f for f in scored if f.split == "held_out"]
    train = [f for f in scored if f.split == "train"]
    aggregates = {
        "all_scored": _aggregate_group(scored),
        "inferred_bare_airframe": _aggregate_group(bare),
        "payload_loaded": _aggregate_group(payload),
        "unclassified_mass": _aggregate_group(unclassified),
        "train": _aggregate_group(train),
        "held_out": _aggregate_group(held_out),
    }
    return BenchmarkReport(flights=tuple(flights), aggregates=aggregates)


def write_json_report(report: BenchmarkReport, path: str | Path) -> Path:
    """Write ``report`` as strict UTF-8 JSON (rejecting nonstandard ``NaN`` tokens) and return its path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def _fmt_opt(val: float | None, fmt: str = ".2f") -> str:
    return "-" if val is None else format(val, fmt)


def format_markdown_report(report: BenchmarkReport) -> str:
    """Render a compact Markdown summary table of recovered configs and rollout gap metrics."""
    lines: list[str] = [
        "# Sim2real Gap Baseline Report",
        "",
        "## Flight Config and Hover Diagnostics",
        "",
        "| Log | Split | Vehicle | rho (kg/m3) | m_est (kg) | Mass Src | Payload (kg) | CG (mm, FRD) | eta_bat | Lag (ms) | Status |",
        "|---|---|---|---:|---:|---|---:|---|---:|---:|---|",
    ]
    for f in report.flights:
        h = f.hover
        cg = (
            "-"
            if h.cg_offset_frd_m is None
            else f"({h.cg_offset_frd_m[0] * 1000:+.1f}, {h.cg_offset_frd_m[1] * 1000:+.1f})"
        )
        lag_ms = None if h.command_to_rpm_lag_s is None else h.command_to_rpm_lag_s * 1000.0
        eff_mass = f.weighed_mass_kg if f.weighed_mass_kg is not None else h.mass_kg
        eff_payload = None if (eff_mass is None or h.base_mass_kg is None) else eff_mass - h.base_mass_kg
        status = "scored" if f.skipped_reason is None else f.skipped_reason
        lines.append(
            f"| `{f.log_name}` | {f.split} | `{Path(f.vehicle).name}` | {h.rho_kg_m3:.3f} | "
            f"{_fmt_opt(eff_mass, '.2f')} | {f.mass_source} | {_fmt_opt(eff_payload, '+.2f')} | {cg} | "
            f"{_fmt_opt(h.battery_power_efficiency, '.3f')} | {_fmt_opt(lag_ms, '.0f')} | {status} |"
        )

    scored = [f for f in report.flights if f.skipped_reason is None and f.rollouts]
    if scored:
        lines.extend(
            [
                "",
                "## Rollout Error by Flight and Mode (RMSE)",
                "",
                "| Log | Mode | Windows | Horizon (s) | Pos (m) | Vel (m/s) | SF (m/s2) | Att (deg) | Rate (rad/s) | RPM |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for f in scored:
            for label, ev in f.rollouts.items():
                for hm in ev.horizons:
                    lines.append(
                        f"| `{f.log_name}` | {label} | {ev.num_windows} | {hm.horizon_s:.2f} | "
                        f"{hm.position_rmse_m:.3f} | {hm.velocity_rmse_m_s:.3f} | "
                        f"{hm.specific_force_rmse_m_s2:.2f} | {hm.attitude_rmse_deg:.2f} | "
                        f"{hm.body_rate_rmse_rad_s:.3f} | {_fmt_opt(hm.rotor_rpm_rmse, '.1f')} |"
                    )

    for cohort_key, title in (
        ("inferred_bare_airframe", "Inferred Bare-Mass Airframe Mean RMSE"),
        ("all_scored", "All-Scored Mean RMSE"),
    ):
        cohort = report.aggregates.get(cohort_key, {})
        rollout_map = cohort.get("rollouts", {})
        if not rollout_map:
            continue
        cohort_n = cohort["flight_count"]
        mode_counts = cohort.get("mode_flight_counts", {})
        differs = any(cnt != cohort_n for cnt in mode_counts.values())
        note = " (mode counts differ; see Flights column)" if differs else ""
        lines.extend(
            [
                "",
                f"## {title} (cohort n={cohort_n}){note}",
                "",
                "| Mode | Flights | Horizon (s) | Pos (m) | Vel (m/s) | SF (m/s2) | Att (deg) | Rate (rad/s) | RPM |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, rows in rollout_map.items():
            for row in rows:
                lines.append(
                    f"| {label} | {row['contributing_flights']} | {row['horizon_s']:.2f} | {row['position_rmse_m']:.3f} | "
                    f"{row['velocity_rmse_m_s']:.3f} | {row['specific_force_rmse_m_s2']:.2f} | "
                    f"{row['attitude_rmse_deg']:.2f} | {row['body_rate_rmse_rad_s']:.3f} | "
                    f"{_fmt_opt(row['rotor_rpm_rmse'], '.1f')} |"
                )

    return "\n".join(lines) + "\n"


def write_comparison_rrd(
    path: str | Path,
    windows: WindowBatch,
    result: RolloutResult,
    window_indices: Sequence[int],
    *,
    label: str = "sim",
    recording_name: str = "sim2real_comparison",
    com_offset_frd_m: tuple[float, float] | tuple[float, float, float] | None = None,
    imu_position_frd_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Path:
    """Write selected highest-error and lowest-error comparison windows to a Rerun ``.rrd`` recording.

    Delegates Rerun recording creation to :mod:`nexus_uav._src.logging` so ``rerun`` remains
    isolated behind the optional ``nexus-uav[rerun]`` extra.
    """
    from nexus_uav._src.logging import write_scalar_series_rrd

    t_rel = np.asarray(result.time, dtype=np.float64)
    vel_gt_all = velocity_at_com(
        windows.linear_velocity_nwu,
        windows.orientation_nwu_xyzw,
        windows.angular_velocity_nwu,
        com_offset_frd_m,
    )
    sim_sf_imu = _specific_force_at_imu(
        result,
        windows.dt_s,
        imu_position_frd_m=imu_position_frd_m,
        com_offset_frd_m=com_offset_frd_m,
    )
    series: list[tuple[str, np.ndarray, np.ndarray]] = []
    for win_idx in window_indices:
        i = int(win_idx)
        if not (0 <= i < windows.count):
            raise IndexError(f"window index {i} out of range for {windows.count} windows")
        root = f"window_{i:03d}"
        pos_err = np.linalg.norm(result.position[i] - windows.position_nwu[i], axis=-1)
        vel_err = np.linalg.norm(result.linear_velocity[i] - vel_gt_all[i], axis=-1)
        att_err = quat_geodesic_deg(result.orientation[i], windows.orientation_nwu_xyzw[i])
        rate_err = np.linalg.norm(result.body_rate[i] - windows.body_rate_frd[i], axis=-1)
        series.extend(
            [
                (f"{root}/position/error_m", t_rel, pos_err),
                (f"{root}/velocity/error_m_s", t_rel, vel_err),
                (f"{root}/attitude/error_deg", t_rel, att_err),
                (f"{root}/body_rate/error_rad_s", t_rel, rate_err),
            ]
        )
        for axis_i, axis in enumerate(("x", "y", "z")):
            series.append((f"{root}/body_rate/gt_{axis}", t_rel, windows.body_rate_frd[i, :, axis_i]))
            series.append((f"{root}/body_rate/{label}_{axis}", t_rel, result.body_rate[i, :, axis_i]))
            series.append((f"{root}/velocity/gt_{axis}", t_rel, vel_gt_all[i, :, axis_i]))
            series.append((f"{root}/velocity/{label}_{axis}", t_rel, result.linear_velocity[i, :, axis_i]))
        if t_rel.size > 1:
            sf_err = np.linalg.norm(sim_sf_imu[i] - windows.specific_force_frd[i], axis=-1)
            series.append((f"{root}/specific_force/error_m_s2", t_rel[1:], sf_err))
        if windows.rotor_rpm is not None:
            sim_rpm = np.abs(result.rotor_speeds[i]) * RPM_PER_RAD_S
            gt_rpm = np.abs(windows.rotor_rpm[i])
            for r_i in range(sim_rpm.shape[-1]):
                series.append((f"{root}/rotor_rpm/gt_r{r_i + 1}", t_rel, gt_rpm[:, r_i]))
                series.append((f"{root}/rotor_rpm/{label}_r{r_i + 1}", t_rel, sim_rpm[:, r_i]))

    return write_scalar_series_rrd(
        path,
        series,
        recording_name=recording_name,
        timeline="horizon_s",
    )
