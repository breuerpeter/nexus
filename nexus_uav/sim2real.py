"""Generic open-loop PX4 ULog sim2real gap scorer and bounded aerodynamic calibrator.

Supports multirotor Pure Plant Universal Scene Description (USD) vehicles declaring rotor propulsion,
airframe drag, and battery packs over :func:`nexus_uav.rollout_open_loop`. ``rollout_open_loop``
rejects vehicles declaring non-rotor actuators such as ``NexusTorqueMotorAPI`` gimbals unless an
overlay layer deactivates them.

Requires the optional ``nexus-uav[sim2real]`` extra (``pyulog`` and ``scipy``) when reading
``.ulg`` flight logs or running bounded analytical calibration. Exports resolve lazily per Python
Enhancement Proposal (PEP) 562 so importing :mod:`nexus_uav.sim2real` stays free of ``pyulog``,
``scipy``, ``newton``, and ``warp`` until needed.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # config
    "DEFAULT_PWM_PREFIXES": ("nexus_uav._src.sim2real.config", "DEFAULT_PWM_PREFIXES"),
    "GRAVITY_M_S2": ("nexus_uav._src.sim2real.config", "GRAVITY_M_S2"),
    "RHO_STD_KG_M3": ("nexus_uav._src.sim2real.config", "RHO_STD_KG_M3"),
    "RPM_PER_RAD_S": ("nexus_uav._src.sim2real.config", "RPM_PER_RAD_S"),
    "FlightConfig": ("nexus_uav._src.sim2real.config", "FlightConfig"),
    "RotorSpec": ("nexus_uav._src.sim2real.config", "RotorSpec"),
    "VehicleSpec": ("nexus_uav._src.sim2real.config", "VehicleSpec"),
    "load_ulog": ("nexus_uav._src.sim2real.config", "load_ulog"),
    "load_vehicle_spec": ("nexus_uav._src.sim2real.config", "load_vehicle_spec"),
    "recover_flight_config": ("nexus_uav._src.sim2real.config", "recover_flight_config"),
    # hover
    "DEFAULT_HOVER_GATE": ("nexus_uav._src.sim2real.hover", "DEFAULT_HOVER_GATE"),
    "HoverEstimate": ("nexus_uav._src.sim2real.hover", "HoverEstimate"),
    "HoverGateConfig": ("nexus_uav._src.sim2real.hover", "HoverGateConfig"),
    "estimate_hover": ("nexus_uav._src.sim2real.hover", "estimate_hover"),
    "extract_command_trace": ("nexus_uav._src.sim2real.hover", "extract_command_trace"),
    "steady_state_rpm_from_command": ("nexus_uav._src.sim2real.hover", "steady_state_rpm_from_command"),
    "thrust_to_normalized_pwm": ("nexus_uav._src.sim2real.hover", "thrust_to_normalized_pwm"),
    # scorer
    "DEFAULT_HORIZONS_S": ("nexus_uav._src.sim2real.scorer", "DEFAULT_HORIZONS_S"),
    "DEFAULT_SCORER_CONFIG": ("nexus_uav._src.sim2real.scorer", "DEFAULT_SCORER_CONFIG"),
    "FlightEvaluation": ("nexus_uav._src.sim2real.scorer", "FlightEvaluation"),
    "HorizonMetrics": ("nexus_uav._src.sim2real.scorer", "HorizonMetrics"),
    "RolloutEvaluation": ("nexus_uav._src.sim2real.scorer", "RolloutEvaluation"),
    "ScorerConfig": ("nexus_uav._src.sim2real.scorer", "ScorerConfig"),
    "WindowBatch": ("nexus_uav._src.sim2real.scorer", "WindowBatch"),
    "body_com_offset_frd_m": ("nexus_uav._src.sim2real.scorer", "body_com_offset_frd_m"),
    "build_nuisance_layer_usda": ("nexus_uav._src.sim2real.scorer", "build_nuisance_layer_usda"),
    "evaluate_flight": ("nexus_uav._src.sim2real.scorer", "evaluate_flight"),
    "flight_identifier": ("nexus_uav._src.sim2real.scorer", "flight_identifier"),
    "ned_to_nwu_vec": ("nexus_uav._src.sim2real.scorer", "ned_to_nwu_vec"),
    "quat_geodesic_deg": ("nexus_uav._src.sim2real.scorer", "quat_geodesic_deg"),
    "quat_ned_wxyz_to_nwu_xyzw": ("nexus_uav._src.sim2real.scorer", "quat_ned_wxyz_to_nwu_xyzw"),
    "quat_nwu_xyzw_to_ned_wxyz": ("nexus_uav._src.sim2real.scorer", "quat_nwu_xyzw_to_ned_wxyz"),
    "quat_rotate_xyzw": ("nexus_uav._src.sim2real.scorer", "quat_rotate_xyzw"),
    "score_windows": ("nexus_uav._src.sim2real.scorer", "score_windows"),
    "slice_flying_windows": ("nexus_uav._src.sim2real.scorer", "slice_flying_windows"),
    "split_flights": ("nexus_uav._src.sim2real.scorer", "split_flights"),
    "velocity_at_com": ("nexus_uav._src.sim2real.scorer", "velocity_at_com"),
    # calibrate
    "DEFAULT_CALIBRATION_BOUNDS": ("nexus_uav._src.sim2real.calibrate", "DEFAULT_CALIBRATION_BOUNDS"),
    "DEFAULT_CALIBRATION_CONFIG": ("nexus_uav._src.sim2real.calibrate", "DEFAULT_CALIBRATION_CONFIG"),
    "CalibrationBounds": ("nexus_uav._src.sim2real.calibrate", "CalibrationBounds"),
    "CalibrationConfig": ("nexus_uav._src.sim2real.calibrate", "CalibrationConfig"),
    "CalibrationParams": ("nexus_uav._src.sim2real.calibrate", "CalibrationParams"),
    "CalibrationResult": ("nexus_uav._src.sim2real.calibrate", "CalibrationResult"),
    "InstantaneousAeroDataset": ("nexus_uav._src.sim2real.calibrate", "InstantaneousAeroDataset"),
    "analytical_body_force": ("nexus_uav._src.sim2real.calibrate", "analytical_body_force"),
    "build_calibration_layer_usda": ("nexus_uav._src.sim2real.calibrate", "build_calibration_layer_usda"),
    "extract_instantaneous_samples": ("nexus_uav._src.sim2real.calibrate", "extract_instantaneous_samples"),
    "fit_analytical_parameters": ("nexus_uav._src.sim2real.calibrate", "fit_analytical_parameters"),
    "warm_start_analytical_params": ("nexus_uav._src.sim2real.calibrate", "warm_start_analytical_params"),
    # report
    "BenchmarkReport": ("nexus_uav._src.sim2real.report", "BenchmarkReport"),
    "build_benchmark_report": ("nexus_uav._src.sim2real.report", "build_benchmark_report"),
    "format_markdown_report": ("nexus_uav._src.sim2real.report", "format_markdown_report"),
    "write_comparison_rrd": ("nexus_uav._src.sim2real.report", "write_comparison_rrd"),
    "write_json_report": ("nexus_uav._src.sim2real.report", "write_json_report"),
}

__all__ = [
    "DEFAULT_CALIBRATION_BOUNDS",
    "DEFAULT_CALIBRATION_CONFIG",
    "DEFAULT_HORIZONS_S",
    "DEFAULT_HOVER_GATE",
    "DEFAULT_PWM_PREFIXES",
    "DEFAULT_SCORER_CONFIG",
    "GRAVITY_M_S2",
    "RHO_STD_KG_M3",
    "RPM_PER_RAD_S",
    "BenchmarkReport",
    "CalibrationBounds",
    "CalibrationConfig",
    "CalibrationParams",
    "CalibrationResult",
    "FlightConfig",
    "FlightEvaluation",
    "HorizonMetrics",
    "HoverEstimate",
    "HoverGateConfig",
    "InstantaneousAeroDataset",
    "RolloutEvaluation",
    "RotorSpec",
    "ScorerConfig",
    "VehicleSpec",
    "WindowBatch",
    "analytical_body_force",
    "body_com_offset_frd_m",
    "build_benchmark_report",
    "build_calibration_layer_usda",
    "build_nuisance_layer_usda",
    "estimate_hover",
    "evaluate_flight",
    "extract_command_trace",
    "extract_instantaneous_samples",
    "fit_analytical_parameters",
    "flight_identifier",
    "format_markdown_report",
    "load_ulog",
    "load_vehicle_spec",
    "ned_to_nwu_vec",
    "quat_geodesic_deg",
    "quat_ned_wxyz_to_nwu_xyzw",
    "quat_nwu_xyzw_to_ned_wxyz",
    "quat_rotate_xyzw",
    "recover_flight_config",
    "score_windows",
    "slice_flying_windows",
    "split_flights",
    "steady_state_rpm_from_command",
    "thrust_to_normalized_pwm",
    "velocity_at_com",
    "warm_start_analytical_params",
    "write_comparison_rrd",
    "write_json_report",
]

if TYPE_CHECKING:
    from nexus_uav._src.sim2real.calibrate import (
        DEFAULT_CALIBRATION_BOUNDS,
        DEFAULT_CALIBRATION_CONFIG,
        CalibrationBounds,
        CalibrationConfig,
        CalibrationParams,
        CalibrationResult,
        InstantaneousAeroDataset,
        analytical_body_force,
        build_calibration_layer_usda,
        extract_instantaneous_samples,
        fit_analytical_parameters,
        warm_start_analytical_params,
    )
    from nexus_uav._src.sim2real.config import (
        DEFAULT_PWM_PREFIXES,
        GRAVITY_M_S2,
        RHO_STD_KG_M3,
        RPM_PER_RAD_S,
        FlightConfig,
        RotorSpec,
        VehicleSpec,
        load_ulog,
        load_vehicle_spec,
        recover_flight_config,
    )
    from nexus_uav._src.sim2real.hover import (
        DEFAULT_HOVER_GATE,
        HoverEstimate,
        HoverGateConfig,
        estimate_hover,
        extract_command_trace,
        steady_state_rpm_from_command,
        thrust_to_normalized_pwm,
    )
    from nexus_uav._src.sim2real.report import (
        BenchmarkReport,
        build_benchmark_report,
        format_markdown_report,
        write_comparison_rrd,
        write_json_report,
    )
    from nexus_uav._src.sim2real.scorer import (
        DEFAULT_HORIZONS_S,
        DEFAULT_SCORER_CONFIG,
        FlightEvaluation,
        HorizonMetrics,
        RolloutEvaluation,
        ScorerConfig,
        WindowBatch,
        body_com_offset_frd_m,
        build_nuisance_layer_usda,
        evaluate_flight,
        flight_identifier,
        ned_to_nwu_vec,
        quat_geodesic_deg,
        quat_ned_wxyz_to_nwu_xyzw,
        quat_nwu_xyzw_to_ned_wxyz,
        quat_rotate_xyzw,
        score_windows,
        slice_flying_windows,
        split_flights,
        velocity_at_com,
    )


def __getattr__(name: str) -> Any:
    """Resolve exported sim2real symbols lazily on attribute access."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attr = _LAZY_EXPORTS[name]
    return getattr(importlib.import_module(module), attr)


def __dir__() -> list[str]:
    return __all__
