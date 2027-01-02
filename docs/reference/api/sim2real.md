---
description: "API reference for nexus_uav.sim2real: generic vehicle-agnostic PX4 ULog open-loop gap scoring, hover nuisance estimation, bounded aerodynamic calibration, and comparison reporting."
---

# Sim2real

`nexus_uav.sim2real` scores open-loop rollout gaps and calibrates bounded aerodynamic parameters for
multirotor Pure Plant Universal Scene Description (USD) vehicles declaring rotor propulsion, airframe
drag, and battery packs against PX4 `.ulg` flight logs over [`rollout_open_loop`](simulation.md).
`rollout_open_loop` rejects vehicles declaring non-rotor actuators such as `NexusTorqueMotorAPI`
gimbals unless an overlay layer deactivates them. Install the optional extra to enable `.ulg` reading
and bounded optimization:

```bash
pip install "nexus-uav[sim2real]"
```

The command-line tool exposes matching `score` and `calibrate` subcommands:

```bash
nexus sim2real score flight.ulg --vehicle quad --json-out report.json --markdown-out report.md
nexus sim2real calibrate --vehicle quad --train flight_a.ulg flight_b.ulg --held-out flight_c.ulg --layer-out calibrated.usda
```

`load_vehicle_spec` derives geometry, masses, inertia tensors, rotor hub coordinates, and cant angles
directly from the composed vehicle USD stage and finalized Newton model. It also reads drag
coefficients, propulsion constants, and battery pack wiring with zero airframe lookup tables.
`build_calibration_layer_usda` writes plain-text `.usda` overlay layers targeting the vehicle's
actual `defaultPrim`, airframe `NexusDragAPI` prim, and rotor `NexusPropellerAPI` prims. Those
overlays write `nexus:aeroH`, `nexus:aeroHforce`, `nexus:translationalLift`, and
`nexus:axialInflow`, ready for `Sim(layer=...)`, `rollout_open_loop(..., layer=...)`,
`nexus run --layer ... --preset ...`, or `nexus.catalog.yaml` `layers:`.

## Vehicle introspection and ULog metadata

::: nexus_uav.sim2real.RotorSpec
::: nexus_uav.sim2real.VehicleSpec
::: nexus_uav.sim2real.FlightConfig
::: nexus_uav.sim2real.load_vehicle_spec
::: nexus_uav.sim2real.load_ulog
::: nexus_uav.sim2real.recover_flight_config

## Hover nuisance estimation

::: nexus_uav.sim2real.HoverGateConfig
::: nexus_uav.sim2real.HoverEstimate
::: nexus_uav.sim2real.estimate_hover
::: nexus_uav.sim2real.extract_command_trace
::: nexus_uav.sim2real.steady_state_rpm_from_command
::: nexus_uav.sim2real.thrust_to_normalized_pwm

## Window slicing and open-loop scoring

::: nexus_uav.sim2real.ScorerConfig
::: nexus_uav.sim2real.WindowBatch
::: nexus_uav.sim2real.HorizonMetrics
::: nexus_uav.sim2real.RolloutEvaluation
::: nexus_uav.sim2real.FlightEvaluation
::: nexus_uav.sim2real.slice_flying_windows
::: nexus_uav.sim2real.score_windows
::: nexus_uav.sim2real.evaluate_flight
::: nexus_uav.sim2real.build_nuisance_layer_usda
::: nexus_uav.sim2real.body_com_offset_frd_m
::: nexus_uav.sim2real.flight_identifier
::: nexus_uav.sim2real.split_flights
::: nexus_uav.sim2real.ned_to_nwu_vec
::: nexus_uav.sim2real.quat_ned_wxyz_to_nwu_xyzw
::: nexus_uav.sim2real.quat_nwu_xyzw_to_ned_wxyz
::: nexus_uav.sim2real.quat_rotate_xyzw
::: nexus_uav.sim2real.quat_geodesic_deg
::: nexus_uav.sim2real.velocity_at_com

## Bounded analytical aerodynamic calibration

::: nexus_uav.sim2real.CalibrationParams
::: nexus_uav.sim2real.CalibrationBounds
::: nexus_uav.sim2real.CalibrationConfig
::: nexus_uav.sim2real.CalibrationResult
::: nexus_uav.sim2real.InstantaneousAeroDataset
::: nexus_uav.sim2real.analytical_body_force
::: nexus_uav.sim2real.build_calibration_layer_usda
::: nexus_uav.sim2real.extract_instantaneous_samples
::: nexus_uav.sim2real.warm_start_analytical_params
::: nexus_uav.sim2real.fit_analytical_parameters

## Comparison reporting

::: nexus_uav.sim2real.BenchmarkReport
::: nexus_uav.sim2real.build_benchmark_report
::: nexus_uav.sim2real.format_markdown_report
::: nexus_uav.sim2real.write_json_report
::: nexus_uav.sim2real.write_comparison_rrd
