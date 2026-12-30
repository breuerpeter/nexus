"""Ambient wind field: steady wind, raised-cosine gusts, and Ornstein-Uhlenbeck turbulence.

:class:`WindField` computes world-frame wind velocity in East North Up (ENU) axes per environment,
publishes it on the ``wind`` signal, and adds relative-airspeed body-frame drag to ``state.body_f``
via :func:`~nexus_uav._src.vehicle.forces.drag.airframe_drag_force`. Use it in place of
:class:`~nexus_uav._src.vehicle.forces.drag.AirframeDrag` on a body to avoid double-counting drag,
or leave its drag coefficients at zero when publishing ambient wind alone.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, as_env_ids
from nexus_uav._src.vehicle.rotors import STANDARD_AIR_DENSITY, _check_air_density

from .drag import _body_indices, _check_vec3_non_negative, airframe_drag_force

__all__ = ["WindField", "gust_envelope"]


def _check_scalar(owner: str, attr: str, value: Any, *, non_negative: bool = False, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{owner}: {attr} must be a number, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or (positive and val <= 0.0) or (non_negative and val < 0.0):
        raise ValueError(f"{owner}: invalid {attr}={val:g}")
    return val


def _check_vec3_finite(owner: str, attr: str, value: Any) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{owner}: {attr} must be a 3-element numeric vector, got {value!r}")
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError(f"{owner}: {attr} must be a 3-element numeric vector, got {value!r}") from exc
    if len(items) != 3:
        raise ValueError(f"{owner}: {attr} must have 3 elements, got {len(items)}")
    return tuple(_check_scalar(owner, f"{attr}.{ax}", v) for ax, v in zip(("x", "y", "z"), items, strict=True))  # type: ignore[return-value]


def _resolve_body_indices(
    model: Any, path: str, *, owner: str, num_envs: int | None = None, body_indices: Any = None
) -> np.ndarray:
    if body_indices is None:
        try:
            return _body_indices(model, path, num_envs=num_envs)
        except ValueError as exc:
            raise ValueError(str(exc).replace("NexusDragAPI applies to", f"{owner} requires")) from exc
    if num_envs is not None and (isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1):
        raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
    if isinstance(body_indices, (str, bytes)):
        raise ValueError(f"{path}: body_indices must be a 1-D integer sequence")
    try:
        items = body_indices if isinstance(body_indices, np.ndarray) else list(body_indices)
    except TypeError as exc:
        raise ValueError(f"{path}: body_indices must be a 1-D integer sequence") from exc
    if not isinstance(items, np.ndarray) and any(isinstance(x, (bool, np.bool_)) for x in items):
        raise ValueError(f"{path}: body_indices must contain integers, not booleans")
    raw = items if isinstance(items, np.ndarray) else np.asarray(items)
    if raw.ndim != 1 or raw.size == 0 or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{path}: body_indices must be a non-empty 1-D integer sequence")
    bodies = raw.astype(np.int32, copy=True)
    bad_range = int(raw.min()) < 0 or int(raw.max()) >= len(model.body_label)
    if bad_range or len(set(bodies.tolist())) != len(bodies) or (num_envs is not None and len(bodies) != num_envs):
        raise ValueError(f"{path}: invalid body_indices for num_envs={num_envs}")
    return bodies


@wp.struct
class _WindParams:
    steady: wp.vec3
    gust_vel: wp.vec3
    gust_timing: wp.vec3d
    turb_sigma: wp.vec3
    turb_tau: float
    seed: int
    linear_drag: wp.vec3
    drag_area: wp.vec3
    air_density: float


@wp.func
def _env_seed(seed: int, env: int) -> int:
    return wp.int32(wp.uint32(seed) ^ (wp.uint32(env) * wp.uint32(2654435761)))


@wp.func
def gust_envelope(t: wp.float64, start_s: wp.float64, duration_s: wp.float64, ramp_s: wp.float64) -> float:
    """Smooth raised-cosine gust envelope in ``[0, 1]`` at simulation time ``t``."""
    if duration_s <= wp.float64(0.0):
        return 0.0
    u = t - start_s
    if ramp_s <= wp.float64(0.0):
        return 1.0 if (u >= wp.float64(0.0) and u < duration_s) else 0.0
    if u <= wp.float64(0.0) or u >= duration_s:
        return 0.0
    r = wp.min(ramp_s, wp.float64(0.5) * duration_s)
    if u < r:
        return 0.5 * (1.0 - wp.cos(wp.pi * wp.float32(u / r)))
    rem = duration_s - u
    return 0.5 * (1.0 - wp.cos(wp.pi * wp.float32(rem / r))) if rem < r else 1.0


@wp.kernel
def _wind_step_kernel(
    bodies: wp.array(dtype=wp.int32),
    p: _WindParams,
    dt_ns: wp.int64,
    dt_f: float,
    use_explicit_t: int,
    explicit_t: wp.float64,
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    elapsed_ns: wp.array(dtype=wp.int64),
    turb_state: wp.array(dtype=wp.vec3),
    step_count: wp.array(dtype=wp.int32),
    wind_out: wp.array(dtype=wp.vec3),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    env = wp.tid()
    next_ns = elapsed_ns[env] + dt_ns
    t_now = explicit_t if use_explicit_t != 0 else wp.float64(next_ns) / wp.float64(1.0e9)
    turb = turb_state[env]
    if dt_f > 0.0:
        k = step_count[env]
        if p.turb_sigma[0] > 0.0 or p.turb_sigma[1] > 0.0 or p.turb_sigma[2] > 0.0:
            phi = wp.exp(-dt_f / p.turb_tau)
            gain = wp.sqrt(wp.max(1.0 - phi * phi, 0.0))
            es = _env_seed(p.seed, env)
            turb = wp.vec3(
                phi * turb[0] + gain * p.turb_sigma[0] * wp.randn(wp.rand_init(es, k * 4 + 0)),
                phi * turb[1] + gain * p.turb_sigma[1] * wp.randn(wp.rand_init(es, k * 4 + 1)),
                phi * turb[2] + gain * p.turb_sigma[2] * wp.randn(wp.rand_init(es, k * 4 + 2)),
            )
            turb_state[env] = turb
        step_count[env] = k + 1
        if use_explicit_t == 0:
            elapsed_ns[env] = next_ns
    v_wind = p.steady + p.gust_vel * gust_envelope(t_now, p.gust_timing[0], p.gust_timing[1], p.gust_timing[2]) + turb
    wind_out[env] = v_wind
    bi = bodies[env]
    q = wp.transform_get_rotation(body_q[bi])
    v_rel_body = wp.quat_rotate_inv(q, wp.spatial_top(body_qd[bi]) - v_wind)
    force_world = wp.quat_rotate(q, airframe_drag_force(v_rel_body, p.linear_drag, p.drag_area, p.air_density))
    wp.atomic_add(body_f, bi, wp.spatial_vector(w=force_world, v=wp.vec3(0.0, 0.0, 0.0)))


@wp.kernel
def _reset_wind_state(
    env_ids: wp.array(dtype=wp.int32),
    init_wind: wp.vec3,
    elapsed_ns: wp.array(dtype=wp.int64),
    turb_state: wp.array(dtype=wp.vec3),
    step_count: wp.array(dtype=wp.int32),
    wind_out: wp.array(dtype=wp.vec3),
):
    e = env_ids[wp.tid()]
    elapsed_ns[e] = wp.int64(0)
    turb_state[e] = wp.vec3(0.0, 0.0, 0.0)
    step_count[e] = 0
    wind_out[e] = init_wind


class WindField(Component):
    """Batched ambient wind and relative-airspeed drag force component.

    Combines steady world wind (m/s), a raised-cosine gust (timing in seconds from each
    environment's last reset), and discrete Ornstein-Uhlenbeck (OU) turbulence (``turbulence_sigma``
    in m/s, ``turbulence_tau`` in s). Adds body-frame drag (``linear_drag`` in N·s/m, ``drag_area``
    in m², ``air_density`` in kg/m³) into ``state.body_f`` and publishes world wind on ``wind``.
    Raises ``ValueError`` on malformed, negative, or non-finite parameters.
    """

    name: str | None = "wind"

    def __init__(
        self,
        model: Any,
        path: str,
        *,
        steady: Sequence[float] = (0.0, 0.0, 0.0),
        gust_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        gust_start_s: float = 0.0,
        gust_duration_s: float = 0.0,
        gust_ramp_s: float = 0.0,
        turbulence_sigma: float | Sequence[float] = 0.0,
        turbulence_tau: float = 1.0,
        seed: int = 0,
        linear_drag: Sequence[float] = (0.0, 0.0, 0.0),
        drag_area: Sequence[float] = (0.0, 0.0, 0.0),
        air_density: float = STANDARD_AIR_DENSITY,
        num_envs: int | None = None,
        body_indices: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self.path = str(path)
        self.steady = _check_vec3_finite(self.path, "steady", steady)
        self.gust_velocity = _check_vec3_finite(self.path, "gust_velocity", gust_velocity)
        self.gust_start_s = _check_scalar(self.path, "gust_start_s", gust_start_s, non_negative=True)
        self.gust_duration_s = _check_scalar(self.path, "gust_duration_s", gust_duration_s, non_negative=True)
        self.gust_ramp_s = _check_scalar(self.path, "gust_ramp_s", gust_ramp_s, non_negative=True)
        if isinstance(turbulence_sigma, (int, float, np.integer, np.floating)) and not isinstance(
            turbulence_sigma, (bool, np.bool_)
        ):
            self.turbulence_sigma = (
                _check_scalar(self.path, "turbulence_sigma", turbulence_sigma, non_negative=True),
            ) * 3
        else:
            self.turbulence_sigma = _check_vec3_non_negative(self.path, "turbulence_sigma", turbulence_sigma)
        self.turbulence_tau = _check_scalar(self.path, "turbulence_tau", turbulence_tau, positive=True)
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"{self.path}: seed must be an integer, got {seed!r}")
        self.seed = int(seed)
        self.linear_drag = _check_vec3_non_negative(self.path, "linear_drag", linear_drag)
        self.drag_area = _check_vec3_non_negative(self.path, "drag_area", drag_area)
        self.air_density = _check_air_density(self.path, air_density)

        bodies = _resolve_body_indices(
            model, self.path, owner="WindField", num_envs=num_envs, body_indices=body_indices
        )
        self.num_envs, dev = len(bodies), getattr(model, "device", None)
        self._bodies = wp.array(bodies, dtype=wp.int32, device=dev)
        self._elapsed_ns = wp.zeros(self.num_envs, dtype=wp.int64, device=dev)
        self._turb = wp.zeros(self.num_envs, dtype=wp.vec3, device=dev)
        self._step = wp.zeros(self.num_envs, dtype=wp.int32, device=dev)
        g0 = 1.0 if (self.gust_duration_s > 0.0 and self.gust_ramp_s == 0.0 and self.gust_start_s == 0.0) else 0.0
        v0 = tuple(self.steady[i] + g0 * self.gust_velocity[i] for i in range(3))
        self._init_wind = wp.vec3(*v0)
        init_arr = np.tile(np.array([v0], dtype=np.float32), (self.num_envs, 1))
        self.wind = Signal("wind", wp.vec3, shape=(self.num_envs,), default=init_arr)
        self.wind.buffer = wp.array(init_arr, dtype=wp.vec3, device=dev)
        p = _WindParams()
        p.steady, p.gust_vel = wp.vec3(*self.steady), wp.vec3(*self.gust_velocity)
        p.gust_timing = wp.vec3d(self.gust_start_s, self.gust_duration_s, self.gust_ramp_s)
        p.turb_sigma, p.turb_tau, p.seed = wp.vec3(*self.turbulence_sigma), float(self.turbulence_tau), self.seed
        p.linear_drag, p.drag_area = wp.vec3(*self.linear_drag), wp.vec3(*self.drag_area)
        p.air_density = float(self.air_density)
        self._params = p

    def add(self, state: Any, dt: float, *, t: float | None = None) -> None:
        """Advance wind state by ``dt``, update ``self.wind``, and add drag force into ``state.body_f``."""
        step_dt = _check_scalar(self.path, "dt", dt, non_negative=True)
        exp_t = wp.float64(0.0 if t is None else _check_scalar(self.path, "t", t))
        dt_ns, flag = wp.int64(round(step_dt * 1.0e9)), int(t is not None)
        ins = (self._bodies, self._params, dt_ns, float(step_dt), flag, exp_t, state.body_q, state.body_qd)
        outs = (self._elapsed_ns, self._turb, self._step, self.wind.buffer, state.body_f)
        wp.launch(_wind_step_kernel, dim=self.num_envs, inputs=ins, outputs=outs, device=self._bodies.device)

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset elapsed time, OU turbulence state, step counters, and initial wind for indexed environments."""
        ids = as_env_ids(env_ids, device=self._bodies.device, num_envs=self.num_envs)
        wind_buf = self.wind.buffer if self.wind.buffer is not None else self._turb
        if ids is None:
            self._elapsed_ns.zero_()
            self._turb.zero_()
            self._step.zero_()
            wind_buf.fill_(self._init_wind)
        elif len(ids) > 0:
            ins, outs = (ids, self._init_wind), (self._elapsed_ns, self._turb, self._step, wind_buf)
            wp.launch(_reset_wind_state, dim=len(ids), inputs=ins, outputs=outs, device=self._bodies.device)

    def reset(self, env_ids: Any = None) -> None:
        """Alias for :meth:`on_reset`."""
        self.on_reset(env_ids)

    def stages(self) -> list[Stage]:
        """One device stage, ``wind_field``, updating ``wind`` and adding drag to ``state.body_f``."""
        return [Stage("wind_field", "device", lambda tick: self.add(tick.state, tick.dt), writes=(self.wind,))]
