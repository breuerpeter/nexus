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
    try:
        items = [] if isinstance(value, (str, bytes)) else list(value)
    except TypeError as exc:
        raise ValueError(f"{owner}: {attr} must be a 3-element numeric vector, got {value!r}") from exc
    if len(items) != 3:
        raise ValueError(f"{owner}: {attr} must be a 3-element numeric vector, got {value!r}")
    return tuple(_check_scalar(owner, f"{attr}.{ax}", v) for ax, v in zip(("x", "y", "z"), items, strict=True))  # type: ignore[return-value]


def _resolve_body_indices(model: Any, path: str, *, owner: str, num_envs: int | None = None, body_indices: Any = None):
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
    n_bodies = len(model.body_label)
    if int(raw.min()) < 0 or int(raw.max()) >= n_bodies:
        raise ValueError(f"{path}: body_indices out of range for model with {n_bodies} bodies")
    bodies = raw.astype(np.int32, copy=True)
    if len(set(bodies.tolist())) != len(bodies):
        raise ValueError(f"{path}: body_indices must not contain duplicates")
    if num_envs is not None and len(bodies) != num_envs:
        raise ValueError(f"{path}: got {len(bodies)} body_indices for num_envs={num_envs}")
    return bodies


@wp.struct
class _WindParams:
    steady: wp.vec3
    gust_vel: wp.vec3
    gust_start_ns: wp.int64
    gust_duration_ns: wp.int64
    gust_ramp_ns: wp.int64
    turb_sigma: wp.vec3
    turb_tau: float
    seed: int
    linear_drag: wp.vec3
    drag_area: wp.vec3
    air_density: float


@wp.func
def _gust_envelope_ns(t_ns: wp.int64, start_ns: wp.int64, duration_ns: wp.int64, ramp_ns: wp.int64) -> float:
    """Raised-cosine gust envelope in ``[0, 1]`` using exact integer nanosecond boundaries."""
    u_ns = t_ns - start_ns
    if duration_ns <= wp.int64(0) or u_ns < wp.int64(0) or u_ns >= duration_ns:
        return 0.0
    if ramp_ns <= wp.int64(0):
        return 1.0
    r_ns = wp.min(ramp_ns, duration_ns // wp.int64(2))
    edge = wp.min(u_ns, duration_ns - u_ns)
    if r_ns <= wp.int64(0) or edge >= r_ns:
        return 1.0
    return 0.5 * (1.0 - wp.cos(wp.pi * wp.float32(wp.float64(edge) / wp.float64(r_ns))))


@wp.func
def gust_envelope(t: wp.float64, start_s: wp.float64, duration_s: wp.float64, ramp_s: wp.float64) -> float:
    """Smooth raised-cosine gust envelope in ``[0, 1]`` at simulation time ``t``."""
    ns = wp.float64(1.0e9)
    t_ns, s_ns = wp.int64(wp.rint(t * ns)), wp.int64(wp.rint(start_s * ns))
    return _gust_envelope_ns(t_ns, s_ns, wp.int64(wp.rint(duration_s * ns)), wp.int64(wp.rint(ramp_s * ns)))


@wp.kernel
def _wind_step_kernel(
    bodies: wp.array(dtype=wp.int32),
    p: _WindParams,
    period_ns: wp.int64,
    substeps: int,
    dt_f: float,
    use_explicit_t: int,
    explicit_t_ns: wp.int64,
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    elapsed_ns: wp.array(dtype=wp.int64),
    turb_state: wp.array(dtype=wp.vec3),
    step_count: wp.array(dtype=wp.int32),
    wind_out: wp.array(dtype=wp.vec3),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    env = wp.tid()
    k, cur_ns = step_count[env], elapsed_ns[env]
    dt_ns = period_ns
    if period_ns > wp.int64(0) and substeps > 1:
        sub, rem = wp.int64(substeps), cur_ns % period_ns
        s = wp.int64(wp.rint(wp.float64(rem) * wp.float64(sub) / wp.float64(period_ns))) % sub
        end_ns = wp.int64(wp.rint(wp.float64((s + wp.int64(1)) * period_ns) / wp.float64(sub)))
        dt_ns = end_ns - wp.int64(wp.rint(wp.float64(s * period_ns) / wp.float64(sub)))
    t_ns = explicit_t_ns if use_explicit_t != 0 else (cur_ns + dt_ns)
    turb = turb_state[env]
    if dt_f > 0.0:
        if wp.dot(p.turb_sigma, p.turb_sigma) > 0.0:
            phi = wp.exp(-dt_f / p.turb_tau)
            gain = wp.sqrt(wp.max(1.0 - phi * phi, 0.0))
            es = wp.int32(wp.uint32(p.seed) ^ (wp.uint32(env) * wp.uint32(2654435761)))
            turb = wp.vec3(
                phi * turb[0] + gain * p.turb_sigma[0] * wp.randn(wp.rand_init(es, k * 4 + 0)),
                phi * turb[1] + gain * p.turb_sigma[1] * wp.randn(wp.rand_init(es, k * 4 + 1)),
                phi * turb[2] + gain * p.turb_sigma[2] * wp.randn(wp.rand_init(es, k * 4 + 2)),
            )
            turb_state[env] = turb
        step_count[env] = k + 1
        elapsed_ns[env] = t_ns
    v_wind = p.steady + p.gust_vel * _gust_envelope_ns(t_ns, p.gust_start_ns, p.gust_duration_ns, p.gust_ramp_ns) + turb
    wind_out[env] = v_wind
    bi = bodies[env]
    q = wp.transform_get_rotation(body_q[bi])
    v_rel = wp.quat_rotate_inv(q, wp.spatial_top(body_qd[bi]) - v_wind)
    f_w = wp.quat_rotate(q, airframe_drag_force(v_rel, p.linear_drag, p.drag_area, p.air_density))
    wp.atomic_add(body_f, bi, wp.spatial_vector(w=f_w, v=wp.vec3(0.0, 0.0, 0.0)))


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

    role = "force"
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
        if isinstance(turbulence_sigma, (int, float, np.integer, np.floating)):
            s = _check_scalar(self.path, "turbulence_sigma", turbulence_sigma, non_negative=True)
            self.turbulence_sigma = (s, s, s)
        else:
            self.turbulence_sigma = _check_vec3_non_negative(self.path, "turbulence_sigma", turbulence_sigma)
        self.turbulence_tau = _check_scalar(self.path, "turbulence_tau", turbulence_tau, positive=True)
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"{self.path}: seed must be an integer, got {seed!r}")
        self.seed = int(seed)
        self.linear_drag = _check_vec3_non_negative(self.path, "linear_drag", linear_drag)
        self.drag_area = _check_vec3_non_negative(self.path, "drag_area", drag_area)
        self.air_density = _check_air_density(self.path, air_density)

        b_kw = {"owner": "WindField", "num_envs": num_envs, "body_indices": body_indices}
        bodies = _resolve_body_indices(model, self.path, **b_kw)
        n, dev = len(bodies), getattr(model, "device", None)
        self.num_envs, self._bodies = n, wp.array(bodies, dtype=wp.int32, device=dev)
        self._elapsed_ns = wp.zeros(n, dtype=wp.int64, device=dev)
        self._turb, self._step = wp.zeros(n, dtype=wp.vec3, device=dev), wp.zeros(n, dtype=wp.int32, device=dev)
        s_ns, d_ns = round(self.gust_start_s * 1e9), round(self.gust_duration_s * 1e9)
        r_ns = round(self.gust_ramp_s * 1e9)
        g0 = 1.0 if (d_ns > 0 and r_ns == 0 and s_ns == 0) else 0.0
        v0 = tuple(self.steady[i] + g0 * self.gust_velocity[i] for i in range(3))
        self._init_wind = wp.vec3(*v0)
        init_arr = np.tile(np.array([v0], dtype=np.float32), (n, 1))
        self.wind = Signal("wind", wp.vec3, shape=(n,), default=init_arr)
        self.wind.buffer = wp.array(init_arr, dtype=wp.vec3, device=dev)
        p = _WindParams()
        p.steady, p.gust_vel = wp.vec3(*self.steady), wp.vec3(*self.gust_velocity)
        p.gust_start_ns, p.gust_duration_ns, p.gust_ramp_ns = wp.int64(s_ns), wp.int64(d_ns), wp.int64(r_ns)
        p.turb_sigma, p.turb_tau, p.seed = wp.vec3(*self.turbulence_sigma), float(self.turbulence_tau), self.seed
        p.linear_drag, p.drag_area = wp.vec3(*self.linear_drag), wp.vec3(*self.drag_area)
        p.air_density = float(self.air_density)
        self._params = p

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive wind field parameters for ``TestedConfig`` receipts."""
        return {
            "path": self.path,
            "steady": list(self.steady),
            "gust_velocity": list(self.gust_velocity),
            "gust_start_s": self.gust_start_s,
            "gust_duration_s": self.gust_duration_s,
            "gust_ramp_s": self.gust_ramp_s,
            "turbulence_sigma": list(self.turbulence_sigma),
            "turbulence_tau": self.turbulence_tau,
            "seed": self.seed,
            "linear_drag": list(self.linear_drag),
            "drag_area": list(self.drag_area),
            "air_density": self.air_density,
        }

    def add(self, state: Any, dt: float, *, t: float | None = None, period: float | None = None) -> None:
        """Advance wind state by ``dt``, update ``self.wind``, and add drag force into ``state.body_f``."""
        step_dt = _check_scalar(self.path, "dt", dt, non_negative=True)
        substeps, p_ns = 1, wp.int64(round(step_dt * 1.0e9))
        if period is not None:
            p_s = _check_scalar(self.path, "period", period, positive=True)
            if step_dt > 0.0:
                substeps = round(p_s / step_dt)
                if substeps < 1 or not math.isclose(p_s, substeps * step_dt, rel_tol=1e-5, abs_tol=1e-9):
                    raise ValueError(f"{self.path}: period={p_s:g} must be a positive multiple of dt={step_dt:g}")
                p_ns = wp.int64(round(p_s * 1.0e9))
        exp_ns = wp.int64(0 if t is None else round(_check_scalar(self.path, "t", t, non_negative=True) * 1.0e9))
        ins = (self._bodies, self._params, p_ns, substeps, float(step_dt), int(t is not None), exp_ns)
        outs = (self._elapsed_ns, self._turb, self._step, self.wind.buffer, state.body_f)
        dev = self._bodies.device
        wp.launch(_wind_step_kernel, self.num_envs, (*ins, state.body_q, state.body_qd), outs, device=dev)

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset elapsed time, OU turbulence state, step counters, and initial wind for indexed environments."""
        dev = self._bodies.device
        ids = as_env_ids(env_ids, device=dev, num_envs=self.num_envs)
        if ids is None:
            for arr in (self._elapsed_ns, self._turb, self._step):
                arr.zero_()
            self.wind.buffer.fill_(self._init_wind)
        elif len(ids) > 0:
            outs = (self._elapsed_ns, self._turb, self._step, self.wind.buffer)
            wp.launch(_reset_wind_state, len(ids), (ids, self._init_wind), outs, device=dev)

    reset = on_reset

    def stages(self) -> list[Stage]:
        """One device stage, ``wind_field``, updating ``wind`` and adding drag to ``state.body_f``."""
        run = lambda tick: self.add(tick.state, tick.dt, period=tick.period if tick.period > 0.0 else None)  # noqa: E731
        return [Stage("wind_field", "device", run, writes=(self.wind,))]
