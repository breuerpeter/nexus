"""Tether force component for a tethered multirotor.

Design choice: Newton 1.9.0 provides ``ModelBuilder.add_rod`` (constructing rod joints) and no
``add_flex`` builder, and ``SolverMuJoCo`` raises ``NotImplementedError`` on rod joints under both
native CPU MuJoCo (``use_mujoco_cpu=True``) and ``mujoco-warp``. :class:`TetherForce` models a
ground-anchored cable as a batched Warp force component adding unilateral spring-damper tension
and smooth half-catenary suspended cable weight into ``state.body_f`` at the body's center of
mass, plus the resulting attachment lever-arm torque.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.signals import Signal, as_env_ids

from .wind import _check_scalar, _check_vec3_finite, _resolve_body_indices

DEFAULT_GRAVITY = 9.81
_LEN_EPS = 1.0e-6
_LEN_EPS_SQ = _LEN_EPS * _LEN_EPS

__all__ = ["DEFAULT_GRAVITY", "TetherForce", "tether_force_world", "tether_tension_magnitude"]


def _parse_anchors(path: str, anchor_world: Any, num_envs: int, env_origins: Any) -> np.ndarray:
    arr = np.asarray(anchor_world)
    if arr.ndim == 1:
        anchors = np.tile(np.array([_check_vec3_finite(path, "anchor_world", anchor_world)], np.float32), (num_envs, 1))
    elif arr.ndim == 2 and arr.shape == (num_envs, 3):
        anchors = np.asarray([_check_vec3_finite(path, "anchor_world", row) for row in anchor_world], np.float32)
    else:
        raise ValueError(f"{path}: anchor_world must have shape (3,) or ({num_envs}, 3), got {arr.shape}")
    if env_origins is not None:
        orig = np.asarray(env_origins)
        if orig.ndim != 2 or orig.shape != (num_envs, 3):
            raise ValueError(f"{path}: env_origins must have shape ({num_envs}, 3), got {orig.shape}")
        anchors = anchors + np.asarray([_check_vec3_finite(path, "env_origins", r) for r in env_origins], np.float32)
    return np.ascontiguousarray(anchors, dtype=np.float32)


@wp.func
def tether_tension_magnitude(
    length: float, radial_vel: float, rest_length: float, stiffness: float, damping: float
) -> float:
    """Unilateral scalar cable tension in newtons (zero when slack or retracting faster than spring pull)."""
    return 0.0 if length <= rest_length else wp.max(0.0, stiffness * (length - rest_length) + damping * radial_vel)


@wp.func
def _eval_tether(p_attach: wp.vec3, v_attach: wp.vec3, anchor: wp.vec3, cfg: wp.vec4, gravity: float) -> wp.vec4:
    """Compute ``(fx, fy, fz, tension)`` where ``cfg = (rest_length, stiffness, damping, linear_density)``."""
    d = p_attach - anchor
    d_sq, t_mag, force = wp.dot(d, d), 0.0, wp.vec3(0.0, 0.0, 0.0)
    length = wp.sqrt(d_sq)
    if length > cfg[0]:
        u = d / length
        t_mag = tether_tension_magnitude(length, wp.dot(v_attach, u), cfg[0], cfg[1], cfg[2])
        force = -t_mag * u
    if d[2] > 0.0 and cfg[3] > 0.0 and gravity > 0.0:
        l_reg = wp.sqrt(d_sq + _LEN_EPS_SQ)
        force = force + wp.vec3(0.0, 0.0, -0.5 * cfg[3] * wp.min(l_reg - _LEN_EPS, cfg[0]) * (d[2] / l_reg) * gravity)
    return wp.vec4(force[0], force[1], force[2], t_mag)


@wp.func
def tether_force_world(
    p_attach: wp.vec3,
    v_attach: wp.vec3,
    anchor: wp.vec3,
    rest_length: float,
    stiffness: float,
    damping: float,
    linear_density: float,
    gravity: float,
) -> wp.vec3:
    """World-frame tether force at ``p_attach``: unilateral tension plus smooth half-catenary weight."""
    res = _eval_tether(p_attach, v_attach, anchor, wp.vec4(rest_length, stiffness, damping, linear_density), gravity)
    return wp.vec3(res[0], res[1], res[2])


@wp.kernel
def _tether_wrench_kernel(
    bodies: wp.array(dtype=wp.int32),
    anchors: wp.array(dtype=wp.vec3),
    attach_body: wp.vec3,
    cfg: wp.vec4,
    gravity: float,
    body_com: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    tension_out: wp.array(dtype=wp.float32),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    env = wp.tid()
    bi = bodies[env]
    tf, qd = body_q[bi], body_qd[bi]
    q = wp.transform_get_rotation(tf)
    p_attach = wp.transform_get_translation(tf) + wp.quat_rotate(q, attach_body)
    r_com = wp.quat_rotate(q, attach_body - body_com[bi])
    v_attach = wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), r_com)
    res = _eval_tether(p_attach, v_attach, anchors[env], cfg, gravity)
    force_world = wp.vec3(res[0], res[1], res[2])
    tension_out[env] = res[3]
    wp.atomic_add(body_f, bi, wp.spatial_vector(w=force_world, v=wp.cross(r_com, force_world)))


@wp.kernel
def _reset_tension(env_ids: wp.array(dtype=wp.int32), tension_out: wp.array(dtype=wp.float32)):
    tension_out[env_ids[wp.tid()]] = 0.0


class TetherForce(Component):
    """Batched unilateral tether force and attachment torque component.

    Models a cable anchored at ``anchor_world`` plus optional ``env_origins`` (m) and attached at
    ``attach_body`` (m, body axes) with ``rest_length`` (m), ``stiffness`` (N/m), ``damping``
    (N·s/m), ``linear_density`` (kg/m), and ``gravity`` (m/s²). Publishes axial tension (N) on
    ``tension`` and adds force and center-of-mass torque into ``state.body_f``. Raises
    ``ValueError`` on malformed, negative, or non-finite parameters.
    """

    role = "force"
    name: str | None = "tether"

    def __init__(
        self,
        model: Any,
        path: str,
        *,
        anchor_world: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        attach_body: Sequence[float] = (0.0, 0.0, 0.0),
        rest_length: float = 10.0,
        stiffness: float = 200.0,
        damping: float = 5.0,
        linear_density: float = 0.0,
        gravity: float = DEFAULT_GRAVITY,
        env_origins: Sequence[Sequence[float]] | np.ndarray | None = None,
        num_envs: int | None = None,
        body_indices: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self.path = str(path)
        self.attach_body = _check_vec3_finite(self.path, "attach_body", attach_body)
        self.rest_length = _check_scalar(self.path, "rest_length", rest_length, positive=True)
        self.stiffness = _check_scalar(self.path, "stiffness", stiffness, non_negative=True)
        self.damping = _check_scalar(self.path, "damping", damping, non_negative=True)
        self.linear_density = _check_scalar(self.path, "linear_density", linear_density, non_negative=True)
        self.gravity = _check_scalar(self.path, "gravity", gravity, non_negative=True)

        b_kw = {"owner": "TetherForce", "num_envs": num_envs, "body_indices": body_indices}
        bodies = _resolve_body_indices(model, self.path, **b_kw)
        n, dev = len(bodies), getattr(model, "device", None)
        self.num_envs, self._bodies = n, wp.array(bodies, dtype=wp.int32, device=dev)
        self.anchors = wp.array(_parse_anchors(self.path, anchor_world, n, env_origins), dtype=wp.vec3, device=dev)
        bcom = getattr(model, "body_com", None)
        self._body_com = bcom if bcom is not None else wp.zeros(len(model.body_label), dtype=wp.vec3, device=dev)
        self._attach_wp = wp.vec3(*self.attach_body)
        self._cfg_wp = wp.vec4(self.rest_length, self.stiffness, self.damping, self.linear_density)
        self.tension = Signal("tension", wp.float32, shape=(n,))
        self.tension.buffer = wp.zeros(n, dtype=wp.float32, device=dev)

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive tether parameters for ``TestedConfig`` receipts."""
        return {
            "path": self.path,
            "attach_body": list(self.attach_body),
            "rest_length": self.rest_length,
            "stiffness": self.stiffness,
            "damping": self.damping,
            "linear_density": self.linear_density,
            "gravity": self.gravity,
        }

    def add(self, state: Any) -> None:
        """Compute tether force and attachment torque across environments and add into ``state.body_f``."""
        ins = (self._bodies, self.anchors, self._attach_wp, self._cfg_wp, float(self.gravity), self._body_com)
        outs, dev = (self.tension.buffer, state.body_f), self._bodies.device
        wp.launch(_tether_wrench_kernel, self.num_envs, (*ins, state.body_q, state.body_qd), outs, device=dev)

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset live tether tension output for indexed environments."""
        ids = as_env_ids(env_ids, device=self._bodies.device, num_envs=self.num_envs)
        if ids is None:
            self.tension.buffer.zero_()
        elif len(ids) > 0:
            wp.launch(_reset_tension, len(ids), (ids,), (self.tension.buffer,), device=ids.device)

    reset = on_reset

    def stages(self) -> list[Stage]:
        """One device stage, ``tether_force``, writing ``tension`` and adding wrenches to ``state.body_f``."""
        return [Stage("tether_force", "device", lambda tick: self.add(tick.state), writes=(self.tension,))]
