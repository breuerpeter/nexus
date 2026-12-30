"""Tether force component for a tethered multirotor.

Design choice: Newton 1.9.0 provides ``ModelBuilder.add_rod`` (constructing rod joints) and no
``add_flex`` builder, and ``SolverMuJoCo`` raises ``NotImplementedError`` on rod joints under both
native CPU MuJoCo (``use_mujoco_cpu=True``) and ``mujoco-warp``. :class:`TetherForce` models a
ground-anchored cable as a batched Warp force component adding unilateral spring-damper tension
and half-catenary suspended cable weight into ``state.body_f`` at the body's center of mass, plus
the resulting attachment lever-arm torque.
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


@wp.struct
class _TetherParams:
    attach_body: wp.vec3
    rest_length: float
    stiffness: float
    damping: float
    linear_density: float
    gravity: float


@wp.func
def tether_tension_magnitude(
    length: float, radial_vel: float, rest_length: float, stiffness: float, damping: float
) -> float:
    """Unilateral scalar cable tension in newtons (zero when slack or retracting faster than spring pull)."""
    return 0.0 if length <= rest_length else wp.max(0.0, stiffness * (length - rest_length) + damping * radial_vel)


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
    d = p_attach - anchor
    d_sq = wp.dot(d, d)
    length = wp.sqrt(d_sq)
    force = wp.vec3(0.0, 0.0, 0.0)
    if length > rest_length:
        u = d / length
        force = -tether_tension_magnitude(length, wp.dot(v_attach, u), rest_length, stiffness, damping) * u
    if d[2] > 0.0 and linear_density > 0.0 and gravity > 0.0:
        l_smooth = wp.sqrt(d_sq + _LEN_EPS_SQ) - _LEN_EPS
        force = force + wp.vec3(0.0, 0.0, -0.5 * linear_density * wp.min(l_smooth, rest_length) * gravity)
    return force


@wp.kernel
def _tether_wrench_kernel(
    bodies: wp.array(dtype=wp.int32),
    anchors: wp.array(dtype=wp.vec3),
    p: _TetherParams,
    body_com: wp.array(dtype=wp.vec3),
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    tension_out: wp.array(dtype=wp.float32),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    env = wp.tid()
    bi = bodies[env]
    tf = body_q[bi]
    q = wp.transform_get_rotation(tf)
    p_attach = wp.transform_get_translation(tf) + wp.quat_rotate(q, p.attach_body)
    r_com = wp.quat_rotate(q, p.attach_body - body_com[bi])
    qd = body_qd[bi]
    v_attach = wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), r_com)
    d = p_attach - anchors[env]
    d_sq = wp.dot(d, d)
    length = wp.sqrt(d_sq)
    t_mag = 0.0
    force_world = wp.vec3(0.0, 0.0, 0.0)
    if length > p.rest_length:
        u = d / length
        t_mag = tether_tension_magnitude(length, wp.dot(v_attach, u), p.rest_length, p.stiffness, p.damping)
        force_world = -t_mag * u
    if d[2] > 0.0 and p.linear_density > 0.0 and p.gravity > 0.0:
        l_smooth = wp.sqrt(d_sq + _LEN_EPS_SQ) - _LEN_EPS
        force_world = force_world + wp.vec3(
            0.0, 0.0, -0.5 * p.linear_density * wp.min(l_smooth, p.rest_length) * p.gravity
        )
    tension_out[env] = t_mag
    wp.atomic_add(body_f, bi, wp.spatial_vector(w=force_world, v=wp.cross(r_com, force_world)))


@wp.kernel
def _reset_tension(env_ids: wp.array(dtype=wp.int32), tension_out: wp.array(dtype=wp.float32)):
    tension_out[env_ids[wp.tid()]] = 0.0


class TetherForce(Component):
    """Batched unilateral tether force and attachment torque component.

    Models a cable anchored at ``anchor_world`` and attached to a rigid body at ``attach_body`` in
    body axes. Publishes scalar axial tension on the ``tension`` signal and adds the world-frame
    tether force and center-of-mass torque into ``state.body_f``.
    """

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

        bodies = _resolve_body_indices(model, self.path, num_envs=num_envs, body_indices=body_indices)
        self.num_envs = len(bodies)
        device = getattr(model, "device", None)
        self._bodies = wp.array(bodies, dtype=wp.int32, device=device)
        anchors_np = _parse_anchors(self.path, anchor_world, self.num_envs, env_origins)
        self.anchors = wp.array(anchors_np, dtype=wp.vec3, device=device)
        body_com = getattr(model, "body_com", None)
        self._body_com = (
            body_com if body_com is not None else wp.zeros(len(model.body_label), dtype=wp.vec3, device=device)
        )
        p = _TetherParams()
        p.attach_body = wp.vec3(*self.attach_body)
        p.rest_length, p.stiffness, p.damping = float(self.rest_length), float(self.stiffness), float(self.damping)
        p.linear_density, p.gravity = float(self.linear_density), float(self.gravity)
        self._params = p
        self.tension = Signal("tension", wp.float32, shape=(self.num_envs,))
        self.tension.buffer = wp.zeros(self.num_envs, dtype=wp.float32, device=device)

    def add(self, state: Any) -> None:
        """Compute tether force and attachment torque across environments and add into ``state.body_f``."""
        args = (self._bodies, self.anchors, self._params, self._body_com, state.body_q, state.body_qd)
        outs = (self.tension.buffer, state.body_f)
        wp.launch(_tether_wrench_kernel, dim=self.num_envs, inputs=args, outputs=outs, device=self._bodies.device)

    def on_reset(self, env_ids: Any = None) -> None:
        """Reset live tether tension output for indexed environments."""
        ids = as_env_ids(env_ids, device=self._bodies.device, num_envs=self.num_envs)
        if self.tension.buffer is None:
            return
        if ids is None:
            self.tension.buffer.zero_()
        elif len(ids) > 0:
            outs = (self.tension.buffer,)
            wp.launch(_reset_tension, dim=len(ids), inputs=(ids,), outputs=outs, device=self._bodies.device)

    def reset(self, env_ids: Any = None) -> None:
        """Alias for :meth:`on_reset`."""
        self.on_reset(env_ids)

    def stages(self) -> list[Stage]:
        """One device stage, ``tether_force``, writing ``tension`` and adding wrenches to ``state.body_f``."""
        return [Stage("tether_force", "device", lambda tick: self.add(tick.state), writes=(self.tension,))]
