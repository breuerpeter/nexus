"""The plant's outputs: a ``PoseTwist`` per body and a struct per joint, written from Newton's state.

Newton keeps the plant's state in four arrays, ``body_q`` and ``body_qd`` with one row per body, and
``joint_q`` and ``joint_qd`` with every joint's coordinates end to end. The plant publishes that state as
signals, one per body and one per joint, batched across all ``num_envs`` environments in the model: the
physics' ``state`` stage runs :meth:`Outputs.write` once per tick, after the last substep. A body's signal
takes the name ``body/<label>`` and a joint's ``joints/<label>``, each with leading batch axis
``(num_envs,)``, so under the plant's path, ``vehicle``, the Recorder keys them ``vehicle/body/<label>``
and ``vehicle/joints/<label>``. A joint's struct has ``q`` and ``qd`` as vectors of that joint's widths,
one type per width, since a Warp struct's fields have fixed widths. A joint with no coordinate, a fixed
joint, writes none.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

from nexus_uav._src.core.labels import leaf_keys
from nexus_uav._src.core.schema import PoseTwist, joint_struct
from nexus_uav._src.core.signals import Signal


@wp.kernel
def write_body(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_indices: wp.array(dtype=wp.int32),
    out: wp.array(dtype=PoseTwist),
):
    """Write each environment's body pose and twist, world axes, into ``out``."""
    e = wp.tid()
    i = body_indices[e]
    tf = body_q[i]
    vd = body_qd[i]  # [linear, angular]
    p = PoseTwist()
    p.position = wp.transform_get_translation(tf)
    p.orientation = wp.transform_get_rotation(tf)
    p.linear_velocity = wp.spatial_top(vd)
    p.angular_velocity = wp.spatial_bottom(vd)
    out[e] = p


@wp.kernel
def write_joint(
    joint_q: wp.array(dtype=float),
    joint_qd: wp.array(dtype=float),
    q_starts: wp.array(dtype=wp.int32),
    nq: int,
    qd_starts: wp.array(dtype=wp.int32),
    nqd: int,
    out: wp.array(dtype=Any),
):
    """Write each environment's joint coordinates and velocities into ``out``, a struct of that joint's widths."""
    e = wp.tid()
    qs = q_starts[e]
    qds = qd_starts[e]
    s = out[e]
    for k in range(nq):
        s.q[k] = joint_q[qs + k]
    for k in range(nqd):
        s.qd[k] = joint_qd[qds + k]
    out[e] = s


def _env_groups(
    total: int, worlds: np.ndarray | None, num_envs: int, world_count: int | None, kind: str
) -> list[list[int]]:
    """Group entity indices into per-slot lists of length ``num_envs`` across environments."""
    if total == 0:
        return []
    if num_envs == 1:
        return [[i] for i in range(total)]
    if worlds is not None:
        if world_count is not None and world_count != num_envs:
            raise ValueError(f"num_envs={num_envs} does not match model.world_count={world_count}")
        per_world: list[list[int]] = [[] for _ in range(num_envs)]
        for i, w in enumerate(worlds):
            wi = int(w)
            if 0 <= wi < num_envs:
                per_world[wi].append(i)
        counts = {len(bucket) for bucket in per_world}
        if len(counts) != 1 or 0 in counts:
            raise ValueError(
                f"each world must hold the same positive number of {kind}s; got {[len(b) for b in per_world]}"
            )
        per_env = len(per_world[0])
        return [[per_world[w][slot] for w in range(num_envs)] for slot in range(per_env)]
    if total % num_envs != 0:
        raise ValueError(f"{total} {kind}s do not divide evenly across {num_envs} environments")
    per_env = total // num_envs
    return [[w * per_env + slot for w in range(num_envs)] for slot in range(per_env)]


def _world_layout(world_labels: list[str]) -> list[str]:
    """Return per-world relative paths stripped of any shared world prefix, keeping every item's leaf."""
    parts = [[seg for seg in label.split("/") if seg] or [label] for label in world_labels]
    max_prefix = min(len(p) for p in parts) - 1
    prefix_len = 0
    while prefix_len < max_prefix and len({p[prefix_len] for p in parts}) == 1:
        prefix_len += 1
    return ["/".join(p[prefix_len:]) for p in parts]


def _check_world_layout(groups: list[list[int]], labels: list[str], kind: str) -> list[str]:
    """Return environment-0 leaf keys and verify every environment holds the same relative layout."""
    env0_labels = [labels[group[0]] for group in groups]
    env0_keys = leaf_keys(env0_labels)
    if groups and len(groups[0]) > 1:
        num_envs = len(groups[0])
        env0_layout = _world_layout(env0_labels)
        for w in range(1, num_envs):
            world_layout = _world_layout([labels[group[w]] for group in groups])
            if world_layout != env0_layout:
                raise ValueError(f"world {w} {kind} layout {world_layout} does not match world 0 layout {env0_layout}")
    return env0_keys


class Outputs:
    """The batched signals a plant writes, from its finalized model.

    ``signals`` lists every output in order, the bodies then the joints, for the ``state`` stage to declare.
    ``by_label`` maps each environment-0 model label to its signal, for the builder to resolve a connection
    whose target is a body's or joint's prim.

    Args:
        model: The finalized Newton model.
        state: A state of the model; one whose ``joint_q`` is ``None`` has no joint outputs.
        num_envs: Number of parallel environments in ``model``; defaults to ``model.world_count``
            when greater than one, else ``1``.
    """

    def __init__(self, model, state, *, num_envs: int | None = None):
        raw_world_count = getattr(model, "world_count", None)
        world_count = None if raw_world_count is None else max(int(raw_world_count), 1)
        resolved = (1 if world_count is None else world_count) if num_envs is None else num_envs
        if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 1:
            raise ValueError(f"num_envs must be an integer >= 1, got {resolved!r}")
        if world_count is not None and resolved != world_count:
            raise ValueError(f"num_envs={resolved} does not match model.world_count={world_count}")
        self.num_envs = resolved
        device = getattr(model, "device", None)
        self._bodies: list[tuple[Signal, wp.array]] = []
        self._joints: list[tuple[Signal, wp.array, int, wp.array, int]] = []
        self.by_label: dict[str, Signal] = {}

        body_labels = [str(label) for label in model.body_label]
        body_worlds = model.body_world.numpy() if getattr(model, "body_world", None) is not None else None
        body_groups = _env_groups(len(body_labels), body_worlds, self.num_envs, world_count, "body")
        env0_body_labels = [body_labels[group[0]] for group in body_groups]
        self.body_keys = _check_world_layout(body_groups, body_labels, "body")
        for group, label, key in zip(body_groups, env0_body_labels, self.body_keys, strict=True):
            signal = Signal(f"body/{key}", PoseTwist, shape=(self.num_envs,))
            self._bodies.append((signal, wp.array(group, dtype=wp.int32, device=device)))
            self.by_label[label] = signal

        if model.joint_count and getattr(state, "joint_q", None) is not None:
            joint_labels = [str(label) for label in model.joint_label]
            joint_worlds = model.joint_world.numpy() if getattr(model, "joint_world", None) is not None else None
            joint_groups = _env_groups(len(joint_labels), joint_worlds, self.num_envs, world_count, "joint")
            env0_joint_labels = [joint_labels[group[0]] for group in joint_groups]
            joint_keys = _check_world_layout(joint_groups, joint_labels, "joint")
            qs, qds = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
            for group, label, key in zip(joint_groups, env0_joint_labels, joint_keys, strict=True):
                j0 = group[0]
                nq, nqd = int(qs[j0 + 1] - qs[j0]), int(qds[j0 + 1] - qds[j0])
                if any(int(qs[j + 1] - qs[j]) != nq or int(qds[j + 1] - qds[j]) != nqd for j in group[1:]):
                    raise ValueError(f"joint {label!r} has mismatched coordinate widths across environments")
                if nq == 0 and nqd == 0:
                    continue  # a fixed joint has no state to publish
                q_starts = wp.array([int(qs[j]) for j in group], dtype=wp.int32, device=device)
                qd_starts = wp.array([int(qds[j]) for j in group], dtype=wp.int32, device=device)
                signal = Signal(f"joints/{key}", joint_struct(nq, nqd), shape=(self.num_envs,))
                self._joints.append((signal, q_starts, nq, qd_starts, nqd))
                self.by_label[label] = signal

    @property
    def signals(self) -> tuple[Signal, ...]:
        """Every output, the bodies then the joints."""
        return (*(s for s, _ in self._bodies), *(s for s, *_ in self._joints))

    def write(self, state) -> None:
        """Write every output from ``state``: one batched launch per body and per joint, device-only, so the
        stage joins the captured graph.
        """
        for signal, indices in self._bodies:
            wp.launch(
                write_body,
                dim=self.num_envs,
                inputs=(state.body_q, state.body_qd, indices),
                outputs=(signal.buffer,),
                device=indices.device,
            )
        for signal, q_starts, nq, qd_starts, nqd in self._joints:
            wp.launch(
                write_joint,
                dim=self.num_envs,
                inputs=(state.joint_q, state.joint_qd, q_starts, nq, qd_starts, nqd),
                outputs=(signal.buffer,),
                device=q_starts.device,
            )


__all__ = ["Outputs", "joint_struct", "write_body", "write_joint"]
