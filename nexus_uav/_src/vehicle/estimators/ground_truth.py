"""GroundTruthEstimator: the passthrough estimator, which hands on a body's true pose and twist."""

from __future__ import annotations

import warp as wp

from nexus_uav._src.core.interfaces import Component, Stage
from nexus_uav._src.core.schema import PoseTwist
from nexus_uav._src.core.signals import Signal, as_env_ids


@wp.kernel
def _copy_pose_rows(
    env_ids: wp.array(dtype=wp.int32),
    src: wp.array(dtype=PoseTwist),
    dst: wp.array(dtype=PoseTwist),
):
    """Copy indexed environment pose entries from ``src`` to ``dst``."""
    e = env_ids[wp.tid()]
    dst[e] = src[e]


class GroundTruthEstimator(Component):
    """The passthrough estimator: its stage copies the pose and twist its ``pose`` input holds, the plant's
    output for the base body unless a connection on its prim names another body, to the signal ``estimate``,
    in world axes, with no noise and no delay. So a guidance or a controller that reads the estimate reads
    the values of the physics state, and one written against the estimate runs behind any estimator.

    Args:
        num_envs: Leading batch axis size, defaulting to ``1``.
    """

    role = "estimator"

    def __init__(self, *, num_envs: int = 1):
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError(f"num_envs must be an integer >= 1, got {num_envs!r}")
        self.num_envs = num_envs
        self.pose = Signal("pose", PoseTwist, shape=(self.num_envs,))
        self.estimate = Signal("estimate", PoseTwist, shape=(self.num_envs,))

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the estimator from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        return cls(num_envs=ctx.num_envs, **attrs)

    def on_reset(self, env_ids=None) -> None:
        """Refresh reset environments in ``estimate`` from ``pose`` once wiring allocates both buffers."""
        device = "cpu" if self.estimate.buffer is None else self.estimate.buffer.device
        ids = as_env_ids(env_ids, device=device, num_envs=self.num_envs)
        if self.pose.buffer is None or self.estimate.buffer is None:
            return
        if ids is None:
            wp.copy(self.estimate.buffer, self.pose.buffer)
        elif len(ids) > 0:
            wp.launch(
                _copy_pose_rows,
                dim=len(ids),
                inputs=(ids, self.pose.buffer),
                outputs=(self.estimate.buffer,),
                device=self.estimate.buffer.device,
            )

    def stages(self) -> list[Stage]:
        """One warm device stage, ``estimate``, which copies the pose into the estimate. The loop runs it after
        the sensors' stages and before the guidance's, and once over the settled state before the first tick,
        so the guidance's first stage reads an estimate.
        """
        return [Stage("estimate", "device", self._run, reads=(self.pose,), writes=(self.estimate,))]

    def _run(self, tick) -> None:
        wp.copy(self.estimate.buffer, self.pose.buffer)


__all__ = ["GroundTruthEstimator"]
