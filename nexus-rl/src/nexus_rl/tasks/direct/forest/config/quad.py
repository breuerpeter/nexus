"""Open ``quad`` vehicle configuration for the forest canopy avoidance task."""

from __future__ import annotations

import gymnasium as gym
from isaaclab.utils.configclass import configclass

from ...goto.config.quad import QUAD_CFG
from ..forest_env import ForestAvoidanceEnvCfg

_TASK = "nexus_rl.tasks.direct.forest"


@configclass
class QuadForestEnvCfg(ForestAvoidanceEnvCfg):
    """Forest canopy avoidance task on the openly licensed ``quad`` quadrotor."""

    rate_gain: float = 20.0
    action_delay_steps: int = 1
    ang_vel_reward_scale: float = -0.3
    action_rate_reward_scale: float = -2.5
    rate_action_reward_scale: float = -1.5
    yaw_rate_reward_scale: float = -1.0

    def __post_init__(self):
        super().__post_init__()
        # Newton xyzw (1, 0, 0, 0) rotates 180 degrees about X so Forward Right Down (FRD) faces world +X upright.
        init = QUAD_CFG.init_state.replace(pos=(0.0, 0.0, 1.2), rot=(1.0, 0.0, 0.0, 0.0))
        self.scene.robot = QUAD_CFG.replace(init_state=init)
        self.base_body, self.thrust_sign = "body_frd", -1.0


gym.register(
    id="Nexus-Quad-Forest-Direct-v0",
    entry_point=f"{_TASK}.forest_env:ForestAvoidanceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_TASK}.config.quad:QuadForestEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_TASK}.agents.rsl_rl_ppo_cfg:ForestPPORunnerCfg",
    },
)
