"""rsl_rl Proximal Policy Optimization (PPO) runner config for forest canopy avoidance."""

from __future__ import annotations

from dataclasses import field

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from ...goto.agents.rsl_rl_ppo_cfg import GoToPPORunnerCfg


@configclass
class ForestPPORunnerCfg(GoToPPORunnerCfg):
    max_iterations = 500
    experiment_name = "nexus_rl_forest"
    obs_groups: dict[str, list[str]] = field(default_factory=lambda: {"actor": ["policy"], "critic": ["critic"]})
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[128, 64], activation="elu", obs_normalization=False)

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 3.0e-4
