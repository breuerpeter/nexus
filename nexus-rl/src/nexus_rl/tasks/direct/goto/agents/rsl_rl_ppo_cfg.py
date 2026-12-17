"""rsl_rl Proximal Policy Optimization (PPO) runner cfg for the GoTo task: the ``rsl_rl_cfg_entry_point``
the task registration points at.

Uses a small positive ``entropy_coef`` (0.01) so exploration keeps the policy discovering goal-tracking instead of
settling into hovering in place. Paired with the env's start-state randomization, this makes convergence reliable
across seeds. Override at runtime with ``--entropy``; see ``scripts/rsl_rl/train.py``.
"""

from __future__ import annotations

from dataclasses import field

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class GoToPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 200
    save_interval = 50
    experiment_name = "nexus_rl_goto"
    obs_groups: dict[str, list[str]] = field(default_factory=lambda: {"actor": ["policy"], "critic": ["policy"]})
    actor = RslRlMLPModelCfg(
        hidden_dims=[64, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[64, 64],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,  # exploration bonus; 0 lets a bad seed lock into hovering in place
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
