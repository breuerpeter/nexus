"""Kitless teacher-student Dataset Aggregation (DAgger) distillation script for Isaac Lab tasks.

Loads a trained ``rsl_rl`` teacher checkpoint on a Newton-backend task, distills a student
Multilayer Perceptron (MLP) with :func:`nexus_rl.dagger.run_dagger`, and exports self-contained
TorchScript (``policy.pt``) and Open Neural Network Exchange (ONNX) (``policy.onnx``) artifacts.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium as gym
import nexus_rl  # noqa: F401  registers tasks with gymnasium
import torch
from isaaclab.app.sim_launcher import launch_simulation, validate_launch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry
from nexus_rl.dagger import DaggerConfig, StudentMLP, export_student_policy, run_dagger
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

DEFAULT_TASK = "Nexus-Quad-Forest-Direct-v0"
_CFG_KEYS = (
    "iterations", "rollout_steps", "epochs_per_iter", "batch_size", "learning_rate",
    "beta_start", "beta_end", "beta_schedule", "buffer_capacity", "seed",
)  # fmt: skip


class _RslRlRolloutAdapter:
    """Adapt ``RslRlVecEnvWrapper`` to :class:`~nexus_rl.dagger.DaggerRolloutEnv`."""

    def __init__(self, wrapped_env: RslRlVecEnvWrapper) -> None:
        self._env = wrapped_env

    @staticmethod
    def _to_dict(obs: Any) -> dict[str, torch.Tensor]:
        return {str(key): obs[key] for key in obs.keys()}

    def reset(self) -> Mapping[str, torch.Tensor]:
        self._env.reset()
        return self._to_dict(self._env.get_observations())

    def step(self, actions: torch.Tensor) -> tuple[Mapping[str, torch.Tensor], *tuple[Any, ...]]:
        obs, rewards, dones, extras = self._env.step(actions)
        return (self._to_dict(obs), rewards, dones, extras)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Distill a trained rsl_rl teacher checkpoint into a StudentMLP.")
    specs = (
        ("--task", {"default": DEFAULT_TASK}), ("--teacher_checkpoint", {"required": True}),
        ("--out_dir", {"default": ".rl-artifacts/dagger"}), ("--num_envs", {"type": int, "default": 256}),
        ("--iterations", {"type": int, "default": 10}), ("--rollout_steps", {"type": int, "default": 64}),
        ("--epochs_per_iter", {"type": int, "default": 4}), ("--batch_size", {"type": int, "default": 256}),
        ("--learning_rate", {"type": float, "default": 1e-3}), ("--beta_start", {"type": float, "default": 1.0}),
        ("--beta_end", {"type": float, "default": 0.0}),
        ("--beta_schedule", {"choices": ("linear", "exponential"), "default": "linear"}),
        ("--buffer_capacity", {"type": int, "default": 100_000}),
        ("--hidden_dims", {"type": int, "nargs": "+", "default": [256, 128, 64]}),
        ("--student_obs_key", {"default": "policy"}), ("--student_obs_dim", {"type": int, "default": None}),
        ("--teacher_obs_key", {"default": None}), ("--seed", {"type": int, "default": 0}),
        ("--device", {"default": "cuda:0"}), ("--vehicle_usd", {"default": None}),
    )  # fmt: skip
    for flag, kwargs in specs:
        ap.add_argument(flag, **kwargs)
    return ap.parse_known_args()[0]


def main() -> dict[str, Any]:
    args = _parse_args()
    ckpt_path = Path(args.teacher_checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"teacher checkpoint not found: {ckpt_path}")
    cfg = DaggerConfig(**{k: getattr(args, k) for k in _CFG_KEYS}, hidden_dims=tuple(args.hidden_dims))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    if args.vehicle_usd:
        env_cfg.scene.robot.spawn.usd_path = args.vehicle_usd
    env_cfg.scene.num_envs, env_cfg.sim.device, env_cfg.seed = args.num_envs, args.device, args.seed
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent_cfg.obs_groups = dict(agent_cfg.obs_groups or {})
    actor_groups = list(agent_cfg.obs_groups.get("actor", ["policy"]))
    if args.teacher_obs_key is not None:
        teacher_key = args.teacher_obs_key
        agent_cfg.obs_groups["actor"] = [teacher_key]
    else:
        if len(actor_groups) != 1:
            raise ValueError(f"expected single actor observation group, got {actor_groups!r}; pass --teacher_obs_key")
        teacher_key = actor_groups[0]
    agent_cfg.device = args.device

    launcher_args = {"headless": True, "device": args.device, "enable_cameras": False}
    validate_launch(env_cfg, launcher_args)
    t0 = time.time()
    with launch_simulation(env_cfg, launcher_args):
        env = gym.make(args.task, cfg=env_cfg, render_mode=None)
        try:
            wenv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = OnPolicyRunner(wenv, agent_cfg.to_dict(), log_dir=None, device=args.device)
            runner.load(str(ckpt_path))
            teacher_policy = runner.get_inference_policy(device=args.device)

            def _teacher_fn(t_obs: torch.Tensor) -> torch.Tensor:
                td = TensorDict({teacher_key: t_obs}, batch_size=[t_obs.shape[0]], device=t_obs.device)
                return teacher_policy(td)

            adapter = _RslRlRolloutAdapter(wenv)
            full_obs_dim, action_dim = int(adapter.reset()[args.student_obs_key].shape[-1]), int(wenv.num_actions)
            obs_dim = full_obs_dim if args.student_obs_dim is None else int(args.student_obs_dim)
            if not (1 <= obs_dim <= full_obs_dim):
                raise ValueError(f"--student_obs_dim must be in [1, {full_obs_dim}], got {obs_dim}")
            torch.manual_seed(cfg.seed)
            student = StudentMLP(obs_dim, action_dim, cfg.hidden_dims).to(args.device)
            report = run_dagger(
                adapter, _teacher_fn, student, cfg, student_obs_key=args.student_obs_key,
                teacher_obs_key=teacher_key, student_obs_dim=args.student_obs_dim,
            )  # fmt: skip
            jit_path, onnx_path = export_student_policy(student, out_dir / "exported")
        finally:
            env.close()

    stats = {
        "task": args.task, "teacher_checkpoint": str(ckpt_path), "num_envs": args.num_envs,
        "student_obs_key": args.student_obs_key, "teacher_obs_key": teacher_key,
        "obs_dim": obs_dim, "action_dim": action_dim, "elapsed_seconds": round(time.time() - t0, 2),
        "export": {"jit": str(jit_path), "onnx": str(onnx_path) if onnx_path is not None else None},
        **report.to_dict(),
    }  # fmt: skip
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("[nexus-rl-dagger]", json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
