"""Unit tests for teacher-student Dataset Aggregation (DAgger) distillation and policy export.

Exercises configuration checks, schedules, circular replay storage, multi-environment distillation,
and TorchScript plus Open Neural Network Exchange (ONNX) export parity on Central Processing Unit
(CPU) PyTorch without Isaac Lab.
"""

from __future__ import annotations

import copy
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
RL_SRC = str(Path(__file__).resolve().parents[2] / "nexus-rl/src")
if RL_SRC not in sys.path:
    sys.path.insert(0, RL_SRC)

from nexus_rl.dagger import (  # noqa: E402
    DaggerConfig,
    DaggerTrainer,
    ReplayBuffer,
    StudentMLP,
    beta_for_iteration,
    export_student_policy,
    run_dagger,
)  # fmt: skip

from nexus_uav.examples._lib.policy_rates import CtbrPolicyOffboard  # noqa: E402


class _SyntheticFlightEnv:
    def __init__(self, num_envs: int = 8, seed: int = 7, *, include_critic: bool = True) -> None:
        self.num_envs, self._seed, self._include_critic = num_envs, seed, include_critic
        self._state = torch.zeros((num_envs, 16))
        self._gen = torch.Generator().manual_seed(seed)
        self._step = 0
        self._offset, self._scale = torch.linspace(-1.5, 1.5, 16), torch.linspace(0.5, 2.5, 16)

    def _obs(self) -> dict[str, torch.Tensor]:
        s_obs = self._state * self._scale + self._offset
        if not self._include_critic:
            return {"policy": s_obs}
        priv = torch.cat([self._state[:, :4].square(), self._state[:, 4:7] * 0.5], dim=-1)
        return {"policy": s_obs, "critic": torch.cat([s_obs, priv], dim=-1)}

    def reset(self) -> dict[str, torch.Tensor]:
        self._gen.manual_seed(self._seed)
        self._step = 0
        self._state = torch.randn((self.num_envs, 16), generator=self._gen) * 0.5
        return self._obs()

    def step(self, actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        self._step += 1
        if self._step % 16 == 0:
            self._state = torch.randn((self.num_envs, 16), generator=self._gen) * 0.5
        else:
            noise = torch.randn((self.num_envs, 16), generator=self._gen) * 0.25
            self._state = (0.85 * self._state + actions.repeat(1, 4) * 0.15 + noise).clamp(-3.0, 3.0)
        return (self._obs(), torch.zeros(self.num_envs))


def _make_teacher():
    w = torch.randn((16, 4), generator=torch.Generator().manual_seed(99)) * 0.35
    b = torch.tensor([0.1, -0.2, 0.15, -0.05])
    return lambda obs: torch.tanh(obs[:, :16] @ w + b + 0.1 * torch.sin(obs[:, :4]))


def test_dagger_imports_without_isaaclab_and_checks_config_and_student() -> None:
    """Module imports without Isaac Lab and rejects bad config or student arguments."""
    if importlib.util.find_spec("isaaclab") is None:
        assert "isaaclab" not in sys.modules
    for kw in (
        {"iterations": 0}, {"iterations": True}, {"rollout_steps": 0}, {"epochs_per_iter": 0},
        {"batch_size": 0}, {"buffer_capacity": 0}, {"seed": False}, {"learning_rate": 0.0},
        {"learning_rate": float("nan")}, {"beta_start": 1.1}, {"beta_end": -0.1},
        {"beta_start": 0.3, "beta_end": 0.5}, {"beta_schedule": "cosine"}, {"hidden_dims": ()},
        {"hidden_dims": (64, 0)}, {"hidden_dims": (True,)},
    ):  # fmt: skip
        with pytest.raises(ValueError):
            DaggerConfig(**kw)
    for bad_s in ((0, 4, (8,)), (4, 0, (8,)), (4, 4, ()), (4, 4, (True,))):
        with pytest.raises(ValueError):
            StudentMLP(*bad_s)
    student = StudentMLP(4, 2, (8,))
    student.set_obs_stats(torch.tensor([1.0, -2.0, 0.0, 3.0]), torch.tensor([0.0, 1e-9, 2.0, 0.5]))
    assert student.obs_std.tolist() == pytest.approx([1e-6, 1e-6, 2.0, 0.5])
    for bad_m, bad_s in ((torch.zeros(4), torch.tensor([1.0, -1.0, 1.0, 1.0])), (torch.zeros(3), torch.ones(3))):
        with pytest.raises(ValueError):
            student.set_obs_stats(bad_m, bad_s)
    for bad_obs in (torch.zeros((8, 1)), torch.zeros((8, 3)), torch.tensor(0.0)):
        with pytest.raises(ValueError, match="observation width 4"):
            student(bad_obs)


def test_beta_for_iteration_linear_and_exponential_schedules() -> None:
    """Beta schedule matches hand-calculated linear and exponential values."""
    lin = DaggerConfig(iterations=5, beta_start=1.0, beta_end=0.0, beta_schedule="linear")
    assert [beta_for_iteration(i, lin) for i in range(5)] == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])
    assert beta_for_iteration(0, DaggerConfig(iterations=1, beta_start=0.8, beta_end=0.2)) == pytest.approx(0.8)
    exp_pos = DaggerConfig(iterations=4, beta_start=1.0, beta_end=0.125, beta_schedule="exponential")
    assert [beta_for_iteration(i, exp_pos) for i in range(4)] == pytest.approx([1.0, 0.5, 0.25, 0.125])
    exp_zero = DaggerConfig(iterations=5, beta_start=1.0, beta_end=0.0, beta_schedule="exponential")
    assert [beta_for_iteration(i, exp_zero) for i in range(5)] == pytest.approx([1.0, 0.5, 0.25, 0.125, 0.0])
    for bad_it in (-1, 5, True):
        with pytest.raises(ValueError):
            beta_for_iteration(bad_it, lin)  # type: ignore[arg-type]


def test_replay_buffer_fifo_wraparound_oversized_batch_and_seeded_batches() -> None:
    """Circular buffer preserves newest items across wraparound and yields repeatable mini-batches."""
    buf = ReplayBuffer(capacity=4, obs_dim=2, action_dim=1)
    with pytest.raises(ValueError, match="empty"):
        buf.obs_stats()

    def _rows(ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor([[float(i), float(i * 10)] for i in ids]), torch.tensor([[float(i)] for i in ids])

    for batch, exp_size, exp_ids in (
        ([0, 1, 2], 3, [0.0, 1.0, 2.0]), ([3, 4], 4, [1.0, 2.0, 3.0, 4.0]), ([5], 4, [2.0, 3.0, 4.0, 5.0]),
        ([10, 11, 12, 13, 14, 15], 4, [12.0, 13.0, 14.0, 15.0]), ([16], 4, [13.0, 14.0, 15.0, 16.0]),
    ):  # fmt: skip
        buf.add(*_rows(batch))
        assert buf.size == exp_size and sorted(buf._obs[: buf.size, 0].tolist()) == exp_ids
    b1 = list(buf.sample_batches(3, generator=torch.Generator().manual_seed(11)))
    b2 = list(buf.sample_batches(3, generator=torch.Generator().manual_seed(11)))
    assert [o.shape[0] for o, _ in b1] == [3, 1]
    assert all(torch.equal(o1, o2) and torch.equal(a1, a2) for (o1, a1), (o2, a2) in zip(b1, b2, strict=True))
    assert sorted(torch.cat([o[:, 0] for o, _ in b1]).tolist()) == [13.0, 14.0, 15.0, 16.0]
    with pytest.raises(ValueError, match="finite"):
        buf.add(torch.tensor([[float("nan"), 0.0]]), torch.zeros((1, 1)))


def test_dagger_distills_synthetic_multienv_teacher_deterministically() -> None:
    """Distillation decays beta to zero, cuts Mean Squared Error (MSE) over tenfold, and repeats."""
    cfg = DaggerConfig(
        iterations=8, rollout_steps=32, epochs_per_iter=5, batch_size=64,
        learning_rate=3e-3, beta_start=1.0, beta_end=0.0, hidden_dims=(64, 64), seed=123,
    )  # fmt: skip
    teacher = _make_teacher()
    torch.manual_seed(42)
    s_a, s_b = StudentMLP(16, 4, cfg.hidden_dims), StudentMLP(16, 4, cfg.hidden_dims)
    s_b.load_state_dict(s_a.state_dict())
    s_init = copy.deepcopy(s_a).eval()
    eval_obs = _SyntheticFlightEnv(64, seed=999).reset()
    with torch.no_grad():
        init_eval_mse = float(
            torch.nn.functional.mse_loss(s_init(eval_obs["policy"]), teacher(eval_obs["critic"])).item()
        )
    trainer = DaggerTrainer(_SyntheticFlightEnv(8, 7), teacher, s_a, cfg)
    rep_a = trainer.train()
    rep_b = run_dagger(_SyntheticFlightEnv(8, 7), teacher, s_b, cfg)
    betas = [s.beta for s in rep_a.history]
    assert len(rep_a.history) == cfg.iterations and rep_a.total_samples == 2048
    assert betas[0] == pytest.approx(1.0) and betas[-1] == pytest.approx(0.0)
    assert all(a > b for a, b in itertools.pairwise(betas))
    with torch.no_grad():
        eval_mse = float(torch.nn.functional.mse_loss(s_a(eval_obs["policy"]), teacher(eval_obs["critic"])).item())
        buf_obs, buf_act = trainer.buffer._obs[: trainer.buffer.size], trainer.buffer._actions[: trainer.buffer.size]
        init_buf_mse = float(torch.nn.functional.mse_loss(s_init(buf_obs), buf_act).item())
    assert eval_mse < init_eval_mse / 10.0 and eval_mse < 0.02
    assert rep_a.history[-1].mse_loss < init_buf_mse / 10.0 and rep_a.history[-1].mse_loss < 0.02
    assert rep_a.history[-1].mae_loss < 0.1 and not torch.allclose(s_a.obs_mean, torch.zeros(16))
    assert rep_a == rep_b and rep_a.to_dict()["total_samples"] == 2048
    assert all(torch.equal(v, s_b.state_dict()[k]) for k, v in s_a.state_dict().items())
    fb_cfg = DaggerConfig(iterations=1, rollout_steps=4, epochs_per_iter=1, batch_size=8, hidden_dims=(16,))
    rep_pol = run_dagger(_SyntheticFlightEnv(4, include_critic=False), teacher, StudentMLP(16, 4, (16,)), fb_cfg)
    assert rep_pol.total_samples == 16 and rep_pol.history[0].mse_loss >= 0.0
    # Slicing a 400-D teacher observation into a 16-D student keeps the full teacher width intact.
    wide_env = _SyntheticFlightEnv(4, seed=13)
    orig_obs = wide_env._obs
    wide_env._obs = lambda: {"policy": torch.cat([orig_obs()["policy"], torch.zeros((4, 384))], dim=-1)}  # type: ignore[method-assign]
    seen_teacher_widths: list[int] = []

    def _wide_teacher(obs: torch.Tensor) -> torch.Tensor:
        seen_teacher_widths.append(int(obs.shape[-1]))
        return teacher(obs)

    rep_slice = run_dagger(
        wide_env, _wide_teacher, StudentMLP(16, 4, (16,)), fb_cfg, teacher_obs_key="policy", student_obs_dim=16
    )
    assert rep_slice.total_samples == 16 and seen_teacher_widths == [400, 400, 400, 400]


def test_export_student_policy_torchscript_and_ctbr_offboard_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exported TorchScript matches StudentMLP and loads through CtbrPolicyOffboard."""
    torch.manual_seed(5)
    student = StudentMLP(16, 4, (32, 16))
    student.set_obs_stats(torch.linspace(-1.0, 1.0, 16), torch.cat([torch.zeros(1), torch.linspace(0.5, 2.0, 15)]))
    student.train()
    jit_path, onnx_path = export_student_policy(student, tmp_path, export_onnx=False)
    assert student.training is True and jit_path == tmp_path / "policy.pt" and jit_path.is_file() and onnx_path is None
    loaded = torch.jit.load(str(jit_path), map_location="cpu")
    for batch in (1, 5):
        x = torch.randn((batch, 16))
        with torch.no_grad():
            assert torch.allclose(loaded(x), student(x), atol=1e-5)
    for bad in (torch.zeros((8, 1)), torch.zeros((8, 15)), torch.tensor(0.0)):
        with pytest.raises((torch.jit.Error, ValueError, RuntimeError)):
            loaded(bad)
    driver = CtbrPolicyOffboard.from_torchscript(jit_path, include_prev_action=None)
    obs = torch.randn((1, 16))
    with torch.no_grad():
        ref = student(obs).numpy().reshape(4)
    assert driver.include_prev_action is True
    np.testing.assert_allclose(driver._policy(obs.numpy().reshape(16)), ref, atol=1e-5)
    with pytest.raises(ValueError, match="opset_version"):
        export_student_policy(student, tmp_path / "bad_opset", export_onnx=True, opset_version=16)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name in {"onnx", "onnxscript"} else object())
    with pytest.raises(ImportError, match="onnx"):
        export_student_policy(student, tmp_path / "no_onnx", export_onnx=True)
    forest_student = StudentMLP(400, 4, (32, 16))
    forest_student.set_obs_stats(torch.linspace(-1.0, 1.0, 400), torch.linspace(0.5, 2.0, 400))
    forest_jit, _ = export_student_policy(forest_student, tmp_path / "forest_ts", export_onnx=False)
    forest_loaded = torch.jit.load(str(forest_jit), map_location="cpu")
    fx = torch.randn((3, 400))
    with torch.no_grad():
        assert torch.allclose(forest_loaded(fx), forest_student(fx), atol=1e-5)
    with pytest.raises(ValueError, match="rejected"):
        CtbrPolicyOffboard.from_torchscript(forest_jit, include_prev_action=None)


def test_export_student_policy_onnx_and_ctbr_offboard_parity(tmp_path: Path) -> None:
    """Exported ONNX is self-contained and matches StudentMLP via CtbrPolicyOffboard.from_onnx."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(9)
    student = StudentMLP(16, 4, (32, 16))
    student.set_obs_stats(torch.linspace(-0.5, 1.5, 16), torch.linspace(0.25, 3.0, 16))
    jit_path, onnx_path = export_student_policy(student, tmp_path)
    assert jit_path.is_file() and onnx_path == tmp_path / "policy.onnx" and onnx_path.is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["policy.onnx", "policy.pt"]
    driver = CtbrPolicyOffboard.from_onnx(onnx_path)
    obs, batch_obs = torch.randn((1, 16)), torch.randn((5, 16))
    with torch.no_grad():
        ref, batch_ref = student(obs).numpy().reshape(4), student(batch_obs).numpy()
    assert driver.include_prev_action is True
    np.testing.assert_allclose(driver._policy(obs.numpy().reshape(16)), ref, atol=1e-5)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(sess.run(None, {"obs": batch_obs.numpy()})[0], batch_ref, atol=1e-5)
    with pytest.raises(Exception, match="Got invalid dimensions"):
        sess.run(None, {"obs": np.zeros((8, 1), dtype=np.float32)})
    # 400-D Forest depth students run in ONNX Runtime, while 12-D or 16-D CtbrPolicyOffboard rejects them.
    forest_student = StudentMLP(400, 4, (32, 16))
    forest_student.set_obs_stats(torch.linspace(-1.0, 1.0, 400), torch.linspace(0.5, 2.0, 400))
    forest_jit, forest_onnx = export_student_policy(forest_student, tmp_path / "forest_onnx")
    assert forest_jit.is_file() and forest_onnx is not None and forest_onnx.is_file()
    fx = torch.randn((3, 400))
    with torch.no_grad():
        f_ref = forest_student(fx).numpy()
    fsess = ort.InferenceSession(str(forest_onnx), providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(fsess.run(None, {"obs": fx.numpy()})[0], f_ref, atol=1e-5)
    with pytest.raises(ValueError, match="width 400 incompatible"):
        CtbrPolicyOffboard.from_onnx(forest_onnx)
