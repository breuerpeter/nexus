"""Teacher-student Dataset Aggregation (DAgger) distillation and policy export.

Uses only the Python standard library and PyTorch so Central Processing Unit (CPU) tests run
without Isaac Lab. Exported TorchScript and Open Neural Network Exchange (ONNX) models bake
observation normalization into the graph for direct deployment.
"""

import copy
import importlib.util
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pos_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def _finite_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    return float(val)


def _check_dims(dims: Sequence[int]) -> tuple[int, ...]:
    if isinstance(dims, (str, bytes)) or not isinstance(dims, Sequence) or not dims:
        raise ValueError(f"hidden_dims must be a non-empty sequence of positive integers, got {dims!r}")
    return tuple(_pos_int(d, "hidden_dims entry") for d in dims)


@dataclass(frozen=True)
class DaggerConfig:
    """Hyperparameters for iterative teacher-student DAgger distillation."""

    iterations: int = 10
    rollout_steps: int = 64
    epochs_per_iter: int = 4
    batch_size: int = 256
    learning_rate: float = 1e-3
    beta_start: float = 1.0
    beta_end: float = 0.0
    beta_schedule: Literal["linear", "exponential"] = "linear"
    buffer_capacity: int = 100_000
    hidden_dims: tuple[int, ...] = (256, 128, 64)
    seed: int = 0

    def __post_init__(self) -> None:
        for k in ("iterations", "rollout_steps", "epochs_per_iter", "batch_size", "buffer_capacity"):
            _pos_int(getattr(self, k), k)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        lr = _finite_float(self.learning_rate, "learning_rate")
        b0, b1 = _finite_float(self.beta_start, "beta_start"), _finite_float(self.beta_end, "beta_end")
        if lr <= 0.0 or not (0.0 <= b1 <= b0 <= 1.0) or self.beta_schedule not in ("linear", "exponential"):
            raise ValueError(f"invalid lr={lr}, beta=({b0}, {b1}), or schedule={self.beta_schedule!r}")
        for k, v in (("learning_rate", lr), ("beta_start", b0), ("beta_end", b1), ("hidden_dims", _check_dims(self.hidden_dims))):  # fmt: skip
            object.__setattr__(self, k, v)


def beta_for_iteration(iteration: int, cfg: DaggerConfig) -> float:
    """Return the teacher-mixing probability for ``iteration``.

    Linear schedules interpolate evenly from ``beta_start`` to ``beta_end``. Exponential schedules
    interpolate geometrically when ``beta_end > 0``, and otherwise halve
    ``beta_start * (0.5 ** iteration)`` before reaching ``0.0`` on the final iteration.
    """
    if isinstance(iteration, bool) or not isinstance(iteration, int) or not (0 <= iteration < cfg.iterations):
        raise ValueError(f"iteration must be in [0, {cfg.iterations}), got {iteration!r}")
    if cfg.iterations == 1 or iteration == 0:
        return cfg.beta_start
    frac = iteration / (cfg.iterations - 1)
    if cfg.beta_schedule == "linear":
        return float(cfg.beta_start + frac * (cfg.beta_end - cfg.beta_start))
    if cfg.beta_start == 0.0 or cfg.beta_start == cfg.beta_end:
        return cfg.beta_start
    if cfg.beta_end > 0.0:
        return float(cfg.beta_start * ((cfg.beta_end / cfg.beta_start) ** frac))
    return 0.0 if iteration == cfg.iterations - 1 else float(cfg.beta_start * (0.5**iteration))


class StudentMLP(nn.Module):
    """Multilayer Perceptron (MLP) student policy with baked observation normalization buffers."""

    obs_dim: int
    action_dim: int
    obs_mean: torch.Tensor
    obs_std: torch.Tensor

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: Sequence[int] = (256, 128, 64)) -> None:
        super().__init__()
        self.obs_dim, self.action_dim = _pos_int(obs_dim, "obs_dim"), _pos_int(action_dim, "action_dim")
        self.hidden_dims = _check_dims(hidden_dims)
        self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))
        layers: list[nn.Module] = []
        in_dim = self.obs_dim
        for w in self.hidden_dims:
            layers.extend((nn.Linear(in_dim, w), nn.ELU()))
            in_dim = w
        self.net = nn.Sequential(*layers, nn.Linear(in_dim, self.action_dim))

    @torch.jit.unused
    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor, *, eps: float = 1e-6) -> None:
        """Update non-trainable observation normalization buffers with an epsilon floor."""
        floor = _finite_float(eps, "eps")
        if floor <= 0.0:
            raise ValueError(f"eps must be positive, got {eps!r}")
        dev = self.obs_mean.device
        m, s = torch.as_tensor(mean, dtype=torch.float32, device=dev), torch.as_tensor(std, dtype=torch.float32, device=dev)  # fmt: skip
        if m.shape != (self.obs_dim,) or s.shape != (self.obs_dim,):
            raise ValueError(f"mean and std must have shape ({self.obs_dim},)")
        if not (torch.isfinite(m).all() and torch.isfinite(s).all()) or bool((s < 0.0).any().item()):
            raise ValueError("observation mean and std must be finite with non-negative std")
        with torch.no_grad():
            self.obs_mean.copy_(m)
            self.obs_std.copy_(s.clamp_min(floor))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim < 1 or obs.shape[-1] != self.obs_dim:
            raise ValueError("expected observation width " + str(self.obs_dim))
        return self.net((obs - self.obs_mean) / self.obs_std)


class ReplayBuffer:
    """Fixed-capacity circular buffer holding ``(student_obs, teacher_actions)`` pairs."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int, *, device: str | torch.device = "cpu") -> None:
        self.capacity, self.obs_dim, self.action_dim = _pos_int(capacity, "capacity"), _pos_int(obs_dim, "obs_dim"), _pos_int(action_dim, "action_dim")  # fmt: skip
        self.device = torch.device(device)
        self._obs = torch.zeros((self.capacity, self.obs_dim), dtype=torch.float32, device=self.device)
        self._actions = torch.zeros((self.capacity, self.action_dim), dtype=torch.float32, device=self.device)
        self._cursor = self._size = 0

    @property
    def size(self) -> int:
        return self._size

    def add(self, obs: torch.Tensor, actions: torch.Tensor) -> None:
        """Append observations and teacher actions, overwriting oldest items on wrap."""
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).detach()
        a = torch.as_tensor(actions, dtype=torch.float32, device=self.device).detach()
        if o.ndim != 2 or a.ndim != 2 or o.shape != (a.shape[0], self.obs_dim) or a.shape[1] != self.action_dim:
            raise ValueError(f"expected shapes (N, {self.obs_dim}) and (N, {self.action_dim}), got {tuple(o.shape)} and {tuple(a.shape)}")  # fmt: skip
        if not (torch.isfinite(o).all() and torch.isfinite(a).all()):
            raise ValueError("replay buffer inputs must be finite")
        n = int(o.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            self._obs.copy_(o[-self.capacity :])
            self._actions.copy_(a[-self.capacity :])
            self._cursor, self._size = 0, self.capacity
            return
        first = min(n, self.capacity - self._cursor)
        self._obs[self._cursor : self._cursor + first].copy_(o[:first])
        self._actions[self._cursor : self._cursor + first].copy_(a[:first])
        if first < n:
            self._obs[: n - first].copy_(o[first:])
            self._actions[: n - first].copy_(a[first:])
        self._cursor, self._size = (self._cursor + n) % self.capacity, min(self.capacity, self._size + n)

    def obs_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._size == 0:
            raise ValueError("replay buffer is empty")
        data = self._obs[: self._size]
        return data.mean(dim=0), data.std(dim=0, unbiased=False)

    def sample_batches(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield shuffled mini-batches covering all stored samples once."""
        bs = _pos_int(batch_size, "batch_size")
        if self._size == 0:
            return
        gen_dev = generator.device if generator is not None else self.device
        perm = torch.randperm(self._size, generator=generator, device=gen_dev).to(self.device)
        for start in range(0, self._size, bs):
            idx = perm[start : start + bs]
            yield self._obs[idx], self._actions[idx]


class DaggerRolloutEnv(Protocol):
    """Minimal environment interface decoupled from Isaac Lab."""

    def reset(self) -> Mapping[str, torch.Tensor]: ...
    def step(self, actions: torch.Tensor) -> tuple[Mapping[str, torch.Tensor], *tuple[Any, ...]]: ...


@dataclass(frozen=True)
class DaggerIterationStats:
    """Summary metrics recorded at the end of one DAgger iteration."""

    iteration: int
    beta: float
    buffer_size: int
    mse_loss: float
    mae_loss: float


@dataclass(frozen=True)
class DaggerReport:
    """Aggregated distillation history across all DAgger iterations."""

    history: tuple[DaggerIterationStats, ...]
    total_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {"total_samples": self.total_samples, "history": [asdict(item) for item in self.history]}


def _select_teacher_key(obs_map: Mapping[str, torch.Tensor], explicit: str | None) -> str:
    if explicit is not None:
        if explicit not in obs_map:
            raise KeyError(f"teacher observation key {explicit!r} missing from {sorted(obs_map)}")
        return explicit
    for candidate in ("critic", "teacher", "policy"):
        if candidate in obs_map:
            return candidate
    raise KeyError(f"observation mapping {sorted(obs_map)} has no 'critic', 'teacher', or 'policy' key")


class DaggerTrainer:
    """Stateful DAgger trainer collecting teacher-student rollouts and fitting a ``StudentMLP``."""

    def __init__(
        self, env: DaggerRolloutEnv, teacher_fn: Callable[[torch.Tensor], torch.Tensor], student: StudentMLP,
        cfg: DaggerConfig, *, student_obs_key: str = "policy", teacher_obs_key: str | None = None,
        student_obs_dim: int | None = None,
    ) -> None:  # fmt: skip
        if student_obs_dim is not None and _pos_int(student_obs_dim, "student_obs_dim") != student.obs_dim:
            raise ValueError(f"student_obs_dim ({student_obs_dim}) must match student.obs_dim ({student.obs_dim})")
        self.env, self.teacher_fn, self.student, self.cfg = env, teacher_fn, student, cfg
        self.student_obs_key, self.teacher_obs_key, self.student_obs_dim = student_obs_key, teacher_obs_key, student_obs_dim  # fmt: skip
        self.device = student.obs_mean.device
        self.buffer = ReplayBuffer(cfg.buffer_capacity, student.obs_dim, student.action_dim, device=self.device)
        self.optimizer = torch.optim.Adam(student.parameters(), lr=cfg.learning_rate)
        self._rng = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self._obs: Mapping[str, torch.Tensor] | None = None
        self._total_samples = 0

    def _eval_buffer(self) -> tuple[float, float]:
        self.student.eval()
        sq_sum = abs_sum = 0.0
        total = 0
        with torch.no_grad():
            for start in range(0, self.buffer.size, self.cfg.batch_size):
                end = min(start + self.cfg.batch_size, self.buffer.size)
                err = self.student(self.buffer._obs[start:end]) - self.buffer._actions[start:end]
                sq_sum += float(err.square().sum().item())
                abs_sum += float(err.abs().sum().item())
                total += int(err.numel())
        return sq_sum / total, abs_sum / total

    def step_iteration(self, iteration: int) -> DaggerIterationStats:
        """Collect rollouts, refresh normalization statistics, and optimize the student."""
        beta = beta_for_iteration(iteration, self.cfg)
        if self._obs is None:
            self._obs = self.env.reset()
        self.student.eval()
        for _ in range(self.cfg.rollout_steps):
            if self.student_obs_key not in self._obs:
                raise KeyError(f"student observation key {self.student_obs_key!r} missing from {sorted(self._obs)}")
            s_raw = self._obs[self.student_obs_key]
            t_raw = self._obs[_select_teacher_key(self._obs, self.teacher_obs_key)]
            if self.student_obs_dim is not None:
                if s_raw.ndim != 2 or s_raw.shape[1] < self.student_obs_dim:
                    raise ValueError(f"student obs shape {tuple(s_raw.shape)} narrower than {self.student_obs_dim}")
                s_src = s_raw[:, : self.student_obs_dim]
            else:
                s_src = s_raw
            s_obs = s_src.detach().to(device=self.device, dtype=torch.float32)
            with torch.no_grad():
                t_act = self.teacher_fn(t_raw).detach().to(device=self.device, dtype=torch.float32)
                s_act = self.student(s_obs)
                self.buffer.add(s_obs, t_act)
                self._total_samples += int(s_obs.shape[0])
                use_teacher = torch.rand((s_obs.shape[0], 1), generator=self._rng).to(self.device) < beta
                env_act = torch.where(use_teacher, t_act, s_act).to(device=s_raw.device)
            self._obs = self.env.step(env_act)[0]
        self.student.set_obs_stats(*self.buffer.obs_stats())
        self.student.train()
        for _ in range(self.cfg.epochs_per_iter):
            for obs_b, act_b in self.buffer.sample_batches(self.cfg.batch_size, generator=self._rng):
                self.optimizer.zero_grad(set_to_none=True)
                F.mse_loss(self.student(obs_b), act_b).backward()
                self.optimizer.step()
        return DaggerIterationStats(iteration, beta, self.buffer.size, *self._eval_buffer())

    def train(self) -> DaggerReport:
        """Run all configured DAgger iterations and return the distillation report."""
        self._obs = self.env.reset()
        history = tuple(self.step_iteration(i) for i in range(self.cfg.iterations))
        self.student.eval()
        return DaggerReport(history=history, total_samples=self._total_samples)


def run_dagger(
    env: DaggerRolloutEnv, teacher_fn: Callable[[torch.Tensor], torch.Tensor], student: StudentMLP,
    cfg: DaggerConfig, *, student_obs_key: str = "policy", teacher_obs_key: str | None = None,
    student_obs_dim: int | None = None,
) -> DaggerReport:  # fmt: skip
    """Run teacher-student DAgger distillation to completion and return a :class:`DaggerReport`."""
    return DaggerTrainer(
        env, teacher_fn, student, cfg, student_obs_key=student_obs_key, teacher_obs_key=teacher_obs_key,
        student_obs_dim=student_obs_dim,
    ).train()  # fmt: skip


def export_student_policy(
    student: StudentMLP, out_dir: str | Path, *, export_onnx: bool = True, opset_version: int = 18
) -> tuple[Path, Path | None]:
    """Export ``student`` on CPU in evaluation mode to TorchScript and optional ONNX."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cpu_student = copy.deepcopy(student).to("cpu").eval()
    jit_path = out_path / "policy.pt"
    torch.jit.script(cpu_student).save(str(jit_path))
    if not export_onnx:
        return (jit_path, None)
    if _pos_int(opset_version, "opset_version") < 17:
        raise ValueError(f"opset_version must be >= 17, got {opset_version!r}")
    if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxscript") is None:
        raise ImportError("ONNX export requires 'onnx' and 'onnxscript'; install both or pass export_onnx=False")
    onnx_path = out_path / "policy.onnx"
    with torch.no_grad():
        torch.onnx.export(
            cpu_student, (torch.zeros((2, cpu_student.obs_dim), dtype=torch.float32),), str(onnx_path),
            input_names=["obs"], output_names=["actions"], opset_version=opset_version,
            dynamo=True, external_data=False, dynamic_shapes={"obs": {0: torch.export.Dim("batch", min=1)}},
        )  # fmt: skip
    return (jit_path, onnx_path)


__all__ = [
    "DaggerConfig", "DaggerIterationStats", "DaggerReport", "DaggerRolloutEnv", "DaggerTrainer",
    "ReplayBuffer", "StudentMLP", "beta_for_iteration", "export_student_policy", "run_dagger",
]  # fmt: skip
