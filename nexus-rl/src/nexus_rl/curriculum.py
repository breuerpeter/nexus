"""Success-driven curriculum progression for multirotor Reinforcement Learning (RL) tasks.

Imports only the Python standard library so Central Processing Unit (CPU) unit tests run without Isaac Lab.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _check_float(name: str, value: float, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:  # fmt: skip
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if lo is not None and (val <= lo if strict_lo else val < lo):
        raise ValueError(f"{name} must be {'>' if strict_lo else '>='} {lo}, got {value!r}")
    if hi is not None and val > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value!r}")
    return val


def _check_pair(name: str, bounds: tuple[float, float], *, lo: float = 0.0, hi: float | None = None, strict_lo: bool = False) -> None:  # fmt: skip
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(f"{name} must be a (low, high) pair, got {bounds!r}")
    a = _check_float(f"{name}[0]", bounds[0], lo=lo, hi=hi, strict_lo=strict_lo)
    b = _check_float(f"{name}[1]", bounds[1], lo=lo, hi=hi, strict_lo=strict_lo)
    if a > b:
        raise ValueError(f"{name} must satisfy low <= high, got {bounds!r}")


_LEVEL_TOL = 1.0e-9


def _lerp(bounds: tuple[float, float], level: float) -> float:
    return float(bounds[0]) + (float(bounds[1]) - float(bounds[0])) * level


@dataclass(frozen=True)
class _FrozenCurriculumCfg:
    """Immutable runtime snapshot of :class:`CurriculumCfg` captured at :class:`CurriculumManager` construction."""

    enabled: bool
    initial_level: float
    max_level: float
    step_size: float
    promote_threshold: float
    demote_threshold: float
    ema_alpha: float
    min_episodes: int
    target_distance_scale_range: tuple[float, float]
    disturbance_scale_range: tuple[float, float]
    obstacle_density_range: tuple[float, float]


@dataclass
class CurriculumCfg:
    """Configuration for success-driven difficulty scaling across episodes."""

    enabled: bool = False
    initial_level: float = 0.0
    max_level: float = 1.0
    step_size: float = 0.1
    promote_threshold: float = 0.8
    demote_threshold: float = 0.3
    ema_alpha: float = 0.2
    min_episodes: int = 16
    target_distance_scale_range: tuple[float, float] = (0.4, 1.0)
    disturbance_scale_range: tuple[float, float] = (0.0, 1.0)
    obstacle_density_range: tuple[float, float] = (0.3, 1.0)

    def __post_init__(self) -> None:
        self.check()

    def check(self) -> None:
        """Check all curriculum bounds, thresholds, and smoothing parameters."""
        init = _check_float("initial_level", self.initial_level, lo=0.0, hi=1.0)
        max_lvl = _check_float("max_level", self.max_level, lo=0.0, hi=1.0)
        if init > max_lvl:
            raise ValueError(f"initial_level ({init}) must be <= max_level ({max_lvl})")
        _check_float("step_size", self.step_size, lo=0.0, hi=1.0, strict_lo=True)
        promote = _check_float("promote_threshold", self.promote_threshold, lo=0.0, hi=1.0, strict_lo=True)
        demote = _check_float("demote_threshold", self.demote_threshold, lo=0.0, hi=1.0)
        if demote >= promote:
            raise ValueError(f"demote_threshold ({demote}) must be < promote_threshold ({promote})")
        _check_float("ema_alpha", self.ema_alpha, lo=0.0, hi=1.0, strict_lo=True)
        if isinstance(self.min_episodes, bool) or not isinstance(self.min_episodes, int) or self.min_episodes < 1:
            raise ValueError(f"min_episodes must be an integer >= 1, got {self.min_episodes!r}")
        _check_pair("target_distance_scale_range", self.target_distance_scale_range, lo=0.0, strict_lo=True)
        _check_pair("disturbance_scale_range", self.disturbance_scale_range, lo=0.0)
        _check_pair("obstacle_density_range", self.obstacle_density_range, lo=0.0, hi=1.0)

    def freeze(self) -> _FrozenCurriculumCfg:
        """Check bounds and return an immutable snapshot for runtime use."""
        self.check()
        return _FrozenCurriculumCfg(
            enabled=bool(self.enabled),
            initial_level=float(self.initial_level),
            max_level=float(self.max_level),
            step_size=float(self.step_size),
            promote_threshold=float(self.promote_threshold),
            demote_threshold=float(self.demote_threshold),
            ema_alpha=float(self.ema_alpha),
            min_episodes=int(self.min_episodes),
            target_distance_scale_range=(
                float(self.target_distance_scale_range[0]),
                float(self.target_distance_scale_range[1]),
            ),
            disturbance_scale_range=(float(self.disturbance_scale_range[0]), float(self.disturbance_scale_range[1])),
            obstacle_density_range=(float(self.obstacle_density_range[0]), float(self.obstacle_density_range[1])),
        )


class CurriculumManager:
    """Track an Exponential Moving Average (EMA) of episode success and adjust difficulty level."""

    def __init__(self, cfg: CurriculumCfg) -> None:
        self._cfg = cfg.freeze()
        self._base_level = self._cfg.initial_level if self._cfg.enabled else 1.0
        self._steps_from_base = 0
        self._level = self._base_level
        self._generation = 0
        self._success_ema: float | None = None
        self._episodes_at_level = 0

    @property
    def cfg(self) -> _FrozenCurriculumCfg:
        return self._cfg

    @property
    def enabled(self) -> bool:
        return self._cfg.enabled

    @property
    def level(self) -> float:
        return self._level

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def success_ema(self) -> float | None:
        return self._success_ema

    def target_distance_scale_at(self, level: float) -> float:
        """Return target-distance scale for an arbitrary difficulty ``level``."""
        return _lerp(self.cfg.target_distance_scale_range, float(level)) if self.cfg.enabled else 1.0

    def active_count_at(self, total: int, level: float) -> int:
        """Return active obstacle count out of ``total`` at an arbitrary difficulty ``level``."""
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise ValueError(f"total must be a non-negative integer, got {total!r}")
        if not self.cfg.enabled or total == 0:
            return total
        density = _lerp(self.cfg.obstacle_density_range, float(level))
        return 0 if density <= _LEVEL_TOL else max(1, min(total, math.ceil(density * total - _LEVEL_TOL)))

    @property
    def target_distance_scale(self) -> float:
        return self.target_distance_scale_at(self._level)

    @property
    def disturbance_scale(self) -> float:
        return _lerp(self.cfg.disturbance_scale_range, self._level) if self.cfg.enabled else 1.0

    @property
    def obstacle_density(self) -> float:
        return _lerp(self.cfg.obstacle_density_range, self._level) if self.cfg.enabled else 1.0

    def active_count(self, total: int) -> int:
        """Return the number of active obstacles out of ``total`` at the current difficulty level."""
        return self.active_count_at(total, self._level)

    def update(self, success_rate: float, num_episodes: int) -> bool:
        """Record a completed batch from the current level and return whether the difficulty level changed."""
        if not self.cfg.enabled or num_episodes <= 0 or isinstance(success_rate, bool) or not math.isfinite(success_rate):  # fmt: skip
            return False
        rate = min(1.0, max(0.0, float(success_rate)))
        if self._success_ema is None:
            self._success_ema = rate
        else:
            weight = 1.0 - (1.0 - float(self.cfg.ema_alpha)) ** int(num_episodes)
            self._success_ema = (1.0 - weight) * self._success_ema + weight * rate
        self._episodes_at_level += int(num_episodes)
        if self._episodes_at_level < self.cfg.min_episodes:
            return False
        prev = self._level
        next_level, next_base, next_steps = prev, self._base_level, self._steps_from_base
        lo, hi, step = float(self.cfg.initial_level), float(self.cfg.max_level), float(self.cfg.step_size)
        thr_tol = min(_LEVEL_TOL, 0.25 * (self.cfg.promote_threshold - self.cfg.demote_threshold))
        if self._success_ema >= self.cfg.promote_threshold - thr_tol and prev < hi - _LEVEL_TOL:
            cand = self._base_level + (self._steps_from_base + 1) * step
            if cand >= hi - _LEVEL_TOL:
                next_level, next_base, next_steps = hi, hi, 0
            else:
                next_level, next_steps = round(cand, 12), self._steps_from_base + 1
        elif self._success_ema <= self.cfg.demote_threshold + thr_tol and prev > lo + _LEVEL_TOL:
            cand = self._base_level + (self._steps_from_base - 1) * step
            if cand <= lo + _LEVEL_TOL:
                next_level, next_base, next_steps = lo, lo, 0
            else:
                next_level, next_steps = round(cand, 12), self._steps_from_base - 1
        if abs(next_level - prev) > _LEVEL_TOL:
            self._level, self._base_level, self._steps_from_base = next_level, next_base, next_steps
            self._generation += 1
            self._episodes_at_level, self._success_ema = 0, None
            return True
        return False

    def metrics(self) -> dict[str, float]:
        """Return scalar curriculum telemetry suitable for ``extras['log']``."""
        out = {
            "Curriculum/level": self._level,
            "Curriculum/target_distance_scale": self.target_distance_scale,
            "Curriculum/disturbance_scale": self.disturbance_scale,
            "Curriculum/obstacle_density": self.obstacle_density,
        }
        if self._success_ema is not None:
            out["Curriculum/success_ema"] = self._success_ema
        return out


__all__ = ["CurriculumCfg", "CurriculumManager"]
