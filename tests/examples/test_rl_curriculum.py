"""CPU unit tests for RL curriculum progression without Isaac Lab."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

RL_SRC = str(Path(__file__).resolve().parents[2] / "nexus-rl/src")
if RL_SRC not in sys.path:
    sys.path.insert(0, RL_SRC)

from nexus_rl.curriculum import CurriculumCfg, CurriculumManager  # noqa: E402


def test_curriculum_cfg_rejects_invalid_bounds_and_disabled_is_identity() -> None:
    """CurriculumCfg checks every field and an inactive CurriculumManager returns unity scales."""
    if importlib.util.find_spec("isaaclab") is None:
        assert "isaaclab" not in sys.modules
    for kw in (
        {"initial_level": -0.1}, {"initial_level": 0.8, "max_level": 0.5}, {"step_size": 0.0},
        {"promote_threshold": 0.0}, {"demote_threshold": 0.8, "promote_threshold": 0.8},
        {"ema_alpha": 0.0}, {"min_episodes": 0}, {"min_episodes": True},
        {"target_distance_scale_range": (0.0, 1.0)}, {"disturbance_scale_range": (0.5, 0.2)},
        {"obstacle_density_range": (0.2, 1.2)},
    ):  # fmt: skip
        with pytest.raises(ValueError):
            CurriculumCfg(**kw)

    off = CurriculumManager(CurriculumCfg(enabled=False))
    assert (off.level, off.target_distance_scale, off.disturbance_scale, off.obstacle_density) == (1.0, 1.0, 1.0, 1.0)
    assert off.active_count(10) == 10 and off.active_count(0) == 0 and off.update(1.0, 100) is False
    assert off.success_ema is None and "Curriculum/success_ema" not in off.metrics()
    with pytest.raises(ValueError, match="non-negative integer"):
        off.active_count(-1)


def test_curriculum_manager_promotes_clamps_and_demotes_with_ema() -> None:
    """CurriculumManager gates level updates by min_episodes using an Exponential Moving Average (EMA)."""
    cfg = CurriculumCfg(
        enabled=True, initial_level=0.0, max_level=1.0, step_size=0.25, promote_threshold=0.8,
        demote_threshold=0.3, ema_alpha=0.5, min_episodes=10,
        target_distance_scale_range=(0.4, 1.0), disturbance_scale_range=(0.0, 1.0), obstacle_density_range=(0.2, 1.0),
    )  # fmt: skip
    mgr = CurriculumManager(cfg)
    assert mgr.level == pytest.approx(0.0) and mgr.active_count(10) == 2
    assert mgr.target_distance_scale == pytest.approx(0.4) and mgr.disturbance_scale == pytest.approx(0.0)
    # Ignore non-positive episode counts or NaN success rates cleanly.
    assert mgr.update(1.0, 0) is False and mgr.update(float("nan"), 20) is False
    # Below min_episodes updates the EMA without promoting.
    assert mgr.update(0.9, 5) is False and mgr.level == pytest.approx(0.0)
    # Reaching min_episodes promotes once by step_size and resets episode counter.
    assert mgr.update(0.9, 5) is True and mgr.level == pytest.approx(0.25)
    assert mgr.target_distance_scale == pytest.approx(0.55) and mgr.disturbance_scale == pytest.approx(0.25)
    assert mgr.active_count(10) == 4
    # Repeated promotions clamp cleanly at max_level=1.0.
    for _ in range(4):
        mgr.update(1.0, 10)
    assert mgr.level == pytest.approx(1.0) and mgr.active_count(10) == 10
    # Sustained failure drags EMA below demote_threshold and steps difficulty down.
    for _ in range(4):
        mgr.update(0.0, 10)
    assert mgr.level < 1.0 and "Curriculum/success_ema" in mgr.metrics()
    # Zero obstacle density returns 0 active obstacles.
    zero_obs = CurriculumManager(CurriculumCfg(enabled=True, obstacle_density_range=(0.0, 1.0)))
    assert zero_obs.active_count(10) == 0
