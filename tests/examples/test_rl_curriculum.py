"""CPU unit tests for RL curriculum progression and ContactOracle masking without Isaac Lab."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
RL_SRC = str(Path(__file__).resolve().parents[2] / "nexus-rl/src")
if RL_SRC not in sys.path:
    sys.path.insert(0, RL_SRC)

from nexus_rl.curriculum import CurriculumCfg, CurriculumManager  # noqa: E402
from nexus_rl.tasks.direct.forest import ContactOracle  # noqa: E402


def test_curriculum_cfg_rejects_invalid_bounds_and_inactive_is_identity() -> None:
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


def test_curriculum_manager_promotes_resets_ema_and_weights_by_episodes() -> None:
    """CurriculumManager resets its Exponential Moving Average (EMA) on level change and weights by episodes."""
    cfg = CurriculumCfg(
        enabled=True, initial_level=0.0, max_level=1.0, step_size=0.25, promote_threshold=0.8,
        demote_threshold=0.3, ema_alpha=0.2, min_episodes=10,
        target_distance_scale_range=(0.4, 1.0), disturbance_scale_range=(0.0, 1.0), obstacle_density_range=(0.2, 1.0),
    )  # fmt: skip
    mgr = CurriculumManager(cfg)
    assert mgr.level == pytest.approx(0.0) and mgr.active_count(10) == 2
    assert mgr.target_distance_scale == pytest.approx(0.4) and mgr.disturbance_scale == pytest.approx(0.0)
    assert mgr.update(1.0, 0) is False and mgr.update(float("nan"), 20) is False
    assert mgr.update(0.9, 5) is False and mgr.level == pytest.approx(0.0)
    assert mgr.update(0.9, 5) is True and mgr.level == pytest.approx(0.25)
    # Level change resets EMA so a later low-success batch can't inherit the prior level's high EMA.
    assert mgr.success_ema is None
    assert mgr.target_distance_scale == pytest.approx(0.55) and mgr.disturbance_scale == pytest.approx(0.25)
    assert mgr.active_count(10) == 4
    assert mgr.update(0.2, 10) is True and mgr.level == pytest.approx(0.0) and mgr.success_ema is None
    # Per-episode weighting moves the EMA farther for an 8-episode batch than for a 1-episode batch.
    m1, m8 = CurriculumManager(cfg), CurriculumManager(cfg)
    m1.update(0.0, 1)
    m8.update(0.0, 1)
    m1.update(1.0, 1)
    m8.update(1.0, 8)
    assert m8.success_ema == pytest.approx(1.0 - 0.8**8, abs=1e-6)
    assert m1.success_ema == pytest.approx(0.2, abs=1e-6) and m8.success_ema > m1.success_ema
    # Repeated promotions clamp cleanly at max_level=1.0, and zero density activates 0 obstacles.
    for _ in range(5):
        mgr.update(1.0, 10)
    assert mgr.level == pytest.approx(1.0) and mgr.active_count(10) == 10
    assert CurriculumManager(CurriculumCfg(enabled=True, obstacle_density_range=(0.0, 1.0))).active_count(10) == 0
    # Default step_size=0.1 avoids intermediate and boundary float drift in level and active_count.
    snap = CurriculumManager(
        CurriculumCfg(enabled=True, step_size=0.1, min_episodes=1, obstacle_density_range=(0.0, 1.0))
    )
    for k in range(1, 4):
        assert snap.update(1.0, 1) is True
        assert snap.level == pytest.approx(0.1 * k, abs=1e-12) and snap.active_count(10) == k
    assert snap.update(6 / 20, 20) is True  # exact float64 6/20 == 0.3 hits inclusive demote_threshold
    assert snap.level == pytest.approx(0.2, abs=1e-12) and snap.active_count(10) == 2
    for _ in range(2):
        assert snap.update(0.0, 1) is True
    assert snap.level == 0.0 and snap.generation == 6 and snap.active_count(10) == 0
    for k in range(1, 11):
        assert snap.update(1.0, 1) is True
        assert snap.active_count(10) == k
    assert snap.level == 1.0 and snap.generation == 16
    assert snap.update(1.0, 1) is False and snap.generation == 16 and snap.success_ema == pytest.approx(1.0)
    # Smoothed EMA rounding boundary: ema_alpha=0.7 yields (1 - 0.7) * 1.0 == 0.30000000000000004, which still demotes at 0.3.
    bnd = CurriculumManager(
        CurriculumCfg(
            enabled=True, min_episodes=2, step_size=0.5, ema_alpha=0.7, promote_threshold=0.7, demote_threshold=0.3
        )
    )
    assert bnd.update(1.0, 1) is False and bnd.update(1.0, 1) is True and bnd.level == pytest.approx(0.5)
    assert bnd.update(1.0, 1) is False and bnd.update(0.0, 1) is True and bnd.level == 0.0
    assert bnd.update(0.0, 1) is False and bnd.update(1.0, 1) is True and bnd.level == pytest.approx(0.5)
    # Inclusive zero demote_threshold still demotes on a zero-success cohort.
    zero_dem = CurriculumManager(
        CurriculumCfg(enabled=True, min_episodes=1, step_size=0.5, promote_threshold=0.8, demote_threshold=0.0)
    )
    assert zero_dem.update(1.0, 1) is True and zero_dem.level == pytest.approx(0.5)
    assert zero_dem.update(0.0, 1) is True and zero_dem.level == 0.0
    # Mutating the input cfg after construction doesn't affect CurriculumManager, and mgr.cfg rejects mutation.
    src_cfg = CurriculumCfg(enabled=True, min_episodes=1, step_size=0.3)
    imm = CurriculumManager(src_cfg)
    src_cfg.step_size = 0.1
    src_cfg.enabled = False
    src_cfg.target_distance_scale_range = (1.0, 1.0)
    assert imm.enabled is True and imm.cfg.step_size == pytest.approx(0.3)
    assert imm.update(1.0, 1) is True and imm.level == pytest.approx(0.3)
    assert imm.update(1.0, 1) is True and imm.level == pytest.approx(0.6)
    with pytest.raises(AttributeError):
        imm.cfg.step_size = 0.1  # type: ignore[misc]


def test_contact_oracle_active_mask_excludes_inactive_trunks_and_pads_nearest() -> None:
    """ContactOracle ignores masked trunks in clearance, swept checks, and nearest-obstacle padding."""
    t = torch.tensor
    oracle = ContactOracle(
        t([[[2.0, 0.0], [4.0, 0.0], [6.0, 0.0]]]), t([[0.25, 0.25, 0.25]]), t([[4.0, 4.0, 4.0]]), 0.35, 0.15
    )
    oracle.set_active_mask(t([[False, True, False]]))
    pos = t([[2.0, 0.0, 1.5]])
    # Trunk 0 sits right at pos, yet masking it leaves clearance at trunk 1 (distance 2.0 - 0.6 = 1.4).
    assert float(oracle.signed_clearance(pos)[0]) == pytest.approx(1.4, abs=1e-5)
    assert not bool(oracle.swept_collision(t([[1.0, 0.0, 1.5]]), t([[3.0, 0.0, 1.5]]))[0])
    near = oracle.nearest_obstacles(pos, k=3, pad_distance=100.0)
    assert near[0, 0].tolist() == pytest.approx([2.0, 0.0, 1.4], abs=1e-5)
    assert near[0, 1].tolist() == pytest.approx([0.0, 0.0, 100.0], abs=1e-5)
    assert near[0, 2].tolist() == pytest.approx([0.0, 0.0, 100.0], abs=1e-5)
    with pytest.raises(ValueError, match="active_mask"):
        oracle.set_active_mask(t([[True, False]]))
