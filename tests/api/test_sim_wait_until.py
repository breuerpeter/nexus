"""``Sim.wait_until`` names the condition it waited for and defaults its timeout to ``Sim.wait_timeout``."""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace

import numpy as np
import pytest

from nexus_uav._src.api.sim import Sim
from tests.conftest import sim_from_loop


class _SteppingLoop:
    """Minimal step-driven loop stand-in advancing ``clock`` by ``dt`` per tick."""

    def __init__(self, *, dt: float = 0.1, max_steps: int | None = None) -> None:
        self._dt = dt
        self._max_steps = max_steps
        self.steps = 0
        self.recorder = None
        self.guidances: list[object] = []
        self.clock = SimpleNamespace(now=lambda: SimpleNamespace(sim_time=round(self.steps * self._dt, 9)))

    def step(self) -> bool:
        if self._max_steps is not None and self.steps >= self._max_steps:
            return False
        self.steps += 1
        return True

    def stop(self) -> None:
        pass

    def close(self, *, suppress_sink_errors: bool = False) -> None:
        del suppress_sink_errors


class _Pilot:
    def at_target(self) -> bool:
        return False


class _CallableObject:
    def __call__(self) -> bool:
        return False


def _hover_settled() -> bool:
    return False


def _run_wait(predicate, *, sim_timeout: float = 0.5, max_steps: int | None = None, args=(), kwargs=None) -> str:
    loop = _SteppingLoop(dt=0.1, max_steps=max_steps)
    with sim_from_loop(loop) as sim, pytest.raises(TimeoutError) as exc_info:
        sim.wait_until(predicate, sim_timeout, *args, **(kwargs or {}))
    return str(exc_info.value)


def test_explicit_what_names_condition_in_timeout_and_early_end_messages() -> None:
    """Explicit ``what`` labels both timeout and early run end messages, overriding predicate names."""
    pilot = _Pilot()
    assert _run_wait(lambda: False, kwargs={"what": "vehicle reached hover"}) == (
        '"vehicle reached hover" not met within 0.5 s of sim time'
    )
    assert _run_wait(lambda: False, max_steps=2, kwargs={"what": "vehicle reached hover"}) == (
        'the run ended before "vehicle reached hover" was met'
    )
    assert (
        _run_wait(pilot.at_target, args=("  speed < 0.2 m/s  ",))
        == '"speed < 0.2 m/s" not met within 0.5 s of sim time'
    )


def test_named_methods_and_functions_label_themselves_when_what_is_omitted() -> None:
    """Bound methods, top-level functions, and nested callables name themselves in both failures."""
    pilot = _Pilot()

    def inner_ready() -> bool:
        return False

    class _LocalProbe:
        def ready(self) -> bool:
            return False

    for predicate, expected in (
        (pilot.at_target, "_Pilot.at_target"),
        (_hover_settled, "_hover_settled"),
        (inner_ready, "inner_ready"),
        (_LocalProbe().ready, "_LocalProbe.ready"),
    ):
        assert _run_wait(predicate) == f"{expected} not met within 0.5 s of sim time"
        assert _run_wait(predicate, max_steps=2) == f"the run ended before {expected} was met"


def test_lambdas_and_unnamed_callables_keep_default_condition_wording() -> None:
    """Lambdas, ``functools.partial``, and callable instances without ``__qualname__`` keep default wording."""
    for predicate in (lambda: False, functools.partial(_hover_settled), _CallableObject()):
        assert _run_wait(predicate) == "condition not met within 0.5s sim-time"
        assert _run_wait(predicate, max_steps=2) == "the run ended before the condition was met"


@pytest.mark.parametrize("blank", ["", "   "])
def test_empty_or_whitespace_what_falls_back_cleanly(blank: str) -> None:
    """Empty or whitespace-only ``what`` behaves as omitted rather than quoting an empty label."""
    pilot = _Pilot()
    assert _run_wait(lambda: False, kwargs={"what": blank}) == "condition not met within 0.5s sim-time"
    assert _run_wait(lambda: False, max_steps=2, kwargs={"what": blank}) == "the run ended before the condition was met"
    assert _run_wait(pilot.at_target, kwargs={"what": blank}) == "_Pilot.at_target not met within 0.5 s of sim time"


def test_wait_until_returns_when_predicate_becomes_true_with_what() -> None:
    """Passing ``what`` doesn't change the success path when the predicate becomes true."""
    loop = _SteppingLoop(dt=0.1)
    with sim_from_loop(loop) as sim:
        sim.wait_until(lambda: loop.steps >= 2, sim_timeout=0.5, what="two ticks elapsed")
    assert loop.steps == 2


def test_sim_wait_timeout_default_custom_and_validation() -> None:
    """``Sim.wait_timeout`` defaults to 30 s, honors explicit values, and rejects invalid budgets."""
    default_sim = Sim("astro_max_base", scene="empty")
    assert default_sim.wait_timeout == 30.0
    assert sim_from_loop(_SteppingLoop()).wait_timeout == 30.0

    custom_sim = Sim("astro_max_base", scene="empty", wait_timeout=12)
    assert (type(custom_sim.wait_timeout), custom_sim.wait_timeout) == (float, 12.0)

    from_args_sim = Sim.from_args(SimpleNamespace(vehicle="astro_max_base", scene="empty"), wait_timeout=15.5)
    assert from_args_sim.wait_timeout == 15.5

    for bad in (0, 0.0, -1.0, math.nan, math.inf, -math.inf, True, False, np.bool_(True), None, "5.0", 10**400):
        with pytest.raises(ValueError, match="wait_timeout"):
            Sim("astro_max_base", scene="empty", wait_timeout=bad)
        with pytest.raises(ValueError, match="wait_timeout"):
            sim_from_loop(_SteppingLoop(), wait_timeout=bad)


def test_wait_until_uses_run_wait_timeout_when_omitted_and_allows_override() -> None:
    """Omitting ``sim_timeout`` uses ``sim.wait_timeout``; an explicit ``sim_timeout`` overrides it."""
    loop = _SteppingLoop(dt=0.25)
    with sim_from_loop(loop, wait_timeout=1.0) as sim:
        with pytest.raises(TimeoutError) as default_err:
            sim.wait_until(lambda: False)
        assert str(default_err.value) == "condition not met within 1.0s sim-time"
        assert loop.steps == 4

        with pytest.raises(TimeoutError) as what_err:
            sim.wait_until(lambda: False, what="vehicle reached hover")
        assert str(what_err.value) == '"vehicle reached hover" not met within 1.0 s of sim time'
        assert loop.steps == 8

        with pytest.raises(TimeoutError) as override_err:
            sim.wait_until(lambda: False, sim_timeout=0.5)
        assert str(override_err.value) == "condition not met within 0.5s sim-time"
        assert loop.steps == 10

        sim.wait_until(lambda: loop.steps >= 12)
        assert loop.steps == 12


def test_wait_until_rejects_invalid_explicit_sim_timeout_before_stepping() -> None:
    """Invalid explicit ``sim_timeout`` values fail fast with ``ValueError`` before stepping the run."""
    loop = _SteppingLoop(dt=0.1)
    with sim_from_loop(loop, wait_timeout=0.5) as sim:
        for bad in (0, 0.0, -0.5, math.nan, math.inf, -math.inf, True, False, np.bool_(True), "0.5", 10**400):
            with pytest.raises(ValueError, match="sim_timeout"):
                sim.wait_until(lambda: True, sim_timeout=bad)
    assert loop.steps == 0
