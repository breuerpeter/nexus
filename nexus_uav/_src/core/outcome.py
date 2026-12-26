"""Record the exception that ended a simulation run into its recording."""

from __future__ import annotations

import contextlib
import sys
import threading
import weakref
from collections.abc import Callable, Generator
from dataclasses import dataclass

from .errors import RunError
from .logging import logger

OUTCOME_ENTITY = "sim/logs/outcome"


@dataclass(frozen=True)
class _ActiveRun:
    sim_ref: weakref.ReferenceType[object]
    orch_ref: weakref.ReferenceType[object]
    owner_ref: weakref.ReferenceType[object] | None


_lock = threading.Lock()
_active_runs: list[_ActiveRun] = []
_logged_by_run: weakref.WeakKeyDictionary[object, list[BaseException]] = weakref.WeakKeyDictionary()
_owner_stack: list[object] = []
_suppress_stack: list[Callable[[BaseException], bool]] = []


def _prune_locked() -> None:
    _active_runs[:] = [r for r in _active_runs if r.sim_ref() is not None and r.orch_ref() is not None]


@contextlib.contextmanager
def active_owner(owner: object) -> Generator[None]:
    """Tag any ``Sim`` entered within this block as owned by ``owner``."""
    with _lock:
        _owner_stack.append(owner)
    try:
        yield
    finally:
        with _lock:
            for idx in range(len(_owner_stack) - 1, -1, -1):
                if _owner_stack[idx] is owner:
                    del _owner_stack[idx]
                    break


@contextlib.contextmanager
def outcome_scope(
    *,
    owner: object,
    suppress: Callable[[BaseException], bool] | None = None,
) -> Generator[None]:
    """Scope active-run ownership and optional outcome suppression for a pytest test phase."""
    with _lock:
        _owner_stack.append(owner)
        if suppress is not None:
            _suppress_stack.append(suppress)
    try:
        yield
    finally:
        with _lock:
            for idx in range(len(_owner_stack) - 1, -1, -1):
                if _owner_stack[idx] is owner:
                    del _owner_stack[idx]
                    break
            if suppress is not None:
                for idx in range(len(_suppress_stack) - 1, -1, -1):
                    if _suppress_stack[idx] is suppress:
                        del _suppress_stack[idx]
                        break


def register_active_sim(sim: object, orch: object) -> None:
    """Register an open recorded ``Sim`` and its loop under the current owner, if any."""
    with _lock:
        _prune_locked()
        owner = _owner_stack[-1] if _owner_stack else None
        owner_ref = weakref.ref(owner) if owner is not None else None
        _active_runs.append(_ActiveRun(weakref.ref(sim), weakref.ref(orch), owner_ref))


def unregister_active_sim(sim: object, orch: object | None = None) -> None:
    """Unregister ``sim`` and release its per-run deduplication entries."""
    with _lock:
        _active_runs[:] = [
            r for r in _active_runs if (s := r.sim_ref()) is not None and s is not sim and r.orch_ref() is not None
        ]
        if orch is not None:
            _logged_by_run.pop(orch, None)


def has_active_sim() -> bool:
    """Return whether at least one recorded ``Sim`` context is open."""
    with _lock:
        _prune_locked()
        return bool(_active_runs)


def _is_suppressed(exc: BaseException) -> bool:
    with _lock:
        predicates = tuple(_suppress_stack)
    for pred in reversed(predicates):
        try:
            if pred(exc):
                return True
        except Exception:
            continue
    return False


def _pytest_outcome_kind(exc: BaseException) -> str | None:
    outcomes = sys.modules.get("_pytest.outcomes")
    if outcomes is None:
        return None
    if isinstance(exc, (outcomes.Skipped, outcomes.XFailed, outcomes.Exit)):
        return "skip"
    return "fail" if isinstance(exc, outcomes.Failed) else None


def _exception_message(exc: BaseException) -> str:
    for fn in (str, repr):
        try:
            return fn(exc).strip()
        except Exception:
            continue
    return ""


def format_run_exception(exc: BaseException) -> str | None:
    """Format a run-ending exception for the log view, or return ``None`` to ignore it."""
    kind = _pytest_outcome_kind(exc)
    if kind == "skip":
        return None
    if kind == "fail":
        msg = _exception_message(exc)
        return f"Failed: {msg}" if msg else "Failed"
    if not isinstance(exc, Exception):
        return None
    msg = _exception_message(exc)
    if isinstance(exc, RunError):
        return f"No verdict: {msg}" if msg else f"No verdict: {type(exc).__name__}"
    if isinstance(exc, AssertionError):
        return f"Failed: {msg}" if msg else f"Failed: {type(exc).__name__}"
    name = type(exc).__name__
    return f"Error: {name}: {msg}" if msg else f"Error: {name}"


def _claim_for_run(run: object | None, exc: BaseException) -> bool:
    if run is None:
        return True
    with _lock:
        try:
            seen = _logged_by_run.get(run)
            if seen is None:
                seen = []
                _logged_by_run[run] = seen
        except TypeError:
            return True
        if any(item is exc for item in seen):
            return False
        seen.append(exc)
        return True


def _sim_time_of(orch: object) -> float | None:
    try:
        clock = getattr(orch, "clock", None)
        return float(clock.now().sim_time) if clock is not None else None
    except Exception:
        return None


def log_run_exception(
    exc: BaseException,
    *,
    run: object | None = None,
    sink: object | None = None,
    sim_time: float | None = None,
) -> bool:
    """Log ``exc`` once into ``sink`` at ``sim_time``, returning whether it emitted a row."""
    if sink is None or _is_suppressed(exc):
        return False
    formatted = format_run_exception(exc)
    if formatted is None or not _claim_for_run(run, exc):
        return False
    try:
        if getattr(sink, "closed", False) and callable(append := getattr(sink, "append_text_log", None)):
            logger.error("%s", formatted, extra={"console_only": True})
            append(OUTCOME_ENTITY, formatted, level="ERROR", sim_time=sim_time)
            return True
        if sim_time is not None and callable(set_time := getattr(sink, "set_time", None)):
            set_time(float(sim_time))
        logger.error("%s", formatted)
        return True
    except Exception:
        return False


def log_active_runs_for(owners: set[object], exc: BaseException) -> bool:
    """Log ``exc`` to every active recorded run owned by a member of ``owners``."""
    if not owners or _is_suppressed(exc) or format_run_exception(exc) is None:
        return False
    with _lock:
        _prune_locked()
        targets: list[object] = []
        for entry in _active_runs:
            owner = entry.owner_ref() if entry.owner_ref is not None else None
            orch = entry.orch_ref()
            if owner is not None and owner in owners and orch is not None:
                targets.append(orch)
    logged = False
    for orch in targets:
        sink = getattr(orch, "sink", None)
        if sink is not None and log_run_exception(exc, run=orch, sink=sink, sim_time=_sim_time_of(orch)):
            logged = True
    return logged
