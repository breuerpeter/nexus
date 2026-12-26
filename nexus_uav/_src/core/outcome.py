"""Record the exception that ended a simulation run before its recording closes."""

from __future__ import annotations

import sys
import threading
import weakref

from .errors import RunError
from .logging import logger

_LOGGED_ATTR = "_nexus_outcome_logged"
_lock = threading.Lock()
_active_sims: weakref.WeakSet[object] = weakref.WeakSet()
_logged_fallback: weakref.WeakSet[BaseException] = weakref.WeakSet()


def register_active_sim(sim: object) -> None:
    """Mark ``sim`` as open so the pytest plugin knows a test holds an active run."""
    with _lock:
        _active_sims.add(sim)


def unregister_active_sim(sim: object) -> None:
    """Remove ``sim`` from the set of open runs when it stops or exits."""
    with _lock:
        _active_sims.discard(sim)


def has_active_sim() -> bool:
    """Return whether at least one ``Sim`` context is open."""
    with _lock:
        return bool(_active_sims)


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


def _claim_exception(exc: BaseException) -> bool:
    with _lock:
        if getattr(exc, _LOGGED_ATTR, False) or exc in _logged_fallback:
            return False
        try:
            setattr(exc, _LOGGED_ATTR, True)
        except (AttributeError, TypeError):
            try:
                _logged_fallback.add(exc)
            except TypeError:
                pass
        return True


def log_run_exception(exc: BaseException) -> bool:
    """Log ``exc`` through the framework logger at error level once, returning whether it logged."""
    formatted = format_run_exception(exc)
    if formatted is None or not _claim_exception(exc):
        return False
    logger.error("%s", formatted)
    return True
