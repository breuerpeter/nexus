"""Pytest plugin that records run-ending exceptions while a fixture's ``Sim`` is still open."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from nexus_uav._src.core.outcome import has_active_sim, log_run_exception

if TYPE_CHECKING:
    from collections.abc import Generator


def _is_expected_xfail(item: pytest.Item, exc: BaseException) -> bool:
    """Return whether ``exc`` matches an active expected-failure marker on ``item``."""
    if getattr(item.config.option, "runxfail", False):
        return False
    try:
        from _pytest.skipping import evaluate_xfail_marks, xfailed_key
    except ImportError:
        return False
    xfailed = item.stash.get(xfailed_key, None) or evaluate_xfail_marks(item)
    if not xfailed:
        return False
    raises = xfailed.raises
    if raises is None:
        return True
    if isinstance(raises, type | tuple):
        return isinstance(exc, raises)
    matches = getattr(raises, "matches", None)
    return bool(matches(exc)) if callable(matches) else False


def _record_if_active(item: pytest.Item, exc: BaseException) -> None:
    if has_active_sim() and not _is_expected_xfail(item, exc):
        log_run_exception(exc)


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, object, object]:
    """Log an exception ending fixture setup after an earlier fixture opened a ``Sim``."""
    try:
        return (yield)
    except BaseException as exc:
        _record_if_active(item, exc)
        raise


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """Log an exception ending a test while a fixture holds an open ``Sim``, then re-raise."""
    try:
        return (yield)
    except BaseException as exc:
        _record_if_active(item, exc)
        raise
