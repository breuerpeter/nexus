"""Pytest plugin that records run-ending exceptions into recordings owned by the failing test."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import pytest

from nexus_uav._src.core.outcome import active_owner, log_active_runs_for, outcome_scope

if TYPE_CHECKING:
    from collections.abc import Generator

_fixture_deps: weakref.WeakKeyDictionary[object, weakref.WeakSet[object]] = weakref.WeakKeyDictionary()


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


def _item_owners(item: pytest.Item) -> set[object]:
    """Return ``item`` plus every fixture definition active for or transitively used by ``item``."""
    owners: set[object] = {item}
    req = getattr(item, "_request", None)
    if req is not None:
        owners.update(getattr(req, "_fixture_defs", {}).values())
        for defs in getattr(req, "_arg2fixturedefs", {}).values():
            if defs:
                owners.add(defs[-1])
    frontier = list(owners)
    while frontier:
        fd = frontier.pop()
        deps = _fixture_deps.get(fd)
        if deps is None:
            continue
        for dep in list(deps):
            if dep not in owners:
                owners.add(dep)
                frontier.append(dep)
    return owners


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef, request: pytest.FixtureRequest
) -> Generator[None, object, object]:
    """Record fixture dependencies and tag any ``Sim`` opened during fixture setup."""
    top_req = getattr(getattr(request, "_pyfuncitem", None), "_request", None)
    active_defs = getattr(top_req, "_fixture_defs", {}) if top_req is not None else {}
    before = set(active_defs.values())
    with active_owner(fixturedef):
        try:
            return (yield)
        finally:
            deps: weakref.WeakSet[object] = weakref.WeakSet()
            for arg in getattr(fixturedef, "argnames", ()):
                if (dep := active_defs.get(arg)) is not None and dep is not fixturedef:
                    deps.add(dep)
            for dep in set(active_defs.values()) - before:
                if dep is not fixturedef:
                    deps.add(dep)
            if deps:
                _fixture_deps[fixturedef] = deps
            else:
                _fixture_deps.pop(fixturedef, None)


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, object, object]:
    """Log an exception ending fixture setup after an earlier fixture for ``item`` opened a ``Sim``."""
    with outcome_scope(
        owner=item,
        owners_fn=lambda: _item_owners(item),
        suppress=lambda exc: _is_expected_xfail(item, exc),
    ):
        try:
            return (yield)
        except BaseException as exc:
            log_active_runs_for(_item_owners(item), exc)
            raise


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """Log an exception ending ``item`` into recordings owned by ``item`` or its fixtures, then re-raise."""
    with outcome_scope(
        owner=item,
        owners_fn=lambda: _item_owners(item),
        suppress=lambda exc: _is_expected_xfail(item, exc),
    ):
        try:
            return (yield)
        except BaseException as exc:
            log_active_runs_for(_item_owners(item), exc)
            raise
