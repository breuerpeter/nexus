"""The registry: the class each name a run resolves maps to, a value the builder takes.

A name is a physical schema name, a controller or peer name, or the name a class requires a peer by.
The install answers every name a registry doesn't map itself: bundled framework entries overlaid by every
installed :class:`~nexus_uav.NexusPlugin` in the ``nexus.plugins`` entry-point group, which
:func:`register` adds to for a class defined in a script. A test hands the run a registry of its own,
with its stand-ins and its fakes as rows, so no test changes the install's table.
"""

from __future__ import annotations

import threading

from .plugins import Target, load_import_target, merged_registry_entries, plugin_registry_keys

_CUSTOM_LOCK = threading.Lock()
_CUSTOM_ENTRIES: dict[str, Target] = {}


class Registry:
    """The classes a run resolves its names to: this registry's own rows, then the install's.

    Args:
        entries: The rows of this registry: each name to a class or an import path, ``module:Class``. A row here
            answers before the install does, so a test maps a schema to a stand-in and the install answers
            the rest. ``Registry()`` is the install alone.
    """

    def __init__(self, entries: dict[str, type | str] | None = None):
        self._entries: dict[str, Target] = dict(entries or {})

    def add(self, name: str, target: type | str) -> None:
        """Map ``name`` to ``target``, a class or an import path, ``module:Class``, replacing any row it had."""
        self._entries[name] = target

    def __contains__(self, name: str) -> bool:
        """Whether this registry's row or the install's maps ``name``, with no import of the class it maps to."""
        if name in self._entries:
            return True
        with _CUSTOM_LOCK:
            if name in _CUSTOM_ENTRIES:
                return True
        return name in merged_registry_entries()

    def source_tier(self, name: str) -> int:
        """Return the resolution tier owning ``name``: ``3`` local registry, ``2`` process ``register()``,
        ``1`` installed plugin, ``0`` bundled default, or ``-1`` if unregistered.
        """
        if name in self._entries:
            return 3
        with _CUSTOM_LOCK:
            if name in _CUSTOM_ENTRIES:
                return 2
        merged = merged_registry_entries()
        if name not in merged:
            return -1
        return 1 if name in plugin_registry_keys() else 0

    def resolved_class(self, name: str) -> type | None:
        """Return the class mapped to ``name`` if already in memory (not a lazy ``module:Class`` path), else ``None``."""
        target = self._entries.get(name)
        if target is None:
            with _CUSTOM_LOCK:
                target = _CUSTOM_ENTRIES.get(name)
        if target is None:
            target = merged_registry_entries().get(name)
        return target if isinstance(target, type) else None

    def resolve(self, name: str) -> type | None:
        """The class ``name`` maps to: this registry's row, else the install's, or ``None`` when neither claims it.

        An import path imports its module here, not before, so a class with heavy imports costs nothing
        until a run declares its schema.
        """
        target = self._entries.get(name)
        if target is None:
            with _CUSTOM_LOCK:
                target = _CUSTOM_ENTRIES.get(name)
        if target is None:
            target = merged_registry_entries().get(name)
        if target is None:
            return None
        return load_import_target(target) if isinstance(target, str) else target


def register(name: str, target: type | str) -> None:
    """Map ``name`` to ``target``, a class or an import path, ``module:Class``, in the process table, for a
    class a script defines rather than installs.

    Every registry that maps ``name`` itself keeps its own row.
    """
    with _CUSTOM_LOCK:
        _CUSTOM_ENTRIES[name] = target
