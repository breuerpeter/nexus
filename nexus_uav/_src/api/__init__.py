"""The program-driving API: ``Sim``, the one public entry to a run.

This is the first slice: a ``Sim`` handle that owns/runs/observes the sim from
Python, with ground truth read off the ``Recorder`` in ``_src/recording``: every history, the plant's
bodies and joints among them, reads as records of ``t`` then the signal's quantities.

Lazy re-exports, per Python Enhancement Proposal (PEP) 562 and mirroring the top-level package: importing
this package, or a light submodule such as ``.args``, must not pull the physics stack: the command-line
tool imports ``api.args`` to parse its arguments before the run builds.
"""

from typing import TYPE_CHECKING

_LAZY = {
    "RolloutResult": "nexus_uav._src.api.rollout",
    "RolloutState": "nexus_uav._src.api.rollout",
    "Sim": "nexus_uav._src.api.sim",
    "rollout_open_loop": "nexus_uav._src.api.rollout",
    "sim_argparser": "nexus_uav._src.api.args",
    "save_run_artifacts": "nexus_uav._src.api.args",
}

__all__ = ["RolloutResult", "RolloutState", "Sim", "rollout_open_loop", "save_run_artifacts", "sim_argparser"]

# Static mirror of _LAZY for griffe/mkdocstrings; see the top-level nexus_uav/__init__.py. Parsed,
# never executed at runtime, because TYPE_CHECKING is False, so the import-light PEP 562 behavior stays.
if TYPE_CHECKING:
    from nexus_uav._src.api.args import save_run_artifacts, sim_argparser
    from nexus_uav._src.api.rollout import RolloutResult, RolloutState, rollout_open_loop
    from nexus_uav._src.api.sim import Sim


def __getattr__(name: str):
    try:
        module = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    return getattr(importlib.import_module(module), name)
