"""Forest canopy avoidance task on the standalone Newton backend."""

from __future__ import annotations

import importlib.util

from .contact_oracle import ContactOracle, sample_forest_layout

__all__ = ["ContactOracle", "sample_forest_layout"]

if importlib.util.find_spec("isaaclab") is not None:
    from .config import quad  # noqa: F401  registers Nexus-Quad-Forest-Direct-v0
    from .forest_env import ForestAvoidanceEnv, ForestAvoidanceEnvCfg, ForestSceneCfg

    __all__ += ["ForestAvoidanceEnv", "ForestAvoidanceEnvCfg", "ForestSceneCfg"]
