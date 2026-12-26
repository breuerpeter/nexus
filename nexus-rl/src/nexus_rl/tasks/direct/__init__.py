"""Direct-workflow Reinforcement Learning (RL) tasks."""

from __future__ import annotations

import importlib.util

if importlib.util.find_spec("isaaclab") is not None:
    from . import (
        forest,  # noqa: F401  registers Forest avoidance task variants
        goto,  # noqa: F401  registers GoTo task variants
    )
