"""nexus_rl tasks: importing this package registers every task with gymnasium when Isaac Lab exists."""

from __future__ import annotations

import importlib.util

if importlib.util.find_spec("isaaclab") is not None:
    from .direct import goto  # noqa: F401  registers the Direct-workflow task variants
