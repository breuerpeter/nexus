"""Content-addressed asset fetching + hash verification.

Assets are immutable blobs keyed by sha256 in the URL. The resolver fetches them on demand to a local
cache and verifies the hash; offline and idempotent after the first run.
"""

from __future__ import annotations

from .resolver import (
    StageLayer,
    default_cache,
    fetch,
    local_usd_dependencies,
    resolve,
    sha256_file,
    stack_layers,
    stage_hash,
)

__all__ = [
    "StageLayer",
    "default_cache",
    "fetch",
    "local_usd_dependencies",
    "resolve",
    "sha256_file",
    "stack_layers",
    "stage_hash",
]
