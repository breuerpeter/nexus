"""The framework launch interface.

A static, declarative ``LaunchConfig``, what the sim *is*, resolved by name against a
checked-in, content-addressed ``Catalog`` into a ``TestedConfig`` receipt, what the run
actually simulated. Dynamics such as faults and actors are control-API verbs, not config.
"""

from .catalog import (
    Catalog,
    CatalogError,
    CatalogFileNotFoundError,
    CatalogSource,
    CatalogValueError,
    LayerSpec,
    NoMatchError,
    PinSpec,
    PresetController,
    PresetOutput,
    PresetPeer,
    PresetRuntime,
    PresetSpec,
    Scene,
    VehicleVariant,
    load_catalog,
)
from .models import (
    AssetRef,
    LaunchConfig,
    LayerRef,
    Output,
    Runtime,
)
from .receipt import ResolvedLaunch, TestedConfig, installed_packages
from .resolve import resolve

__all__ = [
    "AssetRef",
    "Catalog",
    "CatalogError",
    "CatalogFileNotFoundError",
    "CatalogSource",
    "CatalogValueError",
    "LaunchConfig",
    "LayerRef",
    "LayerSpec",
    "NoMatchError",
    "Output",
    "PinSpec",
    "PresetController",
    "PresetOutput",
    "PresetPeer",
    "PresetRuntime",
    "PresetSpec",
    "ResolvedLaunch",
    "Runtime",
    "Scene",
    "TestedConfig",
    "VehicleVariant",
    "installed_packages",
    "load_catalog",
    "resolve",
]
