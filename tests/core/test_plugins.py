"""Contract tests for the single typed ``NexusPlugin`` manifest and ``nexus.plugins`` discovery."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

import nexus_uav as nx
import nexus_uav.sdk as sdk
from nexus_uav._src.config.catalog import catalog_sources, load_catalog
from nexus_uav._src.core.plugins import (
    BUNDLED_PLUGIN,
    NexusPlugin,
    clear_plugin_cache,
    discover_plugins,
    merged_registry_entries,
    merged_sinks,
    resolve_auth_callable,
)
from nexus_uav._src.core.registry import Registry, register
from nexus_uav._src.core.sink import list_sinks, register_sink, resolve_sink
from nexus_uav._src.peers import pins


class _SampleComponent:
    """Stand-in component class for registry and plugin tests."""


class _SamplePeer:
    """Stand-in peer class for registry and plugin tests."""

    name = "sample_peer"


class _SampleSink:
    """Stand-in recording sink class for plugin tests."""


def _write_raw_dist(
    site: Path,
    dist_name: str,
    entry_points_text: str,
    package_name: str | None = None,
    files: dict[str, str] | None = None,
) -> Path:
    """Install a synthetic distribution with custom ``entry_points.txt`` under *site*."""
    pkg_dir = site / (package_name or dist_name)
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text("")
    for rel, content in (files or {}).items():
        target = pkg_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    info = site / f"{dist_name.replace('-', '_')}-0.1.dist-info"
    info.mkdir(exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: 0.1\n")
    (info / "entry_points.txt").write_text(entry_points_text)
    importlib.invalidate_caches()
    clear_plugin_cache()
    return pkg_dir


def test_nexus_plugin_validation_immutability_and_auth_normalization():
    """``NexusPlugin`` validates every field, freezes its mappings, and normalizes auth providers."""
    plugin = NexusPlugin(
        name="acme",
        catalog="nexus.catalog.yaml",
        pins={"px4_sitl": "example/px4@" + "a" * 40},
        components={"AcmeSensorAPI": _SampleComponent},
        peers={"AcmePeerAPI": "json:JSONDecoder"},
        sinks={"acme_sink": _SampleSink},
        presets={"fast": {"runtime": {"device": "cpu"}}},
        auth=lambda: {"aws_access_key_id": "k"},
    )
    assert isinstance(plugin.pins, MappingProxyType)
    assert isinstance(plugin.components, MappingProxyType)
    assert isinstance(plugin.peers, MappingProxyType)
    assert isinstance(plugin.sinks, MappingProxyType)
    assert isinstance(plugin.presets, MappingProxyType)
    assert isinstance(plugin.auth, MappingProxyType)
    assert set(plugin.auth) == {"s3"}
    s3_fn = resolve_auth_callable(plugin.auth, "S3")
    assert s3_fn is not None and s3_fn() == {"aws_access_key_id": "k"}
    assert resolve_auth_callable(plugin.auth, "github") is None
    assert nx.NexusPlugin is NexusPlugin
    assert sdk.NexusPlugin is NexusPlugin

    # Scheme mapping with lazy string auth resolves on invocation.
    lazy_plugin = NexusPlugin(name="lazy_acme", auth={"github": "json:JSONDecoder"})
    assert "github" in lazy_plugin.auth

    with pytest.raises(ValueError, match="plugin name"):
        NexusPlugin(name="  ")
    with pytest.raises(ValueError, match="plugin name"):
        NexusPlugin(name="line1\nline2")
    with pytest.raises(TypeError, match="catalog"):
        NexusPlugin(name="bad_cat", catalog=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="module:Symbol"):
        NexusPlugin(name="bad_comp", components={"BadAPI": "not_a_colon_path"})
    with pytest.raises(TypeError, match="class or 'module:Class'"):
        NexusPlugin(name="bad_peer", peers={"BadPeerAPI": 42})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="both components and peers"):
        NexusPlugin(name="overlap", components={"DupAPI": _SampleComponent}, peers={"DupAPI": _SamplePeer})
    with pytest.raises(TypeError, match="callable or 'module:function'"):
        NexusPlugin(name="bad_auth", auth=123)  # type: ignore[arg-type]


def test_discover_plugins_supports_factory_and_rejects_invalid_or_duplicate_entries(tmp_path, monkeypatch):
    """``nexus.plugins`` accepts a zero-arg factory and rejects non-``NexusPlugin`` or duplicate names."""
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))
    try:
        _write_raw_dist(
            site,
            "factory-pkg",
            "[nexus.plugins]\nfactory = factory_pkg.plugin:build_plugin\n",
            package_name="factory_pkg",
            files={
                "plugin.py": (
                    "from nexus_uav import NexusPlugin\n"
                    "def build_plugin():\n"
                    '    return NexusPlugin(name="factory_plugin", components={"FactoryAPI": "json:JSONDecoder"})\n'
                )
            },
        )
        found = discover_plugins()
        assert [p.plugin.name for p in found] == ["factory_plugin"]
        assert "FactoryAPI" in merged_registry_entries()

        # Duplicate plugin name across two installed distributions raises ValueError.
        _write_raw_dist(
            site,
            "dup-pkg",
            "[nexus.plugins]\ndup = dup_pkg.plugin:PLUGIN\n",
            package_name="dup_pkg",
            files={"plugin.py": ('from nexus_uav import NexusPlugin\nPLUGIN = NexusPlugin(name="factory_plugin")\n')},
        )
        with pytest.raises(ValueError, match=r"duplicate plugin name 'factory_plugin'"):
            discover_plugins()

        # Replace duplicate with an invalid non-NexusPlugin entry point -> TypeError.
        (site / "dup_pkg" / "plugin.py").write_text("PLUGIN = {'not': 'a plugin'}\n")
        monkeypatch.delitem(sys.modules, "dup_pkg.plugin", raising=False)
        clear_plugin_cache()
        with pytest.raises(TypeError, match="expected NexusPlugin"):
            discover_plugins()
    finally:
        for mod in [m for m in list(sys.modules) if m.startswith(("factory_pkg", "dup_pkg"))]:
            monkeypatch.delitem(sys.modules, mod, raising=False)
        clear_plugin_cache()


def test_uniform_precedence_and_plugin_collisions_for_components_peers_and_sinks(
    tmp_path, monkeypatch, install_package
):
    """Code namespaces follow ``bundled < plugin < runtime register < explicit Registry`` and fail on collisions."""
    reg_mod = sys.modules["nexus_uav._src.core.registry"]
    sink_mod = sys.modules["nexus_uav._src.core.sink"]
    monkeypatch.setattr(reg_mod, "_CUSTOM_ENTRIES", {})
    monkeypatch.setattr(sink_mod, "_CUSTOM_SINKS", {})

    # Plugin overrides a bundled component and bundled sink cleanly.
    install_package(
        "acme_override",
        {
            "impl.py": ("class CustomImu:\n    pass\n\nclass CustomSink:\n    pass\n"),
        },
        catalog=None,
        components={"NexusImuAPI": "acme_override.impl:CustomImu"},
        sinks={"rerun": "acme_override.impl:CustomSink"},
    )
    assert Registry().resolve("NexusImuAPI").__name__ == "CustomImu"
    assert resolve_sink("rerun").__name__ == "CustomSink"

    # Runtime register() / register_sink() overrides the installed plugin.
    register("NexusImuAPI", _SampleComponent)
    register_sink("rerun", _SampleSink)
    assert Registry().resolve("NexusImuAPI") is _SampleComponent
    assert resolve_sink("rerun") is _SampleSink

    # Explicit Registry(...) overrides runtime register().
    class _ExplicitImu:
        pass

    assert Registry({"NexusImuAPI": _ExplicitImu}).resolve("NexusImuAPI") is _ExplicitImu

    # Second plugin colliding on components fails loudly.
    install_package(
        "bravo_comp",
        catalog=None,
        components={"NexusImuAPI": "json:JSONDecoder"},
    )
    with pytest.raises(ValueError, match=r"NexusImuAPI.*acme_override.*bravo_comp"):
        merged_registry_entries()

    # Cross-namespace collision between a component and a peer across two plugins also fails loudly.
    install_package(
        "charlie_peer",
        catalog=None,
        peers={"SharedKeyAPI": "json:JSONDecoder"},
    )
    install_package(
        "delta_comp",
        catalog=None,
        components={"SharedKeyAPI": "json:JSONEncoder"},
    )
    # Remove bravo_comp collision by testing fresh site below; check sinks collision here too.
    install_package(
        "echo_sink",
        catalog=None,
        sinks={"rerun": "json:JSONDecoder"},
    )
    with pytest.raises(ValueError, match=r"recording sink 'rerun'.*acme_override.*echo_sink"):
        merged_sinks()


def test_cross_namespace_component_peer_and_peer_peer_collisions_fail_loudly(install_package):
    """Two plugins colliding on peers or across components and peers fail loudly."""
    install_package("alpha_peers", catalog=None, peers={"AcmePeerAPI": "json:JSONDecoder"})
    install_package("beta_peers", catalog=None, peers={"AcmePeerAPI": "json:JSONEncoder"})
    with pytest.raises(ValueError, match=r"AcmePeerAPI.*alpha_peers.*beta_peers"):
        merged_registry_entries()


def test_component_vs_peer_collision_between_plugins_fails_loudly(install_package):
    """One plugin registering a key as a component and another as a peer fails loudly."""
    install_package("alpha_comp", catalog=None, components={"CrossAPI": "json:JSONDecoder"})
    install_package("beta_peer", catalog=None, peers={"CrossAPI": "json:JSONEncoder"})
    with pytest.raises(ValueError, match=r"CrossAPI.*alpha_comp.*beta_peer"):
        merged_registry_entries()


def test_legacy_entry_point_groups_and_pin_files_are_completely_ignored(tmp_path, monkeypatch):
    """Removed legacy entry-point groups, credential hooks, and pin files have no compatibility shims,
    and discovery ignores them.
    """
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    try:
        _write_raw_dist(
            site,
            "legacy-pkg",
            (
                "[nexus.catalog]\n"
                "legacy = legacy_pkg\n\n"
                "[nexus.registry]\n"
                "LegacyAPI = legacy_pkg:LegacyComp\n\n"
                "[nexus.sinks]\n"
                "legacy_sink = legacy_pkg:LegacySink\n"
            ),
            package_name="legacy_pkg",
            files={
                "__init__.py": (
                    "class LegacyComp:\n    pass\n"
                    "class LegacySink:\n    pass\n"
                    "def s3_credentials():\n    raise AssertionError('legacy s3_credentials must not run')\n"
                ),
                "nexus.catalog.yaml": (
                    'vehicles:\n  legacy_quad:\n    usd: { url: "file:///legacy.usda", sha256: "0" }\n'
                ),
                "nexus.px4_sitl.ref": "legacy/px4@" + "9" * 40 + "\n",
            },
        )
        # Also drop a legacy project pin file beside an empty project catalog.
        (work / "nexus.catalog.yaml").write_text("vehicles: {}\nscenes: {}\n")
        (work / "nexus.px4_sitl.ref").write_text("legacy/px4@" + "8" * 40 + "\n")

        assert discover_plugins() == ()
        catalog = load_catalog()
        assert "legacy_quad" not in catalog.vehicles
        assert "LegacyAPI" not in Registry()
        assert "legacy_sink" not in list_sinks()
        px4_pin = pins.resolve("px4_sitl", catalog_sources())
        assert px4_pin is not None and not px4_pin.ref.startswith("legacy/")
        assert "NexusImuAPI" in BUNDLED_PLUGIN.components
    finally:
        for mod in [m for m in list(sys.modules) if m.startswith("legacy_pkg")]:
            monkeypatch.delitem(sys.modules, mod, raising=False)
        clear_plugin_cache()


def test_plugin_discovery_and_merged_tables_cache_without_rescanning_entry_points(monkeypatch):
    """Repeated ``discover_plugins``, ``merged_registry_entries``, and ``merged_sinks`` avoid rescanning entry points."""
    import nexus_uav._src.core.plugins as plugins_mod

    clear_plugin_cache()
    calls = 0
    real_entry_points = plugins_mod.entry_points

    def _counting_entry_points(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_entry_points(*args, **kwargs)

    monkeypatch.setattr(plugins_mod, "entry_points", _counting_entry_points)
    try:
        discover_plugins()
        reg1 = merged_registry_entries()
        reg2 = merged_registry_entries()
        sinks1 = merged_sinks()
        sinks2 = merged_sinks()
        assert calls == 1
        assert reg1 is reg2
        assert sinks1 is sinks2

        clear_plugin_cache()
        discover_plugins()
        assert calls == 2
    finally:
        clear_plugin_cache()


def test_plugin_peer_alias_collision_between_peer_name_and_schema_fails_loudly(install_package):
    """Two installed plugins registering aliases for the same canonical peer (name and schema) fail loudly."""
    install_package("alpha_px4", catalog=None, peers={"px4_sitl": "json:JSONDecoder"})
    install_package("beta_px4", catalog=None, peers={"NexusPx4SitlAPI": "json:JSONEncoder"})
    with pytest.raises(ValueError, match=r"peer 'px4_sitl'.*alpha_px4.*beta_px4"):
        merged_registry_entries()


def test_plugin_peer_alias_collision_across_components_and_peers_fails_loudly(install_package):
    """Conflicting canonical peer ownership across ``components`` and ``peers`` fails with ``PluginError``."""
    from nexus_uav._src.core.errors import PluginError
    from nexus_uav._src.core.plugins import check_plugin_peer_aliases

    install_package("alpha_comp_px4", catalog=None, components={"NexusPx4SitlAPI": "json:JSONDecoder"})
    install_package("beta_peer_px4", catalog=None, peers={"px4_sitl": "json:JSONEncoder"})
    with pytest.raises(PluginError, match=r"peer 'px4_sitl'.*alpha_comp_px4.*beta_peer_px4"):
        merged_registry_entries()
    with pytest.raises(PluginError, match=r"peer 'px4_sitl'.*alpha_comp_px4.*beta_peer_px4"):
        check_plugin_peer_aliases({"NexusPx4SitlAPI": ("px4_sitl", "NexusPx4SitlAPI")})


def test_discover_plugins_wraps_manifest_validation_errors_in_plugin_error(monkeypatch):
    """Manifest ``ValueError`` and ``TypeError`` during entry-point load or factory call wrap in ``PluginError``."""
    from nexus_uav._src.core import plugins as plugins_mod
    from nexus_uav._src.core.errors import PluginError, PluginTypeError

    class _BadEP:
        def __init__(self, name: str, dist: str, fn) -> None:
            self.name = name
            self.value = f"{dist}:PLUGIN"
            self.module = dist
            self.dist = type("_Dist", (), {"name": dist})()
            self._fn = fn

        def load(self):
            return self._fn()

    clear_plugin_cache()
    try:
        # ValueError during entry.load() (module-level NexusPlugin construction with malformed import path).
        monkeypatch.setattr(
            plugins_mod,
            "entry_points",
            lambda *, group: [
                _BadEP(
                    "bad_mod_ep",
                    "bad-mod-pkg",
                    lambda: NexusPlugin(name="bad_mod", components={"BadAPI": "not-an-import-path"}),
                )
            ],
        )
        with pytest.raises(PluginError, match=r"bad_mod_ep.*bad-mod-pkg.*not-an-import-path"):
            discover_plugins()

        # ValueError inside factory callable obj().
        clear_plugin_cache()
        monkeypatch.setattr(
            plugins_mod,
            "entry_points",
            lambda *, group: [
                _BadEP(
                    "bad_factory_ep",
                    "bad-factory-pkg",
                    lambda: lambda: NexusPlugin(name="bad_factory", components={"BadAPI": "missing-colon"}),
                )
            ],
        )
        with pytest.raises(PluginError, match=r"bad_factory_ep.*bad-factory-pkg.*missing-colon"):
            discover_plugins()

        # TypeError inside factory callable obj().
        clear_plugin_cache()
        monkeypatch.setattr(
            plugins_mod,
            "entry_points",
            lambda *, group: [
                _BadEP(
                    "bad_type_factory_ep",
                    "bad-type-pkg",
                    lambda: lambda: NexusPlugin(unknown_field=1),  # type: ignore[call-arg]
                )
            ],
        )
        with pytest.raises(PluginTypeError, match=r"bad_type_factory_ep.*bad-type-pkg"):
            discover_plugins()
    finally:
        clear_plugin_cache()
