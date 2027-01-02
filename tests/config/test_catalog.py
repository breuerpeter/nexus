"""The vehicle and scene catalog a run flies: the one the wheel ships, and a project's beside it."""

import hashlib
import logging
from pathlib import Path

import pytest

import nexus_uav
from nexus_uav import LaunchConfig
from nexus_uav._src.config import Catalog, CatalogError, load_catalog, resolve

# A scene's file, which a test that resolves with no fetch never reads.
EMPTY = {"url": "file:///empty.usdz", "sha256": "0"}

PROJECT = """\
vehicles:
  project_vehicle:
    usd: { url: "file:///project_vehicle.usda", sha256: "0" }
"""


def test_a_run_inside_a_project_flies_the_nearest_catalog_beside_the_bundled_one(tmp_path, monkeypatch):
    """A run started inside a project flies the vehicles of the nearest `nexus.catalog.yaml` in its
    working directory or a directory over it, beside the bundled ones.

    Given a project directory whose `nexus.catalog.yaml` lists a vehicle at a local Universal Scene
    Description (USD) path, and a subdirectory of it as the working directory, when a run resolves
    that vehicle and `astro_max_base`, then both resolve, the first from the project's file.
    """
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    (project / "nexus.catalog.yaml").write_text(PROJECT)
    monkeypatch.chdir(project / "scripts")

    own = resolve(LaunchConfig(vehicle="project_vehicle", scene="empty"), fetch=False)
    bundled = resolve(LaunchConfig(vehicle="astro_max_base", scene="empty"), fetch=False)

    assert (own.tested_config.vehicle_usd.url, bundled.tested_config.vehicle) == (
        "file:///project_vehicle.usda",
        "astro_max_base",
    )


def _veh(name):
    return {"usd": {"url": f"file:///{name}", "sha256": "0"}}


def _catalog_of(*names, **kw):
    return Catalog.from_dict({"vehicles": {n: _veh(n) for n in names}, "scenes": {"empty": {"usd": EMPTY}}, **kw})


def test_a_vehicle_resolves_by_its_key():
    catalog = _catalog_of("base", "fpv_lr1")
    assert catalog.vehicles["fpv_lr1"].usd.url == "file:///fpv_lr1"


SIBLING = """\
vehicles:
  sibling_vehicle:
    usd: { url: "file:///sibling.usdz", sha256: "0" }
"""


def test_a_catalog_beside_the_run_extends_the_one_in_the_wheel(tmp_path, monkeypatch):
    """A catalog beside the run extends the one in the wheel: `nexus.catalog.yaml` in the working
    directory or a parent adds its entries to the catalog a run flies, and where no parent holds one
    the run flies only the catalog the wheel ships.
    """
    project = tmp_path / "sibling"
    (project / "scripts").mkdir(parents=True)
    (project / "nexus.catalog.yaml").write_text(SIBLING)

    monkeypatch.chdir(project / "scripts")  # started below the file, which the walk up still finds
    beside = list(load_catalog().vehicles)
    monkeypatch.chdir(tmp_path)  # no parent of this one holds a catalog
    shipped = list(load_catalog().vehicles)

    assert ("sibling_vehicle" in beside, "sibling_vehicle" in shipped) == (True, False)


def test_an_entry_addresses_its_own_blob():
    """An entry addresses its own blob: a full URL fetches from where it says, and `{name, sha256}`
    resolves against its own catalog's base.
    """
    catalog = Catalog.from_dict(
        {
            "assets": {"base": "https://assets.example/catalog"},
            "vehicles": {
                "derived": {"usd": {"name": "astro", "sha256": "abc"}},
                "direct": {"usd": {"url": "s3://example-bucket/elsewhere/x.usdz", "sha256": "def"}},
            },
            "scenes": {"empty": {"usd": EMPTY}},
        }
    )
    assert (catalog.vehicles["derived"].usd.url, catalog.vehicles["direct"].usd.url) == (
        "https://assets.example/catalog/assets/usd/vehicles/astro-abc.usdz",
        "s3://example-bucket/elsewhere/x.usdz",
    )


def test_the_shipped_catalog_resolves_all_bundled_assets():
    """The shipped catalog resolves all Pure Plant vehicles, scenes, and layers under CloudFront."""
    catalog = load_catalog()
    cf_base = "https://d2msnygk1eldx3.cloudfront.net/public/assets/usd"
    vehicles = [v.usd.url for v in catalog.vehicles.values() if v.usd]
    scenes = [s.usd.url for s in catalog.scenes.values()]
    layers = [layer.url for v in catalog.vehicles.values() for layer in v.layers]
    astro = catalog.vehicles["astro_max_base"].usd
    assert all(u.startswith(cf_base) for u in vehicles + scenes + layers)
    assert astro.url == f"{cf_base}/vehicles/astro_max_base-{astro.sha256}.usdz"


def test_the_shipped_catalog_names_three_vehicles():
    """The shipped catalog names three vehicles, `quad`, `astro_max_base` and `astro_max_fpv`: the payload
    variants leave the tree, and a project that wants one brings it in its own catalog.
    """
    assert list(nexus_uav.Catalog.from_yaml().vehicles) == ["quad", "astro_max_base", "astro_max_fpv"]


def test_the_shipped_catalog_lists_a_hosted_scene_with_static_geometry():
    """The shipped catalog lists a photoreal scene with static geometry, hosted under the content delivery network's
    `public/` prefix: `powerline`, served from the scenes folder under its own name.
    """
    url = nexus_uav.Catalog.from_yaml().scenes["powerline"].usd.url
    assert url.startswith("https://d2msnygk1eldx3.cloudfront.net/public/assets/usd/scenes/powerline-")


HOSTED = "https://d2msnygk1eldx3.cloudfront.net/public/assets/usd/vehicles"


HOSTED_LAYERS = "https://d2msnygk1eldx3.cloudfront.net/public/assets/usd/layers"

BUNDLED_ASTRO_SHA = "5b02095101c68559147d72ce1d5301c0d480bdf1fbc00193d6bd6003092fe5e8"


def test_astro_max_fpv_is_astro_max_base_plus_the_camera_layer():
    """`astro_max_fpv` is `astro_max_base` plus the camera layer: both Astro Max entries share one base airframe,
    pinned by hash, and the fpv entry stacks one hosted layer over it.
    """
    catalog = nexus_uav.Catalog.from_yaml()
    usd, layers = catalog.stack("astro_max_fpv")
    assert (usd.url, [layer.url for layer in layers]) == (
        f"{HOSTED}/astro_max_base-{BUNDLED_ASTRO_SHA}.usdz",
        [f"{HOSTED_LAYERS}/fpv_camera-5cc47d56dea67f04fc3018fd8c73cc367798ec55849257603dec186eac3a6180.usdz"],
    )


BUNDLED_ASTRO = f"{HOSTED}/astro_max_base-{BUNDLED_ASTRO_SHA}.usdz"
BUNDLED_EMPTY_SHA = "6048870409ba031040676d24e56e152ae6c205807e4c1880e8b84b67e98b5947"
REPIN_SHA = "1111111111111111111111111111111111111111111111111111111111111111"

HOSTED_PROJECT = """\
assets:
  base: s3://example-bucket/catalog
vehicles:
  project_vehicle:
    usd: { name: project_vehicle, sha256: abc }
"""

REPIN = f"""\
scenes:
  empty:
    usd: {{ url: "file:///empty.usdz", sha256: "{REPIN_SHA}" }}
"""


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_project_catalog_that_lists_only_its_own_entries_also_flies_the_bundled_ones(tmp_path, monkeypatch, caplog):
    """A project catalog that lists only its own entries also flies the bundled vehicles and scenes:
    a `nexus.catalog.yaml` with one vehicle and no scene resolves its vehicle, `astro_max_base` and
    `empty`, and no warning prints.
    """
    (tmp_path / "nexus.catalog.yaml").write_text(HOSTED_PROJECT)
    monkeypatch.chdir(tmp_path)

    with caplog.at_level(logging.WARNING):
        catalog = load_catalog()
        resolved = (
            "project_vehicle" in catalog.vehicles,
            "astro_max_base" in catalog.vehicles,
            "empty" in catalog.scenes,
        )

    assert (resolved, _warnings(caplog)) == ((True, True, True), [])


def test_each_entry_resolves_against_its_own_catalogs_base(tmp_path, monkeypatch):
    """Each entry resolves against its own catalog's base: a project entry under the project's
    `s3://` base, a bundled entry under the public CloudFront prefix.
    """
    (tmp_path / "nexus.catalog.yaml").write_text(HOSTED_PROJECT)
    monkeypatch.chdir(tmp_path)

    catalog = load_catalog()

    assert (catalog.vehicles["project_vehicle"].usd.url, catalog.vehicles["astro_max_base"].usd.url) == (
        "s3://example-bucket/catalog/assets/usd/vehicles/project_vehicle-abc.usdz",
        BUNDLED_ASTRO,
    )


def test_a_name_in_both_catalogs_takes_the_projects_entry_with_a_warning(tmp_path, monkeypatch, caplog):
    """A name in both catalogs: the project's entry wins, with a warning. A project catalog that
    redefines `empty` with another hash resolves `empty` to the project's hash, and one warning names
    `empty` and both hashes.
    """
    (tmp_path / "nexus.catalog.yaml").write_text(REPIN)
    monkeypatch.chdir(tmp_path)

    with caplog.at_level(logging.WARNING):
        sha = load_catalog().scenes["empty"].usd.sha256
    named = [all(s in m for s in ("empty", REPIN_SHA, BUNDLED_EMPTY_SHA)) for m in _warnings(caplog)]

    assert (sha, named) == (REPIN_SHA, [True])


def test_a_catalog_named_by_path_also_extends_the_bundled_one(tmp_path, monkeypatch):
    """A catalog named by path also extends the bundled one: a file with one vehicle, loaded by
    `load_catalog(path)`, resolves the bundled `astro_max_base` too.
    """
    named = tmp_path / "project.yaml"
    named.write_text(HOSTED_PROJECT)
    monkeypatch.chdir(tmp_path)

    assert load_catalog(named).vehicles["astro_max_base"].usd.url == BUNDLED_ASTRO


def test_a_catalog_entry_that_still_carries_px4_fails_to_load(tmp_path):
    """A catalog entry that still carries `px4:` fails to load: the airframe lives in the vehicle's Universal Scene Description (USD) file.

    Given a project catalog whose vehicle entry has `px4: { airframe: astro_max }`, when
    `nexus_uav.Catalog.from_yaml(path)` loads it, then it raises and names the `px4` field.
    """
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        "vehicles:\n"
        "  project_vehicle:\n"
        '    usd: { url: "file:///project_vehicle.usda", sha256: abc }\n'
        "    px4: { airframe: astro_max }\n"
        'scenes:\n  empty:\n    usd: { url: "file:///empty.usdz", sha256: "0" }\n'
    )
    with pytest.raises(ValueError, match=r"vehicles\.project_vehicle\.px4"):
        nexus_uav.Catalog.from_yaml(catalog)


MY_QUAD = """\
vehicles:
  my_quad:
    usd: { url: "file:///my_quad.usda", sha256: abc }
"""


def test_a_catalog_with_a_defaults_block_fails_to_load_and_says_to_name_the_vehicle_and_scene(tmp_path):
    """A project catalog with a `defaults` block fails to load, and the error names the removal and
    says to name the vehicle and scene on the run.

    Given a catalog with `defaults: { vehicle: my_quad }`, when `nexus_uav.Catalog.from_yaml(path)` reads
    it, then it raises an error that names `defaults` as removed and points at `--vehicle` and `--scene`.
    """
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(MY_QUAD + "defaults: { vehicle: my_quad }\n")

    with pytest.raises((CatalogError, ValueError)) as e:
        nexus_uav.Catalog.from_yaml(catalog)

    assert [w in str(e.value) for w in ("defaults", "remov", "--vehicle", "--scene")] == [True] * 4


def test_a_project_catalog_that_lists_only_what_it_adds_loads_on_its_own(tmp_path):
    """A project catalog that lists only what it adds loads on its own.

    Given a file with one vehicle, `scenes: {}` and no `defaults`, when `nexus_uav.Catalog.from_yaml(path)`
    reads it, then it returns a catalog with that one vehicle and no error.
    """
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(MY_QUAD + "scenes: {}\n")

    assert list(nexus_uav.Catalog.from_yaml(catalog).vehicles) == ["my_quad"]


BUNDLED_FPV_LAYER_SHA = "5cc47d56dea67f04fc3018fd8c73cc367798ec55849257603dec186eac3a6180"

KEYED_REPIN = f"""\
vehicles:
  astro_max_base:
    usd: {{ url: "file:///astro_max_base.usdz", sha256: "{REPIN_SHA}" }}
"""

KEYED_PROJECT = """\
vehicles:
  project_vehicle:
    usd: { url: "file:///project_vehicle.usdz", sha256: abc }
"""


def test_a_project_vehicle_keyed_by_a_bundled_name_replaces_the_bundled_entry_with_a_warning(
    tmp_path, monkeypatch, caplog
):
    """A project vehicle keyed by a bundled name replaces the bundled entry and warns with both hashes.

    Given a project catalog with `vehicles: { astro_max_base: { usd: … } }`, when `load_catalog`
    loads it, then `astro_max_base` resolves to the project's USD, `astro_max_fpv` stacks its bundled
    camera layer over that USD, and one warning names both sha256 values.
    """
    (tmp_path / "nexus.catalog.yaml").write_text(KEYED_REPIN)
    monkeypatch.chdir(tmp_path)

    with caplog.at_level(logging.WARNING):
        catalog = load_catalog()
    usd, layers = catalog.stack("astro_max_fpv")
    shas = (catalog.vehicles["astro_max_base"].usd.sha256, usd.sha256, [layer.sha256 for layer in layers])
    named = [all(s in m for s in ("astro_max_base", REPIN_SHA, BUNDLED_ASTRO_SHA)) for m in _warnings(caplog)]

    assert (shas, named) == ((REPIN_SHA, REPIN_SHA, [BUNDLED_FPV_LAYER_SHA]), [True])


def test_a_project_catalog_that_adds_one_vehicle_by_key_still_flies_the_bundled_ones(tmp_path, monkeypatch):
    """A project catalog that adds one vehicle by key still flies the bundled vehicles and scenes.

    Given a project catalog with only `vehicles: { project_vehicle: … }`, when `load_catalog` loads
    it, then `project_vehicle`, `astro_max_base`, `astro_max_fpv` and the scene `empty` all resolve.
    """
    (tmp_path / "nexus.catalog.yaml").write_text(KEYED_PROJECT)
    monkeypatch.chdir(tmp_path)

    catalog = load_catalog()
    resolved = [name in catalog.vehicles for name in ("project_vehicle", "astro_max_base", "astro_max_fpv")]

    assert (resolved, "empty" in catalog.scenes) == ([True, True, True], True)


# A one-line USD layer and its sha256, worked out once by hand: `printf '#usda 1.0\n' | sha256sum`.
_LAYER = b"#usda 1.0\n"
_LAYER_SHA256 = "28f84f705dab5dc6d5baaee8ee94e59b93b71bcd708c048c71066e7a8956e2d1"


def _catalog_naming(tmp_path, sha256):
    """A catalog whose one vehicle, `probe`, names a local file by URL and the given sha256."""
    src = tmp_path / "probe.usda"
    src.write_bytes(_LAYER)
    return nexus_uav.Catalog.from_dict({"vehicles": {"probe": {"usd": {"url": src.as_uri(), "sha256": sha256}}}})


def test_a_project_fetches_a_catalog_vehicles_file_through_the_public_catalog(tmp_path, monkeypatch):
    """A project fetches a catalog vehicle's file through the public `Catalog`.

    Given a catalog whose vehicle names a file by URL and sha256 and an empty asset cache, when a script
    asks the `Catalog` for that vehicle's file, then it gets the local path of the cached file, whose
    hash matches.
    """
    cache = tmp_path / "cache"
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(cache))
    path = _catalog_naming(tmp_path, _LAYER_SHA256).fetch_vehicle("probe")

    cached = isinstance(path, Path) and path.is_relative_to(cache)
    assert (cached, cached and hashlib.sha256(path.read_bytes()).hexdigest()) == (True, _LAYER_SHA256)


def test_a_vehicle_file_whose_hash_differs_from_the_catalogs_fails(tmp_path, monkeypatch):
    """A vehicle file whose hash differs from the catalog's fails.

    Given a catalog vehicle whose file's hash differs from its sha256, when a script asks the `Catalog`
    for it, then it raises and names the hash mismatch.
    """
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    catalog = _catalog_naming(tmp_path, "0" * 64)

    with pytest.raises(ValueError, match="hash mismatch"):
        catalog.fetch_vehicle("probe")


def test_an_unknown_vehicle_name_fails_and_names_the_known_ones():
    """An unknown vehicle name fails and names the known ones.

    Given the bundled catalog, when a script asks the `Catalog` for `no_such_vehicle`, then it raises and
    names `astro_max_base` and `astro_max_fpv`.
    """
    with pytest.raises(Exception, match=r"astro_max_base.*astro_max_fpv"):
        nexus_uav.Catalog.from_yaml().fetch_vehicle("no_such_vehicle")


# A catalog vehicle entry composes a base vehicle and its layers, #331: the load errors.

UNKNOWN_BASE = """\
vehicles:
  probe:
    base: no_such_vehicle
    layers:
      - { url: "file:///payload.usdz", sha256: abc }
"""

USD_AND_BASE = """\
vehicles:
  probe:
    usd: { url: "file:///probe.usdz", sha256: abc }
    base: astro_max_base
    layers:
      - { url: "file:///payload.usdz", sha256: abc }
"""


LOOPED_BASES = """\
vehicles:
  ouroboros:
    base: tail
    layers: []
  tail:
    base: ouroboros
    layers: []
"""


def test_an_entry_whose_bases_loop_fails_at_load(tmp_path):
    """An entry whose bases loop fails at load.

    Given a catalog with two entries that name each other as base, when it loads, then the load fails and
    the message names the loop.
    """
    catalog = tmp_path / "project.yaml"
    catalog.write_text(LOOPED_BASES)

    with pytest.raises(CatalogError, match="ouroboros -> tail -> ouroboros"):
        load_catalog(catalog)


def test_an_entry_whose_base_no_catalog_names_fails_at_load(tmp_path):
    """An entry whose base no catalog names fails at load.

    Given a catalog whose entry names a base that no loaded catalog defines, when the catalogs load, then the
    load fails and the message names the entry and the base.
    """
    catalog = tmp_path / "project.yaml"
    catalog.write_text(UNKNOWN_BASE)

    with pytest.raises(CatalogError) as e:
        load_catalog(catalog)

    assert [word in str(e.value) for word in ("probe", "no_such_vehicle")] == [True, True]


def test_an_entry_with_both_usd_and_a_base_fails_at_load(tmp_path):
    """An entry with both `usd` and a base fails at load.

    Given an entry carrying `usd` and `base`, when the catalog loads, then the load fails and the message names
    the entry and the two forms.
    """
    catalog = tmp_path / "project.yaml"
    catalog.write_text(USD_AND_BASE)

    with pytest.raises((CatalogError, ValueError)) as e:
        nexus_uav.Catalog.from_yaml(catalog)

    assert [word in str(e.value) for word in ("probe", "usd", "base")] == [True, True, True]


def test_local_path_entries_resolve_relative_to_catalog_and_compute_runtime_sha256(tmp_path):
    """Relative ``path:`` entries resolve against the catalog YAML folder and compute sha256 at load time."""
    layers_dir = tmp_path / "layers"
    layers_dir.mkdir()
    veh_file = tmp_path / "veh.usda"
    veh_file.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh" {}\n')
    layer_file = layers_dir / "cal.usda"
    layer_file.write_text('#usda 1.0\nover "veh" { custom float drag = 0.4 }\n')
    scene_file = tmp_path / "yard.usda"
    scene_file.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')

    cat_path = tmp_path / "nexus.catalog.yaml"
    cat_path.write_text(
        "vehicles:\n"
        "  local_quad:\n"
        "    usd: { path: veh.usda }\n"
        "    px4_airframe: custom_x\n"
        "    metadata:\n"
        "      battery_cells: 6\n"
        "  calibrated_quad:\n"
        "    base: local_quad\n"
        "    layers:\n"
        "      - cal_layer\n"
        "    metadata:\n"
        "      calibrated: true\n"
        "layers:\n"
        "  cal_layer:\n"
        "    path: layers/cal.usda\n"
        "scenes:\n"
        "  local_yard:\n"
        "    usd: { path: yard.usda }\n"
    )

    catalog = Catalog.from_yaml(cat_path)
    veh_ref, stacked_layers = catalog.stack("calibrated_quad")
    assert veh_ref.sha256 == hashlib.sha256(veh_file.read_bytes()).hexdigest()
    assert veh_ref.local_path == veh_file.resolve()
    assert len(stacked_layers) == 1
    assert stacked_layers[0].sha256 == hashlib.sha256(layer_file.read_bytes()).hexdigest()
    assert stacked_layers[0].local_path == layer_file.resolve()
    assert catalog.scenes["local_yard"].usd.sha256 == hashlib.sha256(scene_file.read_bytes()).hexdigest()
    assert catalog.vehicle_px4_airframe("calibrated_quad") == "custom_x"
    assert catalog.vehicle_metadata("calibrated_quad") == {
        "px4_airframe": "custom_x",
        "battery_cells": 6,
        "calibrated": True,
    }


def test_local_path_validation_errors(tmp_path):
    """Missing ``path:`` files, mismatched optional sha256, and combining ``path`` with ``URL`` or ``name`` fail cleanly."""
    existing = tmp_path / "ok.usda"
    existing.write_text("#usda 1.0\n")

    missing_cat = tmp_path / "missing.yaml"
    missing_cat.write_text("vehicles:\n  v:\n    usd: { path: does_not_exist.usda }\n")
    with pytest.raises(CatalogError, match="local file not found"):
        Catalog.from_yaml(missing_cat)

    bad_sha_cat = tmp_path / "bad_sha.yaml"
    bad_sha_cat.write_text(f'vehicles:\n  v:\n    usd: {{ path: ok.usda, sha256: "{"0" * 64}" }}\n')
    with pytest.raises(ValueError, match="hash mismatch"):
        Catalog.from_yaml(bad_sha_cat)

    combo_cat = tmp_path / "combo.yaml"
    combo_cat.write_text('vehicles:\n  v:\n    usd: { path: ok.usda, url: "file:///ok.usda" }\n')
    with pytest.raises(CatalogError, match="cannot combine"):
        Catalog.from_yaml(combo_cat)


def test_bundled_catalog_exposes_layers_presets_and_px4_airframe_metadata():
    """The bundled catalog carries named ``layers:``, named ``presets:``, and non-USD ``px4_airframe`` metadata."""
    catalog = Catalog.from_yaml()
    assert "fpv_camera" in catalog.layers
    assert {"px4_sitl", "px4_interactive"} <= set(catalog.presets)
    assert catalog.vehicle_px4_airframe("quad") == "iris"
    assert catalog.vehicle_px4_airframe("astro_max_base") == "astro_max"
    assert catalog.vehicle_px4_airframe("astro_max_fpv") == "astro_max"


def test_uniform_precedence_and_plugin_collisions_across_layers_scenes_presets_and_pins(
    tmp_path, monkeypatch, install_package
):
    """``bundled < plugin < project`` holds across every catalog namespace and plugin collisions fail."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    # Plugin overrides bundled layer and preset; project overrides plugin.
    install_package(
        "acme_pkg",
        {
            "nexus.catalog.yaml": (
                "layers:\n"
                "  fpv_camera:\n"
                '    url: "file:///acme/fpv.usda"\n'
                '    sha256: "aaaa"\n'
                "presets:\n"
                "  px4_sitl:\n"
                "    description: Plugin PX4\n"
                "    runtime: { device: cpu }\n"
                "  acme_mode:\n"
                "    description: Acme mode\n"
                "    runtime: { rtf: 0.5 }\n"
            )
        },
        presets={"python_preset": {"description": "From NexusPlugin.presets", "runtime": {"seed": 99}}},
    )
    merged = load_catalog()
    assert merged.layers["fpv_camera"].sha256 == "aaaa"
    assert merged.origins[("layer", "fpv_camera")] == "acme_pkg"
    assert merged.presets["px4_sitl"].description == "Plugin PX4"
    assert merged.presets["python_preset"].runtime.seed == 99

    (work / "nexus.catalog.yaml").write_text(
        "layers:\n"
        "  fpv_camera:\n"
        '    url: "file:///proj/fpv.usda"\n'
        '    sha256: "bbbb"\n'
        "presets:\n"
        "  acme_mode:\n"
        "    description: Project override\n"
        "    runtime: { rtf: 1.0 }\n"
    )
    proj_merged = load_catalog()
    assert proj_merged.layers["fpv_camera"].sha256 == "bbbb"
    assert proj_merged.origins[("layer", "fpv_camera")] == "project"
    assert proj_merged.presets["acme_mode"].runtime.rtf == 1.0
    assert proj_merged.origins[("preset", "acme_mode")] == "project"

    # Second plugin colliding on layers raises CatalogError.
    install_package(
        "bravo_pkg",
        {"nexus.catalog.yaml": ('layers:\n  fpv_camera:\n    url: "file:///bravo/fpv.usda"\n    sha256: "cccc"\n')},
    )
    with pytest.raises(CatalogError, match=r"layer 'fpv_camera'.*acme_pkg.*bravo_pkg"):
        load_catalog()


@pytest.mark.parametrize(
    ("namespace", "yaml_a", "yaml_b", "expected"),
    [
        (
            "scene",
            'scenes:\n  yard:\n    usd: { url: "file:///a.usda", sha256: "1" }\n',
            'scenes:\n  yard:\n    usd: { url: "file:///b.usda", sha256: "2" }\n',
            "scene 'yard'",
        ),
        (
            "preset",
            "presets:\n  hover:\n    runtime: { device: cpu }\n",
            "presets:\n  hover:\n    runtime: { device: cuda }\n",
            "preset 'hover'",
        ),
        (
            "pin",
            "pins:\n  px4_sitl: a/px4@111\n",
            "pins:\n  px4_sitl: b/px4@222\n",
            "pin 'px4_sitl'",
        ),
    ],
)
def test_plugin_vs_plugin_collisions_fail_across_scenes_presets_and_pins(
    tmp_path, monkeypatch, install_package, namespace, yaml_a, yaml_b, expected
):
    """Two installed plugins defining the same scene, preset, or pin fail with ``CatalogError``."""
    work = tmp_path / f"work_{namespace}"
    work.mkdir()
    monkeypatch.chdir(work)
    install_package(f"alpha_{namespace}", {"nexus.catalog.yaml": yaml_a})
    install_package(f"beta_{namespace}", {"nexus.catalog.yaml": yaml_b})
    with pytest.raises(CatalogError) as exc:
        load_catalog()
    msg = str(exc.value)
    assert all(token in msg for token in (expected, f"alpha_{namespace}", f"beta_{namespace}")), msg


def test_catalog_yaml_rejects_auth_credentials_and_local_path_fields(tmp_path):
    """Untrusted catalog YAML can't inject executable ``auth``, ``credentials``, or ``local_path`` fields."""
    from pydantic import ValidationError

    from nexus_uav._src.config.catalog import CatalogSource

    bad_docs = [
        'auth:\n  s3: "os:system"\nvehicles: {}\n',
        'vehicles:\n  v:\n    usd: { url: "s3://b/v.usdz", sha256: "a", auth: "os:system" }\n',
        'vehicles:\n  v:\n    usd: { url: "s3://b/v.usdz", sha256: "a", credentials: "os:system" }\n',
        'vehicles:\n  v:\n    usd: { url: "s3://b/v.usdz", sha256: "a", local_path: "/etc/passwd" }\n',
        'layers:\n  l:\n    url: "s3://b/l.usda"\n    sha256: "a"\n    auth: { s3: "os:system" }\n',
        'scenes:\n  s:\n    usd: { url: "s3://b/s.usdz", sha256: "a", auth: "os:system" }\n',
    ]
    for idx, doc in enumerate(bad_docs):
        path = tmp_path / f"bad_{idx}.yaml"
        path.write_text(doc)
        with pytest.raises(ValidationError):
            Catalog.from_yaml(path)

    with pytest.raises(ValidationError):
        CatalogSource.model_validate({"kind": "plugin", "name": "evil", "auth": "os:system"})


def test_preset_runtime_rejects_null_for_non_nullable_fields_and_allows_nullable_fields(tmp_path):
    """Preset ``runtime`` rejects explicit ``null`` for non-nullable fields while allowing ``exchange_timeout: null``."""
    from pydantic import ValidationError

    bad = tmp_path / "bad_preset.yaml"
    bad.write_text("presets:\n  broken:\n    runtime:\n      rtf: null\n")
    with pytest.raises(ValidationError, match="rtf"):
        Catalog.from_yaml(bad)

    good = tmp_path / "good_preset.yaml"
    good.write_text("presets:\n  debug:\n    runtime:\n      exchange_timeout: null\n      max_steps: null\n")
    cat = Catalog.from_yaml(good)
    assert cat.presets["debug"].runtime.exchange_timeout is None
    assert "exchange_timeout" in cat.presets["debug"].runtime.model_fields_set


def test_catalog_yaml_rejects_duplicate_mapping_keys_at_any_depth(tmp_path):
    """``Catalog.from_yaml`` rejects duplicate keys at top level and inside nested mappings."""
    import yaml

    dup_top = tmp_path / "dup_top.yaml"
    dup_top.write_text(
        'vehicles:\n  a:\n    usd: { url: "file:///a.usda", sha256: "1" }\n'
        '  a:\n    usd: { url: "file:///b.usda", sha256: "2" }\n'
    )
    with pytest.raises(yaml.YAMLError, match="duplicate key 'a'"):
        Catalog.from_yaml(dup_top)

    dup_nested = tmp_path / "dup_nested.yaml"
    dup_nested.write_text(
        "pins:\n"
        "  companion:\n"
        "    ref: https://example.invalid/main@1\n"
        "    artifacts:\n"
        "      helper: https://example.invalid/h1@1\n"
        "      helper: https://example.invalid/h2@2\n"
    )
    with pytest.raises(yaml.YAMLError, match="duplicate key 'helper'"):
        Catalog.from_yaml(dup_nested)


def test_plugin_preset_spec_instances_are_deep_copied_per_load():
    """Mutating a loaded catalog's typed or dict-form plugin preset kwargs leaves later loads untouched."""
    from nexus_uav._src.config.catalog import CatalogSource, PresetPeer, PresetSpec, load_sources
    from nexus_uav._src.config.models import LayerRef

    shared_preset = PresetSpec(
        description="Original",
        layers=[LayerRef(url="s3://example-bucket/cal.usda", sha256="a" * 64, filename="cal.usda")],
        peers={"px4_sitl": PresetPeer(kwargs={"airframe": "iris"})},
    )
    dict_preset = {
        "description": "DictOriginal",
        "controllers": [{"name": "AxisCtrl", "kwargs": {"gains": {"kp": 1.0}}}],
        "peers": {"px4_sitl": {"kwargs": {"nested": {"mode": "a"}}}},
    }
    source = CatalogSource(kind="plugin", name="acme").with_runtime(
        presets={"shared": shared_preset, "dict_shared": dict_preset},
        auth={"s3": lambda: {"AWS_ACCESS_KEY_ID": "k"}},
    )

    cat1 = load_sources([source])
    cat1.presets["shared"].description = "Mutated"
    assert isinstance(cat1.presets["shared"].layers[0], LayerRef)
    cat1.presets["shared"].layers[0].filename = "hacked.usda"
    peer1 = cat1.presets["shared"].peers["px4_sitl"]
    assert isinstance(peer1, PresetPeer)
    peer1.kwargs["airframe"] = "mutated"
    cat1.presets["dict_shared"].controllers[0].kwargs["gains"]["kp"] = 999.0
    dict_peer1 = cat1.presets["dict_shared"].peers["px4_sitl"]
    assert isinstance(dict_peer1, PresetPeer)
    dict_peer1.kwargs["nested"]["mode"] = "mutated"

    cat2 = load_sources([source])
    assert cat2.presets["shared"] is not cat1.presets["shared"]
    assert cat2.presets["shared"].description == "Original"
    assert isinstance(cat2.presets["shared"].layers[0], LayerRef)
    assert cat2.presets["shared"].layers[0].filename == "cal.usda"
    assert cat2.presets["shared"].layers[0].auth is not None
    peer2 = cat2.presets["shared"].peers["px4_sitl"]
    assert isinstance(peer2, PresetPeer)
    assert peer2.kwargs["airframe"] == "iris"
    assert cat2.presets["dict_shared"].controllers[0].kwargs["gains"]["kp"] == 1.0
    dict_peer2 = cat2.presets["dict_shared"].peers["px4_sitl"]
    assert isinstance(dict_peer2, PresetPeer)
    assert dict_peer2.kwargs["nested"]["mode"] == "a"
    # Original plugin manifest instances remain unmutated and have no auth callback attached.
    assert shared_preset.description == "Original"
    assert isinstance(shared_preset.layers[0], LayerRef)
    assert shared_preset.layers[0].auth is None
    assert dict_preset["controllers"][0]["kwargs"]["gains"]["kp"] == 1.0
    assert dict_preset["peers"]["px4_sitl"]["kwargs"]["nested"]["mode"] == "a"


@pytest.mark.parametrize(
    "bad_name",
    ["layers/calibration.usda", "cal.usda", "./local", "~cal", "a\\b", "nested.USDZ"],
)
def test_catalog_rejects_path_like_layer_keys(tmp_path, bad_name):
    """Catalog ``layers:`` rejects path separators, leading ``.``/``~``, and USD extensions in layer names."""
    from pydantic import ValidationError

    layer_file = tmp_path / "ok.usda"
    layer_file.write_text("#usda 1.0\n")
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(f"layers:\n  {bad_name!r}:\n    usd: {{ path: ok.usda }}\n")
    with pytest.raises(ValidationError, match="bare identifier"):
        Catalog.from_yaml(cat)


def test_preset_spec_serialization_round_trip_and_dict_plugin_loading():
    """``PresetSpec`` round-trips through ``model_dump``/``model_dump_json`` and loads via dict-form plugin presets."""
    from nexus_uav._src.config.catalog import CatalogSource, PresetOutput, PresetRuntime, PresetSpec, load_sources

    empty = PresetSpec()
    assert PresetRuntime.model_validate(PresetRuntime().model_dump()) == PresetRuntime()
    assert PresetOutput.model_validate(PresetOutput().model_dump()) == PresetOutput()
    assert PresetSpec.model_validate(empty.model_dump()) == empty
    assert PresetSpec.model_validate_json(empty.model_dump_json()) == empty

    configured = PresetSpec(
        description="Interactive",
        runtime=PresetRuntime(max_steps=None, rtf=1.0),
        output=PresetOutput(view=True),
    )
    for restored in (
        PresetSpec.model_validate(configured.model_dump()),
        PresetSpec.model_validate_json(configured.model_dump_json()),
    ):
        assert restored == configured
        assert "max_steps" in restored.runtime.model_fields_set
        assert restored.runtime.max_steps is None
        assert restored.runtime.rtf == 1.0
        assert restored.output.view is True
        assert "log" not in restored.output.model_fields_set

    source = CatalogSource(kind="plugin", name="acme").with_runtime(
        presets={"empty": empty.model_dump(), "configured": configured.model_dump()}
    )
    loaded = load_sources([source])
    assert loaded.presets["empty"] == empty
    assert loaded.presets["configured"] == configured
    assert "max_steps" in loaded.presets["configured"].runtime.model_fields_set


@pytest.mark.parametrize("bad_dt", [0, 0.0, -0.01, float("nan"), float("inf"), float("-inf"), 1e-12, True])
def test_preset_runtime_and_runtime_reject_non_positive_non_finite_and_sub_nanosecond_dt(bad_dt):
    """Both ``PresetRuntime.dt`` and ``Runtime.dt`` reject non-positive, non-finite, and sub-nanosecond timesteps."""
    from pydantic import ValidationError

    from nexus_uav._src.config.catalog import PresetRuntime
    from nexus_uav._src.config.models import Runtime

    with pytest.raises(ValidationError, match="dt"):
        PresetRuntime(dt=bad_dt)
    with pytest.raises(ValidationError, match="dt"):
        Runtime(dt=bad_dt)


def test_preset_spec_rejects_whitespace_normalized_duplicate_peer_keys():
    """``PresetSpec`` rejects peer keys that collide after stripping surrounding whitespace."""
    from pydantic import ValidationError

    from nexus_uav._src.config.catalog import PresetSpec

    with pytest.raises(ValidationError, match=r"duplicate preset peer 'px4_sitl'"):
        PresetSpec.model_validate({"peers": {"px4_sitl": None, " px4_sitl": {}}})


def test_direct_catalog_constructor_preserves_local_path_and_dependency_verification(tmp_path):
    """Direct ``Catalog(...)`` with absolute ``path:`` entries keeps ``local_path`` and verifies sibling deps."""
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.config import LaunchConfig, resolve

    proj = tmp_path / "proj"
    proj.mkdir()
    veh = proj / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh" {}\n')
    scene = proj / "scene.usda"
    scene.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    coeff = proj / "coefficients.usda"
    coeff.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Coeffs"\n)\ndef Scope "Coeffs"\n{\n    custom float k = 1.25\n}\n'
    )
    cal = proj / "calibration.usda"
    cal.write_text(
        '#usda 1.0\nover "veh"\n{\n    def Scope "Cal" (\n        prepend references = @./coefficients.usda@\n    ) {}\n}\n'
    )

    cat = Catalog(
        vehicles={"v": {"usd": {"path": str(veh)}}},
        layers={"calibration": {"path": str(cal)}},
        scenes={"s": {"usd": {"path": str(scene)}}},
    )
    assert cat.layers["calibration"].usd.local_path == cal.resolve()
    assert cat.vehicles["v"].usd is not None and cat.vehicles["v"].usd.local_path == veh.resolve()

    rl = resolve(
        LaunchConfig(vehicle="v", scene="s", layers=["calibration"]),
        catalog=cat,
        cache_dir=tmp_path / "cache",
    )
    assert rl.vehicle_usd_path is not None
    stage = Usd.Stage.Open(rl.vehicle_usd_path, Usd.Stage.LoadAll)
    assert stage.GetAttributeAtPath("/veh/Cal.k").Get() == pytest.approx(1.25)

    # Mutating sibling coefficients.usda invalidates dependency verification on the loaded Catalog.
    coeff.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Coeffs"\n)\ndef Scope "Coeffs"\n{\n    custom float k = 9.0\n}\n'
    )
    with pytest.raises(ValueError, match="dependency hash mismatch"):
        resolve(
            LaunchConfig(vehicle="v", scene="s", layers=["calibration"]),
            catalog=cat,
            cache_dir=tmp_path / "cache",
        )


def test_vehicle_px4_airframe_and_metadata_single_source_of_truth():
    """``Catalog.vehicle_px4_airframe()`` and ``vehicle_metadata()`` agree across inheritance and check values."""
    from pydantic import ValidationError

    cat = Catalog(
        vehicles={
            "base_v": {
                "usd": {"url": "file:///base.usda", "sha256": "1" * 64},
                "px4_airframe": "iris",
            },
            "derived_meta": {
                "base": "base_v",
                "metadata": {"px4_airframe": "astro_max"},
            },
            "base_meta": {
                "usd": {"url": "file:///base2.usda", "sha256": "2" * 64},
                "metadata": {"px4_airframe": "iris"},
            },
            "derived_field": {
                "base": "base_meta",
                "px4_airframe": "astro_max",
            },
        }
    )
    assert cat.vehicle_metadata("derived_meta")["px4_airframe"] == "astro_max"
    assert cat.vehicle_px4_airframe("derived_meta") == "astro_max"
    assert cat.vehicle_metadata("derived_field")["px4_airframe"] == "astro_max"
    assert cat.vehicle_px4_airframe("derived_field") == "astro_max"

    # Empty, non-string, or multiline metadata.px4_airframe fails catalog validation.
    for bad in ("", "  ", 123, "astro\nmax"):
        with pytest.raises(ValidationError, match="px4_airframe"):
            Catalog(
                vehicles={
                    "bad_v": {
                        "usd": {"url": "file:///bad.usda", "sha256": "3" * 64},
                        "metadata": {"px4_airframe": bad},
                    }
                }
            )

    # Same vehicle entry specifying conflicting px4_airframe and metadata.px4_airframe fails validation.
    with pytest.raises(ValidationError, match="conflicting px4_airframe"):
        Catalog(
            vehicles={
                "conflict_v": {
                    "usd": {"url": "file:///conflict.usda", "sha256": "4" * 64},
                    "px4_airframe": "iris",
                    "metadata": {"px4_airframe": "astro_max"},
                }
            }
        )


def test_plugin_preset_model_dump_preserves_local_usd_anchoring_and_dependency_verification(tmp_path, monkeypatch):
    """Dumping a ``PresetSpec`` with local relative USD layers keeps sibling anchoring and dependency hash checks."""
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.config import LaunchConfig, resolve
    from nexus_uav._src.config.catalog import CatalogSource, PresetSpec, load_sources
    from nexus_uav._src.core.errors import AssetValueError

    src_dir = tmp_path / "src_proj"
    layers_dir = src_dir / "layers"
    layers_dir.mkdir(parents=True)
    vehicle = src_dir / "veh.usda"
    vehicle.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh" {}\n')
    scene = src_dir / "scene.usda"
    scene.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    coeffs = layers_dir / "coefficients.usda"
    coeffs.write_text('#usda 1.0\nover "veh"\n{\n    custom float dragScale = 1.5\n}\n')
    cal = layers_dir / "calibration.usda"
    cal.write_text("#usda 1.0\n(\n    subLayers = [@./coefficients.usda@]\n)\n")

    src_cat_path = src_dir / "nexus.catalog.yaml"
    src_cat_path.write_text(
        "vehicles:\n"
        "  v:\n"
        "    usd: { path: veh.usda }\n"
        "scenes:\n"
        "  s:\n"
        "    usd: { path: scene.usda }\n"
        "presets:\n"
        "  cal:\n"
        "    layers:\n"
        "      - { path: layers/calibration.usda }\n"
    )
    src_cat = Catalog.from_yaml(src_cat_path)
    dumped = src_cat.presets["cal"].model_dump()
    dumped_json = src_cat.presets["cal"].model_dump_json()

    # Direct PresetSpec round-trips recover local_path for file:// layers carrying local dependencies.
    assert PresetSpec.model_validate(dumped).layers[0].local_path == cal.resolve()
    assert PresetSpec.model_validate_json(dumped_json).layers[0].local_path == cal.resolve()

    # Loading dumped preset through a plugin catalog source preserves local_path, anchoring, and offline resolution.
    plugin_src = CatalogSource(kind="plugin", name="acme").with_runtime(presets={"cal": dumped})
    base_src = CatalogSource(kind="project", name="project", path=tmp_path / "base_cat.yaml")
    (tmp_path / "base_cat.yaml").write_text(
        f"vehicles:\n  v:\n    usd: {{ path: {vehicle} }}\nscenes:\n  s:\n    usd: {{ path: {scene} }}\n"
    )
    merged = load_sources([base_src, plugin_src])
    assert merged.presets["cal"].layers[0].local_path == cal.resolve()

    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    cache = tmp_path / "cache"
    launch = LaunchConfig(vehicle="v", scene="s", preset="cal", runtime={"device": "cpu"})

    # Works both with fetch=True and fetch=False, anchoring ./coefficients.usda from another working directory.
    res_offline = resolve(launch, catalog=merged, cache_dir=cache, fetch=False)
    stage_offline = Usd.Stage.Open(res_offline.vehicle_usd_path)
    assert stage_offline.GetPrimAtPath("/veh").GetAttribute("dragScale").Get() == pytest.approx(1.5)

    res_online = resolve(launch, catalog=merged, cache_dir=cache, fetch=True)
    stage_online = Usd.Stage.Open(res_online.vehicle_usd_path)
    assert stage_online.GetPrimAtPath("/veh").GetAttribute("dragScale").Get() == pytest.approx(1.5)

    # Tampering with ./coefficients.usda fails dependency hash verification instead of silently reading modified bytes.
    coeffs.write_text('#usda 1.0\nover "veh"\n{\n    custom float dragScale = 9.9\n}\n')
    with pytest.raises(AssetValueError, match="dependency hash mismatch"):
        resolve(launch, catalog=merged, cache_dir=cache, fetch=True)
    with pytest.raises(AssetValueError, match="dependency hash mismatch"):
        resolve(launch, catalog=merged, cache_dir=cache, fetch=False)


def test_plugin_preset_with_mapping_proxy_type_loads_cleanly_as_owned_copies(tmp_path):
    """Typed and dict plugin presets containing nested ``MappingProxyType`` views load cleanly into independent
    owned ``dict``s while preserving ``PresetRuntime.model_fields_set``, ``local_path``, and ``auth`` callbacks.
    """
    from types import MappingProxyType

    from nexus_uav._src.config.catalog import (
        CatalogSource,
        PresetController,
        PresetPeer,
        PresetRuntime,
        PresetSpec,
        load_sources,
    )
    from nexus_uav._src.config.models import LayerRef

    layer_file = tmp_path / "cal.usda"
    layer_file.write_text('#usda 1.0\nover "veh" {}\n')
    layer_sha = "a" * 64

    def _s3_creds():
        return {"AWS_ACCESS_KEY_ID": "test"}

    auth_map = MappingProxyType({"s3": _s3_creds})
    inline_layer = LayerRef(url=layer_file.resolve().as_uri(), sha256=layer_sha, filename="cal.usda")
    inline_layer.local_path = layer_file.resolve()
    inline_layer.auth = auth_map

    typed_preset = PresetSpec(
        description="Read-only nested kwargs",
        runtime=PresetRuntime(max_steps=None, rtf=1.0),
        layers=[inline_layer],
        controllers=[PresetController(name="pid", kwargs={"gains": MappingProxyType({"kp": 1.0})})],
        peers={"px4_sitl": PresetPeer(kwargs={"nested": MappingProxyType({"mode": "a"})})},
    )
    dict_preset = MappingProxyType(
        {
            "layers": (MappingProxyType({"path": "cal.usda"}),),
            "controllers": [
                MappingProxyType({"name": "pid", "kwargs": MappingProxyType({"gains": MappingProxyType({"kp": 2.0})})})
            ],
            "peers": MappingProxyType(
                {
                    "px4_sitl": MappingProxyType(
                        {"kwargs": MappingProxyType({"nested": MappingProxyType({"mode": "b"})})}
                    )
                }
            ),
        }
    )

    plugin_src = CatalogSource(kind="plugin", name="acme").with_runtime(
        auth=auth_map,
        presets=MappingProxyType({"typed": typed_preset, "dict_ro": dict_preset}),
        module_dir=tmp_path,
    )
    cat1 = load_sources([plugin_src])
    cat2 = load_sources([plugin_src])

    p1 = cat1.presets["typed"]
    p2 = cat2.presets["typed"]
    assert type(p1.controllers[0].kwargs["gains"]) is dict
    assert type(p1.peers["px4_sitl"].kwargs["nested"]) is dict
    assert p1.runtime.model_fields_set == {"max_steps", "rtf"}
    assert p1.runtime.max_steps is None
    assert p1.layers[0].local_path == layer_file.resolve()
    assert p1.layers[0].auth == auth_map
    assert p1.layers[0].credentials is _s3_creds

    # Mutating load 1 must not leak into load 2 or the plugin's original PresetSpec.
    p1.controllers[0].kwargs["gains"]["kp"] = 99.0
    p1.peers["px4_sitl"].kwargs["nested"]["mode"] = "mutated"
    assert p2.controllers[0].kwargs["gains"]["kp"] == 1.0
    assert p2.peers["px4_sitl"].kwargs["nested"]["mode"] == "a"
    assert typed_preset.controllers[0].kwargs["gains"]["kp"] == 1.0

    d1 = cat1.presets["dict_ro"]
    d2 = cat2.presets["dict_ro"]
    assert type(d1.controllers[0].kwargs["gains"]) is dict
    assert d1.layers[0].local_path == layer_file.resolve()
    d1.controllers[0].kwargs["gains"]["kp"] = 42.0
    assert d2.controllers[0].kwargs["gains"]["kp"] == 2.0


def test_catalog_rejects_yaml_cycles_and_alias_bombs_while_allowing_small_anchors(tmp_path, monkeypatch):
    """Catalog loading and command-line listing reject YAML alias bombs and cycles cleanly while keeping small anchors."""
    import time

    from nexus_uav._src.cli import main as cli_main
    from nexus_uav._src.config.catalog import CatalogSource, CatalogValueError, load_sources

    # 1) 30-level YAML alias bomb inside an unused preset fails fast with CatalogValueError and a clean command-line exit.
    bomb_lines = [
        "presets:",
        "  unused_bomb:",
        "    peers:",
        "      px4_sitl:",
        "        kwargs:",
        "          a: &a [x, x]",
    ]
    prev = "a"
    for idx in range(30):
        name = f"n{idx}"
        bomb_lines.append(f"          {name}: &{name} [*{prev}, *{prev}]")
        prev = name
    bomb_dir = tmp_path / "bomb"
    bomb_dir.mkdir()
    bomb_cat = bomb_dir / "nexus.catalog.yaml"
    bomb_cat.write_text("\n".join(bomb_lines) + "\n")

    t0 = time.monotonic()
    with pytest.raises(CatalogValueError, match="expansion exceeds limit"):
        Catalog.from_yaml(bomb_cat)
    assert time.monotonic() - t0 < 0.5

    monkeypatch.chdir(bomb_dir)
    with pytest.raises(SystemExit) as exc_bomb:
        cli_main(["list"])
    assert "expansion exceeds limit" in str(exc_bomb.value)
    assert exc_bomb.value.__cause__ is None

    # 2) Cyclic YAML sequence and mapping aliases fail with CatalogValueError (never RecursionError) and a clean exit.
    for label, body in (
        ("seq_cycle", "presets:\n  cyc:\n    peers:\n      px4_sitl:\n        kwargs:\n          a: &a [*a]\n"),
        (
            "map_cycle",
            "presets:\n  cyc:\n    peers:\n      px4_sitl:\n        kwargs:\n          a: &a\n            self: *a\n",
        ),
    ):
        cyc_dir = tmp_path / label
        cyc_dir.mkdir()
        cyc_cat = cyc_dir / "nexus.catalog.yaml"
        cyc_cat.write_text(body)
        with pytest.raises(CatalogValueError, match="cyclic"):
            Catalog.from_yaml(cyc_cat)
        monkeypatch.chdir(cyc_dir)
        with pytest.raises(SystemExit) as exc_cyc:
            cli_main(["list"])
        assert "cyclic" in str(exc_cyc.value)
        assert exc_cyc.value.__cause__ is None

    # 3) In-memory cyclic Python containers and exponential shared-list graphs fail in Catalog.from_dict and plugin presets.
    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(CatalogValueError, match="cyclic"):
        Catalog.from_dict({"presets": {"p": {"peers": {"px4_sitl": {"kwargs": cyclic_dict}}}}})
    with pytest.raises(CatalogValueError, match="cyclic"):
        load_sources(
            [
                CatalogSource(kind="plugin", name="acme").with_runtime(
                    presets={"p": {"peers": {"px4_sitl": {"kwargs": cyclic_dict}}}}
                )
            ]
        )

    exp_list: list[object] = ["x", "x"]
    for _ in range(30):
        exp_list = [exp_list, exp_list]
    t1 = time.monotonic()
    with pytest.raises(CatalogValueError, match="expanded size exceeds limit"):
        Catalog.from_dict({"presets": {"p": {"peers": {"px4_sitl": {"kwargs": {"blob": exp_list}}}}}})
    assert time.monotonic() - t1 < 0.5

    # 4) Normal small shared YAML anchors still load cleanly.
    ok_dir = tmp_path / "ok_anchor"
    ok_dir.mkdir()
    ok_cat = ok_dir / "nexus.catalog.yaml"
    ok_cat.write_text(
        "presets:\n"
        "  shared:\n"
        "    controllers:\n"
        "      - name: pid_a\n"
        "        kwargs:\n"
        "          cfg: &base\n"
        "            rate: 10\n"
        "      - name: pid_b\n"
        "        kwargs:\n"
        "          cfg: *base\n"
    )
    loaded_ok = Catalog.from_yaml(ok_cat)
    assert loaded_ok.presets["shared"].controllers[0].kwargs["cfg"] == {"rate": 10}
    assert loaded_ok.presets["shared"].controllers[1].kwargs["cfg"] == {"rate": 10}


def test_inline_layer_rejects_flat_asset_fields_combined_with_nested_usd(tmp_path):
    """Inline vehicle and preset layers reject combining nested ``usd`` with flat asset fields such as ``sha256``."""
    base_usd = tmp_path / "base.usda"
    base_usd.write_text('#usda 1.0\ndef Xform "quad" {}\n', encoding="utf-8")
    pod_usd = tmp_path / "pod.usda"
    pod_usd.write_text('#usda 1.0\nover "quad" {}\n', encoding="utf-8")
    stale_sha = "0" * 64

    # 1) Vehicle inline layer combining nested `usd` with flat `sha256` fails loudly instead of overwriting `sha256`.
    veh_cat = tmp_path / "veh_conflict.yaml"
    veh_cat.write_text(
        "vehicles:\n"
        "  base_quad:\n"
        "    usd: { path: base.usda }\n"
        "  pod_quad:\n"
        "    base: base_quad\n"
        "    layers:\n"
        "      - usd: { path: pod.usda }\n"
        f'        sha256: "{stale_sha}"\n',
        encoding="utf-8",
    )
    with pytest.raises(CatalogError, match=r"cannot combine nested 'usd' with flat asset field.*'sha256'"):
        Catalog.from_yaml(veh_cat)

    # 2) Preset inline layer combining nested `usd` with flat `sha256` or `filename` also fails loudly.
    preset_cat = tmp_path / "preset_conflict.yaml"
    preset_cat.write_text(
        "presets:\n"
        "  with_pod:\n"
        "    layers:\n"
        "      - usd: { path: pod.usda }\n"
        f'        sha256: "{stale_sha}"\n'
        "        filename: other.usda\n",
        encoding="utf-8",
    )
    with pytest.raises(CatalogError, match=r"cannot combine nested 'usd' with flat asset field.*'filename'.*'sha256'"):
        Catalog.from_yaml(preset_cat)

    # 3) Explicit stale `sha256` inside nested `usd` fails loudly against the file contents.
    nested_bad_sha = tmp_path / "nested_bad_sha.yaml"
    nested_bad_sha.write_text(
        "presets:\n"
        "  with_pod:\n"
        "    layers:\n"
        "      - usd:\n"
        "          path: pod.usda\n"
        f'          sha256: "{stale_sha}"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        Catalog.from_yaml(nested_bad_sha)


def test_project_catalog_without_assets_base_preserves_bundled_assets_base(tmp_path):
    """Merging a project catalog that omits ``assets.base`` preserves the bundled ``assets.base``."""
    from nexus_uav._src.config.catalog import _DEFAULT_CATALOG, CatalogSource, load_sources

    bundled = Catalog.from_yaml(_DEFAULT_CATALOG)
    assert bundled.assets.base

    pod_usd = tmp_path / "pod.usda"
    pod_usd.write_text('#usda 1.0\nover "quad" {}\n', encoding="utf-8")

    # 1) Project catalog with no `assets.base` preserves the bundled `assets.base`.
    proj_no_base = tmp_path / "no_base.yaml"
    proj_no_base.write_text("layers:\n  local_pod:\n    path: pod.usda\n", encoding="utf-8")
    merged_keep = load_sources(
        [
            CatalogSource(kind="bundled", name="nexus", path=_DEFAULT_CATALOG),
            CatalogSource(kind="project", name="project", path=proj_no_base),
        ]
    )
    assert merged_keep.assets.base == bundled.assets.base
    assert "local_pod" in merged_keep.layers

    # 2) Project catalog setting an explicit `assets.base` still overrides the bundled value.
    proj_with_base = tmp_path / "with_base.yaml"
    proj_with_base.write_text('assets:\n  base: "https://example.invalid/custom-assets"\n', encoding="utf-8")
    merged_override = load_sources(
        [
            CatalogSource(kind="bundled", name="nexus", path=_DEFAULT_CATALOG),
            CatalogSource(kind="project", name="project", path=proj_with_base),
        ]
    )
    assert merged_override.assets.base == "https://example.invalid/custom-assets"


def test_preset_spec_model_dump_preserves_local_path_with_empty_dependencies(tmp_path, monkeypatch):
    """Round-tripping a ``PresetSpec`` with a plain local ``.usda`` (no dependencies) keeps ``local_path`` offline."""
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.config import LaunchConfig, resolve
    from nexus_uav._src.config.catalog import PresetSpec
    from nexus_uav._src.core.errors import AssetValueError

    proj = tmp_path / "proj"
    proj.mkdir()
    veh = proj / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh" {}\n', encoding="utf-8")
    scn = proj / "scene.usda"
    scn.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n', encoding="utf-8")
    cal = proj / "calibration.usda"
    cal.write_text('#usda 1.0\nover "veh"\n{\n    custom float trimGain = 2.25\n}\n', encoding="utf-8")

    cat_path = proj / "nexus.catalog.yaml"
    cat_path.write_text(
        "vehicles:\n"
        "  v:\n"
        "    usd: { path: veh.usda }\n"
        "scenes:\n"
        "  s:\n"
        "    usd: { path: scene.usda }\n"
        "presets:\n"
        "  cal:\n"
        "    layers:\n"
        "      - { path: calibration.usda }\n",
        encoding="utf-8",
    )
    src_cat = Catalog.from_yaml(cat_path)
    orig_layer = src_cat.presets["cal"].layers[0]
    assert orig_layer.dependencies == {}
    assert orig_layer.local_path == cal.resolve()

    from_dict = PresetSpec.model_validate(src_cat.presets["cal"].model_dump())
    from_json = PresetSpec.model_validate_json(src_cat.presets["cal"].model_dump_json())
    assert from_dict.layers[0].local_path == cal.resolve()
    assert from_json.layers[0].local_path == cal.resolve()

    in_mem_cat = Catalog(
        vehicles=src_cat.vehicles,
        scenes=src_cat.scenes,
        presets={"cal": from_dict},
    )
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    launch = LaunchConfig(vehicle="v", scene="s", preset="cal", runtime={"device": "cpu"})
    resolved_offline = resolve(launch, catalog=in_mem_cat, cache_dir=tmp_path / "cache", fetch=False)
    assert resolved_offline.vehicle_usd_path is not None
    stage = Usd.Stage.Open(resolved_offline.vehicle_usd_path)
    assert stage.GetPrimAtPath("/veh").GetAttribute("trimGain").Get() == pytest.approx(2.25)

    cal.write_text('#usda 1.0\nover "veh"\n{\n    custom float trimGain = 9.0\n}\n', encoding="utf-8")
    with pytest.raises(AssetValueError, match="hash mismatch"):
        resolve(launch, catalog=in_mem_cat, cache_dir=tmp_path / "cache", fetch=False)


def test_catalog_merge_excludes_derived_asset_dependencies_from_node_budget():
    """Merging catalogs with large on-disk ``AssetRef.dependencies`` doesn't trip ``MAX_YAML_EXPANDED_NODES``."""
    from nexus_uav._src.config.models import AssetRef
    from nexus_uav._src.core.yaml_loader import MAX_YAML_EXPANDED_NODES

    dep_count = (MAX_YAML_EXPANDED_NODES // 2) + 500
    large_deps = {f"tex/tile_{i}.png": f"{i:064x}" for i in range(dep_count)}
    ref = AssetRef(
        url="file:///tmp/vehicle.usda",
        sha256="a" * 64,
        filename="vehicle.usda",
        dependencies=large_deps,
    )
    merged = Catalog(
        vehicles={"heavy": {"usd": ref}},
        scenes={"empty": {"usd": {"url": "file:///tmp/scene.usda", "sha256": "b" * 64, "filename": "scene.usda"}}},
    )
    assert len(merged.vehicles["heavy"].usd.dependencies) == dep_count


def test_yaml_and_container_graph_reject_expanded_scalar_byte_bombs(tmp_path):
    """Anchor-expanded scalar strings exceeding ``MAX_YAML_EXPANDED_BYTES`` fail fast even below the node cap."""
    import time

    from nexus_uav._src.cli.main import main as cli_main
    from nexus_uav._src.config.catalog import CatalogValueError
    from nexus_uav._src.core.yaml_loader import YamlGraphError, load_yaml_unique

    # 256 KiB scalar referenced 128 times = 32 MiB expanded bytes across < 200 nodes (well below 20,000 nodes).
    chunk = "A" * (256 * 1024)
    refs = "\n".join("            - *big" for _ in range(128))
    yaml_text = (
        "presets:\n"
        "  bomb:\n"
        "    peers:\n"
        "      px4_sitl:\n"
        "        kwargs:\n"
        f'          seed: &big "{chunk}"\n'
        "          copies:\n"
        f"{refs}\n"
    )

    t0 = time.monotonic()
    with pytest.raises(YamlGraphError, match="bytes"):
        load_yaml_unique(yaml_text)
    assert time.monotonic() - t0 < 0.5

    # In-memory container graph enforces the same byte cap through Catalog.from_dict.
    t1 = time.monotonic()
    with pytest.raises(CatalogValueError, match="bytes"):
        Catalog.from_dict({"presets": {"bomb": {"peers": {"px4_sitl": {"kwargs": {"copies": [chunk] * 128}}}}}})
    assert time.monotonic() - t1 < 0.5

    # End-to-end `nexus list --catalog` surfaces the byte-limit error cleanly without hanging.
    bomb_cat = tmp_path / "bomb.catalog.yaml"
    bomb_cat.write_text(yaml_text, encoding="utf-8")
    t2 = time.monotonic()
    with pytest.raises(SystemExit) as exit_info:
        cli_main(["list", "--catalog", str(bomb_cat)])
    assert time.monotonic() - t2 < 0.5
    assert "bytes" in str(exit_info.value)
