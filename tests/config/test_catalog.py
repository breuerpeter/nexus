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


def test_the_shipped_catalog_resolves_exactly_as_today():
    """The shipped catalog resolves exactly as today: every vehicle and scene in the framework's own
    catalog keeps the URL it has now.
    """
    catalog = load_catalog()
    base = "https://d2msnygk1eldx3.cloudfront.net/public/assets/usd"
    hosted = [v.usd.url for v in catalog.vehicles.values() if v.usd] + [s.usd.url for s in catalog.scenes.values()]
    hosted += [layer.url for v in catalog.vehicles.values() for layer in v.layers]
    astro = catalog.vehicles["astro_max_base"].usd
    assert all(u.startswith(base) for u in hosted)
    assert astro.url == f"{base}/vehicles/astro_max_base-{astro.sha256}.usdz"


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


def test_astro_max_fpv_is_astro_max_base_plus_the_camera_layer():
    """`astro_max_fpv` is `astro_max_base` plus the camera layer: both Astro Max entries share one base airframe,
    pinned by hash, and the fpv entry stacks one hosted layer over it.
    """
    catalog = nexus_uav.Catalog.from_yaml()
    usd, layers = catalog.stack("astro_max_fpv")
    assert (usd.url, [layer.url for layer in layers]) == (
        f"{HOSTED}/astro_max_base-6dccac52ce508651dff30507f84dd3714f1ee350eefe6243f626d2b533446bc0.usdz",
        [f"{HOSTED_LAYERS}/fpv_camera-5cc47d56dea67f04fc3018fd8c73cc367798ec55849257603dec186eac3a6180.usdz"],
    )


BUNDLED_ASTRO = f"{HOSTED}/astro_max_base-6dccac52ce508651dff30507f84dd3714f1ee350eefe6243f626d2b533446bc0.usdz"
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


BUNDLED_ASTRO_SHA = "6dccac52ce508651dff30507f84dd3714f1ee350eefe6243f626d2b533446bc0"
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
