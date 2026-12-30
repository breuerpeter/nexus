"""End-to-end resolution: name -> variant -> tested-config receipt, plus fetch."""

import hashlib
import json
import logging
from pathlib import Path

import pytest

import nexus_uav
from nexus_uav._src.config import Catalog, LaunchConfig, NoMatchError, TestedConfig, resolve

# A scene's file, which a test that resolves with no fetch never reads.
EMPTY = {"url": "file:///empty.usdz", "sha256": "0"}


def _reg(vehicle_usd):
    return Catalog.from_dict(
        {
            "vehicles": {"black": {"usd": vehicle_usd}},
            "scenes": {"empty": {"usd": EMPTY}},
        }
    )


def test_resolve_no_fetch_builds_fully_specified_receipt():
    reg = _reg({"url": "https://x/astro.usdz", "sha256": "deadbeef"})
    rl = resolve(LaunchConfig().set_vehicle("black").set_scene("empty"), reg, fetch=False)
    tc = rl.tested_config
    # the named variant, fully specified
    assert tc.vehicle == "black"
    assert tc.vehicle_usd.sha256 == "deadbeef"
    assert tc.scene == "empty" and tc.scene_usd.url == EMPTY["url"]
    assert rl.vehicle_usd_path is None  # fetch off


def test_resolve_fetches_and_verifies_file_asset(tmp_path):
    # a real file:// asset, content-addressed by its true sha256, as the asset resolver's own tests do
    blob = tmp_path / "astro.usdz"
    blob.write_bytes(b"USD-PLACEHOLDER-BYTES")
    sha = hashlib.sha256(blob.read_bytes()).hexdigest()
    reg = _fpv_reg(
        {"url": blob.as_uri(), "sha256": sha, "filename": "astro.usdz"},
        _file_asset(tmp_path, "stage.usdz", b"USD-STAGE"),
    )

    rl = resolve(LaunchConfig().set_vehicle("black").set_scene("fpv"), reg, fetch=True, cache_dir=tmp_path / "cache")

    assert rl.vehicle_usd_path is not None
    assert Path(rl.vehicle_usd_path).read_bytes() == b"USD-PLACEHOLDER-BYTES"


def test_receipt_round_trips_json():
    reg = _reg({"url": "https://x/astro.usdz", "sha256": "deadbeef"})
    rl = resolve(LaunchConfig().set_vehicle("black").set_scene("empty"), reg, fetch=False)
    again = TestedConfig.model_validate_json(rl.tested_config.to_json())
    assert again == rl.tested_config


def _fpv_reg(vehicle_usd, scene_usd, **scene_extra):
    """A catalog with a synthetic 'fpv' scene, a Universal Scene Description (USD) file, which a launch names."""
    return Catalog.from_dict(
        {
            "vehicles": {"black": {"usd": vehicle_usd}},
            "scenes": {
                "empty": {"usd": EMPTY},
                "fpv": {
                    "usd": scene_usd,
                    **scene_extra,
                },
            },
        }
    )


def _file_asset(tmp_path, name, body):
    blob = tmp_path / name
    blob.write_bytes(body)
    return {"url": blob.as_uri(), "sha256": hashlib.sha256(blob.read_bytes()).hexdigest(), "filename": name}


def test_scene_surfaces_usd_path(tmp_path):
    """A scene resolves with scene_usd_path populated. What the USD *is*, simulation geometry or the
    visual world, and where it sits on Earth, is the USD's own business: the run's builder reads its
    authored schemas, not the catalog.
    """
    reg = _fpv_reg(
        _file_asset(tmp_path, "veh.usdz", b"USD-VEH"),
        _file_asset(tmp_path, "stage.usdz", b"USD-STAGE"),
    )
    lc = LaunchConfig().set_vehicle("black").set_scene("fpv")
    rl = resolve(lc, reg, fetch=True, cache_dir=tmp_path / "cache")

    assert rl.scene_usd_path is not None
    assert Path(rl.scene_usd_path).read_bytes() == b"USD-STAGE"  # carried for the consumer


def test_scene_start_surfaces_on_the_receipt(tmp_path):
    """The scene's ``start``, the scene-frame point placed at the world origin where the drone
    starts, rides the receipt so the run's builder can hand it to the renderer; missing = None.
    """
    reg = _fpv_reg(
        _file_asset(tmp_path, "veh.usdz", b"USD-VEH"),
        _file_asset(tmp_path, "stage.usdz", b"USD-STAGE"),
        start=[-38.0, -22.0, 1.4],
    )
    lc = LaunchConfig().set_vehicle("black").set_scene("fpv")
    rl = resolve(lc, reg, fetch=True, cache_dir=tmp_path / "cache")
    assert rl.tested_config.scene_start == (-38.0, -22.0, 1.4)

    no_start = _fpv_reg(
        _file_asset(tmp_path, "veh2.usdz", b"USD-VEH"),
        _file_asset(tmp_path, "stage2.usdz", b"USD-STAGE"),
    )
    assert resolve(lc, no_start, fetch=False).tested_config.scene_start is None


def test_local_scene_usd_path(tmp_path):
    """``--scene <path.usd>`` flies an unregistered converted scene: it uses the file in place,
    sha256'd into the receipt the same way as a catalog asset, with no ``start``, so the scene's own origin.
    """
    reg = _fpv_reg(
        _file_asset(tmp_path, "veh.usdz", b"USD-VEH"),
        _file_asset(tmp_path, "stage.usdz", b"USD-STAGE"),
    )
    scn = tmp_path / "site_scan.usd"
    scn.write_bytes(b"USD-LOCAL-SCENE")
    lc = LaunchConfig().set_vehicle("black").set_scene(str(scn))
    rl = resolve(lc, reg, fetch=True, cache_dir=tmp_path / "cache")
    assert rl.tested_config.scene_start is None
    assert Path(rl.scene_usd_path).read_bytes() == b"USD-LOCAL-SCENE"


def test_a_vehicle_still_resolves_by_name():
    """A vehicle still resolves by name: a run that names a vehicle of the shipped catalog resolves it.

    The test reads the run by its USD filename: the filename names the variant and survives an asset update.
    """
    named = resolve(LaunchConfig().set_vehicle("astro_max_base").set_scene("empty"), fetch=False)
    assert named.tested_config.vehicle_usd.filename == "astro_max_base.usdz"


def _catalog(vehicle: str) -> str:
    """A one-vehicle catalog naming *vehicle*, enough to tell two catalogs apart."""
    return (
        "vehicles:\n"
        f"  {vehicle}:\n"
        '    usd: { url: "file:///'
        + '{v}.usdz", sha256: "0" }\n'.replace("{v}", vehicle)
        + 'scenes:\n  empty:\n    usd: { url: "file:///empty.usdz", sha256: "0" }\n'
    )


def test_an_explicit_catalog_beats_discovery(tmp_path, monkeypatch):
    """An explicit catalog beats discovery: a run told which file to fly flies that one, whatever a
    walk up from the working directory would have found.
    """
    (tmp_path / "nexus.catalog.yaml").write_text(_catalog("discovered"))
    explicit = tmp_path / "explicit.yaml"
    explicit.write_text(_catalog("explicit"))
    monkeypatch.chdir(tmp_path)

    rl = resolve(LaunchConfig(catalog=str(explicit), vehicle="explicit", scene="empty"), fetch=False)

    assert rl.tested_config.vehicle == "explicit"


def test_a_run_says_which_catalog_it_flew(tmp_path, monkeypatch, caplog):
    """A run says which catalog it flew: the catalog's path is in the run's log and in its
    tested-config receipt.
    """
    catalog = tmp_path / "nexus.catalog.yaml"
    catalog.write_text(_catalog("discovered"))
    monkeypatch.chdir(tmp_path)

    with caplog.at_level(logging.INFO):
        rl = resolve(LaunchConfig(vehicle="discovered", scene="empty"), fetch=False)

    assert (rl.tested_config.catalogs[-1].path, str(catalog) in caplog.text) == (catalog, True)


def test_a_launch_that_names_a_dropped_variant_fails_before_it_flies(tmp_path, monkeypatch):
    """A launch that names a dropped variant fails before it flies: the shipped catalog no longer
    carries `astro_max_fpv_lr1`, so the launch stops and says no vehicle has that name.
    """
    monkeypatch.chdir(tmp_path)  # no nexus.catalog.yaml beside the run
    with pytest.raises(NoMatchError, match="no vehicle named 'astro_max_fpv_lr1'"):
        with nexus_uav.Sim(vehicle="astro_max_fpv_lr1", scene="empty"):
            pass


def test_the_receipt_carries_no_environment_field():
    """The `environment` launch key and the receipt's `environment` field go, since nothing reads them."""
    reg = _reg({"url": "https://x/astro.usdz", "sha256": "deadbeef"})
    rl = resolve(LaunchConfig().set_vehicle("black").set_scene("empty"), reg, fetch=False)

    assert "environment" not in json.loads(rl.tested_config.to_json())


def test_a_catalog_that_keys_vehicles_by_name_flies_a_vehicle_by_its_key(tmp_path, monkeypatch):
    """A catalog that keys `vehicles` by name loads, and a run flies a vehicle by its key.

    Given a project catalog with `vehicles: { my_quad: { usd: … } }` and no `name` field, when a
    launch names `--vehicle my_quad` and resolves, then it resolves that entry's USD and the receipt
    records the vehicle `my_quad`.
    """
    (tmp_path / "nexus.catalog.yaml").write_text(
        'vehicles:\n  my_quad:\n    usd: { url: "file:///my_quad.usdz", sha256: abc }\n'
    )
    monkeypatch.chdir(tmp_path)

    tc = resolve(LaunchConfig().set_vehicle("my_quad").set_scene("empty"), fetch=False).tested_config

    assert (tc.vehicle, tc.vehicle_usd.url) == ("my_quad", "file:///my_quad.usdz")


def test_a_launch_that_names_an_unknown_vehicle_fails_and_lists_the_catalogs_vehicle_names(tmp_path, monkeypatch):
    """A launch that names an unknown vehicle fails and lists the catalog's vehicle names.

    Given the bundled catalog, when a launch names `--vehicle nope`, then it raises `NoMatchError`
    whose message lists `astro_max_base` and `astro_max_fpv`.
    """
    monkeypatch.chdir(tmp_path)  # no parent of this one holds a catalog

    with pytest.raises(NoMatchError) as e:
        resolve(LaunchConfig().set_vehicle("nope").set_scene("empty"), fetch=False)

    assert [name in str(e.value) for name in ("astro_max_base", "astro_max_fpv")] == [True, True]


def test_a_layered_scene_opens_with_the_scenes_units_up_axis_and_render_recipe(tmp_path):
    """A layered scene opens with the scene's units, up axis and render recipe.

    Given a local scene in metres, Z-up, with a render recipe in its layer data, and an override layer,
    when the run resolves, then the stage it opens for the scene has the scene's metres, Z axis and recipe.
    """
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    scene = tmp_path / "scene.usda"
    scene.write_text(
        "#usda 1.0\n(\n    customLayerData = {\n        dictionary renderSettings = {\n"
        '            bool "rtx:post:lensFlares:enabled" = 1\n        }\n    }\n'
        '    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n\ndef Xform "World"\n{\n}\n'
    )
    layer = tmp_path / "layer.usda"
    layer.write_text("#usda 1.0\n")
    reg = _fpv_reg(_file_asset(tmp_path, "veh.usdz", b"USD-VEH"), _file_asset(tmp_path, "stage.usdz", b"USD-STAGE"))
    launch = LaunchConfig().set_vehicle("black").set_scene(str(scene))
    launch.layer = str(layer)
    stage = Usd.Stage.Open(resolve(launch, reg, fetch=False, cache_dir=tmp_path / "cache").scene_usd_path)

    assert (
        UsdGeom.GetStageMetersPerUnit(stage),
        UsdGeom.GetStageUpAxis(stage),
        dict(stage.GetRootLayer().customLayerData.get("renderSettings", {})),
    ) == (1.0, "Z", {"rtx:post:lensFlares:enabled": True})


# A catalog vehicle entry composes a base vehicle and its layers, #331. Each test writes small real USD
# files and serves them by `file://` URL, so the run opens the composed stage as it would a hosted one.

_BASE_USD = (
    "#usda 1.0\n"
    '(\n    defaultPrim = "veh"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n\n'
    'def Xform "veh"\n{\n    def Xform "body"\n    {\n        custom int probe = 0\n    }\n}\n'
)


def _probe_layer(value: int, prim: str | None = None) -> str:
    """A layer that sets `/veh/body.probe` to *value*, and defines a camera *prim* under the body when named."""
    camera = (
        f'        def Camera "{prim}" (\n            apiSchemas = ["NexusCameraAPI"]\n        )\n'
        "        {\n            int nexus:width = 640\n            int nexus:height = 480\n"
        "            float nexus:rate = 10\n        }\n"
        if prim
        else ""
    )
    return f'#usda 1.0\n\nover "veh"\n{{\n    over "body"\n    {{\n        custom int probe = {value}\n{camera}    }}\n}}\n'


def _usd_asset(tmp_path, name, text):
    return _file_asset(tmp_path, name, text.encode())


def _composed_catalog(tmp_path, **vehicles):
    """A catalog whose vehicles are *vehicles*, each an entry dict, with one scene, `empty`, a real USD file."""
    scene = _usd_asset(
        tmp_path, "scene.usda", '#usda 1.0\n(\n    defaultPrim = "World"\n)\n\ndef Xform "World"\n{\n}\n'
    )
    return Catalog.from_dict({"vehicles": vehicles, "scenes": {"empty": {"usd": scene}}})


def _stage(tmp_path, catalog, vehicle, layer=None):
    """The vehicle stage a run of *vehicle* opens, resolved with fetch into a cache under *tmp_path*."""
    from pxr import Usd

    launch = LaunchConfig().set_vehicle(vehicle).set_scene("empty")
    launch.layer = layer
    resolved = resolve(launch, catalog, fetch=True, cache_dir=tmp_path / "cache")
    return Usd.Stage.Open(resolved.vehicle_usd_path), resolved.tested_config


def test_a_vehicle_entry_names_a_base_and_layers_and_a_run_of_it_flies_the_composition(tmp_path):
    """A vehicle entry names a base by its catalog name and layers by `{name, sha256}`, and a run of it
    flies the composition.

    Given a catalog with a base vehicle and an entry naming it plus a layer that adds a camera prim, when a
    run resolves the entry with fetch, then the vehicle USD the run opens holds the camera with its applied
    schema and every prim of the base.
    """
    pytest.importorskip("pxr")
    catalog = _composed_catalog(
        tmp_path,
        base={"usd": _usd_asset(tmp_path, "base.usda", _BASE_USD)},
        fpv={"base": "base", "layers": [_usd_asset(tmp_path, "camera.usda", _probe_layer(0, "cam"))]},
    )

    stage, _ = _stage(tmp_path, catalog, "fpv")
    cam = stage.GetPrimAtPath("/veh/body/cam")

    assert (
        cam.GetTypeName(),
        "NexusCameraAPI" in cam.GetAppliedSchemas(),
        stage.GetPrimAtPath("/veh/body").IsValid(),
    ) == ("Camera", True, True)


def test_the_first_listed_layer_is_strongest(tmp_path):
    """The first listed layer is strongest.

    Given an entry with two layers that author one attribute to different values, when the run resolves,
    then the stage reads the first layer's value.
    """
    pytest.importorskip("pxr")
    catalog = _composed_catalog(
        tmp_path,
        base={"usd": _usd_asset(tmp_path, "base.usda", _BASE_USD)},
        stacked={
            "base": "base",
            "layers": [
                _usd_asset(tmp_path, "first.usda", _probe_layer(1)),
                _usd_asset(tmp_path, "second.usda", _probe_layer(2)),
            ],
        },
    )

    stage, _ = _stage(tmp_path, catalog, "stacked")

    assert stage.GetAttributeAtPath("/veh/body.probe").Get() == 1


def test_the_receipt_records_the_base_and_each_layer(tmp_path):
    """The receipt records the base and each layer.

    Given a composed entry, when the run resolves, then the receipt carries the base's URL and sha256 and each
    layer's in the entry's order, and `--vehicle <path>` and a flat entry record as today.
    """
    base = _usd_asset(tmp_path, "base.usda", _BASE_USD)
    first = _usd_asset(tmp_path, "first.usda", _probe_layer(1))
    second = _usd_asset(tmp_path, "second.usda", _probe_layer(2))
    catalog = _composed_catalog(tmp_path, base={"usd": base}, stacked={"base": "base", "layers": [first, second]})
    local = tmp_path / "local.usda"
    local.write_text(_BASE_USD)

    def receipt(vehicle):
        return resolve(LaunchConfig().set_vehicle(vehicle).set_scene("empty"), catalog, fetch=False).tested_config

    composed, flat, path = receipt("stacked"), receipt("base"), receipt(str(local))

    assert (
        (composed.vehicle_usd.url, composed.vehicle_usd.sha256),
        [(layer.url, layer.sha256) for layer in composed.vehicle_layers],
        (flat.vehicle_usd.url, flat.vehicle_layers),
        (path.vehicle_usd.url, path.vehicle_layers),
    ) == (
        (base["url"], base["sha256"]),
        [(first["url"], first["sha256"]), (second["url"], second["sha256"])],
        (base["url"], []),
        (local.as_uri(), []),
    )


def test_a_launch_layer_composes_over_the_composed_entry(tmp_path):
    """A launch `--layer` composes over the composed entry.

    Given a composed entry whose layer authors a value and a launch layer that authors it too, when the run
    resolves, then the stage reads the launch layer's value and the receipt records the launch layer beside
    the entry's.
    """
    pytest.importorskip("pxr")
    entry_layer = _usd_asset(tmp_path, "entry.usda", _probe_layer(1))
    catalog = _composed_catalog(
        tmp_path,
        base={"usd": _usd_asset(tmp_path, "base.usda", _BASE_USD)},
        stacked={"base": "base", "layers": [entry_layer]},
    )
    launch_layer = tmp_path / "launch.usda"
    launch_layer.write_text(_probe_layer(9))

    stage, receipt = _stage(tmp_path, catalog, "stacked", layer=str(launch_layer))

    assert (
        stage.GetAttributeAtPath("/veh/body.probe").Get(),
        receipt.layer.sha256,
        [layer.sha256 for layer in receipt.vehicle_layers],
    ) == (9, hashlib.sha256(launch_layer.read_bytes()).hexdigest(), [entry_layer["sha256"]])


def test_a_base_may_itself_be_a_composed_entry(tmp_path):
    """A base can itself be a composed entry.

    Given entry B naming composed entry A as its base plus a layer of its own, when a run of B resolves, then
    the stage holds A's layer's prim and B's, and B's layer wins where both author one value.
    """
    pytest.importorskip("pxr")
    catalog = _composed_catalog(
        tmp_path,
        base={"usd": _usd_asset(tmp_path, "base.usda", _BASE_USD)},
        a={"base": "base", "layers": [_usd_asset(tmp_path, "a.usda", _probe_layer(1, "cam_a"))]},
        b={"base": "a", "layers": [_usd_asset(tmp_path, "b.usda", _probe_layer(2, "cam_b"))]},
    )

    stage, _ = _stage(tmp_path, catalog, "b")

    assert (
        stage.GetPrimAtPath("/veh/body/cam_a").IsValid(),
        stage.GetPrimAtPath("/veh/body/cam_b").IsValid(),
        stage.GetAttributeAtPath("/veh/body.probe").Get(),
    ) == (True, True, 2)


BUNDLED_ASTRO_BASE = (
    "https://d2msnygk1eldx3.cloudfront.net/public/assets/usd/vehicles/"
    "astro_max_base-5b02095101c68559147d72ce1d5301c0d480bdf1fbc00193d6bd6003092fe5e8.usdz"
)

PROJECT_OVER_BUNDLED = """\
assets:
  base: s3://example-bucket/catalog
vehicles:
  payload_vehicle:
    base: astro_max_base
    layers:
      - { name: payload, sha256: abc }
"""


def test_a_projects_entry_names_a_bundled_vehicle_as_its_base(tmp_path, monkeypatch):
    """A project's entry names a bundled vehicle as its base.

    Given a project catalog with its own `assets.base` whose entry names a bundled vehicle as base plus a
    compact layer, when the run resolves, then the base fetches from the bundled catalog's URL and the layer
    from the project's.
    """
    (tmp_path / "nexus.catalog.yaml").write_text(PROJECT_OVER_BUNDLED)
    monkeypatch.chdir(tmp_path)

    tc = resolve(LaunchConfig().set_vehicle("payload_vehicle").set_scene("empty"), fetch=False).tested_config

    assert (tc.vehicle_usd.url, [layer.url for layer in tc.vehicle_layers]) == (
        BUNDLED_ASTRO_BASE,
        ["s3://example-bucket/catalog/assets/usd/layers/payload-abc.usdz"],
    )


def test_a_composed_stage_hashes_the_same_from_any_cache(tmp_path):
    """A composed stage hashes the same from any cache, and differently from its base alone.

    Given one composed entry resolved into two caches, when each root hashes, then the two hashes are equal,
    and the base's file alone hashes to another value.
    """
    pytest.importorskip("pxr")
    from nexus_uav._src.assets import stage_hash

    catalog = _composed_catalog(
        tmp_path,
        base={"usd": _usd_asset(tmp_path, "base.usda", _BASE_USD)},
        fpv={"base": "base", "layers": [_usd_asset(tmp_path, "camera.usda", _probe_layer(0, "cam"))]},
    )
    launch = LaunchConfig().set_vehicle("fpv").set_scene("empty")
    roots = [resolve(launch, catalog, fetch=True, cache_dir=tmp_path / f"cache{i}").vehicle_usd_path for i in (1, 2)]

    hashes = [stage_hash(root) for root in roots]

    assert (hashes[0] == hashes[1], hashes[0] == stage_hash(tmp_path / "base.usda")) == (True, False)


def test_a_layer_whose_bytes_mismatch_its_sha256_fails_like_a_vehicles(tmp_path):
    """A layer whose bytes mismatch its sha256 fails as a vehicle's does.

    Given a composed entry whose layer's hosted bytes differ from its sha256, when the run resolves with
    fetch, then the fetch fails and names the layer.
    """
    layer = {**_usd_asset(tmp_path, "layer.usda", _probe_layer(1)), "sha256": "0" * 64}
    catalog = _composed_catalog(
        tmp_path,
        base={"usd": _usd_asset(tmp_path, "base.usda", _BASE_USD)},
        stacked={"base": "base", "layers": [layer]},
    )
    launch = LaunchConfig().set_vehicle("stacked").set_scene("empty")

    with pytest.raises(ValueError, match="hash mismatch") as e:
        resolve(launch, catalog, fetch=True, cache_dir=tmp_path / "cache")

    assert layer["url"] in str(e.value)


def test_receipt_records_sorted_installed_stack_packages_and_preserves_legacy_receipts():
    """``resolve`` populates sorted installed stack versions, while deserializing a legacy receipt preserves empty packages."""
    from importlib import metadata

    reg = _reg({"url": "https://x/astro.usdz", "sha256": "deadbeef"})
    rl = resolve(LaunchConfig().set_vehicle("black").set_scene("empty"), reg, fetch=False)
    data = json.loads(rl.tested_config.to_json())

    expected_names = ["mujoco-warp", "newton", "nexus-uav", "warp-lang"]
    assert list(data["packages"]) == expected_names
    for pkg in expected_names:
        assert data["packages"][pkg] == metadata.version(pkg)

    # Round-tripping preserves the recorded versions rather than overwriting them.
    custom = dict(data)
    custom["packages"] = {"newton": "0.0.1-test"}
    restored = TestedConfig.model_validate_json(json.dumps(custom))
    assert restored.packages == {"newton": "0.0.1-test"}

    # Loading a historical receipt with no packages field keeps packages empty rather than fabricating reader versions.
    legacy = {k: v for k, v in data.items() if k != "packages"}
    legacy_restored = TestedConfig.model_validate_json(json.dumps(legacy))
    assert legacy_restored.packages == {}


def test_receipt_skips_uninstalled_stack_distributions(monkeypatch):
    """If a tracked distribution isn't installed, ``TestedConfig.packages`` omits it cleanly."""
    from importlib import metadata

    real_version = metadata.version

    def _fake_version(name: str) -> str:
        if name == "mujoco-warp":
            raise metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(metadata, "version", _fake_version)
    reg = _reg({"url": "https://x/astro.usdz", "sha256": "deadbeef"})
    rl = resolve(LaunchConfig().set_vehicle("black").set_scene("empty"), reg, fetch=False)

    assert list(rl.tested_config.packages) == ["newton", "nexus-uav", "warp-lang"]


def test_local_path_layers_and_sibling_usd_references_work_in_place_with_runtime_sha(tmp_path, monkeypatch):
    """Plain-text local ``path:`` layers resolve in place so relative sibling USD references stay valid,
    and their runtime sha256 values land in ``TestedConfig``.
    """
    pytest.importorskip("pxr")
    from pxr import Usd

    proj = tmp_path / "proj"
    (proj / "layers").mkdir(parents=True)
    # A sibling USD file referenced by relative path from the plain-text overlay.
    (proj / "layers" / "cal_values.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "CalData"\n)\ndef Scope "CalData"\n{\n    custom float gain = 1.75\n}\n'
    )
    (proj / "layers" / "cal_overlay.usda").write_text(
        '#usda 1.0\n\nover "veh"\n{\n    def Scope "Cal" (\n        prepend references = @./cal_values.usda@\n    ) {}\n}\n'
    )
    (proj / "veh.usda").write_text(_BASE_USD)
    (proj / "scene.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        "  local_veh:\n"
        "    usd: { path: veh.usda }\n"
        "    px4_airframe: quad_local\n"
        "layers:\n"
        "  calibration:\n"
        "    path: layers/cal_overlay.usda\n"
        "scenes:\n"
        "  local_scene:\n"
        "    usd: { path: scene.usda }\n"
    )
    monkeypatch.chdir(proj)

    launch = LaunchConfig(vehicle="local_veh", scene="local_scene", layers=["calibration"])
    rl = resolve(launch, fetch=True, cache_dir=tmp_path / "cache")

    stage = Usd.Stage.Open(rl.vehicle_usd_path)
    assert stage.GetAttributeAtPath("/veh/Cal.gain").Get() == pytest.approx(1.75)
    expected_cal_sha = hashlib.sha256((proj / "layers" / "cal_overlay.usda").read_bytes()).hexdigest()
    assert [layer.sha256 for layer in rl.tested_config.layers] == [expected_cal_sha]
    assert rl.tested_config.vehicle_metadata == {"px4_airframe": "quad_local"}


def test_repeatable_layers_and_payload_reference_mounts_compose_orthogonally_with_scene(tmp_path, monkeypatch):
    """Repeatable ``--layer`` / ``Sim(layers=...)`` stacks strongest-first; mounted payloads attach to
    distinct vehicles' mount prims without affecting the scene, while sublayers apply to both.
    """
    pytest.importorskip("pxr")
    from pxr import Usd

    proj = tmp_path / "proj"
    (proj / "layers").mkdir(parents=True)
    (proj / "veh_a.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "alpha"\n)\ndef Xform "alpha"\n{\n    def Xform "body"\n    {\n'
        '        custom int probe = 0\n        def Xform "PayloadMount" {}\n    }\n}\n'
    )
    (proj / "veh_b.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "beta"\n)\ndef Xform "beta"\n{\n    def Scope "Geom"\n    {\n'
        '        def Xform "PayloadMount" {}\n    }\n}\n'
    )
    (proj / "layers" / "pod.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod"\n{\n    custom int pod_ver = 1\n}\n'
    )
    (proj / "layers" / "sub_strong.usda").write_text(
        '#usda 1.0\n\nover "alpha"\n{\n    over "body"\n    {\n        custom int probe = 10\n    }\n}\n\n'
        'over "World"\n{\n    custom int scene_tag = 42\n}\n'
    )
    (proj / "layers" / "sub_weak.usda").write_text(
        '#usda 1.0\n\nover "alpha"\n{\n    over "body"\n    {\n        custom int probe = 5\n    }\n}\n'
    )
    (proj / "scene.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        "  alpha:\n"
        "    usd: { path: veh_a.usda }\n"
        "  beta:\n"
        "    usd: { path: veh_b.usda }\n"
        "layers:\n"
        "  pod:\n"
        "    path: layers/pod.usda\n"
        "    mount: PayloadMount\n"
        "  strong:\n"
        "    path: layers/sub_strong.usda\n"
        "  weak:\n"
        "    path: layers/sub_weak.usda\n"
        "scenes:\n"
        "  flat:\n"
        "    usd: { path: scene.usda }\n"
    )
    monkeypatch.chdir(proj)

    # First listed launch layer is strongest (`strong` beats `weak`); `pod` mounts onto vehicle only.
    rl_a = resolve(
        LaunchConfig(vehicle="alpha", scene="flat", layers=["strong", "weak", "pod"]),
        fetch=True,
        cache_dir=tmp_path / "cache",
    )
    stage_a = Usd.Stage.Open(rl_a.vehicle_usd_path)
    scene_a = Usd.Stage.Open(rl_a.scene_usd_path)
    assert stage_a.GetAttributeAtPath("/alpha/body.probe").Get() == 10
    assert stage_a.GetAttributeAtPath("/alpha/body/PayloadMount/Pod.pod_ver").Get() == 1
    assert scene_a.GetAttributeAtPath("/World.scene_tag").Get() == 42

    # Same `pod` layer mounts cleanly onto `beta` despite its distinct root prim hierarchy.
    rl_b = resolve(
        LaunchConfig(vehicle="beta", scene="flat", layers=["pod"]),
        fetch=True,
        cache_dir=tmp_path / "cache",
    )
    stage_b = Usd.Stage.Open(rl_b.vehicle_usd_path)
    assert stage_b.GetAttributeAtPath("/beta/Geom/PayloadMount/Pod.pod_ver").Get() == 1

    # LaunchConfig rejects passing both singular `layer` and plural `layers`.
    with pytest.raises(ValueError, match="not both"):
        LaunchConfig(vehicle="alpha", scene="flat", layer="strong", layers=["weak"])


def test_preset_resolution_and_cli_sim_override_precedence(tmp_path, monkeypatch):
    """Named ``presets:`` merge runtime, output, peers, and layers with strict ``preset < command-line or Sim`` precedence."""
    from nexus_uav._src.api.args import sim_argparser
    from nexus_uav._src.api.sim import Sim

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "veh.usda").write_text(_BASE_USD)
    (proj / "preset_layer.usda").write_text(_probe_layer(3))
    (proj / "cli_layer.usda").write_text(_probe_layer(9))
    (proj / "scene.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        "  v:\n"
        "    usd: { path: veh.usda }\n"
        "layers:\n"
        "  preset_l:\n"
        "    path: preset_layer.usda\n"
        "  cli_l:\n"
        "    path: cli_layer.usda\n"
        "scenes:\n"
        "  s:\n"
        "    usd: { path: scene.usda }\n"
        "presets:\n"
        "  bench:\n"
        "    description: Bench test\n"
        "    layers: [preset_l]\n"
        "    peers:\n"
        "      px4_sitl: { ref: example/px4@1111111 }\n"
        "    runtime:\n"
        "      device: cpu\n"
        "      rtf: 1.0\n"
        "      max_steps: 250\n"
        "      seed: 7\n"
        "    output:\n"
        "      view: true\n"
    )
    monkeypatch.chdir(proj)

    # Preset alone applies all bundled settings.
    rl_preset = resolve(LaunchConfig(vehicle="v", scene="s", preset="bench"), fetch=False)
    assert rl_preset.tested_config.preset == "bench"
    assert rl_preset.tested_config.runtime.device == "cpu"
    assert rl_preset.tested_config.runtime.rtf == 1.0
    assert rl_preset.tested_config.runtime.max_steps == 250
    assert rl_preset.tested_config.runtime.seed == 7
    assert rl_preset.effective_output.view is True
    assert rl_preset.effective_peers == {}
    assert rl_preset.preset_peer_pins == {"px4_sitl": "example/px4@1111111"}
    assert [layer.filename for layer in rl_preset.tested_config.layers] == ["preset_layer.usda"]

    # Command-line flags parsed through sim_argparser + Sim.from_args override only explicitly passed fields.
    parser = sim_argparser()
    args = parser.parse_args(
        [
            "--vehicle",
            "v",
            "--scene",
            "s",
            "--preset",
            "bench",
            "--rtf",
            "0.0",
            "--log",
            "--layer",
            "cli_l",
            "--peer",
            "px4_sitl=example/px4@2222222",
        ]
    )
    sim = Sim.from_args(args)
    rl_cli = resolve(sim._launch, fetch=False)
    assert rl_cli.tested_config.runtime.rtf == 0.0  # overridden by command-line flag
    assert rl_cli.tested_config.runtime.max_steps == 250  # inherited from preset
    assert rl_cli.tested_config.runtime.seed == 7  # inherited from preset
    assert rl_cli.effective_output.log is True and rl_cli.effective_output.view is False  # --log overrides preset view
    assert rl_cli.effective_peers == {"px4_sitl": "example/px4@2222222"}
    assert [layer.filename for layer in rl_cli.tested_config.layers] == ["cli_layer.usda", "preset_layer.usda"]

    # Sim(...) kwargs also preserve preset defaults when omitted and override when explicit.
    sim_py = Sim("v", scene="s", preset="bench", max_steps=10, layers=["cli_l"])
    rl_py = resolve(sim_py._launch, fetch=False)
    assert rl_py.tested_config.runtime.max_steps == 10
    assert rl_py.tested_config.runtime.rtf == 1.0
    assert rl_py.effective_output.view is True

    # Unknown preset fails cleanly listing known presets.
    with pytest.raises(Exception, match=r"unknown preset 'nope'.*bench"):
        resolve(LaunchConfig(vehicle="v", scene="s", preset="nope"), fetch=False)


def test_cli_preset_only_invocation_applies_preset_defaults_without_extra_flags(tmp_path, monkeypatch):
    """``nexus run --vehicle quad --scene empty --preset px4_interactive`` applies preset ``rtf`` and ``view``."""
    import importlib

    from nexus_uav._src.api.args import sim_argparser
    from nexus_uav._src.api.sim import Sim

    cli = importlib.import_module("nexus_uav._src.cli.main")
    monkeypatch.chdir(tmp_path)

    parser, _ = cli._build_parser()
    cli_args = parser.parse_args(["run", "--vehicle", "quad", "--scene", "empty", "--preset", "px4_interactive"])
    assert cli_args._explicit_args == set()
    cli_rl = resolve(Sim.from_args(cli_args)._launch, fetch=False)
    assert cli_rl.tested_config.runtime.rtf == 1.0
    assert cli_rl.effective_output.view is True

    sim_args = sim_argparser().parse_args(["--vehicle", "quad", "--scene", "empty", "--preset", "px4_interactive"])
    assert sim_args._explicit_args == set()
    sim_rl = resolve(Sim.from_args(sim_args)._launch, fetch=False)
    assert sim_rl.tested_config.runtime.rtf == 1.0
    assert sim_rl.effective_output.view is True


def test_sim_from_args_layer_override_replaces_parsed_layer_without_conflict():
    """``Sim.from_args(args, layer=...)`` and ``Sim.from_args(args, layers=...)`` cleanly replace parsed layers."""
    import argparse

    from nexus_uav._src.api.args import sim_argparser
    from nexus_uav._src.api.sim import Sim

    parsed = sim_argparser().parse_args(["--vehicle", "quad", "--scene", "empty", "--layer", "first.usda"])
    sim_single = Sim.from_args(parsed, layer="second.usda")
    assert sim_single._launch.effective_layers() == ["second.usda"]

    ns = argparse.Namespace(vehicle="quad", scene="empty", layer="first.usda")
    sim_multi = Sim.from_args(ns, layers=["a.usda", "b.usda"])
    assert sim_multi._launch.effective_layers() == ["a.usda", "b.usda"]


def test_preset_exchange_timeout_null_merges_via_runtime_validation(tmp_path, monkeypatch):
    """A preset with ``exchange_timeout: null`` merges to ``None`` through full ``Runtime`` validation."""
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n  debugger:\n    runtime:\n      exchange_timeout: null\n      rtf: 1.0\n"
    )
    monkeypatch.chdir(proj)
    rl = resolve(LaunchConfig(vehicle="quad", scene="empty", preset="debugger"), fetch=False)
    assert rl.tested_config.runtime.exchange_timeout is None
    assert rl.tested_config.runtime.rtf == 1.0


def test_editing_sibling_usd_dependency_changes_recorded_receipt_digest(tmp_path, monkeypatch):
    """Editing a sibling ``.usda`` referenced by a local ``path:`` layer changes ``TestedConfig`` dependency hashes."""
    pytest.importorskip("pxr")

    proj = tmp_path / "proj"
    (proj / "layers").mkdir(parents=True)
    sibling = proj / "layers" / "cal_values.usda"
    sibling.write_text(
        '#usda 1.0\n(\n    defaultPrim = "CalData"\n)\ndef Scope "CalData"\n{\n    custom float gain = 1.0\n}\n'
    )
    (proj / "layers" / "cal_overlay.usda").write_text(
        '#usda 1.0\n\nover "veh"\n{\n    def Scope "Cal" (\n        prepend references = @./cal_values.usda@\n    ) {}\n}\n'
    )
    (proj / "veh.usda").write_text(_BASE_USD)
    (proj / "scene.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n  v:\n    usd: { path: veh.usda }\n"
        "layers:\n  cal:\n    path: layers/cal_overlay.usda\n"
        "scenes:\n  s:\n    usd: { path: scene.usda }\n"
    )
    monkeypatch.chdir(proj)

    first = resolve(LaunchConfig(vehicle="v", scene="s", layers=["cal"]), fetch=True, cache_dir=tmp_path / "cache")
    first_dep = first.tested_config.layers[0].dependencies["cal_values.usda"]
    assert first_dep == hashlib.sha256(sibling.read_bytes()).hexdigest()

    # Sibling-only edit (cal_overlay.usda bytes stay the same): receipt dependency hash changes.
    sibling.write_text(
        '#usda 1.0\n(\n    defaultPrim = "CalData"\n)\ndef Scope "CalData"\n{\n    custom float gain = 2.5\n}\n'
    )
    second = resolve(LaunchConfig(vehicle="v", scene="s", layers=["cal"]), fetch=True, cache_dir=tmp_path / "cache")
    second_dep = second.tested_config.layers[0].dependencies["cal_values.usda"]
    assert second_dep == hashlib.sha256(sibling.read_bytes()).hexdigest()
    assert second_dep != first_dep
    assert second.tested_config.to_json() != first.tested_config.to_json()


def test_catalog_source_rejects_legacy_package_kind():
    """``CatalogSource`` rejects legacy ``kind: 'package'`` without compatibility coercion."""
    from pydantic import ValidationError

    from nexus_uav._src.config.catalog import CatalogSource

    with pytest.raises(ValidationError):
        CatalogSource.model_validate({"kind": "package", "name": "acme"})

    reg = _reg({"url": "https://x/astro.usdz", "sha256": "deadbeef"})
    rl = resolve(LaunchConfig().set_vehicle("black").set_scene("empty"), reg, fetch=False)
    raw = json.loads(rl.tested_config.to_json())
    raw["catalogs"] = [{"kind": "package", "name": "legacy-drones", "path": "/tmp/nexus.catalog.yaml"}]
    with pytest.raises(ValidationError):
        TestedConfig.model_validate_json(json.dumps(raw))


def test_sim_from_args_preserves_set_defaults_and_post_parse_mutations_over_preset(tmp_path, monkeypatch):
    """``parser.set_defaults(...)`` and post-parse ``args`` mutations override preset values in ``Sim.from_args``."""
    from nexus_uav._src.api.args import sim_argparser
    from nexus_uav._src.api.sim import Sim

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "presets:\n"
        "  interactive:\n"
        "    runtime: { rtf: 1.0, max_steps: 200, clean: true, exchange_timeout: 5.0 }\n"
        "    output: { view: true }\n"
    )
    monkeypatch.chdir(proj)
    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")

    # 1. parser.set_defaults overrides preset values, even when matching the stock default (rtf=0.0, clean=False).
    parser = sim_argparser()
    parser.set_defaults(rtf=0.0, clean=False)
    args = parser.parse_args(["--vehicle", "quad", "--scene", "empty", "--preset", "interactive"])
    sim_defaults = Sim.from_args(args)
    rl_defaults = resolve(sim_defaults._launch, fetch=False)
    assert rl_defaults.tested_config.runtime.rtf == 0.0
    assert rl_defaults.tested_config.runtime.clean is False
    # Untouched preset fields still apply.
    assert rl_defaults.tested_config.runtime.max_steps == 200
    assert rl_defaults.effective_output.view is True

    # 2. Post-parse namespace mutations override preset values while untouched preset fields still apply.
    args_mut = sim_argparser().parse_args(["--vehicle", "quad", "--scene", "empty", "--preset", "interactive"])
    args_mut.max_steps = 500
    args_mut.rtf = 2.5
    args_mut.exchange_timeout = None
    sim_mut = Sim.from_args(args_mut)
    rl_mut = resolve(sim_mut._launch, fetch=False)
    assert rl_mut.tested_config.runtime.max_steps == 500
    assert rl_mut.tested_config.runtime.rtf == 2.5
    assert rl_mut.tested_config.runtime.exchange_timeout is None
    assert rl_mut.tested_config.runtime.clean is True
    assert rl_mut.effective_output.view is True

    # 3. Post-parse assignments equal to stock defaults (clean=False, view=False, rtf=0.0) still override presets.
    args_eq = sim_argparser().parse_args(["--vehicle", "quad", "--scene", "empty", "--preset", "interactive"])
    args_eq.clean = False
    args_eq.view = False
    args_eq.rtf = 0.0
    sim_eq = Sim.from_args(args_eq)
    rl_eq = resolve(sim_eq._launch, fetch=False)
    assert rl_eq.tested_config.runtime.clean is False
    assert rl_eq.effective_output.view is False
    assert rl_eq.tested_config.runtime.rtf == 0.0
    assert rl_eq.tested_config.runtime.max_steps == 200


def test_materialize_detects_newly_created_local_usd_dependency_when_initial_map_was_empty(tmp_path):
    """Creating an earlier-missing local USD dependency after ``load_catalog`` fails ``_materialize_asset``."""
    pytest.importorskip("pxr")
    from nexus_uav._src.config.catalog import load_catalog

    proj = tmp_path / "proj"
    proj.mkdir()
    overlay = proj / "overlay.usda"
    overlay.write_text(
        '#usda 1.0\n\nover "veh"\n{\n    def Scope "Cal" (prepend references = @./calibration.usda@) {}\n}\n'
    )
    (proj / "veh.usda").write_text(_BASE_USD)
    (proj / "scene.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    cat_path = proj / "nexus.catalog.yaml"
    cat_path.write_text(
        "vehicles:\n  v:\n    usd: { path: veh.usda }\n"
        "layers:\n  cal:\n    path: overlay.usda\n"
        "scenes:\n  s:\n    usd: { path: scene.usda }\n"
    )

    loaded = load_catalog(cat_path)
    assert loaded.layers["cal"].usd.dependencies == {}

    # Create the missing referenced file on disk before materializing the loaded catalog.
    (proj / "calibration.usda").write_text('#usda 1.0\n(\n    defaultPrim = "Cal"\n)\ndef Scope "Cal" {}\n')
    with pytest.raises(ValueError, match="asset dependency hash mismatch"):
        resolve(
            LaunchConfig(vehicle="v", scene="s", layers=["cal"]), catalog=loaded, fetch=True, cache_dir=tmp_path / "c"
        )


def test_resolve_deduplicates_identical_ordinary_sublayers_keeping_strongest_occurrence(tmp_path):
    """Repeating an ordinary sublayer across launch, preset, and vehicle keeps the strongest occurrence cleanly."""
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd

    from nexus_uav._src.config.catalog import load_catalog

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "veh.usda").write_text(_BASE_USD)
    (proj / "scene.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    (proj / "cal.usda").write_text(_probe_layer(10))
    (proj / "strong_veh.usda").write_text(_probe_layer(2))
    cat_path = proj / "nexus.catalog.yaml"
    cat_path.write_text(
        "layers:\n"
        "  cal:\n    path: cal.usda\n"
        "  strong_veh:\n    path: strong_veh.usda\n"
        "vehicles:\n"
        "  base_v:\n    usd: { path: veh.usda }\n"
        "  v:\n    base: base_v\n    layers: [strong_veh, cal]\n"
        "scenes:\n"
        "  s:\n    usd: { path: scene.usda }\n"
        "presets:\n"
        "  with_cal:\n    layers: [cal]\n"
    )

    loaded = load_catalog(cat_path)
    resolved = resolve(
        LaunchConfig(vehicle="v", scene="s", preset="with_cal", layers=["cal"]),
        catalog=loaded,
        fetch=True,
        cache_dir=tmp_path / "cache",
    )
    assert resolved.vehicle_usd_path is not None
    root_layer = Sdf.Layer.FindOrOpen(resolved.vehicle_usd_path)
    sublayers = list(root_layer.subLayerPaths)
    assert len(sublayers) == len(set(sublayers))
    # Launch/preset occurrence of 'cal' stays strongest over 'strong_veh', so probe resolves to 10.
    stage = Usd.Stage.Open(resolved.vehicle_usd_path)
    assert stage.GetAttributeAtPath("/veh/body.probe").Get() == 10


def test_explicit_path_layer_is_never_hijacked_by_catalog_layer_of_same_name(tmp_path, monkeypatch):
    """Explicit ``Path`` layers and path-like strings resolve local files even when a named layer shares the basename."""
    from pathlib import Path

    from nexus_uav._src.api.sim import Sim

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "veh.usda").write_text(_BASE_USD)
    (proj / "scene.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    cat_layer = proj / "catalog_layer.usda"
    cat_layer.write_text(_probe_layer(1))
    local_layer = proj / "local_name"
    local_layer.write_text(_probe_layer(2))
    cat_path = proj / "nexus.catalog.yaml"
    cat_path.write_text(
        "vehicles:\n  v:\n    usd: { path: veh.usda }\n"
        "layers:\n  local_name:\n    usd: { path: catalog_layer.usda }\n"
        "scenes:\n  s:\n    usd: { path: scene.usda }\n"
    )
    monkeypatch.chdir(proj)

    local_sha = hashlib.sha256(local_layer.read_bytes()).hexdigest()
    cat_sha = hashlib.sha256(cat_layer.read_bytes()).hexdigest()
    assert local_sha != cat_sha

    sim_plural_path = Sim("v", scene="s", layers=[Path("local_name")], catalog=str(cat_path))
    rl_plural = resolve(sim_plural_path._launch, fetch=False)
    assert rl_plural.tested_config.layers[0].sha256 == local_sha

    sim_singular_path = Sim("v", scene="s", layer=Path("local_name"), catalog=str(cat_path))
    rl_singular = resolve(sim_singular_path._launch, fetch=False)
    assert rl_singular.tested_config.layers[0].sha256 == local_sha

    rl_dot_slash = resolve(
        LaunchConfig(vehicle="v", scene="s", layer="./local_name", catalog=str(cat_path)), fetch=False
    )
    assert rl_dot_slash.tested_config.layers[0].sha256 == local_sha

    sim_catalog_name = Sim("v", scene="s", layer="local_name", catalog=str(cat_path))
    rl_catalog = resolve(sim_catalog_name._launch, fetch=False)
    assert rl_catalog.tested_config.layers[0].sha256 == cat_sha


def test_repeatable_cli_layer_flags_compose_in_order_and_record_all_hashes(tmp_path, monkeypatch):
    """Repeatable ``--layer`` flags compose strongest-first through ``Sim.from_args`` and record every sha256."""
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.api.args import sim_argparser
    from nexus_uav._src.api.sim import Sim

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "veh.usda").write_text(_BASE_USD)
    (proj / "scene.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    first = proj / "first.usda"
    first.write_text(
        '#usda 1.0\nover "veh"\n{\n    over "body"\n    {\n        custom int shared = 10\n        custom int only_first = 1\n    }\n}\n'
    )
    second = proj / "second.usda"
    second.write_text(
        '#usda 1.0\nover "veh"\n{\n    over "body"\n    {\n        custom int shared = 20\n        custom int only_second = 2\n    }\n}\n'
    )
    cat_path = proj / "nexus.catalog.yaml"
    cat_path.write_text(
        "vehicles:\n  v:\n    usd: { path: veh.usda }\n"
        "layers:\n"
        "  first:\n    usd: { path: first.usda }\n"
        "  second:\n    usd: { path: second.usda }\n"
        "scenes:\n  s:\n    usd: { path: scene.usda }\n"
    )
    monkeypatch.chdir(proj)

    args = sim_argparser().parse_args(["--vehicle", "v", "--scene", "s", "--layer", "first", "--layer", "second"])
    assert args.layer == ["first", "second"]
    sim = Sim.from_args(args)
    rl = resolve(sim._launch, cache_dir=tmp_path / "cache")
    assert [layer.sha256 for layer in rl.tested_config.layers] == [
        hashlib.sha256(first.read_bytes()).hexdigest(),
        hashlib.sha256(second.read_bytes()).hexdigest(),
    ]
    assert rl.vehicle_usd_path is not None
    stage = Usd.Stage.Open(rl.vehicle_usd_path, Usd.Stage.LoadAll)
    assert stage.GetAttributeAtPath("/veh/body.shared").Get() == 10
    assert stage.GetAttributeAtPath("/veh/body.only_first").Get() == 1
    assert stage.GetAttributeAtPath("/veh/body.only_second").Get() == 2


def test_scalar_layers_rejected_with_type_error_and_from_args_accepts_pathlike_layer(tmp_path, monkeypatch):
    """Scalar ``layers=`` raises ``TypeError`` across ``Sim``, ``rollout_open_loop``, and ``px4.replay``, while ``Sim.from_args`` accepts ``Path``."""
    import argparse
    from pathlib import Path

    import numpy as np

    import nexus_uav as nx
    from nexus_uav import px4 as px4_api
    from nexus_uav._src.api.sim import Sim

    for bad_layers in ("calibration", Path("calibration.usda"), b"calibration"):
        with pytest.raises(TypeError, match="layers"):
            Sim("quad", scene="empty", layers=bad_layers)  # type: ignore[arg-type]

        init = nx.RolloutState(
            position=np.zeros((1, 3), dtype=np.float32),
            orientation=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            linear_velocity=np.zeros((1, 3), dtype=np.float32),
            angular_velocity=np.zeros((1, 3), dtype=np.float32),
        )
        with pytest.raises(TypeError, match="layers"):
            nx.rollout_open_loop("quad", init, np.zeros((2, 4), dtype=np.float32), layers=bad_layers)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="layers"):
            px4_api.replay(tmp_path / "missing.ulg", "quad", scene="empty", layers=bad_layers)

    monkeypatch.chdir(tmp_path)
    cal = tmp_path / "calibration.usda"
    cal.write_text("#usda 1.0\n")
    ns = argparse.Namespace(vehicle="quad", scene="empty", layer=Path("calibration.usda"))
    sim = Sim.from_args(ns)
    assert sim._launch.layer == str(cal.resolve())
    assert sim._launch.layers == []


def test_resolve_fetch_false_returns_none_paths_when_any_requested_layer_is_remote(tmp_path):
    """Offline ``resolve(..., fetch=False)`` returns ``None`` instead of an uncomposed base when a requested layer is remote."""
    pytest.importorskip("pxr")

    proj = tmp_path / "proj"
    proj.mkdir()
    veh = proj / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    scn = proj / "scene.usda"
    scn.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    cal = proj / "cal.usda"
    cal.write_text('#usda 1.0\nover "veh"\n{\n    custom int cal = 1\n}\n')

    cat = proj / "nexus.catalog.yaml"
    cat.write_text(
        "vehicles:\n"
        "  v:\n"
        "    usd: { path: veh.usda }\n"
        "scenes:\n"
        "  s:\n"
        "    usd: { path: scene.usda }\n"
        "layers:\n"
        "  cal:\n"
        "    path: cal.usda\n"
        "  hosted_payload:\n"
        "    url: https://example.invalid/pod.usdz\n"
        f"    sha256: {'a' * 64}\n"
        "    mount: /veh/Mount\n"
        "  hosted_sublayer:\n"
        "    url: https://example.invalid/override.usda\n"
        f"    sha256: {'b' * 64}\n"
    )

    # Local overlay + remote mounted payload: vehicle path is None offline, scene composes the local sublayer.
    rl_payload = resolve(
        LaunchConfig(vehicle="v", scene="s", catalog=str(cat), layers=["cal", "hosted_payload"]),
        fetch=False,
        cache_dir=tmp_path / "cache1",
    )
    assert len(rl_payload.tested_config.layers) == 2
    assert rl_payload.vehicle_usd_path is None
    assert rl_payload.scene_usd_path is not None

    # Local overlay + remote ordinary sublayer: both vehicle and scene paths stay None offline.
    rl_sub = resolve(
        LaunchConfig(vehicle="v", scene="s", catalog=str(cat), layers=["cal", "hosted_sublayer"]),
        fetch=False,
        cache_dir=tmp_path / "cache2",
    )
    assert len(rl_sub.tested_config.layers) == 2
    assert rl_sub.vehicle_usd_path is None
    assert rl_sub.scene_usd_path is None

    # Local-only overlay still composes both paths offline.
    rl_local = resolve(
        LaunchConfig(vehicle="v", scene="s", catalog=str(cat), layers=["cal"]),
        fetch=False,
        cache_dir=tmp_path / "cache3",
    )
    assert rl_local.vehicle_usd_path is not None
    assert rl_local.scene_usd_path is not None


def test_resolve_fetch_false_verifies_local_base_vehicle_and_scene_integrity(tmp_path):
    """Offline ``resolve(..., fetch=False)`` still checks local base vehicle, referenced dependency, and scene hashes."""
    pytest.importorskip("pxr")
    from nexus_uav._src.config import load_catalog
    from nexus_uav._src.core.errors import AssetValueError

    proj = tmp_path / "proj"
    proj.mkdir()
    part = proj / "part.usda"
    part_orig = '#usda 1.0\n(\n    defaultPrim = "Part"\n)\ndef Xform "Part"\n{\n    custom int v = 1\n}\n'
    part.write_text(part_orig)
    veh = proj / "veh.usda"
    veh.write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n{\n'
        '    def Xform "Part" (\n        prepend references = @./part.usda@\n    ) {}\n'
        "}\n"
    )
    scn = proj / "scene.usda"
    scn_orig = '#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n'
    scn.write_text(scn_orig)
    cal = proj / "cal.usda"
    cal.write_text('#usda 1.0\nover "veh"\n{\n    custom int cal = 1\n}\n')
    cat = proj / "nexus.catalog.yaml"
    cat.write_text(
        "vehicles:\n  v:\n    usd: { path: veh.usda }\n"
        "scenes:\n  s:\n    usd: { path: scene.usda }\n"
        "layers:\n  cal:\n    path: cal.usda\n"
    )

    loaded = load_catalog(cat)
    launch = LaunchConfig(vehicle="v", scene="s", layers=["cal"])

    # Editing a referenced dependency of the local base vehicle fails integrity checks even with fetch=False.
    part.write_text(part_orig.replace("v = 1", "v = 2"))
    with pytest.raises(AssetValueError, match="dependency"):
        resolve(launch, catalog=loaded, fetch=False, cache_dir=tmp_path / "cache1")
    part.write_text(part_orig)

    # Editing the local base scene file fails integrity checks even with fetch=False.
    scn.write_text(scn_orig.replace("World", "Tampered"))
    with pytest.raises(AssetValueError, match="hash mismatch"):
        resolve(launch, catalog=loaded, fetch=False, cache_dir=tmp_path / "cache2")


def test_resolve_fetch_false_verifies_local_layers_when_bases_are_remote(tmp_path):
    """Offline ``resolve(..., fetch=False)`` checks selected local layers and their references even with remote bases."""
    pytest.importorskip("pxr")
    from nexus_uav._src.config import load_catalog
    from nexus_uav._src.core.errors import AssetValueError

    proj = tmp_path / "proj"
    proj.mkdir()
    coeff = proj / "coeff.usda"
    coeff_orig = '#usda 1.0\n(\n    defaultPrim = "Coeff"\n)\ndef Xform "Coeff"\n{\n    custom int k = 1\n}\n'
    coeff.write_text(coeff_orig)
    cal = proj / "cal.usda"
    cal_orig = (
        '#usda 1.0\nover "quad"\n{\n    def Xform "Cal" (\n        prepend references = @./coeff.usda@\n    ) {}\n}\n'
    )
    cal.write_text(cal_orig)
    cat = proj / "nexus.catalog.yaml"
    cat.write_text("layers:\n  cal:\n    path: cal.usda\n")

    loaded = load_catalog(cat)
    launch = LaunchConfig(vehicle="quad", scene="empty", layers=["cal"])

    # Unmodified local layer resolves offline with remote bundled bases unmaterialized.
    rl_ok = resolve(launch, catalog=loaded, fetch=False, cache_dir=tmp_path / "cache_ok")
    assert rl_ok.vehicle_usd_path is None and rl_ok.scene_usd_path is None

    # Editing a file referenced by the local layer fails even though both bundled bases are None offline.
    coeff.write_text(coeff_orig.replace("k = 1", "k = 2"))
    with pytest.raises(AssetValueError, match="dependency"):
        resolve(launch, catalog=loaded, fetch=False, cache_dir=tmp_path / "cache_dep")
    coeff.write_text(coeff_orig)

    # Editing the local layer file itself also fails integrity checks offline.
    cal.write_text(cal_orig + "// tampered\n")
    with pytest.raises(AssetValueError, match="hash mismatch"):
        resolve(launch, catalog=loaded, fetch=False, cache_dir=tmp_path / "cache_cal")
