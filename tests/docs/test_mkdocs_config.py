"""MkDocs site configuration guards."""

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


class _MkDocsLoader(yaml.SafeLoader):
    """YAML safe loader ignoring MkDocs custom tags."""


_MkDocsLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda *_: None)
_MkDocsLoader.add_multi_constructor("!", lambda *_: None)


def test_mkdocs_edit_uri_targets_main_branch() -> None:
    """The site config sets `edit_uri` to the `main` branch instead of the `master` default."""
    cfg = yaml.load((REPO / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_MkDocsLoader) or {}
    assert cfg.get("edit_uri") == "edit/main/docs/"


def test_vehicle_previews_resolve_cloudfront_glbs_for_all_bundled_vehicles() -> None:
    """``docs/hooks/vehicle_previews.py`` resolves CloudFront ``.glb`` targets for every bundled vehicle."""
    import importlib.util

    hook_path = REPO / "docs" / "hooks" / "vehicle_previews.py"
    spec = importlib.util.spec_from_file_location("vehicle_previews", hook_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    targets = mod._glb_targets()
    for name in ("quad", "astro_max_base", "astro_max_fpv"):
        assert name in targets, f"missing preview target for {name}"
        url, basename = targets[name]
        assert url.startswith("https://d2msnygk1eldx3.cloudfront.net/public/assets/usd/vehicles/")
        assert url.endswith(".glb")
        assert basename == f"{name}-{basename.removeprefix(f'{name}-')}" and basename.endswith(".glb")
