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
