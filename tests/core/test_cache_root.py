"""Tests for cache root resolution precedence in :func:`nexus_uav._src.core.cache_root.cache_root`."""

from __future__ import annotations

from pathlib import Path

from nexus_uav._src.core.cache_root import cache_root


def test_cache_root_prefers_nexus_cache_dir_over_xdg_and_home(monkeypatch, tmp_path):
    """``$NEXUS_CACHE_DIR`` wins over ``$XDG_CACHE_HOME`` and the user's home folder."""
    nexus_dir = tmp_path / "custom-nexus"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(nexus_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert cache_root() == nexus_dir.absolute()


def test_cache_root_uses_xdg_cache_home_when_nexus_cache_dir_unset(monkeypatch, tmp_path):
    """``$XDG_CACHE_HOME/nexus`` wins over ``~/.cache/nexus`` when ``$NEXUS_CACHE_DIR`` is unset."""
    xdg_dir = tmp_path / "xdg"
    monkeypatch.delenv("NEXUS_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    assert cache_root() == xdg_dir.absolute() / "nexus"


def test_cache_root_falls_back_to_home_dot_cache_nexus(monkeypatch, tmp_path):
    """Falls back to ``~/.cache/nexus`` when neither ``$NEXUS_CACHE_DIR`` nor ``$XDG_CACHE_HOME`` holds a value."""
    home_dir = tmp_path / "home"
    monkeypatch.delenv("NEXUS_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(home_dir))

    assert cache_root() == Path(home_dir) / ".cache" / "nexus"


def test_cache_root_resolves_relative_env_var_against_cwd(monkeypatch, tmp_path):
    """A relative ``$NEXUS_CACHE_DIR`` resolves to an absolute path under the current working directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEXUS_CACHE_DIR", "rel-cache")

    assert cache_root() == (tmp_path / "rel-cache").absolute()
