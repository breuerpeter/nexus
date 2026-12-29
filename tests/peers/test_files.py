"""Tests for ``run_files`` dependency collection across sublayers, references, payloads, and variant specs."""

from __future__ import annotations

import pytest

pytest.importorskip("pxr")

from nexus_uav._src.peers.files import run_files


def test_run_files_collects_sublayers_references_payloads_and_variant_specs(tmp_path):
    """``run_files`` returns every local Universal Scene Description (USD) file reached through composition."""
    sub = tmp_path / "sub.usda"
    sub.write_text('#usda 1.0\n\nover "Root" {}\n')
    pay = tmp_path / "pay.usda"
    pay.write_text('#usda 1.0\n(\n    defaultPrim = "Pay"\n)\ndef Xform "Pay" {}\n')
    var_ref = tmp_path / "var_ref.usda"
    var_ref.write_text('#usda 1.0\n(\n    defaultPrim = "VarRef"\n)\ndef Xform "VarRef" {}\n')
    root = tmp_path / "root.usda"
    root.write_text(
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "Root"\n'
        "    subLayers = [@./sub.usda@]\n"
        ")\n"
        'def Xform "Root" (\n'
        '    variants = { string cfg = "a" }\n'
        '    prepend variantSets = "cfg"\n'
        ")\n"
        "{\n"
        '    def Xform "PayloadSlot" (\n'
        "        prepend payload = @./pay.usda@\n"
        "    ) {}\n"
        '    variantSet "cfg" = {\n'
        '        "a" (\n'
        "            prepend references = @./var_ref.usda@\n"
        "        ) {}\n"
        "    }\n"
        "}\n"
    )

    found = {str(p) for p in run_files(root)}
    assert {str(root), str(sub), str(pay), str(var_ref)}.issubset(found)


def test_run_files_resolves_ar_search_paths_and_skips_missing_and_package_internal_paths(tmp_path):
    """``run_files`` resolves ``Ar`` search-path references and omits missing files or ``.usdz[...]`` identifiers."""
    from pathlib import Path

    from pxr import Ar, UsdUtils

    search_dir = tmp_path / "search"
    search_dir.mkdir()
    shared = search_dir / "shared.usda"
    shared.write_text('#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared" {}\n')

    # Package a real .usdz holding an internal sub.usda to reference archive.usdz[sub.usda].
    src_sub = tmp_path / "sub.usda"
    src_sub.write_text('#usda 1.0\n(\n    defaultPrim = "Sub"\n)\ndef Xform "Sub" {}\n')
    archive = tmp_path / "archive.usdz"
    assert UsdUtils.CreateNewUsdzPackage(str(src_sub), str(archive))

    root = tmp_path / "root.usda"
    root.write_text(
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "Root"\n'
        ")\n"
        'def Xform "Root"\n'
        "{\n"
        '    def Xform "FromSearch" (prepend references = @shared.usda@) {}\n'
        '    def Xform "Missing" (prepend references = @./does_not_exist.usda@) {}\n'
        '    def Xform "FromArchive" (prepend references = @./archive.usdz[sub.usda]@) {}\n'
        "}\n"
    )

    ctx = Ar.DefaultResolverContext([str(search_dir)])
    with Ar.ResolverContextBinder(ctx):
        found = run_files(root)

    assert str(shared.resolve()) in found
    assert str(archive.resolve()) in found
    assert not any("does_not_exist" in item for item in found)
    assert not any("[" in item for item in found)
    assert all(Path(item).is_file() for item in found)
