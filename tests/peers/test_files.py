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
