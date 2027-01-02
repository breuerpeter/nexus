"""Generic plain-text OpenUSD ``.usda`` override-layer emitter for arbitrary prim hierarchies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PrimOverride:
    """Attribute assignments and optional applied API schemas for one Universal Scene Description (USD) prim."""

    api_schemas: tuple[str, ...] = ()
    attrs: tuple[str, ...] = ()


@dataclass
class _PrimNode:
    """Internal trie node used to render nested ``over "<prim>"`` blocks."""

    name: str
    api_schemas: list[str] = field(default_factory=list)
    attrs: list[str] = field(default_factory=list)
    children: dict[str, _PrimNode] = field(default_factory=dict)


def _split_prim_path(path: str) -> tuple[str, ...]:
    parts = tuple(seg for seg in str(path).split("/") if seg)
    if not parts:
        raise ValueError(f"USD prim path must not be empty, got {path!r}")
    return parts


def _render_node(node: _PrimNode, depth: int) -> list[str]:
    indent = "    " * depth
    inner_indent = "    " * (depth + 1)
    lines: list[str] = []
    if node.api_schemas:
        schemas_txt = ", ".join(f'"{name}"' for name in node.api_schemas)
        lines.append(f'{indent}over "{node.name}" (')
        lines.append(f"{inner_indent}prepend apiSchemas = [{schemas_txt}]")
        lines.append(f"{indent})")
    else:
        lines.append(f'{indent}over "{node.name}"')
    lines.append(f"{indent}{{")
    for attr in node.attrs:
        lines.append(f"{inner_indent}{attr}")
    for child in node.children.values():
        lines.extend(_render_node(child, depth + 1))
    lines.append(f"{indent}}}")
    return lines


def render_usda_overrides(
    default_prim: str,
    overrides: Mapping[str, PrimOverride] | Sequence[tuple[str, PrimOverride]],
) -> str:
    """Render arbitrary prim-path overrides into a valid plain-text ``.usda`` overlay layer.

    Args:
        default_prim: Top-level ``defaultPrim`` name authored in the stage metadata header.
        overrides: Mapping or ordered sequence of ``(prim_path, PrimOverride)`` pairs. Each path
            must be an absolute USD prim path such as ``/Vehicle/body`` or
            ``/drone/Geometry/body/rotor_0``.

    Returns:
        Plain-text ``#usda 1.0`` layer text directly loadable via ``--layer`` or ``catalog.yaml`` ``layers:``.
    """
    root_name = str(default_prim).strip().strip("/")
    if not root_name or "/" in root_name:
        raise ValueError(f"default_prim must be a single prim name, got {default_prim!r}")

    roots: dict[str, _PrimNode] = {root_name: _PrimNode(name=root_name)}
    items = overrides.items() if isinstance(overrides, Mapping) else overrides
    for raw_path, override in items:
        if not override.api_schemas and not override.attrs:
            continue
        segments = _split_prim_path(raw_path)
        top = roots.setdefault(segments[0], _PrimNode(name=segments[0]))
        node = top
        for seg in segments[1:]:
            node = node.children.setdefault(seg, _PrimNode(name=seg))
        for schema in override.api_schemas:
            if schema not in node.api_schemas:
                node.api_schemas.append(schema)
        node.attrs.extend(override.attrs)

    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{root_name}"',
        ")",
        "",
    ]
    for idx, top in enumerate(roots.values()):
        if idx > 0:
            lines.append("")
        lines.extend(_render_node(top, 0))
    return "\n".join(lines) + "\n"
