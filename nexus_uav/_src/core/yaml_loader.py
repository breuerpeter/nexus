"""Safe YAML loader that rejects duplicate mapping keys, alias cycles, and excessive alias expansion."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import yaml
from yaml.constructor import ConstructorError

MAX_YAML_DEPTH = 64
MAX_YAML_EXPANDED_NODES = 20_000
MAX_YAML_EXPANDED_BYTES = 16 * 1024 * 1024


class YamlGraphError(ConstructorError):
    """YAML document has a cyclic alias, excessive nesting depth, or excessive alias expansion."""


def _node_scalar_bytes(node: yaml.Node) -> int:
    if isinstance(node, yaml.ScalarNode):
        val = node.value
        if isinstance(val, str):
            return len(val.encode("utf-8"))
        if isinstance(val, (bytes, bytearray)):
            return len(val)
    return 0


def _check_yaml_graph(
    root: yaml.Node,
    *,
    max_depth: int = MAX_YAML_DEPTH,
    max_nodes: int = MAX_YAML_EXPANDED_NODES,
    max_bytes: int = MAX_YAML_EXPANDED_BYTES,
) -> None:
    """Check a composed YAML node graph in ``O(V + E)`` time for cycles, depth, expanded node count, and bytes."""
    visiting: set[int] = set()
    sizes: dict[int, int] = {}
    byte_sizes: dict[int, int] = {}
    sub_depths: dict[int, int] = {}

    def _walk(node: yaml.Node, depth: int) -> tuple[int, int]:
        node_id = id(node)
        if node_id in visiting:
            raise YamlGraphError(
                "while constructing YAML data",
                root.start_mark,
                "found cyclic YAML alias",
                node.start_mark,
            )
        if node_id in sizes:
            if depth + sub_depths[node_id] > max_depth:
                raise YamlGraphError(
                    "while constructing YAML data",
                    root.start_mark,
                    f"YAML nesting depth exceeds limit ({max_depth})",
                    node.start_mark,
                )
            return sizes[node_id], byte_sizes[node_id]
        if depth > max_depth:
            raise YamlGraphError(
                "while constructing YAML data",
                root.start_mark,
                f"YAML nesting depth exceeds limit ({max_depth})",
                node.start_mark,
            )
        visiting.add(node_id)
        total = 1
        total_bytes = _node_scalar_bytes(node)
        if total_bytes > max_bytes:
            raise YamlGraphError(
                "while constructing YAML data",
                root.start_mark,
                f"YAML expanded scalar size exceeds limit ({max_bytes} bytes)",
                node.start_mark,
            )
        max_sub = 0
        if isinstance(node, yaml.SequenceNode):
            for child in node.value:
                child_size, child_bytes = _walk(child, depth + 1)
                total += child_size
                total_bytes += child_bytes
                max_sub = max(max_sub, 1 + sub_depths[id(child)])
                if total > max_nodes:
                    raise YamlGraphError(
                        "while constructing YAML data",
                        root.start_mark,
                        f"YAML alias expansion exceeds limit ({max_nodes} nodes)",
                        child.start_mark,
                    )
                if total_bytes > max_bytes:
                    raise YamlGraphError(
                        "while constructing YAML data",
                        root.start_mark,
                        f"YAML expanded scalar size exceeds limit ({max_bytes} bytes)",
                        child.start_mark,
                    )
        elif isinstance(node, yaml.MappingNode):
            for key_node, value_node in node.value:
                for child in (key_node, value_node):
                    child_size, child_bytes = _walk(child, depth + 1)
                    total += child_size
                    total_bytes += child_bytes
                    max_sub = max(max_sub, 1 + sub_depths[id(child)])
                    if total > max_nodes:
                        raise YamlGraphError(
                            "while constructing YAML data",
                            root.start_mark,
                            f"YAML alias expansion exceeds limit ({max_nodes} nodes)",
                            child.start_mark,
                        )
                    if total_bytes > max_bytes:
                        raise YamlGraphError(
                            "while constructing YAML data",
                            root.start_mark,
                            f"YAML expanded scalar size exceeds limit ({max_bytes} bytes)",
                            child.start_mark,
                        )
        visiting.remove(node_id)
        sizes[node_id] = total
        byte_sizes[node_id] = total_bytes
        sub_depths[node_id] = max_sub
        return total, total_bytes

    _walk(root, 0)


class UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate authored mapping keys while preserving ``<<`` merges."""

    def __init__(self, stream: Any) -> None:
        super().__init__(stream)
        self._checked_mappings: dict[int, yaml.MappingNode] = {}

    def _check_mapping_keys(self, node: yaml.MappingNode, deep: bool = False) -> None:
        node_id = id(node)
        if node_id in self._checked_mappings:
            return
        self._checked_mappings[node_id] = node
        seen: set[object] = set()
        seen_merge = False
        for key_node, value_node in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                if seen_merge:
                    raise ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        "found duplicate key '<<'",
                        key_node.start_mark,
                    )
                seen_merge = True
                if isinstance(value_node, yaml.MappingNode):
                    self._check_mapping_keys(value_node, deep=deep)
                elif isinstance(value_node, yaml.SequenceNode):
                    for subnode in value_node.value:
                        if isinstance(subnode, yaml.MappingNode):
                            self._check_mapping_keys(subnode, deep=deep)
                continue
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, Hashable):
                raise ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    "found unhashable key",
                    key_node.start_mark,
                )
            if key in seen:
                raise ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found duplicate key {key!r}",
                    key_node.start_mark,
                )
            seen.add(key)

    def get_single_data(self) -> Any:
        node = self.get_single_node()
        if node is not None:
            _check_yaml_graph(node)
            return self.construct_document(node)
        return None

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        self._check_mapping_keys(node, deep=deep)
        return super().construct_mapping(node, deep=deep)


def load_yaml_unique(text: str) -> Any:
    """Parse YAML *text* safely, raising ``yaml.YAMLError`` on duplicate keys, alias cycles, or excessive expansion."""
    return yaml.load(text, Loader=UniqueKeyLoader)
