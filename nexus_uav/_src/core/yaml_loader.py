"""Safe YAML loader that rejects duplicate mapping keys at every nesting depth."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import yaml
from yaml.constructor import ConstructorError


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

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        self._check_mapping_keys(node, deep=deep)
        return super().construct_mapping(node, deep=deep)


def load_yaml_unique(text: str) -> Any:
    """Parse YAML *text* safely, raising ``yaml.YAMLError`` when any mapping repeats a key."""
    return yaml.load(text, Loader=UniqueKeyLoader)
