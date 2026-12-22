"""The renderer the RTX sensors use ships as an extra: the core dependencies leave it out, and the `rtx` extra pins it."""

import re
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _name(entry: str) -> str:
    """The distribution a dependency entry names, without its version or markers."""
    return re.split(r"[\s\[<>=!~;]", entry, maxsplit=1)[0].lower()


def test_the_core_names_no_renderer_and_the_rtx_extra_pins_ovnewton_ovrtx_and_ovstage_exactly():
    """The core dependencies name none of `ovnewton`, `ovrtx` or `ovstage`, and the `rtx` extra pins each to one
    exact version.

    Given `pyproject.toml`, when the test reads its dependencies, then the core list names none of the three, and
    the `rtx` extra holds all three, each pinned with `==`.
    """
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    core = {_name(r) for r in project["dependencies"]}
    rtx = {_name(r): "==" in r.split(";", 1)[0] for r in project.get("optional-dependencies", {}).get("rtx", [])}
    names = ("ovnewton", "ovrtx", "ovstage")

    assert (core & set(names), {k: rtx.get(k) for k in names}) == (
        set(),
        dict.fromkeys(names, True),
    )
