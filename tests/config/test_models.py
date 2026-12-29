"""LaunchConfig schema: defaults, parsing from dict/YAML, strictness, and setters."""

import pytest
from pydantic import ValidationError

from nexus_uav._src.config import LaunchConfig


def test_empty_launch_config_defaults():
    lc = LaunchConfig()
    assert lc.vehicle is None
    assert lc.runtime.device == "auto"  # resolved per runtime, CUDA when present; explicit "cpu" = bit-exact
    assert lc.runtime.max_steps is None
    assert lc.scene is None


def test_from_dict_nested():
    lc = LaunchConfig.from_dict(
        {
            "vehicle": "astro_max_fpv",
            "scene": "seattle-waterfront",
            "runtime": {"device": "cuda", "seed": 7},
        }
    )
    assert lc.vehicle == "astro_max_fpv"
    assert lc.scene == "seattle-waterfront"
    assert lc.runtime.device == "cuda" and lc.runtime.seed == 7


def test_from_yaml(tmp_path):
    p = tmp_path / "launch.yaml"
    p.write_text("vehicle: astro_max_fpv\n")
    lc = LaunchConfig.from_yaml(p)
    assert lc.vehicle == "astro_max_fpv"


def test_unknown_top_level_key_rejected():
    with pytest.raises(ValidationError):  # extra="forbid" -> ValidationError
        LaunchConfig.from_dict({"vehicel": "astro_max_fpv"})  # typo


def test_setters_chain():
    lc = LaunchConfig().set_vehicle("astro_max_fpv").set_scene("empty")
    assert lc.vehicle == "astro_max_fpv"
    assert lc.scene == "empty"


def test_the_environment_launch_key_is_rejected():
    """The `environment` launch key and the receipt's `environment` field go, since nothing reads them."""
    with pytest.raises(ValidationError):
        LaunchConfig.from_dict({"environment": {"wind": {}}})


@pytest.mark.parametrize(
    ("field", "launch"),
    [
        ("substeps", {"runtime": {"substeps": 4}}),
        ("determinism", {"runtime": {"determinism": "bit-exact"}}),
        ("sensors", {"sensors": {"imu": {"rate": 250}}}),
        ("ulog", {"output": {"ulog": True}}),
        ("video", {"output": {"video": False}}),
        ("run_id", {"output": {"run_id": "r1"}}),
    ],
)
def test_a_launch_that_names_a_field_no_run_applies_fails_to_load(field, launch):
    """A launch that names `runtime.substeps`, `runtime.determinism`, `sensors`, `output.ulog`,
    `output.video` or `output.run_id` fails to load, and the error names the field.

    Given a launch dict that names one of the six fields, when `LaunchConfig.from_dict` loads it, then
    it raises a validation error whose text names that field.
    """
    with pytest.raises(ValidationError, match=field):
        LaunchConfig.from_dict(launch)


def test_a_launch_that_names_a_device_ordinal_fails_to_load():
    """A launch that names a `runtime.device` other than `auto`, `cpu` or `cuda` fails to load, and the
    error names the three values.

    Given a launch dict with `runtime.device: cuda:1`, when `LaunchConfig.from_dict` loads it, then it
    raises a validation error whose text names `auto`, `cpu` and `cuda`.
    """
    with pytest.raises(ValidationError, match="'auto', 'cpu' or 'cuda'"):
        LaunchConfig.from_dict({"runtime": {"device": "cuda:1"}})


def test_exchange_timeout_config_sim_and_cli_parsing():
    """``exchange_timeout`` checks positive finite floats or ``None``, and ``--exchange-timeout`` maps ``0`` and ``none`` to ``None``."""
    from nexus_uav._src.api.args import sim_argparser
    from nexus_uav._src.api.sim import Sim
    from nexus_uav._src.core.engine import _check_exchange_timeout

    assert LaunchConfig().runtime.exchange_timeout == 2.0
    assert LaunchConfig.from_dict({"runtime": {"exchange_timeout": None}}).runtime.exchange_timeout is None
    assert LaunchConfig.from_dict({"runtime": {"exchange_timeout": 5}}).runtime.exchange_timeout == 5.0
    assert _check_exchange_timeout(None) is None and _check_exchange_timeout(3) == 3.0
    assert Sim("astro_max_base", scene="empty", exchange_timeout=None)._launch.runtime.exchange_timeout is None
    assert Sim("astro_max_base", scene="empty", exchange_timeout=4.5)._launch.runtime.exchange_timeout == 4.5
    for bad in (0, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="exchange_timeout"):
            LaunchConfig.from_dict({"runtime": {"exchange_timeout": bad}})
        with pytest.raises(ValueError, match="exchange_timeout"):
            Sim("astro_max_base", scene="empty", exchange_timeout=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="exchange_timeout"):
            _check_exchange_timeout(bad)  # type: ignore[arg-type]

    parser, base = sim_argparser(), ["--vehicle", "astro_max_base", "--scene", "empty"]
    assert parser.parse_args(base).exchange_timeout == 2.0
    for raw, expected in (("0", None), ("0.0", None), ("none", None), ("None", None), ("3.5", 3.5)):
        parsed = parser.parse_args([*base, "--exchange-timeout", raw])
        assert (
            parsed.exchange_timeout == expected and Sim.from_args(parsed)._launch.runtime.exchange_timeout == expected
        )
    for bad_cli in ("-1", "-0", "nan", "inf", "-inf", "bogus"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([*base, "--exchange-timeout", bad_cli])
        assert exc.value.code == 2


def test_launch_config_serialization_round_trip_preserves_preset_override_semantics():
    """Serializing ``LaunchConfig`` via ``model_dump`` or ``model_dump_json`` preserves unset and explicit overrides."""
    import json

    from nexus_uav._src.config import Output, Runtime, resolve

    plain = LaunchConfig(vehicle="quad", scene="empty", preset="px4_interactive")
    from_json = LaunchConfig.model_validate_json(plain.model_dump_json())
    from_dict = LaunchConfig.model_validate(plain.model_dump())

    for restored in (from_json, from_dict):
        assert restored == plain
        assert restored.runtime.model_fields_set == set()
        assert restored.output.model_fields_set == set()
        resolved = resolve(restored, fetch=False)
        assert resolved.tested_config.runtime.rtf == 1.0
        assert resolved.effective_output is not None and resolved.effective_output.view is True
        # TestedConfig receipts still serialize every Runtime field.
        receipt_rt = json.loads(resolved.tested_config.to_json())["runtime"]
        assert {"device", "seed", "dt", "max_steps", "rtf", "solver", "clean", "exchange_timeout"} <= set(receipt_rt)

    explicit = LaunchConfig(
        vehicle="quad",
        scene="empty",
        preset="px4_interactive",
        runtime=Runtime(rtf=0.0, max_steps=None),
        output=Output(view=False),
    )
    explicit_from_json = LaunchConfig.model_validate_json(explicit.model_dump_json())
    explicit_from_dict = LaunchConfig.model_validate(explicit.model_dump())

    for restored in (explicit_from_json, explicit_from_dict):
        assert restored == explicit
        assert restored.runtime.model_fields_set == {"rtf", "max_steps"}
        assert restored.output.model_fields_set == {"view"}
        resolved = resolve(restored, fetch=False)
        assert resolved.tested_config.runtime.rtf == 0.0
        assert resolved.tested_config.runtime.max_steps is None
        assert resolved.effective_output is not None and resolved.effective_output.view is False
