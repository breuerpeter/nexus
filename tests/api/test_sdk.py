"""Contract tests for the public ``nexus_uav.sdk`` surface and ``nexus.plugins`` sink discovery.

This test module imports only ``nexus_uav`` and ``nexus_uav.sdk`` (zero ``nexus_uav._src`` imports) to prove an
external package can build and fly a custom peer end to end against the public surface alone.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import nexus_uav as nx
import nexus_uav.sdk as sdk

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_IMPORTS = ("docker", "boto3", "newton", "warp", "pymavlink", "rerun", "ovrtx", "torch")
_EXPECTED_SDK_EXPORTS = [
    "ContainerPeer",
    "InstanceClaim",
    "LinkFaultRelay",
    "NexusPlugin",
    "Peer",
    "PeerPin",
    "ProcessPeer",
    "RecordingSink",
    "RunError",
    "SerialLink",
    "TestedConfig",
    "cache_root",
    "claim_instance",
    "ensure_image",
    "fetch_artifact",
    "list_sinks",
    "port_free",
    "register_sink",
    "resolve_pin",
    "resolve_sink",
]


def test_importing_sdk_and_all_exports_loads_no_heavy_runtime_modules():
    """Importing ``nexus_uav.sdk`` and resolving every symbol loads none of the heavy optional runtimes."""
    code = (
        "import json, sys, nexus_uav.sdk as sdk\n"
        f"forbidden = {_FORBIDDEN_IMPORTS!r}\n"
        "after_import = [m for m in forbidden if m in sys.modules]\n"
        "for name in sdk.__all__:\n"
        "    getattr(sdk, name)\n"
        "after_resolve = [m for m in forbidden if m in sys.modules]\n"
        "sinks = sdk.list_sinks()\n"
        "after_list_sinks = [m for m in forbidden if m in sys.modules]\n"
        "print('>', json.dumps([sorted(sdk.__all__), after_import, after_resolve, sinks, after_list_sinks]))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    line = next(row[2:] for row in out.stdout.splitlines() if row.startswith("> "))
    exported, after_import, after_resolve, sinks, after_list_sinks = json.loads(line)

    assert exported == _EXPECTED_SDK_EXPORTS
    assert after_import == []
    assert after_resolve == []
    assert "rerun" in sinks
    assert after_list_sinks == []


def test_sdk_api_reference_documents_every_export():
    """``docs/reference/api/sdk.md`` has a ``::: nexus_uav.sdk.<Name>`` directive for every SDK export."""
    page = (_REPO_ROOT / "docs" / "reference" / "api" / "sdk.md").read_text()
    documented = sorted(re.findall(r"^::: nexus_uav\.sdk\.(\w+)$", page, re.MULTILINE))
    assert documented == _EXPECTED_SDK_EXPORTS


def test_sink_discovery_resolves_rerun_and_supports_custom_registration(monkeypatch):
    """``nexus.plugins`` resolves the shipped ``rerun`` sink lazily and validates custom script registrations."""
    assert "rerun" in sdk.list_sinks()
    rerun_cls = sdk.resolve_sink("rerun")
    assert rerun_cls.__name__ == "RerunRecordingSink"

    # Isolate in-process custom sink registrations so this test leaves no global state behind.
    sink_mod = sys.modules["nexus_uav._src.core.sink"]
    monkeypatch.setattr(sink_mod, "_CUSTOM_SINKS", {})

    class _CustomSink:
        def on_start(self, *, settings=None, sensors=()):
            pass

        def write_block(self, histories, start, stop=None):
            pass

        def log_frame(self, path, frame, *, metadata=None):
            pass

        def on_stop(self, *, stats=None, sim_time=None):
            pass

        def artifacts(self):
            return {}

    sdk.register_sink(" custom_test_sink ", _CustomSink)
    assert "custom_test_sink" in sdk.list_sinks()
    assert sdk.resolve_sink("custom_test_sink") is _CustomSink
    assert sdk.resolve_sink(" custom_test_sink ") is _CustomSink
    assert isinstance(_CustomSink(), sdk.RecordingSink)

    sdk.register_sink("string_target_sink", "nexus_uav.sdk:TestedConfig")
    assert sdk.resolve_sink("string_target_sink") is sdk.TestedConfig

    sdk.register_sink("non_class_sink", "nexus_uav.sdk:list_sinks")
    with pytest.raises(TypeError, match="expected a class"):
        sdk.resolve_sink("non_class_sink")

    with pytest.raises(KeyError, match="unknown recording sink"):
        sdk.resolve_sink("no_such_sink")
    with pytest.raises(KeyError, match="unknown recording sink"):
        sdk.resolve_sink("   ")
    with pytest.raises(ValueError, match="non-empty"):
        sdk.register_sink("  ", _CustomSink)
    for bad_path in ("not_a_colon_path", "package::Sink", "a:b:c", ":Sink", "mod:", "1bad:Sink"):
        with pytest.raises(ValueError, match="module:Class"):
            sdk.register_sink("bad_path", bad_path)
    with pytest.raises(TypeError, match="sink target"):
        sdk.register_sink("bad_type", 123)  # type: ignore[arg-type]

    # Verify aliased SDK functions resolve to working callables without duplicating internal names.
    assert callable(sdk.fetch_artifact)
    assert callable(sdk.resolve_pin)
    with pytest.raises(AttributeError):
        _ = sdk.TestedReceipt  # type: ignore[attr-defined]


@pytest.mark.usefixtures("warp_cpu")
def test_external_process_peer_runs_end_to_end_using_only_public_sdk(tmp_path, monkeypatch):
    """A custom ``ProcessPeer`` using only ``nexus_uav`` and ``nexus_uav.sdk`` runs end to end under ``Sim``."""
    pytest.importorskip("newton")
    pytest.importorskip("pxr")
    import warp as wp

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    fixture_vehicle = _REPO_ROOT / "tests" / "usd" / "fixture_vehicle.usda"
    fixture_scene = _REPO_ROOT / "tests" / "usd" / "fixture_scene.usda"
    marker = tmp_path / "peer-ready.flag"

    vehicle_layer = tmp_path / "external_peer_vehicle.usda"
    vehicle_layer.write_text(
        "#usda 1.0\n"
        "(\n"
        f"    subLayers = [@{fixture_vehicle}@]\n"
        ")\n\n"
        'over "vehicle"\n'
        "{\n"
        '    def Scope "Worker" (\n'
        '        prepend apiSchemas = ["StandInPeerAPI"]\n'
        "    )\n"
        "    {\n"
        '        string nexus:greeting = "hello-sdk"\n'
        "    }\n"
        "}\n"
    )

    class _ZeroController(nx.Component):
        """Zero-command controller built strictly on public ``nexus_uav`` types."""

        name = "zero"

        def __init__(self) -> None:
            self.controls = nx.Signal("controls", wp.float32, shape=(1, 16))

        @classmethod
        def from_usd(cls, ctx: nx.BuildContext, attrs: dict):
            return cls()

        def stages(self) -> list[nx.Stage]:
            return [nx.Stage("act", "host", lambda tick: None, writes=(self.controls,))]

    class _ExternalWorkerPeer(sdk.ProcessPeer):
        """External host subprocess peer built strictly on ``nexus_uav.sdk``."""

        name = "worker"
        clock = "free"

        def __init__(self, *, greeting: str = "", instance: int, log_dir: Path, **run) -> None:
            super().__init__(instance=instance, log_dir=log_dir)
            self.greeting = greeting
            self.ready_poll_interval = 0.02

        def command(self) -> list[str]:
            code = (
                "import pathlib, time\n"
                f"print({self.greeting!r}, flush=True)\n"
                f"pathlib.Path({str(marker)!r}).write_text({self.greeting!r})\n"
                "time.sleep(30)\n"
            )
            return [sys.executable, "-u", "-c", code]

        def ready(self) -> bool:
            return marker.exists()

    registry = nx.Registry({"NexusPx4API_1": _ZeroController, "StandInPeerAPI": _ExternalWorkerPeer})
    run_dir = tmp_path / "run"

    with nx.Sim(
        str(vehicle_layer),
        scene=str(fixture_scene),
        device="cpu",
        rtf=1.0,
        registry=registry,
        run_dir=run_dir,
    ) as sim:
        sim.start(timeout=5.0)
        assert marker.read_text() == "hello-sdk"
        assert sim.step() is True
        artifacts = sim.artifacts()

    log_file = Path(artifacts["worker_log"])
    assert log_file.is_file()
    assert "hello-sdk" in log_file.read_text()
