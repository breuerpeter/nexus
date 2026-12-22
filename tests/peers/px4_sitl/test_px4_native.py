"""Unit tests for the native host backend of the PX4 Software In The Loop (SITL) peer."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

import nexus_uav._src.peers.containers as containers
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.peers.pins import PeerPin
from nexus_uav._src.peers.px4_sitl import native, runner
from nexus_uav._src.peers.px4_sitl.native import (
    BACKEND_ENV,
    NativePx4Process,
    build_native,
    native_lock_free,
    resolve_backend,
)
from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl, build
from nexus_uav._src.peers.xrce_agent import AGENT_PORT

_SAMPLE_RCS = "#!/bin/sh\nif param greater SIM_BAT_DRAIN 0\nthen\n\tbattery_simulator start\nfi\necho booted\n"
_SAMPLE_MAVLINK = (
    "#!/bin/sh\nudp_gcs_port_local=$((18570+px4_instance))\n"
    "mavlink start -x -u $udp_gcs_port_local -r 4000000 -f\n"
    "mavlink stream -r 50 -s ATTITUDE -u $udp_gcs_port_local\n"
    "mavlink start -x -u $udp_offboard_port_local -r 4000000 -f -m onboard -o $udp_offboard_port_remote\n"
)


def _make_executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_fake_tree(root: Path, *, script: str | None = None, with_params_hook: bool = True) -> Path:
    build_dir = root / "build/px4_sitl_default"
    files = {
        "etc/extras/parameters.json.xz": "params",
        "etc/init.d/rc.logging": "#!/bin/sh\n",
        "etc/init.d-posix/rcS": _SAMPLE_RCS,
        "etc/init.d-posix/px4-rc.mavlink": _SAMPLE_MAVLINK,
        "etc/init.d-posix/airframes/80000_none_astro_max": "#!/bin/sh\n",
        "etc/init.d-posix/airframes/10016_none_iris": "#!/bin/sh\n",
        "boardconfig": 'CONFIG_BOARD_ROOT_PATH="./fs"\n',
    }
    if with_params_hook:
        files["etc/init.d-posix/px4-rc.params"] = "#!/bin/sh\n"
    for rel, content in files.items():
        (build_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (build_dir / rel).write_text(content)
    if script is not None:
        _make_executable(build_dir / "bin/px4", script)
    return root


def _forbid_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(containers, "client", pytest.fail)


def _peer(tree: Path, log_dir: Path, **kw: object) -> Px4Sitl:
    pin = PeerPin(ref=str(tree), source="NEXUS_PX4_SITL_REF")
    return Px4Sitl(airframe="astro_max", pin=pin, log_dir=log_dir, backend="native", **kw)  # type: ignore[arg-type]


def test_resolve_backend_defaults_overrides_and_rejects_invalid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Backend selection defaults to docker on Linux, native on darwin, honors overrides, and rejects bad values."""
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    assert (resolve_backend(platform="linux"), resolve_backend(platform="darwin")) == ("docker", "native")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert resolve_backend() == "native"
    monkeypatch.setenv(BACKEND_ENV, "docker")
    assert (resolve_backend(platform="darwin"), resolve_backend("native", platform="linux")) == ("docker", "native")
    assert (resolve_backend("auto", platform="darwin"), resolve_backend("auto", platform="linux")) == (
        "native",
        "docker",
    )
    monkeypatch.setenv(BACKEND_ENV, "native")
    assert (resolve_backend(platform="linux"), resolve_backend("docker", platform="darwin")) == ("native", "docker")
    for bad in ("podman", "", "   "):
        with pytest.raises(ValueError, match="unsupported PX4 backend"):
            resolve_backend(bad)
    with pytest.raises(ValueError, match="backend must be"):
        resolve_backend(123)  # type: ignore[arg-type]
    monkeypatch.setenv(BACKEND_ENV, "bogus")
    with pytest.raises(ValueError, match=BACKEND_ENV):
        resolve_backend()
    with pytest.raises(ValueError, match="unsupported PX4 backend"):
        Px4Sitl(
            airframe="astro_max",
            pin=PeerPin(ref=str(tmp_path), source="t"),
            instance=0,
            log_dir=tmp_path,
            backend="bogus",
        )


def test_native_etc_staging_overlays_params_battery_and_serial_ptys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Staging symlinks untouched startup entries and writes filtered scripts plus direct host pseudo-terminal paths."""
    _forbid_docker(monkeypatch)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PX4_SIM_MODEL", "leaked_model")
    monkeypatch.setenv("PX4_PARAM_STALE", "999")
    tree = _make_fake_tree(tmp_path / "px4", script="#!/bin/sh\nexit 0\n", with_params_hook=True)
    peer = _peer(
        tree,
        tmp_path / "run",
        instance=2,
        serial={"Companion": "/dev/ttys004", "Radio": "/dev/pts/9"},
        serial_slots=["Companion=1", "Radio=2"],
        params=["MAV_1_MODE=11", "MAV_2_RATE=20000"],
        has_battery=True,
        clean=True,
    )
    work, staged, env = peer._stage_native(tree)

    assert staged == peer.dir / "etc"
    assert (staged / "extras").is_symlink() and (staged / "init.d").is_symlink()
    assert (staged / "init.d-posix/airframes/10016_none_iris").is_symlink()
    params_file, rcs_file = staged / "init.d-posix/px4-rc.params", staged / "init.d-posix/rcS"
    assert (
        not params_file.is_symlink()
        and params_file.read_text() == "#!/bin/sh\nparam set MAV_1_MODE 11\nparam set MAV_2_RATE 20000\n"
    )
    assert not rcs_file.is_symlink() and "battery_simulator" not in rcs_file.read_text()
    mavlink_file = staged / "init.d-posix/px4-rc.mavlink"
    mavlink_text = mavlink_file.read_text()
    assert not mavlink_file.is_symlink() and "$udp_gcs_port_local" not in mavlink_text
    assert "mavlink stream" not in mavlink_text and "udp_offboard_port_local" in mavlink_text
    post_file = staged / "init.d-posix/airframes/80000_none_astro_max.post"
    post_text = post_file.read_text()
    assert not post_file.is_symlink() and "/dev/serial/" not in post_text
    assert "mavlink start -d /dev/ttys004 -b 3000000 -m p:MAV_1_MODE -r p:MAV_1_RATE -x -f\n" in post_text
    assert "mavlink start -d /dev/pts/9 -b 3000000 -m p:MAV_2_MODE -r p:MAV_2_RATE -x -f\n" in post_text
    assert not (tree / "build/px4_sitl_default/etc/init.d-posix/airframes" / post_file.name).exists()
    assert (work / "fs/log").is_symlink() and (work / "fs/log").resolve() == peer.dir.resolve()
    assert (env["PX4_SIM_MODEL"], env["PX4_SIM_HOSTNAME"], env["PX4_UXRCE_DDS_PORT"], env["PX4_UXRCE_DDS_NS"]) == (
        "none_astro_max",
        "127.0.0.1",
        str(AGENT_PORT + 2),
        "px4_2",
    )
    assert "PX4_PARAM_STALE" not in env and "PX4_PARAM_MAV_1_MODE" not in env

    # Newer trees lacking px4-rc.params receive parameters through PX4_PARAM_* environment variables instead.
    modern_tree = _make_fake_tree(tmp_path / "px4_modern", script="#!/bin/sh\nexit 0\n", with_params_hook=False)
    modern = _peer(modern_tree, tmp_path / "run_modern", instance=0, params=["SIM_BAT_DRAIN=10"], has_battery=True)
    _, modern_etc, modern_env = modern._stage_native(modern_tree)
    assert modern_env["PX4_PARAM_SIM_BAT_DRAIN"] == "10" and "PX4_UXRCE_DDS_NS" not in modern_env
    assert (modern_etc / "init.d-posix").is_symlink() and "battery_simulator start" in (
        modern_etc / "init.d-posix/rcS"
    ).read_text()


def test_native_lifecycle_artifacts_ulog_and_stop_idempotency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Native start, alive, confirm_alive, ULog artifact discovery, console capture, and idempotent stop work."""
    _forbid_docker(monkeypatch)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    dump_path = tmp_path / "invocation.json"
    fake_px4 = (
        f"#!{sys.executable}\n"
        "import json, os, pathlib, signal, sys, time\n"
        "running = True\n"
        "def stop(*_): globals().__setitem__('running', False)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"pathlib.Path({str(dump_path)!r}).write_text(json.dumps({{'argv': sys.argv[1:], 'cwd': os.getcwd(), "
        "'model': os.environ.get('PX4_SIM_MODEL'), 'host': os.environ.get('PX4_SIM_HOSTNAME'), "
        "'dds_port': os.environ.get('PX4_UXRCE_DDS_PORT'), 'dds_ns': os.environ.get('PX4_UXRCE_DDS_NS')}))\n"
        "ulog = pathlib.Path('fs/log/2026-12-22/12_00_00.ulg')\n"
        "ulog.parent.mkdir(parents=True, exist_ok=True)\n"
        "ulog.write_bytes(b'ULog-native')\n"
        "print('INFO  [px4] fake native started', flush=True)\n"
        "while running: time.sleep(0.02)\n"
        "print('INFO  [px4] fake native exiting', flush=True)\n"
    )
    peer = _peer(_make_fake_tree(tmp_path / "px4", script=fake_px4), tmp_path / "run", instance=1)
    assert not peer.alive()
    peer.stop()
    peer.start()
    try:
        assert peer.alive() and peer.confirm_alive()
        deadline = time.monotonic() + 5.0
        while not dump_path.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        info = json.loads(dump_path.read_text())
        work = (tmp_path / "cache/px4_sitl/store/astro_max/1").resolve()
        assert info["argv"] == ["-i", "1", "-d", "-w", str(work), str((peer.dir / "etc").resolve())]
        assert Path(info["cwd"]).resolve() == work
        assert (info["model"], info["host"], info["dds_port"], info["dds_ns"]) == (
            "none_astro_max",
            "127.0.0.1",
            str(AGENT_PORT + 1),
            "px4_1",
        )
    finally:
        peer.stop()
        peer.stop()
    assert not peer.alive() and not peer.confirm_alive()
    artifacts, console = peer.artifacts(), peer.log_path.read_text()
    assert artifacts["px4_log"] == str(peer.log_path)
    assert "fake native started" in console and "fake native exiting" in console
    assert artifacts["ulog"] == str(peer.dir / "2026-12-22/12_00_00.ulg")
    assert Path(artifacts["ulog"]).read_bytes() == b"ULog-native"


def test_native_early_exit_detection_and_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Native runs detect early crashes both during startup and after launch and surface PX4 error lines."""
    _forbid_docker(monkeypatch)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    delayed = f'#!{sys.executable}\nimport sys, time\ntime.sleep(0.1)\nprint("ERROR [init] Unknown model none_missing", flush=True)\nsys.exit(1)\n'
    peer = _peer(_make_fake_tree(tmp_path / "px4_delayed", script=delayed), tmp_path / "run_delayed", instance=0)
    peer.start()
    try:
        deadline = time.monotonic() + 5.0
        while peer.alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not peer.alive() and peer.errors() == ["ERROR [init] Unknown model none_missing"]
    finally:
        peer.stop()
    immediate = (
        f'#!{sys.executable}\nimport sys\nprint("ERROR [init] Unknown model none_bad", flush=True)\nsys.exit(2)\n'
    )
    monkeypatch.setattr(NativePx4Process, "ready", lambda self: False)
    fast_peer = _peer(_make_fake_tree(tmp_path / "px4_fast", script=immediate), tmp_path / "run_fast", instance=0)
    with pytest.raises(RunError, match=r"Unknown model none_bad"):
        fast_peer.start()
    assert not fast_peer.alive()


def test_native_clean_flag_and_stale_symlinks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``clean=False`` preserves stored state while clearing stale links; ``clean=True`` wipes the store."""
    _forbid_docker(monkeypatch)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    tree = _make_fake_tree(tmp_path / "px4", script="#!/bin/sh\nexit 0\n")
    first = _peer(tree, tmp_path / "run1", instance=0, clean=False)
    work1, _, _ = first._stage_native(tree)
    stored = work1 / "fs/parameters.bson"
    stored.write_bytes(b"saved-params")
    (work1 / "test_data").symlink_to(tmp_path / "deleted_tree/test_data")
    old_ulog = first.dir / "2026-12-22/old.ulg"
    old_ulog.parent.mkdir(parents=True)
    old_ulog.write_bytes(b"old")

    second = _peer(tree, tmp_path / "run2", instance=0, clean=False)
    work2, _, _ = second._stage_native(tree)
    assert work2 == work1 and stored.read_bytes() == b"saved-params" and not (work2 / "test_data").is_symlink()
    assert (work2 / "fs/log").resolve() == second.dir.resolve() and second.artifacts()["ulog"] is None

    third = _peer(tree, tmp_path / "run3", instance=0, clean=True)
    work3, _, _ = third._stage_native(tree)
    assert work3 == work1 and not stored.exists() and (work3 / "fs/log").resolve() == third.dir.resolve()


def test_native_build_prebuilt_and_makefile_invocation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Native build skips ``make`` for a prebuilt binary, invokes ``make px4_sitl_default`` when missing, and checks errors."""
    _forbid_docker(monkeypatch)
    prebuilt = _make_fake_tree(tmp_path / "prebuilt", script="#!/bin/sh\nexit 0\n")
    calls: list[list[str]] = []
    monkeypatch.setattr(native.subprocess, "run", lambda cmd, **kw: calls.append(list(cmd)))
    build(prebuilt, backend="native")
    assert calls == []

    missing = tmp_path / "missing"
    missing.mkdir()
    with pytest.raises(RuntimeError, match="no PX4 tree"):
        build_native(missing)

    unbuilt = tmp_path / "unbuilt"
    unbuilt.mkdir()
    (unbuilt / "Makefile").write_text("px4_sitl_default:\n")
    seen_env: dict[str, str] = {}

    def fake_make(cmd: list[str], *, cwd: Path, env: dict[str, str], check: bool) -> subprocess.CompletedProcess[bytes]:
        assert cmd == ["make", "px4_sitl_default"] and cwd == unbuilt and check is False
        seen_env.update(env)
        _make_executable(unbuilt / "build/px4_sitl_default/bin/px4", "#!/bin/sh\nexit 0\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(native.subprocess, "run", fake_make)
    assert build_native(unbuilt) == unbuilt / "build/px4_sitl_default/bin/px4" and seen_env["NO_PX4_CONTAINERS"] == "1"


def test_native_instance_free_checks_lock_without_docker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """In native mode ``instance_free`` avoids Docker and detects a live child holding ``px4_lock-<instance>``."""
    _forbid_docker(monkeypatch)
    monkeypatch.setenv(BACKEND_ENV, "native")
    for fn in ("hil_free", "offboard_free", "payload_free"):
        monkeypatch.setattr(runner, fn, lambda instance: True)
    lock_file = tmp_path / "px4_lock-7"
    assert native_lock_free(7, lock_dir=tmp_path) and Px4Sitl.instance_free(7)
    script = (
        f"import fcntl, time; f = open({str(lock_file)!r}, 'a+'); "
        "fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB); print('locked', flush=True); time.sleep(30)"
    )
    holder = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"
        assert not native_lock_free(7, lock_dir=tmp_path)
    finally:
        holder.terminate()
        holder.wait(timeout=5.0)
    assert native_lock_free(7, lock_dir=tmp_path)
