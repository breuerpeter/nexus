"""Unit tests for the native host backend of the PX4 Software In The Loop (SITL) peer."""

from __future__ import annotations

import json
import logging
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import nexus_uav._src.peers.containers as containers
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.peers.pins import PeerPin
from nexus_uav._src.peers.px4_sitl import native, replay, runner
from nexus_uav._src.peers.px4_sitl.native import (
    BACKEND_ENV,
    NativePx4Process,
    build_native,
    migrate_store_layout,
    native_build_dir,
    native_build_lock_path,
    native_lock_free,
    prepare_work_dir,
    resolve_backend,
    resolve_log_path,
)
from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl, build, prepare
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


def _hold_flock(lock_file: Path) -> subprocess.Popen[str]:
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    script = (
        f"import fcntl, time; f = open({str(lock_file)!r}, 'a+'); "
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX); print('locked', flush=True); time.sleep(30)"
    )
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None and proc.stdout.readline().strip() == "locked"
    return proc


def _hold_lock(lock_file: Path) -> subprocess.Popen[str]:
    script = (
        f"import fcntl, time; f = open({str(lock_file)!r}, 'a+'); "
        "fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB); print('locked', flush=True); time.sleep(30)"
    )
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None and proc.stdout.readline().strip() == "locked"
    return proc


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


def test_native_etc_staging_overlays_params_battery_serial_and_scrubs_px4_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Staging symlinks untouched startup entries, scrubs ambient ``PX4_*`` vars, and writes host pseudo-terminals."""
    _forbid_docker(monkeypatch)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PX4_SIM_MODEL", "leaked_model")
    monkeypatch.setenv("PX4_NET_INTERFACE", "eth9")
    monkeypatch.setenv("PX4_ESTIMATOR", "ekf2")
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
    work, staged, env = peer._stage_native(tree / "build/px4_sitl_default")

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
    assert not ({"PX4_PARAM_STALE", "PX4_PARAM_MAV_1_MODE", "PX4_NET_INTERFACE", "PX4_ESTIMATOR"} & env.keys())

    # Newer trees lacking px4-rc.params receive parameters through PX4_PARAM_* environment variables instead.
    modern_tree = _make_fake_tree(tmp_path / "px4_modern", script="#!/bin/sh\nexit 0\n", with_params_hook=False)
    modern = _peer(modern_tree, tmp_path / "run_modern", instance=0, params=["SIM_BAT_DRAIN=10"], has_battery=True)
    _, modern_etc, modern_env = modern._stage_native(modern_tree / "build/px4_sitl_default")
    assert modern_env["PX4_PARAM_SIM_BAT_DRAIN"] == "10" and "PX4_UXRCE_DDS_NS" not in modern_env
    assert (modern_etc / "init.d-posix").is_symlink() and "battery_simulator start" in (
        modern_etc / "init.d-posix/rcS"
    ).read_text()


def test_native_lifecycle_artifacts_ulog_and_stop_idempotency(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Native start, alive, confirm_alive, ULog artifact discovery, console capture, and idempotent stop work."""
    _forbid_docker(monkeypatch)
    monkeypatch.setattr(native, "LOCK_DIR", tmp_path / "locks")
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PX4_NET_INTERFACE", "eth9")
    dump_path = tmp_path / "invocation.json"
    fake_px4 = (
        f"#!{sys.executable}\n"
        "import json, os, pathlib, signal, sys, time\n"
        "running = True\n"
        "def stop(*_): globals().__setitem__('running', False)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"pathlib.Path({str(dump_path)!r}).write_text(json.dumps({{'argv': sys.argv[1:], 'cwd': os.getcwd(), "
        "'model': os.environ.get('PX4_SIM_MODEL'), 'host': os.environ.get('PX4_SIM_HOSTNAME'), "
        "'dds_port': os.environ.get('PX4_UXRCE_DDS_PORT'), 'dds_ns': os.environ.get('PX4_UXRCE_DDS_NS'), "
        "'net_if': os.environ.get('PX4_NET_INTERFACE')}))\n"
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
        assert (info["model"], info["host"], info["dds_port"], info["dds_ns"], info["net_if"]) == (
            "none_astro_max",
            "127.0.0.1",
            str(AGENT_PORT + 1),
            "px4_1",
            None,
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
    monkeypatch.setattr(native, "LOCK_DIR", tmp_path / "locks")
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


def test_native_clean_flag_stale_symlinks_and_log_path_guards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Work staging honors ``clean``, blocks storage-root escapes, and refuses deleting non-empty log folders."""
    _forbid_docker(monkeypatch)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("NEXUS_PX4_LOCK_DIR", str(tmp_path / "px4_locks"))
    tree = _make_fake_tree(tmp_path / "px4", script="#!/bin/sh\nexit 0\n")

    first = _peer(tree, tmp_path / "run1", instance=0, clean=False)
    build_dir = tree / "build/px4_sitl_default"
    work1, _, _ = first._stage_native(build_dir)
    stored = work1 / "fs/parameters.bson"
    stored.write_bytes(b"saved-params")
    (work1 / "test_data").symlink_to(tmp_path / "deleted_tree/test_data")
    old_ulog = first.dir / "2026-12-22/old.ulg"
    old_ulog.parent.mkdir(parents=True)
    old_ulog.write_bytes(b"old")

    second = _peer(tree, tmp_path / "run2", instance=0, clean=False)
    work2, _, _ = second._stage_native(build_dir)
    assert work2 == work1 and stored.read_bytes() == b"saved-params" and not (work2 / "test_data").is_symlink()
    assert (work2 / "fs/log").resolve() == second.dir.resolve() and second.artifacts()["ulog"] is None

    third = _peer(tree, tmp_path / "run3", instance=0, clean=True)
    work3, _, _ = third._stage_native(build_dir)
    assert work3 == work1 and not stored.exists() and (work3 / "fs/log").resolve() == third.dir.resolve()

    # Reject absolute, escaping, or symlink-traversing storage roots before creating dirs or unlinking files.
    guarded = tmp_path / "guarded_work"
    guarded.mkdir()
    keep_file = guarded / "keep.txt"
    keep_file.write_text("keep")
    outside = tmp_path / "outside"
    outside.mkdir()
    (guarded / "fs").mkdir()
    (guarded / "fs/archive").symlink_to(outside)
    for bad_root in ("/var", "../0/fs", "../../escape", "fs/../../escape", "./fs/archive/new"):
        with pytest.raises(ValueError, match="storage root"):
            resolve_log_path(guarded, bad_root)
        with pytest.raises(ValueError, match="storage root"):
            prepare_work_dir(guarded, log_dir=tmp_path / "bad_log", storage_root=bad_root, clean=True)
    assert keep_file.read_text() == "keep" and not (outside / "new").exists()

    # Docker run_options shares resolve_log_path and blocks traversal or symlink ancestors before touching disk.
    monkeypatch.setattr(runner, "ensure_image", lambda *a, **kw: "px4-img")
    for bad_root in ("../0/fs", "/var", "./fs/archive/new"):
        bad_tree = _make_fake_tree(tmp_path / f"bad_docker_{abs(hash(bad_root))}", script="#!/bin/sh\nexit 0\n")
        (bad_tree / "build/px4_sitl_default/boardconfig").write_text(f'CONFIG_BOARD_ROOT_PATH="{bad_root}"\n')
        docker_peer = Px4Sitl(
            airframe="astro_max",
            pin=PeerPin(ref=str(bad_tree), source="t"),
            instance=3,
            log_dir=tmp_path / "run_bad_docker",
            backend="docker",
            clean=False,
        )
        docker_peer.tree = bad_tree
        docker_store = tmp_path / "cache/px4_sitl/store/astro_max/3"
        (docker_store / "fs").mkdir(parents=True, exist_ok=True)
        archive_link = docker_store / "fs/archive"
        if not archive_link.is_symlink():
            archive_link.symlink_to(outside)
        with pytest.raises(ValueError, match="storage root"):
            docker_peer.run_options()
    assert not (outside / "new").exists()

    # Replace an empty log dir, such as a Docker bind mount point, and refuse a non-empty dir or file.
    (guarded / "fs/archive").unlink()
    empty_log = guarded / "fs/log"
    empty_log.mkdir(parents=True)
    prepare_work_dir(guarded, log_dir=tmp_path / "log_ok", storage_root="./fs", clean=False)
    assert empty_log.is_symlink()
    empty_log.unlink()
    empty_log.mkdir(parents=True)
    precious = empty_log / "keep.ulg"
    precious.write_bytes(b"precious")
    with pytest.raises(RuntimeError, match="non-empty"):
        prepare_work_dir(guarded, log_dir=tmp_path / "log_refused", storage_root="./fs", clean=False)
    assert precious.read_bytes() == b"precious"

    # Symlinked store ancestors (store, store/<airframe>, store/<airframe>/<instance>) and direct symlinked work
    # must fail before clean=True touches disk, preserving an outside sentinel on both native and Docker backends.
    for idx, rel_link in enumerate((Path("store"), Path("store/astro_max"), Path("store/astro_max/5"))):
        sentinel_dir = tmp_path / f"outside_sentinel_{idx}"
        sentinel_leaf = sentinel_dir / ("astro_max/5" if idx == 0 else ("5" if idx == 1 else "."))
        sentinel_leaf.mkdir(parents=True, exist_ok=True)
        sentinel = sentinel_leaf / "sentinel.txt"
        sentinel.write_text("must-survive")
        cache_dir = tmp_path / f"cache_link_{idx}"
        store_root = cache_dir / "px4_sitl"
        link_path = store_root / rel_link
        link_path.parent.mkdir(parents=True, exist_ok=True)
        link_path.symlink_to(sentinel_dir)
        monkeypatch.setenv("NEXUS_CACHE_DIR", str(cache_dir))

        native_linked = _peer(tree, tmp_path / f"run_native_link_{idx}", instance=5, clean=True)
        with pytest.raises(ValueError, match="symlink"):
            native_linked._stage_native(build_dir)
        assert sentinel.read_text() == "must-survive"

        docker_linked = Px4Sitl(
            airframe="astro_max",
            pin=PeerPin(ref=str(tree), source="t"),
            instance=5,
            log_dir=tmp_path / f"run_docker_link_{idx}",
            backend="docker",
            clean=True,
        )
        docker_linked.tree = tree
        with pytest.raises(ValueError, match="symlink"):
            docker_linked.run_options()
        assert sentinel.read_text() == "must-survive"

    # Direct prepare_work_dir(clean=True) on a symlinked work directory fails in validate_work_dir before rmtree.
    direct_outside = tmp_path / "direct_outside"
    direct_outside.mkdir()
    direct_sentinel = direct_outside / "keep.txt"
    direct_sentinel.write_text("keep")
    direct_link = tmp_path / "direct_work_link"
    direct_link.symlink_to(direct_outside)
    with pytest.raises(ValueError, match="symlink"):
        prepare_work_dir(direct_link, log_dir=tmp_path / "direct_log", storage_root="./fs", clean=True)
    assert direct_sentinel.read_text() == "keep" and not (direct_outside / "fs").exists()

    # A relocated symlinked store_root (<cache>/px4_sitl -> /data/px4) stays valid when descendants aren't symlinks.
    relocated_target = tmp_path / "relocated_px4"
    relocated_target.mkdir()
    relocated_cache = tmp_path / "relocated_cache"
    relocated_cache.mkdir()
    (relocated_cache / "px4_sitl").symlink_to(relocated_target)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(relocated_cache))
    relocated_work = relocated_cache / "px4_sitl/store/astro_max/5"
    assert (
        prepare_work_dir(
            relocated_work,
            log_dir=tmp_path / "relocated_log",
            storage_root="./fs",
            clean=True,
            store_root=relocated_cache / "px4_sitl",
        )
        == relocated_work
    )

    # Actual rmtree failures (other than FileNotFoundError) propagate from both native and Docker clean=True paths.
    clean_cache = tmp_path / "rmtree_cache"
    clean_work = clean_cache / "px4_sitl/store/astro_max/5"
    clean_work.mkdir(parents=True)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(clean_cache))

    def _deny_rmtree(_path: object) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(native.shutil, "rmtree", _deny_rmtree)
    monkeypatch.setattr(runner.shutil, "rmtree", _deny_rmtree)
    with pytest.raises(PermissionError, match="denied"):
        prepare_work_dir(
            clean_work,
            log_dir=tmp_path / "rmtree_log",
            storage_root="./fs",
            clean=True,
            store_root=clean_cache / "px4_sitl",
        )
    docker_denied = Px4Sitl(
        airframe="astro_max",
        pin=PeerPin(ref=str(tree), source="t"),
        instance=5,
        log_dir=tmp_path / "run_docker_denied",
        backend="docker",
        clean=True,
    )
    docker_denied.tree = tree
    with pytest.raises(PermissionError, match="denied"):
        docker_denied.run_options()


def test_out_of_tree_native_build_isolates_docker_tree_and_serializes_locks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Native builds run out-of-tree under the cache root, leave Docker builds untouched, and serialize via flock."""
    _forbid_docker(monkeypatch)
    real_run = subprocess.run
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PX4_NET_INTERFACE", "eth9")

    # 1. Prebuilt-only tree without CMakeLists.txt reuses executable bin/px4 without invoking cmake.
    prebuilt = _make_fake_tree(tmp_path / "prebuilt", script="#!/bin/sh\nexit 0\n")
    calls: list[list[str]] = []
    monkeypatch.setattr(native.subprocess, "run", lambda cmd, **kw: calls.append(list(cmd)))
    build(prebuilt, backend="native")
    assert calls == []

    # 2. Missing tree with no CMakeLists.txt and no bin/px4 raises RuntimeError.
    missing = tmp_path / "missing"
    missing.mkdir()
    with pytest.raises(RuntimeError, match="no PX4 tree"):
        build_native(missing)

    # 3. Source checkout builds out-of-tree via CMake and leaves existing in-tree Docker artifacts untouched.
    checkout_tree = _make_fake_tree(tmp_path / "checkout", script="#!/bin/sh\nexit 0\n")
    (checkout_tree / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\n")
    (checkout_tree / "Makefile").write_text("px4_sitl:\n")
    docker_marker = checkout_tree / "build/px4_sitl_default/docker_artifact.o"
    docker_marker.write_text("from-docker")
    expected_out = native_build_dir(checkout_tree)
    assert expected_out.is_relative_to((tmp_path / "cache/px4_sitl/native_build").resolve())
    assert not expected_out.is_relative_to(checkout_tree.resolve())

    monkeypatch.setattr(native.shutil, "which", lambda tool: "/usr/bin/ninja" if tool == "ninja" else None)
    cmake_calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_cmake(
        cmd: list[str], *, env: dict[str, str], check: bool, **kw: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert check is False and env["NO_PX4_CONTAINERS"] == "1" and "PX4_NET_INTERFACE" not in env
        cmake_calls.append((list(cmd), dict(env)))
        if "-S" in cmd:
            out_dir = Path(cmd[cmd.index("-B") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "CMakeCache.txt").write_text("CONFIG:STRING=px4_sitl_default\n")
            (out_dir / "build.ninja").write_text("rule phony\n")
        else:
            out_dir = Path(cmd[cmd.index("--build") + 1])
            _make_executable(out_dir / "bin/px4", "#!/bin/sh\nexit 0\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(native.subprocess, "run", fake_cmake)
    produced_dir = build_native(checkout_tree)
    assert produced_dir == expected_out
    assert [cmd for cmd, _ in cmake_calls] == [
        [
            "cmake",
            "-S",
            str(checkout_tree.resolve()),
            "-B",
            str(expected_out),
            "-G",
            "Ninja",
            "-DCONFIG=px4_sitl_default",
        ],
        ["cmake", "--build", str(expected_out), "--parallel"],
    ]
    assert docker_marker.read_text() == "from-docker"

    # 4. A second native build reuses the configured out-of-tree build dir and runs incremental cmake --build only.
    incremental_obj = expected_out / "incremental.o"
    incremental_obj.write_text("obj")
    build_native(checkout_tree)
    assert len(cmake_calls) == 3 and cmake_calls[-1][0] == ["cmake", "--build", str(expected_out), "--parallel"]
    assert incremental_obj.exists()

    # 5. rebuild=True resets only the out-of-tree build dir and never touches Docker's in-tree artifacts.
    build_native(checkout_tree, rebuild=True)
    assert len(cmake_calls) == 5 and not incremental_obj.exists() and docker_marker.read_text() == "from-docker"

    # 6. A Docker build on the same checkout leaves the out-of-tree native build untouched and writes no stamp.
    monkeypatch.setattr(runner, "ensure_image", lambda *a, **kw: "px4-img")
    monkeypatch.setattr(runner, "run_container", lambda **kw: b"")
    build(checkout_tree, backend="docker")
    assert (expected_out / "bin/px4").is_file() and docker_marker.read_text() == "from-docker"

    # 7. A failed CMake configure cleans up the partial out-of-tree directory so the next run configures fresh.
    bad_tree = tmp_path / "bad_cfg"
    bad_tree.mkdir()
    (bad_tree / "CMakeLists.txt").write_text("broken\n")
    bad_out = native_build_dir(bad_tree)

    def failing_configure(
        cmd: list[str], *, env: dict[str, str], check: bool, **kw: object
    ) -> subprocess.CompletedProcess[bytes]:
        Path(cmd[cmd.index("-B") + 1]).mkdir(parents=True, exist_ok=True)
        (Path(cmd[cmd.index("-B") + 1]) / "CMakeCache.txt").write_text("partial\n")
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(native.subprocess, "run", failing_configure)
    with pytest.raises(RuntimeError, match="CMake configure failed"):
        build_native(bad_tree)
    assert not bad_out.exists()

    # 8. Out-of-tree sibling lock serializes concurrent builds and blocks builds during shared launch locking.
    lock_file = native_build_lock_path(expected_out)
    assert not lock_file.is_relative_to(checkout_tree.resolve())
    started = threading.Event()
    finished = threading.Event()

    def gated_build(
        cmd: list[str], *, env: dict[str, str], check: bool, **kw: object
    ) -> subprocess.CompletedProcess[bytes]:
        started.set()
        _make_executable(expected_out / "bin/px4", "#!/bin/sh\nexit 0\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(native.subprocess, "run", gated_build)
    holder = _hold_flock(lock_file)
    try:
        worker = threading.Thread(target=lambda: (build_native(checkout_tree), finished.set()))
        worker.start()
        assert not started.wait(timeout=0.3)
    finally:
        holder.terminate()
        holder.wait(timeout=5.0)
    assert started.wait(timeout=5.0) and finished.wait(timeout=5.0)
    worker.join(timeout=5.0)

    # 9. _start_native holds LOCK_SH across staging and launch so concurrent builds wait until start returns.
    for rel, content in (
        ("boardconfig", 'CONFIG_BOARD_ROOT_PATH="./fs"\n'),
        ("etc/init.d-posix/rcS", _SAMPLE_RCS),
        ("etc/init.d-posix/px4-rc.mavlink", _SAMPLE_MAVLINK),
        ("etc/init.d-posix/airframes/80000_none_astro_max", "#!/bin/sh\n"),
    ):
        (expected_out / rel).parent.mkdir(parents=True, exist_ok=True)
        (expected_out / rel).write_text(content)
    _make_executable(expected_out / "bin/px4", f"#!{sys.executable}\nimport time; time.sleep(30)\n")
    monkeypatch.setattr(native, "LOCK_DIR", tmp_path / "locks")
    monkeypatch.setattr(native, "build_native", lambda t: expected_out)
    lock_held_during_stage: list[bool] = []
    real_stage = Px4Sitl._stage_native

    def spy_stage(self: Px4Sitl, bdir: Path) -> tuple[Path, Path, dict[str, str]]:
        probe = real_run(
            [
                sys.executable,
                "-c",
                f"import fcntl; f = open({str(lock_file)!r}, 'a+'); "
                "fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)",
            ],
            check=False,
        )
        lock_held_during_stage.append(probe.returncode != 0)
        return real_stage(self, bdir)

    monkeypatch.setattr(Px4Sitl, "_stage_native", spy_stage)
    launch_peer = _peer(checkout_tree, tmp_path / "run_locked", instance=0)
    launch_peer.start()
    try:
        assert lock_held_during_stage == [True]
    finally:
        launch_peer.stop()


def test_auto_native_refuses_untrusted_replay_log_pin_while_explicit_native_allows_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Implicit macOS ``auto`` backend refuses ULog-selected commits; explicit ``native`` or ``px4`` allows them."""
    _forbid_docker(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    monkeypatch.delenv("NEXUS_PX4_SITL_REF", raising=False)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    make_ran: list[object] = []
    monkeypatch.setattr(native.subprocess, "run", lambda *a, **kw: make_ran.append(a))

    commit = "b" * 40
    log_pin = PeerPin(ref=f"PX4/PX4-Autopilot@{commit}", source=f"{tmp_path / 'flight.ulg'}: ver_sw")
    assert replay.is_log_pin(log_pin)

    # Direct Px4Sitl and prepare refuse a log-selected pin under backend="auto" on macOS before fetching or building.
    peer = Px4Sitl(airframe="astro_max", pin=log_pin, instance=0, log_dir=tmp_path / "run_auto", backend="auto")
    with pytest.raises(ValueError, match=f"backend='auto'.*{BACKEND_ENV}=docker.*{BACKEND_ENV}=native.*px4="):
        peer.start()
    with pytest.raises(ValueError, match=f"backend='auto'.*{BACKEND_ENV}=docker.*{BACKEND_ENV}=native.*px4="):
        prepare(log_pin, backend="auto")
    assert make_ran == []

    # High-level nexus_uav.px4.replay refuses a log-selected commit on macOS under auto before fetch or Sim start.
    ulog_file = pytest.importorskip("tests.peers.px4_sitl.ulog_file")
    from nexus_uav.px4 import replay as run_replay

    ulog = ulog_file.write(tmp_path / "flight.ulg", info={"ver_sw": commit})
    monkeypatch.setattr(replay, "tree", lambda pin: pytest.fail("must refuse before fetching log commit"))
    with pytest.raises(ValueError, match=f"{commit}.*{BACKEND_ENV}=docker.*{BACKEND_ENV}=native.*px4="):
        run_replay(ulog, "astro_max_base", scene="empty")
    assert make_ran == []

    # Explicit NEXUS_PX4_BACKEND=native or backend="native" opts in for trusted local logs.
    replay.check_backend_for_pin(log_pin, backend="native")
    monkeypatch.setenv(BACKEND_ENV, "native")
    replay.check_backend_for_pin(log_pin)
    # Explicit caller px4 pin is never treated as a log-selected pin under auto.
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    caller_pin = PeerPin(ref=f"PX4/PX4-Autopilot@{commit}", source="the replay's px4")
    assert not replay.is_log_pin(caller_pin)
    replay.check_backend_for_pin(caller_pin, backend="auto")


def test_project_catalog_and_preset_px4_pins_require_explicit_trust_for_native_auto(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Project catalog and project preset PX4 pins require explicit trust before native ``backend='auto'`` builds."""
    from nexus_uav._src.config.catalog import CatalogSource
    from nexus_uav._src.peers import pins
    from nexus_uav._src.peers.px4_sitl import checkout

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)
    monkeypatch.delenv(pins.variable(checkout.NAME), raising=False)

    commit = "b" * 40
    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text(f"pins:\n  px4_sitl: evil/PX4-Autopilot@{commit}\n")
    project_src = CatalogSource(kind="project", name="project", path=cat_file)

    cat_pin = checkout.check(pins.resolve(checkout.NAME, [project_src]))
    preset_pin = checkout.check(
        pins.resolve(
            checkout.NAME,
            [],
            preset_pin=(f"evil/PX4-Autopilot@{commit}", "preset custom (project)", "project", "project"),
        )
    )
    for pin in (cat_pin, preset_pin):
        assert pin.from_project is True
        assert "_from_project" not in pin.model_dump()
        assert "from_project" not in pin.model_dump()
        with pytest.raises(
            ValueError, match=rf"project-selected.*{pins.TRUST_PROJECT_PINS_ENV}=1.*{BACKEND_ENV}=native"
        ):
            replay.check_backend_for_pin(pin, backend="auto")

        # Px4Sitl._start_native refuses before fetching or building anything on the host.
        monkeypatch.setattr(checkout, "tree", lambda _pin: pytest.fail("must refuse before fetching project PX4 pin"))
        monkeypatch.setattr(native, "build_native", lambda _tree: pytest.fail("must refuse before native build"))
        peer = Px4Sitl(airframe="astro_max", pin=pin, instance=0, log_dir=tmp_path / "run", backend="auto")
        with pytest.raises(ValueError, match=pins.TRUST_PROJECT_PINS_ENV):
            peer.start()

        # Docker isolation, explicit native opt-in, or NEXUS_TRUST_PROJECT_PINS=1 all allow the pin.
        replay.check_backend_for_pin(pin, backend="docker")
        replay.check_backend_for_pin(pin, backend="native")
        monkeypatch.setenv(BACKEND_ENV, "native")
        replay.check_backend_for_pin(pin)
        monkeypatch.delenv(BACKEND_ENV, raising=False)
        monkeypatch.setenv(pins.TRUST_PROJECT_PINS_ENV, "1")
        replay.check_backend_for_pin(pin, backend="auto")
        monkeypatch.delenv(pins.TRUST_PROJECT_PINS_ENV, raising=False)

    # Explicit environment override clears project origin and runs under backend="auto".
    monkeypatch.setenv(pins.variable(checkout.NAME), f"PX4/PX4-Autopilot@{commit}")
    env_pin = checkout.check(pins.resolve(checkout.NAME, [project_src]))
    assert env_pin.from_project is False
    replay.check_backend_for_pin(env_pin, backend="auto")


def test_native_start_checks_lock_before_and_after_build_without_wiping_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Starting on a locked native instance raises before ``clean=True`` wipes its store (pre- and post-build)."""
    _forbid_docker(monkeypatch)
    locks = tmp_path / "locks"
    locks.mkdir()
    monkeypatch.setattr(native, "LOCK_DIR", locks)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    tree = _make_fake_tree(tmp_path / "px4", script="#!/bin/sh\nsleep 30\n")
    store = tmp_path / "cache/px4_sitl/store/astro_max/4"
    stored = store / "fs/parameters.bson"
    stored.parent.mkdir(parents=True)
    stored.write_bytes(b"live-instance-state")

    holder = _hold_lock(locks / "px4_lock-4")
    try:
        peer = _peer(tree, tmp_path / "run_pre", instance=4, clean=True)
        with pytest.raises(RuntimeError, match=r"instance 4 is unavailable.*px4_lock-4.*orphaned"):
            peer.start()
        assert stored.read_bytes() == b"live-instance-state"
    finally:
        holder.terminate()
        holder.wait(timeout=5.0)

    # Also verify the post-build recheck catches a lock acquired while build_native was running.
    post_holder: list[subprocess.Popen[str]] = []

    def build_while_lock_taken(t: Path) -> Path:
        post_holder.append(_hold_lock(locks / "px4_lock-4"))
        return t / "build/px4_sitl_default"

    monkeypatch.setattr(native, "build_native", build_while_lock_taken)
    try:
        peer2 = _peer(tree, tmp_path / "run_post", instance=4, clean=True)
        with pytest.raises(RuntimeError, match="instance 4 is unavailable"):
            peer2.start()
        assert stored.read_bytes() == b"live-instance-state"
    finally:
        for proc in post_holder:
            proc.terminate()
            proc.wait(timeout=5.0)


def test_native_instance_free_lock_permission_and_backend_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``instance_free`` isolates locks, treats unreadable lock files as busy, and honors instance ``backend``."""
    locks = tmp_path / "locks"
    locks.mkdir()
    monkeypatch.setattr(native, "LOCK_DIR", locks)
    for fn in ("hil_free", "offboard_free", "payload_free"):
        monkeypatch.setattr(runner, fn, lambda instance: True)

    _forbid_docker(monkeypatch)
    monkeypatch.setenv(BACKEND_ENV, "native")
    assert Px4Sitl.instance_free(7) is True
    holder = _hold_lock(locks / "px4_lock-7")
    try:
        assert Px4Sitl.instance_free(7) is False
    finally:
        holder.terminate()
        holder.wait(timeout=5.0)
    assert Px4Sitl.instance_free(7) is True

    # PermissionError opening an existing lock file must return False (never free).
    monkeypatch.setattr(os, "open", lambda *a, **kw: (_ for _ in ()).throw(PermissionError("denied")))
    assert native_lock_free(7, lock_dir=locks) is False

    # Instance-level instance_free honors explicit peer.backend regardless of env or platform.
    monkeypatch.undo()
    monkeypatch.setattr(native, "LOCK_DIR", locks)
    for fn in ("hil_free", "offboard_free", "payload_free"):
        monkeypatch.setattr(runner, fn, lambda instance: True)

    monkeypatch.setenv(BACKEND_ENV, "docker")
    _forbid_docker(monkeypatch)
    native_peer = _peer(tmp_path, tmp_path / "run_native", instance=0)
    assert native_peer.instance_free(7) is True

    docker_calls: list[str] = []

    class _Client:
        class images:
            @staticmethod
            def get(_tag: str) -> object:
                return object()

        class containers:
            @staticmethod
            def list(**kwargs: object) -> list[object]:
                docker_calls.append("list")
                return []

    monkeypatch.setenv(BACKEND_ENV, "native")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(containers, "client", lambda: _Client())
    docker_peer = Px4Sitl(
        airframe="astro_max", pin=PeerPin(ref=str(tmp_path), source="t"), instance=0, log_dir=tmp_path, backend="docker"
    )
    assert docker_peer.instance_free(7) is True and docker_calls == ["list"]

    # Docker backend also honors the host native PX4 lock (including via NEXUS_PX4_LOCK_DIR for containerized
    # launchers) so an orphaned native PX4 never collides with a container or loses its store under clean=True.
    docker_calls.clear()
    host_locks = tmp_path / "host_tmp_locks"
    host_locks.mkdir()
    monkeypatch.setenv(native.LOCK_DIR_ENV, str(host_locks))
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "docker_lock_cache"))
    docker_tree = _make_fake_tree(tmp_path / "docker_lock_tree", script="#!/bin/sh\nexit 0\n")
    stored = tmp_path / "docker_lock_cache/px4_sitl/store/astro_max/7/fs/parameters.bson"
    stored.parent.mkdir(parents=True)
    stored.write_bytes(b"live-native-params")
    docker_clean = Px4Sitl(
        airframe="astro_max",
        pin=PeerPin(ref=str(docker_tree), source="t"),
        instance=7,
        log_dir=tmp_path / "docker_lock_run",
        backend="docker",
        clean=True,
    )
    docker_clean.tree = docker_tree

    holder_docker = _hold_lock(host_locks / "px4_lock-7")
    try:
        assert docker_peer.instance_free(7) is False and docker_calls == []
        with pytest.raises(RuntimeError, match="px4_lock-7"):
            docker_clean.run_options()
        assert stored.read_bytes() == b"live-native-params"
    finally:
        holder_docker.terminate()
        holder_docker.wait(timeout=5.0)
    assert docker_peer.instance_free(7) is True and docker_calls == ["list"]


def test_build_native_includes_stdout_and_stderr_on_configure_and_build_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Failed native CMake configure and build errors preserve both stdout and stderr lines."""
    _forbid_docker(monkeypatch)
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(native.shutil, "which", lambda tool: None)
    real_run = subprocess.run

    # 1. Failed CMake configure writes cause to stdout and error summary to stderr; both appear in RuntimeError.
    cfg_tree = tmp_path / "bad_configure"
    cfg_tree.mkdir()
    (cfg_tree / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\n")
    cfg_out = native_build_dir(cfg_tree)

    def run_failing_configure(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        script = (
            "import sys; "
            "print('CMake stdout detail: missing generator dep'); "
            "print('CMake Error at CMakeLists.txt:1', file=sys.stderr); "
            "sys.exit(1)"
        )
        return real_run([sys.executable, "-c", script], **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(native.subprocess, "run", run_failing_configure)
    with pytest.raises(RuntimeError) as cfg_err:
        build_native(cfg_tree)
    assert (
        "CMake configure failed" in str(cfg_err.value),
        "CMake stdout detail: missing generator dep" in str(cfg_err.value),
        "CMake Error at CMakeLists.txt:1" in str(cfg_err.value),
        not cfg_out.exists(),
    ) == (True, True, True, True), str(cfg_err.value)

    # 2. Failed CMake build writes Ninja FAILED + Python traceback to stdout and summary to stderr; both appear.
    build_tree = tmp_path / "bad_build"
    build_tree.mkdir()
    (build_tree / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\n")
    build_out = native_build_dir(build_tree)
    build_out.mkdir(parents=True)
    (build_out / "CMakeCache.txt").write_text("CONFIG:STRING=px4_sitl_default\n")
    (build_out / "build.ninja").write_text("rule phony\n")

    def run_failing_build(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        script = (
            "import sys; "
            "print('FAILED: msg/topics_sources/uORBTopics.cpp'); "
            "print(\"ModuleNotFoundError: No module named 'lark'\"); "
            "print('ninja: build stopped: subcommand failed.', file=sys.stderr); "
            "sys.exit(2)"
        )
        return real_run([sys.executable, "-c", script], **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(native.subprocess, "run", run_failing_build)
    with pytest.raises(RuntimeError) as build_err:
        build_native(build_tree)
    assert (
        "native PX4 SITL build failed" in str(build_err.value),
        "FAILED: msg/topics_sources/uORBTopics.cpp" in str(build_err.value),
        "ModuleNotFoundError: No module named 'lark'" in str(build_err.value),
        "ninja: build stopped: subcommand failed." in str(build_err.value),
    ) == (True, True, True, True), str(build_err.value)


def test_migrate_store_layout_upgrades_persisted_files_preserves_overlays_and_warns_on_conflicts_or_fallback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Layout migration moves allowlisted PX4 state files into ``fs/``, keeps overlays at root, and never clobbers."""
    upgrade = tmp_path / "upgrade"
    upgrade.mkdir()
    persisted = {"parameters.bson": b"p1", "parameters_backup.bson": b"p2", "dataman": b"m1", "dataman.backup": b"m2"}
    overlays = {
        "rcS": "#!/bin/sh\n",
        "px4-rc.params": "param set A 1\n",
        "px4-rc.mavlink": "#!/bin/sh\n",
        "serial.post": "mavlink start\n",
    }
    for name, data in persisted.items():
        (upgrade / name).write_bytes(data)
    for name, text in overlays.items():
        (upgrade / name).write_text(text)
    with caplog.at_level(logging.INFO, logger="nexus"):
        migrate_store_layout(upgrade, "./fs")
    assert all(not (upgrade / n).exists() and (upgrade / "fs" / n).read_bytes() == d for n, d in persisted.items())
    assert all((upgrade / n).read_text() == t and not (upgrade / "fs" / n).exists() for n, t in overlays.items())
    info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(info_msgs) == 1 and all(n in info_msgs[0] for n in persisted)

    # No-op upgrade avoids creating empty fs/; conflicts preserve targets with a warning; fallback warns without moving.
    noop = tmp_path / "noop"
    noop.mkdir()
    (noop / "rcS").write_text("#!/bin/sh\n")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="nexus"):
        migrate_store_layout(noop, "./fs")
    assert not (noop / "fs").exists() and caplog.records == []

    conflict = tmp_path / "conflict"
    (conflict / "fs").mkdir(parents=True)
    (conflict / "parameters.bson").write_bytes(b"old")
    (conflict / "dataman").write_bytes(b"old-m")
    (conflict / "fs/parameters.bson").write_bytes(b"cur")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="nexus"):
        migrate_store_layout(conflict, "./fs")
    assert (conflict / "fs/parameters.bson").read_bytes() == b"cur" and (
        conflict / "parameters.bson"
    ).read_bytes() == b"old"
    assert not (conflict / "dataman").exists() and (conflict / "fs/dataman").read_bytes() == b"old-m"
    assert [
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "parameters.bson" in r.getMessage()
    ]

    fallback = tmp_path / "fallback"
    (fallback / "fs").mkdir(parents=True)
    (fallback / "fs/parameters.bson").write_bytes(b"new-p")
    (fallback / "fs/dataman").write_bytes(b"new-m")
    (fallback / "dataman").write_bytes(b"root-m")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nexus"):
        migrate_store_layout(fallback, ".")
    assert not (fallback / "parameters.bson").exists() and (fallback / "fs/parameters.bson").read_bytes() == b"new-p"
    fb_warn = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(fb_warn) == 1 and "parameters.bson" in fb_warn[0] and "dataman" not in fb_warn[0]


def test_migrate_store_layout_blocks_symlinks_and_prepare_work_dir_honors_clean(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Migration never follows or moves symlinks, and ``prepare_work_dir`` migrates only when ``clean=False``."""
    outside = tmp_path / "outside"
    outside.mkdir()
    secret, dangling = outside / "secret.bson", outside / "never_created.bson"
    secret.write_bytes(b"secret")
    (outside / "parameters.bson").write_bytes(b"outside")

    # Migration skips symlinked sources, preserves dangling target symlinks, and blocks symlinked fs/.
    sym_src = tmp_path / "sym_src"
    sym_src.mkdir()
    (sym_src / "parameters.bson").symlink_to(secret)
    with caplog.at_level(logging.WARNING, logger="nexus"):
        migrate_store_layout(sym_src, "./fs")
    assert not (sym_src / "fs").exists() and secret.read_bytes() == b"secret"
    assert any("parameters.bson" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)

    sym_dst = tmp_path / "sym_dst"
    (sym_dst / "fs").mkdir(parents=True)
    (sym_dst / "fs/parameters.bson").symlink_to(dangling)
    (sym_dst / "parameters.bson").write_bytes(b"legacy")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nexus"):
        migrate_store_layout(sym_dst, "./fs")
    assert (
        (sym_dst / "fs/parameters.bson").is_symlink()
        and not dangling.exists()
        and (sym_dst / "parameters.bson").read_bytes() == b"legacy"
    )
    assert any("parameters.bson" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)

    sym_fs = tmp_path / "sym_fs"
    sym_fs.mkdir()
    (sym_fs / "fs").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        migrate_store_layout(sym_fs, "./fs")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="nexus"):
        migrate_store_layout(sym_fs, ".")
    assert caplog.records == []

    # prepare_work_dir migrates when clean=False and skips migration when clean=True.
    work_keep, work_clean = tmp_path / "work_keep", tmp_path / "work_clean"
    work_keep.mkdir()
    (work_keep / "parameters.bson").write_bytes(b"keep")
    (work_keep / "rcS").write_text("#!/bin/sh\n")
    prepare_work_dir(work_keep, log_dir=tmp_path / "log_keep", storage_root="./fs", clean=False)
    assert (
        not (work_keep / "parameters.bson").exists()
        and (work_keep / "fs/parameters.bson").read_bytes() == b"keep"
        and (work_keep / "rcS").read_text() == "#!/bin/sh\n"
    )

    work_clean.mkdir()
    (work_clean / "parameters.bson").write_bytes(b"wipe")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="nexus"):
        prepare_work_dir(work_clean, log_dir=tmp_path / "log_clean", storage_root="./fs", clean=True)
    assert (
        not (work_clean / "parameters.bson").exists()
        and not (work_clean / "fs/parameters.bson").exists()
        and not any("migrated" in r.getMessage() for r in caplog.records)
    )


def test_native_exec_command_invokes_built_applet_and_handles_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Native ``Px4Sitl.exec_command`` executes real ``px4-<applet>`` symlinks against the daemon and kills timed-out calls."""
    _forbid_docker(monkeypatch)
    monkeypatch.setattr(native, "LOCK_DIR", tmp_path / "locks")
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "cache"))
    fake_px4 = (
        f"#!{sys.executable}\n"
        "import os, pathlib, signal, socket, sys, time\n"
        "base = os.path.basename(sys.argv[0])\n"
        "if base.startswith('px4-'):\n"
        "    assert sys.argv[1] == '--instance'\n"
        "    inst, applet, rest = sys.argv[2], base[4:], sys.argv[3:]\n"
        "    if applet == 'hang':\n"
        "        pathlib.Path('hang.pid').write_text(str(os.getpid()))\n"
        "        time.sleep(30)\n"
        "    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
        "    c.connect(f'px4-{inst}.sock')\n"
        "    c.sendall(' '.join([applet, *rest]).encode())\n"
        "    c.shutdown(socket.SHUT_WR)\n"
        "    reply = c.recv(4096).decode()\n"
        "    rc, body = reply.split(':', 1)\n"
        "    if rc == '0':\n"
        "        sys.stdout.write(body); sys.stderr.write('warn: benign\\n')\n"
        "    else:\n"
        "        sys.stderr.write(body)\n"
        "    sys.exit(int(rc))\n"
        "inst = sys.argv[sys.argv.index('-i') + 1]\n"
        "srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
        "srv.bind(f'px4-{inst}.sock'); srv.listen(4); srv.settimeout(0.05)\n"
        "running = True\n"
        "signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__('running', False))\n"
        "while running:\n"
        "    try: conn, _ = srv.accept()\n"
        "    except TimeoutError: continue\n"
        "    cmd = conn.recv(4096).decode()\n"
        "    msg = f'0:inst={inst} cwd={os.getcwd()} cmd={cmd}\\n' if not cmd.startswith('fail') else '1:unknown cmd\\n'\n"
        "    conn.sendall(msg.encode()); conn.close()\n"
    )
    tree = _make_fake_tree(tmp_path / "px4", script=fake_px4)
    bin_dir = tree / "build/px4_sitl_default/bin"
    for applet in ("px4-commander", "px4-listener", "px4-fail", "px4-hang"):
        (bin_dir / applet).symlink_to("px4")
    peer = _peer(tree, tmp_path / "run", instance=2)
    with pytest.raises(RuntimeError, match="not running"):
        peer.exec_command("commander status")
    peer.start()
    try:
        work = (tmp_path / "cache/px4_sitl/store/astro_max/2").resolve()
        deadline = time.monotonic() + 5.0
        while not (work / "px4-2.sock").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert peer.exec_command("commander status", timeout=5.0) == f"inst=2 cwd={work} cmd=commander status\n"
        assert (
            peer.exec_command(["px4-listener", "vehicle_local_position", "-n", "1"])
            == f"inst=2 cwd={work} cmd=listener vehicle_local_position -n 1\n"
        )
        with pytest.raises(RuntimeError, match=r"exit code 1.*unknown cmd"):
            peer.exec_command("fail bad")
        with pytest.raises(TimeoutError, match="timed out"):
            peer.exec_command("hang", timeout=0.1)
        if (pid_file := work / "hang.pid").exists():
            with pytest.raises(ProcessLookupError):
                os.kill(int(pid_file.read_text()), 0)
        with pytest.raises(RuntimeError, match="px4-bogus"):
            peer.exec_command("bogus")
    finally:
        peer.stop()
    with pytest.raises(RuntimeError, match="not running"):
        peer.exec_command("commander status")
