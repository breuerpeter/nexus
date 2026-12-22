"""Contract tests for :mod:`nexus_uav._src.peers.instance`."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

import nexus_uav._src.peers.containers as containers
from nexus_uav._src.peers.instance import InstanceClaim, claim_instance, lock_dir, port_free
from nexus_uav._src.peers.px4_sitl import OFFBOARD_PORT, PAYLOAD_PORT
from nexus_uav._src.peers.px4_sitl.runner import Px4Sitl


def test_default_lock_dir_uses_system_tempdir(monkeypatch):
    """Without ``$NEXUS_INSTANCE_LOCK_DIR``, locks live under ``<tempdir>/nexus/instances``."""
    monkeypatch.delenv("NEXUS_INSTANCE_LOCK_DIR", raising=False)
    assert lock_dir() == Path(tempfile.gettempdir()) / "nexus" / "instances"


def test_two_claims_under_different_homes_get_distinct_instances(tmp_path):
    """Two processes with different home folders share the temp lock directory and claim instances 0 and 1."""
    # Point TMPDIR at a fresh folder under tmp_path so the default tempdir path runs hermetically.
    shared_tmp = tmp_path / "shared-tmp"
    shared_tmp.mkdir()
    ready = tmp_path / "first-claimed"
    release = tmp_path / "release-first"

    holder_code = (
        "import os, pathlib, time\n"
        "from nexus_uav._src.peers.instance import claim_instance\n"
        "with claim_instance() as c:\n"
        f"    tmp = pathlib.Path({str(ready)!r} + '.tmp')\n"
        "    tmp.write_text(str(c.instance))\n"
        f"    os.replace(tmp, {str(ready)!r})\n"
        f"    while not pathlib.Path({str(release)!r}).exists():\n"
        "        time.sleep(0.02)\n"
    )
    second_code = (
        "from nexus_uav._src.peers.instance import claim_instance\nwith claim_instance() as c:\n    print(c.instance)\n"
    )

    base_env = {k: v for k, v in os.environ.items() if k != "NEXUS_INSTANCE_LOCK_DIR"}
    env_a = {**base_env, "TMPDIR": str(shared_tmp), "HOME": str(tmp_path / "home-a")}
    env_b = {**base_env, "TMPDIR": str(shared_tmp), "HOME": str(tmp_path / "home-b")}

    proc_a = subprocess.Popen(
        [sys.executable, "-c", holder_code], env=env_a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready.exists() and time.monotonic() < deadline:
            if proc_a.poll() is not None:
                pytest.fail(f"holder exited early: {proc_a.stderr.read()}")
            time.sleep(0.02)
        assert ready.exists(), "first process never claimed an instance"
        first_instance = int(ready.read_text())

        res_b = subprocess.run(
            [sys.executable, "-c", second_code], env=env_b, capture_output=True, text=True, check=True
        )
        second_instance = int(res_b.stdout.strip())
    finally:
        release.write_text("done")
        proc_a.wait(timeout=10.0)

    assert (first_instance, second_instance) == (0, 1)
    assert (shared_tmp / "nexus" / "instances" / "0.lock").exists()
    assert (shared_tmp / "nexus" / "instances" / "1.lock").exists()


def test_claim_instance_releases_lock_if_peer_probe_raises(monkeypatch, tmp_path):
    """If ``instance_free`` raises during claiming, the lock file closes immediately instead of leaking."""
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    class _ExplodingPeer:
        @staticmethod
        def instance_free(instance: int) -> bool:
            raise RuntimeError(f"probe failed on {instance}")

    with pytest.raises(RuntimeError, match="probe failed on 0"):
        claim_instance([_ExplodingPeer])

    with claim_instance() as claimed:
        assert claimed.instance == 0


def test_port_free_probes_both_tcp_and_udp_and_validates_inputs():
    """``port_free`` detects active Transmission Control Protocol (TCP) and User Datagram Protocol (UDP) listeners."""
    tcp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp_sock.bind(("127.0.0.1", 0))
    tcp_sock.listen(1)
    tcp_port = tcp_sock.getsockname()[1]

    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.bind(("127.0.0.1", 0))
    udp_port = udp_sock.getsockname()[1]

    try:
        assert port_free("0.0.0.0", tcp_port, proto="tcp") is False
        assert port_free("0.0.0.0", udp_port, proto="udp") is False
    finally:
        tcp_sock.close()
        udp_sock.close()

    assert port_free("0.0.0.0", tcp_port, proto="tcp") is True
    assert port_free("0.0.0.0", udp_port, proto="udp") is True

    with pytest.raises(ValueError, match="unsupported protocol"):
        port_free("0.0.0.0", tcp_port, proto="sctp")  # type: ignore[arg-type]
    for bad_port in (0, -1, 65536, True):
        with pytest.raises(ValueError, match="port must be an integer"):
            port_free("0.0.0.0", bad_port)  # type: ignore[arg-type]


def test_port_free_honors_claimed_udp_push_port(monkeypatch, tmp_path):
    """``port_free(..., proto='udp')`` returns ``False`` while a push-port lock holds the port."""
    from nexus_uav._src.core.locks import try_claim_push_port

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "locks"))
    # Pick a port free on both UDP and TCP so the TCP assertion can't race an unrelated listener.
    port = 0
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_probe:
            udp_probe.bind(("0.0.0.0", 0))
            candidate = udp_probe.getsockname()[1]
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tcp_probe:
                try:
                    tcp_probe.bind(("0.0.0.0", candidate))
                except OSError:
                    continue
                port = candidate
                break
    assert port > 0

    assert port_free("0.0.0.0", port, proto="udp") is True
    assert port_free("0.0.0.0", port, proto="tcp") is True
    claim = try_claim_push_port(port)
    assert claim is not None
    try:
        assert port_free("0.0.0.0", port, proto="udp") is False
        assert port_free("0.0.0.0", port, proto="tcp") is True
    finally:
        claim.release()
    assert port_free("0.0.0.0", port, proto="udp") is True


@pytest.mark.xdist_group("px4_ports")
def test_holding_udp_14540_marks_px4_instance_0_busy_and_claims_instance_1(monkeypatch, tmp_path):
    """Holding UDP 14540 makes ``Px4Sitl.instance_free(0)`` return ``False`` and ``claim_instance([Px4Sitl])`` pick 1."""

    class _EmptyDaemon:
        class _Containers:
            @staticmethod
            def list(**kwargs):
                return []

        containers = _Containers()

    from nexus_uav._src.peers.px4_sitl import native as px4_native

    monkeypatch.setattr(containers, "client", lambda: _EmptyDaemon())
    monkeypatch.setattr(px4_native, "LOCK_DIR", tmp_path / "px4_locks")
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setenv("NEXUS_PX4_BACKEND", "docker")

    holder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    holder.bind(("0.0.0.0", OFFBOARD_PORT))
    try:
        assert Px4Sitl.instance_free(0) is False
        assert Px4Sitl.instance_free(1) is True
        with claim_instance([Px4Sitl]) as claimed:
            assert isinstance(claimed, InstanceClaim)
            assert claimed.instance == 1
            assert claimed.alive() is True
        assert claimed.alive() is False
    finally:
        holder.close()


@pytest.mark.xdist_group("px4_ports")
def test_holding_udp_14280_marks_px4_instance_0_busy_and_claims_instance_1(monkeypatch, tmp_path):
    """Holding UDP 14280 (onboard payload port) makes ``Px4Sitl.instance_free(0)`` return ``False`` and claims 1."""

    class _EmptyDaemon:
        class _Containers:
            @staticmethod
            def list(**kwargs):
                return []

        containers = _Containers()

    from nexus_uav._src.peers.px4_sitl import native as px4_native

    monkeypatch.setattr(containers, "client", lambda: _EmptyDaemon())
    monkeypatch.setattr(px4_native, "LOCK_DIR", tmp_path / "px4_locks")
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.setenv("NEXUS_PX4_BACKEND", "docker")

    holder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    holder.bind(("0.0.0.0", PAYLOAD_PORT))
    try:
        from nexus_uav._src.peers.px4_sitl.fake import Px4Fake

        assert Px4Sitl.instance_free(0) is False
        assert Px4Sitl.instance_free(1) is True
        assert Px4Fake.instance_free(0) is False
        assert Px4Fake.instance_free(1) is True
        with claim_instance([Px4Sitl]) as claimed:
            assert isinstance(claimed, InstanceClaim)
            assert claimed.instance == 1
    finally:
        holder.close()


def test_claim_instance_refuses_symlinks_without_modifying_target_permissions(monkeypatch, tmp_path):
    """A symlinked lock directory or lock file fails without opening or chmodding the symlink target."""
    import stat

    private = tmp_path / "private_secret"
    private.write_text("do not chmod")
    os.chmod(private, 0o600)

    # 1. Symlinked lock file (existing and dangling) inside a real lock directory.
    locks = tmp_path / "instances"
    locks.mkdir()
    (locks / "0.lock").symlink_to(private)
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(locks))
    with pytest.raises(OSError):
        claim_instance()
    assert stat.S_IMODE(private.stat().st_mode) == 0o600

    dangling_target = tmp_path / "never_created"
    (locks / "0.lock").unlink()
    (locks / "0.lock").symlink_to(dangling_target)
    with pytest.raises(OSError):
        claim_instance()
    assert not dangling_target.exists()

    # 2. Symlinked shared subdirectory under TMPDIR.
    shared_tmp = tmp_path / "shared-tmp"
    (shared_tmp / "nexus").mkdir(parents=True)
    real_dir = tmp_path / "victim_dir"
    real_dir.mkdir()
    os.chmod(real_dir, 0o700)
    (shared_tmp / "nexus" / "instances").symlink_to(real_dir)
    monkeypatch.delenv("NEXUS_INSTANCE_LOCK_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(shared_tmp))
    with pytest.raises(OSError):
        claim_instance()
    assert stat.S_IMODE(real_dir.stat().st_mode) == 0o700


def test_claim_instance_retries_transient_cross_user_permission_race(monkeypatch, tmp_path):
    """A brief PermissionError during another user's directory/file creation retries cleanly and claims an instance."""
    locks = tmp_path / "instances"
    locks.mkdir()
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(locks))

    real_open = os.open
    attempts = {"n": 0}

    def racing_open(path, flags, *args, **kwargs):
        if path == "0.lock" and (flags & os.O_CREAT) and attempts["n"] < 2:
            attempts["n"] += 1
            raise PermissionError("simulated creator pre-fchmod window")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", racing_open)
    with claim_instance() as claimed:
        assert claimed.instance == 0
    assert attempts["n"] == 2


def test_claim_instance_rejects_named_pipe_without_hanging_and_preserves_existing_dir_mode(monkeypatch, tmp_path):
    """A named pipe lock entry fails promptly without hanging; existing dirs keep their mode while new override dirs get 0o1777."""
    import stat

    # 1. Named pipe in lock directory fails promptly (O_NONBLOCK prevents hanging for a writer).
    fifo_dir = tmp_path / "fifo_locks"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / "0.lock")
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(fifo_dir))
    t0 = time.monotonic()
    with pytest.raises(OSError, match="not a regular file"):
        claim_instance()
    assert time.monotonic() - t0 < 2.0

    # 2. Fresh default <tempdir>/nexus/instances under umask 0o077 creates nexus at 0o755 and instances at 0o1777;
    #    existing caller-owned <tempdir>/nexus at 0o700 keeps 0o700 untouched.
    old_umask = os.umask(0o077)
    try:
        fresh_tmp = tmp_path / "fresh_shared_tmp"
        fresh_tmp.mkdir()
        monkeypatch.delenv("NEXUS_INSTANCE_LOCK_DIR", raising=False)
        monkeypatch.setattr(tempfile, "tempdir", str(fresh_tmp))
        with claim_instance() as claimed:
            assert claimed.instance == 0
        assert stat.S_IMODE((fresh_tmp / "nexus").stat().st_mode) == 0o755
        assert stat.S_IMODE((fresh_tmp / "nexus" / "instances").stat().st_mode) == 0o1777

        shared_tmp = tmp_path / "private_shared_tmp"
        nexus_dir = shared_tmp / "nexus"
        nexus_dir.mkdir(parents=True)
        os.chmod(nexus_dir, 0o700)
        monkeypatch.setattr(tempfile, "tempdir", str(shared_tmp))
        with claim_instance() as claimed:
            assert claimed.instance == 0
        assert stat.S_IMODE(nexus_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE((nexus_dir / "instances").stat().st_mode) == 0o1777

        # 3. Newly created NEXUS_INSTANCE_LOCK_DIR gets 0o755 on missing ancestors (even under umask 0o077)
        #    and sticky 0o1777 only on the final lock folder while existing ancestors keep their mode.
        parent = tmp_path / "custom_parent"
        parent.mkdir()
        os.chmod(parent, 0o750)
        missing_ancestor = parent / "app_state"
        new_override = missing_ancestor / "shared_override"
        monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(new_override))
        with claim_instance() as claimed:
            assert claimed.instance == 0
        assert stat.S_IMODE(parent.stat().st_mode) == 0o750
        assert stat.S_IMODE(missing_ancestor.stat().st_mode) == 0o755
        assert stat.S_IMODE(new_override.stat().st_mode) == 0o1777
    finally:
        os.umask(old_umask)

    # 4. Claiming refuses an untrusted symlinked ancestor before NEXUS_INSTANCE_LOCK_DIR without touching target.
    #    Use a world-writable parent so the assertion holds even when tests run as root.
    real_root = tmp_path / "run_lock"
    real_root.mkdir()
    untrusted_parent = tmp_path / "world_writable_parent"
    untrusted_parent.mkdir()
    os.chmod(untrusted_parent, 0o1777)
    sym_ancestor = untrusted_parent / "team_link"
    sym_ancestor.symlink_to(real_root)
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(sym_ancestor / "nexus_locks"))
    with pytest.raises(OSError):
        claim_instance()
    assert not (real_root / "nexus_locks").exists()

    # 5. Search-only (0o711) ancestor directory stays reachable via O_PATH traversal.
    if hasattr(os, "O_PATH"):
        search_only = tmp_path / "search_only_711"
        search_only.mkdir()
        inner_locks = search_only / "shared_locks"
        inner_locks.mkdir()
        os.chmod(search_only, 0o711)
        try:
            monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(inner_locks))
            with claim_instance() as claimed:
                assert claimed.instance == 0
            assert (inner_locks / "0.lock").is_file()
        finally:
            os.chmod(search_only, 0o755)

    # 6. Trusted root-owned system symlink policy and relative/absolute ancestor traversal (such as /var/lock -> ../run/lock).
    import nexus_uav._src.peers.instance as instance_mod

    root_dir = os.stat_result((stat.S_IFDIR | 0o755, 0, 0, 1, 0, 0, 0, 0, 0, 0))
    group_writable_dir = os.stat_result((stat.S_IFDIR | 0o775, 0, 0, 1, 0, 0, 0, 0, 0, 0))
    writable_dir = os.stat_result((stat.S_IFDIR | 0o1777, 0, 0, 1, 0, 0, 0, 0, 0, 0))
    root_link = os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 1, 0, 0, 0, 0, 0, 0))
    user_link = os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 1, 1000, 1000, 0, 0, 0, 0))
    assert instance_mod._is_trusted_system_symlink(root_dir, root_link) is True
    assert instance_mod._is_trusted_system_symlink(group_writable_dir, root_link) is False
    assert instance_mod._is_trusted_system_symlink(writable_dir, root_link) is False
    assert instance_mod._is_trusted_system_symlink(root_dir, user_link) is False

    var_dir = tmp_path / "fake_var"
    var_dir.mkdir()
    rel_link = var_dir / "lock"
    rel_link.symlink_to(Path("..") / "run_lock")
    with monkeypatch.context() as mp:
        mp.setattr(instance_mod, "_is_trusted_system_symlink", lambda _p, _l: True)
        mp.setenv("NEXUS_INSTANCE_LOCK_DIR", str(rel_link / "nexus_locks"))
        with claim_instance() as claimed:
            assert claimed.instance == 0
        assert (real_root / "nexus_locks" / "0.lock").is_file()

    # 7. Relative '..' parent segments inside NEXUS_INSTANCE_LOCK_DIR resolve safely with real symlink checks active,
    #    refuse untrusted symlinks, and don't create stray missing directories before '..'.
    sub_cwd = tmp_path / "project_subdir"
    sub_cwd.mkdir()
    monkeypatch.chdir(sub_cwd)
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", "../relative_shared_locks")
    with claim_instance() as claimed:
        assert claimed.instance == 0
    assert (tmp_path / "relative_shared_locks" / "0.lock").is_file()

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", "../world_writable_parent/team_link/via_rel")
    with pytest.raises(OSError):
        claim_instance()
    assert not (real_root / "via_rel").exists()

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "typo_missing" / ".." / "locks"))
    with pytest.raises(FileNotFoundError):
        claim_instance()
    assert not (tmp_path / "typo_missing").exists()
