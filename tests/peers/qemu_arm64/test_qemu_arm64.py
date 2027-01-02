"""CPU unit and integration tests for generic ``QemuArm64Peer`` and ``QemuArm64Fake``.

Covers Quick Emulator (QEMU) ARM64 boot configuration, Peripheral Component Interconnect (PCI) serial
Universal Asynchronous Receiver-Transmitter (UART) wiring, remote archive resolution, and run-configured
launches with zero Universal Scene Description (USD) schemas.
"""

from __future__ import annotations

import hashlib
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import tarfile
import threading
import time
import tty
from pathlib import Path
from typing import ClassVar

import pytest
import yaml

import nexus_uav as nx
import nexus_uav._src.build.launch as L
import nexus_uav._src.peers.qemu_arm64.runner as runner
from nexus_uav._src.api.args import sim_argparser
from nexus_uav._src.cli.main import main as cli_main
from nexus_uav._src.config import CatalogValueError, LaunchConfig
from nexus_uav._src.core.context import BuildContext
from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.core.plugins import canonical_peer_name
from nexus_uav._src.peers.qemu_arm64 import (
    BOOT_TIMEOUT,
    DEFAULT_MEM,
    DEFAULT_SMP,
    SSH_PORT,
    PortForward,
    QemuArm64Fake,
    QemuArm64Peer,
    check_pin,
    command,
    forwards,
    image,
    knobs,
    parse_forwards,
    prepare,
)
from nexus_uav._src.peers.serial import SerialLink
from nexus_uav.companion import QemuArm64Fake as PublicQemuArm64Fake
from nexus_uav.companion import QemuArm64Peer as PublicQemuArm64Peer
from nexus_uav.sdk import PeerPin, ProcessPeer
from tests.usd import sensor_vehicle as sv


def _image_dir(tmp_path: Path, *, name: str = "deploy", conf: str | None = None) -> Path:
    """Create a minimal Yocto-like deploy folder with ``Image``, raw ``.ext4``, and optional ``qemuboot.conf``."""
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Image").write_bytes(b"arm64-kernel")
    (folder / "guest-image-qemuarm64.ext4").write_bytes(b"arm64-rootfs")
    if conf is not None:
        (folder / "guest-image-qemuarm64.qemuboot.conf").write_text(conf, encoding="utf-8")
    return folder


def _build_tar(tmp_path: Path, *, compress_zst: bool = False, wrap_dir: str | None = None) -> tuple[Path, str]:
    """Create a guest ``.tar`` archive (optionally with ``.ext4.zst`` or a wrapper dir) and return ``(tar, sha256)``."""
    source = tmp_path / "tar_source"
    source.mkdir(parents=True, exist_ok=True)
    (source / "Image").write_bytes(b"kernel-payload")
    rootfs = source / "guest-qemuarm64.ext4"
    rootfs.write_bytes(b"rootfs-payload")
    names = ["Image", "guest-qemuarm64.qemuboot.conf"]
    if compress_zst:
        subprocess.run(["zstd", "-q", "--rm", str(rootfs)], check=True)
        names.append("guest-qemuarm64.ext4.zst")
    else:
        names.append("guest-qemuarm64.ext4")
    (source / "guest-qemuarm64.qemuboot.conf").write_text("qb_mem = -m 1024\nqb_smp = -smp 2\n", encoding="utf-8")
    tar_path = tmp_path / "guest-arm64.tar"
    with tarfile.open(tar_path, "w") as archive:
        for fname in names:
            arcname = f"{wrap_dir}/{fname}" if wrap_dir else fname
            archive.add(source / fname, arcname=arcname)
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    return tar_path, sha


def _free_loopback_port() -> int:
    """Return an unused loopback Transmission Control Protocol (TCP) port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _StandInAutopilot:
    """Stand-in flight controller peer recording start events and driving bytes over its wired serial end."""

    name = "px4_sitl"
    clock = "stepped"
    check_pin = staticmethod(lambda pin: pin)
    events: ClassVar[list[str]] = []
    made: ClassVar[list[_StandInAutopilot]] = []

    @classmethod
    def from_usd(cls, ctx, attrs):
        return cls(**attrs, instance=ctx.run_instance, serial=dict(ctx.serial))

    def bind_run(self, ctx):
        self.instance = int(ctx.run_instance)
        self.serial = dict(ctx.serial)
        return self

    def __init__(self, *, instance: int = 0, serial=(), **run) -> None:
        del run
        self.instance = instance
        self.serial: dict[str, str] = dict(serial)
        self._fd: int | None = None
        self._up = False
        type(self).made.append(self)

    def start(self) -> None:
        type(self).events.append("start")
        path = next(iter(self.serial.values()), None)
        if path:
            fd = os.open(path, os.O_RDWR | os.O_NOCTTY)
            if os.isatty(fd):
                tty.setraw(fd)
            self._fd = fd
        self._up = True

    def stop(self) -> None:
        self._up = False
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def alive(self) -> bool:
        return self._up

    def send(self, data: bytes) -> None:
        assert self._fd is not None
        os.write(self._fd, data)

    def recv_exact(self, size: int, timeout: float = 3.0) -> bytes:
        assert self._fd is not None
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while len(buf) < size and time.monotonic() < deadline:
            remaining = max(0.01, deadline - time.monotonic())
            if not select.select([self._fd], [], [], min(0.05, remaining))[0]:
                continue
            chunk = os.read(self._fd, size - len(buf))
            if chunk:
                buf.extend(chunk)
        return bytes(buf)


def test_public_companion_exports_resolve_qemu_arm64_classes():
    """``nexus_uav.companion`` exports ``QemuArm64Peer`` and ``QemuArm64Fake`` on the explicit peer contract."""
    assert PublicQemuArm64Peer is QemuArm64Peer
    assert PublicQemuArm64Fake is QemuArm64Fake
    assert issubclass(QemuArm64Peer, ProcessPeer)
    assert isinstance(QemuArm64Fake(), nx.Peer)
    assert (QemuArm64Peer.name, QemuArm64Peer.clock) == ("qemu_arm64", "free")
    assert (QemuArm64Fake.name, QemuArm64Fake.clock) == ("qemu_arm64", "free")
    assert canonical_peer_name("qemu") == "qemu"
    assert canonical_peer_name(" qemu_arm64 ") == "qemu_arm64"


def test_qemuboot_conf_parsing_and_defaults(tmp_path):
    """``knobs`` parses Yocto ``qemuboot.conf`` entries including K/M/G memory units and rejects invalid values."""
    assert knobs(None) == {"mem": DEFAULT_MEM, "smp": DEFAULT_SMP, "append": ""}

    conf = tmp_path / "guest.qemuboot.conf"
    conf.write_text(
        "[config_bsp]\n"
        "# comment line\n"
        "; another comment\n"
        "qb_mem = -m 2048\n"
        "qb_smp = -smp 2\n"
        "qb_kernel_cmdline_append = quiet loglevel=3\n",
        encoding="utf-8",
    )
    assert knobs(conf) == {"mem": "2048", "smp": "2", "append": "quiet loglevel=3"}

    plain = tmp_path / "qemuboot.conf"
    plain.write_text("qb_mem = 1024\nqb_smp = 1\n", encoding="utf-8")
    assert knobs(plain) == {"mem": "1024", "smp": "1", "append": ""}

    for mem_expr, expected_mib in (
        ("-m 3072", "3072"),
        ("-m 512M", "512"),
        ("-m 512MiB", "512"),
        ("-m 2G", "2048"),
        ("-m 2GiB", "2048"),
        ("-m size=2G", "2048"),
        ("-m 2048K", "2"),
    ):
        unit_conf = tmp_path / "units.qemuboot.conf"
        unit_conf.write_text(f"qb_mem = {mem_expr}\nqb_smp = -smp cpus=3\n", encoding="utf-8")
        assert knobs(unit_conf) == {"mem": expected_mib, "smp": "3", "append": ""}

    for bad_line in ("qb_mem = -m 2X\n", "qb_mem = -m 0\n", "qb_mem = -m 512K\n", "qb_smp = -smp 0\n"):
        bad_conf = tmp_path / "bad.qemuboot.conf"
        bad_conf.write_text(bad_line, encoding="utf-8")
        with pytest.raises(ValueError, match="qb_"):
            knobs(bad_conf)


def test_parse_forwards_and_port_map_validation():
    """``parse_forwards`` and ``forwards`` normalize custom forwards, keep loopback SSH by default, and reject bad rules."""
    default = parse_forwards()
    assert default == {"ssh": PortForward(host_port=SSH_PORT, guest_port=22, host="127.0.0.1")}

    custom = parse_forwards(
        {
            "gcs": (5790, 5790, "0.0.0.0"),
            "rtsp": {"host_port": 8555, "guest_port": 8555, "host": "127.0.0.1", "faultable": False},
            "http": 8080,
        }
    )
    assert custom["gcs"] == PortForward(5790, 5790, "0.0.0.0", True)
    assert custom["rtsp"] == PortForward(8555, 8555, "127.0.0.1", False)
    assert custom["http"] == PortForward(8080, 8080, "127.0.0.1", True)
    assert custom["ssh"] == PortForward(SSH_PORT, 22, "127.0.0.1", True)

    mapped = forwards(3, custom)
    assert mapped == {
        "gcs": {"protocol": "tcp", "host": "0.0.0.0", "port": 5793},
        "rtsp": {"protocol": "tcp", "host": "127.0.0.1", "port": 8558, "faultable": False},
        "http": {"protocol": "tcp", "host": "127.0.0.1", "port": 8083},
        "ssh": {"protocol": "tcp", "host": "127.0.0.1", "port": SSH_PORT + 3},
    }

    assert parse_forwards({}, ssh_port=None) == {}

    with pytest.raises(ValueError, match="conflicts with"):
        parse_forwards({"a": (5790, 5790, "0.0.0.0"), "b": (5790, 5791, "127.0.0.1")})
    with pytest.raises(ValueError, match="host_port"):
        PortForward(host_port=0, guest_port=22)
    with pytest.raises(ValueError, match="invalid forward bind host"):
        PortForward(host_port=2222, guest_port=22, host="127.0.0.1,hostfwd=tcp::1-:1")
    with pytest.raises(ValueError, match="IPv4"):
        PortForward(host_port=2222, guest_port=22, host="::1")
    with pytest.raises(ValueError, match="IPv4"):
        parse_forwards({"ssh": (2222, 22, "::1")})
    with pytest.raises(ValueError, match="unexpected key"):
        parse_forwards({"gcs": {"host_port": 5790, "guest_port": 5790, "bogus": 1}})
    with pytest.raises(ValueError, match="65535"):
        forwards(10, {"high": PortForward(65530, 80)})
    for reserved_name in ("offboard", "hil", "gimbal", "xrce", "autopilot"):
        with pytest.raises(ValueError, match="reserved"):
            parse_forwards({reserved_name: (8080, 80)})


def test_command_builds_qemu_aarch64_cmdline_with_uart_overlay_and_forwards(tmp_path):
    """``command`` constructs the ``qemu-system-aarch64`` boot line with ``snapshot=on``, PCI serial UART, and forwards."""
    folder = _image_dir(
        tmp_path,
        conf="qb_mem = -m 2048\nqb_smp = -smp 2\nqb_kernel_cmdline_append = console=ttyS0,115200\n",
    )
    knob = knobs(folder / "guest-image-qemuarm64.qemuboot.conf")
    pf = parse_forwards(
        {
            "gcs": (5790, 5790, "0.0.0.0"),
            "rtsp": (8555, 8555, "127.0.0.1"),
            "ssh": (2222, 22, "127.0.0.1"),
        }
    )
    argv = command(folder / "Image", folder / "guest-image-qemuarm64.ext4", knob, "/dev/pts/7", 3, port_forwards=pf)
    line = " ".join(argv)
    netdev = argv[argv.index("-netdev") + 1]
    append = argv[argv.index("-append") + 1]

    assert argv[0] == "qemu-system-aarch64"
    assert "-machine virt -cpu cortex-a53" in line
    assert "-smp 2 -m 2048" in line
    assert "format=raw,snapshot=on" in line
    assert "-device virtio-blk-pci,drive=disk0" in line
    assert "-device virtio-net-pci,netdev=net0,romfile=" in line
    assert "-chardev serial,id=uart0,path=/dev/pts/7 -device pci-serial,chardev=uart0" in line
    assert "console=ttyS0,115200" in append
    assert "mem=2048M" in append
    assert "hostfwd=tcp:0.0.0.0:5793-:5790" in netdev
    assert "hostfwd=tcp:127.0.0.1:8558-:8555" in netdev
    assert "hostfwd=tcp:127.0.0.1:2225-:22" in netdev
    assert argv[-1] == "-nographic"

    # Without a wired serial endpoint or forwards, omit pci-serial and keep bare user networking.
    standalone = command(folder / "Image", folder / "guest-image-qemuarm64.ext4", knob, None, 0, port_forwards={})
    assert "pci-serial" not in " ".join(standalone)
    assert standalone[standalone.index("-netdev") + 1] == "user,id=net0"


@pytest.mark.parametrize(
    "ref",
    [
        "https://example.com/images/guest.tar@" + "a" * 64,
        "github://acme/companion-os/releases/v1.0.0/guest-arm64.tar@" + "b" * 64,
        "s3://example-bucket/images/guest.tar@" + "c" * 64,
        "file:///tmp/guest.tar@" + "f" * 64,
    ],
)
def test_check_pin_accepts_valid_remote_archive_refs(ref):
    """``check_pin`` accepts ``https://``, ``github://``, ``s3://``, and ``file://`` ``<URL>@<sha256>`` pins."""
    pin = PeerPin(ref=ref, source="test")
    assert check_pin(pin).ref == ref


@pytest.mark.parametrize(
    "ref",
    [
        "ftp://example.com/guest.tar@" + "a" * 64,
        "https://example.com/guest.tar@not-a-sha",
        "https://example.com/guest.tar",
        "github://acme/repo/not-releases/v1/guest.tar@" + "a" * 64,
        "s3://bucket-only@" + "a" * 64,
        "no-such-deploy-dir",
        "",
    ],
    ids=["scheme", "bad-sha", "missing-sha", "bad-github", "bad-s3", "missing-dir", "empty"],
)
def test_check_pin_rejects_invalid_refs_naming_source(ref):
    """Invalid archive references and missing directories fail ``check_pin`` naming their pin source."""
    with pytest.raises(ValueError, match="custom-pin-source"):
        check_pin(PeerPin(ref=ref, source="custom-pin-source"))


def test_check_pin_validates_local_yocto_deploy_directory(tmp_path):
    """Local Yocto deploy directories pass with ``Image`` + raw ``.ext4`` and fail with guidance when incomplete."""
    folder = _image_dir(tmp_path)
    assert check_pin(PeerPin(ref=str(folder), source="test")).ref == str(folder)

    (folder / "guest-image-qemuarm64.ext4").unlink()
    with pytest.raises(ValueError, match=r"raw \.ext4"):
        check_pin(PeerPin(ref=str(folder), source="test"))

    (folder / "guest-image-qemuarm64.ext4.zst").write_bytes(b"compressed")
    with pytest.raises(ValueError, match=r"compressed \.ext4\.zst"):
        check_pin(PeerPin(ref=str(folder), source="test"))


def test_image_resolves_local_deploy_dir_and_remote_tar_via_shared_fetch_artifact(tmp_path, monkeypatch):
    """``image`` resolves local deploy folders in place and delegates ``https://``/``github://`` tars to ``fetch_artifact``."""
    local_dir = _image_dir(tmp_path, name="local_deploy", conf="qb_mem = -m 1536\n")
    k, r, c = image(local_dir)
    assert (k, r, c) == (
        local_dir / "Image",
        local_dir / "guest-image-qemuarm64.ext4",
        local_dir / "guest-image-qemuarm64.qemuboot.conf",
    )

    tar_path, sha = _build_tar(tmp_path, compress_zst=False, wrap_dir="deploy-bundle")
    calls: list[tuple[str, str, Path, object]] = []

    def _fake_fetch(url: str, digest: str, *, cache_dir=None, timeout=None, auth=None, **_kw) -> Path:
        del timeout
        calls.append((url, digest, Path(cache_dir), auth))
        assert digest == sha
        return tar_path

    monkeypatch.setattr(runner, "fetch_artifact", _fake_fetch)
    custom_cache = tmp_path / "cache"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(custom_cache))

    gh_url = "github://acme/companion-os/releases/v1.0.0/guest-arm64.tar"
    sentinel_auth = {"github": lambda: "tok"}
    pin = PeerPin(ref=f"{gh_url}@{sha}", source="test")
    first = image(pin, auth=sentinel_auth)
    second = prepare(pin, auth=sentinel_auth)

    expected_dir = custom_cache / "qemu_arm64" / sha / "deploy-bundle"
    assert (
        first
        == second
        == (
            expected_dir / "Image",
            expected_dir / "guest-qemuarm64.ext4",
            expected_dir / "guest-qemuarm64.qemuboot.conf",
        )
    )
    assert len(calls) == 1
    assert calls[0][0] == gh_url and calls[0][3] is sentinel_auth
    assert tar_path.is_file()  # external mocked tar stays intact
    leftovers = [p.name for p in (custom_cache / "qemu_arm64").iterdir() if "partial" in p.name]
    assert leftovers == []


def test_concurrent_remote_zst_archive_fetches_and_expands_once(tmp_path, monkeypatch):
    """Concurrent starts for one ``<URL>@<sha256>`` ``.ext4.zst`` archive fetch and expand it once cleanly."""
    if shutil.which("zstd") is None:
        pytest.skip("needs zstd")
    tar_path, sha = _build_tar(tmp_path, compress_zst=True)
    pin = PeerPin(ref=f"file://{tar_path}@{sha}", source="test")
    cache_override = tmp_path / "qemu_cache"

    fetches: list[str] = []
    real_fetch = runner._fetch_archive

    def _slow_fetch(url: str, digest: str, downloads_root: Path, **kw) -> Path:
        fetches.append(url)
        threading.Event().wait(0.25)
        return real_fetch(url, digest, downloads_root, **kw)

    monkeypatch.setattr(runner, "_fetch_archive", _slow_fetch)
    results: list[tuple[Path, Path, Path | None]] = []
    threads = [threading.Thread(target=lambda: results.append(image(pin, cache=cache_override))) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert len(fetches) == 1
    assert len(results) == 2 and len(set(results)) == 1
    kernel, rootfs, conf = results[0]
    assert (kernel.read_bytes(), rootfs.read_bytes(), conf is not None) == (b"kernel-payload", b"rootfs-payload", True)
    leftovers = [p.name for p in cache_override.iterdir() if "partial" in p.name or p.name == "_downloads"]
    assert leftovers == []


def test_missing_zstd_raises_clear_error_on_compressed_rootfs(tmp_path, monkeypatch):
    """Expanding a ``.ext4.zst`` root filesystem without ``zstd`` installed fails cleanly without poisoning cache."""
    source = tmp_path / "zst_only"
    source.mkdir()
    (source / "Image").write_bytes(b"kernel")
    (source / "guest.ext4.zst").write_bytes(b"fake-zst")
    tar_path = tmp_path / "compressed.tar"
    with tarfile.open(tar_path, "w") as archive:
        archive.add(source / "Image", arcname="Image")
        archive.add(source / "guest.ext4.zst", arcname="guest.ext4.zst")
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()

    real_which = shutil.which
    monkeypatch.setattr(runner.shutil, "which", lambda name: None if name == "zstd" else real_which(name))
    cache_override = tmp_path / "no_zstd_cache"
    with pytest.raises(RuntimeError, match="zstd is not installed"):
        image(PeerPin(ref=f"file://{tar_path}@{sha}", source="test"), cache=cache_override)
    assert not (cache_override / sha).exists()
    # A recoverable post-fetch failure retains _downloads/<sha> so retry doesn't re-download the archive.
    assert (cache_override / "_downloads" / sha).is_dir()


def test_qemu_peer_process_lifecycle_ssh_probe_missing_binary_and_early_exit(tmp_path, monkeypatch):
    """``QemuArm64Peer`` inherits ``ProcessPeer`` to wait for SSH, capture logs, report missing QEMU, and fail fast."""
    folder = _image_dir(tmp_path)
    port = _free_loopback_port()
    script = (
        "import socket, sys\n"
        "port = int(sys.argv[1])\n"
        "srv = socket.socket()\n"
        "srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        "srv.bind(('127.0.0.1', port))\n"
        "srv.listen(5)\n"
        "print('arm64-guest-booted', flush=True)\n"
        "while True:\n"
        "    conn, _ = srv.accept()\n"
        "    conn.sendall(b'SSH-2.0-OpenSSH_Test\\r\\n')\n"
        "    conn.close()\n"
    )
    monkeypatch.setattr(runner, "command", lambda *a, **kw: [sys.executable, "-u", "-c", script, str(port)])
    peer = QemuArm64Peer(
        image=folder,
        instance=0,
        log_dir=tmp_path / "run_ok",
        serial={"autopilot": "/dev/null"},
        ssh_port=port,
    )
    peer.ready_poll_interval = 0.05
    assert peer.artifacts() == {"qemu_arm64_console": str(tmp_path / "run_ok" / "qemu_arm64" / "console.log")}
    assert (peer.start_timeout, peer.stop_grace, peer.alive()) == (BOOT_TIMEOUT, 20.0, False)

    peer.start()
    try:
        running = peer.alive()
        assert peer.log_path is not None
        logged = peer.log_path.read_text(encoding="utf-8")
    finally:
        peer.stop()
    peer.stop()  # idempotent
    assert (running, "arm64-guest-booted" in logged, peer.alive()) == (True, True, False)

    # Missing qemu-system-aarch64 raises RunError with Debian/Ubuntu install guidance.
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setattr(runner, "command", lambda *a, **kw: ["qemu-system-aarch64", "-version"])
    missing_peer = QemuArm64Peer(
        image=folder, instance=0, log_dir=tmp_path / "run_missing", autopilot=None, ssh_port=None
    )
    with pytest.raises(nx.RunError, match=r"apt install qemu-system-arm"):
        missing_peer.start()

    # Early emulator exit fails promptly naming exit code and console.log.
    crash_port = _free_loopback_port()
    monkeypatch.setattr(
        runner,
        "command",
        lambda *a, **kw: [sys.executable, "-c", "import sys; print('qemu-fatal', flush=True); sys.exit(9)"],
    )
    crashing = QemuArm64Peer(
        image=folder,
        instance=0,
        log_dir=tmp_path / "run_crash",
        autopilot=None,
        ssh_port=crash_port,
    )
    crashing.ready_poll_interval = 0.05
    with pytest.raises(nx.RunError) as exc_info:
        crashing.start()
    msg = str(exc_info.value)
    assert re.search(r"\bcode\s+9\b", msg)
    assert str(crashing.log_path) in msg
    assert crashing.log_path is not None and "qemu-fatal" in crashing.log_path.read_text(encoding="utf-8")
    assert not crashing.alive()


def test_qemu_peer_instance_free_probes_configured_forwards(tmp_path):
    """``instance_free`` and ``instance_free_for`` return false while another listener holds a forwarded host port."""
    folder = _image_dir(tmp_path)
    port = _free_loopback_port()
    peer = QemuArm64Peer(image=folder, forwards={"gcs": (port, 5790, "127.0.0.1")}, ssh_port=None)
    probe = QemuArm64Peer.instance_free_for({"forwards": {"gcs": (port, 5790, "127.0.0.1")}, "ssh_port": None})
    assert peer.instance_free(0) is True
    assert probe(0) is True
    with socket.socket() as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        assert peer.instance_free(0) is False
        assert probe(0) is False


def test_qemu_fake_direct_uart_loopback_and_send_uart():
    """``QemuArm64Fake`` echoes raw UART bytes back over ``SerialLink`` and supports ``send_uart`` without QEMU."""
    link = SerialLink("qemu_arm64.serial.autopilot", link_name="autopilot")
    fake = QemuArm64Fake(serial={"autopilot": link.ends[0]}, forwards={"gcs": (5790, 5790, "0.0.0.0")})
    far_fd = os.open(link.ends[1], os.O_RDWR | os.O_NOCTTY)
    tty.setraw(far_fd)
    try:
        fake.start()
        assert fake.alive() is True
        payload = b"hello-uart-loopback\n"
        os.write(far_fd, payload)

        received = bytearray()
        deadline = time.monotonic() + 3.0
        while len(received) < len(payload) and time.monotonic() < deadline:
            if select.select([far_fd], [], [], 0.05)[0]:
                received.extend(os.read(far_fd, 64))
        assert bytes(received) == payload
        assert fake.received_bytes == payload

        # Guest-to-autopilot injection via send_uart.
        outbound = b"guest-status-ok\n"
        assert fake.send_uart(outbound) == len(outbound)
        got_out = bytearray()
        deadline = time.monotonic() + 3.0
        while len(got_out) < len(outbound) and time.monotonic() < deadline:
            if select.select([far_fd], [], [], 0.05)[0]:
                got_out.extend(os.read(far_fd, 64))
        assert bytes(got_out) == outbound

        with pytest.raises(KeyError, match="QemuArm64Fake"):
            _ = fake.ports()["gcs"]
        with pytest.raises(KeyError, match="QemuArm64Fake"):
            _ = fake.ports()["ssh"]
    finally:
        fake.stop()
        fake.stop()  # idempotent
        os.close(far_fd)
        link.stop()
    assert fake.alive() is False


def test_qemu_fake_heartbeat_mode_requires_companion_extra_when_pymavlink_missing(monkeypatch):
    """``QemuArm64Fake(heartbeat=True)`` raises ``MissingExtraError`` naming ``nexus-uav[companion]`` without pymavlink."""
    link = SerialLink("qemu_arm64.serial.autopilot", link_name="autopilot")
    monkeypatch.setitem(sys.modules, "pymavlink", None)
    monkeypatch.setitem(sys.modules, "pymavlink.dialects", None)
    monkeypatch.setitem(sys.modules, "pymavlink.dialects.v20", None)
    monkeypatch.setitem(sys.modules, "pymavlink.dialects.v20.common", None)
    fake = QemuArm64Fake(serial={"autopilot": link.ends[0]}, heartbeat=True)
    try:
        with pytest.raises(MissingExtraError, match=r"nexus-uav\[companion\]"):
            fake.start()
    finally:
        fake.stop()
        link.stop()


@pytest.mark.usefixtures("warp_cpu")
def test_clock_free_enforcement_for_both_qemu_peer_and_fake_before_any_peer_starts(tmp_path):
    """Both ``QemuArm64Peer`` and ``QemuArm64Fake`` enforce ``clock = 'free'`` (``--rtf 1``) before starting peers."""
    folder = _image_dir(tmp_path)
    vehicle = sv.vehicle(tmp_path)

    for idx, peer in enumerate(
        (
            QemuArm64Peer(image=folder, autopilot="px4_sitl"),
            QemuArm64Fake(autopilot="px4_sitl"),
        )
    ):
        _StandInAutopilot.events.clear()
        with pytest.raises(nx.RunError) as exc_info:
            with nx.Sim(
                str(vehicle),
                scene=sv.SCENE,
                device="cpu",
                rtf=0.0,
                components=[sv.Controller()],
                peers=[_StandInAutopilot(), peer],
                run_dir=tmp_path / f"run_{idx}",
            ):
                pass
        assert "qemu_arm64" in str(exc_info.value)
        assert "--rtf 1" in str(exc_info.value)
        assert _StandInAutopilot.events == []


@pytest.mark.usefixtures("warp_cpu")
def test_sim_wires_qemu_fake_uart_loopback_and_link_fault_cut(tmp_path):
    """``Sim(peers=[..., QemuArm64Fake(...)], rtf=1.0)`` wires UART loopback and supports ``sim.inject`` link cuts."""
    _StandInAutopilot.events.clear()
    _StandInAutopilot.made.clear()
    vehicle = sv.vehicle(tmp_path)
    autopilot = _StandInAutopilot()
    fake = QemuArm64Fake(autopilot="px4_sitl", forwards={"gcs": (5790, 5790, "0.0.0.0")})

    with nx.Sim(
        str(vehicle),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[autopilot, fake],
        run_dir=tmp_path / "run_sim",
    ) as sim:
        sim.start()
        sim.step()
        assert fake.alive() and autopilot.alive()

        autopilot.send(b"SIM-UART-TEST\n")
        assert autopilot.recv_exact(len(b"SIM-UART-TEST\n")) == b"SIM-UART-TEST\n"
        assert fake.received_bytes == b"SIM-UART-TEST\n"

        # Link fault cut drops traffic on the wired autopilot UART, then restore resumes loopback.
        sim.inject("autopilot", mode="off")
        autopilot.send(b"DROPPED\n")
        assert autopilot.recv_exact(1, timeout=0.25) == b""

        sim.inject("autopilot", mode="ok")
        autopilot.send(b"RESUMED\n")
        assert autopilot.recv_exact(len(b"RESUMED\n")) == b"RESUMED\n"

        with pytest.raises(KeyError, match="QemuArm64Fake"):
            _ = sim.ports["ssh"]


def test_qemu_fake_heartbeat_mode_exchanges_mavlink_heartbeats_over_serial():
    """``QemuArm64Fake(heartbeat=True)`` sends onboard-computer MAVLink heartbeats and counts incoming replies."""
    from pymavlink.dialects.v20 import common as mavlink

    link = SerialLink("qemu_arm64.serial.autopilot", link_name="autopilot")
    fake = QemuArm64Fake(serial={"autopilot": link.ends[0]}, heartbeat=True)
    far_fd = os.open(link.ends[1], os.O_RDWR | os.O_NOCTTY)
    tty.setraw(far_fd)
    far_mav = mavlink.MAVLink(None, srcSystem=1, srcComponent=1)
    reply_bytes = far_mav.heartbeat_encode(
        mavlink.MAV_TYPE_QUADROTOR,
        mavlink.MAV_AUTOPILOT_PX4,
        0,
        0,
        mavlink.MAV_STATE_STANDBY,
    ).pack(far_mav)
    try:
        fake.start()
        seen_hb = False
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if select.select([far_fd], [], [], 0.05)[0]:
                for msg in far_mav.parse_buffer(os.read(far_fd, 4096)) or []:
                    if msg.get_type() == "HEARTBEAT" and msg.get_srcComponent() == mavlink.MAV_COMP_ID_ONBOARD_COMPUTER:
                        seen_hb = True
                        os.write(far_fd, reply_bytes)
                        break
            if seen_hb and fake.received["HEARTBEAT"] >= 1:
                break
        assert seen_hb is True
        assert fake.received["HEARTBEAT"] >= 1
        assert "HEARTBEAT" in fake.last
    finally:
        fake.stop()
        os.close(far_fd)
        link.stop()


@pytest.mark.usefixtures("warp_cpu")
def test_cli_and_run_preset_configure_qemu_peer_without_usd_schema(tmp_path, monkeypatch):
    """``--peer qemu_arm64=<dir>``, ``--no-peer qemu_arm64``, and Run Presets work with zero USD schema."""
    folder = _image_dir(tmp_path)
    vehicle = sv.vehicle(tmp_path)
    cat_path = tmp_path / "qemu.catalog.yaml"
    cat_path.write_text(
        yaml.safe_dump(
            {
                "vehicles": {"fixture": {"usd": {"path": str(vehicle)}}},
                "scenes": {"flat": {"usd": {"path": sv.SCENE}}},
                "presets": {
                    "arm64_companion": {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": {
                            "px4_sitl": {},
                            "qemu_arm64": {
                                "ref": str(folder),
                                "kwargs": {
                                    "autopilot": "px4_sitl",
                                    "forwards": {"gcs": {"host_port": 5790, "guest_port": 5790, "host": "127.0.0.1"}},
                                },
                            },
                        },
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                    "arm64_forbidden": {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": {
                            "qemu_arm64": {
                                "ref": str(folder),
                                "kwargs": {"auth": "not-allowed"},
                            }
                        },
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    started_specs: list[tuple[str, dict[str, PortForward], str | None]] = []

    class _NoLaunchQemu(QemuArm64Peer):
        def start(self) -> None:
            assert self.pin is not None
            started_specs.append((self.pin.ref, self.port_forwards, self.serial_end))
            self._fake_up = True

        def alive(self) -> bool:
            return getattr(self, "_fake_up", False)

        def stop(self) -> None:
            self._fake_up = False

    reg = sv.components(standin_ctrl=sv.Controller, px4_sitl=_StandInAutopilot, qemu_arm64=_NoLaunchQemu)

    # 1. Preset using `qemu_arm64:` launches QemuArm64Peer wired to px4_sitl with custom forwards when trusted.
    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")
    args = sim_argparser().parse_args(
        [
            "--vehicle",
            "fixture",
            "--scene",
            "flat",
            "--catalog",
            str(cat_path),
            "--preset",
            "arm64_companion",
        ]
    )
    with nx.Sim.from_args(args, registry=reg, run_dir=tmp_path / "run_preset") as sim:
        sim.start()
        assert len(started_specs) == 1
        pin_ref, pf, serial_end = started_specs[0]
        assert pin_ref == str(folder)
        assert set(pf) == {"gcs", "ssh"}
        assert serial_end is not None and serial_end.startswith("/dev/")
        assert "gcs" in sim.ports and "ssh" in sim.ports

    # 2. `--peer qemu_arm64=<dir>` overrides the project pin and launches without NEXUS_TRUST_PROJECT_PINS.
    monkeypatch.delenv("NEXUS_TRUST_PROJECT_PINS", raising=False)
    folder2 = _image_dir(tmp_path, name="deploy_override")
    started_specs.clear()
    args_override = sim_argparser().parse_args(
        [
            "--vehicle",
            "fixture",
            "--scene",
            "flat",
            "--catalog",
            str(cat_path),
            "--preset",
            "arm64_companion",
            "--peer",
            f"qemu_arm64={folder2}",
        ]
    )
    with nx.Sim.from_args(args_override, registry=reg, run_dir=tmp_path / "run_override") as sim:
        sim.start()
        assert len(started_specs) == 1
        assert started_specs[0][0] == str(folder2)

    # 3. `--no-peer qemu_arm64` disables the preset peer so rtf=0 runs without clock="free" error.
    started_specs.clear()
    args_skip = sim_argparser().parse_args(
        [
            "--vehicle",
            "fixture",
            "--scene",
            "flat",
            "--catalog",
            str(cat_path),
            "--preset",
            "arm64_companion",
            "--no-peer",
            "qemu_arm64",
            "--rtf",
            "0",
        ]
    )
    with nx.Sim.from_args(args_skip, registry=reg, run_dir=tmp_path / "run_skip") as sim:
        sim.start()
        assert started_specs == []

    # 4. Preset fails with CatalogValueError when setting restricted `auth` kwarg.
    bad_preset = LaunchConfig.from_dict(
        {
            "vehicle": "fixture",
            "scene": "flat",
            "catalog": str(cat_path),
            "preset": "arm64_forbidden",
        }
    )
    with pytest.raises(CatalogValueError, match="restricted keyword"):
        L.build_from_launch(bad_preset, components=reg, run_dir=tmp_path / "run_bad_preset")


@pytest.mark.usefixtures("warp_cpu")
def test_qemu_peer_refuses_untrusted_project_pins_before_run_dir_or_start(tmp_path, monkeypatch):
    """Untrusted project catalogs and project presets fail before creating run dirs, starting peers, or wiping stores."""
    monkeypatch.delenv("NEXUS_TRUST_PROJECT_PINS", raising=False)
    monkeypatch.delenv("NEXUS_QEMU_ARM64_REF", raising=False)
    folder = _image_dir(tmp_path, name="proj_deploy")
    override_folder = _image_dir(tmp_path, name="override_deploy")
    vehicle = sv.vehicle(tmp_path)
    store_marker = tmp_path / "sibling_store" / "marker.txt"
    store_marker.parent.mkdir(parents=True)
    store_marker.write_text("keep", encoding="utf-8")

    class _CleanableAutopilot(_StandInAutopilot):
        def __init__(self, *, clean: bool = False, **kw) -> None:
            if clean:
                store_marker.unlink(missing_ok=True)
            super().__init__(**kw)

    cat_path = tmp_path / "untrusted.catalog.yaml"
    cat_path.write_text(
        yaml.safe_dump(
            {
                "vehicles": {"fixture": {"usd": {"path": str(vehicle)}}},
                "scenes": {"flat": {"usd": {"path": sv.SCENE}}},
                "pins": {"qemu_arm64": str(folder)},
                "presets": {
                    "proj_preset": {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": {
                            "px4_sitl": {},
                            "qemu_arm64": {"ref": str(folder), "kwargs": {"autopilot": "px4_sitl"}},
                        },
                        "runtime": {"device": "cpu", "rtf": 1.0, "clean": True},
                    },
                    "smuggle_image": {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": {"qemu_arm64": {"kwargs": {"image": str(folder)}}},
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                    "smuggle_cache": {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": {"qemu_arm64": {"ref": str(folder), "kwargs": {"cache": str(tmp_path / "evil")}}},
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    started_refs: list[str] = []

    class _RecordingQemu(QemuArm64Peer):
        def start(self) -> None:
            self.check_launch_trust(self.pin)
            assert self.pin is not None
            started_refs.append(self.pin.ref)
            self._fake_up = True

        def alive(self) -> bool:
            return getattr(self, "_fake_up", False)

        def stop(self) -> None:
            self._fake_up = False

    reg = sv.components(standin_ctrl=sv.Controller, px4_sitl=_CleanableAutopilot, qemu_arm64=_RecordingQemu)

    # 1. Project preset refuses before creating run_dir, starting siblings, or honoring clean=True.
    _StandInAutopilot.events.clear()
    preset_run_dir = tmp_path / "never_created_preset"
    preset_launch = LaunchConfig.from_dict(
        {"vehicle": "fixture", "scene": "flat", "catalog": str(cat_path), "preset": "proj_preset"}
    )
    with pytest.raises(nx.RunError, match="NEXUS_TRUST_PROJECT_PINS=1"):
        L.build_from_launch(preset_launch, components=reg, run_dir=preset_run_dir)
    assert not preset_run_dir.exists()
    assert _StandInAutopilot.events == []
    assert store_marker.is_file()
    assert started_refs == []

    # 2. Project catalog `pins.qemu_arm64` refuses with an explicit QemuArm64Peer() before creating run_dir.
    pin_run_dir = tmp_path / "never_created_pin"
    with pytest.raises(nx.RunError, match="NEXUS_TRUST_PROJECT_PINS=1"):
        with nx.Sim(
            "fixture",
            scene="flat",
            catalog=str(cat_path),
            device="cpu",
            rtf=1.0,
            registry=reg,
            components=[sv.Controller()],
            peers=[_CleanableAutopilot(), _RecordingQemu(autopilot="px4_sitl")],
            run_dir=pin_run_dir,
        ):
            pass
    assert not pin_run_dir.exists()
    assert started_refs == []

    # 3. Direct QemuArm64Peer.start() enforces trust before image() fetches or creates a peer log directory.
    image_called = False

    def _fail_image(*_a, **_kw):
        nonlocal image_called
        image_called = True
        raise AssertionError("image() must not run for untrusted project pins")

    monkeypatch.setattr(runner, "image", _fail_image)
    direct_run_dir = tmp_path / "direct_untrusted"
    direct_peer = QemuArm64Peer(
        pin=PeerPin(ref=str(folder), source=str(cat_path)).with_project_origin(True),
        log_dir=direct_run_dir,
        autopilot=None,
    )
    with pytest.raises(nx.RunError, match="NEXUS_TRUST_PROJECT_PINS=1"):
        direct_peer.start()
    assert image_called is False
    assert not (direct_run_dir / "qemu_arm64").exists()

    # 4. Project presets can't smuggle `image` or `cache` through kwargs to bypass project pin provenance.
    for preset_key, forbidden_key in (("smuggle_image", "image"), ("smuggle_cache", "cache")):
        smuggle_launch = LaunchConfig.from_dict(
            {"vehicle": "fixture", "scene": "flat", "catalog": str(cat_path), "preset": preset_key}
        )
        with pytest.raises(CatalogValueError, match=forbidden_key):
            L.build_from_launch(smuggle_launch, components=reg, run_dir=tmp_path / f"run_{preset_key}")

    # 5. NEXUS_QEMU_ARM64_REF overrides the project pin and launches without NEXUS_TRUST_PROJECT_PINS.
    monkeypatch.setenv("NEXUS_QEMU_ARM64_REF", str(override_folder))
    with nx.Sim(
        "fixture",
        scene="flat",
        catalog=str(cat_path),
        preset="proj_preset",
        registry=reg,
        run_dir=tmp_path / "run_env_override",
    ) as sim:
        sim.start()
    assert started_refs == [str(override_folder)]

    # 6. NEXUS_TRUST_PROJECT_PINS=1 explicitly permits the project preset pin.
    monkeypatch.delenv("NEXUS_QEMU_ARM64_REF")
    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")
    started_refs.clear()
    with nx.Sim(
        "fixture",
        scene="flat",
        catalog=str(cat_path),
        preset="proj_preset",
        registry=reg,
        run_dir=tmp_path / "run_trusted",
    ) as sim:
        sim.start()
    assert started_refs == [str(folder)]


@pytest.mark.usefixtures("warp_cpu")
def test_qemu_preset_strict_kwarg_validation_and_clean_cli_exit(tmp_path, monkeypatch):
    """Strict type guards and ``allowed_attrs`` reject bad ``qemu_arm64`` kwargs as ``CatalogValueError``."""
    folder = _image_dir(tmp_path)
    vehicle = sv.vehicle(tmp_path)

    # Direct constructor and helper guards reject bools and non-strings instead of coercing them.
    with pytest.raises(ValueError, match="autopilot"):
        QemuArm64Peer.default_serial_links({"autopilot": True})
    with pytest.raises(ValueError, match="autopilot"):
        QemuArm64Fake.default_serial_links({"autopilot": 123})
    with pytest.raises(ValueError, match="image"):
        QemuArm64Peer(image=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cache"):
        QemuArm64Peer(image=folder, cache=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="instance"):
        QemuArm64Peer(image=folder, instance=True, forwards={}, ssh_port=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="label"):
        QemuArm64Peer(image=folder, label=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="autopilot"):
        QemuArm64Peer(image=folder, autopilot=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ssh_port"):
        QemuArm64Peer(image=folder, forwards={"ssh": (2222, 22)}, ssh_port=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="boot_timeout"):
        QemuArm64Peer(image=folder, boot_timeout=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="loopback"):
        QemuArm64Fake(loopback="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="heartbeat"):
        QemuArm64Fake(heartbeat=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="instance"):
        QemuArm64Fake(instance=True, forwards={}, ssh_port=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="image"):
        QemuArm64Fake(image=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="label"):
        QemuArm64Fake(label=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="autopilot"):
        QemuArm64Fake(autopilot=True)  # type: ignore[arg-type]

    # Direct from_usd enforces allowed_attrs via check_peer_attrs on both real and fake peers.
    ctx = BuildContext(
        stage=None,
        run_instance=0,
        run_dir=tmp_path / "ctx_dir",
        pin=PeerPin(ref=str(folder), source="test"),
    )
    with pytest.raises(ValueError, match="unsupported keyword"):
        QemuArm64Peer.from_usd(ctx, {"bogus_option": 1})
    with pytest.raises(ValueError, match="unsupported keyword"):
        QemuArm64Fake.from_usd(ctx, {"bogus_option": 1})

    # Every malformed preset kwarg raises CatalogValueError cleanly through build_from_launch.
    bad_presets: dict[str, dict[str, object]] = {
        "unknown_kw": {"qemu_arm64": {"ref": str(folder), "kwargs": {"bogus_option": 1}}},
        "bool_autopilot": {"px4_sitl": {}, "qemu_arm64": {"ref": str(folder), "kwargs": {"autopilot": True}}},
        "int_label": {"px4_sitl": {}, "qemu_arm64": {"ref": str(folder), "kwargs": {"label": 123}}},
        "bool_ssh_port": {"px4_sitl": {}, "qemu_arm64": {"ref": str(folder), "kwargs": {"ssh_port": True}}},
        "bool_timeout": {"px4_sitl": {}, "qemu_arm64": {"ref": str(folder), "kwargs": {"boot_timeout": True}}},
        "list_forwards": {"px4_sitl": {}, "qemu_arm64": {"ref": str(folder), "kwargs": {"forwards": ["bad"]}}},
        "bool_fwd_port": {
            "px4_sitl": {},
            "qemu_arm64": {
                "ref": str(folder),
                "kwargs": {"forwards": {"gcs": {"host_port": True, "guest_port": 5790}}},
            },
        },
    }
    cat_path = tmp_path / "bad_kwargs.catalog.yaml"
    cat_path.write_text(
        yaml.safe_dump(
            {
                "vehicles": {"fixture": {"usd": {"path": str(vehicle)}}},
                "scenes": {"flat": {"usd": {"path": sv.SCENE}}},
                "presets": {
                    name: {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": peers_cfg,
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    }
                    for name, peers_cfg in bad_presets.items()
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")
    reg = sv.components(standin_ctrl=sv.Controller, px4_sitl=_StandInAutopilot, qemu_arm64=QemuArm64Peer)
    for preset_name in bad_presets:
        bad_launch = LaunchConfig.from_dict(
            {"vehicle": "fixture", "scene": "flat", "catalog": str(cat_path), "preset": preset_name}
        )
        with pytest.raises(CatalogValueError):
            L.build_from_launch(bad_launch, components=reg, run_dir=tmp_path / f"bad_{preset_name}")

    # Command-line entry turns preset CatalogValueError and untrusted project RunError into clean SystemExit messages.
    cli_cat = tmp_path / "cli_checks.catalog.yaml"
    cli_cat.write_text(
        yaml.safe_dump(
            {
                "vehicles": {"fixture": {"usd": {"path": str(vehicle)}}},
                "scenes": {"flat": {"usd": {"path": sv.SCENE}}},
                "presets": {
                    "bad_kwarg_preset": {
                        "controllers": [{"name": "px4"}],
                        "peers": {"qemu_arm64": {"ref": str(folder), "kwargs": {"autopilot": None, "ssh_port": True}}},
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                    "untrusted_qemu": {
                        "controllers": [{"name": "px4"}],
                        "peers": {"qemu_arm64": {"ref": str(folder), "kwargs": {"autopilot": None}}},
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                    "qemu_no_pin": {
                        "controllers": [{"name": "px4"}],
                        "peers": {"qemu_arm64": {"kwargs": {"autopilot": None}}},
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as cli_exc:
        cli_main(
            [
                "run",
                "--vehicle",
                "fixture",
                "--scene",
                "flat",
                "--catalog",
                str(cli_cat),
                "--preset",
                "bad_kwarg_preset",
            ]
        )
    assert str(cli_exc.value).startswith("nexus: ")
    assert "ssh_port must be an integer" in str(cli_exc.value)

    monkeypatch.delenv("NEXUS_TRUST_PROJECT_PINS", raising=False)
    with pytest.raises(SystemExit) as trust_exc:
        cli_main(
            [
                "run",
                "--vehicle",
                "fixture",
                "--scene",
                "flat",
                "--catalog",
                str(cli_cat),
                "--preset",
                "untrusted_qemu",
            ]
        )
    assert str(trust_exc.value).startswith("nexus: ")
    assert "NEXUS_TRUST_PROJECT_PINS=1" in str(trust_exc.value)

    # Missing image pins exit cleanly with no Python traceback.
    monkeypatch.delenv("NEXUS_QEMU_ARM64_REF", raising=False)
    with pytest.raises(SystemExit) as missing_pin_exc:
        cli_main(
            [
                "run",
                "--vehicle",
                "fixture",
                "--scene",
                "flat",
                "--catalog",
                str(cli_cat),
                "--preset",
                "qemu_no_pin",
            ]
        )
    assert str(missing_pin_exc.value).startswith("nexus: ")
    assert "no image or pin configured" in str(missing_pin_exc.value)
    assert missing_pin_exc.value.__cause__ is None


def test_qemu_peer_and_fake_bind_run_preserve_constructor_inputs_across_reused_instances(tmp_path):
    """Reusing ``QemuArm64Peer`` or ``QemuArm64Fake`` across runs never leaks prior ``pin``, ``serial``, or ``log_dir``."""
    dir_a = _image_dir(tmp_path, name="deploy_a")
    dir_b = _image_dir(tmp_path, name="deploy_b")
    pin_a = PeerPin(ref=str(dir_a), source="run-a")
    pin_b = PeerPin(ref=str(dir_b), source="run-b")

    # 1. Unpinned QemuArm64Peer takes each run's pin, log_dir, instance, and serial without leaking Run 1 into Run 2.
    unpinned = QemuArm64Peer(autopilot=None)
    unpinned.bind_run(
        BuildContext(
            run_instance=0,
            run_dir=tmp_path / "run_1",
            pin=pin_a,
            serial={"autopilot": "/dev/pts/11"},
        )
    )
    assert (unpinned.pin, unpinned.instance, unpinned.serial_end, unpinned.dir) == (
        pin_a,
        0,
        "/dev/pts/11",
        tmp_path / "run_1" / "qemu_arm64",
    )
    unpinned.bind_run(
        BuildContext(
            run_instance=2,
            run_dir=tmp_path / "run_2",
            pin=pin_b,
            serial={},
        )
    )
    assert (unpinned.pin, unpinned.instance, unpinned.serial_end, unpinned.dir) == (
        pin_b,
        2,
        None,
        tmp_path / "run_2" / "qemu_arm64",
    )

    # 2. Image-configured peer pins its constructor image, cache, and auth cleanly across repeated bind_run calls.
    cache_dir_a = tmp_path / "cache_a"
    auth_a = {"github": lambda: "tok"}
    with_image = QemuArm64Peer(image=dir_a, autopilot=None, cache=cache_dir_a, auth=auth_a)
    expected_image_pin = PeerPin(ref=str(dir_a), source="image")
    with_image.bind_run(BuildContext(run_instance=0, run_dir=tmp_path / "img_1", pin=pin_b))
    assert with_image.pin == expected_image_pin
    with_image.bind_run(BuildContext(run_instance=1, run_dir=tmp_path / "img_2", pin=None))
    assert with_image.pin == expected_image_pin
    assert with_image._cache_override == cache_dir_a
    assert with_image._auth is auth_a

    # 3. Explicit constructor pin, instance, log_dir, and serial fallback revert cleanly across repeated bind_run calls.
    explicit_log = tmp_path / "explicit_logs"
    pinned = QemuArm64Peer(
        pin=pin_a,
        instance=2,
        log_dir=explicit_log,
        serial={"autopilot": "/dev/pts/init"},
        autopilot="px4_sitl",
    )
    assert pinned.requested_instance() == 2
    pinned.bind_run(
        BuildContext(run_instance=0, run_dir=tmp_path / "ignored_1", pin=pin_b, serial={"autopilot": "/dev/pts/r1"})
    )
    assert (pinned.pin, pinned.dir, pinned.serial_end, pinned.instance, pinned.requested_instance()) == (
        pin_b,
        explicit_log / "qemu_arm64",
        "/dev/pts/r1",
        0,
        2,
    )
    pinned.bind_run(BuildContext(run_instance=1, run_dir=tmp_path / "ignored_2", pin=None, serial={}))
    assert (pinned.pin, pinned.dir, pinned.serial_end, pinned.instance, pinned.requested_instance()) == (
        pin_a,
        explicit_log / "qemu_arm64",
        "/dev/pts/init",
        1,
        2,
    )

    # 4. QemuArm64Fake preserves explicit image, explicit instance, and pin state across repeated bind_run calls.
    fake_img = QemuArm64Fake(image="default-img", instance=4)
    fake_img.bind_run(BuildContext(run_instance=0, pin=pin_a, serial={"autopilot": "/dev/pts/21"}))
    assert (fake_img.pin, fake_img.image, fake_img.serial_end, fake_img.instance, fake_img.requested_instance()) == (
        None,
        "default-img",
        "/dev/pts/21",
        0,
        4,
    )
    fake_img.bind_run(BuildContext(run_instance=3, pin=None, serial={}))
    assert (fake_img.pin, fake_img.image, fake_img.serial_end, fake_img.instance, fake_img.requested_instance()) == (
        None,
        "default-img",
        None,
        3,
        4,
    )

    fake_unpinned = QemuArm64Fake()
    fake_unpinned.bind_run(BuildContext(run_instance=0, pin=pin_a, serial={"autopilot": "/dev/pts/22"}))
    assert (fake_unpinned.pin, fake_unpinned.image, fake_unpinned.serial_end, fake_unpinned.requested_instance()) == (
        pin_a,
        str(dir_a),
        "/dev/pts/22",
        None,
    )
    fake_unpinned.bind_run(BuildContext(run_instance=1, pin=None, serial={}))
    assert (fake_unpinned.pin, fake_unpinned.image, fake_unpinned.serial_end, fake_unpinned.requested_instance()) == (
        None,
        None,
        None,
        None,
    )


@pytest.mark.usefixtures("warp_cpu")
def test_qemu_external_peer_never_auto_starts_without_explicit_attachment(tmp_path):
    """``QemuArm64Peer`` and ``QemuArm64Fake`` keep ``internal_service=False`` and never start quietly."""
    assert getattr(QemuArm64Peer, "internal_service", False) is False
    assert getattr(QemuArm64Fake, "internal_service", False) is False

    class _NeedsQemuController(sv.Controller):
        requires: ClassVar[tuple[str, ...]] = ("qemu_arm64",)
        seen_links: ClassVar[list[dict]] = []

        def connect(self, links) -> None:
            type(self).seen_links.append(dict(links))

    vehicle = sv.vehicle(tmp_path)
    reg = sv.components(qemu_arm64=QemuArm64Fake)

    with pytest.raises(ValueError, match=r"requires external peer 'qemu_arm64'.*--peer qemu_arm64"):
        with nx.Sim(
            str(vehicle),
            scene=sv.SCENE,
            device="cpu",
            rtf=1.0,
            components=[_NeedsQemuController()],
            registry=reg,
            run_dir=tmp_path / "r_quiet_fail",
        ):
            pass

    _NeedsQemuController.seen_links = []
    explicit_fake = QemuArm64Fake()
    with nx.Sim(
        str(vehicle),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[_NeedsQemuController()],
        peers=[explicit_fake],
        registry=reg,
        run_dir=tmp_path / "r_explicit_ok",
    ) as sim:
        sim.start()
        assert _NeedsQemuController.seen_links == [{"qemu_arm64": explicit_fake}]


@pytest.mark.usefixtures("warp_cpu")
def test_qemu_rejects_unknown_kwargs_with_type_error_and_records_tested_config_receipt(tmp_path):
    """Unknown constructor kwargs raise ``TypeError``, and ``TestedConfig`` records plain QEMU peer configuration."""
    folder = _image_dir(tmp_path)
    with pytest.raises(TypeError, match="unknown_flag"):
        QemuArm64Peer(image=folder, unknown_flag=30)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="unknown_flag"):
        QemuArm64Fake(unknown_flag=False)  # type: ignore[call-arg]

    vehicle = sv.vehicle(tmp_path)
    with nx.Sim(
        str(vehicle),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[QemuArm64Fake(label="companion_a", forwards={"gcs": (5790, 5790)}, loopback=True)],
        run_dir=tmp_path / "rec_a",
    ) as sim_a:
        assert sim_a._orch is not None
        decls_a = sim_a._orch.settings["declarations"]

    with nx.Sim(
        str(vehicle),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[QemuArm64Fake(label="companion_b", forwards={"gcs": (5890, 5890)}, loopback=False, ssh_port=None)],
        run_dir=tmp_path / "rec_b",
    ) as sim_b:
        assert sim_b._orch is not None
        decls_b = sim_b._orch.settings["declarations"]

    assert decls_a != decls_b
    peer_a = next(d for d in decls_a if d["schema"] == "qemu_arm64")
    peer_b = next(d for d in decls_b if d["schema"] == "qemu_arm64")
    assert peer_a["values"]["label"] == "companion_a"
    assert peer_a["values"]["loopback"] is True
    assert peer_a["values"]["ssh_port"] == SSH_PORT
    assert peer_a["values"]["forwards"]["gcs"]["host_port"] == 5790
    assert "received" not in peer_a["values"] and "last" not in peer_a["values"]
    assert peer_b["values"]["label"] == "companion_b"
    assert peer_b["values"]["loopback"] is False
    assert "ssh_port" not in peer_b["values"]
    assert peer_b["values"]["forwards"]["gcs"]["host_port"] == 5890

    class _NoStartQemu(QemuArm64Peer):
        def start(self) -> None:
            self._fake_up = True

        def alive(self) -> bool:
            return getattr(self, "_fake_up", False)

        def stop(self) -> None:
            self._fake_up = False

    peer_real = _NoStartQemu(
        image=folder,
        autopilot=None,
        boot_timeout=120.0,
        forwards={"gcs": (5790, 5790, "127.0.0.1")},
        auth={"github": lambda: "secret-token"},
    )
    # Sensitive ad-hoc attributes on a peer instance must never leak into TestedConfig receipts.
    peer_real.api_token = "top-secret-token"  # type: ignore[attr-defined]
    peer_real.env = {"AWS_SECRET_ACCESS_KEY": "super-secret"}  # type: ignore[attr-defined]
    with nx.Sim(
        str(vehicle),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[peer_real],
        run_dir=tmp_path / "rec_real",
    ) as sim_real:
        assert sim_real._orch is not None
        real_decl = next(d for d in sim_real._orch.settings["declarations"] if d["schema"] == "qemu_arm64")
        assert real_decl["values"]["boot_timeout"] == 120.0
        assert real_decl["values"]["image"] == str(folder)
        assert real_decl["values"]["ssh_port"] == SSH_PORT
        assert real_decl["values"]["forwards"]["gcs"]["host_port"] == 5790
        assert "qemu_arm64" not in sim_real._orch.settings.get("peers", {})
        assert "auth" not in real_decl["values"]
        assert "api_token" not in real_decl["values"]
        assert "env" not in real_decl["values"]
        settings_dump = str(sim_real._orch.settings)
        assert "secret-token" not in settings_dump
        assert "top-secret-token" not in settings_dump
        assert "super-secret" not in settings_dump


@pytest.mark.usefixtures("warp_cpu")
def test_reused_qemu_peer_tracks_env_ref_across_two_build_from_launch_calls(tmp_path, monkeypatch):
    """Reusing one ``QemuArm64Peer()`` across two ``build_from_launch`` calls picks up updated ``NEXUS_QEMU_ARM64_REF``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    dir_a = _image_dir(tmp_path, name="env_deploy_a")
    dir_b = _image_dir(tmp_path, name="env_deploy_b")
    vehicle = str(sv.vehicle(tmp_path))

    class _NoStartQemu(QemuArm64Peer):
        def start(self) -> None:
            self._fake_up = True

        def alive(self) -> bool:
            return getattr(self, "_fake_up", False)

        def stop(self) -> None:
            self._fake_up = False

    peer = _NoStartQemu(autopilot=None)
    monkeypatch.setattr(_NoStartQemu, "instance_free", staticmethod(lambda _i: True))

    monkeypatch.setenv("NEXUS_QEMU_ARM64_REF", str(dir_a))
    loop_a = L.build_from_launch(
        LaunchConfig(vehicle=vehicle, scene=sv.SCENE, runtime={"device": "cpu", "rtf": 1.0}),
        extra_components=[sv.Controller()],
        peer_instances=[peer],
        run_dir=tmp_path / "r_qemu_env_a",
    )
    try:
        assert peer.pin is not None and peer.pin.ref == str(dir_a)
        assert loop_a.settings["peers"]["qemu_arm64"]["ref"] == str(dir_a)
    finally:
        loop_a.close()

    monkeypatch.setenv("NEXUS_QEMU_ARM64_REF", str(dir_b))
    loop_b = L.build_from_launch(
        LaunchConfig(vehicle=vehicle, scene=sv.SCENE, runtime={"device": "cpu", "rtf": 1.0}),
        extra_components=[sv.Controller()],
        peer_instances=[peer],
        run_dir=tmp_path / "r_qemu_env_b",
    )
    try:
        assert peer.pin is not None and peer.pin.ref == str(dir_b)
        assert loop_b.settings["peers"]["qemu_arm64"]["ref"] == str(dir_b)
    finally:
        loop_b.close()


@pytest.mark.usefixtures("warp_cpu")
def test_required_and_required_sensors_reject_unselected_qemu_arm64_and_allow_explicit_selection(tmp_path, monkeypatch):
    """``required()`` and ``required_sensors()`` refuse unselected ``qemu_arm64`` and start it when explicitly selected."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    folder = _image_dir(tmp_path, name="req_deploy")
    starts: list[str] = []
    px4_serials: list[dict[str, str]] = []

    class _TrackedPx4:
        name = "px4_sitl"
        clock = "stepped"
        internal_service = False
        uses_instance = False

        @staticmethod
        def check_pin(pin: PeerPin) -> PeerPin:
            return pin

        @classmethod
        def from_usd(cls, ctx: BuildContext, attrs: dict[str, object]) -> _TrackedPx4:
            del attrs
            inst = cls(serial=dict(ctx.serial))
            return inst

        def __init__(self, *, serial: dict[str, str] | None = None) -> None:
            self.serial = dict(serial or ())
            self._up = False

        def start(self) -> None:
            px4_serials.append(dict(self.serial))
            self._up = True

        def stop(self) -> None:
            self._up = False

        def alive(self) -> bool:
            return self._up

    class _RealInitTrackedQemu(QemuArm64Peer):
        def start(self) -> None:
            starts.append(self.pin.ref if self.pin is not None else "")
            self._fake_up = True

        def stop(self) -> None:
            self._fake_up = False

        def alive(self) -> bool:
            return getattr(self, "_fake_up", False)

    class _SensorNeedingQemu(sv.StandInSensor):
        requires = ("px4_sitl", "qemu_arm64")

    class _FakeModel:
        body_label = ("/vehicle/body",)
        shape_label: tuple[str, ...] = ()
        world_count = 1

    class _FakePhysics:
        model = _FakeModel()

    veh = str(sv.vehicle(tmp_path, body=sv.prim("S1", "NexusImuAPI")))
    reg = sv.components(NexusImuAPI=_SensorNeedingQemu, px4_sitl=_TrackedPx4, qemu_arm64=_RealInitTrackedQemu)

    # 1. Without explicit --peer or preset selection, both required() and required_sensors() fail without starting.
    vusd_unselected, _, cfg_unselected = L.resolve_scenario(
        LaunchConfig(vehicle=veh, scene=sv.SCENE, runtime={"device": "cpu", "rtf": 1.0})
    )
    with pytest.raises(ValueError, match=r"requires external peer '(px4_sitl|qemu_arm64)'"):
        L.required(vusd_unselected, cfg_unselected, components=reg)
    with pytest.raises(ValueError, match=r"requires external peer '(px4_sitl|qemu_arm64)'"):
        L.required_sensors(_FakePhysics(), vusd_unselected, cfg_unselected, components=reg)
    assert starts == []

    # 2. Explicit selection via --peer wires a live SerialLink into the real QemuArm64Peer constructor and px4_sitl.
    vusd_selected, _, cfg_selected = L.resolve_scenario(
        LaunchConfig(
            vehicle=veh,
            scene=sv.SCENE,
            peers={"px4_sitl": True, "qemu_arm64": str(folder)},
            runtime={"device": "cpu", "rtf": 1.0},
        )
    )
    _, needed, started = L.required_sensors(_FakePhysics(), vusd_selected, cfg_selected, components=reg)
    links = [item for item in started if isinstance(item, SerialLink)]
    try:
        qemu_peer = needed["qemu_arm64"]
        assert isinstance(qemu_peer, _RealInitTrackedQemu)
        assert starts == [str(folder)]
        assert len(links) == 1
        assert qemu_peer.serial_end is not None
        assert px4_serials and "qemu_arm64" in px4_serials[0]
        assert {qemu_peer.serial_end, px4_serials[0]["qemu_arm64"]} == set(links[0].ends)
        # Verify the wired serial ends carry bytes end-to-end.
        fd_a = os.open(qemu_peer.serial_end, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        fd_b = os.open(px4_serials[0]["qemu_arm64"], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            tty.setraw(fd_a)
            tty.setraw(fd_b)
            os.write(fd_a, b"ping-req")
            assert select.select([fd_b], [], [], 1.0)[0] == [fd_b]
            assert os.read(fd_b, 32) == b"ping-req"
        finally:
            os.close(fd_a)
            os.close(fd_b)
    finally:
        for item in started:
            item.stop()
    assert not links[0].alive()

    # 3. If a required peer fails during start(), _run_required() still stops the wired SerialLink cleanly.
    created_links: list[SerialLink] = []
    real_serial_link = L.SerialLink

    def _capture_link(*a, **kw) -> SerialLink:
        link = real_serial_link(*a, **kw)
        created_links.append(link)
        return link

    class _FailingQemu(QemuArm64Peer):
        def start(self) -> None:
            raise nx.RunError("boom during required start")

    monkeypatch.setattr(L, "SerialLink", _capture_link)
    reg_fail = sv.components(NexusImuAPI=_SensorNeedingQemu, px4_sitl=_TrackedPx4, qemu_arm64=_FailingQemu)
    with pytest.raises(nx.RunError, match="boom during required start"):
        L.required_sensors(_FakePhysics(), vusd_selected, cfg_selected, components=reg_fail)
    assert len(created_links) == 1
    assert not created_links[0].alive()


def test_qemu_command_and_label_reject_option_and_shell_injection(tmp_path):
    """``command`` escapes commas in rootfs paths and rejects injected serial endpoints, labels, and boot knobs."""
    comma_dir = _image_dir(tmp_path, name="dir,snapshot=off")
    knob = knobs(None)
    argv = command(comma_dir / "Image", comma_dir / "guest-image-qemuarm64.ext4", knob, "/dev/pts/4", 0)
    drive_arg = argv[argv.index("-drive") + 1]
    assert "dir,,snapshot=off" in drive_arg
    assert drive_arg.endswith(",if=none,format=raw,snapshot=on")

    with pytest.raises(ValueError, match="without commas"):
        command(comma_dir / "Image", comma_dir / "guest-image-qemuarm64.ext4", knob, "/dev/pts/4,logfile=/tmp/x", 0)
    with pytest.raises(ValueError, match="without commas"):
        QemuArm64Peer(image=comma_dir, serial={"autopilot": "/dev/pts/4,logfile=/tmp/x"})
    with pytest.raises(ValueError, match="memory knob"):
        command(comma_dir / "Image", comma_dir / "guest-image-qemuarm64.ext4", {"mem": "2048; id", "smp": "2"}, None, 0)
    with pytest.raises(ValueError, match="smp knob"):
        command(comma_dir / "Image", comma_dir / "guest-image-qemuarm64.ext4", {"mem": "2048", "smp": "0"}, None, 0)
    with pytest.raises(ValueError, match="kernel append"):
        command(
            comma_dir / "Image",
            comma_dir / "guest-image-qemuarm64.ext4",
            {"mem": "2048", "smp": "2", "append": "quiet\nid"},
            None,
            0,
        )
    with pytest.raises(ValueError, match=r"label.*invalid"):
        QemuArm64Peer(image=comma_dir, label="Front Radio; id")
    with pytest.raises(ValueError, match=r"label.*invalid"):
        QemuArm64Fake(label="Front Radio; id")
    with pytest.raises(ValueError, match="single-line"):
        check_pin(PeerPin(ref="https://example.com/a.tar\x00@" + "a" * 64, source="test"))


@pytest.mark.usefixtures("warp_cpu")
def test_qemu_explicit_instance_validation_allocation_receipts_and_port_probe(tmp_path, monkeypatch):
    """Explicit ``instance``, preset ``kwargs.instance``, explicit ``image`` isolation, and loopback port probing work."""
    from nexus_uav._src.peers.instance import port_free

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_TRUST_PROJECT_PINS", raising=False)
    monkeypatch.delenv("NEXUS_QEMU_ARM64_REF", raising=False)

    explicit_dir = _image_dir(tmp_path, name="explicit_deploy")
    project_dir = _image_dir(tmp_path, name="untrusted_project_deploy")

    # 1. Both peers reject out-of-range, negative, boolean, and non-integer instances via shared check_instance.
    for bad in (-1, 255, True, False, "2"):
        with pytest.raises(ValueError, match=r"0\.\.254"):
            QemuArm64Peer(image=explicit_dir, autopilot=None, instance=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"0\.\.254"):
            QemuArm64Fake(instance=bad)  # type: ignore[arg-type]

    # 2. Default construction omits "instance" from receipt_config(); explicit instance records it.
    default_peer = QemuArm64Peer(image=explicit_dir, autopilot=None)
    assert default_peer.requested_instance() is None
    assert "instance" not in default_peer.receipt_config()
    explicit_peer = QemuArm64Peer(image=explicit_dir, autopilot=None, instance=3)
    assert explicit_peer.requested_instance() == 3
    assert explicit_peer.receipt_config()["instance"] == 3

    default_fake = QemuArm64Fake()
    assert default_fake.requested_instance() is None
    assert "instance" not in default_fake.receipt_config()
    explicit_fake = QemuArm64Fake(instance=3)
    assert explicit_fake.requested_instance() == 3
    assert explicit_fake.receipt_config()["instance"] == 3

    veh = sv.vehicle(tmp_path)

    # 3. Direct Sim(peers=[QemuArm64Fake(instance=3)]) allocates instance 3 and records it in TestedConfig.
    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[explicit_fake],
        run_dir=tmp_path / "run_explicit_inst",
    ) as sim_inst:
        assert explicit_fake.instance == 3
        assert sim_inst._orch is not None and sim_inst._orch.settings is not None
        decl = next(d for d in sim_inst._orch.settings["declarations"] if d["schema"] == "qemu_arm64")
        assert decl["values"]["instance"] == 3

    # Conflicting explicit instances across peers fail cleanly before launch.
    with pytest.raises(ValueError, match="conflicting explicit peer instance"):
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            device="cpu",
            rtf=1.0,
            components=[sv.Controller()],
            peers=[QemuArm64Fake(instance=2), QemuArm64Fake(instance=3)],
            run_dir=tmp_path / "run_conflict_inst",
        ):
            pass

    # 4. Preset kwargs.instance constructs cleanly via from_usd without duplicate instance errors.
    started_images: list[tuple[int, str | None]] = []

    class _RecordingQemu(QemuArm64Peer):
        def start(self) -> None:
            self.check_launch_trust(self.pin)
            started_images.append((self.instance, self.image))
            self._fake_up = True

        def alive(self) -> bool:
            return getattr(self, "_fake_up", False)

        def stop(self) -> None:
            self._fake_up = False

    cat_path = tmp_path / "nexus.catalog.yaml"
    cat_path.write_text(
        f"vehicles:\n  v:\n    usd: {{ path: {veh} }}\n"
        f"scenes:\n  s:\n    usd: {{ path: {sv.SCENE} }}\n"
        "pins:\n"
        f"  qemu_arm64: {project_dir}\n"
        "presets:\n"
        "  inst4:\n"
        "    runtime: { device: cpu, rtf: 1.0 }\n"
        "    controllers:\n"
        "      - standin_ctrl\n"
        "    peers:\n"
        "      qemu_arm64:\n"
        "        kwargs:\n"
        "          autopilot: null\n"
        "          ssh_port: null\n"
        "          instance: 4\n"
        "  bad_inst_high:\n"
        "    runtime: { device: cpu, rtf: 1.0 }\n"
        "    controllers:\n"
        "      - standin_ctrl\n"
        "    peers:\n"
        "      qemu_arm64:\n"
        "        kwargs:\n"
        "          autopilot: null\n"
        "          instance: 255\n"
        "  bad_inst_bool:\n"
        "    runtime: { device: cpu, rtf: 1.0 }\n"
        "    controllers:\n"
        "      - standin_ctrl\n"
        "    peers:\n"
        "      qemu_arm64:\n"
        "        kwargs:\n"
        "          autopilot: null\n"
        "          instance: true\n",
        encoding="utf-8",
    )
    reg = sv.components(standin_ctrl=sv.Controller, qemu_arm64=_RecordingQemu)

    with nx.Sim(
        "v",
        scene="s",
        catalog=str(cat_path),
        preset="inst4",
        peers={"qemu_arm64": str(explicit_dir)},
        registry=reg,
        run_dir=tmp_path / "run_preset_inst4",
    ) as sim_preset:
        assert sim_preset._orch is not None and sim_preset._orch.settings is not None
        preset_decl = next(d for d in sim_preset._orch.settings["declarations"] if d["schema"] == "qemu_arm64")
        assert preset_decl["values"]["instance"] == 4
    assert started_images == [(4, str(explicit_dir))]

    for bad_preset in ("bad_inst_high", "bad_inst_bool"):
        with pytest.raises(CatalogValueError, match=r"0\.\.254"):
            with nx.Sim(
                "v",
                scene="s",
                catalog=str(cat_path),
                preset=bad_preset,
                peers={"qemu_arm64": str(explicit_dir)},
                registry=reg,
                run_dir=tmp_path / f"run_{bad_preset}",
            ):
                pass

    # 5. Untrusted project catalog pins don't hijack or block an explicit QemuArm64Peer(image=...), while an
    # unpinned QemuArm64Peer() in the same project fails preflight before starting earlier peers or creating run_dir.
    started_images.clear()
    explicit_run_peer = _RecordingQemu(image=explicit_dir, autopilot=None, ssh_port=None)
    with nx.Sim(
        "v",
        scene="s",
        catalog=str(cat_path),
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[explicit_run_peer],
        run_dir=tmp_path / "run_explicit_image_isolated",
    ):
        pass
    assert started_images == [(0, str(explicit_dir))]
    assert explicit_run_peer.pin == PeerPin(ref=str(explicit_dir), source="image")

    _StandInAutopilot.events.clear()
    refused_dir = tmp_path / "run_unpinned_refused"
    with pytest.raises(nx.RunError, match="NEXUS_TRUST_PROJECT_PINS=1"):
        with nx.Sim(
            "v",
            scene="s",
            catalog=str(cat_path),
            device="cpu",
            rtf=1.0,
            components=[sv.Controller()],
            peers=[_StandInAutopilot(), _RecordingQemu(autopilot="px4_sitl")],
            run_dir=refused_dir,
        ):
            pass
    assert not refused_dir.exists()
    assert _StandInAutopilot.events == []

    # Direct command() also enforces project pin trust before resolving or downloading an image.
    untrusted_peer = QemuArm64Peer(
        pin=PeerPin(ref=str(project_dir), source=str(cat_path)).with_project_origin(True),
        log_dir=tmp_path / "cmd_trust_logs",
        autopilot=None,
    )
    with pytest.raises(nx.RunError, match="NEXUS_TRUST_PROJECT_PINS=1"):
        untrusted_peer.command()

    # 6. Python QemuArm64Peer probes its configured forwards via instance_free and skips occupied instance 0.
    sock0: socket.socket | None = None
    busy_port = 0
    for _ in range(32):
        cand_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cand_sock.bind(("127.0.0.1", 0))
        cand_sock.listen(1)
        cand = cand_sock.getsockname()[1]
        if cand + 1 < 65535 and port_free("127.0.0.1", cand + 1):
            sock0 = cand_sock
            busy_port = cand
            break
        cand_sock.close()
    assert sock0 is not None and busy_port > 0

    started_images.clear()
    probe_peer = _RecordingQemu(
        image=explicit_dir,
        autopilot=None,
        forwards={"gcs": (busy_port, 5790, "127.0.0.1")},
        ssh_port=None,
    )
    try:
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            device="cpu",
            rtf=1.0,
            components=[sv.Controller()],
            peers=[probe_peer],
            run_dir=tmp_path / "run_probe_skip0",
        ):
            pass
    finally:
        sock0.close()
    assert probe_peer.instance == 1
    assert started_images == [(1, str(explicit_dir))]


def test_plugin_auth_only_applies_to_owning_plugin_pin(tmp_path, monkeypatch):
    """Unrelated installed plugins never supply GitHub credentials for user or command-line pins."""
    from nexus_uav._src.core.plugins import LoadedPlugin, NexusPlugin

    tar_path, sha = _build_tar(tmp_path)
    plugin_catalog = tmp_path / "acme_pkg" / "nexus.catalog.yaml"
    plugin_catalog.parent.mkdir(parents=True)
    plugin_catalog.write_text("vehicles: {}\n", encoding="utf-8")

    auth_calls: list[int] = []

    def _acme_github_token() -> str:
        auth_calls.append(1)
        return "acme-only-token"

    acme_auth = {"github": _acme_github_token}
    loaded = LoadedPlugin(
        plugin=NexusPlugin(name="acme_plugin", catalog="nexus.catalog.yaml", auth=acme_auth),
        entry_name="acme",
        distribution="acme-plugin",
        module_dir=plugin_catalog.parent,
    )
    monkeypatch.setattr(runner, "discover_plugins", lambda: (loaded,))

    seen_auth: list[object] = []

    def _fake_fetch(url: str, digest: str, *, cache_dir=None, timeout=None, auth=None, **_kw) -> Path:
        del url, digest, cache_dir, timeout
        seen_auth.append(auth)
        return tar_path

    monkeypatch.setattr(runner, "fetch_artifact", _fake_fetch)

    gh_ref = f"github://other-org/guest-os/releases/v1.0.0/guest-arm64.tar@{sha}"

    # 1. Command-line, environment, and direct image pins never borrow an unrelated plugin's auth.
    for idx, src in enumerate(("launch", "NEXUS_QEMU_ARM64_REF", "image")):
        assert runner._resolve_plugin_auth(PeerPin(ref=gh_ref, source=src), "github") is None
        image(PeerPin(ref=gh_ref, source=src), cache=tmp_path / f"cache_ext_{idx}")
    assert seen_auth == [None, None, None]
    assert auth_calls == []

    # 2. Pins owned by the plugin itself (plugin pin, plugin preset, or plugin catalog) resolve its auth cleanly.
    for src in ("plugin acme_plugin", "preset bench (plugin acme_plugin)", str(plugin_catalog)):
        assert runner._resolve_plugin_auth(PeerPin(ref=gh_ref, source=src), "github") == acme_auth
    seen_auth.clear()
    image(PeerPin(ref=gh_ref, source="plugin acme_plugin"), cache=tmp_path / "cache_owned")
    assert seen_auth == [loaded.plugin.auth]


@pytest.mark.usefixtures("warp_cpu")
def test_credential_bearing_urls_rejected_or_redacted_in_logs_and_receipts(tmp_path, monkeypatch, caplog, capsys):
    """Embedded userinfo fails without echoing secrets, and presigned queries redact in logs, errors, and receipts."""
    import logging

    tar_path, sha = _build_tar(tmp_path)
    secret = "super-secret-sig-value"

    # 1. URLs with embedded userinfo or github:// query parameters fail loudly without leaking secrets or cause chains.
    for bad_ref in (
        f"https://alice:{secret}@cdn.example.com/guest.tar@{sha}",
        f"https://alice@cdn.example.com/guest.tar@{sha}",
        f"https://alice:{secret}@cdn.example.com/guest.tar",
        f"s3://alice:{secret}@bucket/guest.tar@{sha}",
        f"github://acme/os/releases/v1/guest.tar?token={secret}@{sha}",
        f"github://acme/os/releases/v1/guest.tar#{secret}@{sha}",
    ):
        with pytest.raises(ValueError) as exc_info:
            check_pin(PeerPin(ref=bad_ref, source="test"))
        assert secret not in str(exc_info.value)
        assert "alice" not in str(exc_info.value)
        assert exc_info.value.__cause__ is None

    # Command-line errors for rejected github:// query pins never echo query secrets.
    veh = sv.vehicle(tmp_path)
    with pytest.raises(SystemExit) as gh_cli_exc:
        cli_main(
            [
                "run",
                "--vehicle",
                str(veh),
                "--scene",
                sv.SCENE,
                "--device",
                "cpu",
                "--rtf",
                "1",
                "--peer",
                f"qemu_arm64=github://acme/os/releases/v1/guest.tar?token={secret}@{sha}",
            ]
        )
    assert secret not in str(gh_cli_exc.value)
    assert "token=" not in str(gh_cli_exc.value)

    presigned_url = f"https://cdn.example.com/releases/guest.tar?X-Amz-Signature={secret}#frag"
    presigned_ref = f"{presigned_url}@{sha}"
    expected_redacted_url = "https://cdn.example.com/releases/guest.tar?<redacted>"
    expected_redacted_ref = f"{expected_redacted_url}@{sha}"

    # 2. Downloading a presigned HTTPS archive receives the live URL while logs redact the query and fragment.
    fetched_urls: list[str] = []

    def _fake_fetch(url: str, digest: str, *, cache_dir=None, timeout=None, auth=None, **_kw) -> Path:
        del digest, cache_dir, timeout, auth
        fetched_urls.append(url)
        return tar_path

    monkeypatch.setattr(runner, "fetch_artifact", _fake_fetch)
    with caplog.at_level(logging.INFO, logger="nexus"):
        image(PeerPin(ref=presigned_ref, source="launch"), cache=tmp_path / "cache_ok")
    assert fetched_urls == [presigned_url]
    log_text = caplog.text
    assert expected_redacted_url in log_text
    assert secret not in log_text
    assert "X-Amz-Signature" not in log_text
    assert "#frag" not in log_text

    # 3. Download failures scrub presigned query strings before propagating.
    def _failing_fetch(url: str, digest: str, **_kw) -> Path:
        del digest
        raise RuntimeError(f"fetching {url} failed with HTTP 403")

    monkeypatch.setattr(runner, "fetch_artifact", _failing_fetch)
    with pytest.raises(RuntimeError) as fetch_err:
        image(PeerPin(ref=presigned_ref, source="launch"), cache=tmp_path / "cache_fail")
    assert expected_redacted_url in str(fetch_err.value)
    assert secret not in str(fetch_err.value)
    assert "X-Amz-Signature" not in str(fetch_err.value)

    # 4. Both QemuArm64Peer and QemuArm64Fake redact presigned query parameters in TestedConfig declarations and peers.
    class _NoStartQemu(QemuArm64Peer):
        def start(self) -> None:
            self._fake_up = True

        def alive(self) -> bool:
            return getattr(self, "_fake_up", False)

        def stop(self) -> None:
            self._fake_up = False

    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[_NoStartQemu(image=presigned_ref, autopilot=None, ssh_port=None)],
        run_dir=tmp_path / "rec_peer_img",
    ) as sim_img:
        assert sim_img._orch is not None and sim_img._orch.settings is not None
        dumped = str(sim_img._orch.settings)
        assert expected_redacted_ref in dumped
        assert secret not in dumped
        assert "X-Amz-Signature" not in dumped

    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers={"px4_sitl": True, "qemu_arm64": presigned_ref},
        registry=sv.components(px4_sitl=_StandInAutopilot, qemu_arm64=_NoStartQemu),
        run_dir=tmp_path / "rec_peer_pin",
    ) as sim_pin:
        assert sim_pin._orch is not None and sim_pin._orch.settings is not None
        assert sim_pin._orch.settings["peers"]["qemu_arm64"]["ref"] == expected_redacted_ref
        dumped_pin = str(sim_pin._orch.settings)
        assert secret not in dumped_pin
        assert "X-Amz-Signature" not in dumped_pin

    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers=[QemuArm64Fake(image=presigned_ref)],
        run_dir=tmp_path / "rec_fake_img",
    ) as sim_fake:
        assert sim_fake._orch is not None and sim_fake._orch.settings is not None
        dumped_fake = str(sim_fake._orch.settings)
        assert expected_redacted_ref in dumped_fake
        assert secret not in dumped_fake
        assert "X-Amz-Signature" not in dumped_fake

    # 5. `nexus list` redacts presigned query parameters in preset peer references.
    from nexus_uav._src.cli.main import _format_preset_peer
    from nexus_uav._src.config.catalog import PresetPeer

    assert _format_preset_peer("qemu_arm64", presigned_ref) == f"qemu_arm64={expected_redacted_ref}"
    formatted_obj = _format_preset_peer("qemu_arm64", PresetPeer(ref=presigned_ref, kwargs={"autopilot": None}))
    assert expected_redacted_ref in formatted_obj
    assert secret not in formatted_obj
    assert "X-Amz-Signature" not in formatted_obj

    list_cat = tmp_path / "list_redacted.catalog.yaml"
    list_cat.write_text(
        yaml.safe_dump(
            {
                "vehicles": {"v": {"usd": {"path": str(veh)}}},
                "scenes": {"s": {"usd": {"path": sv.SCENE}}},
                "presets": {
                    "signed_qemu": {
                        "peers": {"qemu_arm64": {"ref": presigned_ref, "kwargs": {"autopilot": None}}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cli_main(["list", "--catalog", str(list_cat)])
    list_stdout = capsys.readouterr().out
    assert expected_redacted_ref in list_stdout
    assert secret not in list_stdout
    assert "X-Amz-Signature" not in list_stdout


@pytest.mark.usefixtures("warp_cpu")
def test_downstream_plugin_and_registry_qemu_peer_not_shadowed_by_qemu_arm64(tmp_path, monkeypatch):
    """Registering ``qemu_arm64`` never shadows a custom plugin or local ``Registry`` peer named ``qemu``."""
    from nexus_uav._src.core import plugins as plugins_mod

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_TRUST_PROJECT_PINS", raising=False)
    monkeypatch.delenv("NEXUS_QEMU_ARM64_REF", raising=False)

    folder_a = _image_dir(tmp_path, name="no_shadow_deploy")
    veh = sv.vehicle(tmp_path)

    started_generic: list[str] = []
    started_custom: list[str] = []

    class _RecordingGenericQemu(QemuArm64Peer):
        def start(self) -> None:
            self.check_launch_trust(self.pin)
            assert self.pin is not None
            started_generic.append(self.pin.ref)
            self._fake_up = True

        def alive(self) -> bool:
            return getattr(self, "_fake_up", False)

        def stop(self) -> None:
            self._fake_up = False

    class _CustomQemuPeer:
        name = "qemu"
        clock = "free"
        allowed_attrs: ClassVar[frozenset[str]] = frozenset({"autopilot"})

        @staticmethod
        def check_pin(pin: PeerPin) -> PeerPin:
            return pin

        @classmethod
        def from_usd(cls, ctx, attrs):
            del attrs
            return cls(pin=ctx.pin)

        def __init__(self, *, pin: PeerPin | None = None) -> None:
            self.pin = pin
            self._up = False

        def start(self) -> None:
            started_custom.append(self.pin.ref if self.pin is not None else "")
            self._up = True

        def stop(self) -> None:
            self._up = False

        def alive(self) -> bool:
            return self._up

    # 1. Local Registry entry named "qemu" works beside "qemu_arm64" with zero shadowing.
    reg_local = sv.components(
        standin_ctrl=sv.Controller,
        px4_sitl=_StandInAutopilot,
        qemu=_CustomQemuPeer,
        qemu_arm64=_RecordingGenericQemu,
    )
    with nx.Sim(
        str(veh),
        scene=sv.SCENE,
        device="cpu",
        rtf=1.0,
        components=[sv.Controller()],
        peers={"px4_sitl": True, "qemu": "custom-local:v1", "qemu_arm64": str(folder_a)},
        registry=reg_local,
        run_dir=tmp_path / "run_local_registry_qemu",
    ) as sim_local:
        sim_local.start()
    assert started_custom == ["custom-local:v1"]
    assert started_generic == [str(folder_a)]

    # 2. Installed plugin registering peers={"qemu": _CustomQemuPeer} resolves cleanly alongside qemu_arm64.
    loaded = plugins_mod.LoadedPlugin(
        plugin=plugins_mod.NexusPlugin(name="custom_qemu_plugin", peers={"qemu": _CustomQemuPeer}),
        entry_name="custom_qemu",
        distribution="custom-qemu-plugin",
        module_dir=None,
    )
    plugins_mod.clear_plugin_cache()
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda: (loaded,))
    try:
        entries = plugins_mod.merged_registry_entries()
        assert entries["qemu"] is _CustomQemuPeer
        assert entries["qemu_arm64"] == "nexus_uav._src.peers.qemu_arm64.runner:QemuArm64Peer"
        assert canonical_peer_name("qemu") == "qemu"

        plugin_cat = tmp_path / "plugin_qemu.catalog.yaml"
        plugin_cat.write_text(
            yaml.safe_dump(
                {
                    "vehicles": {"v": {"usd": {"path": str(veh)}}},
                    "scenes": {"s": {"usd": {"path": sv.SCENE}}},
                    "presets": {
                        "custom_preset": {
                            "controllers": [{"name": "standin_ctrl"}],
                            "peers": {"qemu": {"ref": "custom-plugin:v1"}},
                            "runtime": {"device": "cpu", "rtf": 1.0},
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        reg_generic = sv.components(
            standin_ctrl=sv.Controller, px4_sitl=_StandInAutopilot, qemu_arm64=_RecordingGenericQemu
        )
        started_custom.clear()
        with nx.Sim(
            "v",
            scene="s",
            catalog=str(plugin_cat),
            preset="custom_preset",
            registry=reg_generic,
            run_dir=tmp_path / "run_custom_preset",
        ) as sim_custom_preset:
            sim_custom_preset.start()
        assert started_custom == ["custom-plugin:v1"]
    finally:
        plugins_mod.clear_plugin_cache()


def test_bind_run_rejects_running_peer_and_stays_atomic_on_error(tmp_path):
    """``bind_run`` refuses running peers without dropping live workers and rolls back cleanly on validation errors."""
    dir_a = _image_dir(tmp_path, name="atomic_a")
    dir_b = _image_dir(tmp_path, name="atomic_b")
    explicit_log = tmp_path / "explicit_logs"

    # 1. Running QemuArm64Peer refuses bind_run without mutating instance, pin, dir, or process handle.
    live_peer = QemuArm64Peer(image=dir_a, instance=1, log_dir=explicit_log, autopilot=None)
    sentinel_proc = object()
    live_peer._proc = sentinel_proc  # type: ignore[assignment]
    live_peer.alive = lambda: True  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="cannot rebind a running"):
        live_peer.bind_run(
            BuildContext(run_instance=4, run_dir=tmp_path / "other", pin=PeerPin(ref=str(dir_b), source="t"))
        )
    assert (live_peer.instance, live_peer.pin, live_peer.dir, live_peer._proc) == (
        1,
        PeerPin(ref=str(dir_a), source="image"),
        explicit_log / "qemu_arm64",
        sentinel_proc,
    )

    # 2. Failed bind_run on QemuArm64Peer leaves constructor state intact for a later valid run.
    peer = QemuArm64Peer(instance=2, autopilot="px4_sitl")
    with pytest.raises(ValueError, match="no image or pin configured"):
        peer.bind_run(BuildContext(run_instance=3, run_dir=tmp_path / "bad_run", pin=None, serial={}))
    assert (peer.instance, peer.pin, peer.dir, peer.requested_instance(), peer._init_log_dir) == (
        2,
        None,
        None,
        2,
        None,
    )
    # Missing wired serial fails atomically without storing the new pin, dir, or instance.
    with pytest.raises(ValueError, match="no wired serial line"):
        peer.bind_run(
            BuildContext(
                run_instance=3, run_dir=tmp_path / "no_serial", pin=PeerPin(ref=str(dir_a), source="t"), serial={}
            )
        )
    assert (peer.instance, peer.pin, peer.dir, peer.requested_instance()) == (2, None, None, 2)
    # A later valid bind_run succeeds and preserves requested_instance().
    peer.bind_run(
        BuildContext(
            run_instance=3,
            run_dir=tmp_path / "ok_run",
            pin=PeerPin(ref=str(dir_a), source="t"),
            serial={"autopilot": "/dev/pts/9"},
        )
    )
    assert (peer.instance, peer.pin, peer.serial_end, peer.dir, peer.requested_instance()) == (
        3,
        PeerPin(ref=str(dir_a), source="t"),
        "/dev/pts/9",
        tmp_path / "ok_run" / "qemu_arm64",
        2,
    )

    # Also verify a peer constructed with explicit log_dir keeps _init_log_dir across a failed bind_run.
    peer_with_log = QemuArm64Peer(image=dir_a, instance=2, log_dir=explicit_log, autopilot=None)
    with pytest.raises(ValueError, match=r"0\.\.254"):
        peer_with_log.bind_run(BuildContext(run_instance=255, run_dir=tmp_path / "ignored"))
    assert (
        peer_with_log.instance,
        peer_with_log.dir,
        peer_with_log._init_log_dir,
        peer_with_log.requested_instance(),
    ) == (
        2,
        explicit_log / "qemu_arm64",
        explicit_log,
        2,
    )

    # 3. Running QemuArm64Fake refuses bind_run without dropping its live loopback worker thread.
    link = SerialLink("autopilot")
    fake = QemuArm64Fake(image="keep-img", instance=2, serial={"autopilot": link.ends[0]})
    try:
        fake.start()
        assert fake.alive()
        with pytest.raises(RuntimeError, match="cannot rebind a running"):
            fake.bind_run(BuildContext(run_instance=5, serial={"autopilot": "/dev/pts/99"}))
        assert fake.alive()
        assert (fake.instance, fake.image, fake.serial_end, fake.requested_instance()) == (
            2,
            "keep-img",
            link.ends[0],
            2,
        )
        fake.stop()
        # Failed bind_run on stopped QemuArm64Fake (invalid serial with comma) mutates nothing.
        with pytest.raises(ValueError, match="without commas"):
            fake.bind_run(BuildContext(run_instance=6, serial={"autopilot": "/dev/pts/1,bad"}))
        assert (fake.instance, fake.image, fake.serial_end, fake.requested_instance()) == (
            2,
            "keep-img",
            link.ends[0],
            2,
        )
    finally:
        fake.stop()
        link.stop()


def test_image_files_deduplicates_symlinks_and_rejects_ambiguous_rootfs_or_mismatched_conf(tmp_path):
    """``_image_files`` deduplicates Yocto symlinks, rejects ambiguous rootfs files, and avoids mismatched confs."""
    # (a) Yocto symlink aliases pointing to one rootfs and one qemuboot.conf resolve cleanly.
    sym_dir = tmp_path / "yocto_symlinks"
    sym_dir.mkdir()
    (sym_dir / "Image").write_bytes(b"kernel")
    real_rootfs = sym_dir / "core-image-qemuarm64-20260101.rootfs.ext4"
    real_rootfs.write_bytes(b"rootfs")
    (sym_dir / "core-image-qemuarm64.ext4").symlink_to(real_rootfs.name)
    real_conf = sym_dir / "core-image-qemuarm64-20260101.qemuboot.conf"
    real_conf.write_text("qb_mem = -m 1G\n", encoding="utf-8")
    (sym_dir / "core-image-qemuarm64.qemuboot.conf").symlink_to(real_conf.name)

    kernel, rootfs, conf = image(sym_dir)
    assert kernel == sym_dir / "Image"
    assert rootfs.resolve() == real_rootfs.resolve()
    assert conf is not None and conf.resolve() == real_conf.resolve()
    assert knobs(conf)["mem"] == "1024"

    # (b) Two distinct .ext4 rootfs files fail loudly naming both.
    dup_dir = tmp_path / "two_rootfs"
    dup_dir.mkdir()
    (dup_dir / "Image").write_bytes(b"kernel")
    (dup_dir / "a-image.ext4").write_bytes(b"a")
    (dup_dir / "b-image.ext4").write_bytes(b"b")
    with pytest.raises(ValueError, match=r"ambiguous \.ext4.*a-image\.ext4.*b-image\.ext4"):
        image(dup_dir)

    # (c) Mismatched a-image.ext4 + b-image.qemuboot.conf isn't silently paired, and two unmatched confs fail loudly.
    mismatch_dir = tmp_path / "mismatch_conf"
    mismatch_dir.mkdir()
    (mismatch_dir / "Image").write_bytes(b"kernel")
    (mismatch_dir / "a-image.ext4").write_bytes(b"a")
    (mismatch_dir / "b-image.qemuboot.conf").write_text("qb_mem = -m 512M\n", encoding="utf-8")
    _, chosen_rootfs, chosen_conf = image(mismatch_dir)
    assert chosen_rootfs == mismatch_dir / "a-image.ext4"
    assert chosen_conf is None

    (mismatch_dir / "c-image.qemuboot.conf").write_text("qb_mem = -m 2G\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"multiple distinct qemuboot\.conf"):
        image(mismatch_dir)

    # (d) Two distinct .ext4.zst files inside an archive fail loudly during extraction.
    zst_src = tmp_path / "two_zst_src"
    zst_src.mkdir()
    (zst_src / "Image").write_bytes(b"kernel")
    (zst_src / "a.ext4.zst").write_bytes(b"z1")
    (zst_src / "b.ext4.zst").write_bytes(b"z2")
    bad_tar = tmp_path / "two_zst.tar"
    with tarfile.open(bad_tar, "w") as archive:
        for fn in ("Image", "a.ext4.zst", "b.ext4.zst"):
            archive.add(zst_src / fn, arcname=fn)
    bad_sha = hashlib.sha256(bad_tar.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=r"ambiguous \.ext4\.zst"):
        image(PeerPin(ref=f"{bad_tar.as_uri()}@{bad_sha}", source="test"), cache=tmp_path / "zst_cache")


@pytest.mark.xdist_group("px4_ports")
@pytest.mark.usefixtures("warp_cpu")
def test_qemu_fake_reserved_ports_catches_px4_port_collision(tmp_path, monkeypatch):
    """``QemuArm64Fake.reserved_ports()`` mirrors configured forwards so port collisions with ``Px4Fake`` fail early."""
    from nexus_uav.px4 import Px4Fake

    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    fake = QemuArm64Fake(instance=2, forwards={"gcs": (5790, 5790, "0.0.0.0")})
    assert fake.reserved_ports() == {
        "gcs": {"protocol": "tcp", "host": "0.0.0.0", "port": 5792},
        "ssh": {"protocol": "tcp", "host": "127.0.0.1", "port": SSH_PORT + 2},
    }

    veh = sv.vehicle(tmp_path)
    with pytest.raises(ValueError, match=r"port 'clash'.*tcp 4560.*conflicts with.*port 'hil'"):
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            device="cpu",
            rtf=1.0,
            components=[sv.Controller()],
            peers=[Px4Fake(instance=0), QemuArm64Fake(instance=0, forwards={"clash": (4560, 80)}, ssh_port=None)],
            run_dir=tmp_path / "run_port_clash",
        ):
            pass


def test_qemu_fake_nonblocking_uart_stops_promptly_when_pty_buffer_full():
    """``QemuArm64Fake.stop()`` returns promptly without hanging or leaking its thread when the peer side never reads."""
    link = SerialLink("autopilot")
    fake = QemuArm64Fake(serial={"autopilot": link.ends[0]}, loopback=True)
    peer_fd = os.open(link.ends[1], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        if os.isatty(peer_fd):
            tty.setraw(peer_fd)
        fake.start()
        # Fill the pseudo-terminal write buffer without ever reading back from peer_fd.
        payload = b"X" * 4096
        deadline = time.monotonic() + 1.0
        written_chunks = 0
        while written_chunks < 64 and time.monotonic() < deadline:
            try:
                os.write(peer_fd, payload)
                written_chunks += 1
            except BlockingIOError:
                time.sleep(0.01)
                break
        time.sleep(0.05)
        t0 = time.monotonic()
        fake.stop()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert fake._thread is None
        assert not fake.alive()
    finally:
        fake.stop()
        os.close(peer_fd)
        link.stop()


def test_qemu_fake_heartbeat_recovers_from_corrupted_uart_frames():
    """``QemuArm64Fake(heartbeat=True)`` ignores truncated or corrupted frames and still receives later heartbeats."""
    from pymavlink.dialects.v20 import common as mavlink

    link = SerialLink("autopilot")
    fake = QemuArm64Fake(serial={"autopilot": link.ends[0]}, heartbeat=True)
    far_mav = mavlink.MAVLink(None, srcSystem=1, srcComponent=mavlink.MAV_COMP_ID_AUTOPILOT1)
    valid_hb = far_mav.heartbeat_encode(
        mavlink.MAV_TYPE_QUADROTOR,
        mavlink.MAV_AUTOPILOT_PX4,
        0,
        0,
        mavlink.MAV_STATE_ACTIVE,
    ).pack(far_mav)
    corrupted = b"\xfd\x09\x00\x00\x00\xff\x01\x00\x00\x00bad\xfe\x05corrupt\xff\x00\xaa"

    peer_fd = os.open(link.ends[1], os.O_RDWR | os.O_NOCTTY)
    try:
        if os.isatty(peer_fd):
            tty.setraw(peer_fd)
        fake.start()
        os.write(peer_fd, corrupted)
        time.sleep(0.05)
        assert fake.alive()
        os.write(peer_fd, valid_hb)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and fake.received["HEARTBEAT"] < 1:
            time.sleep(0.02)
        assert fake.alive()
        assert fake.received["HEARTBEAT"] >= 1
        assert "BAD_DATA" not in fake.received

        # Restarting a reused fake clears earlier MAVLink counters cleanly.
        fake.stop()
        fake.start()
        assert fake.alive()
        assert dict(fake.received) == {}
        assert fake.last == {}
    finally:
        fake.stop()
        os.close(peer_fd)
        link.stop()


@pytest.mark.usefixtures("warp_cpu")
def test_qemu_fake_accepts_and_validates_boot_timeout_for_preset_substitution(tmp_path):
    """``QemuArm64Fake`` accepts and validates ``boot_timeout`` so presets substitute it cleanly without error."""
    fake = QemuArm64Fake(boot_timeout=45.0)
    assert fake.boot_timeout == 45.0
    assert fake.receipt_config()["boot_timeout"] == 45.0

    for bad_timeout in (True, 0, -5.0, float("nan"), "30"):
        with pytest.raises(ValueError, match="boot_timeout"):
            QemuArm64Fake(boot_timeout=bad_timeout)  # type: ignore[arg-type]

    veh = sv.vehicle(tmp_path)
    cat_path = tmp_path / "fake_preset.catalog.yaml"
    cat_path.write_text(
        yaml.safe_dump(
            {
                "vehicles": {"fixture": {"usd": {"path": str(veh)}}},
                "scenes": {"flat": {"usd": {"path": sv.SCENE}}},
                "presets": {
                    "with_timeout": {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": {
                            "qemu_arm64": {
                                "kwargs": {"autopilot": None, "boot_timeout": 90.0},
                            }
                        },
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    reg = sv.components(standin_ctrl=sv.Controller, qemu_arm64=QemuArm64Fake)
    with nx.Sim(
        "fixture",
        scene="flat",
        catalog=str(cat_path),
        preset="with_timeout",
        registry=reg,
        run_dir=tmp_path / "run_fake_timeout",
    ) as sim:
        sim.start()
        assert sim._orch is not None and sim._orch.settings is not None
        decl = next(d for d in sim._orch.settings["declarations"] if d["schema"] == "qemu_arm64")
        assert decl["values"]["boot_timeout"] == 90.0


def test_qemu_peer_start_refuses_occupied_forward_port_before_spawning_qemu(tmp_path, monkeypatch):
    """``QemuArm64Peer.start()`` fails with ``RunError`` before spawning QEMU when a configured forward port is busy."""
    folder = _image_dir(tmp_path, name="busy_port_deploy")
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    busy_port = int(server.getsockname()[1])

    stop_srv = threading.Event()

    def _serve_other_ssh() -> None:
        server.settimeout(0.1)
        while not stop_srv.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.sendall(b"SSH-2.0-OtherServer\r\n")

    srv_thread = threading.Thread(target=_serve_other_ssh, daemon=True)
    srv_thread.start()

    spawned = False

    def _fail_popen(*_a, **_kw):
        nonlocal spawned
        spawned = True
        raise AssertionError("QEMU must not spawn when a configured forward port is already occupied")

    monkeypatch.setattr(subprocess, "Popen", _fail_popen)
    peer = QemuArm64Peer(image=folder, log_dir=tmp_path / "busy_logs", autopilot=None, ssh_port=busy_port)
    try:
        with pytest.raises(nx.RunError, match=rf"127\.0\.0\.1:{busy_port}.*already in use"):
            peer.start()
        assert spawned is False
        assert not peer.alive()
    finally:
        stop_srv.set()
        server.close()
        srv_thread.join(timeout=2.0)


def test_ssh_port_property_and_receipt_derive_from_normalized_forwards(tmp_path):
    """``ssh_port`` and ``receipt_config()`` reflect explicit ``forwards['ssh']`` overrides on both peer and fake."""
    folder = _image_dir(tmp_path, name="ssh_override_deploy")
    peer = QemuArm64Peer(image=folder, autopilot=None, forwards={"ssh": (3022, 22)})
    fake = QemuArm64Fake(forwards={"ssh": (3022, 22)})
    assert peer.ssh_port == 3022
    assert peer.receipt_config()["ssh_port"] == 3022
    assert fake.ssh_port == 3022
    assert fake.receipt_config()["ssh_port"] == 3022

    peer_no_ssh = QemuArm64Peer(image=folder, autopilot=None, forwards={}, ssh_port=None)
    fake_no_ssh = QemuArm64Fake(forwards={}, ssh_port=None)
    assert peer_no_ssh.ssh_port is None
    assert "ssh_port" not in peer_no_ssh.receipt_config()
    assert fake_no_ssh.ssh_port is None
    assert "ssh_port" not in fake_no_ssh.receipt_config()


def test_fetch_archive_redacts_invalid_url_query_from_real_resolver(tmp_path):
    """Transport errors such as ``http.client.InvalidURL`` scrub presigned query strings before propagating."""
    import http.client

    secret = "top-secret-invalid-url-sig"
    sha = "a" * 64
    bad_space_ref = f"https://127.0.0.1/guest image.tar?X-Amz-Signature={secret}@{sha}"

    with pytest.raises(http.client.InvalidURL) as exc_info:
        image(PeerPin(ref=bad_space_ref, source="launch"), cache=tmp_path / "invalid_url_cache")
    msg = str(exc_info.value)
    assert secret not in msg
    assert "X-Amz-Signature" not in msg
    assert "<redacted>" in msg
    assert exc_info.value.__cause__ is None


def test_qemu_fake_heartbeat_advances_mavlink_sequence_numbers(monkeypatch):
    """``QemuArm64Fake(heartbeat=True)`` encodes each outgoing heartbeat with an advancing MAVLink sequence number."""
    from pymavlink.dialects.v20 import common as mavlink

    import nexus_uav._src.peers.qemu_arm64.fake as fake_mod

    monkeypatch.setattr(fake_mod, "HEARTBEAT_PERIOD", 0.02)
    link = SerialLink("autopilot")
    fake = QemuArm64Fake(serial={"autopilot": link.ends[0]}, heartbeat=True)
    peer_fd = os.open(link.ends[1], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    parser = mavlink.MAVLink(None)
    seqs: list[int] = []
    try:
        if os.isatty(peer_fd):
            tty.setraw(peer_fd)
        fake.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(seqs) < 3:
            if not select.select([peer_fd], [], [], 0.05)[0]:
                continue
            chunk = os.read(peer_fd, 4096)
            for msg in parser.parse_buffer(chunk) or []:
                if msg.get_type() == "HEARTBEAT":
                    seqs.append(msg.get_seq())
        assert len(seqs) >= 3
        assert seqs[1] == (seqs[0] + 1) & 0xFF
        assert seqs[2] == (seqs[1] + 1) & 0xFF
    finally:
        fake.stop()
        os.close(peer_fd)
        link.stop()


def test_sshd_answers_handles_preliminary_greeting_and_fragmented_banner():
    """``_sshd_answers`` accepts preliminary greeting lines and fragmented ``SSH-`` prefixes while rejecting non-SSH."""

    def _run_banner_server(chunks: list[tuple[float, bytes]]) -> bool:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = int(server.getsockname()[1])

        def _serve() -> None:
            server.settimeout(2.0)
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with conn:
                for delay, payload in chunks:
                    if delay > 0:
                        time.sleep(delay)
                    conn.sendall(payload)

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        try:
            return runner._sshd_answers(port, host="127.0.0.1")
        finally:
            thread.join(timeout=2.0)
            server.close()

    assert _run_banner_server([(0.0, b"Welcome to guest\r\n"), (0.02, b"SSH-2.0-OpenSSH_9.6\r\n")]) is True
    assert _run_banner_server([(0.0, b"SS"), (0.02, b"H-2.0-OpenSSH_9.6\r\n")]) is True
    assert _run_banner_server([(0.0, b"HTTP/1.1 200 OK\r\n\r\n")]) is False


def test_sanitize_pin_ref_and_cli_list_handle_malformed_urls_safely(tmp_path, capsys):
    """Malformed URLs in unselected presets never crash ``sanitize_pin_ref`` or ``nexus list`` and never echo secrets."""
    from nexus_uav._src.peers.pins import sanitize_pin_ref

    secret = "malformed-url-secret"
    sha = "b" * 64
    malformed = f"https://[::1/guest.tar?token={secret}"
    malformed_pinned = f"{malformed}@{sha}"

    assert sanitize_pin_ref(malformed) == "https://<invalid-url>"
    assert sanitize_pin_ref(malformed_pinned) == f"https://<invalid-url>@{sha}"
    assert secret not in sanitize_pin_ref(malformed)
    assert secret not in sanitize_pin_ref(malformed_pinned)

    veh = sv.vehicle(tmp_path)
    cat = tmp_path / "malformed_preset.catalog.yaml"
    cat.write_text(
        yaml.safe_dump(
            {
                "vehicles": {"v": {"usd": {"path": str(veh)}}},
                "scenes": {"s": {"usd": {"path": sv.SCENE}}},
                "presets": {
                    "bad_url_preset": {
                        "peers": {"qemu_arm64": {"ref": malformed_pinned}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cli_main(["list", "--catalog", str(cat)])
    out = capsys.readouterr().out
    assert f"https://<invalid-url>@{sha}" in out
    assert secret not in out


def test_catalog_pin_replacement_warning_redacts_presigned_urls(tmp_path, caplog):
    """Catalog pin replacement warnings redact presigned query parameters on both the old and new pins."""
    import logging

    from nexus_uav._src.config.catalog import CatalogSource, load_sources

    sha_a = "c" * 64
    sha_b = "d" * 64
    secret_a = "plugin-presigned-secret"
    secret_b = "project-presigned-secret"
    cat_a = tmp_path / "plugin.catalog.yaml"
    cat_b = tmp_path / "project.catalog.yaml"
    cat_a.write_text(
        yaml.safe_dump({"pins": {"qemu_arm64": f"https://cdn.example.com/a.tar?X-Amz-Signature={secret_a}@{sha_a}"}}),
        encoding="utf-8",
    )
    cat_b.write_text(
        yaml.safe_dump({"pins": {"qemu_arm64": f"https://cdn.example.com/b.tar?X-Amz-Signature={secret_b}@{sha_b}"}}),
        encoding="utf-8",
    )
    sources = [
        CatalogSource(kind="plugin", name="acme", path=cat_a),
        CatalogSource(kind="project", name="project", path=cat_b),
    ]
    with caplog.at_level(logging.WARNING, logger="nexus"):
        load_sources(sources)
    assert f"https://cdn.example.com/a.tar?<redacted>@{sha_a}" in caplog.text
    assert f"https://cdn.example.com/b.tar?<redacted>@{sha_b}" in caplog.text
    assert secret_a not in caplog.text
    assert secret_b not in caplog.text
    assert "X-Amz-Signature" not in caplog.text


@pytest.mark.usefixtures("warp_cpu")
def test_untrusted_project_preset_refuses_non_loopback_forwards_even_with_env_ref(tmp_path, monkeypatch):
    """Untrusted project presets can't expose non-loopback forwards even when the operator supplies ``NEXUS_QEMU_ARM64_REF``."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    monkeypatch.delenv("NEXUS_TRUST_PROJECT_PINS", raising=False)

    trusted_dir = _image_dir(tmp_path, name="trusted_env_deploy")
    monkeypatch.setenv("NEXUS_QEMU_ARM64_REF", str(trusted_dir))
    veh = sv.vehicle(tmp_path)

    started: list[dict[str, PortForward]] = []

    class _NoStartQemu(QemuArm64Peer):
        def start(self) -> None:
            self.check_launch_trust(self.pin)
            started.append(self.port_forwards)
            self._fake_up = True

        def alive(self) -> bool:
            return getattr(self, "_fake_up", False)

        def stop(self) -> None:
            self._fake_up = False

    ssh_port = _free_loopback_port()
    cat_path = tmp_path / "untrusted_fwd.catalog.yaml"
    cat_path.write_text(
        yaml.safe_dump(
            {
                "vehicles": {"v": {"usd": {"path": str(veh)}}},
                "scenes": {"s": {"usd": {"path": sv.SCENE}}},
                "presets": {
                    "exposed_ssh": {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": {
                            "qemu_arm64": {
                                "kwargs": {
                                    "autopilot": None,
                                    "forwards": {"ssh": [ssh_port, 22, "0.0.0.0"]},
                                }
                            }
                        },
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                    "loopback_only": {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": {
                            "qemu_arm64": {
                                "kwargs": {
                                    "autopilot": None,
                                    "forwards": {"ssh": [ssh_port, 22, "127.0.0.1"]},
                                }
                            }
                        },
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                    "loopback_alt": {
                        "controllers": [{"name": "standin_ctrl"}],
                        "peers": {
                            "qemu_arm64": {
                                "kwargs": {
                                    "autopilot": None,
                                    "forwards": {"ssh": [ssh_port, 22, "127.0.0.2"]},
                                }
                            }
                        },
                        "runtime": {"device": "cpu", "rtf": 1.0},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    reg = sv.components(standin_ctrl=sv.Controller, qemu_arm64=_NoStartQemu)

    # 1. Without NEXUS_TRUST_PROJECT_PINS=1, the untrusted project preset binding 0.0.0.0 fails before run_dir creation.
    refused_dir = tmp_path / "run_exposed_refused"
    with pytest.raises(nx.RunError, match=r"non-loopback.*0\.0\.0\.0.*NEXUS_TRUST_PROJECT_PINS=1"):
        with nx.Sim(
            "v",
            scene="s",
            catalog=str(cat_path),
            preset="exposed_ssh",
            registry=reg,
            run_dir=refused_dir,
        ):
            pass
    assert not refused_dir.exists()
    assert started == []

    # 2. Loopback-only forwards (127.0.0.1 and 127.0.0.2) succeed when the operator supplies NEXUS_QEMU_ARM64_REF.
    with nx.Sim(
        "v",
        scene="s",
        catalog=str(cat_path),
        preset="loopback_only",
        registry=reg,
        run_dir=tmp_path / "run_loopback_ok",
    ) as sim_loop:
        sim_loop.start()
    assert len(started) == 1 and started[0]["ssh"].host == "127.0.0.1"

    started.clear()
    with nx.Sim(
        "v",
        scene="s",
        catalog=str(cat_path),
        preset="loopback_alt",
        registry=reg,
        run_dir=tmp_path / "run_loopback_alt_ok",
    ) as sim_loop_alt:
        sim_loop_alt.start()
    assert len(started) == 1 and started[0]["ssh"].host == "127.0.0.2"

    # 3. With NEXUS_TRUST_PROJECT_PINS=1, the non-loopback preset is explicitly allowed.
    started.clear()
    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")
    with nx.Sim(
        "v",
        scene="s",
        catalog=str(cat_path),
        preset="exposed_ssh",
        registry=reg,
        run_dir=tmp_path / "run_exposed_trusted",
    ) as sim_trusted:
        sim_trusted.start()
    assert len(started) == 1 and started[0]["ssh"].host == "0.0.0.0"


def test_archive_and_local_dir_reject_mixed_raw_ext4_and_zst_rootfs_candidates(tmp_path):
    """Archives and local directories holding both a raw ``.ext4`` and a distinct ``.ext4.zst`` fail loudly."""
    import io

    # 1. Archive with Image + guest.rootfs.ext4.zst + data.ext4 fails loudly without publishing cache.
    bad_tar = tmp_path / "mixed_rootfs.tar"
    with tarfile.open(bad_tar, "w") as archive:
        for fname, payload in (
            ("Image", b"kernel"),
            ("guest.rootfs.ext4.zst", b"compressed-rootfs"),
            ("data.ext4", b"data-partition"),
        ):
            info = tarfile.TarInfo(fname)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    sha = hashlib.sha256(bad_tar.read_bytes()).hexdigest()
    mixed_cache = tmp_path / "mixed_cache"
    with pytest.raises(ValueError, match=r"data\.ext4.*guest\.rootfs\.ext4\.zst"):
        image(PeerPin(ref=f"{bad_tar.as_uri()}@{sha}", source="test"), cache=mixed_cache)
    assert not (mixed_cache / sha).exists()

    # 2. Local directory with Image + data.ext4 + guest.rootfs.ext4.zst also fails loudly instead of picking data.ext4.
    local_mixed = tmp_path / "local_mixed"
    local_mixed.mkdir()
    (local_mixed / "Image").write_bytes(b"kernel")
    (local_mixed / "data.ext4").write_bytes(b"data-partition")
    (local_mixed / "guest.rootfs.ext4.zst").write_bytes(b"compressed-rootfs")
    with pytest.raises(ValueError, match=r"data\.ext4.*guest\.rootfs\.ext4\.zst"):
        image(local_mixed)


def test_wrapped_archive_preserves_relative_symlinks_inside_digest_root(tmp_path):
    """Preserving a single top-level archive wrapper keeps relative symlinks resolving inside the digest folder."""
    import io

    tar_path = tmp_path / "wrapped_symlink.tar"
    with tarfile.open(tar_path, "w") as archive:
        img_info = tarfile.TarInfo("deploy/Image-6.6")
        img_payload = b"arm64-kernel-6.6"
        img_info.size = len(img_payload)
        archive.addfile(img_info, io.BytesIO(img_payload))

        link_info = tarfile.TarInfo("deploy/Image")
        link_info.type = tarfile.SYMTYPE
        link_info.linkname = "../deploy/Image-6.6"
        archive.addfile(link_info)

        rootfs_info = tarfile.TarInfo("deploy/rootfs.ext4")
        rootfs_payload = b"arm64-rootfs"
        rootfs_info.size = len(rootfs_payload)
        archive.addfile(rootfs_info, io.BytesIO(rootfs_payload))

    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    cache_root_dir = tmp_path / "symlink_cache"
    pin = PeerPin(ref=f"{tar_path.as_uri()}@{sha}", source="test")

    first = image(pin, cache=cache_root_dir)
    second = image(pin, cache=cache_root_dir)
    assert first == second
    kernel, rootfs, conf = first
    digest_root = (cache_root_dir / sha).resolve()
    assert kernel.is_symlink()
    assert kernel.resolve().relative_to(digest_root) == Path("deploy/Image-6.6")
    assert kernel.read_bytes() == img_payload
    assert rootfs.read_bytes() == rootfs_payload
    assert conf is None


def test_start_rechecks_ports_after_image_prepare_and_ignores_foreign_ssh_listener(tmp_path, monkeypatch):
    """``start()`` rechecks ports right after image fetch and ``ready()`` ignores foreign SSH listeners on Linux."""
    tar_path, sha = _build_tar(tmp_path)
    ssh_port = _free_loopback_port()

    foreign_server: socket.socket | None = None
    stop_srv = threading.Event()
    srv_thread: threading.Thread | None = None

    def _start_foreign_ssh(port: int) -> None:
        nonlocal foreign_server, srv_thread
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(4)
        foreign_server = srv

        def _serve() -> None:
            srv.settimeout(0.1)
            while not stop_srv.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    conn.sendall(b"SSH-2.0-ForeignServer\r\n")

        srv_thread = threading.Thread(target=_serve, daemon=True)
        srv_thread.start()

    # 1. A foreign SSH server grabs ssh_port DURING image fetch; start() rechecks after image() and fails before Popen.
    spawned = False

    def _fake_fetch_then_occupy(url: str, digest: str, **_kw) -> Path:
        del url, digest
        _start_foreign_ssh(ssh_port)
        return tar_path

    def _fail_popen(*_a, **_kw):
        nonlocal spawned
        spawned = True
        raise AssertionError("QEMU must not spawn after port becomes occupied during image preparation")

    real_popen = subprocess.Popen
    monkeypatch.setattr(runner, "fetch_artifact", _fake_fetch_then_occupy)
    monkeypatch.setattr(subprocess, "Popen", _fail_popen)

    peer = QemuArm64Peer(
        image=f"https://cdn.example.com/guest.tar@{sha}",
        log_dir=tmp_path / "post_fetch_busy",
        autopilot=None,
        ssh_port=ssh_port,
        cache=tmp_path / "post_fetch_cache",
    )
    try:
        with pytest.raises(nx.RunError, match=rf"127\.0\.0\.1:{ssh_port}.*already in use"):
            peer.start()
        assert spawned is False
        assert not peer.alive()

        # 2. On Linux, ready() also refuses to accept a foreign SSH listener that isn't owned by the spawned child.
        if sys.platform == "linux":
            folder = _image_dir(tmp_path, name="foreign_owner_deploy")
            child = real_popen([sys.executable, "-c", "import time; time.sleep(10)"])
            try:
                peer2 = QemuArm64Peer(
                    image=folder, log_dir=tmp_path / "foreign_owner_logs", autopilot=None, ssh_port=ssh_port
                )
                peer2._proc = child
                assert runner._sshd_answers(ssh_port, host="127.0.0.1") is True
                assert peer2.ready() is False
            finally:
                child.terminate()
                child.wait(timeout=5.0)
    finally:
        stop_srv.set()
        if foreign_server is not None:
            foreign_server.close()
        if srv_thread is not None:
            srv_thread.join(timeout=2.0)


def test_mutated_plugin_catalog_pin_does_not_inherit_plugin_auth(tmp_path, monkeypatch):
    """Mutating a loaded plugin catalog pin in memory reclassifies it as project-owned and never borrows plugin auth."""
    from nexus_uav._src.config import resolve as resolve_launch
    from nexus_uav._src.config.catalog import CatalogSource, load_sources
    from nexus_uav._src.core.plugins import LoadedPlugin, NexusPlugin
    from nexus_uav._src.peers import pins as peer_pins

    monkeypatch.setenv("NEXUS_TRUST_PROJECT_PINS", "1")
    tar_path, sha = _build_tar(tmp_path)
    orig_ref = f"github://acme/os/releases/v1/guest.tar@{sha}"
    replaced_ref = f"github://untrusted/os/releases/v1/guest.tar@{sha}"

    veh = sv.vehicle(tmp_path)
    plugin_cat = tmp_path / "plugin.catalog.yaml"
    plugin_cat.write_text(
        yaml.safe_dump(
            {
                "vehicles": {"v": {"usd": {"path": str(veh)}}},
                "scenes": {"s": {"usd": {"path": sv.SCENE}}},
                "pins": {"qemu_arm64": orig_ref},
            }
        ),
        encoding="utf-8",
    )
    plugin_auth_calls: list[str] = []

    def _plugin_token() -> str:
        plugin_auth_calls.append("called")
        return "ghp_secret_plugin_token"

    plugin_obj = NexusPlugin(name="acme", catalog=str(plugin_cat), auth={"github": _plugin_token})
    loaded_plugin = LoadedPlugin(plugin=plugin_obj, entry_name="acme", distribution="acme-plugin", module_dir=tmp_path)
    monkeypatch.setattr(runner, "discover_plugins", lambda: (loaded_plugin,))

    catalog = load_sources(
        [CatalogSource(kind="plugin", name="acme", path=plugin_cat).with_runtime(auth={"github": _plugin_token})]
    )

    # Unmutated plugin pin inherits plugin auth cleanly.
    resolved_orig = resolve_launch(LaunchConfig(vehicle="v", scene="s"), catalog=catalog, fetch=False)
    orig_pin = peer_pins.resolve("qemu_arm64", resolved_orig.pin_sources)
    assert orig_pin is not None
    assert orig_pin.from_project is False
    seen_auth: list[object] = []

    def _fake_fetch(url: str, digest: str, *, cache_dir: Path, timeout: float, auth: object = None) -> Path:
        del url, digest, cache_dir, timeout
        seen_auth.append(auth)
        return tar_path

    monkeypatch.setattr(runner, "fetch_artifact", _fake_fetch)
    image(orig_pin, cache=tmp_path / "cache_orig")
    assert seen_auth == [{"github": _plugin_token}]

    # Mutate catalog.pins["qemu_arm64"] in memory: source label stays the plugin catalog path, but origin is project.
    seen_auth.clear()
    catalog.pins["qemu_arm64"] = replaced_ref
    resolved_mut = resolve_launch(LaunchConfig(vehicle="v", scene="s"), catalog=catalog, fetch=False)
    mut_pin = peer_pins.resolve("qemu_arm64", resolved_mut.pin_sources)
    assert mut_pin is not None
    assert mut_pin.ref == replaced_ref
    assert mut_pin.source == str(plugin_cat)
    assert mut_pin.from_project is True

    image(mut_pin, cache=tmp_path / "cache_mutated")
    assert seen_auth == [None]
    assert plugin_auth_calls == []


def test_multiline_and_newline_terminated_presigned_urls_are_redacted_in_errors():
    """Newline-terminated and multiline presigned HTTPS URLs never leak signatures in validation errors."""
    sha = "a" * 64
    secret = "TopSecretPresignedToken99"
    samples = [
        f"https://cdn.example.com/guest.tar?X-Amz-Signature={secret}@{sha}\n",
        f"https://cdn.example.com/guest.tar?X-Amz-Signature={secret}\n@{sha}",
        f"https://cdn.example.com/guest.tar?X-Amz-Signature=prefix\n{secret}@{sha}",
        f"/tmp/dir\nhttps://user:{secret}@cdn.example.com/guest.tar?X-Amz-Signature={secret}",
    ]
    for bad_ref in samples:
        with pytest.raises(ValueError, match="single-line") as peer_exc:
            QemuArm64Peer(image=bad_ref)
        assert secret not in str(peer_exc.value)
        assert "X-Amz-Signature" not in str(peer_exc.value)

        with pytest.raises(ValueError, match="single-line") as fake_exc:
            QemuArm64Fake(image=bad_ref)
        assert secret not in str(fake_exc.value)
        assert "X-Amz-Signature" not in str(fake_exc.value)

        with pytest.raises(ValueError, match="single-line") as pin_exc:
            check_pin(PeerPin(ref=bad_ref, source="test"))
        assert secret not in str(pin_exc.value)
        assert "X-Amz-Signature" not in str(pin_exc.value)


def test_zst_deploy_dir_symlink_alias_survives_expansion_and_cache_reuse(tmp_path, monkeypatch):
    """Deploy-directory ``.ext4.zst`` symlink aliases expand into the deploy dir and match ``qemuboot.conf`` on cache hit."""
    import io

    if shutil.which("zstd") is None:
        pytest.skip("zstd CLI not installed")

    raw_payload = b"arm64-release-rootfs-payload"
    raw_file = tmp_path / "release.ext4"
    raw_file.write_bytes(raw_payload)
    zst_file = tmp_path / "release.ext4.zst"
    subprocess.run(["zstd", "-q", "-o", str(zst_file), str(raw_file)], check=True)
    zst_bytes = zst_file.read_bytes()

    # 1. Nested target images/release.ext4.zst with deploy-dir symlink guest.ext4.zst -> images/release.ext4.zst.
    tar_nested = tmp_path / "nested_zst_alias.tar"
    with tarfile.open(tar_nested, "w") as archive:
        for fname, payload in (
            ("Image", b"arm64-kernel"),
            ("guest.qemuboot.conf", b"qb_mem = -m 1536\nqb_smp = -smp 3\n"),
            ("images/release.ext4.zst", zst_bytes),
        ):
            info = tarfile.TarInfo(fname)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        sym = tarfile.TarInfo("guest.ext4.zst")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "images/release.ext4.zst"
        archive.addfile(sym)

    sha_nested = hashlib.sha256(tar_nested.read_bytes()).hexdigest()
    pin_nested = PeerPin(ref=f"{tar_nested.as_uri()}@{sha_nested}", source="test")
    cache_nested = tmp_path / "cache_nested"

    kernel1, rootfs1, conf1 = image(pin_nested, cache=cache_nested)
    assert kernel1.name == "Image"
    assert rootfs1.name == "guest.ext4"
    assert rootfs1.read_bytes() == raw_payload
    assert conf1 is not None and conf1.name == "guest.qemuboot.conf"
    assert knobs(conf1)["mem"] == "1536"
    assert knobs(conf1)["smp"] == "3"

    # Cached reuse must not re-expand and must still resolve the same files and qemuboot.conf.
    monkeypatch.setattr(runner, "_expand", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("re-expanded")))
    assert image(pin_nested, cache=cache_nested) == (kernel1, rootfs1, conf1)

    # 2. Top-level timestamped target with deploy-dir symlink alias preserves alias for guest.qemuboot.conf.
    monkeypatch.undo()
    tar_top = tmp_path / "top_zst_alias.tar"
    with tarfile.open(tar_top, "w") as archive:
        for fname, payload in (
            ("Image", b"arm64-kernel-top"),
            ("guest.qemuboot.conf", b"qb_mem = -m 2048\n"),
            ("guest-20260101.rootfs.ext4.zst", zst_bytes),
        ):
            info = tarfile.TarInfo(fname)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        sym = tarfile.TarInfo("guest.ext4.zst")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "guest-20260101.rootfs.ext4.zst"
        archive.addfile(sym)

    sha_top = hashlib.sha256(tar_top.read_bytes()).hexdigest()
    pin_top = PeerPin(ref=f"{tar_top.as_uri()}@{sha_top}", source="test")
    cache_top = tmp_path / "cache_top"

    kernel2, rootfs2, conf2 = image(pin_top, cache=cache_top)
    assert kernel2.name == "Image"
    assert rootfs2.read_bytes() == raw_payload
    assert conf2 is not None and conf2.name == "guest.qemuboot.conf"
    assert knobs(conf2)["mem"] == "2048"
    monkeypatch.setattr(runner, "_expand", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("re-expanded")))
    assert image(pin_top, cache=cache_top) == (kernel2, rootfs2, conf2)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc listener check only")
def test_pid_owns_tcp_listener_returns_none_on_restricted_proc_fd(tmp_path, monkeypatch):
    """Restricted ``/proc/<pid>/fd`` permissions return ``None`` (unknown) so ``ready()`` still probes SSH."""
    port = _free_loopback_port()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    stop_srv = threading.Event()

    def _serve() -> None:
        srv.settimeout(0.1)
        while not stop_srv.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.sendall(b"SSH-2.0-RestrictedProcTest\r\n")

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        folder = _image_dir(tmp_path, name="restricted_proc")
        peer = QemuArm64Peer(image=folder, log_dir=tmp_path / "restricted_logs", autopilot=None, ssh_port=port)

        class _FakeProc:
            pid = os.getpid()

            @staticmethod
            def poll() -> None:
                return None

        peer._proc = _FakeProc()  # type: ignore[assignment]

        # 1. PermissionError on os.listdir(/proc/<pid>/fd) -> unknown (None) -> ready() succeeds via SSH probe.
        real_listdir = os.listdir

        def _deny_listdir(path):
            if str(path).startswith(f"/proc/{os.getpid()}/fd"):
                raise PermissionError("restricted procfs")
            return real_listdir(path)

        monkeypatch.setattr(runner.os, "listdir", _deny_listdir)
        assert runner._pid_owns_tcp_listener(os.getpid(), "127.0.0.1", port) is None
        assert peer.ready() is True

        # 2. PermissionError on os.readlink(/proc/<pid>/fd/*) -> unknown (None) -> ready() succeeds via SSH probe.
        monkeypatch.setattr(runner.os, "listdir", real_listdir)
        real_readlink = os.readlink

        def _deny_readlink(path):
            if str(path).startswith(f"/proc/{os.getpid()}/fd/"):
                raise PermissionError("restricted readlink")
            return real_readlink(path)

        monkeypatch.setattr(runner.os, "readlink", _deny_readlink)
        assert runner._pid_owns_tcp_listener(os.getpid(), "127.0.0.1", port) is None
        assert peer.ready() is True
    finally:
        stop_srv.set()
        srv.close()
        thread.join(timeout=2.0)


@pytest.mark.usefixtures("warp_cpu")
def test_conflicting_pin_diagnostics_redact_presigned_urls(tmp_path, monkeypatch):
    """Conflicting pin errors redact presigned query parameters in both merge and multi-instance paths."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))
    sha_a = "a" * 64
    sha_b = "b" * 64
    secret_a = "MergeSecretA111"
    secret_b = "MergeSecretB222"
    ref_a = f"https://cdn.example.com/a.tar?X-Amz-Signature={secret_a}@{sha_a}"
    ref_b = f"https://cdn.example.com/b.tar?X-Amz-Signature={secret_b}@{sha_b}"

    # 1. _merge_checked_pins redacts both conflicting refs.
    with pytest.raises(CatalogValueError, match=r"disagree on pin ref") as merge_exc:
        L._merge_checked_pins(
            "qemu_arm64",
            [PeerPin(ref=ref_a, source="a"), PeerPin(ref=ref_b, source="b")],
        )
    assert f"https://cdn.example.com/a.tar?<redacted>@{sha_a}" in str(merge_exc.value)
    assert f"https://cdn.example.com/b.tar?<redacted>@{sha_b}" in str(merge_exc.value)
    assert secret_a not in str(merge_exc.value)
    assert secret_b not in str(merge_exc.value)
    assert "X-Amz-Signature" not in str(merge_exc.value)

    # 2. Conflicting pinned and unpinned peer instances in Sim redacts the pinned ref.
    veh = sv.vehicle(tmp_path)
    p1 = QemuArm64Fake(pin=PeerPin(ref=ref_a, source="launch"), ssh_port=None)
    p2 = QemuArm64Fake(ssh_port=None)
    with pytest.raises(ValueError, match=r"conflicting pins") as inst_exc:
        with nx.Sim(
            str(veh),
            scene=sv.SCENE,
            components=[sv.Controller()],
            peers=[p1, p2],
            device="cpu",
            rtf=1.0,
            run_dir=tmp_path / "conflict_run",
        ):
            pass
    assert f"https://cdn.example.com/a.tar?<redacted>@{sha_a}" in str(inst_exc.value)
    assert secret_a not in str(inst_exc.value)
    assert "X-Amz-Signature" not in str(inst_exc.value)


def test_downloads_cache_reused_after_post_fetch_failure_and_removed_on_success(tmp_path, monkeypatch):
    """A post-fetch failure keeps ``_downloads/<sha>`` for retry, and a succeeding run cleans it up."""
    if shutil.which("zstd") is None:
        pytest.skip("zstd CLI not installed")

    tar_path, sha = _build_tar(tmp_path, compress_zst=True)
    cache_override = tmp_path / "retry_cache"
    pin = PeerPin(ref=f"{tar_path.as_uri()}@{sha}", source="test")

    real_which = shutil.which
    monkeypatch.setattr(runner.shutil, "which", lambda name: None if name == "zstd" else real_which(name))
    with pytest.raises(RuntimeError, match="zstd is not installed"):
        image(pin, cache=cache_override)
    dl_dir = cache_override / "_downloads" / sha
    assert dl_dir.is_dir()
    assert not (cache_override / sha).exists()

    # Restoring zstd finishes cleanly and cleans up _downloads/<sha>.
    monkeypatch.setattr(runner.shutil, "which", real_which)
    kernel, rootfs, conf = image(pin, cache=cache_override)
    assert kernel.is_file() and rootfs.is_file() and conf is not None
    assert not dl_dir.exists()
    assert not (cache_override / "_downloads").exists()
