"""Generic ARM64 Quick Emulator (QEMU) companion peer on the :class:`~nexus_uav.sdk.ProcessPeer` contract.

Launches ``qemu-system-aarch64`` with ``-machine virt -cpu cortex-a53``, reads optional Yocto ``qemuboot.conf``
knobs (``qb_mem``, ``qb_smp``, and ``qb_kernel_cmdline_append``), mounts the root filesystem through a throwaway
``snapshot=on`` overlay so the image on disk stays unchanged, attaches the wired flight-controller Universal
Asynchronous Receiver-Transmitter (UART) as a Peripheral Component Interconnect (PCI) serial device
(``-device pci-serial``), forwards configured Transmission Control Protocol (TCP) ports from the run's instance,
and waits for the guest's Secure Shell (SSH) daemon to answer before returning from :meth:`QemuArm64Peer.start`.

Images come either from a local Yocto deploy directory holding ``Image`` and a raw ``.ext4`` root filesystem
(with an optional ``qemuboot.conf``), or from a remote content-addressed ``.tar`` archive pinned as
``<URL>@<sha256>`` (supporting ``https://``, ``github://``, ``s3://``, and ``file://`` via the shared
:func:`~nexus_uav._src.assets.resolver.fetch` resolver, expanding ``.ext4.zst`` root filesystems on first use
under ``<cache_root>/qemu_arm64/<sha256>/``).

Because the emulated guest runs on wall time, ``clock = "free"`` requires ``--rtf 1`` (``rtf=1.0``) before any
peer starts.
"""

from __future__ import annotations

import contextlib
import fcntl
import ipaddress
import math
import numbers
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import urlparse

from nexus_uav._src.assets.resolver import _parse_github_url
from nexus_uav._src.assets.resolver import fetch as fetch_artifact
from nexus_uav._src.core import logger
from nexus_uav._src.core.cache_root import cache_root
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.core.plugins import AuthConfig, discover_plugins
from nexus_uav._src.core.ports import hosts_overlap
from nexus_uav._src.peers import check_peer_attrs, pins
from nexus_uav._src.peers.instance import COUNT, check_instance, port_free
from nexus_uav._src.peers.pins import PeerPin, sanitize_pin_ref, sanitize_url
from nexus_uav._src.peers.process import ProcessPeer

NAME = "qemu_arm64"
"""Canonical peer name: names the peer's log directory, cache folder, pin key, and environment variable."""
LINE = "autopilot"
"""Serial line name toward the flight controller peer (attached as ``-device pci-serial``)."""
EMULATOR = "qemu-system-aarch64"
"""QEMU system emulator executable for ARM64 guests."""
SSH_PORT = 2222
"""Default base host TCP port for instance 0 forwarded to guest port 22 on loopback (``127.0.0.1``)."""
DEFAULT_MEM = "3072"
"""Default guest RAM in mebibytes when ``qemuboot.conf`` is absent or omits ``qb_mem``."""
DEFAULT_SMP = "4"
"""Default guest virtual CPU count when ``qemuboot.conf`` is absent or omits ``qb_smp``."""
BOOT_TIMEOUT = 600.0
"""Default boot timeout in seconds waiting for the guest SSH daemon under software emulation."""
FETCH_TIMEOUT = 120.0
"""Per-connection timeout in seconds when downloading remote guest archives."""
RESERVED_PORT_NAMES: frozenset[str] = frozenset({LINE, "gimbal", "hil", "offboard", "xrce"})
"""Controller and framework port names that QEMU host TCP forwards can't claim or shadow."""

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SCHEMES = ("https", "github", "s3", "file")
_PORT_FORWARD_KEYS = frozenset({"host_port", "guest_port", "host", "faultable"})
_POSITIVE_INT_RE = re.compile(r"^[1-9]\d*$")
_SERIAL_LABEL_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_MEM_SPEC_RE = re.compile(r"^(?:size=)?(?P<num>\d+)(?P<unit>[a-zA-Z]*)(?:,.*)?$")
_SMP_SPEC_RE = re.compile(r"^(?:cpus=)?(?P<num>[1-9]\d*)(?:,.*)?$")


def _require_instance(instance: Any) -> int:
    checked = check_instance(instance, owner=NAME)
    if checked is None:
        raise ValueError(f"{NAME} instance must be an integer in 0..{COUNT - 1}, got None")
    return checked


def _check_optional_str(value: Any, *, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or any(ch in value for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"{label} must be a single-line string or None, got {value!r}")
    return value.strip() or None


def _check_optional_label(value: Any) -> str | None:
    cleaned = _check_optional_str(value, label="label")
    if cleaned is not None and not _SERIAL_LABEL_RE.fullmatch(cleaned):
        raise ValueError(f"label {value!r} is invalid; use only ASCII letters, digits, '_' and '-'")
    return cleaned


def _check_optional_pathlike(value: Any, *, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str | os.PathLike):
        raise ValueError(f"{label} must be a string, path, or None, got {type(value).__name__}")
    raw = os.fspath(value)
    if not isinstance(raw, str) or any(ch in raw for ch in ("\x00", "\n", "\r")):
        safe = sanitize_pin_ref(raw) if isinstance(raw, str) else type(raw).__name__
        raise ValueError(f"{label} must be a single-line string, path, or None, got {safe!r}")
    return raw


def _check_serial_end(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or any(ch in value for ch in ("\x00", "\n", "\r", ",")):
        raise ValueError(f"serial endpoint path must be a single-line path without commas, got {value!r}")
    return value


def _qemu_opt_escape(value: str, *, label: str) -> str:
    """Check a path or value and double commas for safe embedding in QEMU comma-delimited option strings."""
    if not value or any(ch in value for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"{label} must be a non-empty single-line value without NUL bytes, got {value!r}")
    return value.replace(",", ",,")


def _check_port_number(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65535:
        raise ValueError(f"{label} must be an integer in 1..65535, got {value!r}")
    return value


def _check_instance_port(base_port: int, instance: int, *, label: str = "host_port") -> int:
    checked_instance = _require_instance(instance)
    base = _check_port_number(base_port, label=label)
    effective = base + checked_instance
    if effective > 65535:
        raise ValueError(f"{label} + instance must not exceed 65535, got {base} + {checked_instance} = {effective}")
    return effective


def _check_bind_host(raw: Any) -> str:
    if raw is None:
        return "127.0.0.1"
    if not isinstance(raw, str):
        raise ValueError(f"forward host must be an IPv4 address string, got {type(raw).__name__}")
    cleaned = raw.strip()
    if not cleaned:
        return "127.0.0.1"
    if any(ch in cleaned for ch in (",", "\n", "\r", "\x00", " ")):
        raise ValueError(
            f"invalid forward bind host {raw!r}; expected an IPv4 address such as '127.0.0.1' or '0.0.0.0'"
        )
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"invalid forward bind host {raw!r}; expected an IPv4 address such as '127.0.0.1' or '0.0.0.0'"
        ) from exc
    if not isinstance(addr, ipaddress.IPv4Address):
        raise ValueError(
            f"invalid forward bind host {raw!r}; QEMU user networking supports IPv4 addresses only "
            "(such as '127.0.0.1' or '0.0.0.0')"
        )
    return str(addr)


def _check_boot_timeout(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"boot_timeout must be a finite positive number, got {value!r}")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(f"boot_timeout must be a finite positive number, got {value!r}")
    return seconds


@dataclass(frozen=True)
class PortForward:
    """One host-to-guest TCP port forward rule for :class:`QemuArm64Peer`.

    Host ports offset upward by the run's ``instance`` index so concurrent runs on one machine never collide.

    Attributes:
        host_port: Base host TCP port for instance 0 (``1..65535``).
        guest_port: Target TCP port inside the ARM64 guest (``1..65535``).
        host: Host bind IP address (defaults to loopback ``"127.0.0.1"``; use ``"0.0.0.0"`` for local network access).
        faultable: Whether the run wraps this port in a fault-injection proxy (defaults to ``True``).
    """

    host_port: int
    guest_port: int
    host: str = "127.0.0.1"
    faultable: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "host_port", _check_port_number(self.host_port, label="host_port"))
        object.__setattr__(self, "guest_port", _check_port_number(self.guest_port, label="guest_port"))
        object.__setattr__(self, "host", _check_bind_host(self.host))
        if not isinstance(self.faultable, bool):
            raise ValueError(f"faultable must be a bool, got {self.faultable!r}")


def _coerce_forward(name: str, spec: Any) -> PortForward:
    if isinstance(spec, PortForward):
        return spec
    if isinstance(spec, Mapping):
        unknown = sorted(set(spec) - _PORT_FORWARD_KEYS)
        if unknown:
            raise ValueError(f"forward {name!r} has unexpected key(s): {', '.join(unknown)}")
        if "host_port" not in spec or "guest_port" not in spec:
            raise ValueError(f"forward {name!r} mapping requires 'host_port' and 'guest_port'")
        return PortForward(
            host_port=spec["host_port"],
            guest_port=spec["guest_port"],
            host=spec.get("host", "127.0.0.1"),
            faultable=spec.get("faultable", True),
        )
    if isinstance(spec, (tuple, list)):
        if len(spec) == 2:
            return PortForward(host_port=spec[0], guest_port=spec[1])
        if len(spec) == 3:
            return PortForward(host_port=spec[0], guest_port=spec[1], host=spec[2])
        if len(spec) == 4:
            return PortForward(host_port=spec[0], guest_port=spec[1], host=spec[2], faultable=spec[3])
        raise ValueError(
            f"forward {name!r} sequence must have 2 to 4 items "
            "(host_port, guest_port[, host[, faultable]]), "
            f"got {len(spec)}"
        )
    if isinstance(spec, int) and not isinstance(spec, bool):
        return PortForward(host_port=spec, guest_port=spec)
    raise TypeError(
        f"forward {name!r} must be a PortForward, mapping, (host_port, guest_port[, host]) tuple, or port int, "
        f"got {type(spec).__name__}"
    )


def parse_forwards(
    port_forwards: Mapping[str, Any] | None = None,
    *,
    ssh_port: int | None = SSH_PORT,
) -> dict[str, PortForward]:
    """Normalize configured TCP host port forwards into validated :class:`PortForward` entries.

    When ``ssh_port`` isn't ``None`` and ``port_forwards`` doesn't define ``"ssh"``, adds a loopback SSH forward
    mapping ``127.0.0.1:(ssh_port + instance)`` to guest port ``22``.

    Raises:
        ValueError: A link name is blank, a port or bind host is invalid, or two forwards overlap on the same
            host port and bind address.
        TypeError: ``port_forwards`` isn't a mapping or an entry has an unsupported type.
    """
    parsed: dict[str, PortForward] = {}
    if port_forwards is not None:
        if not isinstance(port_forwards, Mapping):
            raise TypeError(f"forwards must be a mapping keyed by link name, got {type(port_forwards).__name__}")
        for raw_name, spec in port_forwards.items():
            if not isinstance(raw_name, str) or not raw_name.strip() or "\n" in raw_name or "\r" in raw_name:
                raise ValueError(f"forward link name must be a non-empty single-line string, got {raw_name!r}")
            link_name = raw_name.strip()
            if link_name in RESERVED_PORT_NAMES:
                reserved = ", ".join(sorted(RESERVED_PORT_NAMES))
                raise ValueError(f"forward link name {link_name!r} is reserved; choose a name outside ({reserved})")
            if link_name in parsed:
                raise ValueError(f"duplicate forward link name after stripping whitespace: {link_name!r}")
            parsed[link_name] = _coerce_forward(link_name, spec)

    checked_ssh = _check_port_number(ssh_port, label="ssh_port") if ssh_port is not None else None
    if "ssh" not in parsed and checked_ssh is not None:
        parsed["ssh"] = PortForward(host_port=checked_ssh, guest_port=22, host="127.0.0.1")

    seen: list[tuple[str, PortForward]] = []
    for name, fwd in parsed.items():
        for prev_name, prev in seen:
            if prev.host_port == fwd.host_port and hosts_overlap(prev.host, fwd.host):
                raise ValueError(
                    f"forward {name!r} ({fwd.host}:{fwd.host_port}) conflicts with {prev_name!r} "
                    f"({prev.host}:{prev.host_port})"
                )
        seen.append((name, fwd))
    return parsed


def cache_dir() -> Path:
    """Return the active cache folder for downloaded and expanded ARM64 guest images."""
    return cache_root() / NAME


def _is_archive_ref(ref: str) -> bool:
    """Return whether ``ref`` denotes a URL-addressed archive rather than a local directory path."""
    return "://" in ref and not ref.startswith(("/", "./", "../", "~"))


def check_pin(pin: PeerPin) -> PeerPin:
    """Check an ARM64 guest image reference as either ``<URL>@<sha256>`` or a local Yocto deploy directory.

    Supported remote archive schemes are ``https://``, ``github://``, ``s3://``, and ``file://`` with a 64-character
    lowercase hexadecimal sha256 digest. Local directories must contain ``Image`` and a raw ``.ext4`` root
    filesystem.

    Raises:
        ValueError: ``pin.ref`` has an invalid form, uses an unsupported scheme, or names a directory missing ``Image``
            or a raw ``.ext4`` root filesystem.
    """
    if any(ch in pin.ref for ch in ("\x00", "\n", "\r")) or not pin.ref.strip():
        raise ValueError(
            f"{pin.source}: the {NAME} pin must be a non-empty single-line reference, got {sanitize_pin_ref(pin.ref)!r}"
        )
    ref = pin.ref.strip()
    if _is_archive_ref(ref):
        url, sep, sha = ref.rpartition("@")
        try:
            parsed = urlparse(url) if sep else None
        except ValueError:
            parsed = None
        if not sep or parsed is None or parsed.scheme not in _SCHEMES or not _SHA256.fullmatch(sha):
            schemes = ", ".join(f"{s}://" for s in _SCHEMES)
            raise ValueError(
                f"{pin.source}: the {NAME} pin {sanitize_pin_ref(ref)!r} is not in the form <URL>@<sha256>, "
                f"the URL on {schemes}"
            )
        safe_url = sanitize_url(url)
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise ValueError(f"{pin.source}: {NAME} archive URL {safe_url!r} must not contain embedded userinfo")
        if parsed.scheme == "github":
            if parsed.query or parsed.fragment:
                raise ValueError(
                    f"{pin.source}: invalid github:// URL {safe_url!r}; query parameters and fragments aren't supported"
                )
            try:
                _parse_github_url(url)
            except ValueError as exc:
                msg = str(exc).replace(url, safe_url)
                raise ValueError(f"{pin.source}: {msg}") from None
        elif parsed.scheme == "s3":
            if parsed.query or parsed.fragment or not parsed.netloc or not parsed.path.lstrip("/"):
                raise ValueError(f"{pin.source}: invalid s3:// URL {safe_url!r}; expected s3://<bucket>/<key>")
        elif parsed.scheme == "https":
            if not parsed.netloc:
                raise ValueError(f"{pin.source}: invalid https:// URL {safe_url!r}; missing host")
        elif parsed.scheme == "file":
            if parsed.query or parsed.fragment or not parsed.path:
                raise ValueError(f"{pin.source}: invalid file:// URL {safe_url!r}; missing path")
        return pin
    folder = Path(ref).expanduser()
    if not folder.is_dir():
        raise ValueError(
            f"{pin.source}: the {NAME} pin {sanitize_pin_ref(ref)!r} is neither <URL>@<sha256> nor a directory holding an image"
        )
    _image_files(folder, pin.source)
    return pin


def _dedupe_by_target(entries: list[Path]) -> dict[Path, list[Path]]:
    """Group matching file paths by their resolved target so Yocto symlinks count once."""
    by_target: dict[Path, list[Path]] = {}
    for entry in entries:
        by_target.setdefault(entry.resolve(), []).append(entry)
    return by_target


def _image_files(folder: Path, source: str) -> tuple[Path, Path, Path | None]:
    """Return ``(kernel, rootfs, qemuboot_conf)`` inside ``folder``.

    Deduplicates symlink aliases pointing to the same file, rejects directories with more than one distinct ``.ext4``
    root filesystem, and pairs ``qemuboot.conf`` only when it matches the chosen root filesystem unambiguously.

    Raises:
        ValueError: ``folder`` lacks ``Image`` or a raw ``.ext4`` root filesystem, or holds ambiguous rootfs or
            ``qemuboot.conf`` candidates.
    """
    kernel = folder / "Image"
    rootfs_by_target = _dedupe_by_target(sorted(p for p in folder.glob("*.ext4") if p.is_file()))
    if not kernel.is_file() or not rootfs_by_target:
        has_zst = any(p.is_file() for p in folder.glob("*.ext4.zst"))
        hint = " (found compressed .ext4.zst; decompress it or pass a <URL>@<sha256> tar archive)" if has_zst else ""
        raise ValueError(f"{source}: {folder} holds no image: it needs Image and a raw .ext4 rootfs{hint}")
    if len(rootfs_by_target) > 1:
        names = ", ".join(sorted(target.name for target in rootfs_by_target))
        raise ValueError(
            f"{source}: {folder} holds ambiguous .ext4 rootfs images ({names}); "
            "pass a directory with a single rootfs image"
        )
    zst_by_target = _dedupe_by_target(sorted(p for p in folder.glob("*.ext4.zst") if p.is_file()))
    unmatched_zst = _unmatched_zst_targets(zst_by_target, rootfs_by_target)
    if unmatched_zst:
        names = ", ".join(sorted([*(t.name for t in rootfs_by_target), *(t.name for t in unmatched_zst)]))
        raise ValueError(
            f"{source}: {folder} holds ambiguous .ext4 and .ext4.zst rootfs candidates ({names}); "
            "pass a directory with a single rootfs image"
        )
    (rootfs_target, rootfs_entries) = next(iter(rootfs_by_target.items()))
    chosen_rootfs = rootfs_entries[0]

    conf_by_target = _dedupe_by_target(
        sorted(
            p
            for p in folder.glob("*qemuboot.conf")
            if p.is_file() and (p.name == "qemuboot.conf" or p.name.endswith(".qemuboot.conf"))
        )
    )
    if not conf_by_target:
        return kernel, chosen_rootfs, None

    rootfs_stems: set[str] = set()
    for path in (*rootfs_entries, rootfs_target):
        stem = path.name.removesuffix(".ext4")
        rootfs_stems.add(stem)
        rootfs_stems.add(stem.removesuffix(".rootfs"))
    for zst_target, zst_entries in zst_by_target.items():
        for path in (*zst_entries, zst_target):
            stem = path.name.removesuffix(".ext4.zst")
            rootfs_stems.add(stem)
            rootfs_stems.add(stem.removesuffix(".rootfs"))

    matched: list[tuple[Path, list[Path]]] = []
    for conf_target, conf_entries in conf_by_target.items():
        if any(
            c.name == "qemuboot.conf" or c.name.removesuffix(".qemuboot.conf") in rootfs_stems
            for c in (*conf_entries, conf_target)
        ):
            matched.append((conf_target, conf_entries))

    if len(matched) == 1:
        return kernel, chosen_rootfs, matched[0][1][0]
    if len(matched) > 1:
        names = ", ".join(sorted(target.name for target, _ in matched))
        raise ValueError(f"{source}: {folder} holds multiple matching qemuboot.conf files ({names})")
    if len(conf_by_target) > 1:
        names = ", ".join(sorted(target.name for target in conf_by_target))
        raise ValueError(
            f"{source}: {folder} holds multiple distinct qemuboot.conf files ({names}) "
            f"that don't unambiguously match {chosen_rootfs.name}"
        )
    return kernel, chosen_rootfs, None


def _parse_qb_mem(raw: str) -> str:
    """Parse a Yocto ``qb_mem`` option (such as ``-m 2G`` or ``-m 512M``) into an integer mebibyte string."""
    stripped = raw.strip()
    if not stripped:
        return DEFAULT_MEM
    tokens = stripped.split()
    if tokens[0] == "-m":
        if len(tokens) != 2:
            raise ValueError(f"unsupported qb_mem value {raw!r}; expected '-m <size>[K|M|G]'")
        spec = tokens[1]
    elif tokens[0].startswith("-m") and len(tokens) == 1:
        spec = tokens[0][2:]
    elif len(tokens) == 1 and not tokens[0].startswith("-"):
        spec = tokens[0]
    else:
        raise ValueError(f"unsupported qb_mem value {raw!r}; expected '-m <size>[K|M|G]'")
    match = _MEM_SPEC_RE.fullmatch(spec)
    if match is None:
        raise ValueError(f"unsupported qb_mem memory size {raw!r}; expected integer mebibytes or K/M/G unit")
    amount = int(match.group("num"))
    unit = match.group("unit").lower()
    if amount <= 0:
        raise ValueError(f"qb_mem must be positive, got {raw!r}")
    if unit in ("", "m", "mb", "mib"):
        mib = amount
    elif unit in ("g", "gb", "gib"):
        mib = amount * 1024
    elif unit in ("k", "kb", "kib"):
        if amount % 1024 != 0:
            raise ValueError(f"qb_mem in kibibytes must be an exact multiple of 1024, got {raw!r}")
        mib = amount // 1024
    else:
        raise ValueError(f"unsupported qb_mem unit {match.group('unit')!r} in {raw!r}; expected K, M, or G")
    return str(mib)


def _parse_qb_smp(raw: str) -> str:
    """Parse a Yocto ``qb_smp`` option (such as ``-smp 4`` or ``-smp cpus=2``) into a positive integer string."""
    stripped = raw.strip()
    if not stripped:
        return DEFAULT_SMP
    tokens = stripped.split()
    if tokens[0] == "-smp":
        if len(tokens) != 2:
            raise ValueError(f"unsupported qb_smp value {raw!r}; expected '-smp <count>'")
        spec = tokens[1]
    elif len(tokens) == 1 and not tokens[0].startswith("-"):
        spec = tokens[0]
    else:
        raise ValueError(f"unsupported qb_smp value {raw!r}; expected '-smp <count>'")
    match = _SMP_SPEC_RE.fullmatch(spec)
    if match is None:
        raise ValueError(f"unsupported qb_smp value {raw!r}; expected a positive CPU count")
    return match.group("num")


def knobs(conf: Path | None) -> dict[str, str]:
    """Parse standard Yocto ``qemuboot.conf`` boot knobs with safe defaults.

    Reads ``qb_mem`` (normalized to integer mebibytes, supporting ``K``, ``M``, and ``G`` suffixes),
    ``qb_smp`` (virtual CPU count), and ``qb_kernel_cmdline_append`` (extra kernel command-line parameters),
    falling back to :data:`DEFAULT_MEM`, :data:`DEFAULT_SMP`, and ``""`` when ``conf`` is ``None`` or omits a key.

    Raises:
        ValueError: ``qb_mem`` or ``qb_smp`` uses an unsupported unit or syntax.
    """
    values: dict[str, str] = {}
    if conf is not None:
        for line in conf.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(("[", "#", ";")):
                continue
            key, sep, value = line.partition("=")
            if sep:
                values[key.strip()] = value.strip()
    return {
        "mem": _parse_qb_mem(values.get("qb_mem", "")),
        "smp": _parse_qb_smp(values.get("qb_smp", "")),
        "append": values.get("qb_kernel_cmdline_append", ""),
    }


def forwards(
    instance: int,
    port_forwards: Mapping[str, PortForward] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build the run's port-map entries for ``instance`` from ``port_forwards``."""
    resolved = parse_forwards(None) if port_forwards is None else dict(port_forwards)
    out: dict[str, dict[str, Any]] = {}
    for name, fwd in resolved.items():
        port = _check_instance_port(fwd.host_port, instance, label=f"forward {name!r} host_port")
        entry: dict[str, Any] = {"protocol": "tcp", "host": fwd.host, "port": port}
        if not fwd.faultable:
            entry["faultable"] = False
        out[name] = entry
    return out


def command(
    kernel: Path,
    rootfs: Path,
    knob: Mapping[str, str],
    serial_end: str | None,
    instance: int,
    *,
    port_forwards: Mapping[str, PortForward] | None = None,
) -> list[str]:
    """Build the ``qemu-system-aarch64`` argument vector for one ARM64 guest run.

    Args:
        kernel: Path to the ARM64 Linux kernel ``Image``.
        rootfs: Path to the raw ``.ext4`` root filesystem image (mounted with ``snapshot=on``).
        knob: Boot parameters from :func:`knobs` (``mem``, ``smp``, and ``append``).
        serial_end: Host pseudo-terminal path for the flight-controller UART, or ``None`` for no PCI serial device.
        instance: Run instance index offsetting every forwarded host TCP port.
        port_forwards: Validated :class:`PortForward` mapping (defaults to loopback SSH forwarding).

    Returns:
        Complete argument vector starting with ``qemu-system-aarch64``.
    """
    resolved = parse_forwards(None) if port_forwards is None else dict(port_forwards)
    fwd_rules: list[str] = []
    for name, fwd in resolved.items():
        host_port = _check_instance_port(fwd.host_port, instance, label=f"forward {name!r} host_port")
        fwd_rules.append(f"hostfwd=tcp:{fwd.host}:{host_port}-:{fwd.guest_port}")
    netdev = f"user,id=net0,{','.join(fwd_rules)}" if fwd_rules else "user,id=net0"
    mem = str(knob["mem"]).strip()
    smp = str(knob["smp"]).strip()
    if not _POSITIVE_INT_RE.fullmatch(mem):
        raise ValueError(f"QEMU memory knob must be a positive integer string, got {knob['mem']!r}")
    if not _POSITIVE_INT_RE.fullmatch(smp):
        raise ValueError(f"QEMU smp knob must be a positive integer string, got {knob['smp']!r}")
    extra_append = knob.get("append", "")
    if not isinstance(extra_append, str) or any(ch in extra_append for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"QEMU kernel append knob must be a single-line string, got {extra_append!r}")
    kernel_str = str(kernel)
    if not kernel_str or any(ch in kernel_str for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"kernel path must be a non-empty single-line path, got {kernel!r}")
    escaped_rootfs = _qemu_opt_escape(str(rootfs), label="rootfs")
    checked_serial = _check_serial_end(serial_end) if serial_end is not None else None
    append = (
        f"root=/dev/vda rw highres=off mem={mem}M ip=dhcp console=ttyAMA0 console=hvc0 net.ifnames=0 {extra_append}"
    ).strip()
    argv = [
        EMULATOR,
        *("-machine", "virt", "-cpu", "cortex-a53"),
        *("-smp", smp, "-m", mem),
        *("-kernel", kernel_str, "-append", append),
        # snapshot=on routes guest writes to a throwaway overlay so the rootfs on disk stays untouched.
        *("-drive", f"id=disk0,file={escaped_rootfs},if=none,format=raw,snapshot=on"),
        *("-device", "virtio-blk-pci,drive=disk0"),
        # romfile= skips Preboot Execution Environment (PXE) option ROMs missing from minimal QEMU packages.
        *("-device", "virtio-net-pci,netdev=net0,romfile="),
        *("-netdev", netdev),
        *("-object", "rng-random,filename=/dev/urandom,id=rng0"),
        *("-device", "virtio-rng-pci,rng=rng0"),
    ]
    if checked_serial:
        argv.extend(
            [
                *("-chardev", f"serial,id=uart0,path={checked_serial}"),
                *("-device", "pci-serial,chardev=uart0"),
            ]
        )
    argv.append("-nographic")
    return argv


_SSH_PROBE_MAX_BYTES = 4096
_SSH_PROBE_TIMEOUT = 2.0


def _pid_owns_tcp_listener(pid: int, host: str, port: int) -> bool | None:
    """Return whether ``pid`` (or a direct child) owns a TCP listening socket on ``host:port`` on Linux.

    Returns ``None`` on platforms or environments where ``/proc/net/tcp`` or ``/proc/<pid>/fd`` isn't readable.
    """
    if sys.platform != "linux":
        return None
    proc_tcp = Path("/proc/net/tcp")
    fd_dir = Path(f"/proc/{pid}/fd")
    try:
        tcp_lines = proc_tcp.read_text(encoding="ascii").splitlines()[1:]
        os.stat(fd_dir)
    except FileNotFoundError:
        return False if proc_tcp.is_file() else None
    except OSError:
        return None

    target_port_hex = f"{port:04X}"
    if host in ("", "0.0.0.0", "*"):
        allowed_hosts: set[str] | None = None
    else:
        host_hex = f"{struct.unpack('=I', socket.inet_aton(host))[0]:08X}"
        allowed_hosts = {host_hex, "00000000"}

    listener_inodes: set[str] = set()
    for line in tcp_lines:
        cols = line.split()
        if len(cols) < 10 or cols[3] != "0A":
            continue
        addr_hex, _, port_hex = cols[1].partition(":")
        if port_hex != target_port_hex:
            continue
        if allowed_hosts is not None and addr_hex not in allowed_hosts:
            continue
        listener_inodes.add(cols[9])
    if not listener_inodes:
        return False

    candidate_pids: list[int] = [pid]
    task_dir = Path(f"/proc/{pid}/task")
    with contextlib.suppress(OSError):
        for tid_dir in task_dir.iterdir():
            with contextlib.suppress(OSError):
                for tok in (tid_dir / "children").read_text(encoding="ascii").split():
                    if tok.isdigit():
                        candidate_pids.append(int(tok))

    unreadable_fd = False
    for check_pid in candidate_pids:
        p_fd_dir = Path(f"/proc/{check_pid}/fd")
        try:
            entries = os.listdir(p_fd_dir)
        except FileNotFoundError:
            continue
        except OSError:
            unreadable_fd = True
            continue
        for entry in entries:
            try:
                link = os.readlink(p_fd_dir / entry)
            except FileNotFoundError:
                continue
            except OSError:
                unreadable_fd = True
                continue
            if link.startswith("socket:[") and link.endswith("]") and link[8:-1] in listener_inodes:
                return True
    if unreadable_fd:
        return None
    return False


def _sshd_answers(port: int, *, host: str = "127.0.0.1") -> bool:
    """Return whether a TCP listener on ``host:port`` answers with an SSH identification line."""
    connect_host = "127.0.0.1" if host in ("", "0.0.0.0", "*") else host
    deadline = time.monotonic() + _SSH_PROBE_TIMEOUT
    try:
        with socket.create_connection((connect_host, port), timeout=_SSH_PROBE_TIMEOUT) as sock:
            buf = bytearray()
            while len(buf) < _SSH_PROBE_MAX_BYTES:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                sock.settimeout(remaining)
                chunk = sock.recv(_SSH_PROBE_MAX_BYTES - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
                if any(line.startswith(b"SSH-") for line in bytes(buf).splitlines()):
                    return True
            return any(line.startswith(b"SSH-") for line in bytes(buf).splitlines())
    except OSError:
        return False


def _resolve_plugin_auth(pin: PeerPin, scheme: str) -> AuthConfig:
    """Look up the installed plugin owning ``pin`` for ``scheme``, or ``None`` for ambient credentials."""
    if pin.from_project or scheme not in ("s3", "github"):
        return None
    source = pin.source
    plugins = discover_plugins()
    if not plugins:
        return None
    for loaded in plugins:
        name = loaded.plugin.name
        catalog_path = loaded.resolved_catalog()
        if (
            source == f"plugin {name}"
            or (source.startswith("preset ") and source.endswith(f" (plugin {name})"))
            or (catalog_path is not None and source == str(catalog_path))
        ):
            return loaded.plugin.auth or None
    return None


def _expand(zst: Path, *, out: Path | None = None) -> Path:
    """Decompress a ``.ext4.zst`` root filesystem atomically via ``zstd``."""
    if shutil.which("zstd") is None:
        raise RuntimeError(f"zstd is not installed, and the {NAME} image rootfs is zstd-compressed")
    target_out = out if out is not None else zst.with_suffix("")
    partial = target_out.with_name(f"{target_out.name}.partial")
    logger.info(f"decompressing {zst.name} -> {target_out} (once per pin) ...")
    try:
        subprocess.run(["zstd", "-dq", "-f", "-o", str(partial), "--", str(zst)], check=True)
        os.replace(partial, target_out)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return target_out


def _unmatched_zst_targets(
    zst_by_target: Mapping[Path, list[Path]],
    raw_by_target: Mapping[Path, list[Path]],
) -> list[Path]:
    """Return resolved ``.ext4.zst`` targets not already expanded to a matching ``.ext4`` in ``raw_by_target``."""
    unmatched: list[Path] = []
    for target, entries in zst_by_target.items():
        if target.with_suffix("") in raw_by_target:
            continue
        if entries and all(
            entry.with_suffix("").is_file() and entry.with_suffix("").resolve() in raw_by_target for entry in entries
        ):
            continue
        unmatched.append(target)
    return unmatched


def _expand_deploy_zst(zst_target: Path, zst_entries: list[Path]) -> None:
    """Expand one ``.ext4.zst`` rootfs into the deploy directory, keeping every deploy-directory symlink alias."""
    primary_entry = zst_target if zst_target in zst_entries else zst_entries[0]
    primary_out = primary_entry.with_suffix("")
    _expand(zst_target, out=primary_out)
    for alias_entry in zst_entries:
        alias_out = alias_entry.with_suffix("")
        if alias_out == primary_out:
            continue
        if alias_out.is_symlink() or alias_out.exists():
            alias_out.unlink()
        alias_out.symlink_to(primary_out.name)


def _deploy_dir(root: Path) -> Path:
    """Return ``root`` or its single top-level extracted wrapper subdirectory holding ``Image``."""
    if (root / "Image").is_file():
        return root
    if root.is_dir():
        entries = sorted(root.iterdir())
        if len(entries) == 1 and entries[0].is_dir() and (entries[0] / "Image").is_file():
            return entries[0]
    return root


def _check_contained_symlinks(root: Path, source: str) -> None:
    """Verify every symlink inside extracted archive directory ``root`` resolves strictly within ``root``."""
    resolved_root = root.resolve()
    for current_root, dirnames, filenames in os.walk(root):
        base = Path(current_root)
        for entry_name in (*dirnames, *filenames):
            candidate = base / entry_name
            if not candidate.is_symlink():
                continue
            resolved = candidate.resolve()
            try:
                resolved.relative_to(resolved_root)
            except ValueError as exc:
                raise ValueError(
                    f"{source}: extracted archive symlink {candidate.relative_to(root)} escapes cache root"
                ) from exc


def _prepare_archive_rootfs(content: Path, source: str, *, fresh_extract: bool) -> None:
    """Check raw ``.ext4`` and compressed ``.ext4.zst`` candidates together and expand a sole ``.ext4.zst``."""
    raw_by_target = _dedupe_by_target(sorted(p for p in content.glob("*.ext4") if p.is_file()))
    zst_by_target = _dedupe_by_target(sorted(p for p in content.glob("*.ext4.zst") if p.is_file()))
    if fresh_extract:
        if raw_by_target and zst_by_target:
            names = ", ".join(sorted([*(t.name for t in raw_by_target), *(t.name for t in zst_by_target)]))
            raise ValueError(
                f"{source}: archive holds both raw .ext4 and compressed .ext4.zst rootfs candidates ({names}); "
                "package a single rootfs image"
            )
        if len(zst_by_target) > 1:
            names = ", ".join(sorted(t.name for t in zst_by_target))
            raise ValueError(f"{source}: archive holds ambiguous .ext4.zst rootfs images ({names})")
        if zst_by_target:
            zst_target, zst_entries = next(iter(zst_by_target.items()))
            _expand_deploy_zst(zst_target, zst_entries)
        return
    unmatched_zst = _unmatched_zst_targets(zst_by_target, raw_by_target)
    if raw_by_target and unmatched_zst:
        names = ", ".join(sorted([*(t.name for t in raw_by_target), *(t.name for t in unmatched_zst)]))
        raise ValueError(f"{source}: {content} holds ambiguous .ext4 and .ext4.zst rootfs candidates ({names})")
    if not raw_by_target:
        if len(zst_by_target) > 1:
            names = ", ".join(sorted(t.name for t in zst_by_target))
            raise ValueError(f"{source}: {content} holds ambiguous .ext4.zst rootfs images ({names})")
        if zst_by_target:
            zst_target, zst_entries = next(iter(zst_by_target.items()))
            _expand_deploy_zst(zst_target, zst_entries)


def _fetch_archive(
    url: str,
    sha: str,
    downloads_root: Path,
    *,
    timeout: float = FETCH_TIMEOUT,
    auth: AuthConfig = None,
) -> Path:
    """Download and sha256-verify an archive through the shared :func:`~nexus_uav._src.assets.resolver.fetch` helper."""
    try:
        return fetch_artifact(url, sha, cache_dir=downloads_root, timeout=timeout, auth=auth)
    except Exception as exc:
        safe = sanitize_url(url)
        if safe == url:
            raise
        msg = str(exc).replace(url, safe)
        try:
            parsed = urlparse(url)
        except ValueError:
            parsed = None
        if parsed is not None:
            if parsed.query:
                msg = msg.replace(parsed.query, "<redacted>")
            if parsed.fragment:
                msg = msg.replace(f"#{parsed.fragment}", "")
            if parsed.password:
                msg = msg.replace(parsed.password, "<redacted>")
        try:
            rebuilt: Exception = type(exc)(msg)
        except TypeError:
            rebuilt = RuntimeError(msg)
        raise rebuilt from None


def image(
    pin: PeerPin | str | os.PathLike[str],
    *,
    cache: str | os.PathLike[str] | None = None,
    auth: AuthConfig = None,
    timeout: float = FETCH_TIMEOUT,
) -> tuple[Path, Path, Path | None]:
    """Resolve an ARM64 guest image into ``(kernel, rootfs, qemuboot_conf)``.

    Local Yocto deploy directories resolve in place without copying. Remote ``<URL>@<sha256>`` ``.tar`` archives
    download and sha256-verify through the shared :func:`~nexus_uav._src.assets.resolver.fetch` resolver under a
    per-digest advisory file lock, extract safely into ``<cache>/<sha256>/``, and expand any ``.ext4.zst`` root
    filesystem once.

    Raises:
        ValueError: ``pin`` has an invalid form or holds no valid ``Image`` and raw ``.ext4`` root filesystem.
        RuntimeError: Downloading, verifying, unpacking, or decompressing the archive failed.
    """
    resolved_pin = pin if isinstance(pin, PeerPin) else PeerPin(ref=os.fspath(pin), source="image")
    checked = check_pin(resolved_pin)
    ref = checked.ref.strip()
    if not _is_archive_ref(ref):
        return _image_files(Path(ref).expanduser(), checked.source)

    url, _, sha = ref.rpartition("@")
    root = Path(cache) if cache is not None else cache_dir()
    folder = root / sha
    root.mkdir(parents=True, exist_ok=True)

    with open(root / f"{sha}.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        deploy = _deploy_dir(folder)
        if not (deploy / "Image").is_file():
            effective_auth = auth if auth is not None else _resolve_plugin_auth(checked, urlparse(url).scheme)
            downloads_root = root / "_downloads"
            logger.info(f"fetching the {NAME} image {sanitize_url(url)} -> {folder} (once per pin) ...")
            tar_path = _fetch_archive(url, sha, downloads_root, timeout=timeout, auth=effective_auth)
            staging = root / f"{sha}.partial"
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True, exist_ok=True)
            try:
                with tarfile.open(tar_path) as archive:
                    archive.extractall(staging, filter="data")
                _check_contained_symlinks(staging, checked.source)
                content = _deploy_dir(staging)
                _prepare_archive_rootfs(content, checked.source, fresh_extract=True)
                _image_files(content, checked.source)
                if folder.exists():
                    shutil.rmtree(folder)
                os.replace(staging, folder)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            # Remove the temporary downloaded archive only after publishing the expanded folder.
            try:
                tar_path.resolve().relative_to(downloads_root.resolve())
            except ValueError:
                pass
            else:
                shutil.rmtree(downloads_root / sha, ignore_errors=True)
                with contextlib.suppress(OSError):
                    downloads_root.rmdir()
        else:
            _check_contained_symlinks(folder, checked.source)
            _prepare_archive_rootfs(deploy, checked.source, fresh_extract=False)
        _check_contained_symlinks(folder, checked.source)
        return _image_files(_deploy_dir(folder), checked.source)


def prepare(
    ref: PeerPin | str | os.PathLike[str],
    *,
    cache: str | os.PathLike[str] | None = None,
    auth: AuthConfig = None,
    timeout: float = FETCH_TIMEOUT,
) -> tuple[Path, Path, Path | None]:
    """Download, verify, and expand an explicit ARM64 guest image outside a run's startup budget."""
    pin = ref if isinstance(ref, PeerPin) else PeerPin(ref=os.fspath(ref), source="prepare")
    return image(pin, cache=cache, auth=auth, timeout=timeout)


def _make_instance_probe(port_forwards: Mapping[str, PortForward]) -> Callable[[int], bool]:
    frozen = dict(port_forwards)

    def instance_free(instance: int) -> bool:
        try:
            return all(port_free(fwd.host, _check_instance_port(fwd.host_port, instance)) for fwd in frozen.values())
        except ValueError:
            return False

    return instance_free


class _InstanceFreeDescriptor:
    """Bind ``instance_free`` on both the class (default forwards) and instances (configured forwards)."""

    def __get__(self, obj: QemuArm64Peer | None, owner: type[QemuArm64Peer] | None = None) -> Callable[[int], bool]:
        return _make_instance_probe(parse_forwards(None) if obj is None else obj._forwards)


class QemuArm64Peer(ProcessPeer):
    """Generic ARM64 QEMU companion peer on the :class:`~nexus_uav.sdk.ProcessPeer` contract.

    Boots ``qemu-system-aarch64`` from either a local Yocto deploy directory or a remote content-addressed
    ``<URL>@<sha256>`` ``.tar`` archive, wires its PCI serial UART to the flight controller peer, forwards
    configured host TCP ports offset by the run's instance, and waits for the guest SSH daemon before the run steps.

    Args:
        image: Local Yocto deploy directory holding ``Image`` and ``.ext4``, or a remote ``<URL>@<sha256>``
            archive reference. Optional when a pin comes from ``--peer``, a preset, a catalog ``pins:`` entry,
            or ``NEXUS_QEMU_ARM64_REF``.
        pin: Resolved :class:`~nexus_uav.sdk.PeerPin` overriding ``image`` when supplied by the builder.
        instance: Run instance index offsetting every forwarded host TCP port.
        log_dir: Run output directory holding ``qemu_arm64/console.log``.
        serial: Wired serial endpoint mapping; reads ``serial["autopilot"]`` when wired.
        autopilot: Target flight controller peer name wired to the guest's PCI serial UART (defaults to
            ``"px4_sitl"``; pass ``None`` to boot without a serial link).
        label: Optional label identifying this peer on sibling peers' serial slot maps.
        forwards: Optional mapping of link name to :class:`PortForward`, ``(host_port, guest_port[, host])`` tuple,
            ``{"host_port": ..., "guest_port": ..., "host": ...}`` dict, or port int.
        ssh_port: Base host TCP port for loopback SSH forwarding and readiness probing (default :data:`SSH_PORT`,
            ``2222``). Pass ``None`` to omit the default SSH forward and readiness probe when ``"ssh"`` isn't
            configured in ``forwards``.
        boot_timeout: Timeout in seconds :meth:`start` waits for the guest SSH daemon (default :data:`BOOT_TIMEOUT`).
        cache: Optional cache directory override for downloaded remote archives.
        auth: Optional scheme-keyed credential provider forwarded to :func:`~nexus_uav.sdk.fetch_artifact`.
    """

    name = NAME
    check_pin = staticmethod(check_pin)
    clock = "free"
    static_ports = True
    start_timeout = BOOT_TIMEOUT
    ready_poll_interval = 2.0
    stop_grace = 20.0
    allowed_attrs: ClassVar[frozenset[str]] = frozenset(
        {"autopilot", "label", "forwards", "ssh_port", "boot_timeout", "instance"}
    )
    preset_forbidden_kwargs: ClassVar[frozenset[str]] = frozenset({"serial", "auth", "image", "cache"})
    instance_free = _InstanceFreeDescriptor()

    @classmethod
    def check_launch_trust(cls, pin: PeerPin | None, attrs: Mapping[str, Any] | None = None) -> None:
        """Refuse untrusted project pins and untrusted project presets binding non-loopback host forwards."""
        super().check_launch_trust(pin, attrs)
        if not attrs or attrs.get("_preset_origin_kind") != "project" or pins.project_pins_trusted():
            return
        raw_forwards = attrs.get("forwards")
        if raw_forwards is None:
            return
        try:
            resolved = parse_forwards(raw_forwards, ssh_port=attrs.get("ssh_port", SSH_PORT))
        except (TypeError, ValueError):
            return
        non_loopback = sorted(
            f"{name} ({fwd.host}:{fwd.host_port})"
            for name, fwd in resolved.items()
            if not ipaddress.IPv4Address(fwd.host).is_loopback
        )
        if non_loopback:
            exposed = ", ".join(non_loopback)
            raise RunError(
                f"refusing to expose non-loopback {NAME} forward(s) {exposed} from an untrusted project preset: "
                f"set {pins.TRUST_PROJECT_PINS_ENV}=1 explicitly for trusted projects"
            )

    @classmethod
    def instance_free_for(cls, attrs: Mapping[str, Any]) -> Callable[[int], bool]:
        """Return an instance-availability predicate probing the configured port forwards in ``attrs``."""
        cfg = dict(attrs or {})
        resolved = parse_forwards(cfg.get("forwards"), ssh_port=cfg.get("ssh_port", SSH_PORT))
        return _make_instance_probe(resolved)

    @classmethod
    def default_serial_links(cls, attrs: Mapping[str, Any] | None = None) -> dict[str, str]:
        """Return requested serial links for a preset or command-line ``qemu_arm64`` peer."""
        target = _check_optional_str(dict(attrs or {}).get("autopilot", "px4_sitl"), label="autopilot")
        return {LINE: target} if target else {}

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> QemuArm64Peer:
        """Construct the peer from its :class:`~nexus_uav.BuildContext` and run attributes."""
        check_peer_attrs(cls, attrs)
        merged: dict[str, Any] = {
            **attrs,
            "pin": ctx.pin,
            "instance": ctx.run_instance,
            "log_dir": ctx.run_dir,
            "serial": dict(ctx.serial),
        }
        return cls(**merged)

    def peer_serial_links(self) -> dict[str, str]:
        """Return the flight-controller serial link requested by this peer."""
        return {LINE: self.autopilot} if self.autopilot else {}

    def bind_run(self, ctx: Any) -> None:
        """Bind a Python-constructed :class:`QemuArm64Peer` atomically to the run's pin, instance, log dir, and serial link."""
        if self.alive() or self._starting:
            raise RuntimeError(f"cannot rebind a running {type(self).__name__}")
        bound = check_instance(ctx.run_instance, owner=NAME)
        if bound is None:
            raise ValueError(f"{NAME} instance must be an integer in 0..{COUNT - 1}, got None")
        for link_name, fwd in self._forwards.items():
            _check_instance_port(fwd.host_port, bound, label=f"forward {link_name!r} host_port")
        if self._init_pin is not None:
            raw_pin = ctx.pin if ctx.pin is not None else self._init_pin
        elif self._init_image is not None:
            raw_pin = None
        else:
            raw_pin = ctx.pin
        if raw_pin is not None and not isinstance(raw_pin, PeerPin):
            raise TypeError(f"pin must be a PeerPin or None, got {type(raw_pin).__name__}")
        resolved_pin: PeerPin | None
        if raw_pin is not None:
            resolved_pin = check_pin(raw_pin)
        elif self._init_image is not None:
            resolved_pin = check_pin(PeerPin(ref=self._init_image, source="image"))
        else:
            resolved_pin = None
        log_dir = self._init_log_dir if self._init_log_dir is not None else ctx.run_dir
        ends = dict(ctx.serial) if ctx.serial else (dict(self._init_serial) if self._init_serial is not None else {})
        checked_serial = _check_serial_end(ends.get(LINE)) if LINE in ends else None
        if log_dir is not None:
            if resolved_pin is None:
                raise ValueError(
                    f"no image or pin configured for {NAME}: pass image=..., --peer {NAME}=<dir-or-url@sha256>, "
                    f"`pins.{NAME}` in nexus.catalog.yaml, or {pins.variable(NAME)}"
                )
            if self.autopilot is not None and LINE not in ends:
                raise ValueError(
                    f"{NAME} peer has no wired serial line {LINE!r}; attach a target flight controller peer such as "
                    f"{self.autopilot!r} or pass autopilot=None"
                )
        self.instance = bound
        self.pin = resolved_pin
        self.serial_end = checked_serial
        if log_dir is not None:
            self._set_log_dir(log_dir)
        else:
            self.dir = None
            self.log_path = None

    def __init__(
        self,
        image: str | os.PathLike[str] | None = None,
        *,
        pin: PeerPin | None = None,
        instance: int | None = None,
        log_dir: str | os.PathLike[str] | None = None,
        serial: Mapping[str, str] | None = None,
        autopilot: str | None = "px4_sitl",
        label: str | None = None,
        forwards: Mapping[str, Any] | None = None,
        ssh_port: int | None = SSH_PORT,
        boot_timeout: float = BOOT_TIMEOUT,
        cache: str | os.PathLike[str] | None = None,
        auth: AuthConfig = None,
    ) -> None:
        explicit_instance = check_instance(instance, owner=NAME)
        resolved_instance = 0 if explicit_instance is None else explicit_instance
        raw_image = _check_optional_pathlike(image, label="image")
        cache_raw = _check_optional_pathlike(cache, label="cache")
        if cache_raw is not None and not cache_raw.strip():
            raise ValueError(f"cache must be a non-empty single-line path or None, got {cache!r}")
        cache_override = Path(cache_raw) if cache_raw is not None else None
        self.autopilot: str | None = _check_optional_str(autopilot, label="autopilot")
        self.label: str | None = _check_optional_label(label)
        self._forwards: dict[str, PortForward] = parse_forwards(forwards, ssh_port=ssh_port)
        validated_timeout = _check_boot_timeout(boot_timeout)
        # Check instance + forwarded port bounds upfront.
        for link_name, fwd in self._forwards.items():
            _check_instance_port(fwd.host_port, resolved_instance, label=f"forward {link_name!r} host_port")

        if pin is not None and not isinstance(pin, PeerPin):
            raise TypeError(f"pin must be a PeerPin or None, got {type(pin).__name__}")
        resolved_pin: PeerPin | None
        if pin is not None:
            resolved_pin = check_pin(pin)
        elif raw_image is not None:
            resolved_pin = check_pin(PeerPin(ref=raw_image, source="image"))
        else:
            resolved_pin = None

        ends = dict(serial or ())
        checked_serial = _check_serial_end(ends.get(LINE)) if LINE in ends else None

        super().__init__(instance=explicit_instance, log_dir=log_dir, pin=resolved_pin)
        self._init_image: str | None = raw_image
        self._init_pin: PeerPin | None = pin
        self._init_log_dir: str | os.PathLike[str] | None = log_dir
        self._init_serial: dict[str, str] | None = dict(serial) if serial is not None else None
        self._init_forwards: dict[str, Any] | None = dict(forwards) if forwards is not None else None
        self._init_ssh_port: int | None = ssh_port
        self._init_boot_timeout: float = validated_timeout
        self._init_cache: Path | None = cache_override
        self._init_auth: AuthConfig = auth
        self._cache_override: Path | None = cache_override
        self._auth: AuthConfig = auth
        self.start_timeout = validated_timeout
        self._emulator = EMULATOR

        if log_dir is None:
            self.serial_end: str | None = checked_serial
            return

        if self.pin is None:
            raise ValueError(
                f"no image or pin configured for {NAME}: pass image=..., --peer {NAME}=<dir-or-url@sha256>, "
                f"`pins.{NAME}` in nexus.catalog.yaml, or {pins.variable(NAME)}"
            )
        if self.autopilot is not None and LINE not in ends:
            raise ValueError(
                f"{NAME} peer has no wired serial line {LINE!r}; attach a target flight controller peer such as "
                f"{self.autopilot!r} or pass autopilot=None"
            )
        self.serial_end = checked_serial

    @property
    def image(self) -> str | None:
        """Resolved guest image directory or archive reference, or ``None`` when unpinned."""
        if self.pin is not None:
            return self.pin.ref
        return self._init_image

    @property
    def port_forwards(self) -> dict[str, PortForward]:
        """Configured host-to-guest TCP port forwards keyed by link name."""
        return dict(self._forwards)

    @property
    def forwards(self) -> dict[str, dict[str, Any]]:
        """Plain JSON-serializable summary of configured host-to-guest TCP port forwards."""
        return {
            name: {
                "host_port": fwd.host_port,
                "guest_port": fwd.guest_port,
                "host": fwd.host,
                "faultable": fwd.faultable,
            }
            for name, fwd in self._forwards.items()
        }

    @property
    def ssh_port(self) -> int | None:
        """Configured base host TCP port for SSH forwarding, or ``None`` when omitted."""
        ssh = self._forwards.get("ssh")
        return ssh.host_port if ssh is not None else None

    @property
    def boot_timeout(self) -> float:
        """Configured guest SSH readiness boot timeout in seconds."""
        return self.start_timeout

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive ARM64 QEMU peer settings for ``TestedConfig`` receipts, omitting ``auth``."""
        out: dict[str, Any] = {
            "forwards": self.forwards,
            "boot_timeout": self.boot_timeout,
        }
        if self.image is not None:
            out["image"] = sanitize_pin_ref(self.image)
        if self.autopilot is not None:
            out["autopilot"] = self.autopilot
        if self.label is not None:
            out["label"] = self.label
        if self.ssh_port is not None:
            out["ssh_port"] = self.ssh_port
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        return out

    def ports(self) -> dict[str, dict[str, Any]]:
        """Return every forwarded TCP link at this run's instance ports."""
        return forwards(self.instance, self._forwards)

    def artifacts(self) -> dict[str, str]:
        """Expose the guest console log path as ``qemu_arm64_console``."""
        if self.log_path is None:
            return {}
        return {f"{NAME}_console": str(self.log_path)}

    def _check_ports_free(self) -> None:
        for link_name, fwd in self._forwards.items():
            host_port = _check_instance_port(fwd.host_port, self.instance, label=f"forward {link_name!r} host_port")
            if not port_free(fwd.host, host_port):
                raise RunError(
                    f"{NAME} forward {link_name!r} port {fwd.host}:{host_port} is already in use; "
                    "free the port or choose another instance"
                )

    def command(self) -> list[str]:
        """Resolve the configured guest image and build the ``qemu-system-aarch64`` argument vector."""
        self.check_launch_trust(self.pin)
        if self.pin is None:
            raise ValueError(
                f"no image or pin configured for {NAME}: pass image=..., --peer {NAME}=<dir-or-url@sha256>, "
                f"`pins.{NAME}` in nexus.catalog.yaml, or {pins.variable(NAME)}"
            )
        kernel, rootfs, conf = image(self.pin, cache=self._cache_override, auth=self._auth)
        logger.info(f"booting {NAME} guest from {kernel.parent} (instance {self.instance}) -> {self.log_path}")
        argv = command(kernel, rootfs, knobs(conf), self.serial_end, self.instance, port_forwards=self._forwards)
        if self._starting:
            self._check_ports_free()
        self._emulator = argv[0]
        return argv

    def ready(self) -> bool:
        """Return whether the guest SSH daemon answers on the forwarded SSH port (or ``True`` when config omits SSH)."""
        proc = self._proc
        if proc is not None and proc.poll() is not None:
            return False
        ssh = self._forwards.get("ssh")
        if ssh is None:
            return True
        ssh_port = ssh.host_port + self.instance
        if proc is not None and _pid_owns_tcp_listener(proc.pid, ssh.host, ssh_port) is False:
            return False
        if not _sshd_answers(ssh_port, host=ssh.host):
            return False
        return proc is None or proc.poll() is None

    def start(self) -> None:
        """Resolve the image, boot the ARM64 guest, and wait until its SSH daemon answers.

        Raises:
            RunError: A project-selected pin isn't explicitly trusted, a configured host forward port is already in
                use, ``qemu-system-aarch64`` isn't installed, exits during boot, or doesn't answer on the forwarded
                SSH port within :attr:`start_timeout`; the message names ``console.log``.
            RuntimeError: Fetching, hash verification, extraction, or ``zstd`` decompression failed.
        """
        self.check_launch_trust(self.pin)
        self._check_ports_free()
        try:
            super().start()
        except FileNotFoundError as exc:
            if exc.filename == self._emulator:
                raise RunError(
                    f"{self._emulator} is not installed; on Debian or Ubuntu, apt install qemu-system-arm"
                ) from exc
            raise
        if (ssh := self._forwards.get("ssh")) is not None:
            logger.info(f"{NAME} guest is up: sshd answers on {ssh.host}:{ssh.host_port + self.instance}")


__all__ = [
    "BOOT_TIMEOUT",
    "DEFAULT_MEM",
    "DEFAULT_SMP",
    "EMULATOR",
    "FETCH_TIMEOUT",
    "LINE",
    "NAME",
    "RESERVED_PORT_NAMES",
    "SSH_PORT",
    "PortForward",
    "QemuArm64Peer",
    "cache_dir",
    "check_pin",
    "command",
    "forwards",
    "image",
    "knobs",
    "parse_forwards",
    "prepare",
]
