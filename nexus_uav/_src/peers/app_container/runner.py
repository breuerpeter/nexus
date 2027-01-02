"""Generic app container peer: runs an image or local ``Dockerfile`` directory beside sibling peers."""

from __future__ import annotations

import ipaddress
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

from nexus_uav._src.assets.resolver import default_cache
from nexus_uav._src.core.errors import RunError
from nexus_uav._src.peers import check_peer_attrs
from nexus_uav._src.peers.containers import ContainerPeer, ensure_image, pull_image
from nexus_uav._src.peers.instance import check_instance
from nexus_uav._src.peers.pins import TRUST_PROJECT_PINS_ENV, PeerPin, project_pins_trusted
from nexus_uav._src.usd.snapshot import layer_real_path

NAME, IMAGE, OUT_MOUNT, SUPPORTED_NETWORKS = "app_container", "nexus-app-container", "/nexus/out", ("host",)

_DOMAIN = (
    r"(?:localhost(?::[0-9]+)?|"
    r"\[[0-9a-fA-F:]+\](?::[0-9]+)?|"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)+(?::[0-9]+)?|"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?:[0-9]+)"
)
_SEG = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
_TAG = r":[A-Za-z0-9_][A-Za-z0-9._-]{0,127}"
_DIGEST = r"@sha(?:256:[0-9a-f]{64}|512:[0-9a-f]{128})"
_IMAGE_REF = re.compile(rf"(?:(?P<domain>{_DOMAIN})/)?{_SEG}(?:/{_SEG})*(?:{_TAG}(?:{_DIGEST})?|{_DIGEST})")
_PLATFORM = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?")
_ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENV_PORT_NORM = re.compile(r"[^A-Za-z0-9]+")


def _check_mount_run_dir(value: Any) -> bool:
    """Check that ``mount_run_dir`` is an explicit boolean rather than a truthy string or integer."""
    if not isinstance(value, bool):
        raise ValueError(f"mount_run_dir must be a bool, got {value!r}")
    return value


def _check_dir(raw: str, path: Path, source: str) -> Path:
    resolved = path.resolve()
    detail = f" (resolved to {resolved})" if str(resolved) != raw else ""
    if not resolved.is_dir():
        raise ValueError(f"{source}: app container directory {raw!r}{detail} does not exist")
    if not (resolved / "Dockerfile").is_file():
        raise ValueError(f"{source}: app container directory {raw!r}{detail} contains no Dockerfile")
    return resolved


def _expand_path(raw: str, source: str) -> Path:
    try:
        return Path(raw).expanduser()
    except RuntimeError as exc:
        raise ValueError(f"{source}: cannot expand path {raw!r}: {exc}") from exc


def _in_cache(path: Path, ctx: Any) -> bool:
    roots = [default_cache()]
    if (cache_dir := getattr(ctx, "cache_dir", None)) is not None:
        roots.append(Path(cache_dir))
    resolved = path.resolve()
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def _layer_dir(raw_path: str | os.PathLike[str] | None, ctx: Any) -> Path | None:
    if not raw_path:
        return None
    text = os.fspath(raw_path)
    p = Path(text)
    if not p.exists() and "[" in text and text.endswith("]"):
        p = Path(text.partition("[")[0])
    target = p.resolve().parent if p.is_file() else (p.resolve() if p.is_dir() else None)
    return None if target is None or _in_cache(target, ctx) else target


def _authoring_dir(ctx: Any) -> Path | None:
    """Return the local directory outside the asset cache for *ctx*'s vehicle or layer file, or ``None``."""
    stage, prim_path = getattr(ctx, "stage", None), getattr(ctx, "prim_path", None)
    if stage is not None and prim_path:
        prim = stage.GetPrimAtPath(prim_path)
        attr = prim.GetAttribute("nexus:image") if prim and prim.IsValid() else None
        if attr and attr.IsValid():
            for spec in attr.GetPropertyStack():
                if spec.HasDefaultValue():
                    return _layer_dir(layer_real_path(spec.layer), ctx)
    root = _layer_dir(layer_real_path(stage.GetRootLayer()), ctx) if stage is not None else None
    return root or _layer_dir(getattr(ctx, "vehicle_file", None), ctx)


def _parse_image_ref(raw: str, *, source: str, base_dir: Path | None = None) -> str | Path:
    """Check an Open Container Initiative (OCI) image reference or local ``Dockerfile`` directory."""
    if not isinstance(raw, str) or not raw.strip() or any(c in raw for c in ("\x00", "\n", "\r")):
        raise ValueError(f"{source}: app container image reference must be a non-empty single-line string")
    if raw.startswith(("/", "./", "../", "~")) or raw in (".", ".."):
        path = _expand_path(raw, source)
        return _check_dir(raw, base_dir / path if base_dir is not None and not path.is_absolute() else path, source)
    if match := _IMAGE_REF.fullmatch(raw):
        if domain := match.group("domain"):
            if domain.startswith("["):
                end = domain.index("]")
                host = domain[1:end]
                try:
                    ipaddress.IPv6Address(host)
                except ValueError as exc:
                    raise ValueError(f"{source}: invalid IPv6 registry host {host!r} in {raw!r}") from exc
                port_str = domain[end + 2 :] if end + 1 < len(domain) else ""
            else:
                _, _, port_str = domain.partition(":")
            if port_str and (port_str.startswith("0") or len(port_str) > 5 or not (1 <= int(port_str) <= 65535)):
                raise ValueError(f"{source}: invalid registry port {port_str!r} in {raw!r}; expected 1..65535")
        return raw
    cand = _expand_path(raw, source)
    cand = base_dir / cand if base_dir is not None and not cand.is_absolute() else cand
    if cand.is_dir():
        return _check_dir(raw, cand, source)
    raise ValueError(
        f"{source}: invalid app container image reference {raw!r}; "
        "expected repo:tag, repo@sha256:<digest>, or an existing Dockerfile directory"
    )


def check_pin(pin: PeerPin) -> PeerPin:
    """Check ``pin`` as an OCI image reference or local ``Dockerfile`` directory."""
    _parse_image_ref(pin.ref, source=pin.source)
    return pin


def prepare(ref: PeerPin | str, *, platform: str | None = None) -> str:
    """Build or pull an explicitly supplied app image outside a run's budget and return its tag or reference."""
    checked_platform = _check_platform(platform or "")
    resolved = (
        _parse_image_ref(ref.ref, source=ref.source)
        if isinstance(ref, PeerPin)
        else _parse_image_ref(ref, source="prepare")
    )
    if isinstance(resolved, Path):
        return ensure_image(resolved, IMAGE, platform=checked_platform or None)
    return pull_image(resolved, platform=checked_platform or None)


def _check_network(network: str) -> str:
    if not isinstance(network, str) or network not in SUPPORTED_NETWORKS:
        raise ValueError(f"AppContainerPeer network {network!r} is unsupported; expected {SUPPORTED_NETWORKS}")
    return network


def _check_platform(platform: str) -> str:
    if not isinstance(platform, str) or (platform and not _PLATFORM.fullmatch(platform)):
        raise ValueError(f"AppContainerPeer platform {platform!r} is invalid; expected os/arch")
    return platform


def _check_command(command: Sequence[str] | None) -> tuple[str, ...]:
    if not command:
        return ()
    if isinstance(command, str):
        raise ValueError("AppContainerPeer command must be a sequence of strings")
    args = tuple(command)
    if any(not isinstance(arg, str) or "\x00" in arg for arg in args):
        raise ValueError("AppContainerPeer command entries must be strings without NUL bytes")
    return args


def _parse_env(entries: Sequence[str] | None) -> dict[str, str]:
    if not entries:
        return {}
    if isinstance(entries, (str, bytes, bytearray, Mapping)) or not isinstance(entries, Sequence):
        raise ValueError("AppContainerPeer env must be a sequence of KEY=VALUE strings")
    parsed: dict[str, str] = {}
    for idx, entry in enumerate(entries):
        if not isinstance(entry, str):
            raise ValueError(f"AppContainerPeer env entry #{idx} ({type(entry).__name__}) must be a KEY=VALUE string")
        key, sep, value = entry.partition("=")
        if not sep:
            raise ValueError(f"AppContainerPeer env entry #{idx} must be KEY=VALUE")
        if not _ENV_KEY.fullmatch(key):
            raise ValueError(f"AppContainerPeer env entry #{idx} has invalid POSIX key {key!r}; expected KEY=VALUE")
        if "\x00" in value:
            raise ValueError(f"AppContainerPeer env entry {key!r} must not contain NUL bytes")
        parsed[key] = value
    return parsed


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    return [_thaw(v) for v in value] if isinstance(value, tuple) else value


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    return tuple(_freeze(v) for v in value) if isinstance(value, (list, tuple)) else value


def _connect_host(raw_host: Any) -> str:
    """Normalize empty or wildcard bind hosts (``0.0.0.0``, ``*``, ``::``) to loopback connect hosts."""
    host = raw_host.strip() if isinstance(raw_host, str) else ""
    if not host or host in ("0.0.0.0", "*"):
        return "127.0.0.1"
    if host == "::":
        return "::1"
    try:
        addr = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return host
    return ("::1" if addr.version == 6 else "127.0.0.1") if addr.is_unspecified else host


def _port_env_vars(ports: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Derive ``NEXUS_PORT_<name>`` and ``NEXUS_HOST_<name>`` entries, rejecting ambiguous normalized keys."""
    env: dict[str, str] = {}
    owners: dict[str, str] = {}
    for key, entry in sorted(ports.items()):
        if not isinstance(entry, Mapping):
            continue
        port = entry.get("port")
        if not (isinstance(port, int) and not isinstance(port, bool)):
            continue
        env_key = _ENV_PORT_NORM.sub("_", key).upper()
        if not env_key:
            continue
        if env_key in owners:
            raise ValueError(
                f"ambiguous sibling port keys {owners[env_key]!r} and {key!r} both normalize to NEXUS_PORT_{env_key}"
            )
        owners[env_key] = key
        env[f"NEXUS_PORT_{env_key}"] = str(port)
        env[f"NEXUS_HOST_{env_key}"] = _connect_host(entry.get("host"))
    return env


class AppContainerPeer(ContainerPeer):
    """Generic container peer running a user app beside sibling simulation peers.

    Receives live post-proxy sibling ports via :meth:`set_peer_ports` before :meth:`start`, injects
    ``NEXUS_INSTANCE``, ``NEXUS_PORTS_JSON``, ``NEXUS_PORT_<name>``, ``NEXUS_HOST_<name>``, and optional
    ``NEXUS_OUT_DIR``, and applies configured ``env`` overrides (from ``--preset``, ``--peer``, or
    ``Sim(peers=[AppContainerPeer(...)])``) last. Wildcard bind hosts (``0.0.0.0``, ``*``, ``::``) normalize
    to loopback connect hosts (``127.0.0.1`` or ``::1``) in ``NEXUS_HOST_<name>`` while ``NEXUS_PORTS_JSON``
    preserves the raw endpoint entries. Relative ``Dockerfile`` paths supplied through ``--preset``,
    ``--peer``, launch pins, or direct ``Sim(peers=[AppContainerPeer(...)])`` construction anchor to the
    current working directory (or an explicit ``image_base_dir``).

    Args:
        image: OCI image reference (explicit registry ports in ``1..65535``) or local ``Dockerfile`` directory.
        command: Optional command arguments overriding the image default command.
        platform: Optional container platform such as ``linux/arm64`` or ``linux/amd64``.
        env: Optional ``name=value`` environment overrides applied after injected ``NEXUS_*`` variables.
        network: Container networking mode; only ``"host"`` works today.
        mount_run_dir: Mount ``<run_dir>/app_container/out`` at ``/nexus/out`` and export ``NEXUS_OUT_DIR``.
        pin: Optional resolved peer pin overriding ``image`` (relative pin paths resolve from the current directory).
        image_base_dir: Optional directory anchoring relative ``image`` paths.
        instance: Run instance index claimed for this run.
        log_dir: Run output directory holding ``app_container/console.log`` and optional ``out/``.
        **run: Extra run context values ignored by this peer.
    """

    name, clock, static_ports, stop_grace, unique_per_run = NAME, "free", True, 5.0, True
    check_pin = staticmethod(check_pin)
    allowed_attrs: ClassVar[frozenset[str]] = frozenset(
        {"image", "command", "platform", "env", "network", "mount_run_dir"}
    )

    @classmethod
    def from_usd(cls, ctx: Any, attrs: Mapping[str, Any]) -> AppContainerPeer:
        """Construct the peer from ``ctx`` and run attributes, anchoring relative paths consistently."""
        check_peer_attrs(cls, attrs)
        base_dir = Path.cwd() if "image" in getattr(ctx, "preset_kwargs", ()) else _authoring_dir(ctx)
        return super().from_usd(ctx, {**attrs, "image_base_dir": base_dir})

    def bind_run(self, ctx: Any) -> AppContainerPeer:
        """Bind a Python-constructed :class:`AppContainerPeer` to the run's pin, instance, and log directory."""
        init_pin = self._init_pin
        explicit_instance = self._explicit_instance
        if init_pin is not None:
            pin = ctx.pin if ctx.pin is not None else init_pin
        elif self._raw_image:
            pin = None
        else:
            pin = ctx.pin
        self.__init__(
            image=self._raw_image,
            command=self.command,
            platform=self.platform,
            env=self._raw_env,
            network=self.network,
            mount_run_dir=self.mount_run_dir,
            pin=pin,
            image_base_dir=self._raw_image_base_dir,
            instance=int(ctx.run_instance),
            log_dir=ctx.run_dir,
        )
        self._init_pin = init_pin
        self._explicit_instance = explicit_instance
        return self

    def __init__(
        self,
        *,
        image: str = "",
        command: Sequence[str] = (),
        platform: str = "",
        env: Sequence[str] = (),
        network: str = "host",
        mount_run_dir: bool = True,
        pin: PeerPin | None = None,
        image_base_dir: str | os.PathLike[str] | None = None,
        instance: int | None = None,
        log_dir: str | os.PathLike[str] | None = None,
        **run: Any,
    ) -> None:
        del run
        explicit_instance = check_instance(instance, owner="app_container")
        resolved_instance = 0 if explicit_instance is None else explicit_instance
        self._explicit_instance = explicit_instance
        self._init_pin = pin
        self._raw_image = image
        self._raw_env = tuple(env)
        self._raw_image_base_dir = image_base_dir
        self.network, self.platform = _check_network(network), _check_platform(platform)
        self.command, self.env = _check_command(command), _parse_env(env)
        self.mount_run_dir, self.pin = _check_mount_run_dir(mount_run_dir), pin
        if pin is not None and pin.from_project and not project_pins_trusted() and (self.env or self._raw_image):
            raise RunError(
                f"refusing untrusted project pin {pin.ref!r} from {pin.source} for app_container "
                f"configured with env credentials or an explicit image; set {TRUST_PROJECT_PINS_ENV}=1 "
                "or pass an explicit pin override to allow it"
            )
        self._peer_ports: Mapping[str, Mapping[str, Any]] = MappingProxyType({})
        anchor = Path(image_base_dir) if image_base_dir is not None else None
        if log_dir is None and pin is None and not image:
            self._image_dir = None
            self._image_ref = ""
            self.instance = resolved_instance
            self.dir = None  # type: ignore[assignment]
            self.log_path = None  # type: ignore[assignment]
            self.out_dir = None  # type: ignore[assignment]
            self._container = None
            self._log_file = None
            return
        resolved = (
            _parse_image_ref(pin.ref, source=pin.source)
            if pin is not None
            else _parse_image_ref(image, source="app_container image", base_dir=anchor)
        )
        self._image_dir = resolved if isinstance(resolved, Path) else None
        self._image_ref = str(resolved)
        if log_dir is not None:
            super().__init__(instance=resolved_instance, log_dir=Path(log_dir).resolve())
            self._explicit_instance = explicit_instance
            assert self.dir is not None
            self.out_dir: Path | None = (self.dir / "out").resolve()
        else:
            self.instance = resolved_instance
            self.dir = None  # type: ignore[assignment]
            self.log_path = None  # type: ignore[assignment]
            self.out_dir = None
            self._container = None
            self._log_file = None

    @property
    def image(self) -> str:
        """Resolved container image reference or Dockerfile directory."""
        return self._image_ref or self._raw_image

    def receipt_config(self) -> dict[str, Any]:
        """Return non-sensitive container settings for ``TestedConfig`` receipts, omitting ``env``."""
        out: dict[str, Any] = {
            "image": self.image,
            "command": list(self.command),
            "platform": self.platform,
            "network": self.network,
            "mount_run_dir": self.mount_run_dir,
        }
        if self._explicit_instance is not None:
            out["instance"] = self._explicit_instance
        return out

    @property
    def peer_ports(self) -> Mapping[str, Mapping[str, Any]]:
        """Frozen snapshot of sibling ports delivered by :meth:`set_peer_ports`."""
        return self._peer_ports

    def set_peer_ports(self, ports: Mapping[str, Mapping[str, Any]]) -> None:
        """Record sibling ports collected before :meth:`start`, rejecting ambiguous normalized keys."""
        frozen = _freeze(ports)
        _port_env_vars(frozen)
        self._peer_ports = frozen

    def ports(self) -> dict[str, dict[str, Any]]:
        """Return no static framework ports of its own."""
        return {}

    def artifacts(self) -> dict[str, str]:
        """Return the console log path and, when mounted, the container output directory."""
        out = {"app_container_log": str(self.log_path)}
        if self.mount_run_dir:
            out["app_container_out"] = str(self.out_dir)
        return out

    def start(self) -> None:
        """Create the output mount directory when enabled and start the container."""
        if self.mount_run_dir:
            if self.out_dir is None:
                raise RuntimeError("AppContainerPeer has no run directory; bind_run() was not called")
            self.out_dir.mkdir(parents=True, exist_ok=True)
        super().start()

    def run_options(self) -> dict[str, Any]:
        """Build host-networked Docker container options, mounts, and sibling-port environment."""
        image = (
            ensure_image(self._image_dir, IMAGE, platform=self.platform or None)
            if self._image_dir is not None
            else self._image_ref
        )
        ports_plain = {k: _thaw(v) for k, v in sorted(self._peer_ports.items())}
        environment: dict[str, str] = {"NEXUS_INSTANCE": str(self.instance)}
        if self.mount_run_dir:
            environment["NEXUS_OUT_DIR"] = OUT_MOUNT
        environment["NEXUS_PORTS_JSON"] = json.dumps(ports_plain, sort_keys=True)
        environment.update(_port_env_vars(ports_plain))
        environment.update(self.env)

        options: dict[str, Any] = {"image": image, "network_mode": self.network, "environment": environment}
        if self.command:
            options["command"] = list(self.command)
        if self.platform:
            options["platform"] = self.platform
        if self.mount_run_dir:
            options["volumes"] = {str(self.out_dir): {"bind": OUT_MOUNT, "mode": "rw"}}
        return options


__all__ = ["IMAGE", "NAME", "OUT_MOUNT", "SUPPORTED_NETWORKS", "AppContainerPeer", "check_pin", "prepare"]
