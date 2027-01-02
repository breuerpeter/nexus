"""The one place this repo runs a container it owns, through the docker daemon's Python SDK.

A peer the flight starts and stops as part of its own lifecycle runs from here, so the ordering a
runbook used to write as a warning becomes code: PX4 Software In The Loop (SITL) from
:mod:`nexus_uav._src.peers.px4_sitl.runner`, and the Micro XRCE-DDS agent from
:mod:`nexus_uav._src.peers.xrce_agent.runner`.

The px4-sitl image, PX4's build toolchain, builds on the machine that runs it, from a folder that
ships in the wheel as package data. Its tag hashes that folder, so a change to the image always
rebuilds it and a host code change never does. No registry and no login sit between a pip install
and a first PX4 run.
"""

from __future__ import annotations

import errno
import hashlib
import os
import posixpath
import re
import struct
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nexus_uav._src.core import logger
from nexus_uav._src.core.errors import MissingExtraError
from nexus_uav._src.peers import LABEL, Peer
from nexus_uav._src.peers.instance import check_instance

if TYPE_CHECKING:
    from docker.models.containers import Container


_client = None


def client():
    """The docker daemon client for this process, created once and then reused.

    Returns:
        docker.DockerClient: A client connected to the daemon, from ``docker.from_env()``.

    Raises:
        RuntimeError: The daemon is unreachable; the message names its address and the fix.
    """
    global _client
    if _client is not None:
        return _client
    try:
        import docker
        from docker.errors import DockerException
    except ImportError as exc:
        raise MissingExtraError("container peers need the Docker client; install nexus-uav[px4]") from exc

    try:
        _client = docker.from_env()
        _client.ping()
    except DockerException as exc:
        # The address as a URL, never a bare path: a missing daemon has no socket file to name.
        host = os.environ.get("DOCKER_HOST") or "unix:///var/run/docker.sock"
        raise RuntimeError(
            f"cannot reach the Docker daemon at {host}: start it, or point DOCKER_HOST at one that runs"
        ) from exc
    return _client


def _pump_logs(container: Container, log_path: str) -> None:
    """Stream the container's console into ``log_path`` on a daemon thread, so the peer's output is a
    file the caller can scan after the run; the PX4 warnings gate reads it.
    """

    def run() -> None:
        try:
            with open(log_path, "wb") as sink:
                for chunk in container.logs(stream=True, follow=True):
                    sink.write(chunk)
                    sink.flush()
        except Exception:
            pass  # output-only: a container that dies mid-stream must not raise on a daemon thread

    threading.Thread(target=run, daemon=True).start()


def _logging_driver(container: Any) -> str | None:
    """Return the container's configured Docker logging driver type when available."""
    attrs = getattr(container, "attrs", None)
    if not isinstance(attrs, Mapping):
        return None
    host_config = attrs.get("HostConfig")
    if not isinstance(host_config, Mapping):
        return None
    log_config = host_config.get("LogConfig")
    if not isinstance(log_config, Mapping):
        return None
    driver = log_config.get("Type")
    return driver if isinstance(driver, str) else None


def _read_foreground_logs(container: Any, *, stdout: bool, stderr: bool) -> bytes | None:
    """Read logs from a foreground container, returning ``None`` when the logging driver can't read logs."""
    from docker.errors import APIError

    if _logging_driver(container) == "none":
        return None
    try:
        return container.logs(stdout=stdout, stderr=stderr)
    except APIError as exc:
        if exc.status_code == 501:
            return None
        raise


def _remove_foreground_container(container: Any, *, suppress_errors: bool) -> None:
    """Remove a foreground container created by :func:`run_container`, ignoring already-removed states."""
    from docker.errors import APIError, NotFound

    try:
        container.remove(force=True)
    except NotFound:
        pass
    except APIError as exc:
        if exc.status_code == 409:
            return
        if suppress_errors:
            logger.warning(f"failed to remove foreground container after error: {exc}")
            return
        raise
    except Exception as exc:
        if suppress_errors:
            logger.warning(f"failed to remove foreground container after error: {exc}")
            return
        raise


def _run_foreground(
    c: Any,
    *,
    image: str,
    command: list[str] | None,
    name: str | None,
    kwargs: dict[str, Any],
) -> bytes:
    """Run one container to completion, returning requested output and raising with combined stdout and stderr.

    ``docker-py``'s ``containers.run(..., detach=False)`` hardcodes ``container.logs(stdout=False, stderr=True)`` on
    non-zero exits, dropping compiler and build errors printed to stdout. Managing the container lifecycle directly
    captures both streams into :class:`docker.errors.ContainerError` and removes the container in ``finally`` when
    ``remove=True`` even if ``start``, ``wait``, or ``logs`` raises.
    """
    from docker.errors import ContainerError, ImageNotFound

    remove = bool(kwargs.pop("remove", False))
    stdout = bool(kwargs.pop("stdout", True))
    stderr = bool(kwargs.pop("stderr", False))
    stream = bool(kwargs.pop("stream", False))
    if stream:
        raise ValueError("run_container(..., detach=False) does not support stream=True")
    auto_remove = bool(kwargs.get("auto_remove", False))
    platform = kwargs.get("platform")
    try:
        container = c.containers.create(image, command=command, name=name, detach=False, **kwargs)
    except ImageNotFound:
        c.images.pull(image, platform=platform)
        container = c.containers.create(image, command=command, name=name, detach=False, **kwargs)

    failed = False
    exit_status = 0
    output: bytes | None = None
    try:
        container.start()
        exit_status = container.wait()["StatusCode"]
        if exit_status != 0:
            if not auto_remove:
                output = _read_foreground_logs(container, stdout=True, stderr=True)
        elif not auto_remove and (stdout or stderr):
            output = _read_foreground_logs(container, stdout=stdout, stderr=stderr)
    except BaseException:
        failed = True
        raise
    finally:
        if remove:
            _remove_foreground_container(container, suppress_errors=failed or exit_status != 0)

    if exit_status != 0:
        raise ContainerError(container, exit_status, command, image, output)
    return output or b""


def run_container(
    *,
    image: str,
    command: list[str] | None = None,
    name: str | None = None,
    log_path: str | None = None,
    detach: bool = True,
    **kwargs: Any,
) -> Container | bytes:
    """Run one container this repo owns, clearing any leftover of the same name first.

    A container killed with its creating process survives as a name squatter that also holds its
    ports, so clearing on start is what makes a relaunch reliable rather than something a doc has to
    warn about.

    Args:
        image: The image to run.
        command: The container's command, or ``None`` for the image's own.
        name: The container name; when given, a same-name leftover is force-removed first.
        log_path: When given, and only when detached, stream the container's console into this file.
        detach: ``True`` returns once the container starts; ``False`` runs it to completion
            and raises on a non-zero exit with combined stdout and stderr.
        **kwargs: Passed through to ``containers.run`` (when detached) or ``containers.create`` (when
            foreground): ``user``, ``volumes``, ``environment``, ``remove``, and so on.
            Each of ``volumes`` reaches the daemon as a bind mount, which fails the run when its source is
            missing on the daemon's host, where docker's ``-v`` would create an empty folder there. So a
            caller in a container that hands the host's daemon a path the host doesn't have fails naming it.

    Returns:
        docker.models.containers.Container | bytes: The started container when ``detach=True``, or its
        captured output bytes when ``detach=False``.

    Raises:
        RuntimeError: The daemon is unreachable; see :func:`client`.
        docker.errors.ContainerError: ``detach=False`` and the container exited non-zero, carrying combined
            stdout and stderr.
    """
    c = client()
    from docker.types import Mount

    if name is not None:
        stop_container(name)
    if volumes := kwargs.pop("volumes", None):
        kwargs["mounts"] = [
            Mount(spec["bind"], source, type="bind", read_only=spec.get("mode") == "ro")
            for source, spec in volumes.items()
        ]
    if not detach:
        return _run_foreground(c, image=image, command=command, name=name, kwargs=kwargs)
    container = c.containers.run(image, command=command, name=name, detach=True, **kwargs)
    if log_path is not None:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        _pump_logs(container, log_path)
    return container


def _stop_container_sync(target: str | Any, grace: float | None = None) -> None:
    try:
        from docker.errors import APIError, NotFound
    except ImportError as exc:
        raise MissingExtraError("container peers need the Docker client; install nexus-uav[px4]") from exc

    try:
        container = client().containers.get(target) if isinstance(target, str) else target
        if grace is not None:
            container.stop(timeout=int(grace))
        container.remove(force=True)
    except NotFound:  # not there, or it removed itself on exit
        pass
    except APIError as exc:
        if exc.status_code != 409:  # 409: the daemon is removing it itself, a container that removes itself on exit
            raise


def stop_container(target: str | Any, grace: float | None = None, *, timeout: float | None = None) -> None:
    """Remove the container identified by ``target`` (a container name, ID, or SDK container handle). Idempotent: a
    container that isn't there counts as success.

    Force-removal is the whole teardown: the container is a child of the daemon, not of this
    process, so there is no client to signal. With ``grace``, the daemon asks the process to stop
    first and gives it that many seconds, so one that closes its files on the way out, PX4 and its
    flight log, gets to. With ``timeout``, bounds the wall-clock wait so a frozen Docker daemon
    can't hang teardown indefinitely.

    Args:
        target: The container's name, immutable ID, or container handle.
        grace: Seconds the process gets to stop on its own before the removal, or ``None`` to remove it
            at once.
        timeout: Optional wall-clock bound in seconds on the daemon removal call.
    """
    if timeout is None:
        _stop_container_sync(target, grace)
        return
    label = (
        target if isinstance(target, str) else (getattr(target, "name", None) or getattr(target, "id", repr(target)))
    )
    done = threading.Event()
    failure: list[BaseException] = []

    def run() -> None:
        try:
            _stop_container_sync(target, grace)
        except BaseException as exc:
            failure.append(exc)
        finally:
            done.set()

    threading.Thread(target=run, daemon=True, name=f"nexus-stop-{label}").start()
    if not done.wait(timeout=timeout):
        raise TimeoutError(f"timed out removing container {label} after {timeout:g}s")
    if failure:
        raise failure[0]


_GLOB_TOKEN = re.compile(r"\\(.)|\*|\?|\[([!^]?(?:\][^]]*|[^]]+))\]|(.)", re.DOTALL)


def _compile_dockerignore(pattern: str) -> re.Pattern[str]:
    """Compile one normalized ``.dockerignore`` pattern to a regular expression (``*``, ``?``, ``[...]``, ``**``)."""

    def _sub(m: re.Match[str]) -> str:
        if (esc := m.group(1)) is not None:
            return re.escape(esc)
        if (cls := m.group(2)) is not None:
            body = cls.replace("\\", r"\\")
            return f"(?!/)[{'^' + body[1:] if body.startswith('!') else body}]"
        return r"[^/]*" if m.group(0) == "*" else (r"[^/]" if m.group(0) == "?" else re.escape(m.group(0)))

    raw = pattern.split("/")
    parts = [p for i, p in enumerate(raw) if not (p == "**" and i > 0 and raw[i - 1] == "**")]
    if parts == ["**"]:
        return re.compile(r"\A.*\Z")
    out = [r"\A"]
    for i, part in enumerate(parts):
        if part == "**":
            out.append(r"(?:.+/)?" if i == 0 else (r"/.*" if i == len(parts) - 1 else r"(?:/.*)?/"))
        else:
            out.append(("/" if i > 0 and parts[i - 1] != "**" else "") + _GLOB_TOKEN.sub(_sub, part))
    return re.compile("".join([*out, r"\Z"]))


def _dockerignore_rules(root: Path) -> list[tuple[re.Pattern[str], bool]]:
    """Parse ``root/.dockerignore`` comments, blank lines, globs, directory prefixes, and ``!`` negations."""
    if not (ignore_file := root / ".dockerignore").is_file():
        return []
    rules: list[tuple[re.Pattern[str], bool]] = []
    for line in ignore_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#") or not (pat := line.strip()):
            continue
        neg = pat.startswith("!")
        pat = pat[1:].strip() if neg else pat
        norm = posixpath.normpath(pat.lstrip("/")) if pat.strip("/") else ""
        if norm and norm != "." and not norm.startswith(".."):
            rules.append((_compile_dockerignore(norm), neg))
    return rules


def _is_dockerignored(rel_parts: tuple[str, ...], rules: Sequence[tuple[re.Pattern[str], bool]]) -> bool:
    """Return whether ``.dockerignore`` rules exclude ``rel_parts`` (last matching rule wins)."""
    if not rules or "/".join(rel_parts) in ("Dockerfile", ".dockerignore"):
        return False
    prefixes = ["/".join(rel_parts[:i]) for i in range(1, len(rel_parts) + 1)]
    ignored = False
    for pattern, negated in rules:
        if any(pattern.match(prefix) for prefix in prefixes):
            ignored = not negated
    return ignored


def _build_files(root: Path) -> list[Path]:
    """Files an image build reads: ``root`` minus Python bytecode and ``.dockerignore`` exclusions."""
    rules = _dockerignore_rules(root)
    prune = bool(rules) and not any(neg for _, neg in rules)
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        dp = () if rel == Path(".") else rel.parts
        dirnames[:] = sorted(
            d for d in dirnames if d != "__pycache__" and not (prune and _is_dockerignored((*dp, d), rules))
        )
        files.extend(
            p
            for f in sorted(filenames)
            if not f.endswith(".pyc") and not _is_dockerignored((*dp, f), rules) and (p := Path(dirpath) / f).is_file()
        )
    return sorted(files)


def image_tag(
    root: Path,
    name: str,
    buildargs: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
) -> str:
    """The tag of the image built from ``root``: ``name:`` and a hash of the target ``platform``,
    build arguments ``buildargs``, and every included file's relative path, mode bits, and content.

    ``platform`` hashes in its own section separate from ``buildargs``, so a build argument named
    ``platform`` can't collide with ``platform=``. Honors ``root/.dockerignore`` comments, globs
    (``*``, ``?``, ``[...]``, ``**``), directory prefixes, and ``!`` negations while always keeping
    the root ``Dockerfile`` and ``.dockerignore``.
    """
    h = hashlib.sha256(b"platform\0")

    def _put(text: str) -> None:
        raw = text.encode()
        h.update(f"{len(raw)}:".encode() + raw + b"\0")

    if platform:
        _put(platform)
    h.update(b"\0buildargs\0")
    for key, value in sorted((buildargs or {}).items()):
        _put(key)
        _put(value)
    h.update(b"\0files\0")
    for path in _build_files(root):
        data = path.read_bytes()
        _put(path.relative_to(root).as_posix())
        h.update(f"{path.stat().st_mode & 0o777:o}\0{len(data)}\0".encode())
        h.update(data)
    return f"{name}:{h.hexdigest()[:12]}"


def ensure_image(
    root: Path,
    name: str,
    buildargs: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
) -> str:
    """Build the image from ``root`` when this machine lacks its tag, and return the tag.

    The build prints its own output as it goes. ``buildargs`` are the build arguments the folder's Dockerfile
    takes, such as the commit a peer's pin names, and ``platform`` optionally targets a container platform;
    both enter the tag hash.

    Raises:
        RuntimeError: The build failed, with the build's own error, or the daemon is unreachable.
    """
    tag = image_tag(root, name, buildargs, platform=platform)
    c = client()
    from docker.errors import ImageNotFound

    try:
        c.images.get(tag)
        return tag
    except ImageNotFound:
        pass
    logger.info(f"building the image {tag} from {root}: once per machine and per change to that folder")
    build_kwargs: dict[str, Any] = {
        "path": str(root),
        "tag": tag,
        "rm": True,
        "decode": True,
        "buildargs": dict(buildargs or {}),
    }
    if platform:
        build_kwargs["platform"] = platform
    for chunk in c.api.build(**build_kwargs):
        if "error" in chunk:
            raise RuntimeError(f"building the image {tag} failed: {chunk['error'].strip()}")
        line = chunk.get("stream")
        if line:
            sys.stderr.write(line)
            sys.stderr.flush()
    logger.info(f"built the image {tag}")
    return tag


def pull_image(image: str, *, platform: str | None = None) -> str:
    """Pull ``image`` through the Docker daemon when missing locally (or for an explicit ``platform``)."""
    c = client()
    from docker.errors import ImageNotFound

    if not platform:
        try:
            c.images.get(image)
            return image
        except ImageNotFound:
            pass
    pull_kwargs: dict[str, Any] = {"platform": platform} if platform else {}
    c.images.pull(image, **pull_kwargs)
    return image


class _ContainerWatch:
    """Shared state between a container peer and its background exit watcher thread."""

    __slots__ = (
        "completed",
        "cond",
        "degraded",
        "exited",
        "lost_reason",
        "outage_since",
        "probe_started",
        "probe_target",
        "reload_lock",
        "started",
        "stop",
        "thread",
    )

    def __init__(self) -> None:
        self.exited = False
        self.degraded = False
        self.lost_reason: str | None = None
        self.outage_since: float | None = None
        self.probe_started: float | None = None
        self.started = 0
        self.completed = 0
        self.probe_target = 0
        self.stop = threading.Event()
        self.cond = threading.Condition()
        self.reload_lock = threading.Lock()
        self.thread: threading.Thread | None = None

    def close(self) -> None:
        with self.cond:
            self.stop.set()
            self.cond.notify_all()


_WATCH_WAIT_TIMEOUT = 0.5  # seconds per container.wait() call so stop() exits promptly without leaking sockets
_WATCH_POLL_INITIAL = 0.05  # seconds before retrying reload() during background polling
_WATCH_POLL_MAX = 0.08  # upper bound on background reload() backoff, seconds
_EXEC_DEADLINE_SH = (
    'rem=$(awk -v e="$1" -v n="$(date +%s.%N)" '
    "'BEGIN{d=e-n; if(d<=0) exit 124; printf \"%.6f\", d}') || exit 124; "
    'shift; exec timeout -k 1 "$rem" "$@"'
)


def _exec_client(timeout: float) -> Any:
    """Open a short-lived Docker client bounded to ``timeout`` seconds for one exec operation."""
    import docker

    return docker.from_env(timeout=timeout)


def _is_timeout_exc(exc: BaseException) -> bool:
    """Return whether ``exc`` or its cause chain represents a socket or HTTP timeout."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, TimeoutError) or type(cur).__name__ in (
            "ReadTimeout",
            "ConnectTimeout",
            "Timeout",
            "ReadTimeoutError",
            "ConnectTimeoutError",
        ):
            return True
        nxt = cur.__cause__ or cur.__context__
        if nxt is None and cur.args and isinstance(cur.args[0], BaseException):
            nxt = cur.args[0]
        cur = nxt
    return False


def _demux_docker_stream(data: bytes) -> tuple[bytes, bytes]:
    """Decode Docker multiplexed stdout/stderr frames into ``(stdout, stderr)``."""
    out, err, pos, end = bytearray(), bytearray(), 0, len(data)
    while pos + 8 <= end:
        stream_type, size = struct.unpack(">BxxxI", data[pos : pos + 8])
        pos += 8
        payload = data[pos : pos + size]
        pos += size
        if stream_type == 1:
            out.extend(payload)
        elif stream_type == 2:
            err.extend(payload)
    return bytes(out), bytes(err)


def _read_stream_until(sock: Any, deadline: float) -> bytes:
    """Read a Docker exec stream socket to end of stream before ``deadline``, always closing ``sock``."""
    raw = getattr(sock, "_sock", sock)
    buf = bytearray()
    try:
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError
            if hasattr(raw, "settimeout"):
                raw.settimeout(rem)
            try:
                chunk = raw.recv(65536) if hasattr(raw, "recv") else sock.read(65536)
            except TimeoutError:
                raise
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                raise
            if not chunk:
                return bytes(buf)
            buf.extend(chunk)
    finally:
        try:
            sock.close()
        except OSError:
            pass


def exec_container(
    container: Any,
    argv: Sequence[str],
    *,
    workdir: str,
    timeout: float,
    grace: float = 2.0,
) -> tuple[int, bytes, bytes]:
    """Run ``argv`` inside ``container`` under a bounded host and container deadline with demuxed output."""
    started = time.monotonic()
    deadline_mono = started + timeout
    deadline_wall = time.time() + timeout
    wrapped = ["sh", "-c", _EXEC_DEADLINE_SH, "_", f"{deadline_wall:.6f}", *argv]
    cli: Any = None
    try:
        try:
            rem = deadline_mono - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"container exec timed out after {timeout:g}s")
            cli = _exec_client(rem)
            cli.api.timeout = rem
            cid = getattr(container, "id", None) or getattr(container, "name", None)
            exec_id = cli.api.exec_create(cid, wrapped, stdout=True, stderr=True, workdir=workdir)["Id"]
            rem = deadline_mono - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"container exec timed out after {timeout:g}s")
            cli.api.timeout = rem + grace
            sock = cli.api.exec_start(exec_id, socket=True)
            raw_stream = _read_stream_until(sock, deadline_mono + grace)
            stdout_bytes, stderr_bytes = _demux_docker_stream(raw_stream)
            while True:
                rem = deadline_mono + grace - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"container exec timed out after {timeout:g}s")
                cli.api.timeout = rem
                info = cli.api.exec_inspect(exec_id)
                if not info.get("Running") and info.get("ExitCode") is not None:
                    exit_code = int(info["ExitCode"])
                    break
                time.sleep(min(0.01, rem))
        except BaseException as exc:
            if _is_timeout_exc(exc):
                raise TimeoutError(f"container exec timed out after {timeout:g}s") from exc
            raise
    finally:
        close = getattr(cli, "close", None) if cli is not None else None
        if callable(close):
            close()
    if exit_code == 124 or (exit_code == 137 and time.monotonic() - started >= timeout * 0.9):
        raise TimeoutError(f"container exec timed out after {timeout:g}s")
    return exit_code, stdout_bytes, stderr_bytes


def _daemon_errors() -> tuple[type[BaseException], ...]:
    """Daemon and transport exceptions treated as transient or persistent monitoring failures."""
    from docker.errors import DockerException
    from requests.exceptions import RequestException
    from urllib3.exceptions import HTTPError as Urllib3HTTPError

    return (DockerException, RequestException, Urllib3HTTPError, OSError)


def _is_wait_timeout(exc: BaseException) -> bool:
    """Whether ``exc`` is a bounded ``container.wait(timeout=...)`` read timeout rather than a daemon error."""
    from requests.exceptions import ConnectionError as RequestsConnectionError
    from requests.exceptions import ReadTimeout
    from urllib3.exceptions import ReadTimeoutError

    if isinstance(exc, (ReadTimeout, ReadTimeoutError, TimeoutError)):
        return True
    if isinstance(exc, RequestsConnectionError):
        seen = (*exc.args, exc.__cause__, exc.__context__)
        return any(isinstance(item, (ReadTimeout, ReadTimeoutError, TimeoutError)) for item in seen if item is not None)
    return False


class ContainerPeer(Peer):
    """A peer whose process is one container, on the ``Peer`` contract: the shipped container peers subclass it,
    and so does a project's.

    A subclass states ``name``, the peer's kind, and ``run_options``, what its container runs. The class does the
    rest. ``start`` removes a leftover container of this peer's name, runs the container under that name with the
    label ``nexus.peer=<name>``, streams its console into ``console.log`` under the peer's folder, and starts a
    background watcher thread. ``stop`` signals the watcher, removes the container (running or exited), and is
    idempotent. The loop calls ``alive`` on every steady tick, so it must be non-blocking, reading the background
    watcher's state in memory without a daemon round-trip.

    The run hands every peer its folder, and the peer's files live under ``<log_dir>/<name>/``, ``dir``: its
    console at ``log_path``, ``console.log`` there, and whatever else it writes. The container's name,
    ``container``, is ``nexus-<name>-<pid>-<instance>``, so two runs in one process keep both containers.

    Args:
        instance: The run's instance, which names the container.
        log_dir: The run's folder, which holds the peer's folder.

    Example:
        A project's peer that runs the image built from a folder it ships:

        ```python
        class Radio(ContainerPeer):
            name = "radio"

            def __init__(self, *, instance, log_dir, **run):
                super().__init__(instance=instance, log_dir=log_dir)

            def run_options(self):
                return {"image": ensure_image(IMAGE_DIR, "radio"), "command": ["radio", "--serve"]}
        ```
    """

    name: str = ""
    """The peer's kind: the value of its label, the stem of its container's name and the name of its folder."""
    stop_grace: float | None = None
    """Seconds the process gets to stop on its own at ``stop`` before the removal, for one that closes its files
    on the way out; ``None`` removes it at once."""
    WATCH_ERROR_TIMEOUT: float = 15.0
    """Seconds a Docker daemon outage may persist before monitoring fails and sets :attr:`lost_reason`."""
    WATCH_HEALTH_INTERVAL: float = 5.0
    """Seconds between periodic ``reload()`` health checks when ``wait()`` returns repeated read timeouts."""
    WATCH_CONFIRM_TIMEOUT: float = 5.0
    """Seconds :meth:`confirm_alive` waits to conclusively prove the container still runs at run end."""
    STOP_TIMEOUT: float = 10.0
    """Seconds :meth:`stop` waits on the Docker daemon beyond ``stop_grace`` so a frozen daemon can't hang teardown."""
    _explicit_instance: int | None = None
    _explicit_log_dir: bool = False

    @classmethod
    def from_usd(cls, ctx, attrs):
        """Construct the container peer from its :class:`~nexus_uav.BuildContext` and schema attributes."""
        extra: dict[str, Any] = {
            "pin": ctx.pin,
            "instance": ctx.run_instance,
            "log_dir": ctx.run_dir,
            "files": list(ctx.files),
            "vehicle_file": ctx.vehicle_file,
            "scene_file": ctx.scene_file,
            "scene_start": ctx.scene_start,
            "cache_dir": ctx.cache_dir,
            "clean": ctx.clean,
        }
        if ctx.serial:
            extra["serial"] = dict(ctx.serial)
        if ctx.inputs:
            extra["inputs"] = ctx.input_names
        merged: dict[str, Any] = {**attrs, **extra}
        return cls(**merged)

    def __init__(self, *, instance: int | None = None, log_dir: str | os.PathLike | None = None) -> None:
        self._explicit_instance: int | None = check_instance(instance, owner=self.name or type(self).__name__)
        self.instance = 0 if self._explicit_instance is None else self._explicit_instance
        self._explicit_log_dir = log_dir is not None
        self.dir: Path | None = None
        self.log_path: Path | None = None
        if log_dir is not None:
            self._set_log_dir(log_dir)
        self.container = f"nexus-{self.name}-{os.getpid()}-{self.instance}"
        self._container: Container | None = None
        self._watcher: _ContainerWatch | None = None
        self._lost_reason: str | None = None
        self._stopped = False

    def requested_instance(self) -> int | None:
        """Return the explicit run instance requested at construction, or ``None`` for automatic allocation."""
        return self._explicit_instance

    def receipt_config(self) -> dict[str, Any]:
        """Return explicit non-sensitive container peer settings for ``TestedConfig`` receipts."""
        return {"instance": self._explicit_instance} if self._explicit_instance is not None else {}

    def _set_log_dir(self, log_dir: str | os.PathLike) -> None:
        self.dir = Path(log_dir) / self.name
        self.log_path = self.dir / "console.log"

    def bind_run(self, ctx: Any) -> Any:
        """Bind the run's instance index and log directory when passed directly to ``Sim(peers=[...])``."""
        bound = check_instance(ctx.run_instance, owner=self.name or type(self).__name__)
        assert bound is not None
        self.instance = bound
        self.container = f"nexus-{self.name}-{os.getpid()}-{self.instance}"
        if not self._explicit_log_dir and ctx.run_dir is not None:
            self._set_log_dir(ctx.run_dir)
        return self

    @property
    def lost_reason(self) -> str | None:
        """Monitoring failure reason after losing daemon contact, else ``None``."""
        return self._lost_reason

    def _publish_exit(self, watcher: _ContainerWatch, *, poll_id: int | None = None) -> None:
        with watcher.cond:
            if watcher is self._watcher and not watcher.stop.is_set():
                watcher.exited = True
                if poll_id is not None:
                    watcher.completed = poll_id
                watcher.cond.notify_all()

    def _publish_lost(self, watcher: _ContainerWatch, elapsed: float, detail: BaseException | str) -> None:
        reason = (
            f"monitoring lost: Docker daemon unreachable for {elapsed:.2f}s while watching {self.container}: {detail}"
        )
        with watcher.cond:
            if watcher is self._watcher and not watcher.stop.is_set() and not watcher.exited:
                watcher.lost_reason = reason
                self._lost_reason = reason
                watcher.exited = True
                watcher.cond.notify_all()

    def _probe_reload(self, watcher: _ContainerWatch, container: Container) -> tuple[str, BaseException | None]:
        """Run one serialized ``container.reload()`` while recording ``probe_started`` for hang detection."""
        from docker.errors import NotFound

        daemon_errors = _daemon_errors()
        with watcher.reload_lock:
            with watcher.cond:
                watcher.probe_started = time.monotonic()
            try:
                container.reload()
                running = container.status in ("created", "running")
            except NotFound:
                return "exited", None
            except daemon_errors as exc:
                return "error", exc
            else:
                return ("running" if running else "exited"), None
            finally:
                with watcher.cond:
                    watcher.probe_started = None

    def _watch(self, container: Container) -> None:
        """Watch ``container`` for exit on a daemon thread so per-tick ``alive()`` never blocks.

        When ``container`` exposes ``wait()``, loops on bounded ``wait(condition="not-running", timeout=...)`` so
        ``stop()`` exits promptly without leaking sockets, and checks daemon health via ``reload()`` every
        ``WATCH_HEALTH_INTERVAL`` seconds of repeated read timeouts. When ``container`` exposes only ``reload()``
        or ``wait()`` fails for a reason other than a read timeout, polls ``reload()`` on the background thread
        with bounded backoff. Lightweight stand-ins exposing neither ``wait()`` nor ``reload()`` start no thread.
        """
        from docker.errors import NotFound

        if self._watcher is not None:
            self._watcher.close()
            self._watcher = None
        self._lost_reason = None
        self._stopped = False
        wait = getattr(container, "wait", None)
        has_wait = callable(wait)
        has_reload = callable(getattr(container, "reload", None))
        if not has_wait and not has_reload:
            return
        watcher = _ContainerWatch()
        self._watcher = watcher
        daemon_errors = _daemon_errors()

        def watch_loop() -> None:
            last_health = time.monotonic()
            if has_wait:
                while not watcher.stop.is_set():
                    try:
                        wait(condition="not-running", timeout=_WATCH_WAIT_TIMEOUT)
                    except NotFound:
                        self._publish_exit(watcher)
                        return
                    except daemon_errors as exc:
                        if _is_wait_timeout(exc):
                            now = time.monotonic()
                            if not has_reload or now - last_health < self.WATCH_HEALTH_INTERVAL:
                                continue
                            kind, _err = self._probe_reload(watcher, container)
                            if kind == "exited":
                                self._publish_exit(watcher)
                                return
                            if kind == "running":
                                last_health = time.monotonic()
                                with watcher.cond:
                                    if watcher is self._watcher and not watcher.stop.is_set():
                                        watcher.outage_since = None
                                continue
                            with watcher.cond:
                                if (
                                    watcher is self._watcher
                                    and not watcher.stop.is_set()
                                    and watcher.outage_since is None
                                ):
                                    watcher.outage_since = now
                            break
                        with watcher.cond:
                            if watcher is self._watcher and not watcher.stop.is_set() and watcher.outage_since is None:
                                watcher.outage_since = time.monotonic()
                        break
                    else:
                        self._publish_exit(watcher)
                        return

            if watcher.stop.is_set() or not has_reload:
                return

            with watcher.cond:
                watcher.degraded = True
            delay = _WATCH_POLL_INITIAL
            while not watcher.stop.is_set():
                with watcher.cond:
                    watcher.started += 1
                    poll_id = watcher.started
                kind, err = self._probe_reload(watcher, container)
                if kind == "exited":
                    self._publish_exit(watcher, poll_id=poll_id)
                    return
                if kind == "error":
                    now = time.monotonic()
                    with watcher.cond:
                        if watcher is not self._watcher or watcher.stop.is_set():
                            return
                        if watcher.outage_since is None:
                            watcher.outage_since = now
                        elapsed = now - watcher.outage_since
                    if elapsed >= self.WATCH_ERROR_TIMEOUT:
                        self._publish_lost(watcher, elapsed, err or "daemon error")
                        return
                    remaining = max(0.0, self.WATCH_ERROR_TIMEOUT - elapsed)
                    with watcher.cond:
                        probing = watcher.probe_target > watcher.completed
                        wait_for = min(delay, _WATCH_POLL_INITIAL, remaining) if probing else min(delay, remaining)
                        if not watcher.stop.is_set():
                            watcher.cond.wait(timeout=wait_for)
                    delay = min(delay * 2, _WATCH_POLL_MAX)
                    continue
                with watcher.cond:
                    if watcher is not self._watcher or watcher.stop.is_set():
                        return
                    watcher.outage_since = None
                    watcher.completed = poll_id
                    probing = watcher.probe_target > watcher.completed
                    watcher.cond.notify_all()
                    if probing:
                        continue  # confirm_alive() arrived during this reload(); run one fresh poll immediately
                    if not watcher.stop.is_set():
                        watcher.cond.wait(timeout=delay)
                delay = min(delay * 2, _WATCH_POLL_MAX)

        def run() -> None:
            try:
                watch_loop()
            except Exception as exc:
                self._publish_lost(watcher, 0.0, f"watcher crashed ({type(exc).__name__}: {exc})")

        thread = threading.Thread(target=run, daemon=True, name=f"nexus-watch-{self.container}")
        watcher.thread = thread
        thread.start()

    def run_options(self) -> dict[str, Any]:
        """What the container runs: ``image``, ``command`` and the other keywords of the docker SDK's
        ``containers.run``, such as ``volumes``, ``environment`` or ``labels``. Called by ``start``, so an image a
        peer builds or pulls at start resolves here.
        """
        raise NotImplementedError(f"{type(self).__name__} states no run_options")

    def start(self) -> None:
        """Run the container, after removing a leftover of its name; its console streams to ``log_path``.

        Raises:
            RuntimeError: The daemon is unreachable; see :func:`client`.
            docker.errors.DockerException: The daemon refused the run.
        """
        if self.dir is None or self.log_path is None:
            raise RuntimeError(f"{type(self).__name__} has no run directory; bind_run() was not called")
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lost_reason = None
        self._stopped = False
        options = self.run_options()
        labels = {**options.pop("labels", {}), LABEL: self.name}  # the peer label last, so no subclass unsets it
        self._container = run_container(name=self.container, log_path=str(self.log_path), labels=labels, **options)
        self._watch(self._container)

    def stop(self) -> None:
        """Remove the container this peer started, running or exited, after ``stop_grace``. Idempotent.

        Bounds daemon teardown by ``STOP_TIMEOUT`` so a frozen Docker daemon can't block ``RunError`` delivery,
        and preserves ``self._container`` when removal fails so a later ``stop()`` retries removal.
        """
        if self._container is None:
            return
        self._stopped = True
        watcher = self._watcher
        self._watcher = None
        if watcher is not None:
            watcher.close()
        teardown_timeout = self.STOP_TIMEOUT if self._lost_reason else (self.stop_grace or 0.0) + self.STOP_TIMEOUT
        stop_timed_out = False
        # Remove the exact started container handle (bound to its immutable ID on Docker) rather than
        # re-resolving the reusable container name, so a retry after timeout never kills a newer run's container.
        container = self._container
        target = (
            container
            if callable(getattr(container, "remove", None))
            else (getattr(container, "id", None) or self.container)
        )
        try:
            stop_container(target, grace=self.stop_grace, timeout=teardown_timeout)
        except TimeoutError:
            stop_timed_out = True
            raise
        finally:
            if watcher is not None and watcher.thread is not None and watcher.thread is not threading.current_thread():
                join_timeout = 0.05 if stop_timed_out else min(_WATCH_WAIT_TIMEOUT + 0.5, self.STOP_TIMEOUT)
                watcher.thread.join(timeout=join_timeout)
        self._container = None

    def errors(self) -> list[str]:
        """Monitoring errors recorded while watching the container, if any."""
        return [self._lost_reason] if self._lost_reason else []

    def alive(self) -> bool:
        """Whether the container still runs, without blocking the loop.

        The loop calls ``alive()`` during steady ticks, so it reads the background watcher's state in memory
        without touching the daemon on the caller thread. A container that exited, vanished, lost its watcher
        thread, or exceeded ``WATCH_ERROR_TIMEOUT`` (including a hung ``reload()`` call) reads dead.
        """
        if self._container is None or self._stopped:
            return False
        watcher = self._watcher
        if watcher is None:
            return True
        if watcher.exited:
            return False
        started = watcher.probe_started
        if started is not None:
            since = watcher.outage_since if watcher.outage_since is not None else started
            elapsed = time.monotonic() - since
            if elapsed >= self.WATCH_ERROR_TIMEOUT:
                self._publish_lost(watcher, elapsed, "Docker daemon reload hung")
                return False
        thread = watcher.thread
        if thread is not None and not thread.is_alive() and not watcher.stop.is_set():
            if watcher.exited:
                return False
            self._publish_lost(watcher, 0.0, "watcher thread exited unexpectedly")
            return False
        return True

    def confirm_alive(self, timeout: float | None = None) -> bool:
        """Conclusively confirm liveness before declaring a run cleanly complete, running a bounded ``reload()``.

        Checks container status on both the normal ``wait()`` path (catching a final-tick crash whose ``wait()``
        delivery lags) and the degraded polling path (waking the watcher out of backoff). Retries brief daemon
        errors up to ``timeout`` (default :attr:`WATCH_CONFIRM_TIMEOUT`); if confirmation still can't prove the
        container is running by the deadline, marks monitoring lost and returns ``False`` so a terminal-tick crash
        can't slip through as a clean exit.
        """
        if not self.alive():
            return False
        container = self._container
        watcher = self._watcher
        if container is None or watcher is None:
            return True
        if not callable(getattr(container, "reload", None)):
            return self.alive()

        confirm_window = self.WATCH_CONFIRM_TIMEOUT if timeout is None else timeout
        t_start = time.monotonic()
        deadline = t_start + confirm_window
        with watcher.cond:
            if watcher is not self._watcher or watcher.stop.is_set() or watcher.exited:
                return False
            degraded = watcher.degraded
            if degraded:
                target = watcher.started + 1
                if target > watcher.probe_target:
                    watcher.probe_target = target
                watcher.cond.notify_all()

        if degraded:
            with watcher.cond:
                while not watcher.exited and not watcher.stop.is_set() and watcher.completed < target:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    watcher.cond.wait(timeout=remaining)
                if watcher.exited or watcher.stop.is_set():
                    return False
                if watcher.completed >= target:
                    return True
            self._publish_lost(
                watcher,
                time.monotonic() - t_start,
                f"confirm_alive could not confirm running within {confirm_window:g}s",
            )
            return False

        last_detail: BaseException | str = f"confirm_alive could not confirm running within {confirm_window:g}s"
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._publish_lost(watcher, time.monotonic() - t_start, last_detail)
                return False
            outcome: list[tuple[str, BaseException | None]] = []

            def probe(outcome: list[tuple[str, BaseException | None]] = outcome) -> None:
                kind, err = self._probe_reload(watcher, container)
                if kind == "exited":
                    self._publish_exit(watcher)  # publish even if confirm_alive() timed out waiting
                elif kind == "running":
                    with watcher.cond:
                        if watcher is self._watcher and not watcher.stop.is_set():
                            watcher.outage_since = None
                with watcher.cond:
                    outcome.append((kind, err))
                    watcher.cond.notify_all()

            threading.Thread(target=probe, daemon=True, name=f"nexus-confirm-{self.container}").start()
            with watcher.cond:
                while not outcome and not watcher.exited and not watcher.stop.is_set():
                    wait_left = deadline - time.monotonic()
                    if wait_left <= 0:
                        break
                    watcher.cond.wait(timeout=wait_left)
                if watcher.exited or watcher.stop.is_set():
                    return False
                got = outcome[0] if outcome else None
            if got is None:
                self._publish_lost(
                    watcher,
                    time.monotonic() - t_start,
                    f"confirm_alive timed out after {confirm_window:g}s",
                )
                return False
            kind, err = got
            if kind == "exited":
                return False
            if kind == "running":
                return not watcher.exited and not watcher.stop.is_set()
            last_detail = err or "daemon error"
            sleep_for = min(_WATCH_POLL_INITIAL, max(0.0, deadline - time.monotonic()))
            if sleep_for > 0:
                with watcher.cond:
                    if watcher.exited or watcher.stop.is_set():
                        return False
                    watcher.cond.wait(timeout=sleep_for)
                    if watcher.exited or watcher.stop.is_set():
                        return False
