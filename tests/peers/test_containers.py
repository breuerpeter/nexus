"""The container runner: console log pumping and foreground container output, errors, and cleanup."""

import time

import pytest
import requests
from docker.errors import APIError, ContainerError, ImageNotFound, NotFound

import nexus_uav._src.peers.containers as containers


class _FakeContainer:
    def __init__(self, chunks):
        self._chunks = chunks

    def logs(self, **kwargs):
        yield from self._chunks


class _FakeForegroundContainer:
    def __init__(
        self,
        *,
        exit_status: int = 0,
        stdout: bytes = b"",
        stderr: bytes = b"",
        attrs: dict | None = None,
        start_error: BaseException | None = None,
        wait_error: BaseException | None = None,
        logs_error: BaseException | None = None,
        remove_error: BaseException | None = None,
    ) -> None:
        self.exit_status = exit_status
        self.attrs = attrs
        self._stdout = stdout
        self._stderr = stderr
        self._start_error = start_error
        self._wait_error = wait_error
        self._logs_error = logs_error
        self._remove_error = remove_error
        self.started = False
        self.waited = False
        self.log_calls: list[tuple[bool, bool]] = []
        self.remove_calls: list[bool] = []

    def start(self) -> None:
        self.started = True
        if self._start_error is not None:
            raise self._start_error

    def wait(self, **kwargs) -> dict[str, int]:
        self.waited = True
        if self._wait_error is not None:
            raise self._wait_error
        return {"StatusCode": self.exit_status}

    def logs(self, *, stdout: bool = True, stderr: bool = True, stream: bool = False, follow: bool = False):
        if not stdout and not stderr:
            raise APIError("must specify at least one of 'stdout' or 'stderr'")
        self.log_calls.append((stdout, stderr))
        if self._logs_error is not None:
            raise self._logs_error
        chunks = []
        if stdout and self._stdout:
            chunks.append(self._stdout)
        if stderr and self._stderr:
            chunks.append(self._stderr)
        data = b"".join(chunks)
        return iter([data]) if stream else data

    def remove(self, force: bool = False) -> None:
        self.remove_calls.append(force)
        if self._remove_error is not None:
            raise self._remove_error


class _FakeForegroundClient:
    """Stand-in Docker client implementing both ``create`` and docker-py's ``run(..., detach=False)``."""

    def __init__(self, container: _FakeForegroundContainer, *, pull_first: bool = False) -> None:
        self.container = container
        self.pull_first = pull_first
        self.pulls: list[tuple[str, str | None]] = []
        self.created: list[dict] = []
        client = self

        class Images:
            def pull(self, image: str, platform: str | None = None) -> None:
                client.pulls.append((image, platform))

        class Containers:
            def create(self, image: str, command=None, **kwargs):
                if client.pull_first and not client.pulls:
                    raise ImageNotFound(f"no image {image}")
                client.created.append({"image": image, "command": command, **kwargs})
                return client.container

            def run(
                self,
                image: str,
                command=None,
                stdout: bool = True,
                stderr: bool = False,
                remove: bool = False,
                **kwargs,
            ):
                # Mirrors docker-py's ContainerCollection.run(..., detach=False), which hardcodes
                # container.logs(stdout=False, stderr=True) on non-zero exit and skips remove on wait/logs errors.
                ctr = self.create(image, command=command, **kwargs)
                ctr.start()
                status = ctr.wait()["StatusCode"]
                out = ctr.logs(stdout=False, stderr=True) if status != 0 else ctr.logs(stdout=stdout, stderr=stderr)
                if remove:
                    ctr.remove()
                if status != 0:
                    raise ContainerError(ctr, status, command, image, out)
                return out

        self.images = Images()
        self.containers = Containers()


def test_run_container_pumps_logs_to_the_file(monkeypatch, tmp_path):
    """The peer's console is a *file* the caller can scan afterwards: the PX4 warnings gate reads it
    out of ``sim.artifacts()``, so a run that logged nothing would pass the gate vacuously.
    """
    container = _FakeContainer([b"INFO  [px4] booting\n", b"WARN  [mag] interference\n"])

    class FakeClient:
        class containers_:
            @staticmethod
            def run(image, **kwargs):
                return container

        containers = containers_

    monkeypatch.setattr(containers, "client", lambda: FakeClient())

    log = tmp_path / "nested" / "px4.log"  # the dir doesn't exist yet
    containers.run_container(image="example.invalid/px4", command=["true"], log_path=str(log))

    end = time.monotonic() + 5  # the pump runs on a daemon thread
    while time.monotonic() < end and not (log.exists() and log.read_bytes().count(b"\n") == 2):
        time.sleep(0.01)
    assert log.read_text() == "INFO  [px4] booting\nWARN  [mag] interference\n"


def test_run_container_foreground_failure_preserves_stdout_and_stderr_and_removes(monkeypatch):
    """A failed foreground container run keeps both stdout-only build causes and stderr in ``ContainerError``."""
    stdout_err = b"FAILED: msg/topics_sources/uORBTopics.cpp\nModuleNotFoundError: No module named 'lark'\n"
    stderr_err = b"make: *** [Makefile:250: px4_sitl] Error 1\n"
    ctr = _FakeForegroundContainer(exit_status=2, stdout=stdout_err, stderr=stderr_err)
    fake_client = _FakeForegroundClient(ctr)
    monkeypatch.setattr(containers, "client", lambda: fake_client)

    with pytest.raises(ContainerError) as failed:
        containers.run_container(image="nexus-px4-sitl:test", command=["make", "px4_sitl"], detach=False, remove=True)

    exc = failed.value
    assert (
        exc.exit_status,
        exc.command,
        exc.image,
        ctr.log_calls,
        len(ctr.remove_calls),
        b"FAILED: msg/topics_sources/uORBTopics.cpp" in exc.stderr,
        b"ModuleNotFoundError: No module named 'lark'" in exc.stderr,
        b"make: *** [Makefile:250: px4_sitl] Error 1" in exc.stderr,
        "FAILED: msg/topics_sources/uORBTopics.cpp" in str(exc),
        "ModuleNotFoundError: No module named 'lark'" in str(exc),
        "make: *** [Makefile:250: px4_sitl] Error 1" in str(exc),
    ) == (2, ["make", "px4_sitl"], "nexus-px4-sitl:test", [(True, True)], 1, True, True, True, True, True, True)


def test_run_container_foreground_success_returns_stdout_and_honors_remove(monkeypatch):
    """A successful foreground container run returns stdout bytes and only removes when ``remove=True``."""
    ctr_removed = _FakeForegroundContainer(exit_status=0, stdout=b"[1/1] Linking bin/px4\n", stderr=b"note: ok\n")
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_removed))
    out = containers.run_container(image="nexus-px4-sitl:test", command=["make", "px4_sitl"], detach=False, remove=True)
    assert (out, ctr_removed.log_calls, ctr_removed.remove_calls) == (
        b"[1/1] Linking bin/px4\n",
        [(True, False)],
        [True],
    )

    ctr_kept = _FakeForegroundContainer(exit_status=0, stdout=b"kept\n", stderr=b"err\n")
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_kept))
    out_kept = containers.run_container(image="nexus-px4-sitl:test", command=["true"], detach=False, remove=False)
    assert (out_kept, ctr_kept.remove_calls) == (b"kept\n", [])

    ctr_failed_kept = _FakeForegroundContainer(exit_status=1, stdout=b"stdout cause\n", stderr=b"stderr line\n")
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_failed_kept))
    with pytest.raises(ContainerError) as failed_kept:
        containers.run_container(image="nexus-px4-sitl:test", command=["false"], detach=False, remove=False)
    assert (b"stdout cause" in failed_kept.value.stderr, ctr_failed_kept.remove_calls) == (True, [])


def test_run_container_foreground_removes_container_when_start_wait_or_logs_raises(monkeypatch):
    """With ``remove=True``, cleanup still runs if ``start``, ``wait``, or ``logs`` raises; cleanup errors don't mask failures."""
    for field, exc in (
        ("start_error", APIError("start failed")),
        ("wait_error", APIError("wait failed")),
        ("logs_error", APIError("logs failed")),
    ):
        ctr = _FakeForegroundContainer(exit_status=2, **{field: exc})
        monkeypatch.setattr(containers, "client", lambda c=ctr: _FakeForegroundClient(c))
        with pytest.raises(APIError, match=str(exc)):
            containers.run_container(image="nexus-px4-sitl:test", command=["make"], detach=False, remove=True)
        assert ctr.remove_calls == [True], field

    # Cleanup failure must not mask a primary error from start, wait, or logs either.
    ctr_wait_mask = _FakeForegroundContainer(
        wait_error=APIError("wait failed"), remove_error=APIError("daemon cleanup error")
    )
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_wait_mask))
    with pytest.raises(APIError, match="wait failed"):
        containers.run_container(image="nexus-px4-sitl:test", command=["make"], detach=False, remove=True)
    assert ctr_wait_mask.remove_calls == [True]

    # Cleanup failure on a non-zero exit must not mask the build's ContainerError.
    ctr_mask = _FakeForegroundContainer(
        exit_status=2, stdout=b"FAILED: target\n", remove_error=APIError("daemon cleanup error")
    )
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_mask))
    with pytest.raises(ContainerError) as failed:
        containers.run_container(image="nexus-px4-sitl:test", command=["make"], detach=False, remove=True)
    assert (b"FAILED: target" in failed.value.stderr, ctr_mask.remove_calls) == (True, [True])

    # With remove=False, wait errors don't remove the container.
    ctr_no_rm = _FakeForegroundContainer(wait_error=APIError("wait failed"))
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_no_rm))
    with pytest.raises(APIError, match="wait failed"):
        containers.run_container(image="nexus-px4-sitl:test", command=["make"], detach=False, remove=False)
    assert ctr_no_rm.remove_calls == []


def test_run_container_foreground_handles_unreadable_logging_drivers(monkeypatch):
    """Unreadable logging drivers (``none`` or HTTP 501 from ``logs``) still succeed on exit 0 and raise ``ContainerError`` on failure."""
    none_attrs = {"HostConfig": {"LogConfig": {"Type": "none"}}}
    resp_501 = requests.Response()
    resp_501.status_code = 501
    unreadable_501 = APIError("configured logging driver does not support reading", response=resp_501)

    # 1. LogConfig.Type == "none" skips container.logs() on both exit 0 and non-zero exits.
    ctr_none_ok = _FakeForegroundContainer(exit_status=0, attrs=none_attrs, logs_error=unreadable_501)
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_none_ok))
    assert (
        containers.run_container(image="nexus-px4-sitl:test", command=["make", "px4_sitl"], detach=False, remove=True)
        == b""
    )
    assert (ctr_none_ok.log_calls, ctr_none_ok.remove_calls) == ([], [True])

    ctr_none_fail = _FakeForegroundContainer(exit_status=2, attrs=none_attrs, logs_error=unreadable_501)
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_none_fail))
    with pytest.raises(ContainerError) as none_err:
        containers.run_container(image="nexus-px4-sitl:test", command=["make", "px4_sitl"], detach=False, remove=True)
    assert (none_err.value.exit_status, none_err.value.stderr, ctr_none_fail.log_calls, ctr_none_fail.remove_calls) == (
        2,
        None,
        [],
        [True],
    )

    # 2. Any other unreadable logging driver returning HTTP 501 from logs() also succeeds on exit 0 and raises ContainerError on failure.
    syslog_attrs = {"HostConfig": {"LogConfig": {"Type": "syslog"}}}
    ctr_501_ok = _FakeForegroundContainer(exit_status=0, attrs=syslog_attrs, logs_error=unreadable_501)
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_501_ok))
    assert (
        containers.run_container(image="nexus-px4-sitl:test", command=["make", "px4_sitl"], detach=False, remove=True)
        == b""
    )
    assert (ctr_501_ok.log_calls, ctr_501_ok.remove_calls) == ([(True, False)], [True])

    ctr_501_fail = _FakeForegroundContainer(exit_status=2, attrs=syslog_attrs, logs_error=unreadable_501)
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_501_fail))
    with pytest.raises(ContainerError) as syslog_err:
        containers.run_container(image="nexus-px4-sitl:test", command=["make", "px4_sitl"], detach=False, remove=True)
    assert (
        syslog_err.value.exit_status,
        syslog_err.value.stderr,
        ctr_501_fail.log_calls,
        ctr_501_fail.remove_calls,
    ) == (2, None, [(True, True)], [True])


def test_run_container_foreground_pulls_missing_image_and_handles_stream_flags(monkeypatch):
    """Foreground runs pull a missing image on ``ImageNotFound``, skip empty stream reads, and tolerate ``auto_remove``."""
    ctr = _FakeForegroundContainer(exit_status=0, stdout=b"pulled\n")
    fake_client = _FakeForegroundClient(ctr, pull_first=True)
    monkeypatch.setattr(containers, "client", lambda: fake_client)
    out = containers.run_container(
        image="example.invalid/px4:1", command=["true"], detach=False, remove=True, platform="linux/amd64"
    )
    assert (out, fake_client.pulls) == (b"pulled\n", [("example.invalid/px4:1", "linux/amd64")])

    ctr_silent = _FakeForegroundContainer(exit_status=0, stdout=b"ignored\n", stderr=b"ignored\n")
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_silent))
    assert (
        containers.run_container(
            image="example.invalid/px4:1", command=["true"], detach=False, stdout=False, stderr=False, remove=True
        )
        == b""
    )
    assert (ctr_silent.log_calls, ctr_silent.remove_calls) == ([], [True])

    ctr_auto = _FakeForegroundContainer(exit_status=1, stdout=b"gone\n", remove_error=NotFound("already gone"))
    monkeypatch.setattr(containers, "client", lambda: _FakeForegroundClient(ctr_auto))
    with pytest.raises(ContainerError) as auto_err:
        containers.run_container(
            image="example.invalid/px4:1", command=["false"], detach=False, remove=True, auto_remove=True
        )
    assert (auto_err.value.stderr, ctr_auto.log_calls, ctr_auto.remove_calls) == (None, [], [True])


def test_image_tag_separates_platform_hashes_modes_and_honors_dockerignore(tmp_path):
    """``image_tag`` separates ``platform`` from ``buildargs``, hashes file modes, and honors ``.dockerignore``."""
    ctx = tmp_path / "ctx"
    for d in ("src", "build", "sub", "src/cache"):
        (ctx / d).mkdir(parents=True)
    dockerfile, script = ctx / "Dockerfile", ctx / "src" / "run.sh"
    dockerfile.write_text("FROM scratch\n")
    script.write_text("#!/bin/sh\necho hi\n")
    script.chmod(0o644)

    # Platform lives in its own hash section and can't collide with a buildarg named "platform".
    assert containers.image_tag(ctx, "app", {"platform": "linux/arm64"}) != containers.image_tag(
        ctx, "app", platform="linux/arm64"
    )
    assert containers.image_tag(ctx, "app", {"a": "b\x00c"}) != containers.image_tag(ctx, "app", {"a\x00b": "c"})

    # File permission bits enter the tag hash.
    tag0 = containers.image_tag(ctx, "app")
    script.chmod(0o755)
    t_exec = containers.image_tag(ctx, "app")
    script.chmod(0o644)
    assert t_exec != tag0 and containers.image_tag(ctx, "app") == tag0

    # .dockerignore filters excluded files and dirs, preserves negations, and always hashes root Dockerfile.
    (ctx / ".dockerignore").write_text("# comments\n\n*.log\nbuild/\n!build/keep.txt\n**/cache/\n")
    (ctx / "build" / "keep.txt").write_text("keep-v1\n")
    (ctx / "sub" / "nested.log").write_text("nested-v1\n")
    base = containers.image_tag(ctx, "app")
    for p, data in ((ctx / "root.log", b"x"), (ctx / "build" / "drop.txt", b"x"), (ctx / "src" / "cache" / "b", b"1")):
        p.write_bytes(data)
    assert containers.image_tag(ctx, "app") == base

    # Root *.log doesn't match sub/nested.log; editing it or negated !build/keep.txt invalidates the tag.
    (ctx / "sub" / "nested.log").write_text("nested-v2\n")
    t1 = containers.image_tag(ctx, "app")
    (ctx / "build" / "keep.txt").write_text("keep-v2\n")
    assert t1 != base and containers.image_tag(ctx, "app") != t1

    (ctx / ".dockerignore").write_text("*\n!src/run.sh\n")
    star = containers.image_tag(ctx, "app")
    (ctx / "unlisted.txt").write_text("ignored\n")
    assert containers.image_tag(ctx, "app") == star
    dockerfile.write_text("FROM scratch\nLABEL v=2\n")
    assert containers.image_tag(ctx, "app") != star

    # Trailing /** excludes descendants under a directory without excluding a regular file of the same name.
    (ctx / "tools").mkdir()
    (ctx / "other" / "build").mkdir(parents=True)
    tool_file = ctx / "tools" / "build"
    tool_file.write_text("v1\n")
    (ctx / ".dockerignore").write_text("**/build/**\n")
    t_dir = containers.image_tag(ctx, "app")
    (ctx / "other" / "build" / "artifact.bin").write_bytes(b"drop")
    assert containers.image_tag(ctx, "app") == t_dir
    tool_file.write_text("v2\n")
    assert containers.image_tag(ctx, "app") != t_dir
