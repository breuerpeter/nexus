"""Resolver cache + hash-verify: no network/Amazon Web Services (AWS). It uses file:// URLs, and
exercises the ``s3://`` path against a stand-in bucket served on a local endpoint.
"""

import hashlib
import http.server
import multiprocessing
import sys
import threading
import time

import pytest

from nexus_uav._src.assets import fetch, sha256_file
from nexus_uav._src.assets.resolver import hosted_url


def _make(tmp_path, data=b"astro_max usd bytes"):
    src = tmp_path / "src.usdz"
    src.write_bytes(data)
    return src, hashlib.sha256(data).hexdigest()


def test_fetch_downloads_and_verifies(tmp_path):
    src, digest = _make(tmp_path)
    cache = tmp_path / "cache"
    out = fetch(src.as_uri(), digest, cache_dir=cache)
    assert out.exists() and sha256_file(out) == digest
    assert str(cache) in str(out) and digest in str(out)  # content-addressed path


def test_cache_hit_no_redownload(tmp_path):
    src, digest = _make(tmp_path)
    cache = tmp_path / "cache"
    out1 = fetch(src.as_uri(), digest, cache_dir=cache)
    src.unlink()  # remove origin; a cache hit must not need it
    out2 = fetch(src.as_uri(), digest, cache_dir=cache)
    assert out1 == out2 and out2.exists()


def test_hash_mismatch_raises(tmp_path):
    src, _ = _make(tmp_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        fetch(src.as_uri(), "0" * 64, cache_dir=tmp_path / "cache")
    assert not list((tmp_path / "cache").rglob("*.usdz"))  # nothing left in cache on failure


def test_hosted_url_schemes():
    # A literal pin on the content-addressed layout, so a drive-by change to it fails loudly. Where a
    # catalog keeps its blobs is its own base; the layout under that base is the framework's.
    assert (
        hosted_url("https://cdn.example/public", "usd/vehicles", "astro", "abc")
        == "https://cdn.example/public/assets/usd/vehicles/astro-abc.usdz"
    )
    assert (
        hosted_url("s3://a-bucket/catalog/", "usd/scenes", "site", "abc")
        == "s3://a-bucket/catalog/assets/usd/scenes/site-abc.usdz"
    )


def test_hosted_url_policies_kind():
    # A hosted policy is a sibling tree of the usdz one: the kind is the whole folder under assets/.
    assert (
        hosted_url("https://cdn.example/public", "policies", "goto_policy", "abc", "pt")
        == "https://cdn.example/public/assets/policies/goto_policy-abc.pt"
    )


def test_an_s3_asset_lands_in_the_cache_with_no_aws_tool(tmp_path, bucket):
    """With `nexus-uav[s3]` installed and no `aws` tool on PATH, an `s3://` asset lands in the
    verified cache.
    """
    bucket["bkt/catalog/assets/usd/vehicles/x.usdz"] = b"astro_max usd bytes"
    digest = "f64912b37b15da27a2aa364a89fb43ceb77550d414b81b51ce7179f2e0cf97f6"
    out = fetch("s3://bkt/catalog/assets/usd/vehicles/x.usdz", digest, cache_dir=tmp_path / "cache")
    assert out.read_bytes() == b"astro_max usd bytes"


def test_an_s3_fetch_with_no_credentials_names_the_url_and_the_credential_chain(tmp_path, no_aws):
    """An `s3://` fetch with no credentials fails, naming the URL and the credential chain, not the
    `aws` tool.
    """
    url = "s3://bkt/catalog/assets/usd/vehicles/x.usdz"
    with pytest.raises(RuntimeError) as err:
        fetch(url, "0" * 64, cache_dir=tmp_path / "cache")
    message = str(err.value)
    assert all(s in message for s in (url, "AWS_PROFILE", "instance profile")) and "executable" not in message


def test_an_s3_fetch_without_the_s3_extra_names_it(tmp_path, monkeypatch, no_aws):
    """Without the `s3` extra, an `s3://` fetch fails, naming `nexus-uav[s3]`."""
    monkeypatch.setitem(sys.modules, "boto3", None)  # an import of boto3 raises ImportError
    with pytest.raises(RuntimeError, match=r"nexus-uav\[s3\]"):
        fetch("s3://bkt/catalog/assets/usd/vehicles/x.usdz", "0" * 64, cache_dir=tmp_path / "cache")


def _worker_fetch(url: str, digest: str, cache_dir: str, out_queue) -> None:
    """Child-process helper for cross-process ``flock`` serialization tests."""
    out = fetch(url, digest, cache_dir=cache_dir)
    out_queue.put(str(out))


def test_fetch_serializes_concurrent_processes_with_flock(tmp_path):
    """Concurrent processes fetching the same digest serialize on the lock file and download once."""
    payload = b"shared-peer-artifact-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    hits = 0
    hits_lock = threading.Lock()

    class SlowHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal hits
            with hits_lock:
                hits += 1
            time.sleep(0.15)
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cache = tmp_path / "cache"
    url = f"http://127.0.0.1:{server.server_port}/bundle.tar.gz"
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_worker_fetch, args=(url, digest, str(cache), queue)) for _ in range(3)]
    try:
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=15.0)
            assert p.exitcode == 0
        paths = [queue.get(timeout=2.0) for _ in procs]
    finally:
        server.shutdown()
        server.server_close()

    expected = str(cache / digest / "bundle.tar.gz")
    assert paths == [expected, expected, expected]
    assert hits == 1
    assert list((cache / digest).glob(".*.lock"))
    assert not list(cache.rglob("*.tmp"))


def test_fetch_supports_long_filenames_near_name_max(tmp_path):
    """Auxiliary lock and temp names stay bounded so a 240-byte destination filename succeeds without ENAMETOOLONG."""
    src, digest = _make(tmp_path, b"long-name-payload")
    long_name = "a" * 235 + ".usdz"
    out = fetch(src.as_uri(), digest, cache_dir=tmp_path / "cache", filename=long_name)
    assert out.name == long_name and out.read_bytes() == b"long-name-payload"


def test_fetch_cleans_up_temp_file_on_hash_mismatch(tmp_path):
    """A failed hash verification removes the temporary ``.tmp`` file and leaves no cached artifact."""
    src, _ = _make(tmp_path, b"corrupted-bytes")
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="hash mismatch"):
        fetch(src.as_uri(), "f" * 64, cache_dir=cache)

    assert not list(cache.rglob("*.tmp"))
    assert not list(cache.rglob("*.usdz"))


def test_fetch_offline_cache_hit_and_s3_credentials_hook(tmp_path, monkeypatch, bucket):
    """``credentials`` runs once on an ``s3://`` cache miss and never runs on a later cache hit."""
    data = b"private-peer-binary"
    digest = hashlib.sha256(data).hexdigest()
    bucket["bkt/peers/tool.bin"] = data
    monkeypatch.delenv("AWS_ACCESS_KEY_ID")
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY")
    calls: list[int] = []

    def creds() -> dict[str, str]:
        calls.append(1)
        return {"aws_access_key_id": "test-key", "aws_secret_access_key": "test-secret"}

    cache = tmp_path / "cache"
    url = "s3://bkt/peers/tool.bin"
    first = fetch(url, digest, cache_dir=cache, credentials=creds)
    bucket.clear()  # offline: origin removed after first fetch
    second = fetch(url, digest, cache_dir=cache, credentials=creds)

    assert first == second
    assert second.read_bytes() == data
    assert calls == [1]


def test_fetch_rejects_path_escaping_filename_and_sha256(tmp_path):
    """Absolute or path-traversing ``filename`` or ``sha256`` raises ``ValueError`` without touching disk."""
    src, digest = _make(tmp_path, b"safe-payload")
    cache = tmp_path / "cache"
    outside = tmp_path / "outside.bin"

    for bad_name in (str(outside), "../escape.bin", "sub/nested.bin", "..", ".", ""):
        with pytest.raises(ValueError, match="invalid cache filename"):
            fetch(src.as_uri(), digest, cache_dir=cache, filename=bad_name)
    for bad_sha in ("../escape", "/abs", "a/b", "..", "."):
        with pytest.raises(ValueError, match="invalid asset sha256"):
            fetch(src.as_uri(), bad_sha, cache_dir=cache)

    assert not outside.exists()
    assert not cache.exists()


def test_hosted_url_supports_github_release_bases():
    """``hosted_url`` maps ``github://owner/repo/releases/<tag>`` bases to flat release asset filenames."""
    assert (
        hosted_url("github://acme/assets/releases/v1.2.3", "usd/vehicles", "quad", "abc")
        == "github://acme/assets/releases/v1.2.3/quad-abc.usdz"
    )
    assert (
        hosted_url("github://acme/assets/releases/v1.2.3/", "usd/layers", "pod", "def")
        == "github://acme/assets/releases/v1.2.3/pod-def.usdz"
    )


def test_parse_github_url_handles_nested_tags_and_rejects_malformed_urls():
    """``_parse_github_url`` parses standard and slash-containing tags and rejects malformed strings."""
    from nexus_uav._src.assets.resolver import _parse_github_url

    assert _parse_github_url("github://acme/drones/releases/v1.0/quad.usdz") == (
        "acme",
        "drones",
        "v1.0",
        "quad.usdz",
    )
    assert _parse_github_url("github://acme/drones/releases/release/2026/quad.usdz") == (
        "acme",
        "drones",
        "release/2026",
        "quad.usdz",
    )
    for bad in (
        "https://github.com/acme/drones/releases/v1/quad.usdz",
        "github://acme/drones/tags/v1/quad.usdz",
        "github://acme/drones/releases/v1",
        "github:///drones/releases/v1/quad.usdz",
    ):
        with pytest.raises(ValueError, match="invalid github://"):
            _parse_github_url(bad)


def test_github_release_fetch_authenticates_strips_auth_on_redirect_verifies_and_caches(tmp_path, monkeypatch):
    """A ``github://`` fetch queries the GitHub Releases API, strips auth on cross-origin redirect,
    verifies sha256, and serves later fetches from the content-addressed cache with zero requests.
    """
    import json

    payload = b"private-github-release-usdz-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    api_requests: list[tuple[str, str | None, str | None]] = []
    cdn_requests: list[tuple[str, str | None, str | None]] = []

    class CdnHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            cdn_requests.append(
                (self.path, self.headers.get("Authorization"), self.headers.get("X-GitHub-Api-Version"))
            )
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    cdn_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), CdnHandler)
    cdn_port = cdn_server.server_port

    class ApiHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            api_requests.append((self.path, self.headers.get("Authorization"), self.headers.get("Accept")))
            if self.headers.get("Authorization") != "Bearer secret-gh-token":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/repos/acme/assets/releases/tags/v2.0":
                body = json.dumps(
                    {
                        "assets": [
                            {
                                "name": "quad-v2.usdz",
                                "url": f"http://127.0.0.1:{api_server.server_port}/repos/acme/assets/releases/assets/42",
                            }
                        ]
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/repos/acme/assets/releases/assets/42":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{cdn_port}/signed/quad-v2.usdz")
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    api_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ApiHandler)
    threading.Thread(target=cdn_server.serve_forever, daemon=True).start()
    threading.Thread(target=api_server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("NEXUS_GITHUB_API_URL", f"http://127.0.0.1:{api_server.server_port}")
        monkeypatch.setenv("NEXUS_GITHUB_TOKEN", "secret-gh-token")
        cache = tmp_path / "cache"
        url = "github://acme/assets/releases/v2.0/quad-v2.usdz"

        first = fetch(url, digest, cache_dir=cache)
        assert first.read_bytes() == payload
        assert first == cache / digest / "quad-v2.usdz"
        assert api_requests == [
            ("/repos/acme/assets/releases/tags/v2.0", "Bearer secret-gh-token", "application/vnd.github+json"),
            ("/repos/acme/assets/releases/assets/42", "Bearer secret-gh-token", "application/octet-stream"),
        ]
        # Cross-origin 302 redirect (different port) must strip Authorization and X-GitHub-Api-Version.
        assert cdn_requests == [("/signed/quad-v2.usdz", None, None)]

        # Second fetch hits the content-addressed cache with zero API or host requests and no token required.
        monkeypatch.delenv("NEXUS_GITHUB_TOKEN")
        second = fetch(url, digest, cache_dir=cache)
        assert second == first
        assert len(api_requests) == 2 and len(cdn_requests) == 1
    finally:
        api_server.shutdown()
        api_server.server_close()
        cdn_server.shutdown()
        cdn_server.server_close()


def test_github_token_resolution_chain_and_plugin_auth(monkeypatch):
    """GitHub token resolution follows plugin auth -> ``NEXUS_GITHUB_TOKEN`` -> ``GH_TOKEN`` ->
    ``GITHUB_TOKEN`` -> ``gh auth token`` -> ``git credential fill``.
    """
    import subprocess

    from nexus_uav._src.assets.resolver import _resolve_github_token

    for var in ("NEXUS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    url = "github://acme/assets/releases/v1.0/a.usdz"

    # 1. Plugin auth callable beats environment variables (supports raw str, {"token": str}, or None fallback).
    monkeypatch.setenv("NEXUS_GITHUB_TOKEN", "env-nexus")
    assert _resolve_github_token(url, lambda: "plugin-str") == "plugin-str"
    assert _resolve_github_token(url, lambda: {"token": "plugin-dict"}) == "plugin-dict"
    assert _resolve_github_token(url, lambda: None) == "env-nexus"

    # Unusable non-None return values from plugin github auth fail loudly instead of falling through to env.
    from nexus_uav._src.core.errors import AssetError

    def _bad_empty():
        return ""

    def _bad_dict():
        return {"access_token": "wrong-key"}

    def _bad_int():
        return 123

    for bad_cb in (_bad_empty, _bad_dict, _bad_int):
        with pytest.raises(AssetError, match=rf"{bad_cb.__qualname__}.*unusable"):
            _resolve_github_token(url, bad_cb)

    # 2. NEXUS_GITHUB_TOKEN > GH_TOKEN > GITHUB_TOKEN.
    monkeypatch.setenv("GH_TOKEN", "env-gh")
    monkeypatch.setenv("GITHUB_TOKEN", "env-github")
    assert _resolve_github_token(url) == "env-nexus"
    monkeypatch.delenv("NEXUS_GITHUB_TOKEN")
    assert _resolve_github_token(url) == "env-gh"
    monkeypatch.delenv("GH_TOKEN")
    assert _resolve_github_token(url) == "env-github"
    monkeypatch.delenv("GITHUB_TOKEN")

    # 3. `gh auth token` subprocess fallback.
    def _gh_ok(cmd, **_kw):
        if cmd[:3] == ["gh", "auth", "token"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="from-gh-cli\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _gh_ok)
    assert _resolve_github_token(url) == "from-gh-cli"

    # 4. `git credential fill` fallback when `gh` is unavailable.
    def _git_ok(cmd, **_kw):
        if cmd[:3] == ["gh", "auth", "token"]:
            raise FileNotFoundError("gh")
        if cmd[:3] == ["git", "credential", "fill"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="protocol=https\nhost=github.com\nusername=x\npassword=from-git-cred\n\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _git_ok)
    assert _resolve_github_token(url) == "from-git-cred"

    # 5. Raises RuntimeError naming the URL and auth options when no source supplies a token.
    def _all_missing(cmd, **_kw):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(subprocess, "run", _all_missing)
    with pytest.raises(RuntimeError, match=r"NEXUS_GITHUB_TOKEN.*gh auth login"):
        _resolve_github_token(url)


def test_github_release_fetch_errors_for_unauthenticated_404_missing_asset_and_sha_mismatch(tmp_path, monkeypatch):
    """``github://`` fails with actionable errors on missing auth, 404 release, missing asset, and hash mismatch."""
    import json
    import subprocess

    for var in ("NEXUS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_kw: (_ for _ in ()).throw(FileNotFoundError(cmd[0])))

    url = "github://acme/assets/releases/v1.0/missing.usdz"
    with pytest.raises(RuntimeError) as unauth:
        fetch(url, "0" * 64, cache_dir=tmp_path / "cache-unauth")
    assert all(s in str(unauth.value) for s in (url, "NEXUS_GITHUB_TOKEN", "gh auth login"))

    class ErrorApiHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/repos/acme/assets/releases/tags/v404":
                self.send_response(404)
                self.end_headers()
                return
            if self.path == "/repos/acme/assets/releases/tags/v403":
                self.send_response(403)
                self.end_headers()
                return
            if self.path == "/repos/acme/assets/releases/tags/v1.0":
                body = json.dumps(
                    {
                        "assets": [
                            {
                                "name": "other.usdz",
                                "url": f"http://127.0.0.1:{server.server_port}/repos/acme/assets/releases/assets/9",
                            }
                        ]
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/repos/acme/assets/releases/assets/9":
                data = b"actual-bytes"
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ErrorApiHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("NEXUS_GITHUB_API_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("NEXUS_GITHUB_TOKEN", "tok")

        with pytest.raises(RuntimeError, match=r"404.*v404"):
            fetch("github://acme/assets/releases/v404/a.usdz", "0" * 64, cache_dir=tmp_path / "c1")
        with pytest.raises(RuntimeError, match=r"GitHub rejected authentication \(HTTP 403\)"):
            fetch("github://acme/assets/releases/v403/a.usdz", "0" * 64, cache_dir=tmp_path / "c2")
        with pytest.raises(RuntimeError, match=r"missing\.usdz.*other\.usdz"):
            fetch("github://acme/assets/releases/v1.0/missing.usdz", "0" * 64, cache_dir=tmp_path / "c3")
        cache_bad = tmp_path / "c4"
        with pytest.raises(ValueError, match="hash mismatch"):
            fetch("github://acme/assets/releases/v1.0/other.usdz", "f" * 64, cache_dir=cache_bad)
        assert not list(cache_bad.rglob("*.tmp"))
        assert not list(cache_bad.rglob("*.usdz"))
    finally:
        server.shutdown()
        server.server_close()


def test_stack_layers_mounts_reusable_payload_across_distinct_vehicle_root_prims(tmp_path):
    """OpenUSD Payload References mount one physical payload Universal Scene Description (USD) file onto a
    named mount prim across vehicles with distinct root prims, preserve prim types and transforms, and obey
    LIVRPS overrides.
    """
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    payload_usd = tmp_path / "thermal_pod.usda"
    payload_usd.write_text(
        '#usda 1.0\n(\n    defaultPrim = "ThermalPod"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n\n'
        'def Xform "ThermalPod"\n{\n'
        "    double3 xformOp:translate = (0, 0, -0.05)\n"
        '    uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        '    def Camera "ThermalCam" (\n        prepend apiSchemas = ["NexusThermalCameraAPI"]\n    )\n'
        "    {\n        int nexus:width = 320\n        int nexus:height = 240\n        float nexus:rate = 15\n    }\n"
        "}\n"
    )
    payload_sha = sha256_file(payload_usd)

    veh_a = tmp_path / "quad.usda"
    veh_a.write_text(
        '#usda 1.0\n(\n    defaultPrim = "quad"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n\n'
        'def Xform "quad"\n{\n'
        '    def Xform "body_frd"\n    {\n'
        '        def Xform "PayloadMount"\n        {\n'
        "            double3 xformOp:translate = (0.1, 0, -0.1)\n"
        '            uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "        }\n    }\n}\n"
    )
    veh_b = tmp_path / "heavy_hex.usda"
    veh_b.write_text(
        '#usda 1.0\n(\n    defaultPrim = "heavy_hex"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n\n'
        'def Xform "heavy_hex"\n{\n'
        '    def Scope "Geometry"\n    {\n'
        '        def Xform "Chassis"\n        {\n'
        '            def Xform "PayloadMount"\n            {\n'
        "                double3 xformOp:translate = (0.2, 0.05, -0.2)\n"
        '                uniform token[] xformOpOrder = ["xformOp:translate"]\n'
        "            }\n        }\n    }\n}\n"
    )

    # Stronger sublayer override preceding the mounted payload overrides width on vehicle A.
    override_usd = tmp_path / "override_rate.usda"
    override_usd.write_text(
        '#usda 1.0\n\nover "quad"\n{\n    over "body_frd"\n    {\n        over "PayloadMount"\n        {\n'
        '            over "ThermalPod"\n            {\n                over "ThermalCam"\n                {\n'
        "                    int nexus:width = 640\n"
        "                }\n            }\n        }\n    }\n}\n"
    )

    cache = tmp_path / "cache"
    composed_a = stack_layers(
        [
            StageLayer(path=override_usd, sha256=sha256_file(override_usd)),
            StageLayer(path=payload_usd, sha256=payload_sha, mount="PayloadMount"),
        ],
        veh_a,
        sha256_file(veh_a),
        cache_dir=cache,
    )
    composed_b = stack_layers(
        [StageLayer(path=payload_usd, sha256=payload_sha, mount="PayloadMount")],
        veh_b,
        sha256_file(veh_b),
        cache_dir=cache,
    )

    stage_a = Usd.Stage.Open(str(composed_a))
    cam_a = stage_a.GetPrimAtPath("/quad/body_frd/PayloadMount/ThermalPod/ThermalCam")
    assert cam_a.IsValid() and cam_a.GetTypeName() == "Camera"
    assert "NexusThermalCameraAPI" in cam_a.GetAppliedSchemas()
    assert cam_a.GetAttribute("nexus:width").Get() == 640
    assert cam_a.GetAttribute("nexus:height").Get() == 240
    t_a = UsdGeom.XformCache().GetLocalToWorldTransform(cam_a).ExtractTranslation()
    assert tuple(t_a) == pytest.approx((0.1, 0.0, -0.15))

    stage_b = Usd.Stage.Open(str(composed_b))
    cam_b = stage_b.GetPrimAtPath("/heavy_hex/Geometry/Chassis/PayloadMount/ThermalPod/ThermalCam")
    assert cam_b.IsValid() and cam_b.GetTypeName() == "Camera"
    assert cam_b.GetAttribute("nexus:width").Get() == 320
    t_b = UsdGeom.XformCache().GetLocalToWorldTransform(cam_b).ExtractTranslation()
    assert tuple(t_b) == pytest.approx((0.2, 0.05, -0.25))


def test_stack_layers_payload_reference_bare_sensor_prim_override_and_errors(tmp_path):
    """Payload Reference mounting supports bare typed prims, explicit ``prim`` targets, cascaded mounts,
    and clear errors on missing/ambiguous mounts or missing ``defaultPrim``.
    """
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    # Bare Camera as defaultPrim inherits Camera type via untyped `def`.
    bare_cam = tmp_path / "fpv.usda"
    bare_cam.write_text(
        '#usda 1.0\n(\n    defaultPrim = "FpvCam"\n)\n\n'
        'def Camera "FpvCam" (\n    prepend apiSchemas = ["NexusCameraAPI"]\n)\n'
        "{\n    int nexus:width = 160\n}\n"
    )
    # Multi-prim file with no defaultPrim requires explicit `prim`.
    no_default = tmp_path / "multi.usda"
    no_default.write_text(
        '#usda 1.0\n\ndef Xform "Root"\n{\n    def Xform "Accessory"\n    {\n        def Xform "SubMount" {}\n    }\n}\n'
    )
    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\n\ndef Xform "veh"\n{\n    def Xform "body_frd" {}\n}\n')
    cache = tmp_path / "cache"

    # Cascaded mount: first mount `Accessory` (introducing `SubMount`) onto `body_frd`, then mount `FpvCam` onto `SubMount`.
    composed = stack_layers(
        [
            StageLayer(path=bare_cam, sha256=sha256_file(bare_cam), mount="SubMount"),
            StageLayer(path=no_default, sha256=sha256_file(no_default), mount="body_frd", prim="/Root/Accessory"),
        ],
        veh,
        sha256_file(veh),
        cache_dir=cache,
    )
    stage = Usd.Stage.Open(str(composed))
    cam = stage.GetPrimAtPath("/veh/body_frd/Accessory/SubMount/FpvCam")
    assert cam.IsValid() and cam.GetTypeName() == "Camera" and cam.GetAttribute("nexus:width").Get() == 160

    # Missing mount prim raises ValueError.
    with pytest.raises(ValueError, match=r"mount prim 'NoSuchMount' not found"):
        stack_layers(
            [StageLayer(path=bare_cam, sha256=sha256_file(bare_cam), mount="NoSuchMount")],
            veh,
            sha256_file(veh),
            cache_dir=cache,
        )

    # Missing defaultPrim without explicit `prim` raises ValueError.
    with pytest.raises(ValueError, match="no defaultPrim"):
        stack_layers(
            [StageLayer(path=no_default, sha256=sha256_file(no_default), mount="body_frd")],
            veh,
            sha256_file(veh),
            cache_dir=cache,
        )

    # Ambiguous bare mount name raises ValueError listing candidate paths.
    dup_veh = tmp_path / "dup.usda"
    dup_veh.write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n\n'
        'def Xform "veh"\n{\n'
        '    def Xform "Left"\n    {\n        def Xform "Mount"\n        {\n        }\n    }\n'
        '    def Xform "Right"\n    {\n        def Xform "Mount"\n        {\n        }\n    }\n'
        "}\n"
    )
    with pytest.raises(ValueError, match=r"ambiguous.*/veh/Left/Mount.*/veh/Right/Mount"):
        stack_layers(
            [StageLayer(path=bare_cam, sha256=sha256_file(bare_cam), mount="Mount")],
            dup_veh,
            sha256_file(dup_veh),
            cache_dir=cache,
        )

    # Stale defaultPrim that doesn't exist on the payload stage raises ValueError.
    stale_default = tmp_path / "stale_default.usda"
    stale_default.write_text('#usda 1.0\n(\n    defaultPrim = "Ghost"\n)\n\ndef Xform "Real"\n{\n}\n')
    with pytest.raises(ValueError, match=r"defaultPrim 'Ghost'"):
        stack_layers(
            [StageLayer(path=stale_default, sha256=sha256_file(stale_default), mount="body_frd")],
            veh,
            sha256_file(veh),
            cache_dir=cache,
        )


def test_mount_wrapper_cache_isolates_identical_entry_files_with_distinct_siblings_and_stage_hash_is_location_independent(
    tmp_path,
):
    """Matching payload entry files in two worktrees with distinct sibling files get distinct mount
    wrapper cache directories; ``stage_hash`` matches across distinct caches and reflects in-place edits.
    """
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers, stage_hash

    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "PayloadMount" {}\n}\n')
    veh_sha = sha256_file(veh)

    pod_text = (
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod" (\n    prepend references = @./mesh.usda@\n)\n{\n}\n'
    )
    wt1, wt2 = tmp_path / "wt1", tmp_path / "wt2"
    wt1.mkdir()
    wt2.mkdir()
    (wt1 / "pod.usda").write_text(pod_text)
    (wt2 / "pod.usda").write_text(pod_text)
    (wt1 / "mesh.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "Mesh"\n)\ndef Xform "Mesh"\n{\n    custom int v = 1\n}\n'
    )
    (wt2 / "mesh.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "Mesh"\n)\ndef Xform "Mesh"\n{\n    custom int v = 2\n}\n'
    )

    shared_cache = tmp_path / "shared_cache"
    comp1 = stack_layers(
        [StageLayer(path=wt1 / "pod.usda", sha256=sha256_file(wt1 / "pod.usda"), mount="PayloadMount")],
        veh,
        veh_sha,
        cache_dir=shared_cache,
    )
    comp2 = stack_layers(
        [StageLayer(path=wt2 / "pod.usda", sha256=sha256_file(wt2 / "pod.usda"), mount="PayloadMount")],
        veh,
        veh_sha,
        cache_dir=shared_cache,
    )
    assert comp1.parent != comp2.parent
    assert Usd.Stage.Open(str(comp1)).GetAttributeAtPath("/veh/PayloadMount/Pod.v").Get() == 1
    assert Usd.Stage.Open(str(comp2)).GetAttributeAtPath("/veh/PayloadMount/Pod.v").Get() == 2

    # Same mounted payload composed into two separate cache directories yields the same stage_hash.
    cache_a, cache_b = tmp_path / "cache_a", tmp_path / "cache_b"
    out_a = stack_layers(
        [StageLayer(path=wt1 / "pod.usda", sha256=sha256_file(wt1 / "pod.usda"), mount="PayloadMount")],
        veh,
        veh_sha,
        cache_dir=cache_a,
    )
    out_b = stack_layers(
        [StageLayer(path=wt1 / "pod.usda", sha256=sha256_file(wt1 / "pod.usda"), mount="PayloadMount")],
        veh,
        veh_sha,
        cache_dir=cache_b,
    )
    h_a = stage_hash(out_a)
    assert h_a == stage_hash(out_b)
    assert h_a != stage_hash(comp2)

    # Editing the local referenced sibling in place changes stage_hash immediately.
    (wt1 / "mesh.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "Mesh"\n)\ndef Xform "Mesh"\n{\n    custom int v = 99\n}\n'
    )
    assert stage_hash(out_a) != h_a


def test_variant_spec_dependencies_update_hashes_receipts_and_wrapper_cache_keys(tmp_path):
    """Dependencies referenced inside a USD ``variantSet`` update ``local_usd_dependencies`` and cache keys."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import StageLayer, local_usd_dependencies, stack_layers

    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    variant_payload = tmp_path / "var_payload.usda"
    variant_payload.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Opt"\n)\ndef Xform "Opt"\n{\n    custom int rev = 1\n}\n'
    )
    pod = tmp_path / "pod.usda"
    pod.write_text(
        "#usda 1.0\n"
        "(\n"
        '    defaultPrim = "Pod"\n'
        ")\n"
        'def Xform "Pod" (\n'
        '    variants = { string mode = "opt" }\n'
        '    prepend variantSets = "mode"\n'
        ")\n"
        "{\n"
        '    variantSet "mode" = {\n'
        '        "opt" (\n'
        "            prepend payload = @./var_payload.usda@\n"
        "        ) {}\n"
        "    }\n"
        "}\n"
    )
    deps_before = local_usd_dependencies(pod)
    assert "var_payload.usda" in deps_before
    cache = tmp_path / "cache"
    out1 = stack_layers([StageLayer(path=pod, sha256=sha256_file(pod), mount="Mount")], veh, sha256_file(veh), cache)

    variant_payload.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Opt"\n)\ndef Xform "Opt"\n{\n    custom int rev = 2\n}\n'
    )
    deps_after = local_usd_dependencies(pod)
    assert deps_after["var_payload.usda"] != deps_before["var_payload.usda"]
    out2 = stack_layers([StageLayer(path=pod, sha256=sha256_file(pod), mount="Mount")], veh, sha256_file(veh), cache)
    assert out2.parent != out1.parent


def test_ar_search_path_dependencies_captured_in_hashes_and_cache_keys(tmp_path):
    """Bare references resolved through OpenUSD ``Ar`` search paths enter ``local_usd_dependencies`` and cache keys."""
    pytest.importorskip("pxr")
    from pxr import Ar

    from nexus_uav._src.assets.resolver import StageLayer, local_usd_dependencies, stack_layers

    search_dir = tmp_path / "search_root"
    search_dir.mkdir()
    shared = search_dir / "shared.usda"
    shared.write_text('#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared"\n{\n    custom int rev = 1\n}\n')
    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    pod = tmp_path / "pod.usda"
    pod.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod" (\n    prepend references = @shared.usda@\n)\n{}\n'
    )

    ctx = Ar.DefaultResolverContext([str(search_dir)])
    cache = tmp_path / "cache"
    with Ar.ResolverContextBinder(ctx):
        deps1 = local_usd_dependencies(pod)
        assert "search_root/shared.usda" in deps1
        out1 = stack_layers(
            [StageLayer(path=pod, sha256=sha256_file(pod), mount="Mount")], veh, sha256_file(veh), cache
        )
        shared.write_text(
            '#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared"\n{\n    custom int rev = 2\n}\n'
        )
        deps2 = local_usd_dependencies(pod)
        assert deps2["search_root/shared.usda"] != deps1["search_root/shared.usda"]
        out2 = stack_layers(
            [StageLayer(path=pod, sha256=sha256_file(pod), mount="Mount")], veh, sha256_file(veh), cache
        )
        assert out2.parent != out1.parent


def test_asset_valued_usd_attributes_captured_in_dependencies_materialization_and_run_files(tmp_path):
    """Local ``asset`` and ``asset[]`` attributes enter ``local_usd_dependencies``, receipts, and ``run_files``."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import local_usd_dependencies
    from nexus_uav._src.config.catalog import _materialize_asset, load_catalog
    from nexus_uav._src.peers.files import run_files

    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"weights-v1")
    table = tmp_path / "table.bin"
    table.write_bytes(b"table-v1")
    sample_asset = tmp_path / "anim.bin"
    sample_asset.write_bytes(b"anim-v1")
    overlay = tmp_path / "policy.usda"
    overlay.write_text(
        "#usda 1.0\n"
        'def Xform "Root"\n'
        "{\n"
        "    asset nexus:weights = @./weights.pt@\n"
        "    asset[] nexus:tables = [@./table.bin@]\n"
        "    asset nexus:anim.timeSamples = {\n"
        "        0: @./anim.bin@,\n"
        "    }\n"
        "}\n"
    )
    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text("layers:\n  policy:\n    usd: { path: policy.usda }\n")

    deps_before = local_usd_dependencies(overlay)
    assert set(deps_before) == {"weights.pt", "table.bin", "anim.bin"}

    cat = load_catalog(cat_file)
    ref = cat.layers["policy"].to_ref()
    assert ref.dependencies == deps_before
    assert _materialize_asset(ref) == overlay.resolve()

    staged = run_files(overlay)
    assert str(weights.resolve()) in staged
    assert str(table.resolve()) in staged
    assert str(sample_asset.resolve()) in staged

    weights.write_bytes(b"weights-v2")
    deps_after = local_usd_dependencies(overlay)
    assert deps_after["weights.pt"] != deps_before["weights.pt"]
    with pytest.raises(ValueError, match="asset dependency hash mismatch"):
        _materialize_asset(ref)


def test_stack_layers_with_relative_cache_dir_loads_mounted_payload(tmp_path, monkeypatch):
    """A relative ``cache_dir`` such as ``../cache`` writes absolute wrapper paths so mounted payloads load cleanly."""
    pytest.importorskip("pxr")
    from pathlib import Path

    from pxr import Usd

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    work = tmp_path / "workdir"
    work.mkdir()
    veh = work / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    pod = work / "pod.usda"
    pod.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod"\n{\n    custom int loaded = 7\n}\n')
    monkeypatch.chdir(work)
    composed = stack_layers(
        [StageLayer(path=Path("pod.usda"), sha256=sha256_file(pod), mount="Mount")],
        Path("veh.usda"),
        sha256_file(veh),
        cache_dir="../rel_cache",
    )
    assert composed.is_absolute()
    stage = Usd.Stage.Open(str(composed))
    prim = stage.GetPrimAtPath("/veh/Mount/Pod")
    assert prim.IsValid()
    assert prim.GetAttribute("loaded").Get() == 7


def test_stage_hash_preserves_usdz_package_member_selectors(tmp_path):
    """Two payloads referencing distinct members of one ``.usdz`` archive produce distinct ``stage_hash`` values."""
    pytest.importorskip("pxr")
    import zipfile

    from nexus_uav._src.assets.resolver import stage_hash

    usdz = tmp_path / "components.usdz"
    with zipfile.ZipFile(usdz, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("left.usda", '#usda 1.0\n(\n    defaultPrim = "Left"\n)\ndef Xform "Left" {}\n')
        zf.writestr("right.usda", '#usda 1.0\n(\n    defaultPrim = "Right"\n)\ndef Xform "Right" {}\n')
    left_ref = tmp_path / "mount_left.usda"
    left_ref.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Root"\n)\ndef Xform "Root" (\n'
        "    prepend references = @./components.usdz[left.usda]@\n)\n{}\n"
    )
    right_ref = tmp_path / "mount_right.usda"
    right_ref.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Root"\n)\ndef Xform "Root" (\n'
        "    prepend references = @./components.usdz[right.usda]@\n)\n{}\n"
    )
    assert stage_hash(left_ref) != stage_hash(right_ref)


def test_local_usd_dependencies_preserves_unsaved_open_sdf_layer_and_ignores_value_block(tmp_path):
    """Dependency collection reads via ``OpenAsAnonymous`` without clobbering open layers and ignores ``Sdf.ValueBlock``."""
    pytest.importorskip("pxr")
    from pxr import Sdf

    from nexus_uav._src.assets.resolver import local_usd_dependencies
    from nexus_uav._src.config.catalog import load_catalog

    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"weights-payload")
    overlay = tmp_path / "overlay.usda"
    overlay.write_text(
        "#usda 1.0\n"
        'def Xform "Root"\n'
        "{\n"
        "    asset inputs:file = None\n"
        "    asset nexus:weights = @./weights.pt@\n"
        "    custom int draft = 1\n"
        "}\n"
    )
    cat_path = tmp_path / "nexus.catalog.yaml"
    cat_path.write_text("layers:\n  ov:\n    usd: { path: overlay.usda }\n")

    open_layer = Sdf.Layer.FindOrOpen(str(overlay))
    assert open_layer is not None
    open_layer.GetAttributeAtPath("/Root.draft").default = 42

    deps = local_usd_dependencies(overlay)
    assert deps == {"weights.pt": sha256_file(weights)}
    assert open_layer.GetAttributeAtPath("/Root.draft").default == 42

    loaded = load_catalog(cat_path)
    assert loaded.layers["ov"].usd.dependencies == deps
    assert open_layer.GetAttributeAtPath("/Root.draft").default == 42


def test_stack_layers_rejects_colliding_mounted_payload_child_paths(tmp_path):
    """Mounting two payloads with the same ``defaultPrim`` onto one mount prim fails loudly."""
    pytest.importorskip("pxr")
    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    pod_a = tmp_path / "pod_a.usda"
    pod_a.write_text('#usda 1.0\n(\n    defaultPrim = "Payload"\n)\ndef Xform "Payload"\n{\n    custom int id = 1\n}\n')
    pod_b = tmp_path / "pod_b.usda"
    pod_b.write_text('#usda 1.0\n(\n    defaultPrim = "Payload"\n)\ndef Xform "Payload"\n{\n    custom int id = 2\n}\n')

    with pytest.raises(ValueError, match=r"/veh/Mount/Payload.*already exists"):
        stack_layers(
            [
                StageLayer(path=pod_a, sha256=sha256_file(pod_a), mount="Mount"),
                StageLayer(path=pod_b, sha256=sha256_file(pod_b), mount="Mount"),
            ],
            veh,
            sha256_file(veh),
            cache_dir=tmp_path / "cache",
        )


def test_stage_hash_and_payload_composition_preserve_unsaved_open_sdf_layers(tmp_path):
    """``stage_hash()`` and payload mounting read on-disk content without discarding unsaved edits on open ``Sdf.Layer`` objects."""
    pytest.importorskip("pxr")
    from pxr import Sdf

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers, stage_hash

    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    sub = tmp_path / "pod_sub.usda"
    sub.write_text('#usda 1.0\ndef Xform "Pod"\n{\n    custom int sub_v = 1\n}\n')
    pod = tmp_path / "pod.usda"
    pod.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n    subLayers = [@./pod_sub.usda@]\n)\n'
        'def Xform "Pod"\n{\n    custom int draft = 1\n}\n'
    )

    h_clean = stage_hash(pod)
    open_pod = Sdf.Layer.FindOrOpen(str(pod))
    open_sub = Sdf.Layer.FindOrOpen(str(sub))
    open_veh = Sdf.Layer.FindOrOpen(str(veh))
    assert open_pod is not None and open_sub is not None and open_veh is not None
    open_pod.GetAttributeAtPath("/Pod.draft").default = 42
    open_sub.GetAttributeAtPath("/Pod.sub_v").default = 99
    open_veh.comment = "unsaved-veh-edit"

    assert stage_hash(pod) == h_clean
    composed = stack_layers(
        [StageLayer(path=pod, sha256=sha256_file(pod), mount="Mount")],
        veh,
        sha256_file(veh),
        cache_dir=tmp_path / "cache",
    )
    assert stage_hash(composed)
    assert open_pod.GetAttributeAtPath("/Pod.draft").default == 42
    assert open_sub.GetAttributeAtPath("/Pod.sub_v").default == 99
    assert open_veh.comment == "unsaved-veh-edit"

    # Editing on disk changes stage_hash while keeping unsaved in-memory opinions intact.
    sub.write_text('#usda 1.0\ndef Xform "Pod"\n{\n    custom int sub_v = 2\n}\n')
    assert stage_hash(pod) != h_clean
    assert open_sub.GetAttributeAtPath("/Pod.sub_v").default == 99


def test_collect_local_usd_dependencies_resolves_root_anchored_search_paths_from_other_cwd(tmp_path, monkeypatch):
    """Nested sublayers referencing bare root-directory assets resolve from any working directory."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import local_usd_dependencies
    from nexus_uav._src.config.catalog import _materialize_asset, load_catalog
    from nexus_uav._src.peers.files import run_files

    vehicles_dir = tmp_path / "vehicles"
    parts_dir = vehicles_dir / "parts"
    other_cwd = tmp_path / "other_cwd"
    parts_dir.mkdir(parents=True)
    other_cwd.mkdir()

    shared = vehicles_dir / "shared.usda"
    shared.write_text('#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared"\n{\n    custom int v = 1\n}\n')
    body = parts_dir / "body.usda"
    body.write_text(
        '#usda 1.0\ndef Xform "veh"\n{\n    def Xform "Part" (\n        prepend references = @shared.usda@\n    )\n    {}\n}\n'
    )
    root = vehicles_dir / "root.usda"
    root.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n    subLayers = [@./parts/body.usda@]\n)\n')
    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text("vehicles:\n  v:\n    usd: { path: vehicles/root.usda }\n")

    monkeypatch.chdir(other_cwd)
    deps = local_usd_dependencies(root)
    assert "parts/body.usda" in deps
    assert "shared.usda" in deps
    assert str(shared.resolve()) in run_files(root)

    cat = load_catalog(cat_file)
    ref = cat.vehicles["v"].usd
    assert ref is not None
    assert "shared.usda" in ref.dependencies

    shared.write_text('#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared"\n{\n    custom int v = 2\n}\n')
    with pytest.raises(ValueError, match="asset dependency hash mismatch"):
        _materialize_asset(ref)


def test_resolve_mount_prim_rejects_inactive_mount_and_inactive_ancestor(tmp_path):
    """Absolute, relative, and bare mount targets fail when the mount prim or any ancestor is inactive."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    veh = tmp_path / "veh.usda"
    veh.write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n{\n'
        '    def Xform "body"\n    {\n'
        '        def Xform "InactiveMount" (\n            active = false\n        )\n        {}\n'
        "    }\n"
        '    def Xform "InactiveArm" (\n        active = false\n    )\n    {\n'
        '        def Xform "ChildMount"\n        {}\n'
        "    }\n"
        "}\n"
    )
    pod = tmp_path / "pod.usda"
    pod.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod"\n{\n}\n')
    veh_sha = sha256_file(veh)
    pod_sha = sha256_file(pod)
    cache = tmp_path / "cache"

    for mount in ("/veh/body/InactiveMount", "body/InactiveMount"):
        with pytest.raises(ValueError, match="inactive"):
            stack_layers([StageLayer(path=pod, sha256=pod_sha, mount=mount)], veh, veh_sha, cache_dir=cache)

    for mount in ("/veh/InactiveArm/ChildMount", "InactiveArm/ChildMount", "InactiveMount", "ChildMount"):
        with pytest.raises(ValueError, match=r"not found|inactive"):
            stack_layers([StageLayer(path=pod, sha256=pod_sha, mount=mount)], veh, veh_sha, cache_dir=cache)


def test_open_stage_and_build_from_launch_preserve_unsaved_open_sdf_layers(tmp_path, monkeypatch):
    """``open_stage()`` and ``build_from_launch()`` read on-disk snapshots without clobbering dirty open ``Sdf.Layer`` objects."""
    pytest.importorskip("pxr")
    pytest.importorskip("newton")
    from pathlib import Path

    from pxr import Sdf

    import nexus_uav._src.build.launch as launch_mod
    from nexus_uav._src.assets.resolver import StageLayer, stack_layers
    from nexus_uav._src.config import LaunchConfig
    from nexus_uav._src.usd.reader import open_stage
    from tests.usd import sensor_vehicle as sv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NEXUS_INSTANCE_LOCK_DIR", str(tmp_path / "instances"))

    veh_dir = tmp_path / "veh"
    veh_dir.mkdir()
    mount_stub = '    def Xform "Mount"\n    {\n    }\n'
    veh = Path(sv.vehicle(veh_dir, mount_stub))
    sub = tmp_path / "pod_sub.usda"
    sub.write_text('#usda 1.0\ndef Xform "Pod"\n{\n    custom int sub_v = 1\n}\n')
    pod = tmp_path / "pod.usda"
    pod.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n    subLayers = [@./pod_sub.usda@]\n)\n'
        'def Xform "Pod"\n{\n    custom int draft = 1\n}\n'
    )

    open_veh = Sdf.Layer.FindOrOpen(str(veh))
    open_pod = Sdf.Layer.FindOrOpen(str(pod))
    open_sub = Sdf.Layer.FindOrOpen(str(sub))
    assert open_veh is not None and open_pod is not None and open_sub is not None
    open_veh.comment = "unsaved-veh-comment"
    open_pod.GetAttributeAtPath("/Pod.draft").default = 42
    open_sub.GetAttributeAtPath("/Pod.sub_v").default = 99

    composed = stack_layers(
        [StageLayer(path=pod, sha256=sha256_file(pod), mount="Mount")],
        veh,
        sha256_file(veh),
        cache_dir=tmp_path / "cache",
    )
    opened = open_stage(composed)
    mounted_prim = opened.GetPrimAtPath("/vehicle/body/Mount/Pod")
    assert mounted_prim.IsValid()
    assert mounted_prim.GetAttribute("draft").Get() == 1
    assert mounted_prim.GetAttribute("sub_v").Get() == 1
    assert open_veh.comment == "unsaved-veh-comment"
    assert open_pod.GetAttributeAtPath("/Pod.draft").default == 42
    assert open_sub.GetAttributeAtPath("/Pod.sub_v").default == 99

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "nexus.catalog.yaml").write_text(
        "vehicles:\n"
        f"  v:\n    usd: {{ path: {str(veh)!r} }}\n"
        "layers:\n"
        f"  pod:\n    usd: {{ path: {str(pod)!r} }}\n    mount: Mount\n"
        "scenes:\n"
        f"  flat:\n    usd: {{ path: {sv.SCENE!r} }}\n"
    )
    monkeypatch.chdir(proj)
    loop = launch_mod.build_from_launch(
        LaunchConfig(vehicle="v", scene="flat", layers=["pod"], runtime={"device": "cpu"}),
        components=sv.components(),
        extra_components=[sv.Controller()],
        run_dir=tmp_path / "run_dirty",
    )
    loop.close()
    assert open_veh.comment == "unsaved-veh-comment"
    assert open_pod.GetAttributeAtPath("/Pod.draft").default == 42
    assert open_sub.GetAttributeAtPath("/Pod.sub_v").default == 99


def test_stacked_wrapper_preserves_source_search_paths_across_open_stage_and_run_files(tmp_path, monkeypatch):
    """Stacked cache wrappers keep original source search roots in ``open_stage()``, ``run_files()``, and ``stage_hash()``."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers, stage_hash
    from nexus_uav._src.peers.files import run_files
    from nexus_uav._src.usd.reader import open_stage

    vehicles_dir = tmp_path / "vehicles"
    parts_dir = vehicles_dir / "parts"
    layers_dir = tmp_path / "layers"
    other_cwd = tmp_path / "other_cwd"
    parts_dir.mkdir(parents=True)
    layers_dir.mkdir()
    other_cwd.mkdir()

    shared = vehicles_dir / "shared.usda"
    shared.write_text('#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared"\n{\n    custom int v = 7\n}\n')
    body = parts_dir / "body.usda"
    body.write_text(
        '#usda 1.0\ndef Xform "veh"\n{\n    def Xform "Part" (\n        prepend references = @shared.usda@\n    )\n    {}\n}\n'
    )
    root = vehicles_dir / "root.usda"
    root.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n    subLayers = [@./parts/body.usda@]\n)\n')
    override = layers_dir / "override.usda"
    override.write_text('#usda 1.0\nover "veh"\n{\n    custom int ov = 1\n}\n')

    monkeypatch.chdir(other_cwd)
    composed_a = stack_layers(
        [StageLayer(path=override, sha256=sha256_file(override))],
        root,
        sha256_file(root),
        cache_dir=tmp_path / "cache_a",
    )
    composed_b = stack_layers(
        [StageLayer(path=override, sha256=sha256_file(override))],
        root,
        sha256_file(root),
        cache_dir=tmp_path / "cache_b",
    )

    stage = open_stage(composed_a)
    assert stage.GetPrimAtPath("/veh").GetAttribute("ov").Get() == 1
    part = stage.GetPrimAtPath("/veh/Part")
    assert part.IsValid()
    assert part.GetAttribute("v").Get() == 7
    assert str(shared.resolve()) in run_files(composed_a)
    assert stage_hash(composed_a) == stage_hash(composed_b)


def test_stack_layers_mount_probe_reads_disk_not_dirty_open_sdf_layers(tmp_path):
    """Mount validation probes isolated disk snapshots, ignoring unsaved in-memory mount removals or additions."""
    pytest.importorskip("pxr")
    from pxr import Sdf

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    pod = tmp_path / "pod.usda"
    pod.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod" {}\n')
    pod_sha = sha256_file(pod)

    # Case A: Mount exists on disk, removed only in an open Sdf.Layer -> mount succeeds and edit stays intact.
    veh_with = tmp_path / "veh_with_mount.usda"
    veh_with.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    open_with = Sdf.Layer.FindOrOpen(str(veh_with))
    assert open_with is not None
    del open_with.GetPrimAtPath("/veh").nameChildren["Mount"]
    assert open_with.GetPrimAtPath("/veh/Mount") is None

    composed = stack_layers(
        [StageLayer(path=pod, sha256=pod_sha, mount="Mount")],
        veh_with,
        sha256_file(veh_with),
        cache_dir=tmp_path / "cache_with",
    )
    assert composed.is_file()
    assert open_with.GetPrimAtPath("/veh/Mount") is None

    # Case B: Mount missing on disk, added only in an open Sdf.Layer -> mount fails and edit stays intact.
    veh_without = tmp_path / "veh_without_mount.usda"
    veh_without.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh" {}\n')
    open_without = Sdf.Layer.FindOrOpen(str(veh_without))
    assert open_without is not None
    Sdf.PrimSpec(open_without.GetPrimAtPath("/veh"), "Mount", Sdf.SpecifierDef, "Xform")
    assert open_without.GetPrimAtPath("/veh/Mount") is not None

    with pytest.raises(ValueError, match="not found"):
        stack_layers(
            [StageLayer(path=pod, sha256=pod_sha, mount="Mount")],
            veh_without,
            sha256_file(veh_without),
            cache_dir=tmp_path / "cache_without",
        )
    assert open_without.GetPrimAtPath("/veh/Mount") is not None


def test_payload_target_and_open_stage_resolve_relative_references_and_preserve_dirty_layers(tmp_path):
    """Mounted payloads resolve relative reference and payload arcs cleanly while isolating dirty open layers."""
    pytest.importorskip("pxr")
    from pxr import Sdf

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers
    from nexus_uav._src.usd.reader import open_stage

    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')

    payload_dir = tmp_path / "payload"
    parts_dir = payload_dir / "parts"
    parts_dir.mkdir(parents=True)
    parts_pod = parts_dir / "pod.usda"
    parts_pod.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Parts"\n)\n'
        'def Xform "Parts"\n{\n    def Xform "Sensor"\n    {\n        custom int ok = 1\n    }\n}\n'
    )
    payload_root = payload_dir / "root.usda"
    payload_root.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\n'
        'def Xform "Pod" (\n    prepend references = @./parts/pod.usda@\n)\n{}\n'
    )

    open_parts = Sdf.Layer.FindOrOpen(str(parts_pod))
    assert open_parts is not None
    open_parts.GetAttributeAtPath("/Parts/Sensor.ok").default = 999

    composed = stack_layers(
        [StageLayer(path=payload_root, sha256=sha256_file(payload_root), mount="Mount", prim="/Pod/Sensor")],
        veh,
        sha256_file(veh),
        cache_dir=tmp_path / "cache",
    )
    stage = open_stage(composed)
    sensor = stage.GetPrimAtPath("/veh/Mount/Sensor")
    assert sensor.IsValid()
    assert sensor.GetAttribute("ok").Get() == 1
    assert open_parts.GetAttributeAtPath("/Parts/Sensor.ok").default == 999


def test_resolve_payload_target_rejects_inactive_and_undefined_over_targets(tmp_path):
    """Payload mounting rejects inactive defaultPrim targets, prims under inactive ancestors, and over-only prims."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    veh_sha = sha256_file(veh)
    cache = tmp_path / "cache"

    inactive_default = tmp_path / "inactive_default.usda"
    inactive_default.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod" (\n    active = false\n)\n{}\n'
    )
    with pytest.raises(ValueError, match="inactive"):
        stack_layers(
            [StageLayer(path=inactive_default, sha256=sha256_file(inactive_default), mount="Mount")],
            veh,
            veh_sha,
            cache_dir=cache,
        )

    inactive_ancestor = tmp_path / "inactive_ancestor.usda"
    inactive_ancestor.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\n'
        'def Xform "Pod" (\n    active = false\n)\n{\n    def Xform "Sensor" {}\n}\n'
    )
    with pytest.raises(ValueError, match="inactive"):
        stack_layers(
            [
                StageLayer(
                    path=inactive_ancestor, sha256=sha256_file(inactive_ancestor), mount="Mount", prim="/Pod/Sensor"
                )
            ],
            veh,
            veh_sha,
            cache_dir=cache,
        )

    inactive_child = tmp_path / "inactive_child.usda"
    inactive_child.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\n'
        'def Xform "Pod"\n{\n    def Xform "DeadSensor" (\n        active = false\n    )\n    {}\n}\n'
    )
    with pytest.raises(ValueError, match="inactive"):
        stack_layers(
            [
                StageLayer(
                    path=inactive_child, sha256=sha256_file(inactive_child), mount="Mount", prim="/Pod/DeadSensor"
                )
            ],
            veh,
            veh_sha,
            cache_dir=cache,
        )

    over_default = tmp_path / "over_default.usda"
    over_default.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\nover "Pod" {}\n')
    with pytest.raises(ValueError, match="undefined"):
        stack_layers(
            [StageLayer(path=over_default, sha256=sha256_file(over_default), mount="Mount")],
            veh,
            veh_sha,
            cache_dir=cache,
        )

    over_child = tmp_path / "over_child.usda"
    over_child.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod"\n{\n    over "Ghost" {}\n}\n')
    with pytest.raises(ValueError, match="undefined"):
        stack_layers(
            [StageLayer(path=over_child, sha256=sha256_file(over_child), mount="Mount", prim="/Pod/Ghost")],
            veh,
            veh_sha,
            cache_dir=cache,
        )


def test_stack_layers_isolates_per_source_search_paths_and_works_with_plain_usd_stage_open(tmp_path, monkeypatch):
    """Per-source wrapper rewriting keeps distinct ``shared.usda`` files isolated and works with plain ``Usd.Stage.Open``."""
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers, stage_hash
    from nexus_uav._src.config import LaunchConfig, resolve
    from nexus_uav._src.peers.files import run_files
    from nexus_uav._src.usd.reader import open_stage

    vehicles_dir = tmp_path / "vehicles"
    veh_parts = vehicles_dir / "parts"
    layers_dir = tmp_path / "layers"
    layer_parts = layers_dir / "parts"
    other_cwd = tmp_path / "other_cwd"
    veh_parts.mkdir(parents=True)
    layer_parts.mkdir(parents=True)
    other_cwd.mkdir()

    veh_shared = vehicles_dir / "shared.usda"
    veh_shared.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared"\n{\n    custom int src = 10\n}\n'
    )
    veh_body = veh_parts / "body.usda"
    veh_body.write_text(
        '#usda 1.0\ndef Xform "veh"\n{\n'
        '    def Xform "Mount" {}\n'
        '    def Xform "Part" (\n        prepend references = @shared.usda@\n    )\n    {}\n}\n'
    )
    veh_root = vehicles_dir / "root.usda"
    veh_root.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n    subLayers = [@./parts/body.usda@]\n)\n')

    layer_shared = layers_dir / "shared.usda"
    layer_shared.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared"\n{\n    custom int src = 20\n}\n'
    )
    pod_part = layer_parts / "pod_part.usda"
    pod_part.write_text(
        '#usda 1.0\ndef Xform "Pod"\n{\n'
        '    def Xform "PodPart" (\n        prepend references = @shared.usda@\n    )\n    {}\n}\n'
    )
    pod_root = layers_dir / "pod.usda"
    pod_root.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n    subLayers = [@./parts/pod_part.usda@]\n)\n')

    scene = tmp_path / "scene.usda"
    scene.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "vehicles:\n"
        "  v:\n    usd: { path: vehicles/root.usda }\n"
        "layers:\n"
        "  pod:\n    usd: { path: layers/pod.usda }\n    mount: Mount\n"
        "scenes:\n"
        "  flat:\n    usd: { path: scene.usda }\n"
    )

    monkeypatch.chdir(other_cwd)
    rl = resolve(
        LaunchConfig(vehicle="v", scene="flat", layers=["pod"], catalog=str(cat)),
        cache_dir=tmp_path / "cache_a",
    )
    assert rl.vehicle_usd_path is not None
    assert rl.tested_config.vehicle_usd.dependencies["shared.usda"] == sha256_file(veh_shared)
    assert rl.tested_config.layers[0].dependencies["shared.usda"] == sha256_file(layer_shared)

    # Plain file-based Usd.Stage.Open (simulating ovstage / external USD readers from another cwd).
    plain_stage = Usd.Stage.Open(rl.vehicle_usd_path, Usd.Stage.LoadAll)
    assert plain_stage.GetPrimAtPath("/veh/Part").GetAttribute("src").Get() == 10
    assert plain_stage.GetPrimAtPath("/veh/Mount/Pod/PodPart").GetAttribute("src").Get() == 20

    # Isolated open_stage() agrees identically.
    iso_stage = open_stage(rl.vehicle_usd_path)
    assert iso_stage.GetPrimAtPath("/veh/Part").GetAttribute("src").Get() == 10
    assert iso_stage.GetPrimAtPath("/veh/Mount/Pod/PodPart").GetAttribute("src").Get() == 20

    files = run_files(rl.vehicle_usd_path)
    assert str(veh_shared.resolve()) in files
    assert str(layer_shared.resolve()) in files

    # Even when cwd is vehicles_dir (containing a colliding shared.usda), the payload's bare @shared.usda@
    # resolves to layers_dir/shared.usda across receipt dependencies, run_files(), open_stage(), and plain Usd.Stage.Open().
    monkeypatch.chdir(vehicles_dir)
    rl_from_veh_cwd = resolve(
        LaunchConfig(vehicle="v", scene="flat", layers=["pod"], catalog=str(cat)),
        cache_dir=tmp_path / "cache_veh_cwd",
    )
    assert rl_from_veh_cwd.vehicle_usd_path is not None
    assert rl_from_veh_cwd.tested_config.vehicle_usd.dependencies["shared.usda"] == sha256_file(veh_shared)
    assert rl_from_veh_cwd.tested_config.layers[0].dependencies["shared.usda"] == sha256_file(layer_shared)
    plain_veh_cwd = Usd.Stage.Open(rl_from_veh_cwd.vehicle_usd_path, Usd.Stage.LoadAll)
    assert plain_veh_cwd.GetPrimAtPath("/veh/Part").GetAttribute("src").Get() == 10
    assert plain_veh_cwd.GetPrimAtPath("/veh/Mount/Pod/PodPart").GetAttribute("src").Get() == 20
    iso_veh_cwd = open_stage(rl_from_veh_cwd.vehicle_usd_path, cache_dir=tmp_path / "cache_veh_cwd")
    assert iso_veh_cwd.GetPrimAtPath("/veh/Part").GetAttribute("src").Get() == 10
    assert iso_veh_cwd.GetPrimAtPath("/veh/Mount/Pod/PodPart").GetAttribute("src").Get() == 20
    files_veh_cwd = run_files(rl_from_veh_cwd.vehicle_usd_path)
    assert str(veh_shared.resolve()) in files_veh_cwd
    assert str(layer_shared.resolve()) in files_veh_cwd
    monkeypatch.chdir(other_cwd)

    rl_b = resolve(
        LaunchConfig(vehicle="v", scene="flat", layers=["pod"], catalog=str(cat)),
        cache_dir=tmp_path / "cache_b",
    )
    assert rl_b.vehicle_usd_path is not None
    assert stage_hash(rl.vehicle_usd_path) == stage_hash(rl_b.vehicle_usd_path)

    # Editing either source's shared.usda invalidates the wrapper cache key.
    base_composed = stack_layers(
        [StageLayer(path=pod_root, sha256=sha256_file(pod_root), mount="Mount")],
        veh_root,
        sha256_file(veh_root),
        cache_dir=tmp_path / "cache_key",
    )
    veh_shared.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared"\n{\n    custom int src = 11\n}\n'
    )
    after_veh_edit = stack_layers(
        [StageLayer(path=pod_root, sha256=sha256_file(pod_root), mount="Mount")],
        veh_root,
        sha256_file(veh_root),
        cache_dir=tmp_path / "cache_key",
    )
    assert after_veh_edit != base_composed
    layer_shared.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Shared"\n)\ndef Xform "Shared"\n{\n    custom int src = 21\n}\n'
    )
    after_layer_edit = stack_layers(
        [StageLayer(path=pod_root, sha256=sha256_file(pod_root), mount="Mount")],
        veh_root,
        sha256_file(veh_root),
        cache_dir=tmp_path / "cache_key",
    )
    assert after_layer_edit not in (base_composed, after_veh_edit)


def test_local_usdz_replacement_isolated_from_earlier_open_stage(tmp_path, monkeypatch):
    """Replacing local ``.usdz`` archives on disk leaves earlier open stages intact while new opens read the replacement."""
    pytest.importorskip("pxr")
    import zipfile

    from pxr import Usd

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers
    from nexus_uav._src.usd.reader import open_stage

    monkeypatch.setenv("NEXUS_CACHE_DIR", str(tmp_path / "nexus_cache"))

    def _write_usdz(dst, members: dict[str, str]) -> None:
        with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as zf:
            for name, text in members.items():
                zf.writestr(name, text)

    veh_usdz = tmp_path / "veh.usdz"
    pod_usdz = tmp_path / "pod.usdz"
    parts_usdz = tmp_path / "parts.usdz"
    _write_usdz(
        veh_usdz,
        {
            "veh.usda": (
                '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
                'def Xform "veh"\n{\n    custom int rev = 1\n    def Xform "Mount" {}\n}\n'
            )
        },
    )
    _write_usdz(
        pod_usdz,
        {"pod.usda": '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod"\n{\n    custom int pod_rev = 1\n}\n'},
    )
    _write_usdz(
        parts_usdz,
        {
            "left.usda": '#usda 1.0\n(\n    defaultPrim = "Left"\n)\ndef Xform "Left"\n{\n    custom int left_rev = 1\n}\n'
        },
    )
    holder = tmp_path / "holder.usda"
    holder.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Holder"\n)\n'
        'def Xform "Holder"\n{\n'
        '    def Xform "PodRef" (\n        prepend references = @./pod.usdz@\n    )\n    {}\n'
        '    def Xform "LeftRef" (\n        prepend references = @./parts.usdz[left.usda]@\n    )\n    {}\n'
        "}\n"
    )

    stage_v1 = open_stage(veh_usdz)
    holder_v1 = open_stage(holder)
    composed_v1 = stack_layers(
        [StageLayer(path=pod_usdz, sha256=sha256_file(pod_usdz), mount="Mount")],
        veh_usdz,
        sha256_file(veh_usdz),
        cache_dir=tmp_path / "cache",
    )
    comp_v1 = open_stage(composed_v1)
    assert stage_v1.GetPrimAtPath("/veh").GetAttribute("rev").Get() == 1
    assert holder_v1.GetPrimAtPath("/Holder/PodRef").GetAttribute("pod_rev").Get() == 1
    assert holder_v1.GetPrimAtPath("/Holder/LeftRef").GetAttribute("left_rev").Get() == 1
    assert comp_v1.GetPrimAtPath("/veh/Mount/Pod").GetAttribute("pod_rev").Get() == 1

    # Replace all three local .usdz archives on disk while v1 stages remain open.
    _write_usdz(
        veh_usdz,
        {
            "veh.usda": (
                '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
                'def Xform "veh"\n{\n    custom int rev = 2\n    def Xform "Mount" {}\n}\n'
            )
        },
    )
    _write_usdz(
        pod_usdz,
        {"pod.usda": '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod"\n{\n    custom int pod_rev = 2\n}\n'},
    )
    _write_usdz(
        parts_usdz,
        {
            "left.usda": '#usda 1.0\n(\n    defaultPrim = "Left"\n)\ndef Xform "Left"\n{\n    custom int left_rev = 2\n}\n'
        },
    )

    stage_v2 = open_stage(veh_usdz)
    holder_v2 = open_stage(holder)
    composed_v2 = stack_layers(
        [StageLayer(path=pod_usdz, sha256=sha256_file(pod_usdz), mount="Mount")],
        veh_usdz,
        sha256_file(veh_usdz),
        cache_dir=tmp_path / "cache",
    )
    comp_v2 = open_stage(composed_v2)
    plain_v2 = Usd.Stage.Open(str(composed_v2), Usd.Stage.LoadAll)

    # New opens read v2 while earlier live stages stay unmutated at v1.
    assert stage_v2.GetPrimAtPath("/veh").GetAttribute("rev").Get() == 2
    assert holder_v2.GetPrimAtPath("/Holder/PodRef").GetAttribute("pod_rev").Get() == 2
    assert holder_v2.GetPrimAtPath("/Holder/LeftRef").GetAttribute("left_rev").Get() == 2
    assert comp_v2.GetPrimAtPath("/veh").GetAttribute("rev").Get() == 2
    assert comp_v2.GetPrimAtPath("/veh/Mount/Pod").GetAttribute("pod_rev").Get() == 2
    assert plain_v2.GetPrimAtPath("/veh").GetAttribute("rev").Get() == 2
    assert plain_v2.GetPrimAtPath("/veh/Mount/Pod").GetAttribute("pod_rev").Get() == 2

    assert stage_v1.GetPrimAtPath("/veh").GetAttribute("rev").Get() == 1
    assert holder_v1.GetPrimAtPath("/Holder/PodRef").GetAttribute("pod_rev").Get() == 1
    assert holder_v1.GetPrimAtPath("/Holder/LeftRef").GetAttribute("left_rev").Get() == 1
    assert comp_v1.GetPrimAtPath("/veh/Mount/Pod").GetAttribute("pod_rev").Get() == 1


def test_stack_layers_rejects_instance_and_instance_proxy_mount_targets(tmp_path):
    """Mounting a payload onto an instanceable prim or an instance proxy fails loudly."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    proto = tmp_path / "proto.usda"
    proto.write_text('#usda 1.0\n(\n    defaultPrim = "Body"\n)\ndef Xform "Body"\n{\n    def Xform "Mount" {}\n}\n')
    veh = tmp_path / "veh.usda"
    veh.write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n{\n'
        '    def Xform "body" (\n        instanceable = true\n        prepend references = @./proto.usda@\n    )\n'
        "    {}\n}\n"
    )
    pod = tmp_path / "pod.usda"
    pod.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod" {}\n')
    veh_sha = sha256_file(veh)
    pod_sha = sha256_file(pod)
    cache = tmp_path / "cache"

    for mount in ("/veh/body", "/veh/body/Mount", "body/Mount", "body", "Mount"):
        with pytest.raises(ValueError, match="instance"):
            stack_layers([StageLayer(path=pod, sha256=pod_sha, mount=mount)], veh, veh_sha, cache_dir=cache)


def test_long_stem_usdz_snapshot_is_idempotent_bounded_and_stays_in_cache_dir(tmp_path, monkeypatch):
    """Long-stem ``.usdz`` snapshots use bounded ``<sha256>.usdz`` names, avoid recopying, and stay inside ``cache_dir``."""
    pytest.importorskip("pxr")
    import zipfile

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers
    from nexus_uav._src.usd.reader import open_stage

    forbidden_default = tmp_path / "forbidden_default_cache"
    monkeypatch.setenv("NEXUS_CACHE_DIR", str(forbidden_default))

    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    long_pod = tmp_path / f"{'p' * 130}.usdz"
    with zipfile.ZipFile(long_pod, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(
            "pod.usda", '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod"\n{\n    custom int v = 5\n}\n'
        )

    pod_sha = sha256_file(long_pod)
    cache = tmp_path / "run_cache"
    composed = stack_layers(
        [StageLayer(path=long_pod, sha256=pod_sha, mount="Mount")],
        veh,
        sha256_file(veh),
        cache_dir=cache,
    )
    stage_with_cache = open_stage(composed, cache_dir=cache)
    stage_no_cache = open_stage(composed)
    assert stage_with_cache.GetPrimAtPath("/veh/Mount/Pod").GetAttribute("v").Get() == 5
    assert stage_no_cache.GetPrimAtPath("/veh/Mount/Pod").GetAttribute("v").Get() == 5

    snap_files = list((cache / "usdz_snapshots").glob("*.usdz"))
    assert len(snap_files) == 1
    assert snap_files[0].name.startswith(f"{pod_sha[:32]}-")
    assert len(snap_files[0].name) == 54
    assert not forbidden_default.exists()


def test_stack_layers_rejects_undefined_over_only_mount_targets(tmp_path):
    """Absolute and relative mount paths reject undefined ``over``-only mount prims."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "quad"\n)\ndef Xform "quad"\n{\n    def Xform "body" {}\n}\n')
    cal = tmp_path / "cal.usda"
    cal.write_text('#usda 1.0\nover "quad"\n{\n    over "body"\n    {\n        over "Mount" {}\n    }\n}\n')
    pod = tmp_path / "pod.usda"
    pod.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod" {}\n')
    veh_sha = sha256_file(veh)
    cal_sha = sha256_file(cal)
    pod_sha = sha256_file(pod)
    cache = tmp_path / "cache"

    for mount in ("body/Mount", "/quad/body/Mount"):
        with pytest.raises(ValueError, match="undefined"):
            stack_layers(
                [
                    StageLayer(path=pod, sha256=pod_sha, mount=mount),
                    StageLayer(path=cal, sha256=cal_sha),
                ],
                veh,
                veh_sha,
                cache_dir=cache,
            )


def test_stack_layers_fails_when_stronger_overlay_clears_mounted_payload_references(tmp_path):
    """Stacking a stronger overlay that sets ``references = None`` on the mounted child fails loudly."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers

    veh = tmp_path / "veh.usda"
    veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
    pod = tmp_path / "pod.usda"
    pod.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod"\n{\n    custom int v = 1\n}\n')
    blocker = tmp_path / "blocker.usda"
    blocker.write_text(
        '#usda 1.0\nover "veh"\n{\n    over "Mount"\n    {\n        over "Pod" (\n'
        "            references = None\n        )\n        {}\n    }\n}\n"
    )
    with pytest.raises(ValueError, match=r"failed to contribute specs|blocked or cleared references"):
        stack_layers(
            [
                StageLayer(path=blocker, sha256=sha256_file(blocker)),
                StageLayer(path=pod, sha256=sha256_file(pod), mount="Mount"),
            ],
            veh,
            sha256_file(veh),
            cache_dir=tmp_path / "cache",
        )


def test_github_credential_lookup_binds_target_api_host(monkeypatch):
    """GitHub credential helpers bind ``--hostname`` and ``host=`` strictly to the target API host."""
    import subprocess

    from nexus_uav._src.assets.resolver import _resolve_github_token

    for var in ("NEXUS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "NEXUS_GITHUB_API_URL"):
        monkeypatch.delenv(var, raising=False)

    url = "github://acme/assets/releases/v1/quad.usdz"

    # 1. Default api.github.com binds github.com even when GH_HOST points at an enterprise server.
    monkeypatch.setenv("GH_HOST", "ghe.example.com")
    seen_cmds: list[list[str]] = []

    def _gh_default(cmd, **_kw):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="dotcom-tok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _gh_default)
    assert _resolve_github_token(url) == "dotcom-tok"
    assert seen_cmds == [["gh", "auth", "token", "--hostname", "github.com"]]

    # 2. Custom enterprise NEXUS_GITHUB_API_URL passes ghe.example.com to both gh and git credential fill.
    monkeypatch.setenv("NEXUS_GITHUB_API_URL", "https://ghe.example.com/api/v3")
    seen_cmds.clear()
    assert _resolve_github_token(url) == "dotcom-tok"
    assert seen_cmds == [["gh", "auth", "token", "--hostname", "ghe.example.com"]]

    git_inputs: list[str] = []

    def _git_enterprise(cmd, **kw):
        if cmd[:3] == ["gh", "auth", "token"]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no token")
        if cmd[:3] == ["git", "credential", "fill"]:
            git_inputs.append(kw.get("input", ""))
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="protocol=https\nhost=ghe.example.com\nusername=bot\npassword=ghe-tok\n\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _git_enterprise)
    assert _resolve_github_token(url) == "ghe-tok"
    assert git_inputs == ["protocol=https\nhost=ghe.example.com\n\n"]


def test_usdz_snapshot_verifies_sha256_on_reuse_and_replaces_same_size_tampered_copy(tmp_path):
    """``snapshot_usdz`` checks sha256 on reuse, replaces same-size tampered copies, and skips cache copies."""
    pytest.importorskip("pxr")
    import zipfile

    from nexus_uav._src.usd.snapshot import open_isolated_stage, snapshot_usdz

    src = tmp_path / "veh.usdz"
    tampered = tmp_path / "tampered.usdz"
    good_usda = '#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    custom int tag = 1\n}\n'
    bad_usda = '#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    custom int tag = 9\n}\n'
    assert len(good_usda) == len(bad_usda)

    with zipfile.ZipFile(src, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("veh.usda", good_usda)
    with zipfile.ZipFile(tampered, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("veh.usda", bad_usda)
    assert src.stat().st_size == tampered.stat().st_size

    cache = tmp_path / "cache"
    snap = snapshot_usdz(src, cache_dir=cache)
    assert snap.parent == cache / "usdz_snapshots"

    # Overwrite the cached snapshot with a different valid .usdz of the exact same byte size.
    snap.write_bytes(tampered.read_bytes())
    assert snap.stat().st_size == src.stat().st_size
    assert sha256_file(snap) != sha256_file(src)

    repaired = snapshot_usdz(src, cache_dir=cache)
    assert repaired == snap
    assert sha256_file(repaired) == sha256_file(src)
    stage = open_isolated_stage(src, cache_dir=cache)
    assert stage.GetPrimAtPath("/veh").GetAttribute("tag").Get() == 1

    # Content-addressed cache entries (<cache>/<sha256>/<file>.usdz) reuse directly with no duplicate copy.
    src_sha = sha256_file(src)
    cached_entry = cache / src_sha / "veh.usdz"
    cached_entry.parent.mkdir(parents=True)
    cached_entry.write_bytes(src.read_bytes())
    assert snapshot_usdz(cached_entry, cache_dir=cache) == cached_entry.resolve()


def test_stage_hash_prefers_packaged_usdz_assets_over_host_sibling_files(tmp_path):
    """``stage_hash`` resolves embedded ``.usdz`` members before sibling files sitting beside the archive."""
    pytest.importorskip("pxr")
    import zipfile

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers, stage_hash

    proj = tmp_path / "proj"
    proj.mkdir()
    veh_usdz = proj / "veh.usdz"
    with zipfile.ZipFile(veh_usdz, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(
            "veh.usda",
            '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
            'def Xform "veh"\n{\n'
            "    asset tex_bare = @textures/albedo.png@\n"
            "    asset tex_rel = @./textures/albedo.png@\n"
            "}\n",
        )
        zf.writestr("textures/albedo.png", b"PACKAGED_TEXTURE_BYTES")

    cal = proj / "cal.usda"
    cal.write_text('#usda 1.0\nover "veh"\n{\n    custom int cal = 1\n}\n')

    wrapped_clean = stack_layers(
        [StageLayer(path=cal, sha256=sha256_file(cal))],
        veh_usdz,
        sha256_file(veh_usdz),
        cache_dir=tmp_path / "cache_clean",
    )
    hash_without_sibling = stage_hash(wrapped_clean)

    # Place a different host sibling textures/albedo.png next to veh.usdz: stage_hash must not change.
    host_tex = proj / "textures" / "albedo.png"
    host_tex.parent.mkdir(parents=True)
    host_tex.write_bytes(b"DIFFERENT_HOST_SIBLING_BYTES")

    wrapped_with_sibling = stack_layers(
        [StageLayer(path=cal, sha256=sha256_file(cal))],
        veh_usdz,
        sha256_file(veh_usdz),
        cache_dir=tmp_path / "cache_sibling",
    )
    assert stage_hash(wrapped_with_sibling) == hash_without_sibling


def test_standalone_local_vehicle_materializes_search_path_refs_against_scene_context(tmp_path, monkeypatch):
    """A standalone local vehicle using search-path refs keeps its own refs when referenced from a scene stage."""
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.config import LaunchConfig, resolve

    veh_dir = tmp_path / "vehicles"
    veh_parts = veh_dir / "parts"
    scene_dir = tmp_path / "scenes"
    other_cwd = tmp_path / "other"
    veh_parts.mkdir(parents=True)
    scene_dir.mkdir()
    other_cwd.mkdir()

    veh_shared = veh_dir / "shared.usda"
    veh_shared.write_text('#usda 1.0\n(\n    defaultPrim = "S"\n)\ndef Xform "S"\n{\n    custom int src = 10\n}\n')
    (veh_parts / "body.usda").write_text(
        '#usda 1.0\ndef Xform "veh"\n{\n    def Xform "Part" (\n        prepend references = @shared.usda@\n    ) {}\n}\n'
    )
    veh_root = veh_dir / "root.usda"
    veh_root.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n    subLayers = [@./parts/body.usda@]\n)\n')

    # Scene folder holds a colliding shared.usda with src = 99.
    (scene_dir / "shared.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "S"\n)\ndef Xform "S"\n{\n    custom int src = 99\n}\n'
    )
    scene_root = scene_dir / "world.usda"
    scene_root.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')

    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "vehicles:\n  v:\n    usd: { path: vehicles/root.usda }\nscenes:\n  s:\n    usd: { path: scenes/world.usda }\n"
    )
    monkeypatch.chdir(other_cwd)
    rl = resolve(LaunchConfig(vehicle="v", scene="s", catalog=str(cat)), cache_dir=tmp_path / "cache")
    assert rl.vehicle_usd_path is not None
    assert rl.tested_config.vehicle_usd.dependencies["shared.usda"] == sha256_file(veh_shared)

    # Simulate RenderStage referencing the resolved standalone vehicle inside scene_dir's resolver context.
    scene_with_ref = scene_dir / "composed_render.usda"
    scene_with_ref.write_text(
        '#usda 1.0\n(\n    defaultPrim = "World"\n)\n'
        'def Xform "World"\n{\n'
        f'    def Xform "veh" (\n        prepend references = @{rl.vehicle_usd_path}@\n    ) {{}}\n'
        "}\n"
    )
    stage = Usd.Stage.Open(str(scene_with_ref), Usd.Stage.LoadAll)
    assert stage.GetPrimAtPath("/World/veh/Part").GetAttribute("src").Get() == 10

    # Catalog.fetch_vehicle() applies the same standalone materialization for external stage consumers.
    from nexus_uav._src.config import load_catalog

    fetched_veh = load_catalog(cat).fetch_vehicle("v", cache_dir=tmp_path / "cache_fetch")
    scene_with_fetched = scene_dir / "composed_fetch.usda"
    scene_with_fetched.write_text(
        '#usda 1.0\n(\n    defaultPrim = "World"\n)\n'
        'def Xform "World"\n{\n'
        f'    def Xform "veh" (\n        prepend references = @{fetched_veh}@\n    ) {{}}\n'
        "}\n"
    )
    fetched_stage = Usd.Stage.Open(str(scene_with_fetched), Usd.Stage.LoadAll)
    assert fetched_stage.GetPrimAtPath("/World/veh/Part").GetAttribute("src").Get() == 10


def test_open_stage_anchors_unresolved_explicit_relative_paths_away_from_cwd(tmp_path, monkeypatch):
    """Missing explicit ``./`` and ``../`` arcs stay anchored to the authoring folder instead of resolving in cwd."""
    pytest.importorskip("pxr")

    from nexus_uav._src.usd.reader import open_stage

    models = tmp_path / "models"
    cwd_dir = tmp_path / "cwd"
    models.mkdir()
    cwd_dir.mkdir()

    # Unrelated files with matching basenames sitting in cwd must never hijack missing ./ refs from models/.
    (cwd_dir / "optional.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "Opt"\n)\ndef Xform "Opt"\n{\n    def Xform "Injected" {}\n}\n'
    )
    (cwd_dir / "missing_tex.png").write_bytes(b"CWD_DECOY")

    veh = models / "vehicle.usda"
    veh.write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n{\n'
        '    def Xform "OptSlot" (\n        prepend references = @./optional.usda@\n    ) {}\n'
        "    asset tex = @./missing_tex.png@\n"
        "}\n"
    )
    monkeypatch.chdir(cwd_dir)
    stage = open_stage(veh, cache_dir=tmp_path / "cache")
    assert not stage.GetPrimAtPath("/veh/OptSlot/Injected").IsValid()
    tex_val = stage.GetAttributeAtPath("/veh.tex").Get()
    assert tex_val.path == str((models / "missing_tex.png").resolve())
    assert tex_val.resolvedPath == ""


def test_stage_hash_is_location_independent_for_rewritten_layers_with_unresolved_relative_assets(tmp_path, monkeypatch):
    """``stage_hash`` matches across two checkout paths when a rewritten layer anchors missing relative assets."""
    pytest.importorskip("pxr")
    import zipfile

    from pxr import Usd

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers, stage_hash
    from nexus_uav._src.usd.reader import open_stage

    def _make_tree(root):
        payload_dir = root / "payload"
        payload_dir.mkdir(parents=True)
        part_usdz = payload_dir / "part.usdz"
        with zipfile.ZipFile(part_usdz, "w", compression=zipfile.ZIP_STORED) as zf:
            info = zipfile.ZipInfo("part.usda", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            zf.writestr(
                info,
                '#usda 1.0\n(\n    defaultPrim = "Part"\n)\ndef Xform "Part"\n{\n    custom int part_id = 7\n}\n',
            )
        payload = payload_dir / "pod.usda"
        payload.write_text(
            '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\n'
            'def Xform "Pod"\n{\n'
            '    def Xform "Mesh" (\n        prepend references = @./part.usdz@\n    ) {}\n'
            '    def Xform "OptLocal" (\n        prepend references = @./optional.usda@\n    ) {}\n'
            '    def Xform "OptParent" (\n        prepend references = @../parent_optional.usda@\n    ) {}\n'
            "    asset opt_tex = @./missing_tex.png@\n"
            "}\n"
        )
        veh = root / "veh.usda"
        veh.write_text('#usda 1.0\n(\n    defaultPrim = "veh"\n)\ndef Xform "veh"\n{\n    def Xform "Mount" {}\n}\n')
        return veh, payload

    veh_a, payload_a = _make_tree(tmp_path / "tree_a" / "nested" / "proj")
    veh_b, payload_b = _make_tree(tmp_path / "tree_b" / "proj")

    cache_a = tmp_path / "cache_a"
    cache_b = tmp_path / "cache_b"
    composed_a = stack_layers(
        [StageLayer(path=payload_a, sha256=sha256_file(payload_a), mount="/veh/Mount")],
        veh_a,
        sha256_file(veh_a),
        cache_dir=cache_a,
    )
    composed_b = stack_layers(
        [StageLayer(path=payload_b, sha256=sha256_file(payload_b), mount="/veh/Mount")],
        veh_b,
        sha256_file(veh_b),
        cache_dir=cache_b,
    )
    assert stage_hash(composed_a) == stage_hash(composed_b)

    # Runtime anchoring still blocks cwd decoy files when opening the composed stage directly or via open_stage.
    decoy_cwd = tmp_path / "decoy_cwd"
    decoy_cwd.mkdir()
    (decoy_cwd / "optional.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "Opt"\n)\ndef Xform "Opt"\n{\n    def Xform "Injected" {}\n}\n'
    )
    (decoy_cwd / "missing_tex.png").write_bytes(b"DECOY")
    monkeypatch.chdir(decoy_cwd)

    for stage in (
        open_stage(composed_a, cache_dir=cache_a),
        Usd.Stage.Open(str(composed_a), Usd.Stage.LoadAll),
    ):
        assert stage.GetPrimAtPath("/veh/Mount/Pod/Mesh").GetAttribute("part_id").Get() == 7
        assert not stage.GetPrimAtPath("/veh/Mount/Pod/OptLocal/Injected").IsValid()
        tex = stage.GetAttributeAtPath("/veh/Mount/Pod.opt_tex").Get()
        assert tex.path == str((payload_a.parent / "missing_tex.png").resolve())
        assert tex.resolvedPath == ""


def test_materialize_preserves_rewritten_usd_dependencies_reached_through_asset_attributes(tmp_path, monkeypatch):
    """Materialization rewrites ``asset``, ``asset[]``, and time-sampled ``asset`` targets to their prepared USD copies."""
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.config import LaunchConfig, resolve
    from nexus_uav._src.peers.files import run_files

    proj = tmp_path / "proj"
    sub = proj / "sub"
    other_cwd = tmp_path / "other_cwd"
    sub.mkdir(parents=True)
    other_cwd.mkdir()

    # mesh.usda lives only beside root.usda, not inside sub/.
    mesh = proj / "mesh.usda"
    mesh.write_text('#usda 1.0\n(\n    defaultPrim = "Mesh"\n)\ndef Xform "Mesh"\n{\n    custom int mesh_tag = 42\n}\n')
    for cfg_name in ("config.usda", "config_arr.usda", "config_ts.usda"):
        (sub / cfg_name).write_text(
            '#usda 1.0\n(\n    defaultPrim = "Cfg"\n)\n'
            'def Xform "Cfg"\n{\n'
            '    def Xform "Part" (\n        prepend references = @mesh.usda@\n    ) {}\n'
            "}\n"
        )
    root_usda = proj / "root.usda"
    root_usda.write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n{\n'
        "    asset cfg = @sub/config.usda@\n"
        "    asset[] cfg_list = [@sub/config_arr.usda@]\n"
        "    asset cfg_ts.timeSamples = {\n"
        "        0: @sub/config_ts.usda@,\n"
        "    }\n"
        "}\n"
    )
    scene_usda = proj / "scene.usda"
    scene_usda.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    cat = proj / "nexus.catalog.yaml"
    cat.write_text("vehicles:\n  v:\n    usd: { path: root.usda }\nscenes:\n  s:\n    usd: { path: scene.usda }\n")

    monkeypatch.chdir(other_cwd)
    rl = resolve(LaunchConfig(vehicle="v", scene="s", catalog=str(cat)), cache_dir=tmp_path / "cache")
    assert rl.vehicle_usd_path is not None
    assert rl.tested_config.vehicle_usd.dependencies["mesh.usda"] == sha256_file(mesh)

    # From another cwd, run_files() on the materialized root reaches mesh.usda through prepared child configs.
    files = run_files(rl.vehicle_usd_path)
    assert str(mesh.resolve()) in files

    # Plain Usd.Stage.Open() from another cwd resolves default, array, and time-sampled asset attributes to prepared copies.
    root_stage = Usd.Stage.Open(str(rl.vehicle_usd_path), Usd.Stage.LoadAll)
    veh_prim = root_stage.GetPrimAtPath("/veh")
    targets = [
        veh_prim.GetAttribute("cfg").Get().resolvedPath,
        veh_prim.GetAttribute("cfg_list").Get()[0].resolvedPath,
        veh_prim.GetAttribute("cfg_ts").Get(0).resolvedPath,
    ]
    for target in targets:
        assert target
        child_stage = Usd.Stage.Open(target, Usd.Stage.LoadAll)
        assert child_stage.GetPrimAtPath("/Cfg/Part").GetAttribute("mesh_tag").Get() == 42


def test_open_isolated_stage_retains_unselected_variant_and_unloaded_payload_layers_until_stage_gc(tmp_path):
    """``open_isolated_stage`` keeps unselected variant and unloaded payload clones alive until the stage frees them."""
    pytest.importorskip("pxr")
    import gc

    from pxr import Sdf, Usd

    from nexus_uav._src.usd.snapshot import open_isolated_stage

    proj = tmp_path / "proj"
    proj.mkdir()
    var_a = proj / "var_a.usda"
    var_a.write_text('#usda 1.0\n(\n    defaultPrim = "Opt"\n)\ndef Xform "Opt"\n{\n    custom int mode_id = 1\n}\n')
    var_b = proj / "var_b.usda"
    var_b.write_text('#usda 1.0\n(\n    defaultPrim = "Opt"\n)\ndef Xform "Opt"\n{\n    custom int mode_id = 2\n}\n')
    extra_pl = proj / "extra_payload.usda"
    extra_pl.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Extra"\n)\ndef Xform "Extra"\n{\n    custom int extra_id = 99\n}\n'
    )
    veh = proj / "veh.usda"
    veh.write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh" (\n'
        "    variants = {\n"
        '        string mode = "A"\n'
        "    }\n"
        '    prepend variantSets = "mode"\n'
        ")\n"
        "{\n"
        '    def Xform "Deferred" (\n'
        "        prepend payload = @./extra_payload.usda@\n"
        "    ) {}\n"
        '    variantSet "mode" = {\n'
        '        "A" (\n'
        "            prepend references = @./var_a.usda@\n"
        "        ) {}\n"
        '        "B" (\n'
        "            prepend references = @./var_b.usda@\n"
        "        ) {}\n"
        "    }\n"
        "}\n"
    )

    stage = open_isolated_stage(veh, load_set=Usd.Stage.LoadNone, cache_dir=tmp_path / "cache")
    root_layer = stage.GetRootLayer()
    veh_spec = root_layer.GetPrimAtPath("/veh")
    var_b_id = veh_spec.variantSets["mode"].variants["B"].primSpec.referenceList.prependedItems[0].assetPath
    extra_id = veh_spec.nameChildren["Deferred"].payloadList.prependedItems[0].assetPath
    assert var_b_id.startswith("anon:")
    assert extra_id.startswith("anon:")

    # Release local references to prim specs and force GC, then mutate disk files to prove snapshots stay isolated.
    del veh_spec, root_layer
    gc.collect()
    var_b.write_text('#usda 1.0\n(\n    defaultPrim = "Opt"\n)\ndef Xform "Opt"\n{\n    custom int mode_id = 999\n}\n')

    # Switch to the unselected variant "B" and load the deferred payload on the returned stage.
    assert stage.GetPrimAtPath("/veh").GetAttribute("mode_id").Get() == 1
    stage.GetPrimAtPath("/veh").GetVariantSet("mode").SetVariantSelection("B")
    assert stage.GetPrimAtPath("/veh").GetAttribute("mode_id").Get() == 2
    stage.Load()
    assert stage.GetPrimAtPath("/veh/Deferred").GetAttribute("extra_id").Get() == 99

    # Once the stage drops, its retained anonymous layers free cleanly with no leak.
    del stage
    gc.collect()
    assert Sdf.Layer.Find(var_b_id) is None
    assert Sdf.Layer.Find(extra_id) is None


def test_missing_bare_vehicle_ref_stays_isolated_from_scene_context(tmp_path, monkeypatch):
    """A missing bare ref in a standalone vehicle doesn't resolve against a scene's matching file when referenced there."""
    pytest.importorskip("pxr")
    from pxr import Ar, Usd

    from nexus_uav._src.assets.resolver import stage_hash
    from nexus_uav._src.config import LaunchConfig, load_catalog, resolve

    Ar.DefaultResolver.SetDefaultSearchPath([])
    try:
        _run_missing_bare_vehicle_ref_check(tmp_path, monkeypatch, Usd, stage_hash, LaunchConfig, load_catalog, resolve)
    finally:
        Ar.DefaultResolver.SetDefaultSearchPath([])


def _run_missing_bare_vehicle_ref_check(tmp_path, monkeypatch, Usd, stage_hash, LaunchConfig, load_catalog, resolve):
    def _make_project(base):
        veh_dir = base / "vehicles"
        veh_parts = veh_dir / "parts"
        scene_dir = base / "scenes"
        veh_parts.mkdir(parents=True)
        scene_dir.mkdir()
        # vehicles/shared.usda is intentionally missing, while scenes/shared.usda exists with src = 99.
        (veh_parts / "body.usda").write_text(
            "#usda 1.0\n"
            'def Xform "veh"\n'
            "{\n"
            '    def Xform "Part" (\n'
            "        prepend references = @shared.usda@\n"
            "    ) {}\n"
            "    asset info:mdl:sourceAsset = @OmniPBR.mdl@\n"
            "}\n"
        )
        (veh_dir / "root.usda").write_text(
            '#usda 1.0\n(\n    defaultPrim = "veh"\n    subLayers = [@./parts/body.usda@]\n)\n'
        )
        (scene_dir / "shared.usda").write_text(
            '#usda 1.0\n(\n    defaultPrim = "S"\n)\ndef Xform "S"\n{\n    custom int src = 99\n}\n'
        )
        (scene_dir / "world.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
        cat = base / "nexus.catalog.yaml"
        cat.write_text(
            "vehicles:\n  v:\n    usd: { path: vehicles/root.usda }\nscenes:\n  s:\n    usd: { path: scenes/world.usda }\n"
        )
        return cat, scene_dir

    cat_a, scene_dir_a = _make_project(tmp_path / "tree_a" / "nested")
    cat_b, _scene_dir_b = _make_project(tmp_path / "tree_b")
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    rl_a = resolve(LaunchConfig(vehicle="v", scene="s", catalog=str(cat_a)), cache_dir=tmp_path / "cache_a")
    rl_b = resolve(LaunchConfig(vehicle="v", scene="s", catalog=str(cat_b)), cache_dir=tmp_path / "cache_b")
    assert rl_a.vehicle_usd_path is not None and rl_b.vehicle_usd_path is not None
    assert "shared.usda" not in rl_a.tested_config.vehicle_usd.dependencies
    assert stage_hash(rl_a.vehicle_usd_path) == stage_hash(rl_b.vehicle_usd_path)

    for veh_path, name in (
        (rl_a.vehicle_usd_path, "composed_resolve.usda"),
        (load_catalog(cat_a).fetch_vehicle("v", cache_dir=tmp_path / "cache_fetch"), "composed_fetch.usda"),
    ):
        scene_with_ref = scene_dir_a / name
        scene_with_ref.write_text(
            '#usda 1.0\n(\n    defaultPrim = "World"\n)\n'
            'def Xform "World"\n{\n'
            f'    def Xform "veh" (\n        prepend references = @{veh_path}@\n    ) {{}}\n'
            "}\n"
        )
        stage = Usd.Stage.Open(str(scene_with_ref), Usd.Stage.LoadAll)
        part = stage.GetPrimAtPath("/World/veh/Part")
        assert part.IsValid()
        assert not part.HasAttribute("src")
        # Built-in bare Material Definition Language (MDL) identifiers stay untouched for renderer search paths.
        assert stage.GetPrimAtPath("/World/veh").GetAttribute("info:mdl:sourceAsset").Get().path == "OmniPBR.mdl"

    # Running directly from scene_dir (where a colliding shared.usda sits in cwd) must never hijack @shared.usda@.
    monkeypatch.chdir(scene_dir_a)
    rl_cwd = resolve(LaunchConfig(vehicle="v", scene="s", catalog=str(cat_a)), cache_dir=tmp_path / "cache_cwd")
    assert rl_cwd.vehicle_usd_path is not None
    assert "shared.usda" not in rl_cwd.tested_config.vehicle_usd.dependencies
    assert stage_hash(rl_cwd.vehicle_usd_path) == stage_hash(rl_a.vehicle_usd_path)
    cwd_stage = Usd.Stage.Open(str(rl_cwd.vehicle_usd_path), Usd.Stage.LoadAll)
    assert not cwd_stage.GetPrimAtPath("/veh/Part").HasAttribute("src")


def test_pxr_ar_default_search_path_resolves_bare_refs_while_blocking_cwd(tmp_path, monkeypatch):
    """``PXR_AR_DEFAULT_SEARCH_PATH`` resolves bare refs and hashes them while unrelated cwd files stay blocked."""
    pytest.importorskip("pxr")
    from pxr import Usd

    from nexus_uav._src.config import LaunchConfig, resolve

    search_dir = tmp_path / "search_root"
    cwd_dir = tmp_path / "cwd_dir"
    veh_dir = tmp_path / "vehicles"
    scene_dir = tmp_path / "scenes"
    for d in (search_dir, cwd_dir, veh_dir, scene_dir):
        d.mkdir()

    search_shared = search_dir / "shared.usda"
    search_shared.write_text('#usda 1.0\n(\n    defaultPrim = "S"\n)\ndef Xform "S"\n{\n    custom int src = 77\n}\n')
    (cwd_dir / "shared.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "S"\n)\ndef Xform "S"\n{\n    custom int src = 99\n}\n'
    )
    (veh_dir / "root.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n{\n'
        '    def Xform "Part" (\n        prepend references = @shared.usda@\n    ) {}\n'
        "}\n"
    )
    (scene_dir / "world.usda").write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n')
    cat = tmp_path / "nexus.catalog.yaml"
    cat.write_text(
        "vehicles:\n  v:\n    usd: { path: vehicles/root.usda }\nscenes:\n  s:\n    usd: { path: scenes/world.usda }\n"
    )

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("PXR_AR_DEFAULT_SEARCH_PATH", str(search_dir))
    rl = resolve(LaunchConfig(vehicle="v", scene="s", catalog=str(cat)), cache_dir=tmp_path / "cache_sp")
    assert rl.vehicle_usd_path is not None
    assert sha256_file(search_shared) in rl.tested_config.vehicle_usd.dependencies.values()

    # Clear PXR_AR_DEFAULT_SEARCH_PATH: the materialized vehicle still resolves the search_root file, not cwd.
    monkeypatch.delenv("PXR_AR_DEFAULT_SEARCH_PATH")
    stage = Usd.Stage.Open(str(rl.vehicle_usd_path), Usd.Stage.LoadAll)
    assert stage.GetPrimAtPath("/veh/Part").GetAttribute("src").Get() == 77

    # Without PXR_AR_DEFAULT_SEARCH_PATH, the colliding cwd/shared.usda stays excluded and uncomposed.
    rl_no_sp = resolve(LaunchConfig(vehicle="v", scene="s", catalog=str(cat)), cache_dir=tmp_path / "cache_nosp")
    assert rl_no_sp.vehicle_usd_path is not None
    assert not rl_no_sp.tested_config.vehicle_usd.dependencies
    stage_no_sp = Usd.Stage.Open(str(rl_no_sp.vehicle_usd_path), Usd.Stage.LoadAll)
    assert not stage_no_sp.GetPrimAtPath("/veh/Part").HasAttribute("src")

    # Ar.DefaultResolver.SetDefaultSearchPath also resolves search_root even when cwd holds a colliding shared.usda,
    # and never mutates the host process working directory for concurrent threads.
    import os
    import threading

    from pxr import Ar

    from nexus_uav._src.usd import snapshot as snapshot_mod

    stop_watch = threading.Event()
    observed_cwds: list[str] = []
    expected_cwd = os.getcwd()

    def _watch_cwd() -> None:
        while not stop_watch.is_set():
            cur = os.getcwd()
            if cur != expected_cwd:
                observed_cwds.append(cur)

    watcher = threading.Thread(target=_watch_cwd, daemon=True)
    watcher.start()
    try:
        Ar.DefaultResolver.SetDefaultSearchPath([str(search_dir)])
        try:
            rl_api = resolve(LaunchConfig(vehicle="v", scene="s", catalog=str(cat)), cache_dir=tmp_path / "cache_api")
            # Also cover the pre-hook fallback path (clear recorded state while Ar keeps search_dir configured).
            with snapshot_mod._SEARCH_PATH_LOCK:
                saved_recorded = snapshot_mod._RECORDED_DEFAULT_SEARCH_PATHS
                snapshot_mod._RECORDED_DEFAULT_SEARCH_PATHS = None
            try:
                rl_unhooked = resolve(
                    LaunchConfig(vehicle="v", scene="s", catalog=str(cat)),
                    cache_dir=tmp_path / "cache_api_unhooked",
                )
            finally:
                with snapshot_mod._SEARCH_PATH_LOCK:
                    snapshot_mod._RECORDED_DEFAULT_SEARCH_PATHS = saved_recorded
        finally:
            Ar.DefaultResolver.SetDefaultSearchPath([])
        # Missing bare ref with colliding cwd/shared.usda must keep host cwd unchanged too.
        for i in range(5):
            resolve(LaunchConfig(vehicle="v", scene="s", catalog=str(cat)), cache_dir=tmp_path / f"cache_nosp_{i}")
    finally:
        stop_watch.set()
        watcher.join(timeout=5.0)
    assert observed_cwds == []
    assert os.getcwd() == expected_cwd
    assert rl_api.vehicle_usd_path is not None
    assert sha256_file(search_shared) in rl_api.tested_config.vehicle_usd.dependencies.values()
    stage_api = Usd.Stage.Open(str(rl_api.vehicle_usd_path), Usd.Stage.LoadAll)
    assert stage_api.GetPrimAtPath("/veh/Part").GetAttribute("src").Get() == 77
    assert rl_unhooked.vehicle_usd_path is not None
    assert sha256_file(search_shared) in rl_unhooked.tested_config.vehicle_usd.dependencies.values()
    stage_unhooked = Usd.Stage.Open(str(rl_unhooked.vehicle_usd_path), Usd.Stage.LoadAll)
    assert stage_unhooked.GetPrimAtPath("/veh/Part").GetAttribute("src").Get() == 77


def test_denied_thread_cwd_isolation_raises_asset_error_on_colliding_cwd(tmp_path, monkeypatch):
    """When thread-isolated cwd switching fails and cwd collides with a bare ref, raise ``AssetError``."""
    pytest.importorskip("pxr")
    from nexus_uav._src.assets.resolver import collect_local_usd_dependencies, materialize_standalone_asset
    from nexus_uav._src.core.errors import AssetError
    from nexus_uav._src.usd import snapshot as snapshot_mod

    cwd_dir = tmp_path / "cwd_dir"
    veh_dir = tmp_path / "vehicles"
    cwd_dir.mkdir()
    veh_dir.mkdir()
    (cwd_dir / "shared.usda").write_text(
        '#usda 1.0\n(\n    defaultPrim = "S"\n)\ndef Xform "S"\n{\n    custom int src = 99\n}\n'
    )
    veh = veh_dir / "root.usda"
    veh.write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n{\n'
        '    def Xform "Part" (\n        prepend references = @shared.usda@\n    ) {}\n'
        "}\n"
    )
    monkeypatch.chdir(cwd_dir)
    monkeypatch.delenv("PXR_AR_DEFAULT_SEARCH_PATH", raising=False)
    monkeypatch.setattr(snapshot_mod, "_detach_and_chdir_thread", lambda _target: False)
    with snapshot_mod._SEARCH_PATH_LOCK:
        saved_recorded = snapshot_mod._RECORDED_DEFAULT_SEARCH_PATHS
        snapshot_mod._RECORDED_DEFAULT_SEARCH_PATHS = None
    try:
        with pytest.raises(AssetError, match=r"shared\.usda"):
            collect_local_usd_dependencies(veh)
        with pytest.raises(AssetError, match=r"shared\.usda"):
            materialize_standalone_asset(veh, sha256_file(veh), cache_dir=tmp_path / "cache")
    finally:
        with snapshot_mod._SEARCH_PATH_LOCK:
            snapshot_mod._RECORDED_DEFAULT_SEARCH_PATHS = saved_recorded


def test_stack_layers_preserves_shared_reference_and_payload_deletion_across_layers(tmp_path):
    """Stronger overlay ``delete references`` and ``delete payloads`` remove rewritten local ``.usdz`` pods cleanly."""
    pytest.importorskip("pxr")
    import zipfile

    from pxr import Usd

    from nexus_uav._src.assets.resolver import StageLayer, stack_layers
    from nexus_uav._src.usd.reader import open_stage

    proj = tmp_path / "proj"
    other_dir = tmp_path / "overlays"
    proj.mkdir()
    other_dir.mkdir()

    mesh_usdz = proj / "mesh.usdz"
    with zipfile.ZipFile(mesh_usdz, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(
            "mesh.usda",
            '#usda 1.0\n(\n    defaultPrim = "Mesh"\n)\ndef Xform "Mesh"\n{\n    custom int mesh_ok = 1\n}\n',
        )

    pod = proj / "pod.usda"
    pod.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\n'
        'def Xform "Pod"\n{\n'
        "    custom int pod_active = 1\n"
        '    def Scope "PodDevice" {}\n'
        '    def Xform "Body" (\n        prepend references = @./mesh.usdz@\n    ) {}\n'
        "}\n"
    )
    veh = proj / "vehicle.usda"
    veh.write_text(
        '#usda 1.0\n(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n{\n'
        '    def Xform "RefSlot" (\n        prepend references = @./pod.usda@\n    ) {}\n'
        '    def Xform "PayloadSlot" (\n        prepend payload = @./pod.usda@\n    ) {}\n'
        "}\n"
    )
    same_dir_overlay = proj / "remove_pod.usda"
    same_dir_overlay.write_text(
        '#usda 1.0\nover "veh"\n{\n'
        '    over "RefSlot" (\n        delete references = @./pod.usda@\n    ) {}\n'
        '    over "PayloadSlot" (\n        delete payload = @./pod.usda@\n    ) {}\n'
        "}\n"
    )
    other_dir_overlay = other_dir / "remove_pod_external.usda"
    other_dir_overlay.write_text(
        '#usda 1.0\nover "veh"\n{\n'
        '    over "RefSlot" (\n        delete references = @../proj/pod.usda@\n    ) {}\n'
        '    over "PayloadSlot" (\n        delete payload = @../proj/pod.usda@\n    ) {}\n'
        "}\n"
    )

    for idx, overlay in enumerate((same_dir_overlay, other_dir_overlay)):
        cache = tmp_path / f"cache_{idx}"
        composed = stack_layers(
            [StageLayer(path=overlay, sha256=sha256_file(overlay))],
            veh,
            sha256_file(veh),
            cache_dir=cache,
        )
        for stage in (Usd.Stage.Open(str(composed), Usd.Stage.LoadAll), open_stage(composed, cache_dir=cache)):
            for slot_path in ("/veh/RefSlot", "/veh/PayloadSlot"):
                slot = stage.GetPrimAtPath(slot_path)
                assert slot.IsValid()
                assert not slot.HasAttribute("pod_active"), f"{slot_path} retained pod_active via {overlay.name}"
                assert not stage.GetPrimAtPath(f"{slot_path}/PodDevice").IsValid()
                assert not stage.GetPrimAtPath(f"{slot_path}/Body").IsValid()


def test_snapshot_and_materialization_skip_non_asset_attributes(tmp_path, monkeypatch):
    """Materialization and anonymous cloning filter by ``Asset`` / ``AssetArray`` before reading attribute values."""
    pytest.importorskip("pxr")
    import pathlib

    from pxr import Sdf, Usd

    from nexus_uav._src.usd import snapshot as snapshot_mod
    from nexus_uav._src.usd.reader import open_stage

    proj = tmp_path / "proj"
    sub = proj / "parts"
    sub.mkdir(parents=True)
    tex = proj / "tex.png"
    tex.write_bytes(b"\x89PNG\r\n\x1a\n")
    shared = proj / "shared.usda"
    shared.write_text('#usda 1.0\n(\n    defaultPrim = "S"\n)\ndef Xform "S" {}\n')
    part = sub / "mesh.usda"
    part.write_text(
        "#usda 1.0\n"
        'def Mesh "AnimMesh" (\n'
        "    prepend references = @shared.usda@\n"
        ")\n"
        "{\n"
        "    point3f[] points.timeSamples = {\n"
        "        0: [(0, 0, 0), (1, 0, 0)],\n"
        "        1: [(0, 1, 0), (1, 1, 0)],\n"
        "    }\n"
        "    float3 customVec = (1, 2, 3)\n"
        "    asset inputs:tex = @../tex.png@\n"
        "    asset[] inputs:files.timeSamples = {\n"
        "        0: [@../tex.png@],\n"
        "    }\n"
        "}\n"
    )
    root = proj / "root.usda"
    root.write_text('#usda 1.0\n(\n    defaultPrim = "AnimMesh"\n    subLayers = [@./parts/mesh.usda@]\n)\n')

    seen_types: list[type] = []
    real_iter = snapshot_mod._iter_asset_strings
    real_rewrite = snapshot_mod._rewrite_asset_value

    def _spy_iter(value, asset_path_cls, asset_array_cls, value_block_cls):
        seen_types.append(type(value))
        return real_iter(value, asset_path_cls, asset_array_cls, value_block_cls)

    def _spy_rewrite(value, **kwargs):
        seen_types.append(type(value))
        return real_rewrite(value, **kwargs)

    monkeypatch.setattr(snapshot_mod, "_iter_asset_strings", _spy_iter)
    monkeypatch.setattr(snapshot_mod, "_rewrite_asset_value", _spy_rewrite)

    mat = snapshot_mod.materialize_self_contained_source(root, out_dir=tmp_path / "mat", cache_dir=tmp_path / "cache")
    stage = open_stage(mat, cache_dir=tmp_path / "cache")

    allowed = (Sdf.AssetPath, Sdf.AssetPathArray, Sdf.ValueBlock)
    assert seen_types and all(issubclass(t, allowed) for t in seen_types), seen_types
    mesh_prim = stage.GetPrimAtPath("/AnimMesh")
    assert pathlib.Path(mesh_prim.GetAttribute("inputs:tex").Get().path).resolve() == tex.resolve()
    assert [pathlib.Path(p.path).resolve() for p in mesh_prim.GetAttribute("inputs:files").Get(0)] == [tex.resolve()]
    assert len(mesh_prim.GetAttribute("points").Get(Usd.TimeCode(1))) == 2


def test_github_fetch_wraps_http_incomplete_read_as_asset_error(tmp_path, monkeypatch):
    """GitHub release metadata and asset body reads wrap ``http.client.IncompleteRead`` in ``AssetError``."""
    import http.client
    import json
    import re
    import urllib.request

    from nexus_uav._src.core.errors import AssetError

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token")
    url = "github://acme/drones/releases/v1.0.0/quad.usdz"

    class _FailingMetaResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            raise http.client.IncompleteRead(b"partial-meta", 64)

    class _MetaOpener:
        def open(self, req, timeout=None):
            del req, timeout
            return _FailingMetaResp()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _MetaOpener())
    with pytest.raises(AssetError, match=re.escape(f"fetching {url} failed")):
        fetch(url, "a" * 64, cache_dir=tmp_path / "cache_meta")

    class _GoodMetaResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {"assets": [{"name": "quad.usdz", "url": "https://api.github.com/repos/acme/drones/releases/assets/7"}]}
            ).encode()

    class _FailingBodyResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            del size
            raise http.client.IncompleteRead(b"partial-body", 100)

    class _BodyOpener:
        def __init__(self) -> None:
            self.calls = 0

        def open(self, req, timeout=None):
            del req, timeout
            self.calls += 1
            return _GoodMetaResp() if self.calls == 1 else _FailingBodyResp()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _BodyOpener())
    cache_body = tmp_path / "cache_body"
    with pytest.raises(AssetError, match=re.escape(f"fetching {url} failed")):
        fetch(url, "a" * 64, cache_dir=cache_body)
    assert not list(cache_body.rglob("*.tmp"))

    class _TruncatedUtf8MetaResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"assets":[{"name":"\xc3'

    class _Utf8Opener:
        def open(self, req, timeout=None):
            del req, timeout
            return _TruncatedUtf8MetaResp()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _Utf8Opener())
    with pytest.raises(AssetError, match=re.escape(f"fetching {url} failed")):
        fetch(url, "a" * 64, cache_dir=tmp_path / "cache_utf8")


def test_github_token_rejects_whitespace_and_control_chars_without_leaking_secret(tmp_path, monkeypatch):
    """Malformed GitHub tokens fail with a redacted ``AssetError`` before opening requests and never echo secrets."""
    import subprocess
    import urllib.request

    from nexus_uav._src.assets import resolver as resolver_mod
    from nexus_uav._src.core.errors import AssetError

    for var in ("NEXUS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    url = "github://acme/drones/releases/v1.0/quad.usdz"
    bad_tokens = (
        "ghp_secret\nInjected: yes",
        "ghp_secret\r\nInjected: yes",
        " ghp_secret",
        "ghp_secret ",
        "ghp_secret\x00tail",
    )

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("network opener must not run for malformed GitHub tokens")

    def _no_ambient_cli(cmd, **_kw):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(urllib.request, "build_opener", _forbid_network)
    monkeypatch.setattr(subprocess, "run", _no_ambient_cli)

    for bad in bad_tokens:
        # 1) Environment variable token rejected without echoing secret (env values can't hold null bytes).
        if "\x00" not in bad:
            monkeypatch.setenv("NEXUS_GITHUB_TOKEN", bad)
            with pytest.raises(AssetError, match="invalid whitespace or control characters") as exc_env:
                fetch(url, "a" * 64, cache_dir=tmp_path / "cache_env")
            assert "ghp_secret" not in str(exc_env.value)
            assert "Injected" not in str(exc_env.value)
            monkeypatch.delenv("NEXUS_GITHUB_TOKEN")

        # 2) Plugin auth callback (string and mapping) rejected without echoing secret.
        for cb in (lambda tok=bad: tok, lambda tok=bad: {"token": tok}):
            with pytest.raises(AssetError, match="invalid whitespace or control characters") as exc_cb:
                fetch(url, "a" * 64, cache_dir=tmp_path / "cache_cb", auth={"github": cb})
            assert "ghp_secret" not in str(exc_cb.value)
            assert "Injected" not in str(exc_cb.value)

    # 3) Multi-line `gh auth token` output and malformed `git credential fill` password also fail redacted.
    def _gh_multiline(cmd, **_kw):
        if cmd[:3] == ["gh", "auth", "token"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ghp_secret\nInjected: yes\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _gh_multiline)
    with pytest.raises(AssetError, match="invalid whitespace or control characters") as exc_gh:
        fetch(url, "a" * 64, cache_dir=tmp_path / "cache_gh")
    assert "ghp_secret" not in str(exc_gh.value)
    assert "Injected" not in str(exc_gh.value)

    # 4) ValueError raised by urllib/http.client on a malformed header value converts to a redacted AssetError.
    class _ValueErrorOpener:
        def open(self, req, timeout=None):
            del req, timeout
            raise ValueError("Invalid header value b'Bearer ghp_secret\\nInjected: yes'")

    monkeypatch.setenv("NEXUS_GITHUB_TOKEN", "ghp_valid_token")
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _ValueErrorOpener())
    with pytest.raises(AssetError, match="invalid request URL or header value") as exc_val:
        resolver_mod._download_github(url, tmp_path / "out.usdz", 5.0)
    assert "ghp_secret" not in str(exc_val.value)
    assert "Injected" not in str(exc_val.value)
    assert exc_val.value.__cause__ is None


def test_swapped_symlink_dependencies_change_hashes_and_fail_receipt_verification(tmp_path):
    """Swapping two symlinks to distinct calibration files updates dependency digests and fails receipt verification."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import local_usd_dependencies, stage_hash
    from nexus_uav._src.config.catalog import _materialize_asset, load_catalog

    cal_a = tmp_path / "cal_a.usda"
    cal_a.write_text('#usda 1.0\n(\n    defaultPrim = "Cal"\n)\ndef Xform "Cal"\n{\n    custom float gain = 1.0\n}\n')
    cal_b = tmp_path / "cal_b.usda"
    cal_b.write_text('#usda 1.0\n(\n    defaultPrim = "Cal"\n)\ndef Xform "Cal"\n{\n    custom float gain = 9.0\n}\n')

    left = tmp_path / "left.usda"
    right = tmp_path / "right.usda"
    left.symlink_to(cal_a)
    right.symlink_to(cal_b)

    veh = tmp_path / "veh.usda"
    veh.write_text(
        "#usda 1.0\n"
        '(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n'
        "{\n"
        '    def Xform "Left" (\n        prepend references = @./left.usda@\n    ) {}\n'
        '    def Xform "Right" (\n        prepend references = @./right.usda@\n    ) {}\n'
        "}\n"
    )
    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text("vehicles:\n  v:\n    usd: { path: veh.usda }\n")

    deps_before = local_usd_dependencies(veh)
    hash_before = stage_hash(veh)
    assert deps_before == {"left.usda": sha256_file(cal_a), "right.usda": sha256_file(cal_b)}

    cat = load_catalog(cat_file)
    ref = cat.vehicles["v"].usd
    assert ref is not None
    assert _materialize_asset(ref) == veh.resolve()

    # Swap symlink targets: same file bytes on disk, opposite authored bindings.
    left.unlink()
    right.unlink()
    left.symlink_to(cal_b)
    right.symlink_to(cal_a)

    deps_after = local_usd_dependencies(veh)
    hash_after = stage_hash(veh)
    assert deps_after == {"left.usda": sha256_file(cal_b), "right.usda": sha256_file(cal_a)}
    assert deps_after != deps_before
    assert hash_after != hash_before
    with pytest.raises(ValueError, match="asset dependency hash mismatch"):
        _materialize_asset(ref)

    # Wrapper files with the same bytes reached through swapped symlinks still distinguish their distinct child assets.
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "cal.bin").write_bytes(b"calib-a")
    (dir_b / "cal.bin").write_bytes(b"calib-b")
    wrap_text = '#usda 1.0\n(\n    defaultPrim = "Wrap"\n)\ndef Xform "Wrap"\n{\n    asset nexus:cal = @./cal.bin@\n}\n'
    (dir_a / "wrap.usda").write_text(wrap_text)
    (dir_b / "wrap.usda").write_text(wrap_text)
    w_left = tmp_path / "w_left.usda"
    w_right = tmp_path / "w_right.usda"
    w_left.symlink_to(dir_a / "wrap.usda")
    w_right.symlink_to(dir_b / "wrap.usda")
    veh_wrap = tmp_path / "veh_wrap.usda"
    veh_wrap.write_text(
        "#usda 1.0\n"
        '(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n'
        "{\n"
        '    def Xform "Left" (\n        prepend references = @./w_left.usda@\n    ) {}\n'
        '    def Xform "Right" (\n        prepend references = @./w_right.usda@\n    ) {}\n'
        "}\n"
    )
    wrap_deps_before = local_usd_dependencies(veh_wrap)
    w_left.unlink()
    w_right.unlink()
    w_left.symlink_to(dir_b / "wrap.usda")
    w_right.symlink_to(dir_a / "wrap.usda")
    wrap_deps_after = local_usd_dependencies(veh_wrap)
    assert wrap_deps_after != wrap_deps_before


def test_deleted_and_ordered_symlink_refs_and_self_referencing_symlink_pod(tmp_path):
    """Redirected ``deletedItems``/``orderedItems`` symlinks update dependency digests and self-referencing pods terminate."""
    pytest.importorskip("pxr")

    from nexus_uav._src.assets.resolver import local_usd_dependencies, stage_hash
    from nexus_uav._src.config.catalog import _materialize_asset, load_catalog

    # 1) Redirecting a symlink referenced only through `deletedItems` or `orderedItems` updates dependency digests.
    pod_a = tmp_path / "pod_a.usda"
    pod_a.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod" { custom int v = 1 }\n')
    pod_b = tmp_path / "pod_b.usda"
    pod_b.write_text('#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod" { custom int v = 2 }\n')
    del_link = tmp_path / "removed_pod.usda"
    ord_link = tmp_path / "ordered_pod.usda"
    del_link.symlink_to(pod_a)
    ord_link.symlink_to(pod_a)

    veh = tmp_path / "veh_listops.usda"
    veh.write_text(
        "#usda 1.0\n"
        '(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n'
        "{\n"
        '    def Xform "Mount" (\n'
        "        delete references = @./removed_pod.usda@\n"
        "        reorder references = [@./ordered_pod.usda@]\n"
        "    ) {}\n"
        "}\n"
    )
    cat_file = tmp_path / "nexus.catalog.yaml"
    cat_file.write_text("vehicles:\n  v:\n    usd: { path: veh_listops.usda }\n")

    deps_before = local_usd_dependencies(veh)
    assert deps_before == {"ordered_pod.usda": sha256_file(pod_a), "removed_pod.usda": sha256_file(pod_a)}
    cat = load_catalog(cat_file)
    ref = cat.vehicles["v"].usd
    assert ref is not None
    assert _materialize_asset(ref) == veh.resolve()

    del_link.unlink()
    del_link.symlink_to(pod_b)
    deps_after_del = local_usd_dependencies(veh)
    assert deps_after_del["removed_pod.usda"] == sha256_file(pod_b)
    assert deps_after_del != deps_before
    with pytest.raises(ValueError, match="asset dependency hash mismatch"):
        _materialize_asset(ref)

    ord_link.unlink()
    ord_link.symlink_to(pod_b)
    deps_after_ord = local_usd_dependencies(veh)
    assert deps_after_ord["ordered_pod.usda"] == sha256_file(pod_b)
    assert deps_after_ord != deps_after_del

    # 2) A symlinked pod carrying an asset-valued attribute pointing back to itself terminates without RecursionError.
    real_pod = tmp_path / "real_pod.usda"
    real_pod.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Pod"\n)\ndef Xform "Pod"\n{\n    asset nexus:selfRef = @./pod_link.usda@\n}\n'
    )
    pod_link = tmp_path / "pod_link.usda"
    pod_link.symlink_to(real_pod)
    veh_self = tmp_path / "veh_self.usda"
    veh_self.write_text(
        "#usda 1.0\n"
        '(\n    defaultPrim = "veh"\n)\n'
        'def Xform "veh"\n'
        "{\n"
        '    def Xform "PodMount" (\n        prepend references = @./pod_link.usda@\n    ) {}\n'
        "}\n"
    )
    self_deps = local_usd_dependencies(veh_self)
    assert self_deps["pod_link.usda"] == sha256_file(real_pod)
    assert self_deps["pod_link.usda -> pod_link.usda"] == sha256_file(real_pod)
    assert len(stage_hash(veh_self)) == 64
    assert local_usd_dependencies(pod_link) == {"pod_link.usda": sha256_file(real_pod)}
    assert len(stage_hash(pod_link)) == 64


def test_local_usd_value_clips_tracked_in_dependencies_stage_hash_and_materialization(tmp_path, monkeypatch):
    """OpenUSD value clips (``clips``) enter dependency hashes, ``stage_hash``, and snapshot anchoring."""
    pytest.importorskip("pxr")
    import zipfile

    from pxr import Usd

    from nexus_uav._src.assets.resolver import local_usd_dependencies, stage_hash
    from nexus_uav._src.config.catalog import _materialize_asset, load_catalog
    from nexus_uav._src.usd.snapshot import materialize_self_contained_source, open_isolated_stage

    scene_dir = tmp_path / "scene_proj"
    scene_dir.mkdir()
    clip = scene_dir / "clip.usda"
    clip.write_text('#usda 1.0\ndef Xform "World" {\n    double val.timeSamples = { 1: 42.0 }\n}\n')
    manifest = scene_dir / "manifest.usda"
    manifest.write_text('#usda 1.0\ndef Xform "World" {\n    double val\n}\n')
    tpl_clip = scene_dir / "tpl_clip.001.usda"
    tpl_clip.write_text('#usda 1.0\ndef Xform "World" {\n    double tplVal.timeSamples = { 1: 7.0 }\n}\n')
    # Add a small .usdz reference so materialize_self_contained_source writes a rewritten copy in out_dir.
    prop_usdz = scene_dir / "prop.usdz"
    with zipfile.ZipFile(prop_usdz, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("prop.usda", '#usda 1.0\n(\n    defaultPrim = "Prop"\n)\ndef Xform "Prop" {}\n')

    scene = scene_dir / "scene.usda"
    scene.write_text(
        "#usda 1.0\n"
        '(\n    defaultPrim = "World"\n)\n'
        'def Xform "World" (\n'
        "    clips = {\n"
        "        dictionary default = {\n"
        "            asset[] assetPaths = [@./clip.usda@]\n"
        "            asset manifestAssetPath = @./manifest.usda@\n"
        '            string primPath = "/World"\n'
        "            double2[] times = [(1, 1)]\n"
        "            double2[] active = [(1, 0)]\n"
        "        }\n"
        "        dictionary tpl = {\n"
        '            string templateAssetPath = "./tpl_clip.###.usda"\n'
        '            string primPath = "/World"\n'
        "            double templateStartTime = 1\n"
        "            double templateEndTime = 1\n"
        "            double templateStride = 1\n"
        "        }\n"
        "    }\n"
        ")\n"
        "{\n"
        '    def Xform "PropRef" (\n'
        "        prepend references = @./prop.usdz@\n"
        "    ) {}\n"
        "}\n"
    )
    cat_file = scene_dir / "nexus.catalog.yaml"
    cat_file.write_text("scenes:\n  clipped:\n    usd: { path: scene.usda }\n")

    deps_before = local_usd_dependencies(scene)
    assert deps_before["clip.usda"] == sha256_file(clip)
    assert deps_before["manifest.usda"] == sha256_file(manifest)
    assert deps_before["tpl_clip.001.usda"] == sha256_file(tpl_clip)
    hash_before = stage_hash(scene)

    cat = load_catalog(cat_file)
    ref = cat.scenes["clipped"].usd
    assert _materialize_asset(ref) == scene.resolve()

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    # Opening through open_isolated_stage and materialize_self_contained_source resolves relative clips cleanly.
    iso_stage = open_isolated_stage(scene, cache_dir=tmp_path / "cache")
    assert iso_stage.GetPrimAtPath("/World").GetAttribute("val").Get(1) == pytest.approx(42.0)

    mat_path = materialize_self_contained_source(scene, out_dir=tmp_path / "mat_out", cache_dir=tmp_path / "cache")
    assert mat_path.parent == (tmp_path / "mat_out").resolve()
    mat_stage = Usd.Stage.Open(str(mat_path))
    assert mat_stage.GetPrimAtPath("/World").GetAttribute("val").Get(1) == pytest.approx(42.0)

    # Editing clip.usda updates local_usd_dependencies() and stage_hash(), and fails receipt verification.
    clip.write_text('#usda 1.0\ndef Xform "World" {\n    double val.timeSamples = { 1: 99.0 }\n}\n')
    deps_after = local_usd_dependencies(scene)
    assert deps_after["clip.usda"] == sha256_file(clip)
    assert deps_after != deps_before
    assert stage_hash(scene) != hash_before
    with pytest.raises(ValueError, match="asset dependency hash mismatch"):
        _materialize_asset(ref)

    # Earlier isolated stage stays isolated from the later edit on disk.
    assert iso_stage.GetPrimAtPath("/World").GetAttribute("val").Get(1) == pytest.approx(42.0)


def test_template_asset_path_clips_canonicalize_stage_hash_and_isolate_open_stages(tmp_path, monkeypatch):
    """``templateAssetPath`` clips hash by content across directories/copies and isolate open stages from edits."""
    pytest.importorskip("pxr")
    from pxr import Sdf

    from nexus_uav._src.assets.resolver import (
        StageLayer,
        materialize_standalone_asset,
        stack_layers,
        stage_hash,
    )
    from nexus_uav._src.usd.snapshot import open_isolated_stage

    scene_text = (
        "#usda 1.0\n"
        '(\n    defaultPrim = "World"\n)\n'
        'def Xform "World" (\n'
        "    clips = {\n"
        "        dictionary tpl = {\n"
        '            string templateAssetPath = "./tpl_clip.###.usda"\n'
        '            string primPath = "/World"\n'
        "            double templateStartTime = 1\n"
        "            double templateEndTime = 1\n"
        "            double templateStride = 1\n"
        "        }\n"
        "    }\n"
        ")\n"
        "{\n"
        "    double tplVal\n"
        "}\n"
    )
    clip_v1 = '#usda 1.0\ndef Xform "World" {\n    double tplVal.timeSamples = { 1: 7.0 }\n}\n'
    clip_v2 = '#usda 1.0\ndef Xform "World" {\n    double tplVal.timeSamples = { 1: 19.0 }\n}\n'

    dir_a = tmp_path / "checkout_a"
    dir_b = tmp_path / "checkout_b"
    dir_a.mkdir()
    dir_b.mkdir()
    scene_a = dir_a / "scene.usda"
    scene_b = dir_b / "scene.usda"
    clip_a = dir_a / "tpl_clip.001.usda"
    clip_b = dir_b / "tpl_clip.001.usda"
    scene_a.write_text(scene_text)
    scene_b.write_text(scene_text)
    clip_a.write_text(clip_v1)
    clip_b.write_text(clip_v1)

    overlay = tmp_path / "noop_overlay.usda"
    overlay.write_text("#usda 1.0\n")

    # 1) Same stage_hash across two checkouts and materialized standalone / stacked copies.
    hash_a = stage_hash(scene_a)
    hash_b = stage_hash(scene_b)
    assert hash_a == hash_b

    mat_a = materialize_standalone_asset(scene_a, sha256_file(scene_a), cache_dir=tmp_path / "cache_mat")
    assert stage_hash(mat_a) == hash_a

    stacked_a = stack_layers(
        [StageLayer(path=overlay, sha256=sha256_file(overlay))],
        scene_a,
        sha256_file(scene_a),
        cache_dir=tmp_path / "cache_stack",
    )
    stacked_b = stack_layers(
        [StageLayer(path=overlay, sha256=sha256_file(overlay))],
        scene_b,
        sha256_file(scene_b),
        cache_dir=tmp_path / "cache_stack2",
    )
    assert stage_hash(stacked_a) == stage_hash(stacked_b)

    # 2) open_isolated_stage ignores unsaved in-memory Sdf.Layer edits and later on-disk edits (even before lazy reads).
    global_clip_layer = Sdf.Layer.FindOrOpen(str(clip_a))
    assert global_clip_layer is not None
    global_clip_layer.SetTimeSample(Sdf.Path("/World.tplVal"), 1.0, 777.0)

    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    iso_stage = open_isolated_stage(scene_a, cache_dir=tmp_path / "cache_iso")
    # Mutate tpl_clip.001.usda on disk BEFORE lazily reading tplVal from iso_stage.
    clip_a.write_text(clip_v2)
    assert iso_stage.GetPrimAtPath("/World").GetAttribute("tplVal").Get(1) == pytest.approx(7.0)

    # 3) Editing only tpl_clip.001.usda changes stage_hash() and a fresh isolated stage reads the new value.
    hash_after = stage_hash(scene_a)
    assert hash_after != hash_a
    fresh_stage = open_isolated_stage(scene_a, cache_dir=tmp_path / "cache_iso")
    assert fresh_stage.GetPrimAtPath("/World").GetAttribute("tplVal").Get(1) == pytest.approx(19.0)


def test_github_download_non_json_http_200_reports_decode_error(tmp_path, monkeypatch):
    """HTTP 200 non-JSON responses from the GitHub Releases API report a decode error rather than URL/header error."""
    import io
    import urllib.request

    from nexus_uav._src.core.errors import AssetError

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    class _FakeOpener:
        def open(self, req, timeout=None):
            return _FakeResp(b"<html>gateway page</html>")

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token_value")
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _FakeOpener())

    with pytest.raises(AssetError) as exc_info:
        fetch("github://acme/assets/releases/v1.0/a.usdz", "0" * 64, cache_dir=tmp_path / "cache")
    msg = str(exc_info.value)
    assert "invalid request URL or header value" not in msg
    assert "Expecting value" in msg


def test_github_auth_callback_never_leaks_partial_repr_or_exception_secrets(tmp_path, monkeypatch, capsys):
    """GitHub auth callback errors never leak credentials through ``repr`` of partials or raw exception text."""
    import functools

    from nexus_uav._src.assets.resolver import _resolve_github_token
    from nexus_uav._src.cli.main import main as cli_main
    from nexus_uav._src.config.catalog import CatalogSource
    from nexus_uav._src.core.errors import AssetError

    for var in ("NEXUS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    url = "github://acme/assets/releases/v1.0/quad.usdz"

    # 1) functools.partial returning an unusable mapping names the type ("partial") and never leaks bound kwargs.
    partial_cb = functools.partial(dict, access_token="ghp_secret_leak_test")
    with pytest.raises(AssetError) as exc_partial:
        _resolve_github_token(url, partial_cb)
    partial_msg = str(exc_partial.value)
    assert "partial" in partial_msg
    assert "ghp_secret_leak_test" not in partial_msg

    # 2) Raising auth callback reports only the exception type name without echoing secret text or chaining __cause__.
    def _failing_cb():
        raise RuntimeError("upstream token exchange failed for ghp_secret_exc_test")

    with pytest.raises(AssetError) as exc_raise:
        _resolve_github_token(url, _failing_cb)
    raise_msg = str(exc_raise.value)
    assert "RuntimeError" in raise_msg
    assert "ghp_secret_exc_test" not in raise_msg
    assert exc_raise.value.__cause__ is None

    # 3) End-to-end command-line tool stderr path also keeps secrets out of stderr when fetching with bad callbacks.
    scene_usd = tmp_path / "empty.usda"
    scene_usd.write_text('#usda 1.0\n(\n    defaultPrim = "World"\n)\ndef Xform "World" {}\n', encoding="utf-8")
    cat_path = tmp_path / "plugin.catalog.yaml"
    cat_path.write_text(
        "assets:\n"
        "  base: github://acme/assets/releases/v1.0\n"
        "vehicles:\n"
        "  secret_quad:\n"
        f"    usd: {{ name: quad, sha256: {'a' * 64} }}\n"
        "scenes:\n"
        "  local_empty:\n"
        f"    usd: {{ path: {scene_usd} }}\n",
        encoding="utf-8",
    )
    import importlib

    resolve_mod = importlib.import_module("nexus_uav._src.config.resolve")
    monkeypatch.setenv("NEXUS_ASSET_CACHE", str(tmp_path / "cache"))
    for cb, forbidden in ((partial_cb, "ghp_secret_leak_test"), (_failing_cb, "ghp_secret_exc_test")):
        src = CatalogSource(kind="plugin", name="acme", path=cat_path).with_runtime(auth={"github": cb})
        monkeypatch.setattr("nexus_uav._src.config.catalog.catalog_sources", lambda path=None, s=src: [s])
        monkeypatch.setattr(resolve_mod, "catalog_sources", lambda path=None, s=src: [s])
        with pytest.raises(SystemExit) as exit_info:
            cli_main(["run", "--vehicle", "secret_quad", "--scene", "local_empty"])
        exit_text = str(exit_info.value)
        assert "github://acme/assets/releases/v1.0/quad-" in exit_text
        assert forbidden not in exit_text
        captured = capsys.readouterr()
        assert forbidden not in captured.err
        assert forbidden not in captured.out


def test_local_udim_asset_paths_rejected_explicitly_across_snapshot_and_hash(tmp_path):
    """External local U-Dimension (UDIM) tiled asset paths fail loudly rather than silently dropping tile files."""
    pytest.importorskip("pxr")
    import zipfile

    from nexus_uav._src.assets.resolver import (
        local_usd_dependencies,
        materialize_standalone_asset,
        sha256_file,
        stage_hash,
    )
    from nexus_uav._src.core.errors import AssetValueError
    from nexus_uav._src.usd.snapshot import UsdAssetResolutionError, open_isolated_stage

    tex_dir = tmp_path / "textures"
    tex_dir.mkdir()
    (tex_dir / "paint.1001.png").write_bytes(b"tile-1001")
    (tex_dir / "paint.1002.png").write_bytes(b"tile-1002")

    mat_usd = tmp_path / "material.usda"
    mat_usd.write_text(
        "#usda 1.0\n"
        '(\n    defaultPrim = "World"\n)\n'
        'def Xform "World" {\n'
        '    def Material "PaintMat" {\n'
        '        def Shader "Tex" {\n'
        "            asset inputs:file = @./textures/paint.<UDIM>.png@\n"
        "        }\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    with pytest.raises(AssetValueError, match="UDIM"):
        local_usd_dependencies(mat_usd)
    with pytest.raises(AssetValueError, match="UDIM"):
        stage_hash(mat_usd)
    with pytest.raises(AssetValueError, match="UDIM"):
        materialize_standalone_asset(mat_usd, sha256_file(mat_usd), cache_dir=tmp_path / "cache")
    with pytest.raises(UsdAssetResolutionError, match="UDIM") as exc_iso:
        open_isolated_stage(mat_usd, cache_dir=tmp_path / "cache")
    assert isinstance(exc_iso.value, ValueError)

    # Packaging the same material and its tiles into a content-addressed .usdz archive remains supported.
    packed_usdz = tmp_path / "material.usdz"
    with zipfile.ZipFile(packed_usdz, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("material.usda", mat_usd.read_bytes())
        zf.writestr("textures/paint.1001.png", b"tile-1001")
        zf.writestr("textures/paint.1002.png", b"tile-1002")

    assert local_usd_dependencies(packed_usdz) == {}
    assert stage_hash(packed_usdz) == sha256_file(packed_usdz)
    assert materialize_standalone_asset(packed_usdz, sha256_file(packed_usdz), cache_dir=tmp_path / "cache") == (
        packed_usdz.resolve()
    )
    packed_stage = open_isolated_stage(packed_usdz, cache_dir=tmp_path / "cache")
    assert packed_stage.GetPrimAtPath("/World/PaintMat/Tex").IsValid()
