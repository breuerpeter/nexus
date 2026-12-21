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
