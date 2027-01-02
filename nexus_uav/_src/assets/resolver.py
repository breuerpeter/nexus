"""Content-addressed asset resolver: fetch a remote asset to a verified local cache.

Hosting is content-addressed: the asset's sha256 is in its URL key, which gives three
things at once. CloudFront caches immutable URLs forever with no invalidations. The hash is
the version pin, because assets are inputs to a run, so a run references ``{url, sha256}`` and is
reproducible. Matching blobs also deduplicate. The runtime path uses pure stdlib (urllib and hashlib)
with no Amazon Web Services (AWS) dependencies, so it stays light for the standalone runtime and handles
public-read Content Delivery Network (CDN) ``https://`` URLs, ``file://`` URLs, and authenticated
``github://`` private GitHub Release assets without extra packages. For ``s3://`` URLs, boto3 fetches
with the credentials the catalog's plugin supplies, else through the standard credential chain: the
environment, a profile, an instance profile, or ``aws sso login``. The ``s3`` extra,
``nexus-uav[s3]``, installs boto3, and a plain install carries no AWS package.

Multi-file Universal Scene Description (USD) assets ship as a single self-contained ``.usdz``, one blob
that ``newton.add_usd`` or Isaac Lab ``UsdFileCfg`` open in place, so one sha256 pins the whole asset.
"""

from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import os
import posixpath
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nexus_uav._src.core.cache_root import cache_root
from nexus_uav._src.core.errors import AssetError, AssetValueError
from nexus_uav._src.core.plugins import AuthConfig, resolve_auth_callable
from nexus_uav._src.usd.snapshot import (
    ANCHORED_REFS_KEY,
    SOURCE_PATH_KEY,
    USD_LAYER_EXTENSIONS,
    UsdAssetResolutionError,
    _context_search_paths,
    check_no_local_udim,
    clone_anonymous_layer_stack,
    layer_real_path,
    materialize_self_contained_source,
    open_isolated_stage,
    resolve_clip_template_matches,
    resolve_local_usd_asset_parts,
    resolver_context_for_asset,
)

# Hosted assets sit on a flat, content-addressed scheme under a catalog's base:
# ``<base>/assets/<kind>/<name>-<sha256>.<ext>``, where ``<kind>`` is the whole folder under
# ``assets/``: ``usd/vehicles`` and ``usd/scenes`` for the self-contained ``.usdz`` files and their
# ``.glb`` previews, ``usd/layers`` for the layers a composed vehicle entry stacks over its base,
# ``policies`` for an example's exported ``.pt`` policy. For a ``github://owner/repo/releases/<tag>``
# base, GitHub Releases uses flat filenames under the tag: ``<base>/<name>-<sha256>.<ext>``.


@dataclass(frozen=True, slots=True)
class StageLayer:
    """One USD layer entry passed to :func:`stack_layers`.

    With ``mount=None``, ``path`` stacks as a standard OpenUSD sublayer. With ``mount`` set to a mount
    prim name or path on the vehicle, ``path`` mounts as an OpenUSD Reference under that mount prim.
    """

    path: Path
    sha256: str
    mount: str | None = None
    prim: str | None = None


def hosted_url(base: str, kind: str, name: str, sha256: str, ext: str = "usdz") -> str:
    """URL of a content-addressed hosted asset under *base*. ``kind`` is the folder under
    ``assets/``: ``usd/vehicles``, ``usd/scenes``, ``usd/layers`` or ``policies``.

    The scheme of *base* decides how :func:`fetch` reads it: ``https://`` anonymously, ``file://``
    from disk, ``github://`` through GitHub Releases authentication, and ``s3://`` through boto3's
    credential chain. An entry that carries a full URL of its own never reaches here.
    """
    if urllib.parse.urlparse(base).scheme == "github":
        return f"{base.rstrip('/')}/{name}-{sha256}.{ext}"
    return f"{base.rstrip('/')}/assets/{kind}/{name}-{sha256}.{ext}"


def default_cache() -> Path:
    """Local content-addressed cache; override with ``$NEXUS_ASSET_CACHE``.

    In a source checkout downloads land in the repo's ``assets/cache/``, gitignored, alongside
    ``assets/local/``; an installed package with no repo tree falls back to ``assets/`` in the cache root.
    """
    env = os.environ.get("NEXUS_ASSET_CACHE")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[3]
    if (repo / "pyproject.toml").exists():
        return repo / "assets" / "cache"
    return cache_root() / "assets"


def sha256_file(path: str | Path, _chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_chunk), b""):
            h.update(block)
    return h.hexdigest()


def _parse_github_url(url: str) -> tuple[str, str, str, str]:
    """Parse ``github://owner/repo/releases/<tag>/<filename>`` into ``(owner, repo, tag, filename)``."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "github" or parsed.query or parsed.fragment:
        raise AssetValueError(
            f"invalid github:// asset URL {url!r}; expected github://owner/repo/releases/<tag>/<filename>"
        )
    owner = parsed.netloc
    raw_parts = parsed.path.lstrip("/").split("/") if parsed.path.startswith("/") else []
    if (
        not owner
        or any(ch.isspace() for ch in owner)
        or len(raw_parts) < 4
        or raw_parts[1] != "releases"
        or any(not seg or seg in (".", "..") for seg in raw_parts)
    ):
        raise AssetValueError(
            f"invalid github:// asset URL {url!r}; expected github://owner/repo/releases/<tag>/<filename>"
        )
    repo = raw_parts[0]
    tag = urllib.parse.unquote("/".join(raw_parts[2:-1]))
    filename = urllib.parse.unquote(raw_parts[-1])
    if (
        not repo
        or not tag
        or not filename
        or any(ch.isspace() for ch in repo)
        or "/" in filename
        or "\\" in filename
        or filename in (".", "..")
    ):
        raise AssetValueError(
            f"invalid github:// asset URL {url!r}; expected github://owner/repo/releases/<tag>/<filename>"
        )
    return owner, repo, tag, filename


def _github_host(api_base: str) -> tuple[str, str]:
    """Return ``(scheme, hostname)`` for ``gh`` and ``git credential fill`` derived from *api_base*."""
    parsed = urllib.parse.urlparse(api_base)
    scheme = (parsed.scheme or "https").lower()
    host = (parsed.hostname or "").lower()
    if not host or host == "api.github.com":
        return scheme, "github.com"
    if host.startswith("api."):
        return scheme, host.removeprefix("api.")
    return scheme, host


def _validate_github_token(token: str, *, url: str) -> str:
    """Reject whitespace, control, or non-printable characters in a GitHub token without echoing it."""
    if not token or any(ord(ch) < 0x21 or ord(ch) > 0x7E for ch in token):
        raise AssetError(f"fetching {url} failed: GitHub token contains invalid whitespace or control characters")
    return token


def _redact_token(message: str, token: str) -> str:
    """Scrub a GitHub token out of an exception message before surfacing it."""
    return message.replace(token, "[redacted]") if token and token in message else message


def _resolve_github_token(
    url: str,
    auth_provider: Callable[[], Any] | None = None,
    *,
    api_base: str | None = None,
) -> str:
    """Resolve a GitHub token through the plugin auth hook, env vars, ``gh auth token``, or ``git credential fill``."""
    if auth_provider is not None:
        try:
            provided = auth_provider()
        except Exception as exc:
            raise AssetError(
                f"fetching {url} needs the credentials its catalog's plugin supplies, which failed "
                f"({type(exc).__name__})"
            ) from None
        if provided is not None:
            if isinstance(provided, Mapping):
                token_val = provided.get("token")
                if isinstance(token_val, str) and token_val:
                    return _validate_github_token(token_val, url=url)
            elif isinstance(provided, str) and provided:
                return _validate_github_token(provided, url=url)
            cb_name = getattr(auth_provider, "__qualname__", None) or type(auth_provider).__name__
            raise AssetError(
                f"fetching {url}: plugin github auth callback {cb_name} returned an unusable value "
                f"({type(provided).__name__}); expected a non-empty token string, a mapping with a non-empty "
                "'token' string, or None to fall back to ambient credentials"
            )

    for env_var in ("NEXUS_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        value = os.environ.get(env_var)
        if value:
            return _validate_github_token(value, url=url)

    effective_api = (
        api_base if api_base is not None else os.environ.get("NEXUS_GITHUB_API_URL", "https://api.github.com")
    ).rstrip("/")
    scheme, host = _github_host(effective_api)

    try:
        proc = subprocess.run(
            ["gh", "auth", "token", "--hostname", host],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            raw_out = proc.stdout.removesuffix("\r\n").removesuffix("\n")
            if raw_out:
                return _validate_github_token(raw_out, url=url)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        pass

    try:
        git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        proc = subprocess.run(
            ["git", "credential", "fill"],
            input=f"protocol={scheme}\nhost={host}\n\n",
            capture_output=True,
            text=True,
            env=git_env,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("password="):
                    password = line.partition("=")[2]
                    if password:
                        return _validate_github_token(password, url=url)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        pass

    raise AssetError(
        f"fetching {url} needs GitHub authentication: set NEXUS_GITHUB_TOKEN, GH_TOKEN, or GITHUB_TOKEN, "
        f"sign in with `gh auth login`, or configure a git credential helper for {host}"
    )


class _NoAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTP redirect handler that strips ``Authorization`` when crossing origins (such as GitHub to storage)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        src = urllib.parse.urlparse(req.full_url)
        dst = urllib.parse.urlparse(new_req.full_url)
        if (src.scheme.lower(), src.netloc.lower()) != (dst.scheme.lower(), dst.netloc.lower()):
            for header_dict in (new_req.headers, new_req.unredirected_hdrs):
                for key in list(header_dict):
                    if key.lower() in ("authorization", "x-github-api-version"):
                        del header_dict[key]
        return new_req


def _download_github(url: str, dst: Path, timeout: float, auth_provider: Callable[[], Any] | None = None) -> None:
    """Download a private GitHub Release asset via the GitHub Releases API."""
    owner, repo, tag, filename = _parse_github_url(url)
    api_base = os.environ.get("NEXUS_GITHUB_API_URL", "https://api.github.com").rstrip("/")
    token = _validate_github_token(_resolve_github_token(url, auth_provider, api_base=api_base), url=url)
    quoted_tag = urllib.parse.quote(tag, safe="/")
    release_url = f"{api_base}/repos/{owner}/{repo}/releases/tags/{quoted_tag}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(), _NoAuthRedirectHandler())

    try:
        meta_req = urllib.request.Request(
            release_url,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "nexus-uav",
            },
        )
        with opener.open(meta_req, timeout=timeout) as resp:
            release = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise AssetError(
                f"fetching {url} failed: GitHub rejected authentication (HTTP {exc.code}); "
                f"check token permissions for {owner}/{repo}"
            ) from exc
        if exc.code == 404:
            raise AssetError(
                f"fetching {url} failed: release tag {tag!r} not found in {owner}/{repo} "
                "(HTTP 404; verify repository, tag, and token access)"
            ) from exc
        raise AssetError(f"fetching {url} failed: GitHub API returned HTTP {exc.code}") from exc
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        json.JSONDecodeError,
        UnicodeDecodeError,
        OSError,
    ) as exc:
        raise AssetError(f"fetching {url} failed: {_redact_token(str(exc), token)}") from exc
    except ValueError:
        raise AssetError(f"fetching {url} failed: invalid request URL or header value") from None

    assets = release.get("assets") if isinstance(release, dict) else None
    if not isinstance(assets, list):
        raise AssetError(f"fetching {url} failed: unexpected GitHub release response payload")
    asset = next((item for item in assets if isinstance(item, dict) and item.get("name") == filename), None)
    if asset is None or not isinstance(asset.get("url"), str) or not asset["url"]:
        available = sorted(str(item["name"]) for item in assets if isinstance(item, dict) and item.get("name"))
        listed = ", ".join(available) if available else "none"
        raise AssetError(
            f"fetching {url} failed: asset {filename!r} not found in release {tag!r} of {owner}/{repo} "
            f"(available assets: {listed})"
        )

    try:
        download_req = urllib.request.Request(
            asset["url"],
            headers={
                "Accept": "application/octet-stream",
                "Authorization": f"Bearer {token}",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "nexus-uav",
            },
        )
        with opener.open(download_req, timeout=timeout) as resp, open(dst, "wb") as out:
            shutil.copyfileobj(resp, out)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise AssetError(
                f"fetching {url} failed: GitHub rejected asset download authentication (HTTP {exc.code})"
            ) from exc
        if exc.code == 404:
            raise AssetError(f"fetching {url} failed: release asset {filename!r} returned HTTP 404") from exc
        raise AssetError(f"fetching {url} failed: asset download returned HTTP {exc.code}") from exc
    except ValueError:
        raise AssetError(f"fetching {url} failed: invalid request URL or header value") from None
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        raise AssetError(f"fetching {url} failed: {_redact_token(str(exc), token)}") from exc


def _download_s3(url: str, dst: Path, timeout: float, credentials: Callable[[], dict[str, str]] | None) -> None:
    """Download an ``s3://`` asset with boto3, with the session keyword arguments *credentials* returns, else
    through the standard AWS credential chain.

    boto3 comes from the ``s3`` extra, and only this function imports it, so a plain install, whose
    assets are an ordinary web fetch, never needs it.
    """
    try:
        import boto3
        import botocore.config
        import botocore.exceptions
    except ImportError as e:
        raise RuntimeError(f"fetching {url} needs boto3: install `nexus-uav[s3]`") from e
    parts = urllib.parse.urlparse(url)
    config = botocore.config.Config(connect_timeout=timeout, read_timeout=timeout)
    try:
        session = credentials() if credentials is not None else {}
    except Exception as e:
        raise RuntimeError(
            f"fetching {url} needs the credentials its catalog's plugin supplies, which failed: {e}"
        ) from e
    # A session of its own per fetch: boto3's default session would keep the credentials it found
    # first for the life of the process, past a change to the environment or the profile.
    client = boto3.session.Session(**session).client("s3", config=config)
    try:
        client.download_file(parts.netloc, parts.path.lstrip("/"), str(dst))
    except botocore.exceptions.NoCredentialsError as e:
        raise RuntimeError(
            f"fetching {url} needs AWS credentials for that bucket: the environment, a profile through "
            "AWS_PROFILE, an instance profile, or `aws sso login`"
        ) from e
    except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError) as e:
        raise RuntimeError(f"fetching {url} failed: {e}") from e


def fetch(
    url: str,
    sha256: str,
    *,
    cache_dir: str | Path | None = None,
    filename: str | None = None,
    timeout: float = 30.0,
    credentials: Callable[[], dict[str, str]] | None = None,
    auth: AuthConfig = None,
) -> Path:
    """Resolve a content-addressed asset to a local path: cache-hit, else download and verify.

    Args:
        url: The asset URL: an ``https://`` URL for anonymous GET, ``file://`` for local files,
            ``github://owner/repo/releases/<tag>/<filename>`` for private GitHub Release assets, or
            ``s3://``, fetched by boto3 through the AWS credential chain (requires ``nexus-uav[s3]``).
        sha256: Expected content hash; a mismatch raises for integrity and version pinning.
        cache_dir: Cache root; defaults to :func:`default_cache`.
        filename: Cached filename; defaults to the URL basename.
        timeout: Per-connection socket timeout in seconds; a stalled host raises rather than
            hanging the caller.
        credentials: For an ``s3://`` download, a zero-argument callable returning boto3 session
            keyword arguments; called once per download, never on a cache hit.
        auth: Optional plugin auth provider mapping keyed by URL scheme (or callable for ``s3://``);
            never called on a cache hit.

    Returns:
        The cached local path. Idempotent and offline after the first fetch.
    """
    cache = Path(cache_dir) if cache_dir else default_cache()
    if (
        not isinstance(sha256, str)
        or not sha256
        or sha256 in (".", "..")
        or Path(sha256).is_absolute()
        or "/" in sha256
        or "\\" in sha256
        or Path(sha256).name != sha256
    ):
        raise AssetValueError(f"invalid asset sha256 {sha256!r}: must be a single safe path segment")
    try:
        parsed_url = urllib.parse.urlparse(url)
    except ValueError as exc:
        raise AssetValueError(f"invalid asset URL {url!r}: {exc}") from exc
    if filename is not None:
        name = filename
    else:
        name = os.path.basename(parsed_url.path) or "asset"
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or Path(name).is_absolute()
        or "/" in name
        or "\\" in name
        or Path(name).name != name
    ):
        raise AssetValueError(f"invalid cache filename {name!r}: must be a bare filename inside the cache")
    dst = cache / sha256 / name
    if dst.exists() and sha256_file(dst) == sha256:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Serialize concurrent downloads per (sha256, filename) with bounded auxiliary names under NAME_MAX.
    aux_tag = hashlib.sha256(dst.name.encode()).hexdigest()[:16]
    with open(dst.parent / f".{aux_tag}.lock", "ab") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if dst.exists() and sha256_file(dst) == sha256:
            return dst
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{aux_tag}.", suffix=".tmp", dir=dst.parent)
        tmp = Path(tmp_name)
        try:
            scheme = parsed_url.scheme
            if scheme == "s3":
                os.close(tmp_fd)
                s3_creds = credentials if credentials is not None else resolve_auth_callable(auth, "s3")
                _download_s3(url, tmp, timeout, s3_creds)
            elif scheme == "github":
                os.close(tmp_fd)
                gh_auth = resolve_auth_callable(auth, "github")
                _download_github(url, tmp, timeout, gh_auth)
            else:
                with os.fdopen(tmp_fd, "wb") as out, urllib.request.urlopen(url, timeout=timeout) as resp:
                    shutil.copyfileobj(resp, out)
            got = sha256_file(tmp)
            if got != sha256:
                raise AssetValueError(f"asset hash mismatch for {url}: expected {sha256}, got {got}")
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
    return dst


def resolve(ref: dict, **kw) -> Path:
    """Resolve a catalog asset ref ``{"url": ..., "sha256": ...}`` to a local path."""
    return fetch(ref["url"], ref["sha256"], filename=ref.get("filename"), **kw)


def _normalize_stage_layer(entry: StageLayer | tuple[Path, str]) -> StageLayer:
    if isinstance(entry, StageLayer):
        return entry
    path, sha = entry
    return StageLayer(path=Path(path), sha256=sha)


def _is_prim_active_in_hierarchy(prim: Any) -> bool:
    """Return whether *prim* and every ancestor up to the pseudo-root are active."""
    cur = prim
    while cur and cur.IsValid() and not cur.IsPseudoRoot():
        if not cur.IsActive():
            return False
        cur = cur.GetParent()
    return True


def _is_instance_or_proxy(prim: Any) -> bool:
    """Return whether *prim* or any ancestor is an OpenUSD instance or instance proxy."""
    cur = prim
    while cur and cur.IsValid() and not cur.IsPseudoRoot():
        if cur.IsInstance() or cur.IsInstanceProxy():
            return True
        cur = cur.GetParent()
    return False


def _resolve_mount_prim(stage: Any, mount: str, payload_path: Path):
    """Locate the target mount prim on *stage* by absolute path, defaultPrim-relative path, or bare prim name."""
    from pxr import Sdf, Usd

    if mount.startswith("/"):
        prim = stage.GetPrimAtPath(Sdf.Path(mount))
        if not prim or not prim.IsValid():
            raise AssetValueError(f"mount prim {mount!r} not found in vehicle stage for payload {payload_path.name!r}")
        if not prim.IsDefined():
            raise AssetValueError(
                f"mount prim {mount!r} is undefined (over-only) in vehicle stage for payload {payload_path.name!r}"
            )
        if not _is_prim_active_in_hierarchy(prim):
            raise AssetValueError(
                f"mount prim {mount!r} is inactive in vehicle stage for payload {payload_path.name!r}"
            )
        if _is_instance_or_proxy(prim):
            raise AssetValueError(
                f"mount prim {mount!r} is an instance or instance proxy in vehicle stage for payload "
                f"{payload_path.name!r}; OpenUSD ignores opinions authored under instances"
            )
        return prim.GetPath()

    default = stage.GetDefaultPrim()
    if "/" in mount:
        if not default or not default.IsValid():
            raise AssetValueError(
                f"relative mount path {mount!r} requires a defaultPrim on the vehicle stage "
                f"for payload {payload_path.name!r}"
            )
        target = default.GetPath().AppendPath(mount)
        prim = stage.GetPrimAtPath(target)
        if not prim or not prim.IsValid():
            raise AssetValueError(
                f"mount prim {str(target)!r} (from {mount!r}) not found in vehicle stage "
                f"for payload {payload_path.name!r}"
            )
        if not prim.IsDefined():
            raise AssetValueError(
                f"mount prim {str(target)!r} (from {mount!r}) is undefined (over-only) in vehicle stage "
                f"for payload {payload_path.name!r}"
            )
        if not _is_prim_active_in_hierarchy(prim):
            raise AssetValueError(
                f"mount prim {str(target)!r} (from {mount!r}) is inactive in vehicle stage "
                f"for payload {payload_path.name!r}"
            )
        if _is_instance_or_proxy(prim):
            raise AssetValueError(
                f"mount prim {str(target)!r} (from {mount!r}) is an instance or instance proxy in vehicle stage "
                f"for payload {payload_path.name!r}; OpenUSD ignores opinions authored under instances"
            )
        return prim.GetPath()

    root = default if (default and default.IsValid()) else stage.GetPseudoRoot()
    matches = [
        p for p in Usd.PrimRange(root) if p.GetName() == mount and p.IsDefined() and _is_prim_active_in_hierarchy(p)
    ]
    if not matches:
        proxy_matches = [
            p
            for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
            if p.GetName() == mount and _is_prim_active_in_hierarchy(p) and _is_instance_or_proxy(p)
        ]
        if proxy_matches:
            found = ", ".join(str(p.GetPath()) for p in proxy_matches)
            raise AssetValueError(
                f"mount prim {mount!r} ({found}) sits inside an instanceable prim in vehicle stage for payload "
                f"{payload_path.name!r}; OpenUSD ignores opinions authored under instances"
            )
        root_label = str(root.GetPath()) if root else "/"
        raise AssetValueError(
            f"mount prim {mount!r} not found under {root_label} in vehicle stage for payload {payload_path.name!r}"
        )
    if len(matches) > 1:
        found = ", ".join(str(p.GetPath()) for p in matches)
        raise AssetValueError(
            f"mount prim {mount!r} is ambiguous in vehicle stage for payload {payload_path.name!r}; "
            f"matches: {found}; specify a relative or absolute prim path"
        )
    if _is_instance_or_proxy(matches[0]):
        raise AssetValueError(
            f"mount prim {str(matches[0].GetPath())!r} is an instance or instance proxy in vehicle stage for payload "
            f"{payload_path.name!r}; OpenUSD ignores opinions authored under instances"
        )
    return matches[0].GetPath()


def resolve_local_usd_asset(layer: Any, raw_ref: str, *, anchor_path: Path | None = None) -> Path | None:
    """Resolve *raw_ref* authored in *layer* through OpenUSD's ``Ar.Resolver`` to an existing local host file.

    Package-relative paths such as ``archive.usdz[inner.usda]`` collapse to the outer local ``.usdz`` file,
    and remote URLs or missing files return ``None``.
    """
    parts = resolve_local_usd_asset_parts(layer, raw_ref, anchor_path=anchor_path)
    return parts[0] if parts is not None else None


def _collect_asset_paths(
    value: Any,
    out: list[str],
    asset_path_cls: type,
    asset_array_cls: type,
    value_block_cls: type,
) -> None:
    if value is None or isinstance(value, value_block_cls):
        return
    if isinstance(value, asset_path_cls):
        if value.path:
            out.append(value.path)
    elif isinstance(value, asset_array_cls):
        for item in value:
            if isinstance(item, asset_path_cls) and item.path:
                out.append(item.path)


def _logical_local_usd_path(layer_path: Path, raw_ref: str, dep_path: Path, ar_mod: Any) -> Path:
    """Return the un-resolved local filesystem path for *raw_ref* anchored at *layer_path*, preserving symlinks."""
    raw_outer = ar_mod.SplitPackageRelativePathOuter(raw_ref)[0] if ar_mod.IsPackageRelativePath(raw_ref) else raw_ref
    if not raw_outer or "://" in raw_outer or raw_outer.startswith("anon:"):
        return dep_path
    is_relative = (
        not Path(raw_outer).is_absolute()
        and not raw_outer.startswith(("/", "\\"))
        and ":" not in raw_outer.split("/", 1)[0].split("\\", 1)[0]
    )
    if is_relative:
        candidate = Path(os.path.normpath(os.path.join(str(layer_path.parent), raw_outer)))
        try:
            if candidate.is_file() and candidate.resolve() == dep_path:
                return candidate
        except OSError:
            pass
    elif Path(raw_outer).is_absolute():
        candidate = Path(os.path.normpath(raw_outer))
        try:
            if candidate.is_file() and candidate.resolve() == dep_path:
                return candidate
        except OSError:
            pass
    try:
        ar_resolved = str(ar_mod.GetResolver().Resolve(raw_outer))
    except Exception:
        ar_resolved = ""
    if ar_resolved:
        ar_outer = (
            ar_mod.SplitPackageRelativePathOuter(ar_resolved)[0]
            if ar_mod.IsPackageRelativePath(ar_resolved)
            else ar_resolved
        )
        candidate = Path(os.path.normpath(ar_outer))
        try:
            if candidate.is_file() and candidate.resolve() == dep_path:
                return candidate
        except OSError:
            pass
    return dep_path


def _expand_clip_template_paths(template: str, layer_path: Path, ar_mod: Any) -> list[str]:
    """Expand an OpenUSD ``templateAssetPath`` containing ``#`` placeholders into matching relative file paths."""
    search_paths = _context_search_paths(ar_mod.GetResolver().GetCurrentContext())
    _, _, matched_files, _ = resolve_clip_template_matches(template, layer_path, search_paths)
    if not matched_files:
        return []
    norm = template.replace("\\", "/")
    dir_part, _ = posixpath.split(norm)
    return [f"{dir_part}/{entry.name}" if dir_part else entry.name for entry in matched_files]


def _wrap_usd_resolution_error(exc: UsdAssetResolutionError) -> AssetError:
    """Translate a snapshot USD resolution failure into ``AssetValueError`` or ``AssetError``."""
    return AssetValueError(str(exc)) if isinstance(exc, ValueError) else AssetError(str(exc))


def _walk_local_usd_dependencies(path: str | Path) -> tuple[list[Path], dict[str, str]]:
    """Collect both deduplicated resolved host dependency paths and authored-path-bound sha256 digests."""
    root_path = Path(path).resolve()
    if root_path.suffix.lower() not in USD_LAYER_EXTENSIONS or not root_path.is_file():
        return [], {}
    # Fast path for plain-text .usda files without any @asset@ paths or value clips, avoiding a pxr import.
    if root_path.suffix.lower() == ".usda":
        raw_bytes = root_path.read_bytes()
        if b"@" not in raw_bytes and b"clips" not in raw_bytes:
            return [], {}
    try:
        from pxr import Ar, Sdf
    except ImportError:
        return [], {}

    root_dir = root_path.parent
    deps: list[Path] = []
    seen_paths: set[Path] = {root_path}
    digest_by_path: dict[Path, str] = {}
    keyed_digests: dict[str, str] = {}
    active_realpaths: set[Path] = {root_path}
    visited_layers: set[tuple[str, Path]] = {("", root_path)}
    asset_types = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)

    def _walk(layer_path: Path, layer_prefix: str) -> None:
        try:
            layer = Sdf.Layer.OpenAsAnonymous(str(layer_path))
        except Exception:
            return
        if layer is None:
            return

        referenced: list[str] = list(layer.subLayerPaths)

        def _collect_prim(prim_spec: Any) -> None:
            for list_op in (prim_spec.referenceList, prim_spec.payloadList):
                for item in (
                    *list_op.explicitItems,
                    *list_op.prependedItems,
                    *list_op.appendedItems,
                    *list_op.addedItems,
                    *list_op.deletedItems,
                    *list_op.orderedItems,
                ):
                    if item.assetPath:
                        referenced.append(item.assetPath)
            if prim_spec.HasInfo("clips"):
                clips_info = prim_spec.GetInfo("clips")
                if isinstance(clips_info, Mapping):
                    for clip_set in clips_info.values():
                        if not isinstance(clip_set, Mapping):
                            continue
                        for key in ("assetPaths", "manifestAssetPath"):
                            if key in clip_set:
                                _collect_asset_paths(
                                    clip_set[key], referenced, Sdf.AssetPath, Sdf.AssetPathArray, Sdf.ValueBlock
                                )
                        template = clip_set.get("templateAssetPath")
                        if isinstance(template, str) and template:
                            check_no_local_udim(template)
                            if "#" in template:
                                referenced.extend(_expand_clip_template_paths(template, layer_path, Ar))
                            else:
                                referenced.append(template)
            for attr_spec in prim_spec.attributes:
                if attr_spec.typeName not in asset_types:
                    continue
                _collect_asset_paths(attr_spec.default, referenced, Sdf.AssetPath, Sdf.AssetPathArray, Sdf.ValueBlock)
                for sample_time in layer.ListTimeSamplesForPath(attr_spec.path):
                    _collect_asset_paths(
                        layer.QueryTimeSample(attr_spec.path, sample_time),
                        referenced,
                        Sdf.AssetPath,
                        Sdf.AssetPathArray,
                        Sdf.ValueBlock,
                    )
            for child in prim_spec.nameChildren:
                _collect_prim(child)
            for variant_set in prim_spec.variantSets.values():
                for variant in variant_set.variants.values():
                    _collect_prim(variant.primSpec)

        for root_prim in layer.rootPrims:
            _collect_prim(root_prim)

        for raw_ref in referenced:
            dep_path = resolve_local_usd_asset(layer, raw_ref, anchor_path=layer_path)
            if dep_path is None:
                continue
            logical_path = _logical_local_usd_path(layer_path, raw_ref, dep_path, Ar)
            if dep_path == root_path and logical_path == root_path:
                continue
            if dep_path not in seen_paths:
                seen_paths.add(dep_path)
                deps.append(dep_path)
            digest = digest_by_path.get(dep_path)
            if digest is None:
                digest = sha256_file(dep_path)
                digest_by_path[dep_path] = digest
            logical_rel = Path(os.path.relpath(logical_path, root_dir)).as_posix()
            dep_key = f"{layer_prefix} -> {logical_rel}" if layer_prefix else logical_rel
            keyed_digests[dep_key] = digest
            child_prefix = dep_key if (layer_prefix or logical_path != dep_path) else ""
            if (
                dep_path.suffix.lower() in USD_LAYER_EXTENSIONS
                and dep_path not in active_realpaths
                and (child_prefix, dep_path) not in visited_layers
            ):
                visited_layers.add((child_prefix, dep_path))
                active_realpaths.add(dep_path)
                try:
                    _walk(dep_path, child_prefix)
                finally:
                    active_realpaths.remove(dep_path)

    with Ar.ResolverContextBinder(resolver_context_for_asset(root_path)):
        try:
            _walk(root_path, "")
        except UsdAssetResolutionError as exc:
            raise _wrap_usd_resolution_error(exc) from exc
    return deps, dict(sorted(keyed_digests.items()))


def collect_local_usd_dependencies(path: str | Path) -> list[Path]:
    """Recursively collect existing local host files reached by a USD file's sublayers, references, payloads,
    value clips (``clips``), asset-valued attributes, and ``variantSets`` through OpenUSD's ``Ar.Resolver``.

    Reads each layer through ``Sdf.Layer.OpenAsAnonymous`` under a root-anchored ``Ar.ResolverContext`` so
    globally cached layers with unsaved edits remain untouched and root-relative search paths match
    ``Usd.Stage.Open``. Returns an ordered list of unique resolved :class:`Path` objects, excluding ``path``
    itself. Returns ``[]`` for non-USD files, self-contained ``.usdz`` archives, or when ``pxr`` isn't installed.
    """
    return _walk_local_usd_dependencies(path)[0]


def local_usd_dependencies(path: str | Path) -> dict[str, str]:
    """Recursively hash external local sublayers, references, payloads, value clips, and ``variantSets`` of a local USD file.

    Returns a sorted mapping of relative slash-separated logical paths (preserving authored symlink paths relative
    to ``path.parent``) to sha256 hex digests. Returns ``{}`` for non-USD files, self-contained ``.usdz``
    archives, or when ``pxr`` isn't installed.
    """
    return _walk_local_usd_dependencies(path)[1]


def _check_payload_prim(
    ref_stage: Any,
    target_path: Any,
    payload_path: Path,
    *,
    target_desc: str,
    missing_msg: str,
) -> None:
    """Check that *target_path* on *ref_stage* exists, defines a prim, and sits under active ancestors."""
    prim = ref_stage.GetPrimAtPath(target_path)
    if not prim or not prim.IsValid():
        for prefix in target_path.GetPrefixes()[:-1]:
            ancestor = ref_stage.GetPrimAtPath(prefix)
            if ancestor and ancestor.IsValid() and not ancestor.IsActive():
                raise AssetValueError(
                    f"payload USD {payload_path} {target_desc} sits under inactive ancestor "
                    f"{str(prefix)!r} and cannot mount"
                )
        raise AssetValueError(missing_msg)
    if not prim.IsDefined():
        raise AssetValueError(f"payload USD {payload_path} {target_desc} is undefined (over-only prim cannot mount)")
    if not _is_prim_active_in_hierarchy(prim):
        raise AssetValueError(f"payload USD {payload_path} {target_desc} is inactive and cannot mount")


def _resolve_payload_target(
    payload_path: Path,
    prim_override: str | None,
    *,
    cache_dir: str | Path | None = None,
) -> tuple[str, str | None]:
    """Return ``(child_prim_name, reference_prim_path_or_None)`` for a mounted physical payload USD."""
    from pxr import Sdf, Usd

    resolved_payload = Path(payload_path).resolve()
    if prim_override is not None:
        target_path = Sdf.Path(prim_override)
        if not target_path.IsAbsolutePath() or not target_path.IsPrimPath():
            raise AssetValueError(f"invalid payload prim path {prim_override!r} for {payload_path}")
        ref_stage = open_isolated_stage(resolved_payload, load_set=Usd.Stage.LoadAll, cache_dir=cache_dir)
        if ref_stage is None:
            raise AssetValueError(f"could not open payload USD {payload_path}")
        _check_payload_prim(
            ref_stage,
            target_path,
            payload_path,
            target_desc=f"prim {prim_override!r}",
            missing_msg=f"payload USD {payload_path} defines no prim at {prim_override!r}",
        )
        return target_path.name, str(target_path)

    ref_stage = open_isolated_stage(resolved_payload, load_set=Usd.Stage.LoadAll, cache_dir=cache_dir)
    if ref_stage is None:
        raise AssetValueError(f"could not open payload USD {payload_path}")
    default_prim = ref_stage.GetRootLayer().defaultPrim
    if not default_prim:
        raise AssetValueError(
            f"payload USD {payload_path} defines no defaultPrim; author defaultPrim or set `prim` on the layer entry"
        )
    default_path = Sdf.Path(f"/{default_prim.lstrip('/')}")
    _check_payload_prim(
        ref_stage,
        default_path,
        payload_path,
        target_desc=f"defaultPrim {default_prim!r}",
        missing_msg=f"payload USD {payload_path} declares defaultPrim {default_prim!r}, which doesn't exist on the stage",
    )
    return default_path.name, None


def materialize_standalone_asset(
    asset: Path,
    asset_sha: str,
    cache_dir: str | Path | None = None,
) -> Path:
    """Return a self-contained USD path for standalone *asset* when its graph uses search-path or ``.usdz`` refs.

    Leaves simple self-contained files and ``.usdz`` archives untouched on disk, writing rewritten copies
    under *cache_dir* only when a layer relies on source-root search paths or references a local ``.usdz``.
    """
    asset_resolved = Path(asset).resolve()
    if asset_resolved.suffix.lower() not in USD_LAYER_EXTENSIONS or not asset_resolved.is_file():
        return asset_resolved
    asset_deps = ",".join(f"{k}={v}" for k, v in local_usd_dependencies(asset_resolved).items())
    key = hashlib.sha256(f"{asset_sha}|{asset_resolved}|{asset_deps}".encode()).hexdigest()
    resolved_cache = Path(cache_dir or default_cache()).expanduser().resolve()
    out_dir = resolved_cache / "materialized" / key
    try:
        return materialize_self_contained_source(asset_resolved, out_dir=out_dir, cache_dir=resolved_cache)
    except UsdAssetResolutionError as exc:
        raise _wrap_usd_resolution_error(exc) from exc


def _write_mount_layer(
    out_path: Path,
    mount_path: Any,
    child_name: str,
    payload_path: Path,
    ref_prim: str | None,
) -> None:
    """Write a wrapper USD layer that references *payload_path* onto *mount_path*/*child_name*."""
    from pxr import Sdf, Usd

    resolved_payload = Path(payload_path).resolve()
    mount_stage = Usd.Stage.CreateInMemory(".usda")
    for prefix in mount_path.GetPrefixes():
        mount_stage.OverridePrim(prefix)
    child_prim = mount_stage.DefinePrim(mount_path.AppendChild(child_name))
    if ref_prim is not None:
        child_prim.GetReferences().AddReference(str(resolved_payload), Sdf.Path(ref_prim))
    else:
        child_prim.GetReferences().AddReference(str(resolved_payload))
    mount_stage.GetRootLayer().Export(str(Path(out_path).resolve()))


def stack_layers(
    layers: Sequence[StageLayer | tuple[Path, str]],
    asset: Path,
    asset_sha: str,
    cache_dir: str | Path | None = None,
) -> Path:
    """A root file in the asset cache that composes *layers* over *asset*, a vehicle or a scene, so each
    reader opens the composed asset by one path.

    Layers with ``mount=None`` stack as standard OpenUSD sublayers, strongest first. Layers with
    ``mount`` set author standard OpenUSD References (``AddReference``) onto the named vehicle mount prim
    via generated wrapper sublayers positioned in exact strength order, letting reusable physical payloads
    mount across vehicles with distinct root prims. The root carries the asset's stage metadata: its
    default prim, units, up axis, and layer data, such as a scene's render recipe, which a stage reads
    from its root file alone.

    Args:
        layers: Each layer as a :class:`StageLayer` or ``(path, sha256)`` tuple, strongest first.
        asset: The local path of the asset under them.
        asset_sha: The asset's sha256.
        cache_dir: The cache root; defaults to :func:`default_cache`.

    Returns:
        The root file's path.
    """
    from pxr import Ar, Sdf, Tf, Usd

    items = [_normalize_stage_layer(entry) for entry in layers]
    resolved_items: list[StageLayer] = []
    seen_sublayers: set[Path] = set()
    for item in items:
        item_path = Path(item.path).resolve()
        if item.mount is None:
            if item_path in seen_sublayers:
                continue
            seen_sublayers.add(item_path)
        resolved_items.append(StageLayer(path=item_path, sha256=item.sha256, mount=item.mount, prim=item.prim))
    has_mounts = any(item.mount is not None for item in resolved_items)
    asset_resolved = Path(asset).resolve()
    asset_deps = ",".join(f"{k}={v}" for k, v in local_usd_dependencies(asset_resolved).items())
    key_parts = [f"{asset_sha}|{asset_resolved}|{asset_deps}"]
    for item in resolved_items:
        item_deps = ",".join(f"{k}={v}" for k, v in local_usd_dependencies(item.path).items())
        key_parts.append(f"{item.sha256}|{item.path}|{item.mount or ''}|{item.prim or ''}|{item_deps}")
    key = hashlib.sha256("\n".join(key_parts).encode()).hexdigest()
    resolved_cache = Path(cache_dir or default_cache()).expanduser().resolve()
    out_dir = resolved_cache / "layered" / key
    out = out_dir / f"{asset_resolved.stem}.usda"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Materialize each source under its own Ar.ResolverContext while sharing one content-addressed dependency
    # directory and memo so shared reference/payload targets keep one path across stacked layers without
    # cross-source search-path shadowing.
    deps_dir = out_dir / "deps"
    shared_memo: dict[tuple[Path, tuple[str, ...]], tuple[Path, bool]] = {}
    try:
        prepared_asset = materialize_self_contained_source(
            asset_resolved,
            out_dir=deps_dir,
            cache_dir=resolved_cache,
            shared_memo=shared_memo,
        )
        prepared_items = [
            materialize_self_contained_source(
                item.path,
                out_dir=deps_dir,
                cache_dir=resolved_cache,
                shared_memo=shared_memo,
            )
            for item in resolved_items
        ]
    except UsdAssetResolutionError as exc:
        raise _wrap_usd_resolution_error(exc) from exc

    try:
        source = Sdf.Layer.OpenAsAnonymous(str(prepared_asset))
    except Tf.ErrorException as exc:
        raise AssetError(f"could not parse USD asset {asset_resolved}: {exc}") from exc
    if source is None:
        raise AssetValueError(f"could not open USD asset {asset_resolved}")

    sublayer_paths: list[str] = [str(p) for p in prepared_items]
    expected_mounted: list[tuple[Any, Path, Path]] = []
    if has_mounts:
        # Resolve mounts bottom-up (weakest to strongest) from isolated on-disk snapshots so open in-memory
        # Sdf.Layer edits never influence probing, while preserving strongest-first subLayerPaths order on root.
        probe_ctx = resolver_context_for_asset(prepared_asset)
        probe_cache: dict[Path, Any] = {}
        working_paths: list[Path] = [
            prepared_items[i] for i, item in enumerate(resolved_items) if item.mount is None
        ] + [prepared_asset]
        for idx in range(len(resolved_items) - 1, -1, -1):
            item = resolved_items[idx]
            if item.mount is None:
                continue
            prepared_payload = prepared_items[idx]
            probe_sublayers: list[str] = []
            probe_keep_alive: list[Any] = []
            for sub_path in working_paths:
                if sub_path.suffix.lower() in USD_LAYER_EXTENSIONS:
                    try:
                        sub_anon, _origins, sub_keep = clone_anonymous_layer_stack(
                            sub_path,
                            probe_ctx,
                            clone_references=True,
                            cloned_cache=probe_cache,
                            record_source_path=False,
                            cache_dir=resolved_cache,
                        )
                    except UsdAssetResolutionError as exc:
                        raise _wrap_usd_resolution_error(exc) from exc
                    if sub_anon is None:
                        raise AssetValueError(f"could not open USD layer {sub_path}")
                    probe_sublayers.append(sub_anon.identifier)
                    probe_keep_alive.extend(sub_keep)
                else:
                    probe_sublayers.append(str(sub_path))
            probe_layer = Sdf.Layer.CreateAnonymous(".usda")
            probe_layer.subLayerPaths = probe_sublayers
            for info in source.pseudoRoot.ListInfoKeys():
                if not info.startswith("subLayer"):
                    probe_layer.pseudoRoot.SetInfo(info, source.pseudoRoot.GetInfo(info))
            with Ar.ResolverContextBinder(probe_ctx):
                probe_stage = Usd.Stage.Open(probe_layer, probe_ctx, Usd.Stage.LoadAll)
                mount_path = _resolve_mount_prim(probe_stage, item.mount, item.path)
                child_name, ref_prim = _resolve_payload_target(prepared_payload, item.prim, cache_dir=resolved_cache)
                target_child_path = mount_path.AppendChild(child_name)
                existing_prim = probe_stage.GetPrimAtPath(target_child_path)
                if existing_prim.IsValid() and existing_prim.IsDefined():
                    raise AssetValueError(
                        f"mounted payload {item.path} targets {target_child_path}, which already exists on the stage; "
                        "rename the payload's defaultPrim or mount onto a distinct mount prim"
                    )
            mount_file = (out_dir / f"mount_{idx}_{child_name}.usda").resolve()
            _write_mount_layer(mount_file, mount_path, child_name, prepared_payload, ref_prim)
            sublayer_paths[idx] = str(mount_file)
            working_paths = [mount_file, *working_paths]
            expected_mounted.append((target_child_path, item.path, mount_file))

    root = Sdf.Layer.CreateAnonymous(".usda")
    root.subLayerPaths = [*sublayer_paths, str(prepared_asset)]
    for info in source.pseudoRoot.ListInfoKeys():
        if not info.startswith("subLayer"):  # its own sublayers and their offsets stay the asset's
            root.pseudoRoot.SetInfo(info, source.pseudoRoot.GetInfo(info))
    if root.customLayerData and (SOURCE_PATH_KEY in root.customLayerData or ANCHORED_REFS_KEY in root.customLayerData):
        cleaned_custom = dict(root.customLayerData)
        cleaned_custom.pop(SOURCE_PATH_KEY, None)
        cleaned_custom.pop(ANCHORED_REFS_KEY, None)
        if cleaned_custom:
            root.customLayerData = cleaned_custom
        else:
            root.pseudoRoot.ClearInfo("customLayerData")
    root.Export(str(out))

    if expected_mounted:
        from pxr import Pcp

        def _pcp_node_has_specs(node: Any) -> bool:
            return bool(node.hasSpecs) or any(_pcp_node_has_specs(child) for child in node.children)

        verify_stage = open_isolated_stage(out, load_set=Usd.Stage.LoadAll, cache_dir=resolved_cache)
        for mounted_path, orig_payload, mount_file in expected_mounted:
            mounted_prim = verify_stage.GetPrimAtPath(mounted_path)
            if (
                not mounted_prim
                or not mounted_prim.IsValid()
                or not mounted_prim.IsDefined()
                or not _is_prim_active_in_hierarchy(mounted_prim)
            ):
                raise AssetValueError(
                    f"mounted payload {orig_payload} failed to compose an active defined prim at {mounted_path}"
                )
            has_payload_ref = False
            for arc in Usd.PrimCompositionQuery(mounted_prim).GetCompositionArcs():
                if arc.GetArcType() != Pcp.ArcTypeReference or not _pcp_node_has_specs(arc.GetTargetNode()):
                    continue
                intro = arc.GetIntroducingLayer()
                if intro is not None:
                    intro_path = layer_real_path(intro)
                    if intro_path and Path(intro_path).resolve() == mount_file.resolve():
                        has_payload_ref = True
                        break
            if not has_payload_ref:
                raise AssetValueError(
                    f"mounted payload {orig_payload} reference at {mounted_path} failed to contribute specs "
                    "(a stronger layer blocked or cleared references)"
                )
    return out


def _canonical_stage_hash(path: Path, seen: frozenset[Path]) -> str:
    """Recursively hash *path* by flattening an isolated anonymous layer stack and hashing local asset refs."""
    from pxr import Ar, Usd, UsdUtils

    resolved = path.resolve()
    if resolved in seen:
        return "cycle"
    if resolved.suffix.lower() not in USD_LAYER_EXTENSIONS:
        return sha256_file(resolved)

    ctx = resolver_context_for_asset(resolved)
    ctx_search_paths = _context_search_paths(ctx)
    anon_root, origin_by_id, keep_alive = clone_anonymous_layer_stack(
        resolved,
        ctx,
        clone_references=False,
        record_source_path=False,
    )
    if anon_root is None:
        return sha256_file(resolved)
    next_seen = seen | {resolved}

    def _resolve_asset(source_layer: Any, asset_path: str) -> str:
        anchor = origin_by_id.get(source_layer.identifier)
        resolved_parts = resolve_local_usd_asset_parts(source_layer, asset_path, anchor_path=anchor)
        if resolved_parts is None:
            layer_custom = getattr(source_layer, "customLayerData", None)
            if isinstance(layer_custom, dict):
                anchored_map = layer_custom.get(ANCHORED_REFS_KEY)
                if isinstance(anchored_map, dict) and asset_path in anchored_map:
                    return str(anchored_map[asset_path])
            if asset_path and "://" not in asset_path and not asset_path.startswith("anon:"):
                raw_outer, raw_inner = (
                    Ar.SplitPackageRelativePathOuter(asset_path)
                    if Ar.IsPackageRelativePath(asset_path)
                    else (asset_path, "")
                )
                if raw_outer.startswith(("./", "../", ".\\", "..\\")) or raw_outer in (".", ".."):
                    norm_outer = posixpath.normpath(raw_outer.replace("\\", "/"))
                    return f"{norm_outer}[{raw_inner}]" if raw_inner else norm_outer
            return asset_path
        candidate, inner = resolved_parts
        digest = f"sha256:{_canonical_stage_hash(candidate, next_seen)}"
        return f"{digest}[{inner}]" if inner else digest

    def _canonicalize_clip_templates(anon_layer: Any) -> None:
        anchor = origin_by_id.get(anon_layer.identifier, resolved)
        layer_custom = getattr(anon_layer, "customLayerData", None)
        anchored_map = layer_custom.get(ANCHORED_REFS_KEY) if isinstance(layer_custom, dict) else None

        def _visit_prim(prim_spec: Any) -> None:
            if prim_spec.HasInfo("clips"):
                clips_info = prim_spec.GetInfo("clips")
                if isinstance(clips_info, Mapping):
                    new_clips: dict[str, Any] = {}
                    changed = False
                    for set_name, clip_set in clips_info.items():
                        if not isinstance(clip_set, Mapping):
                            new_clips[set_name] = clip_set
                            continue
                        template = clip_set.get("templateAssetPath")
                        if isinstance(template, str) and template:
                            check_no_local_udim(template)
                            if "#" in template:
                                _, base_name, matched_files, _ = resolve_clip_template_matches(
                                    template, anchor, ctx_search_paths
                                )
                                if matched_files:
                                    hasher = hashlib.sha256()
                                    hasher.update(base_name.encode("utf-8") + b"\0")
                                    for entry in matched_files:
                                        entry_hash = _canonical_stage_hash(entry.resolve(), next_seen)
                                        hasher.update(f"{entry.name}\0{entry_hash}\n".encode())
                                    canonical = f"sha256:{hasher.hexdigest()}"
                                elif isinstance(anchored_map, dict) and template in anchored_map:
                                    canonical = str(anchored_map[template])
                                elif "://" not in template and not template.startswith("anon:"):
                                    norm = template.replace("\\", "/")
                                    canonical = (
                                        posixpath.normpath(norm)
                                        if norm.startswith(("./", "../")) or norm in (".", "..")
                                        else template
                                    )
                                else:
                                    canonical = template
                            else:
                                canonical = _resolve_asset(anon_layer, template)
                            if canonical != template:
                                new_set = dict(clip_set)
                                new_set["templateAssetPath"] = canonical
                                new_clips[set_name] = new_set
                                changed = True
                                continue
                        new_clips[set_name] = clip_set
                    if changed:
                        prim_spec.SetInfo("clips", new_clips)
            for child in prim_spec.nameChildren:
                _visit_prim(child)
            for variant_set in prim_spec.variantSets.values():
                for variant in variant_set.variants.values():
                    _visit_prim(variant.primSpec)

        for root_prim in anon_layer.rootPrims:
            _visit_prim(root_prim)

    with Ar.ResolverContextBinder(ctx):
        for anon_layer in keep_alive:
            _canonicalize_clip_templates(anon_layer)
        stage = Usd.Stage.Open(anon_root, ctx, Usd.Stage.LoadNone)
        flat = UsdUtils.FlattenLayerStack(stage, resolveAssetPathFn=_resolve_asset)
    flat.comment = ""  # the flattener names the root file's path in both
    flat.documentation = ""
    if flat.customLayerData:
        cleaned = dict(flat.customLayerData)
        cleaned.pop(SOURCE_PATH_KEY, None)
        cleaned.pop(ANCHORED_REFS_KEY, None)
        if cleaned:
            flat.customLayerData = cleaned
        else:
            flat.pseudoRoot.ClearInfo("customLayerData")
    return hashlib.sha256(flat.ExportToString().encode()).hexdigest()


def stage_hash(path: str | Path) -> str:
    """The sha256 of the stage at *path* with its layer stack flattened and external local references hashed
    by content: the content a composed vehicle entry resolves to, the same wherever its files sit in a cache.

    A composed entry has no file of its own to hash, so its preview ``.glb`` takes this hash as its key.
    The flattened layer stack is deterministic text; replacing local referenced paths with recursive
    content digests keeps the hash independent of cache paths while reflecting edits to referenced files.

    Args:
        path: The stage's root file, such as the one :func:`stack_layers` writes.

    Returns:
        The hex digest.
    """
    try:
        return _canonical_stage_hash(Path(path), frozenset())
    except UsdAssetResolutionError as exc:
        raise _wrap_usd_resolution_error(exc) from exc
