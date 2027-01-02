"""Isolated on-disk Universal Scene Description (USD) snapshot layers and self-contained source rewriting.

Opening local ``.usd``/``.usda``/``.usdc`` files through ``Sdf.Layer.OpenAsAnonymous`` keeps fresh disk
reads separate from globally cached ``Sdf.Layer`` objects, so unsaved in-memory edits survive intact.
Local ``.usdz`` archives snapshot to content-addressed paths keyed by on-disk sha256 so replacing an
archive on disk never collides with an earlier open stage's cached layer. Stacked wrappers rewrite each
source asset under its own ``Ar.ResolverContext`` so plain file-based consumers resolve every source's
search-path dependencies independently.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import posixpath
import re
import shutil
import sys
import tempfile
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

# Custom layer data key attached to cloned or rewritten layers so readers recover the source path.
SOURCE_PATH_KEY = "_nexusSourcePath"
# Custom layer data mapping anchored unresolved absolute paths back to their canonical relative text for hashing.
ANCHORED_REFS_KEY = "_nexusAnchoredUnresolved"
# Local file extensions that Sdf.Layer.OpenAsAnonymous clones cleanly.
USD_LAYER_EXTENSIONS = frozenset({".usd", ".usda", ".usdc"})

_USDZ_LOCK = threading.Lock()
# Maps each content-addressed .usdz snapshot path back to its original non-snapshot source path.
_USDZ_SNAPSHOT_SOURCES: dict[str, str] = {}
_CLONE_FS = 0x00000200
_SEARCH_PATH_LOCK = threading.Lock()
_RECORDED_DEFAULT_SEARCH_PATHS: tuple[Path, ...] | None = None
_SET_DEFAULT_SEARCH_PATH_HOOKED = False
_EMPTY_RESOLVE_DIR: Path | None = None


class UsdAssetResolutionError(RuntimeError):
    """Local USD asset resolution couldn't isolate an ambiguous working-directory lookup."""


class UsdUdimAssetError(UsdAssetResolutionError, ValueError):
    """External local U-Dimension (UDIM) tiled asset path isn't supported in reproducible USD snapshots."""


def check_no_local_udim(raw_ref: str) -> None:
    """Reject external local ``<UDIM>`` tiled texture paths that reproducible snapshots can't capture."""
    if not raw_ref or "://" in raw_ref or raw_ref.startswith("anon:"):
        return
    outer = raw_ref.split("[", 1)[0] if "[" in raw_ref and raw_ref.endswith("]") else raw_ref
    if "<udim>" in outer.lower():
        raise UsdUdimAssetError(
            f"local UDIM tiled asset path {raw_ref!r} is not supported in reproducible USD snapshots; "
            "use explicit texture files or package the asset as a .usdz archive"
        )


def _empty_resolve_dir() -> Path:
    """Return a dedicated empty temp directory used to probe ``Ar.Resolve`` without ``cwd`` shadowing."""
    global _EMPTY_RESOLVE_DIR
    with _SEARCH_PATH_LOCK:
        if _EMPTY_RESOLVE_DIR is None or not _EMPTY_RESOLVE_DIR.is_dir():
            path = Path(tempfile.mkdtemp(prefix="nexus_ar_empty_"))
            _EMPTY_RESOLVE_DIR = path
            atexit.register(shutil.rmtree, path, True)
        return _EMPTY_RESOLVE_DIR


def _ensure_default_search_path_hook(ar_mod: Any) -> None:
    """Wrap ``Ar.DefaultResolver.SetDefaultSearchPath`` once to record absolutized search paths."""
    global _SET_DEFAULT_SEARCH_PATH_HOOKED
    with _SEARCH_PATH_LOCK:
        if _SET_DEFAULT_SEARCH_PATH_HOOKED:
            return
        resolver_cls = getattr(ar_mod, "DefaultResolver", None)
        original = getattr(resolver_cls, "SetDefaultSearchPath", None)
        if resolver_cls is None or not callable(original):
            return

        def _wrapped_set_default_search_path(paths: Sequence[str]) -> Any:
            path_list = list(paths)
            result = original(path_list)
            resolved = tuple(Path(p).resolve() for p in path_list if p)
            with _SEARCH_PATH_LOCK:
                global _RECORDED_DEFAULT_SEARCH_PATHS
                _RECORDED_DEFAULT_SEARCH_PATHS = resolved
            return result

        try:
            resolver_cls.SetDefaultSearchPath = staticmethod(_wrapped_set_default_search_path)
            _SET_DEFAULT_SEARCH_PATH_HOOKED = True
        except (AttributeError, TypeError):
            pass


def _detach_and_chdir_thread(target_dir: str) -> bool:
    """Detach only the calling worker thread's cwd from the host process and switch it to *target_dir*."""
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            unshare = getattr(libc, "unshare", None)
            if unshare is None:
                return False
            unshare.argtypes = [ctypes.c_int]
            unshare.restype = ctypes.c_int
            if unshare(_CLONE_FS) != 0:
                return False
            os.chdir(target_dir)
            return True
        except OSError:
            return False
    if sys.platform == "darwin":
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            chdir_fn = getattr(libc, "pthread_chdir_np", None) or getattr(libc, "__pthread_chdir", None)
            if chdir_fn is None:
                return False
            chdir_fn.argtypes = [ctypes.c_char_p]
            chdir_fn.restype = ctypes.c_int
            return chdir_fn(os.fsencode(target_dir)) == 0
        except OSError:
            return False
    return False


def _resolve_in_isolated_cwd(raw_ref: str) -> str | None:
    """Resolve *raw_ref* inside a worker thread holding a separate cwd from the host process.

    Returns ``None`` when thread-isolated cwd switching isn't available on this host or container policy.
    """
    from pxr import Ar

    current_ctx = Ar.GetResolver().GetCurrentContext()
    empty_dir = str(_empty_resolve_dir())
    resolved_out: list[str | None] = [None]

    def _worker() -> None:
        if not _detach_and_chdir_thread(empty_dir):
            return
        with Ar.ResolverContextBinder(current_ctx):
            resolved_out[0] = str(Ar.GetResolver().Resolve(raw_ref))

    worker = threading.Thread(target=_worker, name="nexus-ar-resolve", daemon=True)
    worker.start()
    worker.join()
    return resolved_out[0]


_LIST_OP_FIELDS = (
    "explicitItems",
    "prependedItems",
    "appendedItems",
    "addedItems",
    "deletedItems",
    "orderedItems",
)


def _sha256_file(path: Path) -> str:
    """Compute the sha256 hex digest of *path* in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_cache_root(cache_dir: str | Path | None = None) -> Path:
    """Return the cache root holding content-addressed snapshot subdirectories."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    if asset_cache := os.environ.get("NEXUS_ASSET_CACHE"):
        return Path(asset_cache).expanduser().absolute()
    if env_root := os.environ.get("NEXUS_CACHE_DIR"):
        return Path(env_root).expanduser().absolute()
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        return Path(xdg).expanduser().absolute() / "nexus"
    return Path.home() / ".cache" / "nexus"


def _usdz_snapshot_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the content-addressed ``.usdz`` snapshot folder under *cache_dir* or the default cache root."""
    return _snapshot_cache_root(cache_dir) / "usdz_snapshots"


def _clip_template_snapshot_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the content-addressed clip-template snapshot folder under *cache_dir* or the default cache root."""
    return _snapshot_cache_root(cache_dir) / "clip_template_snapshots"


def _unmap_usdz_snapshot(raw_path: str) -> str:
    """Resolve a ``.usdz`` snapshot path (including ``archive.usdz[member]``) back to its original source path."""
    if not raw_path:
        return ""
    outer, sep, rest = raw_path.partition("[")
    key = str(Path(outer).resolve()) if Path(outer).exists() else outer
    with _USDZ_LOCK:
        mapped = _USDZ_SNAPSHOT_SOURCES.get(key) or _USDZ_SNAPSHOT_SOURCES.get(outer)
    if mapped is None:
        return raw_path
    return f"{mapped}{sep}{rest}" if sep else mapped


def snapshot_usdz(path: str | Path, *, cache_dir: str | Path | None = None) -> Path:
    """Return an immutable snapshot copy of local ``.usdz`` archive *path* named ``<sha32>-<src16>.usdz``.

    Keying by both content digest and original source-path digest gives a fixed 54-character name that
    isolates matching archives in separate folders (so each keeps its own authoring directory) while
    giving replaced archives new paths so earlier open stages stay untouched. Re-snapshotting a verified
    snapshot reuses it idempotently without growing the filename or copying outside *cache_dir*.
    """
    resolved = Path(path).resolve()
    digest = _sha256_file(resolved)
    # Content-addressed cache entries (<cache>/<sha256>/<file>.usdz) are immutable once verified; reuse directly.
    if len(resolved.parent.name) == 64 and resolved.parent.name == digest:
        return resolved
    with _USDZ_LOCK:
        orig = _USDZ_SNAPSHOT_SOURCES.get(str(resolved), str(resolved))
    source_tag = hashlib.sha256(orig.encode()).hexdigest()[:16]
    snap_name = f"{digest[:32]}-{source_tag}.usdz"
    already_snapshot = (
        resolved.parent.name == "usdz_snapshots"
        and len(resolved.name) == 54
        and resolved.name.startswith(f"{digest[:32]}-")
        and resolved.name.endswith(".usdz")
    )
    if cache_dir is None and already_snapshot:
        with _USDZ_LOCK:
            _USDZ_SNAPSHOT_SOURCES.setdefault(str(resolved), orig)
        return resolved
    snap_dir = _usdz_snapshot_dir(cache_dir)
    if already_snapshot and resolved.parent == snap_dir:
        with _USDZ_LOCK:
            _USDZ_SNAPSHOT_SOURCES.setdefault(str(resolved), orig)
        return resolved
    dst = snap_dir / snap_name
    if resolved == dst:
        with _USDZ_LOCK:
            _USDZ_SNAPSHOT_SOURCES.setdefault(str(dst), orig)
        return dst
    if dst.is_file() and dst.stat().st_size == resolved.stat().st_size and _sha256_file(dst) == digest:
        with _USDZ_LOCK:
            _USDZ_SNAPSHOT_SOURCES[str(dst)] = orig
        return dst
    snap_dir.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=snap_dir,
            prefix=f".{digest[:12]}-",
            suffix=".usdz",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with resolved.open("rb") as src_file:
                shutil.copyfileobj(src_file, tmp_file, length=1 << 20)
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    with _USDZ_LOCK:
        _USDZ_SNAPSHOT_SOURCES[str(dst)] = orig
    return dst


def layer_real_path(layer: Any) -> str:
    """Return the original host path backing *layer*, preferring the stamped or unmapped source path."""
    if layer is None:
        return ""
    custom = getattr(layer, "customLayerData", None)
    if isinstance(custom, dict):
        stamped = custom.get(SOURCE_PATH_KEY)
        if isinstance(stamped, str) and stamped:
            return _unmap_usdz_snapshot(stamped)
    real = getattr(layer, "realPath", "")
    return _unmap_usdz_snapshot(str(real)) if real else ""


def _resolve_local_asset_ref(base_dir: Path, raw_ref: str) -> Path | None:
    """Resolve a local asset path relative to *base_dir*, returning ``None`` for remote URLs or missing files."""
    if not raw_ref or "://" in raw_ref or raw_ref.startswith("anon:"):
        return None
    candidate = Path(raw_ref)
    resolved = candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()
    return resolved if resolved.is_file() else None


def resolve_local_usd_asset_parts(
    layer: Any,
    raw_ref: str,
    *,
    anchor_path: Path | None = None,
) -> tuple[Path, str] | None:
    """Resolve *raw_ref* anchored at *anchor_path* or *layer* into ``(outer_host_path, package_inner_path)``.

    Returns ``None`` for remote URLs, anonymous identifiers, or missing host files. Regular files return an
    empty ``package_inner_path``; package-relative paths such as ``components.usdz[left.usda]`` return the
    resolved archive path and ``"left.usda"``.
    """
    if not raw_ref or "://" in raw_ref or raw_ref.startswith("anon:"):
        return None
    from pxr import Ar

    _ensure_default_search_path_hook(Ar)
    resolver = Ar.GetResolver()
    real = layer_real_path(layer)
    # Assets authored inside a .usdz package resolve internal members before any host sibling file beside the archive.
    layer_id = getattr(layer, "identifier", "") or ""
    layer_is_package = bool(
        layer is not None
        and not layer_id.startswith("anon:")
        and (Ar.IsPackageRelativePath(layer_id) or Path(layer_id).suffix.lower() == ".usdz")
    )
    if layer_is_package and hasattr(layer, "ComputeAbsolutePath"):
        pkg_abs = layer.ComputeAbsolutePath(raw_ref)
        if pkg_abs and Ar.IsPackageRelativePath(pkg_abs):
            pkg_outer, pkg_inner = Ar.SplitPackageRelativePathOuter(pkg_abs)
            pkg_path = Path(pkg_outer)
            if pkg_path.is_file():
                return pkg_path.resolve(), pkg_inner
    if not layer_is_package:
        check_no_local_udim(raw_ref)

    anchor = str(anchor_path) if anchor_path is not None else (real or layer_id)
    raw_outer, raw_inner = (
        Ar.SplitPackageRelativePathOuter(raw_ref) if Ar.IsPackageRelativePath(raw_ref) else (raw_ref, "")
    )
    anchor_file: Path | None = None
    if anchor_path is not None:
        anchor_file = anchor_path.resolve()
    elif real:
        real_outer = Ar.SplitPackageRelativePathOuter(real)[0] if Ar.IsPackageRelativePath(real) else real
        anchor_file = Path(real_outer).resolve()
    anchor_dir = anchor_file.parent if anchor_file is not None else None
    is_local_relative = (
        bool(raw_outer)
        and not Path(raw_outer).is_absolute()
        and not raw_outer.startswith(("/", "\\"))
        and ":" not in raw_outer.split("/", 1)[0].split("\\", 1)[0]
    )
    if is_local_relative:
        is_explicit_relative = raw_outer.startswith(("./", "../", ".\\", "..\\")) or raw_outer in (".", "..")
        if anchor_dir is not None:
            local_cand = (anchor_dir / raw_outer).resolve()
            if local_cand.is_file():
                return local_cand, raw_inner
        if not is_explicit_relative:
            for ctx_item in resolver.GetCurrentContext().Get():
                if isinstance(ctx_item, Ar.DefaultResolverContext):
                    for sp in ctx_item.GetSearchPath():
                        if not sp:
                            continue
                        sp_cand = (Path(sp) / raw_outer).resolve()
                        if sp_cand.is_file():
                            return sp_cand, raw_inner
            with _SEARCH_PATH_LOCK:
                recorded_search_paths = _RECORDED_DEFAULT_SEARCH_PATHS
            if recorded_search_paths is not None:
                for sp_dir in recorded_search_paths:
                    sp_cand = (sp_dir / raw_outer).resolve()
                    if sp_cand.is_file():
                        return sp_cand, raw_inner
            for sp in os.environ.get("PXR_AR_DEFAULT_SEARCH_PATH", "").split(os.pathsep):
                if not sp:
                    continue
                sp_cand = (Path(sp) / raw_outer).resolve()
                if sp_cand.is_file():
                    return sp_cand, raw_inner
            # Fall back to configured Ar resolver search paths without ever mutating the host process cwd.
            cwd_cand = (Path.cwd() / raw_outer).resolve()
            if cwd_cand.is_file():
                if recorded_search_paths is not None:
                    return None
                ar_resolved = _resolve_in_isolated_cwd(raw_ref)
                if ar_resolved is None:
                    raise UsdAssetResolutionError(
                        f"can't safely resolve bare USD asset {raw_ref!r} while {cwd_cand} exists in the working "
                        "directory and thread-isolated cwd resolution isn't available; set "
                        "PXR_AR_DEFAULT_SEARCH_PATH, call Ar.DefaultResolver.SetDefaultSearchPath(...), or run "
                        "from a working directory without that colliding file"
                    )
            else:
                ar_resolved = str(resolver.Resolve(raw_ref))
            if ar_resolved:
                ar_outer, ar_inner = (
                    Ar.SplitPackageRelativePathOuter(ar_resolved)
                    if Ar.IsPackageRelativePath(ar_resolved)
                    else (ar_resolved, "")
                )
                ar_path = Path(ar_outer).resolve()
                if ar_path.is_file():
                    return ar_path, ar_inner or raw_inner
        return None

    anchored = resolver.CreateIdentifier(raw_ref, Ar.ResolvedPath(anchor)) if anchor else raw_ref
    resolved = str(resolver.Resolve(anchored))
    if not resolved:
        if anchor_dir is not None:
            fallback = _resolve_local_asset_ref(anchor_dir, raw_outer)
            return (fallback, raw_inner) if fallback is not None else None
        abs_str = layer.ComputeAbsolutePath(raw_ref) if hasattr(layer, "ComputeAbsolutePath") else ""
        if abs_str:
            resolved = abs_str
        else:
            return None
    inner = ""
    if Ar.IsPackageRelativePath(resolved):
        resolved, inner = Ar.SplitPackageRelativePathOuter(resolved)
    candidate = Path(resolved)
    return (candidate.resolve(), inner) if candidate.is_file() else None


def resolver_context_for_asset(
    root_path: Path,
    *,
    extra_search_paths: Sequence[str | Path] = (),
) -> Any:
    """Build an ``Ar.ResolverContext`` merging ambient search paths, extra roots, and *root_path*'s default context."""
    from pxr import Ar

    resolved = Path(root_path).resolve()
    resolver = Ar.GetResolver()
    current = resolver.GetCurrentContext()
    asset_default = resolver.CreateDefaultContextForAsset(str(resolved))

    search_paths: list[str] = []
    other_contexts: list[Any] = []

    def _add_search(sp: str) -> None:
        if sp and sp not in search_paths:
            search_paths.append(sp)

    for item in current.Get():
        if isinstance(item, Ar.DefaultResolverContext):
            for sp in item.GetSearchPath():
                _add_search(sp)
        elif item not in other_contexts:
            other_contexts.append(item)

    for sp in extra_search_paths:
        _add_search(str(sp))

    for item in asset_default.Get():
        if isinstance(item, Ar.DefaultResolverContext):
            for sp in item.GetSearchPath():
                _add_search(sp)
        elif item not in other_contexts:
            other_contexts.append(item)

    merged_items: list[Any] = []
    if search_paths:
        merged_items.append(Ar.DefaultResolverContext(search_paths))
    merged_items.extend(other_contexts)
    if not merged_items:
        return asset_default
    if len(merged_items) == 1:
        return Ar.ResolverContext(merged_items[0])
    return Ar.ResolverContext(merged_items)


def _format_target(target_path: Path, inner: str, *, cache_dir: str | Path | None = None) -> str:
    """Format a resolved target path, snapshotting local ``.usdz`` archives to content-addressed copies."""
    effective = (
        snapshot_usdz(target_path, cache_dir=cache_dir) if target_path.suffix.lower() == ".usdz" else target_path
    )
    return f"{effective}[{inner}]" if inner else str(effective)


def _canonical_unresolved_relative(raw_ref: str) -> str:
    """Normalize an explicit relative path such as ``./missing.png`` to a canonical relative string."""
    from pxr import Ar

    raw_outer, raw_inner = (
        Ar.SplitPackageRelativePathOuter(raw_ref) if Ar.IsPackageRelativePath(raw_ref) else (raw_ref, "")
    )
    norm_outer = posixpath.normpath(raw_outer.replace("\\", "/"))
    return f"{norm_outer}[{raw_inner}]" if raw_inner else norm_outer


def _anchor_unresolved_local_path(anchor_path: Path, raw_ref: str, *, allow_mdl: bool = False) -> str | None:
    """Anchor an unresolved local relative or bare path to *anchor_path*'s folder.

    Prevents anonymous snapshots or rewritten layers from resolving a missing file-relative or
    search-path arc (such as ``@./optional.usda@`` or ``@shared.usda@``) against an unrelated file
    in the current working directory or another stage's resolver context. When *allow_mdl* is true,
    leaves bare ``.mdl`` library names (such as ``@OmniPBR.mdl@``) untouched for renderer Material
    Definition Language (MDL) search paths.
    """
    if not raw_ref or "://" in raw_ref or raw_ref.startswith("anon:"):
        return None
    from pxr import Ar

    raw_outer, raw_inner = (
        Ar.SplitPackageRelativePathOuter(raw_ref) if Ar.IsPackageRelativePath(raw_ref) else (raw_ref, "")
    )
    if not raw_outer:
        return None
    if Path(raw_outer).is_absolute() or raw_outer.startswith(("/", "\\")):
        return None
    if ":" in raw_outer.split("/", 1)[0].split("\\", 1)[0]:
        return None
    is_explicit = raw_outer.startswith(("./", "../", ".\\", "..\\")) or raw_outer in (".", "..")
    if allow_mdl and not is_explicit and raw_outer.lower().endswith(".mdl"):
        return None
    anchored = str((anchor_path.resolve().parent / raw_outer).resolve())
    return f"{anchored}[{raw_inner}]" if raw_inner else anchored


def _rewrite_asset_value(
    value: Any,
    *,
    layer: Any,
    anchor_path: Path,
    asset_path_cls: type,
    asset_array_cls: type,
    value_block_cls: type,
    cache_dir: str | Path | None = None,
    anchored_unresolved: dict[str, str] | None = None,
    resolved_children: Mapping[Path, Path] | None = None,
) -> tuple[Any, bool]:
    """Rewrite resolvable ``Sdf.AssetPath`` entries and explicit relative paths to absolute paths."""
    if value is None or isinstance(value, value_block_cls):
        return value, False
    if isinstance(value, asset_path_cls):
        if not value.path:
            return value, False
        parts = resolve_local_usd_asset_parts(layer, value.path, anchor_path=anchor_path)
        if parts is None:
            anchored = _anchor_unresolved_local_path(anchor_path, value.path, allow_mdl=True)
            if anchored is None or anchored == value.path:
                return value, False
            if anchored_unresolved is not None:
                anchored_unresolved[anchored] = _canonical_unresolved_relative(value.path)
            return asset_path_cls(anchored), True
        target, inner = parts
        if not inner and resolved_children is not None and target in resolved_children:
            rewritten = str(resolved_children[target])
        else:
            rewritten = _format_target(target, inner, cache_dir=cache_dir)
        if rewritten == value.path:
            return value, False
        return asset_path_cls(rewritten), True
    if isinstance(value, asset_array_cls):
        out: list[Any] = []
        changed = False
        for item in value:
            new_item, item_changed = _rewrite_asset_value(
                item,
                layer=layer,
                anchor_path=anchor_path,
                asset_path_cls=asset_path_cls,
                asset_array_cls=asset_array_cls,
                value_block_cls=value_block_cls,
                cache_dir=cache_dir,
                anchored_unresolved=anchored_unresolved,
                resolved_children=resolved_children,
            )
            out.append(new_item)
            changed = changed or item_changed
        return (asset_array_cls(out), True) if changed else (value, False)
    return value, False


def _is_anchor_local(layer_path: Path, raw_ref: str, target_path: Path) -> bool:
    """Return whether *raw_ref* resolves to *target_path* from *layer_path*'s own folder without search paths."""
    from pxr import Ar

    raw_outer, _ = Ar.SplitPackageRelativePathOuter(raw_ref) if Ar.IsPackageRelativePath(raw_ref) else (raw_ref, "")
    candidate_raw = Path(raw_outer)
    candidate = (
        candidate_raw.resolve() if candidate_raw.is_absolute() else (layer_path.parent / candidate_raw).resolve()
    )
    return candidate.is_file() and candidate == target_path


def _iter_asset_strings(value: Any, asset_path_cls: type, asset_array_cls: type, value_block_cls: type) -> list[str]:
    if value is None or isinstance(value, value_block_cls):
        return []
    if isinstance(value, asset_path_cls):
        return [value.path] if value.path else []
    if isinstance(value, asset_array_cls):
        return [item.path for item in value if isinstance(item, asset_path_cls) and item.path]
    return []


def _iter_clip_refs(
    prim_spec: Any,
    asset_path_cls: type,
    asset_array_cls: type,
    value_block_cls: type,
) -> tuple[list[str], list[str]]:
    """Return ``(asset_refs, template_refs)`` authored in ``prim_spec``'s OpenUSD ``clips`` metadata."""
    if not prim_spec.HasInfo("clips"):
        return [], []
    clips_info = prim_spec.GetInfo("clips")
    if not isinstance(clips_info, Mapping):
        return [], []
    asset_refs: list[str] = []
    template_refs: list[str] = []
    for clip_set in clips_info.values():
        if not isinstance(clip_set, Mapping):
            continue
        for key in ("assetPaths", "manifestAssetPath"):
            if key in clip_set:
                asset_refs.extend(_iter_asset_strings(clip_set[key], asset_path_cls, asset_array_cls, value_block_cls))
        template = clip_set.get("templateAssetPath")
        if isinstance(template, str) and template:
            if "#" in template:
                template_refs.append(template)
            else:
                asset_refs.append(template)
    return asset_refs, template_refs


def resolve_clip_template_matches(
    template: str,
    anchor_path: Path,
    search_paths: Sequence[str] = (),
) -> tuple[Path | None, str, list[Path], bool]:
    """Resolve an OpenUSD ``templateAssetPath`` containing ``#`` placeholders to matching local files.

    Returns ``(resolved_dir, base_name, matched_files, is_anchor_local)`` where each entry in
    ``matched_files`` preserves the matched template filename (including symlinks) in sorted order.
    """
    if not template or "://" in template or template.startswith("anon:"):
        return None, "", [], True
    check_no_local_udim(template)
    norm = template.replace("\\", "/")
    dir_part, base_name = posixpath.split(norm)
    if not base_name or "#" not in base_name:
        return None, "", [], True
    parts = re.split(r"(#+)", base_name)
    pattern = re.compile("^" + "".join(r"-?[0-9]+" if p.startswith("#") else re.escape(p) for p in parts) + "$")

    def _match_in_dir(cand_dir: Path) -> list[Path]:
        if not cand_dir.is_dir():
            return []
        try:
            entries = sorted(cand_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            return []
        return [entry for entry in entries if entry.is_file() and pattern.fullmatch(entry.name)]

    if dir_part and (Path(dir_part).is_absolute() or dir_part.startswith("/")):
        abs_dir = Path(dir_part).resolve()
        return abs_dir, base_name, _match_in_dir(abs_dir), True
    if dir_part and ":" in dir_part.split("/", 1)[0]:
        return None, "", [], True

    anchor_parent = anchor_path.resolve().parent
    local_dir = (anchor_parent / (dir_part or ".")).resolve()
    local_matches = _match_in_dir(local_dir)
    is_explicit = norm.startswith(("./", "../")) or dir_part in (".", "..")
    if local_matches:
        return local_dir, base_name, local_matches, True

    fallback_sp_dir: Path | None = None
    if not is_explicit:
        with _SEARCH_PATH_LOCK:
            recorded = _RECORDED_DEFAULT_SEARCH_PATHS or ()
        all_search: list[str] = []
        for sp in (
            *search_paths,
            *(str(p) for p in recorded),
            *(p for p in os.environ.get("PXR_AR_DEFAULT_SEARCH_PATH", "").split(os.pathsep) if p),
        ):
            if sp and sp not in all_search:
                all_search.append(sp)
        for sp in all_search:
            sp_dir = (Path(sp) / (dir_part or ".")).resolve()
            sp_matches = _match_in_dir(sp_dir)
            if sp_matches:
                return sp_dir, base_name, sp_matches, False
            if fallback_sp_dir is None and sp_dir.is_dir():
                fallback_sp_dir = sp_dir

    if local_dir.is_dir():
        return local_dir, base_name, [], True
    if fallback_sp_dir is not None:
        return fallback_sp_dir, base_name, [], False
    return local_dir, base_name, [], True


def _prepare_clip_member_bytes(
    clip_real: Path,
    *,
    cache_dir: str | Path | None = None,
    active_stack: frozenset[Path] = frozenset(),
) -> bytes:
    """Read a template-matched clip file from disk, anchoring any internal local USD arcs."""
    raw = clip_real.read_bytes()
    suffix = clip_real.suffix.lower()
    if suffix not in USD_LAYER_EXTENSIONS or clip_real in active_stack:
        return raw
    if suffix == ".usda" and b"@" not in raw and b"clips" not in raw:
        return raw
    anon = _open_layer_anonymous(clip_real)
    if anon is None:
        return raw

    from pxr import Ar, Sdf

    asset_types = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)
    has_arcs = bool(anon.subLayerPaths)

    def _scan_has_arcs(prim_spec: Any) -> bool:
        for list_op in (prim_spec.referenceList, prim_spec.payloadList):
            for field in _LIST_OP_FIELDS:
                if any(item.assetPath for item in getattr(list_op, field)):
                    return True
        clip_assets, clip_tpls = _iter_clip_refs(prim_spec, Sdf.AssetPath, Sdf.AssetPathArray, Sdf.ValueBlock)
        if clip_assets or clip_tpls:
            return True
        for attr_spec in prim_spec.attributes:
            if attr_spec.typeName not in asset_types:
                continue
            if attr_spec.HasDefaultValue() and _iter_asset_strings(
                attr_spec.default, Sdf.AssetPath, Sdf.AssetPathArray, Sdf.ValueBlock
            ):
                return True
            for sample_time in anon.ListTimeSamplesForPath(attr_spec.path):
                if _iter_asset_strings(
                    anon.QueryTimeSample(attr_spec.path, sample_time),
                    Sdf.AssetPath,
                    Sdf.AssetPathArray,
                    Sdf.ValueBlock,
                ):
                    return True
        for child in prim_spec.nameChildren:
            if _scan_has_arcs(child):
                return True
        for variant_set in prim_spec.variantSets.values():
            for variant in variant_set.variants.values():
                if _scan_has_arcs(variant.primSpec):
                    return True
        return False

    if not has_arcs:
        has_arcs = any(_scan_has_arcs(root_prim) for root_prim in anon.rootPrims)
    if not has_arcs:
        return raw

    clip_ctx = resolver_context_for_asset(clip_real)
    clip_search_paths = _context_search_paths(clip_ctx)
    deps_dir = _clip_template_snapshot_dir(cache_dir) / "deps"
    next_stack = active_stack | {clip_real}
    anchored_unresolved: dict[str, str] = {}

    def _resolve_clip_arc(raw_ref: str) -> str | None:
        parts = resolve_local_usd_asset_parts(anon, raw_ref, anchor_path=clip_real)
        if parts is None:
            anchored = _anchor_unresolved_local_path(clip_real, raw_ref)
            if anchored is not None:
                anchored_unresolved[anchored] = _canonical_unresolved_relative(raw_ref)
            return anchored
        target_path, inner = parts
        if target_path.suffix.lower() == ".usdz":
            return _format_target(target_path, inner, cache_dir=cache_dir)
        if not inner and target_path.suffix.lower() in USD_LAYER_EXTENSIONS and target_path not in next_stack:
            mat = materialize_self_contained_source(target_path, out_dir=deps_dir, cache_dir=cache_dir)
            return str(mat)
        return f"{target_path}[{inner}]" if inner else str(target_path)

    with Ar.ResolverContextBinder(clip_ctx):
        for idx in range(len(anon.subLayerPaths)):
            rep = _resolve_clip_arc(anon.subLayerPaths[idx])
            if rep is not None and rep != anon.subLayerPaths[idx]:
                anon.subLayerPaths[idx] = rep

        def _rewrite_clip_prim(prim_spec: Any) -> None:
            for field in _LIST_OP_FIELDS:
                refs = list(getattr(prim_spec.referenceList, field))
                if refs:
                    new_refs = []
                    changed = False
                    for ref in refs:
                        new_ref = ref
                        if ref.assetPath:
                            rep = _resolve_clip_arc(ref.assetPath)
                            if rep is not None and rep != ref.assetPath:
                                new_ref = Sdf.Reference(
                                    assetPath=rep,
                                    primPath=ref.primPath,
                                    layerOffset=ref.layerOffset,
                                    customData=ref.customData,
                                )
                                changed = True
                        new_refs.append(new_ref)
                    if changed:
                        setattr(prim_spec.referenceList, field, new_refs)
                payloads = list(getattr(prim_spec.payloadList, field))
                if payloads:
                    new_payloads = []
                    changed = False
                    for pl in payloads:
                        new_pl = pl
                        if pl.assetPath:
                            rep = _resolve_clip_arc(pl.assetPath)
                            if rep is not None and rep != pl.assetPath:
                                new_pl = Sdf.Payload(
                                    assetPath=rep,
                                    primPath=pl.primPath,
                                    layerOffset=pl.layerOffset,
                                )
                                changed = True
                        new_payloads.append(new_pl)
                    if changed:
                        setattr(prim_spec.payloadList, field, new_payloads)

            _rewrite_clips_info(
                prim_spec,
                anchor_path=clip_real,
                resolve_target=_resolve_clip_arc,
                asset_path_cls=Sdf.AssetPath,
                asset_array_cls=Sdf.AssetPathArray,
                value_block_cls=Sdf.ValueBlock,
                search_paths=clip_search_paths,
                cache_dir=cache_dir,
                anchored_unresolved=anchored_unresolved,
                active_stack=next_stack,
            )

            for attr_spec in prim_spec.attributes:
                if attr_spec.typeName not in asset_types:
                    continue
                if attr_spec.HasDefaultValue():
                    new_val, changed = _rewrite_asset_value(
                        attr_spec.default,
                        layer=anon,
                        anchor_path=clip_real,
                        asset_path_cls=Sdf.AssetPath,
                        asset_array_cls=Sdf.AssetPathArray,
                        value_block_cls=Sdf.ValueBlock,
                        cache_dir=cache_dir,
                        anchored_unresolved=anchored_unresolved,
                    )
                    if changed:
                        attr_spec.default = new_val
                for sample_time in anon.ListTimeSamplesForPath(attr_spec.path):
                    sample_val = anon.QueryTimeSample(attr_spec.path, sample_time)
                    new_val, changed = _rewrite_asset_value(
                        sample_val,
                        layer=anon,
                        anchor_path=clip_real,
                        asset_path_cls=Sdf.AssetPath,
                        asset_array_cls=Sdf.AssetPathArray,
                        value_block_cls=Sdf.ValueBlock,
                        cache_dir=cache_dir,
                        anchored_unresolved=anchored_unresolved,
                    )
                    if changed:
                        anon.SetTimeSample(attr_spec.path, sample_time, new_val)

            for child in prim_spec.nameChildren:
                _rewrite_clip_prim(child)
            for variant_set in prim_spec.variantSets.values():
                for variant in variant_set.variants.values():
                    _rewrite_clip_prim(variant.primSpec)

        for root_prim in anon.rootPrims:
            _rewrite_clip_prim(root_prim)

    if anchored_unresolved:
        custom = dict(anon.customLayerData) if anon.customLayerData else {}
        existing_anchored = custom.get(ANCHORED_REFS_KEY)
        merged_anchored = dict(existing_anchored) if isinstance(existing_anchored, dict) else {}
        merged_anchored.update(anchored_unresolved)
        custom[ANCHORED_REFS_KEY] = merged_anchored
        anon.customLayerData = custom

    if suffix == ".usdc":
        with tempfile.TemporaryDirectory(prefix="nexus_clip_usdc_") as tmp_dir:
            tmp_usdc = Path(tmp_dir) / clip_real.name
            if anon.Export(str(tmp_usdc)):
                return tmp_usdc.read_bytes()
    return anon.ExportToString().encode("utf-8")


def _snapshot_clip_template(
    template: str,
    *,
    anchor_path: Path,
    search_paths: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    active_stack: frozenset[Path] = frozenset(),
) -> tuple[str | None, str | None]:
    """Snapshot local files matching a ``#``-templated ``templateAssetPath`` into a content-addressed folder.

    Returns ``(rewritten_template, canonical_unresolved)``, populating ``canonical_unresolved`` only when
    no files match and the call anchors a relative template to ``anchor_path.parent``.
    """
    if not template or "://" in template or template.startswith("anon:"):
        return None, None
    parent_dir, base_name, matched_files, _is_local = resolve_clip_template_matches(template, anchor_path, search_paths)
    if parent_dir is None or not base_name:
        return None, None
    if matched_files:
        prepared: list[tuple[str, bytes, str]] = []
        bundle_hasher = hashlib.sha256()
        bundle_hasher.update(base_name.encode("utf-8") + b"\0")
        for clip_entry in matched_files:
            file_bytes = _prepare_clip_member_bytes(
                clip_entry.resolve(),
                cache_dir=cache_dir,
                active_stack=active_stack,
            )
            file_sha = hashlib.sha256(file_bytes).hexdigest()
            prepared.append((clip_entry.name, file_bytes, file_sha))
            bundle_hasher.update(f"{clip_entry.name}\0{file_sha}\n".encode())
        snap_dir = _clip_template_snapshot_dir(cache_dir) / bundle_hasher.hexdigest()[:32]
        snap_dir.mkdir(parents=True, exist_ok=True)
        for clip_name, file_bytes, file_sha in prepared:
            dst = snap_dir / clip_name
            if dst.is_file() and dst.stat().st_size == len(file_bytes) and _sha256_file(dst) == file_sha:
                continue
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=snap_dir,
                    prefix=f".{file_sha[:12]}-",
                    suffix=Path(clip_name).suffix,
                    delete=False,
                ) as tmp_file:
                    tmp_path = Path(tmp_file.name)
                    tmp_file.write(file_bytes)
                os.replace(tmp_path, dst)
                tmp_path = None
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
        return str(snap_dir / base_name), None

    norm = template.replace("\\", "/")
    dir_part, _ = posixpath.split(norm)
    if dir_part and (Path(dir_part).is_absolute() or dir_part.startswith("/")):
        return None, None
    anchored = str(parent_dir / base_name)
    return anchored, posixpath.normpath(norm)


def _rewrite_clip_template(
    template: str,
    *,
    anchor_path: Path,
    resolve_target: Callable[[str], str | None],
    search_paths: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    anchored_unresolved: dict[str, str] | None = None,
    active_stack: frozenset[Path] = frozenset(),
) -> str | None:
    """Snapshot, resolve, or anchor a ``templateAssetPath`` string in ``clips`` metadata."""
    if not template or "://" in template or template.startswith("anon:"):
        return None
    if "#" not in template:
        return resolve_target(template)
    rewritten, canonical_unresolved = _snapshot_clip_template(
        template,
        anchor_path=anchor_path,
        search_paths=search_paths,
        cache_dir=cache_dir,
        active_stack=active_stack,
    )
    if rewritten is not None and canonical_unresolved is not None and anchored_unresolved is not None:
        anchored_unresolved[rewritten] = canonical_unresolved
    return rewritten


def _rewrite_clips_info(
    prim_spec: Any,
    *,
    anchor_path: Path,
    resolve_target: Callable[[str], str | None],
    asset_path_cls: type,
    asset_array_cls: type,
    value_block_cls: type,
    search_paths: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    anchored_unresolved: dict[str, str] | None = None,
    active_stack: frozenset[Path] = frozenset(),
) -> None:
    """Rewrite relative/search-path value-clip paths in ``prim_spec``'s ``clips`` metadata in place."""
    if not prim_spec.HasInfo("clips"):
        return
    clips_info = prim_spec.GetInfo("clips")
    if not isinstance(clips_info, Mapping):
        return
    new_clips: dict[str, Any] = {}
    clips_changed = False
    for set_name, clip_set in clips_info.items():
        if not isinstance(clip_set, Mapping):
            new_clips[set_name] = clip_set
            continue
        new_set = dict(clip_set)
        set_changed = False
        for key in ("assetPaths", "manifestAssetPath"):
            if key not in new_set:
                continue
            val = new_set[key]
            if val is None or isinstance(val, value_block_cls):
                continue
            if isinstance(val, asset_path_cls):
                if val.path:
                    rep = resolve_target(val.path)
                    if rep is not None and rep != val.path:
                        new_set[key] = asset_path_cls(rep)
                        set_changed = True
            elif isinstance(val, asset_array_cls):
                out_items: list[Any] = []
                arr_changed = False
                for item in val:
                    if isinstance(item, asset_path_cls) and item.path:
                        rep = resolve_target(item.path)
                        if rep is not None and rep != item.path:
                            out_items.append(asset_path_cls(rep))
                            arr_changed = True
                            continue
                    out_items.append(item)
                if arr_changed:
                    new_set[key] = asset_array_cls(out_items)
                    set_changed = True
        template = new_set.get("templateAssetPath")
        if isinstance(template, str) and template:
            rep_tpl = _rewrite_clip_template(
                template,
                anchor_path=anchor_path,
                resolve_target=resolve_target,
                search_paths=search_paths,
                cache_dir=cache_dir,
                anchored_unresolved=anchored_unresolved,
                active_stack=active_stack,
            )
            if rep_tpl is not None and rep_tpl != template:
                new_set["templateAssetPath"] = rep_tpl
                set_changed = True
        new_clips[set_name] = new_set if set_changed else clip_set
        clips_changed = clips_changed or set_changed
    if clips_changed:
        prim_spec.SetInfo("clips", new_clips)


def _context_search_paths(ctx: Any) -> tuple[str, ...]:
    """Return normalized search paths carried by *ctx*'s ``Ar.DefaultResolverContext`` items."""
    from pxr import Ar

    out: list[str] = []
    for item in ctx.Get():
        if isinstance(item, Ar.DefaultResolverContext):
            for sp in item.GetSearchPath():
                if sp:
                    norm = str(Path(sp).resolve())
                    if norm not in out:
                        out.append(norm)
    return tuple(out)


def _open_layer_anonymous(layer_path: Path) -> Any:
    """Open *layer_path* through ``Sdf.Layer.OpenAsAnonymous``, wrapping OpenUSD parse errors."""
    from pxr import Sdf, Tf

    try:
        return Sdf.Layer.OpenAsAnonymous(str(layer_path))
    except Tf.ErrorException as exc:
        raise UsdAssetResolutionError(f"could not parse USD layer {layer_path}: {exc}") from exc


def materialize_self_contained_source(
    src_path: str | Path,
    *,
    out_dir: Path,
    cache_dir: str | Path | None = None,
    shared_memo: dict[tuple[Path, tuple[str, ...]], tuple[Path, bool]] | None = None,
) -> Path:
    """Prepare one local USD source asset so plain file-based consumers resolve every arc under its own context.

    Snapshotting ``.usdz`` archives to content-addressed paths isolates mutable local archives from open
    stages. Rewriting local ``.usd``/``.usda``/``.usdc`` files under *out_dir* happens only when a layer or
    its transitive dependencies rely on search-path resolution or target a ``.usdz`` archive, anchoring every
    resolved arc strictly against *src_path*'s own ``Ar.ResolverContext`` with zero cross-source pooling.
    Passing a shared *out_dir* and *shared_memo* across stacked layers preserves the same rewritten target
    path whenever two layers resolve the same dependency with matching content, so reference and payload
    list-op deletions match cleanly across layers.
    """
    resolved_src = Path(src_path).resolve()
    if resolved_src.suffix.lower() == ".usdz":
        return snapshot_usdz(resolved_src, cache_dir=cache_dir)
    if resolved_src.suffix.lower() not in USD_LAYER_EXTENSIONS or not resolved_src.is_file():
        return resolved_src

    from pxr import Ar, Sdf

    asset_types = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)
    src_ctx = resolver_context_for_asset(resolved_src)
    search_paths = _context_search_paths(src_ctx)
    memo: dict[tuple[Path, tuple[str, ...]], tuple[Path, bool]] = {} if shared_memo is None else shared_memo
    visiting: set[Path] = set()

    def _prepare(layer_path: Path) -> tuple[Path, bool]:
        memo_key = (layer_path, search_paths)
        if memo_key in memo:
            return memo[memo_key]
        if layer_path in visiting:
            return layer_path, False
        anon = _open_layer_anonymous(layer_path)
        if anon is None:
            memo[memo_key] = (layer_path, False)
            return layer_path, False

        visiting.add(layer_path)
        try:
            raw_arcs: list[tuple[str, bool]] = [(sub, False) for sub in anon.subLayerPaths]
            clip_templates: list[str] = []

            def _scan_prim(prim_spec: Any) -> None:
                for list_op in (prim_spec.referenceList, prim_spec.payloadList):
                    for field in _LIST_OP_FIELDS:
                        for item in getattr(list_op, field):
                            if item.assetPath:
                                raw_arcs.append((item.assetPath, False))
                clip_assets, clip_tpls = _iter_clip_refs(prim_spec, Sdf.AssetPath, Sdf.AssetPathArray, Sdf.ValueBlock)
                raw_arcs.extend((path_str, False) for path_str in clip_assets)
                clip_templates.extend(clip_tpls)
                for attr_spec in prim_spec.attributes:
                    if attr_spec.typeName not in asset_types:
                        continue
                    if attr_spec.HasDefaultValue():
                        raw_arcs.extend(
                            (path_str, True)
                            for path_str in _iter_asset_strings(
                                attr_spec.default, Sdf.AssetPath, Sdf.AssetPathArray, Sdf.ValueBlock
                            )
                        )
                    for sample_time in anon.ListTimeSamplesForPath(attr_spec.path):
                        raw_arcs.extend(
                            (path_str, True)
                            for path_str in _iter_asset_strings(
                                anon.QueryTimeSample(attr_spec.path, sample_time),
                                Sdf.AssetPath,
                                Sdf.AssetPathArray,
                                Sdf.ValueBlock,
                            )
                        )
                for child in prim_spec.nameChildren:
                    _scan_prim(child)
                for variant_set in prim_spec.variantSets.values():
                    for variant in variant_set.variants.values():
                        _scan_prim(variant.primSpec)

            for root_prim in anon.rootPrims:
                _scan_prim(root_prim)

            needs_rewrite = False
            resolved_children: dict[Path, Path] = {}
            for raw_ref, is_attr in raw_arcs:
                parts = resolve_local_usd_asset_parts(anon, raw_ref, anchor_path=layer_path)
                if parts is None:
                    anchored = _anchor_unresolved_local_path(layer_path, raw_ref, allow_mdl=is_attr)
                    if anchored is not None and anchored != raw_ref:
                        needs_rewrite = True
                    continue
                target_path, inner = parts
                if target_path.suffix.lower() == ".usdz":
                    needs_rewrite = True
                    continue
                if not inner and target_path.suffix.lower() in USD_LAYER_EXTENSIONS:
                    if target_path not in resolved_children:
                        child_eff, child_rewritten = _prepare(target_path)
                        resolved_children[target_path] = child_eff
                        if child_rewritten:
                            needs_rewrite = True
                    if not _is_anchor_local(layer_path, raw_ref, target_path):
                        needs_rewrite = True
                elif not _is_anchor_local(layer_path, raw_ref, target_path):
                    needs_rewrite = True
            for tpl in clip_templates:
                parent_dir, base_name, matched_files, is_local = resolve_clip_template_matches(
                    tpl, layer_path, search_paths
                )
                if matched_files or not is_local:
                    needs_rewrite = True
                elif parent_dir is not None and base_name and str(parent_dir / base_name) != tpl:
                    needs_rewrite = True

            if not needs_rewrite:
                memo[memo_key] = (layer_path, False)
                return layer_path, False

            anchored_unresolved: dict[str, str] = {}

            def _resolve_rewritten_target(raw_ref: str) -> str | None:
                parts = resolve_local_usd_asset_parts(anon, raw_ref, anchor_path=layer_path)
                if parts is None:
                    anchored = _anchor_unresolved_local_path(layer_path, raw_ref)
                    if anchored is not None:
                        anchored_unresolved[anchored] = _canonical_unresolved_relative(raw_ref)
                    return anchored
                target_path, inner = parts
                if target_path.suffix.lower() == ".usdz":
                    return _format_target(target_path, inner, cache_dir=cache_dir)
                if not inner and target_path in resolved_children:
                    return str(resolved_children[target_path])
                return f"{target_path}[{inner}]" if inner else str(target_path)

            for idx in range(len(anon.subLayerPaths)):
                replacement = _resolve_rewritten_target(anon.subLayerPaths[idx])
                if replacement is not None and replacement != anon.subLayerPaths[idx]:
                    anon.subLayerPaths[idx] = replacement

            def _rewrite_prim(prim_spec: Any) -> None:
                for field in _LIST_OP_FIELDS:
                    refs = list(getattr(prim_spec.referenceList, field))
                    if refs:
                        new_refs = []
                        changed = False
                        for ref in refs:
                            new_ref = ref
                            if ref.assetPath:
                                replacement = _resolve_rewritten_target(ref.assetPath)
                                if replacement is not None and replacement != ref.assetPath:
                                    new_ref = Sdf.Reference(
                                        assetPath=replacement,
                                        primPath=ref.primPath,
                                        layerOffset=ref.layerOffset,
                                        customData=ref.customData,
                                    )
                                    changed = True
                            new_refs.append(new_ref)
                        if changed:
                            setattr(prim_spec.referenceList, field, new_refs)

                    payloads = list(getattr(prim_spec.payloadList, field))
                    if payloads:
                        new_payloads = []
                        changed = False
                        for pl in payloads:
                            new_pl = pl
                            if pl.assetPath:
                                replacement = _resolve_rewritten_target(pl.assetPath)
                                if replacement is not None and replacement != pl.assetPath:
                                    new_pl = Sdf.Payload(
                                        assetPath=replacement,
                                        primPath=pl.primPath,
                                        layerOffset=pl.layerOffset,
                                    )
                                    changed = True
                            new_payloads.append(new_pl)
                        if changed:
                            setattr(prim_spec.payloadList, field, new_payloads)

                _rewrite_clips_info(
                    prim_spec,
                    anchor_path=layer_path,
                    resolve_target=_resolve_rewritten_target,
                    asset_path_cls=Sdf.AssetPath,
                    asset_array_cls=Sdf.AssetPathArray,
                    value_block_cls=Sdf.ValueBlock,
                    search_paths=search_paths,
                    cache_dir=cache_dir,
                    anchored_unresolved=anchored_unresolved,
                    active_stack=frozenset(visiting),
                )

                for attr_spec in prim_spec.attributes:
                    if attr_spec.typeName not in asset_types:
                        continue
                    if attr_spec.HasDefaultValue():
                        new_val, changed = _rewrite_asset_value(
                            attr_spec.default,
                            layer=anon,
                            anchor_path=layer_path,
                            asset_path_cls=Sdf.AssetPath,
                            asset_array_cls=Sdf.AssetPathArray,
                            value_block_cls=Sdf.ValueBlock,
                            cache_dir=cache_dir,
                            anchored_unresolved=anchored_unresolved,
                            resolved_children=resolved_children,
                        )
                        if changed:
                            attr_spec.default = new_val
                    for sample_time in anon.ListTimeSamplesForPath(attr_spec.path):
                        sample_val = anon.QueryTimeSample(attr_spec.path, sample_time)
                        new_val, changed = _rewrite_asset_value(
                            sample_val,
                            layer=anon,
                            anchor_path=layer_path,
                            asset_path_cls=Sdf.AssetPath,
                            asset_array_cls=Sdf.AssetPathArray,
                            value_block_cls=Sdf.ValueBlock,
                            cache_dir=cache_dir,
                            anchored_unresolved=anchored_unresolved,
                            resolved_children=resolved_children,
                        )
                        if changed:
                            anon.SetTimeSample(attr_spec.path, sample_time, new_val)

                for child in prim_spec.nameChildren:
                    _rewrite_prim(child)
                for variant_set in prim_spec.variantSets.values():
                    for variant in variant_set.variants.values():
                        _rewrite_prim(variant.primSpec)

            for root_prim in anon.rootPrims:
                _rewrite_prim(root_prim)

            custom = dict(anon.customLayerData) if anon.customLayerData else {}
            custom_changed = False
            if SOURCE_PATH_KEY not in custom:
                custom[SOURCE_PATH_KEY] = str(layer_path)
                custom_changed = True
            if anchored_unresolved:
                existing_anchored = custom.get(ANCHORED_REFS_KEY)
                merged_anchored = dict(existing_anchored) if isinstance(existing_anchored, dict) else {}
                merged_anchored.update(anchored_unresolved)
                custom[ANCHORED_REFS_KEY] = merged_anchored
                custom_changed = True
            if custom_changed:
                anon.customLayerData = custom

            exported_bytes = anon.ExportToString().encode("utf-8")
            content_sha = hashlib.sha256(exported_bytes).hexdigest()
            safe_stem = layer_path.stem[:100]
            out_dir.mkdir(parents=True, exist_ok=True)
            rewritten_path = (out_dir / f"{content_sha[:16]}_{safe_stem}.usda").resolve()
            if not rewritten_path.is_file() or _sha256_file(rewritten_path) != content_sha:
                tmp_path: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(
                        dir=out_dir,
                        prefix=f".{content_sha[:12]}-",
                        suffix=".usda",
                        delete=False,
                    ) as tmp_file:
                        tmp_path = Path(tmp_file.name)
                        tmp_file.write(exported_bytes)
                    os.replace(tmp_path, rewritten_path)
                    tmp_path = None
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
            memo[memo_key] = (rewritten_path, True)
            return rewritten_path, True
        finally:
            visiting.discard(layer_path)

    with Ar.ResolverContextBinder(src_ctx):
        effective_path, _ = _prepare(resolved_src)
    return effective_path


def clone_anonymous_layer_stack(
    root_path: Path,
    resolver_ctx: Any,
    *,
    clone_references: bool = True,
    cloned_cache: dict[Path, Any] | None = None,
    record_source_path: bool = True,
    cache_dir: str | Path | None = None,
) -> tuple[Any, dict[str, Path], list[Any]]:
    """Open *root_path* and its local file layers via ``Sdf.Layer.OpenAsAnonymous`` without mutating global layers.

    Rewrites local sublayers to cloned anonymous layers (or content-addressed ``.usdz`` snapshots). When
    *clone_references* is true, recursively clones local reference and payload arcs across prims,
    descendants, and ``variantSets``, snapshots local ``.usdz`` targets, and rewrites resolvable
    ``Sdf.AssetPath`` attribute values so anonymous layers preserve the authoring layer's base folder.

    Returns ``(anon_root, origin_by_identifier, keep_alive_layers)``.
    """
    from pxr import Ar, Sdf

    asset_types = (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray)
    cache: dict[Path, Any] = {} if cloned_cache is None else cloned_cache
    origin_by_id: dict[str, Path] = {}
    keep_alive: list[Any] = []
    keep_alive_ids: set[str] = set()

    def _track(layer_path: Path, anon: Any) -> Any:
        origin_by_id[anon.identifier] = layer_path
        if anon.identifier not in keep_alive_ids:
            keep_alive_ids.add(anon.identifier)
            keep_alive.append(anon)
        return anon

    def _clone(layer_path: Path, active_stack: frozenset[Path]) -> Any:
        if layer_path in cache:
            return _track(layer_path, cache[layer_path])
        anon = _open_layer_anonymous(layer_path)
        if anon is None:
            return None
        cache[layer_path] = anon
        _track(layer_path, anon)
        anchored_unresolved: dict[str, str] = {}

        next_stack = active_stack | {layer_path}
        for idx in range(len(anon.subLayerPaths)):
            raw_sub = anon.subLayerPaths[idx]
            parts = resolve_local_usd_asset_parts(anon, raw_sub, anchor_path=layer_path)
            if parts is None:
                anchored = _anchor_unresolved_local_path(layer_path, raw_sub)
                if anchored is not None and anchored != raw_sub:
                    anchored_unresolved[anchored] = _canonical_unresolved_relative(raw_sub)
                    anon.subLayerPaths[idx] = anchored
                continue
            sub_path, inner = parts
            if not inner and sub_path.suffix.lower() in USD_LAYER_EXTENSIONS and sub_path not in next_stack:
                child_anon = _clone(sub_path, next_stack)
                if child_anon is not None:
                    anon.subLayerPaths[idx] = child_anon.identifier
            else:
                anon.subLayerPaths[idx] = _format_target(sub_path, inner, cache_dir=cache_dir)

        if clone_references:

            def _resolve_arc_target(raw_asset: str) -> str | None:
                parts = resolve_local_usd_asset_parts(anon, raw_asset, anchor_path=layer_path)
                if parts is None:
                    anchored = _anchor_unresolved_local_path(layer_path, raw_asset)
                    if anchored is not None:
                        anchored_unresolved[anchored] = _canonical_unresolved_relative(raw_asset)
                    return anchored
                target_path, inner = parts
                if not inner and target_path.suffix.lower() in USD_LAYER_EXTENSIONS:
                    if target_path in cache:
                        return _track(target_path, cache[target_path]).identifier
                    if target_path not in next_stack:
                        child_anon = _clone(target_path, next_stack)
                        if child_anon is not None:
                            return child_anon.identifier
                return _format_target(target_path, inner, cache_dir=cache_dir)

            def _rewrite_prim(prim_spec: Any) -> None:
                for field in _LIST_OP_FIELDS:
                    refs = list(getattr(prim_spec.referenceList, field))
                    if refs:
                        new_refs = []
                        changed = False
                        for ref in refs:
                            new_ref = ref
                            if ref.assetPath:
                                replacement = _resolve_arc_target(ref.assetPath)
                                if replacement is not None and replacement != ref.assetPath:
                                    new_ref = Sdf.Reference(
                                        assetPath=replacement,
                                        primPath=ref.primPath,
                                        layerOffset=ref.layerOffset,
                                        customData=ref.customData,
                                    )
                                    changed = True
                            new_refs.append(new_ref)
                        if changed:
                            setattr(prim_spec.referenceList, field, new_refs)

                    payloads = list(getattr(prim_spec.payloadList, field))
                    if payloads:
                        new_payloads = []
                        changed = False
                        for pl in payloads:
                            new_pl = pl
                            if pl.assetPath:
                                replacement = _resolve_arc_target(pl.assetPath)
                                if replacement is not None and replacement != pl.assetPath:
                                    new_pl = Sdf.Payload(
                                        assetPath=replacement,
                                        primPath=pl.primPath,
                                        layerOffset=pl.layerOffset,
                                    )
                                    changed = True
                            new_payloads.append(new_pl)
                        if changed:
                            setattr(prim_spec.payloadList, field, new_payloads)

                _rewrite_clips_info(
                    prim_spec,
                    anchor_path=layer_path,
                    resolve_target=_resolve_arc_target,
                    asset_path_cls=Sdf.AssetPath,
                    asset_array_cls=Sdf.AssetPathArray,
                    value_block_cls=Sdf.ValueBlock,
                    search_paths=_context_search_paths(resolver_ctx),
                    cache_dir=cache_dir,
                    anchored_unresolved=anchored_unresolved,
                    active_stack=next_stack,
                )

                for attr_spec in prim_spec.attributes:
                    if attr_spec.typeName not in asset_types:
                        continue
                    if attr_spec.HasDefaultValue():
                        new_val, changed = _rewrite_asset_value(
                            attr_spec.default,
                            layer=anon,
                            anchor_path=layer_path,
                            asset_path_cls=Sdf.AssetPath,
                            asset_array_cls=Sdf.AssetPathArray,
                            value_block_cls=Sdf.ValueBlock,
                            cache_dir=cache_dir,
                            anchored_unresolved=anchored_unresolved,
                        )
                        if changed:
                            attr_spec.default = new_val
                    for sample_time in anon.ListTimeSamplesForPath(attr_spec.path):
                        sample_val = anon.QueryTimeSample(attr_spec.path, sample_time)
                        new_val, changed = _rewrite_asset_value(
                            sample_val,
                            layer=anon,
                            anchor_path=layer_path,
                            asset_path_cls=Sdf.AssetPath,
                            asset_array_cls=Sdf.AssetPathArray,
                            value_block_cls=Sdf.ValueBlock,
                            cache_dir=cache_dir,
                            anchored_unresolved=anchored_unresolved,
                        )
                        if changed:
                            anon.SetTimeSample(attr_spec.path, sample_time, new_val)

                for child in prim_spec.nameChildren:
                    _rewrite_prim(child)
                for variant_set in prim_spec.variantSets.values():
                    for variant in variant_set.variants.values():
                        _rewrite_prim(variant.primSpec)

            for root_prim in anon.rootPrims:
                _rewrite_prim(root_prim)

        custom = dict(anon.customLayerData) if anon.customLayerData else {}
        custom_changed = False
        if record_source_path and SOURCE_PATH_KEY not in custom:
            custom[SOURCE_PATH_KEY] = str(layer_path)
            custom_changed = True
        if anchored_unresolved:
            existing_anchored = custom.get(ANCHORED_REFS_KEY)
            merged_anchored = dict(existing_anchored) if isinstance(existing_anchored, dict) else {}
            merged_anchored.update(anchored_unresolved)
            custom[ANCHORED_REFS_KEY] = merged_anchored
            custom_changed = True
        if custom_changed:
            anon.customLayerData = custom

        return anon

    with Ar.ResolverContextBinder(resolver_ctx):
        root_anon = _clone(Path(root_path).resolve(), frozenset())
    return root_anon, origin_by_id, keep_alive


def open_isolated_stage(
    path: str | Path,
    *,
    load_set: Any = None,
    extra_search_paths: Sequence[str | Path] = (),
    cache_dir: str | Path | None = None,
) -> Any:
    """Open *path* as an isolated ``Usd.Stage`` reading fresh on-disk content without mutating global ``Sdf.Layer`` objects."""
    from pxr import Ar, Usd

    load = Usd.Stage.LoadAll if load_set is None else load_set
    raw_path = Path(path)
    if not raw_path.is_file():
        return Usd.Stage.Open(str(path), load)

    resolved = raw_path.resolve()
    ctx = resolver_context_for_asset(resolved, extra_search_paths=extra_search_paths)
    if resolved.suffix.lower() == ".usdz":
        snap = snapshot_usdz(resolved, cache_dir=cache_dir)
        with Ar.ResolverContextBinder(ctx):
            return Usd.Stage.Open(str(snap), ctx, load)
    if resolved.suffix.lower() not in USD_LAYER_EXTENSIONS:
        with Ar.ResolverContextBinder(ctx):
            return Usd.Stage.Open(str(resolved), ctx, load)

    anon_root, _origins, keep_alive = clone_anonymous_layer_stack(
        resolved,
        ctx,
        clone_references=True,
        cache_dir=cache_dir,
    )
    if anon_root is None:
        with Ar.ResolverContextBinder(ctx):
            return Usd.Stage.Open(str(resolved), ctx, load)
    with Ar.ResolverContextBinder(ctx):
        stage = Usd.Stage.Open(anon_root, ctx, load)
    retained = [layer for layer in keep_alive if layer.identifier != anon_root.identifier]
    if retained:
        weakref.finalize(stage, retained.clear)
    return stage
