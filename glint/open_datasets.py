"""Zero-Auth CC0 Public API Dataset Fetchers for GLINT Phase-1 Pretraining.

Eliminates manual Kaggle "Add Input" dataset attachment by fetching CC0-licensed
true linear HDR panoramas (`.hdr` / `.exr`), photoscanned PBR albedo textures, and
optional real-world photographs directly via public, keyless HTTPS APIs:

1. **`polyhaven_hdris`** — Poly Haven HDRIs (`https://api.polyhaven.com/assets?t=hdris`)
   - License: CC0 1.0 (free for research & commercial AI/ML training; requires unique
     `User-Agent` and visible attribution credit per https://polyhaven.com/our-api).
   - ~997+ genuine 32-bit linear HDR panoramas (`.hdr` / `.exr`), stratified across
     scene categories (outdoor, indoor, studio, skies, urban, nature, night).
2. **`polyhaven_textures`** — Poly Haven PBR Textures (`https://api.polyhaven.com/assets?t=textures`)
   - License: CC0 1.0, keyless.
   - ~869+ photoscanned seamless surfaces; downloads ONLY diffuse/albedo color maps
     (never normal/roughness/displacement maps) for crisp sub-Nyquist micro-texture.
3. **`ambientcg_hdris`** — ambientCG HDRIs (`https://ambientcg.com/api/v2/full_json?type=HDRI`)
   - License: CC0 1.0, keyless.
   - ~420+ real HDRIs; supports both direct `.hdr`/`.exr` downloads and ambientCG's
     repackaged `.zip` archives (safely extracts only linear `.hdr`/`.exr` files and
     discards `.blend`/`.usdc`/preview files).
4. **`ambientcg_materials`** — ambientCG PBR Materials (`https://ambientcg.com/api/v2/full_json?type=Material`)
   - License: CC0 1.0, keyless.
   - ~2,000+ materials; extracts ONLY `*_Color.{jpg,png}` albedo maps from compact ZIPs.
5. **`hf_open_hdri`** — Hugging Face `leodriesch/open-hdri-1k` (`https://datasets-server.huggingface.co/rows`)
   - License: CC0 1.0, keyless.
   - 3,490 curated 1K `.exr` HDRIs aggregated across 5 CC0 sources (Open HDRI, CGEES,
     Poly Haven, ambientCG, etc.) with SHA-256 verification and source deduplication.
6. **`openverse_cc0`** — Openverse CC0 Photos (`https://api.openverse.org/v1/images/?license=cc0`)
   - License: CC0 1.0, keyless (rate-limited anonymous access).
   - Real-world CC0 photography from Wikimedia Commons, Flickr, Smithsonian, NASA, etc.

Zero third-party dependencies (Python standard library only) so `glint.open_datasets`
remains compatible with the zero-torch spec check and runs identically on Kaggle and locally.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import zipfile

DEFAULT_USER_AGENT: str = (
    "GLINT-Posterior/0003 "
    "(https://github.com/imjunseong958-droid/glint; CC0 HDR posterior pretraining)"
)

OPEN_SOURCE_CATALOG: dict[str, dict[str, str]] = {
    "polyhaven_hdris": {
        "name": "Poly Haven HDRIs",
        "license": "CC0-1.0",
        "kind": "hdr",
        "endpoint": "https://api.polyhaven.com/assets?t=hdris",
        "homepage": "https://polyhaven.com/hdris",
        "attribution": "Powered by Poly Haven (https://polyhaven.com) — CC0 HDRIs",
    },
    "polyhaven_textures": {
        "name": "Poly Haven PBR Textures (Diffuse)",
        "license": "CC0-1.0",
        "kind": "sdr",
        "endpoint": "https://api.polyhaven.com/assets?t=textures",
        "homepage": "https://polyhaven.com/textures",
        "attribution": "Powered by Poly Haven (https://polyhaven.com) — CC0 PBR Textures",
    },
    "ambientcg_hdris": {
        "name": "ambientCG HDRIs",
        "license": "CC0-1.0",
        "kind": "hdr",
        "endpoint": "https://ambientcg.com/api/v2/full_json?type=HDRI&include=downloadData",
        "homepage": "https://ambientcg.com/list?type=HDRI",
        "attribution": "ambientCG (https://ambientcg.com) — CC0 HDRIs",
    },
    "ambientcg_materials": {
        "name": "ambientCG PBR Materials (Color)",
        "license": "CC0-1.0",
        "kind": "sdr",
        "endpoint": "https://ambientcg.com/api/v2/full_json?type=Material&include=downloadData",
        "homepage": "https://ambientcg.com/list?type=Material",
        "attribution": "ambientCG (https://ambientcg.com) — CC0 PBR Materials",
    },
    "hf_open_hdri": {
        "name": "Hugging Face open-hdri-1k (Open HDRI / CGEES)",
        "license": "CC0-1.0",
        "kind": "hdr",
        "endpoint": "https://datasets-server.huggingface.co/rows?dataset=leodriesch/open-hdri-1k",
        "homepage": "https://huggingface.co/datasets/leodriesch/open-hdri-1k",
        "attribution": (
            "leodriesch/open-hdri-1k on Hugging Face (CC0-1.0: Open HDRI, CGEES, "
            "Poly Haven, ambientCG)"
        ),
    },
    "openverse_cc0": {
        "name": "Openverse CC0 Photographs",
        "license": "CC0-1.0",
        "kind": "sdr",
        "endpoint": "https://api.openverse.org/v1/images/?license=cc0",
        "homepage": "https://openverse.org",
        "attribution": "Openverse (https://openverse.org) — CC0 Public Domain Photographs",
    },
}

DEFAULT_SOURCE_COUNTS: dict[str, int] = {
    "polyhaven_hdris": 48,
    "ambientcg_hdris": 16,
    "polyhaven_textures": 32,
    "ambientcg_materials": 24,
    "hf_open_hdri": 24,
    "openverse_cc0": 24,
}

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_AMBIENTCG_COLOR_RE = re.compile(r"(?:^|[_-])(?:color|albedo|diffuse)\.(jpe?g|png)$", re.IGNORECASE)
_AMBIENTCG_NON_COLOR_RE = re.compile(
    r"(?:normal|nor_gl|nor_dx|rough|disp|displacement|bump|height|metal|ao|ambientocclusion|"
    r"opacity|alpha|mask|preview|thumb|tonemapped)",
    re.IGNORECASE,
)
_POLYHAVEN_DIFFUSE_EXACT: frozenset[str] = frozenset(
    {"diffuse", "albedo", "basecolor", "base_color", "color", "diff", "col"}
)
_POLYHAVEN_NON_COLOR_TOKENS: tuple[str, ...] = (
    "nor",
    "normal",
    "rough",
    "disp",
    "bump",
    "height",
    "ao",
    "arm",
    "metal",
    "spec",
    "mask",
    "alpha",
    "opacity",
    "transl",
    "blend",
    "gltf",
    "fbx",
    "usd",
)
_HDR_EXTS: frozenset[str] = frozenset({".hdr", ".pic", ".exr", ".pfm"})
_SDR_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"})


@dataclass
class OpenFetchConfig:
    """Configuration for keyless CC0 open dataset fetching."""

    cache_dir: str | Path = "/tmp/glint_open_data"
    sources: tuple[str, ...] = ("polyhaven_hdris", "ambientcg_hdris", "polyhaven_textures")
    counts: dict[str, int] | None = None
    hdri_resolution: str = "2k"
    texture_resolution: str = "1k"
    hdri_format: str = "hdr"
    polyhaven_hdri_categories: tuple[str, ...] | None = None
    polyhaven_texture_categories: tuple[str, ...] | None = None
    hf_open_hdri_sources: tuple[str, ...] = ("Open HDRI", "CGEES")
    openverse_queries: tuple[str, ...] = (
        "sunlight architecture",
        "forest landscape",
        "interior room daylight",
        "weathered stone texture",
    )
    seed: int = 42
    max_workers: int = 8
    timeout_sec: float = 30.0
    max_file_mb: float = 64.0
    retries: int = 2
    user_agent: str = DEFAULT_USER_AGENT
    verbose: bool = True


def can_decode_exr() -> bool:
    """Return True if an OpenEXR-capable Python backend (`cv2` or `imageio`) is installed."""
    return (
        importlib.util.find_spec("cv2") is not None
        or importlib.util.find_spec("imageio") is not None
    )


def _sanitize_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(raw).strip()).strip("._-")
    return cleaned[:96] or "asset"


def _validate_https_url(url: str) -> str:
    parsed = urllib.parse.urlparse(str(url).strip())
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"Refusing non-HTTPS URL: {url!r}")
    return parsed.geturl()


def _valid_image_magic(ext: str, header: bytes) -> bool:
    """Validate file magic bytes so HTML error pages or truncated files are never cached."""
    if not header or len(header) < 4:
        return False
    e = ext.lower()
    if not e.startswith("."):
        e = "." + e
    if e in (".hdr", ".pic"):
        return header.startswith(b"#?RADIANCE") or header.startswith(b"#?RGBE")
    if e == ".exr":
        return header[:4] == b"\x76\x2f\x31\x01"
    if e in (".jpg", ".jpeg"):
        return header[:3] == b"\xff\xd8\xff"
    if e == ".png":
        return header[:8] == b"\x89PNG\r\n\x1a\n"
    if e == ".webp":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP"
    if e in (".tif", ".tiff"):
        return header[:4] in (b"II*\x00", b"MM\x00*")
    if e == ".pfm":
        return header[:2] in (b"PF", b"Pf")
    return False


def _is_valid_cached_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        if path.stat().st_size < 32:
            return False
        with path.open("rb") as f:
            head = f.read(16)
        return _valid_image_magic(path.suffix, head)
    except OSError:
        return False


def _resolution_ladder(preferred: str) -> tuple[str, ...]:
    pref = preferred.strip().lower()
    ordered = [pref, "2k", "1k", "4k", "8k"]
    out: list[str] = []
    for item in ordered:
        if item and item not in out:
            out.append(item)
    return tuple(out)


def _select_stratified(
    items: list[tuple[str, str, Any]],
    limit: int,
    seed: int,
) -> list[tuple[str, Any]]:
    """Deterministically round-robin select `(category, asset_id, payload)` for scene diversity."""
    if limit <= 0 or not items:
        return []
    buckets: dict[str, list[tuple[str, Any]]] = defaultdict(list)
    for cat, asset_id, payload in sorted(items, key=lambda x: (x[0], x[1])):
        buckets[cat or "misc"].append((asset_id, payload))

    rng = random.Random(int(seed))
    cat_keys = sorted(buckets.keys())
    rng.shuffle(cat_keys)
    for k in cat_keys:
        rng.shuffle(buckets[k])

    selected: list[tuple[str, Any]] = []
    while len(selected) < limit:
        progressed = False
        for k in cat_keys:
            if buckets[k]:
                selected.append(buckets[k].pop())
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
    return selected


class _HttpClient:
    """Minimal stdlib HTTPS client with retries, custom User-Agent, and size caps."""

    def __init__(
        self,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout_sec: float = 30.0,
        retries: int = 2,
        max_bytes: int = 64 * 1024 * 1024,
        opener: Callable[[urllib.request.Request, float], Any] | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.timeout_sec = float(timeout_sec)
        self.retries = max(0, int(retries))
        self.max_bytes = max(1024, int(max_bytes))
        self._opener = opener

    def _open(self, req: urllib.request.Request) -> Any:
        if self._opener is not None:
            return self._opener(req, self.timeout_sec)
        return urllib.request.urlopen(req, timeout=self.timeout_sec)

    def get_json(self, url: str) -> Any:
        safe_url = _validate_https_url(url)
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(
                safe_url,
                headers={
                    "User-Agent": self.user_agent,
                    "Accept": "application/json",
                },
            )
            try:
                with self._open(req) as resp:
                    raw = resp.read(16 * 1024 * 1024 + 1)
                    if len(raw) > 16 * 1024 * 1024:
                        raise ValueError(f"JSON response exceeded 16 MiB cap from {safe_url}")
                    return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as err:
                last_err = err
                if err.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as err:
                last_err = err
                if attempt < self.retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
        assert last_err is not None
        raise last_err

    def download_bytes(
        self,
        url: str,
        *,
        expected_md5: str | None = None,
        expected_sha256: str | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        safe_url = _validate_https_url(url)
        cap = int(max_bytes) if max_bytes is not None else self.max_bytes
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(
                safe_url,
                headers={"User-Agent": self.user_agent},
            )
            try:
                with self._open(req) as resp:
                    cl = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
                    if cl is not None:
                        try:
                            if int(cl) > cap:
                                raise ValueError(
                                    f"Remote file ({int(cl)} bytes) exceeds max_bytes={cap}"
                                )
                        except ValueError as ve:
                            if "exceeds max_bytes" in str(ve):
                                raise
                    buf = io.BytesIO()
                    total = 0
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > cap:
                            raise ValueError(f"Download exceeded max_bytes={cap} from {safe_url}")
                        buf.write(chunk)
                    data = buf.getvalue()
                if expected_md5:
                    got_md5 = hashlib.md5(data).hexdigest().lower()
                    if got_md5 != expected_md5.lower():
                        raise ValueError(f"MD5 mismatch for {safe_url}: {got_md5} != {expected_md5}")
                if expected_sha256:
                    got_sha = hashlib.sha256(data).hexdigest().lower()
                    if got_sha != expected_sha256.lower():
                        raise ValueError(
                            f"SHA-256 mismatch for {safe_url}: {got_sha} != {expected_sha256}"
                        )
                return data
            except urllib.error.HTTPError as err:
                last_err = err
                if err.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as err:
                last_err = err
                if "exceeds max_bytes" in str(err):
                    raise
                if attempt < self.retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
        assert last_err is not None
        raise last_err


def _atomic_write_image(dest: Path, data: bytes) -> Path:
    if not _valid_image_magic(dest.suffix, data[:16]):
        raise ValueError(f"Downloaded payload failed magic-byte check for {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.stem}_", suffix=".part", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest)
        return dest
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _polyhaven_category_of(meta: dict[str, Any]) -> str:
    cat = meta.get("category")
    if isinstance(cat, str) and cat.strip():
        return cat.split("/", 1)[0].strip().lower()
    cats = meta.get("categories")
    if isinstance(cats, list) and cats:
        for item in cats:
            if isinstance(item, str) and item.strip().lower() not in ("all", "high contrast", "low contrast"):
                return item.strip().lower()
        return str(cats[0]).strip().lower()
    return "misc"


def _pick_polyhaven_diffuse_key(files_data: dict[str, Any]) -> str | None:
    """Select ONLY the diffuse/albedo map key from a Poly Haven texture `/files/{id}` payload."""
    # Exact preferred keys first (case-insensitive).
    for key in files_data:
        low = key.lower().strip()
        if low in _POLYHAVEN_DIFFUSE_EXACT and isinstance(files_data[key], dict):
            return key
    # Fallback: key containing diffuse/albedo/diff while excluding non-color PBR maps.
    for key in sorted(files_data.keys()):
        low = key.lower().strip()
        if not isinstance(files_data[key], dict):
            continue
        if any(tok in low for tok in _POLYHAVEN_NON_COLOR_TOKENS):
            continue
        if "diff" in low or "albedo" in low or "color" in low or low.startswith("col"):
            return key
    return None


def _fetch_polyhaven_hdris(
    client: _HttpClient,
    cfg: OpenFetchConfig,
    count: int,
    dest_dir: Path,
) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    params: dict[str, str] = {"t": "hdris"}
    if cfg.polyhaven_hdri_categories:
        params["c"] = ",".join(cfg.polyhaven_hdri_categories)
    catalog_url = f"https://api.polyhaven.com/assets?{urllib.parse.urlencode(params)}"
    catalog = client.get_json(catalog_url)
    if not isinstance(catalog, dict):
        raise ValueError("Unexpected Poly Haven HDRI catalog response format")

    items = [
        (_polyhaven_category_of(meta if isinstance(meta, dict) else {}), str(aid), meta)
        for aid, meta in catalog.items()
    ]
    selected = _select_stratified(items, count, cfg.seed + 101)
    res_ladder = _resolution_ladder(cfg.hdri_resolution)
    exr_ok = can_decode_exr()
    fmt_ladder = (
        ("exr", "hdr") if (cfg.hdri_format.lower() == "exr" and exr_ok) else (("hdr", "exr") if exr_ok else ("hdr",))
    )

    def _one(asset_id: str) -> tuple[str, Path | None, int, str | None]:
        safe_id = _sanitize_id(asset_id)
        for r in res_ladder:
            for fm in fmt_ladder:
                cand = dest_dir / f"{safe_id}_{r}.{fm}"
                if _is_valid_cached_file(cand):
                    return ("cached", cand, cand.stat().st_size, None)
        try:
            files_data = client.get_json(f"https://api.polyhaven.com/files/{urllib.parse.quote(asset_id)}")
            hdri_node = files_data.get("hdri") if isinstance(files_data, dict) else None
            if not isinstance(hdri_node, dict):
                return ("failed", None, 0, f"{asset_id}: missing hdri entry")
            chosen: tuple[str, str, dict[str, Any]] | None = None
            for r in res_ladder:
                r_node = hdri_node.get(r)
                if not isinstance(r_node, dict):
                    continue
                for fm in fmt_ladder:
                    f_node = r_node.get(fm)
                    if isinstance(f_node, dict) and f_node.get("url"):
                        sz = int(f_node.get("size") or 0)
                        if sz > 0 and sz > client.max_bytes:
                            continue
                        chosen = (r, fm, f_node)
                        break
                if chosen is not None:
                    break
            if chosen is None:
                return ("failed", None, 0, f"{asset_id}: no matching resolution/format")
            r, fm, f_node = chosen
            dest = dest_dir / f"{safe_id}_{r}.{fm}"
            if _is_valid_cached_file(dest):
                return ("cached", dest, dest.stat().st_size, None)
            data = client.download_bytes(
                str(f_node["url"]),
                expected_md5=str(f_node.get("md5") or "") or None,
            )
            _atomic_write_image(dest, data)
            return ("downloaded", dest, len(data), None)
        except Exception as err:
            return ("failed", None, 0, f"{asset_id}: {err}")

    return _run_worker_pool([aid for aid, _ in selected], _one, cfg.max_workers, count, "polyhaven_hdris")


def _fetch_polyhaven_textures(
    client: _HttpClient,
    cfg: OpenFetchConfig,
    count: int,
    dest_dir: Path,
) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    params: dict[str, str] = {"t": "textures"}
    if cfg.polyhaven_texture_categories:
        params["c"] = ",".join(cfg.polyhaven_texture_categories)
    catalog_url = f"https://api.polyhaven.com/assets?{urllib.parse.urlencode(params)}"
    catalog = client.get_json(catalog_url)
    if not isinstance(catalog, dict):
        raise ValueError("Unexpected Poly Haven texture catalog response format")

    items = [
        (_polyhaven_category_of(meta if isinstance(meta, dict) else {}), str(aid), meta)
        for aid, meta in catalog.items()
    ]
    selected = _select_stratified(items, count, cfg.seed + 202)
    res_ladder = _resolution_ladder(cfg.texture_resolution)
    fmt_ladder = ("jpg", "png")

    def _one(asset_id: str) -> tuple[str, Path | None, int, str | None]:
        safe_id = _sanitize_id(asset_id)
        for r in res_ladder:
            for fm in fmt_ladder:
                cand = dest_dir / f"{safe_id}_{r}_diff.{fm}"
                if _is_valid_cached_file(cand):
                    return ("cached", cand, cand.stat().st_size, None)
        try:
            files_data = client.get_json(f"https://api.polyhaven.com/files/{urllib.parse.quote(asset_id)}")
            if not isinstance(files_data, dict):
                return ("failed", None, 0, f"{asset_id}: malformed files payload")
            diff_key = _pick_polyhaven_diffuse_key(files_data)
            if diff_key is None:
                return ("failed", None, 0, f"{asset_id}: no diffuse/albedo map found")
            diff_node = files_data[diff_key]
            chosen: tuple[str, str, dict[str, Any]] | None = None
            for r in res_ladder:
                r_node = diff_node.get(r)
                if not isinstance(r_node, dict):
                    continue
                for fm in fmt_ladder:
                    f_node = r_node.get(fm)
                    if isinstance(f_node, dict) and f_node.get("url"):
                        sz = int(f_node.get("size") or 0)
                        if sz > 0 and sz > client.max_bytes:
                            continue
                        chosen = (r, fm, f_node)
                        break
                if chosen is not None:
                    break
            if chosen is None:
                return ("failed", None, 0, f"{asset_id}: no jpg/png diffuse map at requested size")
            r, fm, f_node = chosen
            dest = dest_dir / f"{safe_id}_{r}_diff.{fm}"
            if _is_valid_cached_file(dest):
                return ("cached", dest, dest.stat().st_size, None)
            data = client.download_bytes(
                str(f_node["url"]),
                expected_md5=str(f_node.get("md5") or "") or None,
            )
            _atomic_write_image(dest, data)
            return ("downloaded", dest, len(data), None)
        except Exception as err:
            return ("failed", None, 0, f"{asset_id}: {err}")

    return _run_worker_pool(
        [aid for aid, _ in selected], _one, cfg.max_workers, count, "polyhaven_textures"
    )


def _extract_ambientcg_downloads(asset: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize download entries from either ambientCG API v2 (`full_json`) or v3 (`assets`)."""
    out: list[dict[str, Any]] = []
    # v2 shape: asset["downloadFolders"]["default"]["downloadFiletypeCategories"][ft]["downloads"]
    folders = asset.get("downloadFolders")
    if isinstance(folders, dict):
        for folder in folders.values():
            if not isinstance(folder, dict):
                continue
            cats = folder.get("downloadFiletypeCategories")
            if not isinstance(cats, dict):
                continue
            for ft, cat_obj in cats.items():
                if not isinstance(cat_obj, dict):
                    continue
                for dl in cat_obj.get("downloads") or []:
                    if not isinstance(dl, dict):
                        continue
                    url = dl.get("downloadLink") or dl.get("fullDownloadPath") or dl.get("url")
                    if url:
                        out.append(
                            {
                                "filetype": str(ft).lower(),
                                "attribute": str(dl.get("attribute") or ""),
                                "filename": str(dl.get("fileName") or ""),
                                "url": str(url),
                                "size": int(dl.get("size") or 0),
                            }
                        )
    # v3 shape: asset["downloads"] (list of dicts or dict of lists)
    v3_dls = asset.get("downloads")
    if isinstance(v3_dls, list):
        for dl in v3_dls:
            if not isinstance(dl, dict):
                continue
            url = dl.get("url") or dl.get("downloadLink") or dl.get("href")
            if url:
                fname = str(dl.get("fileName") or dl.get("filename") or "")
                ft = str(dl.get("filetype") or dl.get("fileType") or Path(fname).suffix.lstrip(".")).lower()
                out.append(
                    {
                        "filetype": ft,
                        "attribute": str(dl.get("attribute") or dl.get("resolution") or ""),
                        "filename": fname,
                        "url": str(url),
                        "size": int(dl.get("size") or 0),
                    }
                )
    elif isinstance(v3_dls, dict):
        for key, dl in v3_dls.items():
            if isinstance(dl, dict):
                url = dl.get("url") or dl.get("downloadLink")
                if url:
                    fname = str(dl.get("fileName") or dl.get("filename") or "")
                    ft = str(dl.get("filetype") or Path(fname).suffix.lstrip(".")).lower()
                    out.append(
                        {
                            "filetype": ft,
                            "attribute": str(dl.get("attribute") or key),
                            "filename": fname,
                            "url": str(url),
                            "size": int(dl.get("size") or 0),
                        }
                    )
    return out


def _ambientcg_query_assets(
    client: _HttpClient,
    *,
    v2_type: str,
    v3_type: str,
    target_pool: int,
) -> list[dict[str, Any]]:
    """Query ambientCG v2 `full_json` with automatic v3 `/api/v3/assets` fallback."""
    assets: list[dict[str, Any]] = []
    page_limit = min(250, max(50, target_pool))
    try:
        for page in range(2):
            offset = page * page_limit
            url = (
                "https://ambientcg.com/api/v2/full_json?"
                + urllib.parse.urlencode(
                    {
                        "type": v2_type,
                        "sort": "Popular",
                        "limit": str(page_limit),
                        "offset": str(offset),
                        "include": "downloadData,tagData",
                    }
                )
            )
            payload = client.get_json(url)
            found = payload.get("foundAssets") if isinstance(payload, dict) else None
            if not isinstance(found, list) or not found:
                break
            assets.extend(a for a in found if isinstance(a, dict))
            if len(assets) >= target_pool or len(found) < page_limit:
                break
    except Exception:
        assets = []

    if assets:
        return assets

    # Fallback to ambientCG v3 API
    url_v3 = (
        "https://ambientcg.com/api/v3/assets?"
        + urllib.parse.urlencode(
            {
                "type": v3_type,
                "sort": "popular",
                "limit": str(min(500, max(50, target_pool))),
                "offset": "0",
                "include": "downloads,tags",
            }
        )
    )
    payload_v3 = client.get_json(url_v3)
    if isinstance(payload_v3, dict):
        for key in ("foundAssets", "assets", "data", "items"):
            cand = payload_v3.get(key)
            if isinstance(cand, list):
                return [a for a in cand if isinstance(a, dict)]
    elif isinstance(payload_v3, list):
        return [a for a in payload_v3 if isinstance(a, dict)]
    return []


def _ambientcg_category_of(asset: dict[str, Any], asset_id: str) -> str:
    m = re.match(r"^([A-Za-z]+)", asset_id)
    if m:
        return m.group(1).lower()
    tags = asset.get("tags")
    if isinstance(tags, list) and tags:
        return str(tags[0]).strip().lower()
    return "misc"


def _is_safe_zip_member(filename: str) -> bool:
    norm = filename.replace("\\", "/")
    if not norm or norm.startswith("/") or norm.startswith("__MACOSX/") or "/__MACOSX/" in norm:
        return False
    parts = Path(norm).parts
    return ".." not in parts and ":" not in (parts[0] if parts else "")


def _extract_from_zip_bytes(
    zip_bytes: bytes,
    *,
    mode: str,
    prefer_hdr: bool,
    exr_ok: bool,
) -> tuple[str, bytes] | None:
    """Safely inspect a ZIP in memory and return `(ext, payload_bytes)` without touching paths."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir() and _is_safe_zip_member(i.filename)]
        if mode == "hdr":
            hdr_cands: list[zipfile.ZipInfo] = []
            exr_cands: list[zipfile.ZipInfo] = []
            for info in infos:
                low = info.filename.lower()
                if "tonemapped" in low or "preview" in low:
                    continue
                if low.endswith(".hdr"):
                    hdr_cands.append(info)
                elif low.endswith(".exr") and exr_ok:
                    exr_cands.append(info)
            ordered = (hdr_cands + exr_cands) if prefer_hdr else (exr_cands + hdr_cands)
            for info in ordered:
                if info.file_size > 128 * 1024 * 1024:
                    continue
                ext = Path(info.filename).suffix.lower()
                raw = zf.read(info)
                if _valid_image_magic(ext, raw[:16]):
                    return (ext.lstrip("."), raw)
            return None

        if mode == "material_color":
            color_cands: list[zipfile.ZipInfo] = []
            for info in infos:
                base = Path(info.filename).name
                if _AMBIENTCG_NON_COLOR_RE.search(base):
                    continue
                if _AMBIENTCG_COLOR_RE.search(base):
                    color_cands.append(info)
            for info in color_cands:
                if info.file_size > 64 * 1024 * 1024:
                    continue
                ext = Path(info.filename).suffix.lower()
                raw = zf.read(info)
                if _valid_image_magic(ext, raw[:16]):
                    return (ext.lstrip("."), raw)
            return None
    return None


def _pick_ambientcg_hdri_download(
    downloads: list[dict[str, Any]],
    res_ladder: tuple[str, ...],
    *,
    prefer_hdr: bool,
    exr_ok: bool,
    max_bytes: int | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Choose best direct `.hdr`/`.exr` or HDR `.zip` entry from ambientCG downloads."""
    fmt_order = ("hdr", "exr") if prefer_hdr else ("exr", "hdr")
    if not exr_ok:
        fmt_order = ("hdr",)

    def _size_ok(dl: dict[str, Any]) -> bool:
        if max_bytes is None:
            return True
        sz = int(dl.get("size") or 0)
        return sz <= 0 or sz <= max_bytes

    for res in res_ladder:
        res_u = res.upper()
        # 1. Direct .hdr / .exr files (fastest, no unzip)
        for fmt in fmt_order:
            for dl in downloads:
                if not _size_ok(dl):
                    continue
                attr_u = dl["attribute"].upper()
                fname_l = dl["filename"].lower()
                ft = dl["filetype"]
                if "TONEMAPPED" in attr_u or "TONEMAPPED" in fname_l.upper():
                    continue
                if (ft == fmt or fname_l.endswith(f".{fmt}")) and (res_u in attr_u or f"_{res_u}" in fname_l.upper()):
                    return (res, dl)
        # 2. Repackaged ZIP archives containing .hdr / .exr
        for fmt in fmt_order:
            for dl in downloads:
                if not _size_ok(dl):
                    continue
                attr_u = dl["attribute"].upper()
                fname_l = dl["filename"].lower()
                ft = dl["filetype"]
                if "TONEMAPPED" in attr_u or "JPG" in attr_u or "PNG" in attr_u:
                    continue
                if (ft == "zip" or fname_l.endswith(".zip")) and res_u in attr_u and (
                    fmt.upper() in attr_u or fmt.upper() in fname_l.upper() or "HDR" in attr_u or "EXR" in attr_u
                ):
                    return (res, dl)
        # 3. Any non-tonemapped ZIP matching the resolution tier
        for dl in downloads:
            if not _size_ok(dl):
                continue
            attr_u = dl["attribute"].upper()
            fname_l = dl["filename"].lower()
            ft = dl["filetype"]
            if "TONEMAPPED" in attr_u or "JPG" in attr_u or "PNG" in attr_u:
                continue
            if (ft == "zip" or fname_l.endswith(".zip")) and res_u in attr_u:
                return (res, dl)
    return None


def _fetch_ambientcg_hdris(
    client: _HttpClient,
    cfg: OpenFetchConfig,
    count: int,
    dest_dir: Path,
) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    exr_ok = can_decode_exr()
    prefer_hdr = cfg.hdri_format.lower() != "exr" or not exr_ok
    assets = _ambientcg_query_assets(
        client, v2_type="HDRI", v3_type="hdri", target_pool=max(120, count * 4)
    )
    items: list[tuple[str, str, Any]] = []
    for asset in assets:
        aid = str(asset.get("assetId") or asset.get("id") or "").strip()
        if not aid:
            continue
        items.append((_ambientcg_category_of(asset, aid), aid, asset))
    selected = _select_stratified(items, count, cfg.seed + 303)
    res_ladder = _resolution_ladder(cfg.hdri_resolution)

    def _one(pair: tuple[str, Any]) -> tuple[str, Path | None, int, str | None]:
        asset_id, asset = pair
        safe_id = _sanitize_id(asset_id)
        for r in res_ladder:
            for ext in ("hdr", "exr") if exr_ok else ("hdr",):
                cand = dest_dir / f"{safe_id}_{r}.{ext}"
                if _is_valid_cached_file(cand):
                    return ("cached", cand, cand.stat().st_size, None)
        try:
            dls = _extract_ambientcg_downloads(asset)
            picked = _pick_ambientcg_hdri_download(
                dls,
                res_ladder,
                prefer_hdr=prefer_hdr,
                exr_ok=exr_ok,
                max_bytes=client.max_bytes,
            )
            if picked is None:
                return ("failed", None, 0, f"{asset_id}: no decodable HDR/EXR download")
            res, dl = picked
            raw = client.download_bytes(dl["url"])
            ft = dl["filetype"]
            fname_l = dl["filename"].lower()
            if ft == "zip" or fname_l.endswith(".zip") or raw[:2] == b"PK":
                extracted = _extract_from_zip_bytes(
                    raw, mode="hdr", prefer_hdr=prefer_hdr, exr_ok=exr_ok
                )
                if extracted is None:
                    return ("failed", None, 0, f"{asset_id}: ZIP had no decodable .hdr/.exr")
                ext, img_bytes = extracted
            else:
                ext = "exr" if (ft == "exr" or fname_l.endswith(".exr") or raw[:4] == b"\x76\x2f\x31\x01") else "hdr"
                if ext == "exr" and not exr_ok:
                    return ("failed", None, 0, f"{asset_id}: .exr decoder unavailable")
                img_bytes = raw
            dest = dest_dir / f"{safe_id}_{res}.{ext}"
            _atomic_write_image(dest, img_bytes)
            return ("downloaded", dest, len(img_bytes), None)
        except Exception as err:
            return ("failed", None, 0, f"{asset_id}: {err}")

    return _run_worker_pool(selected, _one, cfg.max_workers, count, "ambientcg_hdris")


def _fetch_ambientcg_materials(
    client: _HttpClient,
    cfg: OpenFetchConfig,
    count: int,
    dest_dir: Path,
) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    assets = _ambientcg_query_assets(
        client, v2_type="Material", v3_type="material", target_pool=max(120, count * 4)
    )
    items: list[tuple[str, str, Any]] = []
    for asset in assets:
        aid = str(asset.get("assetId") or asset.get("id") or "").strip()
        if not aid:
            continue
        items.append((_ambientcg_category_of(asset, aid), aid, asset))
    selected = _select_stratified(items, count, cfg.seed + 404)
    res_ladder = _resolution_ladder(cfg.texture_resolution)

    def _one(pair: tuple[str, Any]) -> tuple[str, Path | None, int, str | None]:
        asset_id, asset = pair
        safe_id = _sanitize_id(asset_id)
        for r in res_ladder:
            for ext in ("jpg", "png"):
                cand = dest_dir / f"{safe_id}_{r}_color.{ext}"
                if _is_valid_cached_file(cand):
                    return ("cached", cand, cand.stat().st_size, None)
        try:
            dls = _extract_ambientcg_downloads(asset)
            chosen: tuple[str, dict[str, Any]] | None = None
            for res in res_ladder:
                for pref_attr in (f"{res.upper()}-JPG", f"{res.upper()}-PNG"):
                    for dl in dls:
                        sz = int(dl.get("size") or 0)
                        if sz > 0 and sz > client.max_bytes:
                            continue
                        if dl["attribute"].upper() == pref_attr:
                            chosen = (res, dl)
                            break
                    if chosen is not None:
                        break
                if chosen is not None:
                    break
            if chosen is None:
                return ("failed", None, 0, f"{asset_id}: no 1K/2K JPG/PNG archive found")
            res, dl = chosen
            raw_zip = client.download_bytes(dl["url"])
            extracted = _extract_from_zip_bytes(
                raw_zip, mode="material_color", prefer_hdr=False, exr_ok=False
            )
            if extracted is None:
                return ("failed", None, 0, f"{asset_id}: ZIP had no Color albedo image")
            ext, img_bytes = extracted
            dest = dest_dir / f"{safe_id}_{res}_color.{ext}"
            _atomic_write_image(dest, img_bytes)
            return ("downloaded", dest, len(img_bytes), None)
        except Exception as err:
            return ("failed", None, 0, f"{asset_id}: {err}")

    return _run_worker_pool(selected, _one, cfg.max_workers, count, "ambientcg_materials")


def _fetch_hf_open_hdri(
    client: _HttpClient,
    cfg: OpenFetchConfig,
    count: int,
    dest_dir: Path,
) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not can_decode_exr():
        return {
            "source": "hf_open_hdri",
            "license": "CC0-1.0",
            "kind": "hdr",
            "requested": count,
            "downloaded": 0,
            "cached": 0,
            "failed": 0,
            "bytes": 0,
            "files": [],
            "error": "Skipped hf_open_hdri (.exr): install opencv-python-headless or imageio",
        }

    src_list = [s.strip() for s in cfg.hf_open_hdri_sources if s.strip()]
    allowed_sources = {s.lower() for s in src_list}
    rows: list[dict[str, Any]] = []
    seen_row_ids: set[str] = set()

    def _ingest_rows(page_rows: Any) -> int:
        added = 0
        if not isinstance(page_rows, list):
            return 0
        for wrap in page_rows:
            row = wrap.get("row") if isinstance(wrap, dict) else None
            if not isinstance(row, dict):
                continue
            lic = str(row.get("license") or "").lower()
            if "cc0" not in lic:
                continue
            src = str(row.get("source") or "").strip().lower()
            if allowed_sources and src not in allowed_sources:
                continue
            fp = str(row.get("file_path") or "").strip()
            if not fp.lower().endswith(".exr"):
                continue
            rid = str(row.get("id") or fp)
            if rid in seen_row_ids:
                continue
            seen_row_ids.add(rid)
            rows.append(row)
            added += 1
        return added

    # Prefer zero-auth HF Dataset Viewer /filter when filtering specific sources (e.g. Open HDRI, CGEES).
    if src_list:
        where_expr = " OR ".join(
            f"\"source\"='{s.replace(chr(39), chr(39) * 2)}'" for s in src_list
        )
        try:
            for page in range(3):
                url = (
                    "https://datasets-server.huggingface.co/filter?"
                    + urllib.parse.urlencode(
                        {
                            "dataset": "leodriesch/open-hdri-1k",
                            "config": "default",
                            "split": "train",
                            "where": where_expr,
                            "offset": str(page * 100),
                            "length": "100",
                        }
                    )
                )
                payload = client.get_json(url)
                page_rows = payload.get("rows") if isinstance(payload, dict) else None
                if not isinstance(page_rows, list) or not page_rows:
                    break
                _ingest_rows(page_rows)
                if len(rows) >= max(count * 3, 60) or len(page_rows) < 100:
                    break
        except Exception:
            pass

    # Fallback (or unfiltered mode): scan /rows directly.
    if not rows:
        for page in range(5):
            url = (
                "https://datasets-server.huggingface.co/rows?"
                + urllib.parse.urlencode(
                    {
                        "dataset": "leodriesch/open-hdri-1k",
                        "config": "default",
                        "split": "train",
                        "offset": str(page * 100),
                        "length": "100",
                    }
                )
            )
            payload = client.get_json(url)
            page_rows = payload.get("rows") if isinstance(payload, dict) else None
            if not isinstance(page_rows, list) or not page_rows:
                break
            _ingest_rows(page_rows)
            if len(rows) >= max(count * 3, 60):
                break

    items = [
        (
            str(r.get("category") or r.get("source") or "misc").lower(),
            str(r.get("id") or Path(str(r["file_path"])).stem),
            r,
        )
        for r in rows
    ]
    selected = _select_stratified(items, count, cfg.seed + 505)

    def _one(pair: tuple[str, Any]) -> tuple[str, Path | None, int, str | None]:
        asset_id, row = pair
        safe_id = _sanitize_id(asset_id)
        dest = dest_dir / f"{safe_id}_1k.exr"
        if _is_valid_cached_file(dest):
            return ("cached", dest, dest.stat().st_size, None)
        try:
            fp = str(row["file_path"]).lstrip("/")
            if ".." in Path(fp).parts:
                return ("failed", None, 0, f"{asset_id}: unsafe file_path")
            url = (
                "https://huggingface.co/datasets/leodriesch/open-hdri-1k/resolve/main/"
                + urllib.parse.quote(fp, safe="/")
            )
            sha = str(row.get("sha256") or "").strip() or None
            data = client.download_bytes(url, expected_sha256=sha)
            _atomic_write_image(dest, data)
            return ("downloaded", dest, len(data), None)
        except Exception as err:
            return ("failed", None, 0, f"{asset_id}: {err}")

    return _run_worker_pool(selected, _one, cfg.max_workers, count, "hf_open_hdri")


def _fetch_openverse_cc0(
    client: _HttpClient,
    cfg: OpenFetchConfig,
    count: int,
    dest_dir: Path,
) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    queries = cfg.openverse_queries or ("architecture daylight", "nature landscape")
    per_query = max(5, min(20, (count + len(queries) - 1) // len(queries) + 4))
    seen_ids: set[str] = set()
    items: list[tuple[str, str, Any]] = []
    for q in queries:
        url = (
            "https://api.openverse.org/v1/images/?"
            + urllib.parse.urlencode(
                {
                    "q": q,
                    "license": "cc0",
                    "page_size": str(per_query),
                }
            )
        )
        try:
            payload = client.get_json(url)
        except Exception:
            continue
        for item in (payload.get("results") or []) if isinstance(payload, dict) else []:
            if not isinstance(item, dict):
                continue
            if str(item.get("license") or "").lower() != "cc0":
                continue
            img_url = str(item.get("url") or "").strip()
            if not img_url.lower().startswith("https://"):
                continue
            oid = str(item.get("id") or hashlib.sha256(img_url.encode("utf-8")).hexdigest()[:16])
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
            items.append((q, oid, item))

    selected = _select_stratified(items, count, cfg.seed + 606)

    def _one(pair: tuple[str, Any]) -> tuple[str, Path | None, int, str | None]:
        oid, item = pair
        safe_id = _sanitize_id(oid)
        for ext in ("jpg", "png", "webp"):
            cand = dest_dir / f"{safe_id}.{ext}"
            if _is_valid_cached_file(cand):
                return ("cached", cand, cand.stat().st_size, None)
        try:
            img_url = str(item["url"])
            data = client.download_bytes(img_url)
            head = data[:16]
            if _valid_image_magic(".jpg", head):
                ext = "jpg"
            elif _valid_image_magic(".png", head):
                ext = "png"
            elif _valid_image_magic(".webp", head):
                ext = "webp"
            else:
                return ("failed", None, 0, f"{oid}: unsupported image format")
            dest = dest_dir / f"{safe_id}.{ext}"
            _atomic_write_image(dest, data)
            return ("downloaded", dest, len(data), None)
        except Exception as err:
            return ("failed", None, 0, f"{oid}: {err}")

    return _run_worker_pool(selected, _one, min(4, cfg.max_workers), count, "openverse_cc0")


def _run_worker_pool(
    tasks: list[Any],
    fn: Callable[[Any], tuple[str, Path | None, int, str | None]],
    max_workers: int,
    requested: int,
    source_name: str,
) -> dict[str, Any]:
    meta = OPEN_SOURCE_CATALOG[source_name]
    downloaded = 0
    cached = 0
    failed = 0
    total_bytes = 0
    files: list[str] = []
    errors: list[str] = []

    if tasks:
        workers = max(1, min(int(max_workers), len(tasks)))
        if workers == 1:
            results = [fn(t) for t in tasks]
        else:
            results = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(fn, t) for t in tasks]
                for fut in as_completed(futs):
                    results.append(fut.result())
        for status, path, nbytes, err in results:
            if status == "downloaded" and path is not None:
                downloaded += 1
                total_bytes += nbytes
                files.append(str(path))
            elif status == "cached" and path is not None:
                cached += 1
                total_bytes += nbytes
                files.append(str(path))
            else:
                failed += 1
                if err and len(errors) < 5:
                    errors.append(err)

    files.sort()
    return {
        "source": source_name,
        "license": meta["license"],
        "kind": meta["kind"],
        "requested": int(requested),
        "downloaded": downloaded,
        "cached": cached,
        "failed": failed,
        "bytes": total_bytes,
        "files": files,
        "error": "; ".join(errors) if (errors and not files) else None,
        "sample_errors": errors,
    }


def fetch_open_training_data(
    config: OpenFetchConfig | None = None,
    *,
    opener: Callable[[urllib.request.Request, float], Any] | None = None,
) -> dict[str, Any]:
    """Fetch CC0 HDRIs and/or PBR textures directly via keyless public APIs into `cache_dir`.

    Never raises if an individual remote API is unreachable; instead isolates errors per source
    so remaining sources still populate `cache_dir` cleanly (and training can fall back to the
    built-in procedural HDR generator if completely offline).
    """
    cfg = config or OpenFetchConfig()
    cache_dir = Path(cfg.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    client = _HttpClient(
        user_agent=cfg.user_agent,
        timeout_sec=cfg.timeout_sec,
        retries=cfg.retries,
        max_bytes=int(max(1.0, float(cfg.max_file_mb)) * 1024 * 1024),
        opener=opener,
    )

    dispatch = {
        "polyhaven_hdris": _fetch_polyhaven_hdris,
        "polyhaven_textures": _fetch_polyhaven_textures,
        "ambientcg_hdris": _fetch_ambientcg_hdris,
        "ambientcg_materials": _fetch_ambientcg_materials,
        "hf_open_hdri": _fetch_hf_open_hdri,
        "openverse_cc0": _fetch_openverse_cc0,
    }

    counts_override = cfg.counts or {}
    source_reports: dict[str, dict[str, Any]] = {}
    hdr_files: list[str] = []
    sdr_files: list[str] = []
    attributions: list[str] = []

    for src in cfg.sources:
        if src not in dispatch:
            raise ValueError(
                f"Unknown open dataset source {src!r}. Supported: {sorted(dispatch.keys())}"
            )
        n = int(counts_override.get(src, DEFAULT_SOURCE_COUNTS[src]))
        if n <= 0:
            continue
        sub_dir = cache_dir / src
        if cfg.verbose:
            print(
                f"[GLINT open-data] Fetching up to {n} assets from {OPEN_SOURCE_CATALOG[src]['name']} "
                f"({OPEN_SOURCE_CATALOG[src]['license']})...",
                flush=True,
            )
        try:
            rep = dispatch[src](client, cfg, n, sub_dir)
        except Exception as err:
            meta = OPEN_SOURCE_CATALOG[src]
            rep = {
                "source": src,
                "license": meta["license"],
                "kind": meta["kind"],
                "requested": n,
                "downloaded": 0,
                "cached": 0,
                "failed": n,
                "bytes": 0,
                "files": [],
                "error": str(err),
                "sample_errors": [str(err)],
            }
            if cfg.verbose:
                print(f"[GLINT open-data] WARNING: {src} failed ({err}); continuing...", flush=True)

        source_reports[src] = rep
        for fpath in rep["files"]:
            ext = Path(fpath).suffix.lower()
            if ext in _HDR_EXTS:
                hdr_files.append(fpath)
            elif ext in _SDR_EXTS:
                sdr_files.append(fpath)
        if rep["files"]:
            attributions.append(OPEN_SOURCE_CATALOG[src]["attribution"])
        if cfg.verbose:
            mb = rep["bytes"] / (1024.0 * 1024.0)
            print(
                f"[GLINT open-data]   {src:20s}: {len(rep['files']):3d}/{n} ready "
                f"(new={rep['downloaded']}, cached={rep['cached']}, failed={rep['failed']}, {mb:.1f} MB)",
                flush=True,
            )

    hdr_files = sorted(set(hdr_files))
    sdr_files = sorted(set(sdr_files))
    total_bytes = sum(r["bytes"] for r in source_reports.values())
    wall_sec = time.perf_counter() - t0

    summary = {
        "cache_dir": str(cache_dir),
        "sources": source_reports,
        "hdr_files": hdr_files,
        "sdr_files": sdr_files,
        "total_files": len(hdr_files) + len(sdr_files),
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "wall_sec": round(wall_sec, 2),
        "attributions": sorted(set(attributions)),
    }

    manifest_path = cache_dir / "attribution.json"
    try:
        manifest_path.write_text(
            json.dumps(
                {
                    "attributions": summary["attributions"],
                    "sources": {
                        k: {
                            "license": v["license"],
                            "kind": v["kind"],
                            "count": len(v["files"]),
                            "endpoint": OPEN_SOURCE_CATALOG[k]["endpoint"],
                        }
                        for k, v in source_reports.items()
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass

    return summary
