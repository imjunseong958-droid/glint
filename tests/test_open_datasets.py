"""Offline unit tests for keyless CC0 public API fetchers (`glint.open_datasets`) & Kaggle notebook."""

from __future__ import annotations

import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import pytest

from glint import open_datasets as od
from glint.open_datasets import (
    DEFAULT_USER_AGENT,
    OPEN_SOURCE_CATALOG,
    OpenFetchConfig,
    fetch_open_training_data,
)


class _FakeResponse:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(body)
        self.headers = headers or {"Content-Length": str(len(body))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self._buf.close()


def _make_minimal_hdr_bytes(w: int = 4, h: int = 2) -> bytes:
    header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=1.0\n\n"
    res = f"-Y {h} +X {w}\n".encode("ascii")
    # Uncompressed RGBE pixels (w < 8 triggers uncompressed path cleanly).
    pixels = bytes([180, 140, 100, 129]) * (w * h)
    return header + res + pixels


def _make_minimal_exr_bytes() -> bytes:
    return b"\x76\x2f\x31\x01" + b"\x02\x00\x00\x00" + b"\x00" * 64


def _make_minimal_jpg_bytes() -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + b"\x00" * 32 + b"\xff\xd9"


def _make_minimal_png_bytes() -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_open_datasets_is_zero_torch() -> None:
    """Importing glint.open_datasets must not pull in torch."""
    assert "polyhaven_hdris" in OPEN_SOURCE_CATALOG
    assert "ambientcg_hdris" in OPEN_SOURCE_CATALOG
    assert "polyhaven_textures" in OPEN_SOURCE_CATALOG
    assert "hf_open_hdri" in OPEN_SOURCE_CATALOG
    assert "openverse_cc0" in OPEN_SOURCE_CATALOG
    # Note: if torch was already imported by earlier pytest modules, we test fresh import in a subprocess.
    import subprocess

    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import glint.open_datasets; assert 'torch' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0


def test_polyhaven_hdris_and_textures_fetch_verify_cache(tmp_path: Path) -> None:
    hdr_a = _make_minimal_hdr_bytes()
    hdr_b = _make_minimal_hdr_bytes(w=6, h=2)
    jpg_diff = _make_minimal_jpg_bytes()
    normal_png = _make_minimal_png_bytes()

    seen_user_agents: list[str] = []
    file_hits: dict[str, int] = {}

    routes: dict[str, bytes] = {
        "https://api.polyhaven.com/assets?t=hdris": json.dumps(
            {
                "sunset_city": {"category": "Urban/Rooftops", "evs_cap": 14},
                "studio_soft": {"category": "Studio/Softbox", "evs_cap": 10},
                "forest_noon": {"categories": ["outdoor", "nature"], "evs_cap": 18},
            }
        ).encode("utf-8"),
        "https://api.polyhaven.com/assets?t=textures": json.dumps(
            {
                "brick_wall_01": {"category": "Brick/Old"},
                "oak_wood_02": {"category": "Wood/Planks"},
            }
        ).encode("utf-8"),
        "https://api.polyhaven.com/files/sunset_city": json.dumps(
            {
                "hdri": {
                    # Make 2k intentionally oversized so size-cap fallback picks 1k cleanly!
                    "2k": {"hdr": {"url": "https://dl.polyhaven.org/sunset_2k.hdr", "size": 999_000_000, "md5": "deadbeef"}},
                    "1k": {"hdr": {"url": "https://dl.polyhaven.org/sunset_1k.hdr", "size": len(hdr_a), "md5": hashlib.md5(hdr_a).hexdigest()}},
                }
            }
        ).encode("utf-8"),
        "https://api.polyhaven.com/files/studio_soft": json.dumps(
            {
                "hdri": {
                    "2k": {"hdr": {"url": "https://dl.polyhaven.org/studio_2k.hdr", "size": len(hdr_b), "md5": hashlib.md5(hdr_b).hexdigest()}},
                }
            }
        ).encode("utf-8"),
        "https://api.polyhaven.com/files/forest_noon": json.dumps(
            {
                "hdri": {
                    "2k": {"hdr": {"url": "https://dl.polyhaven.org/forest_2k.hdr", "size": len(hdr_a), "md5": hashlib.md5(hdr_a).hexdigest()}},
                }
            }
        ).encode("utf-8"),
        "https://api.polyhaven.com/files/brick_wall_01": json.dumps(
            {
                "nor_gl": {"1k": {"png": {"url": "https://dl.polyhaven.org/brick_nor.png", "size": len(normal_png)}}},
                "Rough": {"1k": {"jpg": {"url": "https://dl.polyhaven.org/brick_rough.jpg", "size": len(jpg_diff)}}},
                "Diffuse": {"1k": {"jpg": {"url": "https://dl.polyhaven.org/brick_diff.jpg", "size": len(jpg_diff), "md5": hashlib.md5(jpg_diff).hexdigest()}}},
            }
        ).encode("utf-8"),
        "https://api.polyhaven.com/files/oak_wood_02": json.dumps(
            {
                "albedo": {"1k": {"jpg": {"url": "https://dl.polyhaven.org/oak_albedo.jpg", "size": len(jpg_diff), "md5": hashlib.md5(jpg_diff).hexdigest()}}},
            }
        ).encode("utf-8"),
        "https://dl.polyhaven.org/sunset_1k.hdr": hdr_a,
        "https://dl.polyhaven.org/studio_2k.hdr": hdr_b,
        "https://dl.polyhaven.org/forest_2k.hdr": hdr_a,
        "https://dl.polyhaven.org/brick_diff.jpg": jpg_diff,
        "https://dl.polyhaven.org/oak_albedo.jpg": jpg_diff,
    }

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        ua = req.get_header("User-agent") or ""
        seen_user_agents.append(ua)
        url = req.full_url
        file_hits[url] = file_hits.get(url, 0) + 1
        if url not in routes:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return _FakeResponse(routes[url])

    cfg = OpenFetchConfig(
        cache_dir=tmp_path / "cache",
        sources=("polyhaven_hdris", "polyhaven_textures"),
        counts={"polyhaven_hdris": 3, "polyhaven_textures": 2},
        hdri_resolution="2k",
        texture_resolution="1k",
        hdri_format="hdr",
        max_file_mb=10.0,
        max_workers=2,
        verbose=False,
    )
    summary = fetch_open_training_data(cfg, opener=fake_opener)

    assert len(summary["hdr_files"]) == 3
    assert len(summary["sdr_files"]) == 2
    assert summary["total_files"] == 5
    # Verify unique custom User-Agent required by Poly Haven API ToS
    assert seen_user_agents and all(ua == DEFAULT_USER_AGENT for ua in seen_user_agents)
    # Verify non-color PBR maps (normal/roughness) were NEVER downloaded
    assert "https://dl.polyhaven.org/brick_nor.png" not in file_hits
    assert "https://dl.polyhaven.org/brick_rough.jpg" not in file_hits
    # Verify size-cap fallback selected 1k for sunset_city instead of failing on 999 MB 2k
    assert any(Path(p).name == "sunset_city_1k.hdr" for p in summary["hdr_files"])
    # Verify attribution manifest exists
    manifest = json.loads((tmp_path / "cache" / "attribution.json").read_text(encoding="utf-8"))
    assert any("Poly Haven" in line for line in manifest["attributions"])

    # Second run must hit disk cache with zero re-downloads of binary payloads!
    hits_before = dict(file_hits)
    summary2 = fetch_open_training_data(cfg, opener=fake_opener)
    assert summary2["sources"]["polyhaven_hdris"]["cached"] == 3
    assert summary2["sources"]["polyhaven_hdris"]["downloaded"] == 0
    assert summary2["sources"]["polyhaven_textures"]["cached"] == 2
    assert file_hits.get("https://dl.polyhaven.org/sunset_1k.hdr") == hits_before["https://dl.polyhaven.org/sunset_1k.hdr"]


def test_ambientcg_hdris_zip_and_materials_color_only_safe_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(od, "can_decode_exr", lambda: True)

    exr_bytes = _make_minimal_exr_bytes()
    hdr_bytes = _make_minimal_hdr_bytes()
    color_jpg = _make_minimal_jpg_bytes()
    normal_jpg = _make_minimal_jpg_bytes()

    # ZIP includes traversal attempt + tonemapped JPG + .blend + real EXR; only EXR must be extracted safely!
    hdri_zip = _make_zip_bytes(
        {
            "../../evil.hdr": hdr_bytes,  # traversal name must never escape cache_dir!
            "DayEnvironmentHDRI041_2K_TONEMAPPED.jpg": color_jpg,
            "DayEnvironmentHDRI041.blend": b"BLENDER",
            "DayEnvironmentHDRI041_2K_HDR.exr": exr_bytes,
        }
    )
    mat_zip = _make_zip_bytes(
        {
            "Clay005_1K-JPG_NormalGL.jpg": normal_jpg,
            "Clay005_1K-JPG_Roughness.jpg": normal_jpg,
            "Clay005_1K-JPG_Color.jpg": color_jpg,
            "Clay005.png": _make_minimal_png_bytes(),  # preview image — must be skipped!
        }
    )

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        url = req.full_url
        if "ambientcg.com/api/v2/full_json" in url and "type=HDRI" in url:
            payload = {
                "foundAssets": [
                    {
                        "assetId": "DayEnvironmentHDRI041",
                        "tags": ["day", "sky"],
                        "downloadFolders": {
                            "default": {
                                "downloadFiletypeCategories": {
                                    "zip": {
                                        "downloads": [
                                            {
                                                "attribute": "2K-EXR",
                                                "fileName": "DayEnvironmentHDRI041_2K-EXR.zip",
                                                "downloadLink": "https://ambientcg.com/get?file=DayEnvironmentHDRI041_2K-EXR.zip",
                                                "size": len(hdri_zip),
                                            }
                                        ]
                                    }
                                }
                            }
                        },
                    },
                    {
                        "assetId": "EveningSky002",
                        "tags": ["evening"],
                        "downloadFolders": {
                            "default": {
                                "downloadFiletypeCategories": {
                                    "hdr": {
                                        "downloads": [
                                            {
                                                "attribute": "2K-HDR",
                                                "fileName": "EveningSky002_2K-HDR.hdr",
                                                "downloadLink": "https://ambientcg.com/get?file=EveningSky002_2K-HDR.hdr",
                                                "size": len(hdr_bytes),
                                            }
                                        ]
                                    }
                                }
                            }
                        },
                    },
                ]
            }
            return _FakeResponse(json.dumps(payload).encode("utf-8"))
        if "ambientcg.com/api/v2/full_json" in url and "type=Material" in url:
            payload = {
                "foundAssets": [
                    {
                        "assetId": "Clay005",
                        "tags": ["clay"],
                        "downloadFolders": {
                            "default": {
                                "downloadFiletypeCategories": {
                                    "zip": {
                                        "downloads": [
                                            {
                                                "attribute": "1K-JPG",
                                                "fileName": "Clay005_1K-JPG.zip",
                                                "downloadLink": "https://ambientcg.com/get?file=Clay005_1K-JPG.zip",
                                                "size": len(mat_zip),
                                            }
                                        ]
                                    }
                                }
                            }
                        },
                    }
                ]
            }
            return _FakeResponse(json.dumps(payload).encode("utf-8"))
        if url.endswith("DayEnvironmentHDRI041_2K-EXR.zip"):
            return _FakeResponse(hdri_zip)
        if url.endswith("EveningSky002_2K-HDR.hdr"):
            return _FakeResponse(hdr_bytes)
        if url.endswith("Clay005_1K-JPG.zip"):
            return _FakeResponse(mat_zip)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    summary = fetch_open_training_data(
        OpenFetchConfig(
            cache_dir=tmp_path / "acg",
            sources=("ambientcg_hdris", "ambientcg_materials"),
            counts={"ambientcg_hdris": 2, "ambientcg_materials": 1},
            hdri_resolution="2k",
            texture_resolution="1k",
            hdri_format="hdr",
            max_workers=2,
            verbose=False,
        ),
        opener=fake_opener,
    )

    assert len(summary["hdr_files"]) == 2
    assert len(summary["sdr_files"]) == 1
    # Verify NO zip files left behind and NO path traversal outside cache_dir!
    all_written = list((tmp_path / "acg").rglob("*"))
    assert not any(p.suffix == ".zip" for p in all_written)
    assert not (tmp_path / "evil.hdr").exists()
    for p in summary["hdr_files"] + summary["sdr_files"]:
        assert (tmp_path / "acg").resolve() in Path(p).resolve().parents
    # Verify traversal entry `../../evil.hdr` was ignored and legitimate EXR was extracted!
    assert any(Path(p).name == "DayEnvironmentHDRI041_2k.exr" for p in summary["hdr_files"])
    assert any(Path(p).name == "EveningSky002_2k.hdr" for p in summary["hdr_files"])
    # Verify material extracted ONLY the Color map
    assert Path(summary["sdr_files"][0]).name == "Clay005_1k_color.jpg"


def test_hf_open_hdri_filter_sha256_and_openverse_cc0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(od, "can_decode_exr", lambda: True)

    exr_bytes = _make_minimal_exr_bytes()
    exr_sha = hashlib.sha256(exr_bytes).hexdigest()
    photo_jpg = _make_minimal_jpg_bytes()

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        url = req.full_url
        if "datasets-server.huggingface.co/filter" in url:
            payload = {
                "rows": [
                    {
                        "row": {
                            "id": "autumn-bridge-arch",
                            "file_path": "data/openhdri/autumn-bridge-arch/autumn-bridge-arch_1k.exr",
                            "source": "Open HDRI",
                            "license": "CC0-1.0",
                            "category": "natural_landscape",
                            "sha256": exr_sha,
                        }
                    },
                    {
                        "row": {
                            "id": "non_cc0_skip",
                            "file_path": "data/other/bad.exr",
                            "source": "Open HDRI",
                            "license": "CC-BY-NC",
                            "category": "studio",
                            "sha256": exr_sha,
                        }
                    },
                ]
            }
            return _FakeResponse(json.dumps(payload).encode("utf-8"))
        if url.endswith("autumn-bridge-arch_1k.exr"):
            return _FakeResponse(exr_bytes)
        if "api.openverse.org/v1/images" in url:
            payload = {
                "results": [
                    {"id": "ov_cc0_1", "license": "cc0", "url": "https://cdn.example.org/photo1.jpg"},
                    {"id": "ov_by_skip", "license": "by", "url": "https://cdn.example.org/photo2.jpg"},
                ]
            }
            return _FakeResponse(json.dumps(payload).encode("utf-8"))
        if url == "https://cdn.example.org/photo1.jpg":
            return _FakeResponse(photo_jpg)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    summary = fetch_open_training_data(
        OpenFetchConfig(
            cache_dir=tmp_path / "hf_ov",
            sources=("hf_open_hdri", "openverse_cc0"),
            counts={"hf_open_hdri": 2, "openverse_cc0": 2},
            hf_open_hdri_sources=("Open HDRI", "CGEES"),
            openverse_queries=("sunlight architecture",),
            max_workers=2,
            verbose=False,
        ),
        opener=fake_opener,
    )

    assert len(summary["hdr_files"]) == 1
    assert Path(summary["hdr_files"][0]).name == "autumn-bridge-arch_1k.exr"
    assert len(summary["sdr_files"]) == 1
    assert Path(summary["sdr_files"][0]).name == "ov_cc0_1.jpg"


def test_ambientcg_v3_and_hf_rows_fallbacks_and_security_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(od, "can_decode_exr", lambda: True)

    hdr_bytes = _make_minimal_hdr_bytes()
    exr_bytes = _make_minimal_exr_bytes()

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        url = req.full_url
        # ambientCG v2 fails -> must automatically fall back to v3!
        if "ambientcg.com/api/v2/" in url:
            raise urllib.error.HTTPError(url, 500, "Server Error", {}, None)
        if "ambientcg.com/api/v3/assets" in url:
            return _FakeResponse(
                json.dumps(
                    {
                        "assets": [
                            {
                                "id": "StudioHDRI01",
                                "tags": ["studio"],
                                "downloads": [
                                    {
                                        "attribute": "1K-HDR",
                                        "fileName": "StudioHDRI01_1K-HDR.hdr",
                                        "url": "https://ambientcg.com/get?file=StudioHDRI01_1K-HDR.hdr",
                                        "size": len(hdr_bytes),
                                    }
                                ],
                            }
                        ]
                    }
                ).encode("utf-8")
            )
        if url.endswith("StudioHDRI01_1K-HDR.hdr"):
            return _FakeResponse(hdr_bytes)
        # HF /filter fails -> must fall back to /rows!
        if "datasets-server.huggingface.co/filter" in url:
            raise urllib.error.HTTPError(url, 502, "Bad Gateway", {}, None)
        if "datasets-server.huggingface.co/rows" in url:
            return _FakeResponse(
                json.dumps(
                    {
                        "rows": [
                            {
                                "row": {
                                    "id": "cgees-meadow",
                                    "file_path": "data/cgees/meadow_1k.exr",
                                    "source": "CGEES",
                                    "license": "CC0-1.0",
                                    "category": "nature",
                                    "sha256": hashlib.sha256(exr_bytes).hexdigest(),
                                }
                            }
                        ]
                    }
                ).encode("utf-8")
            )
        if url.endswith("meadow_1k.exr"):
            return _FakeResponse(exr_bytes)
        # Poly Haven asset with bad MD5 & insecure http:// URL must fail safely.
        if "api.polyhaven.com/assets?t=hdris" in url:
            return _FakeResponse(
                json.dumps({"bad_md5": {"category": "Outdoor"}, "http_only": {"category": "Outdoor"}}).encode("utf-8")
            )
        if url.endswith("/files/bad_md5"):
            return _FakeResponse(
                json.dumps(
                    {"hdri": {"1k": {"hdr": {"url": "https://dl.polyhaven.org/bad_md5.hdr", "md5": "0" * 32}}}}
                ).encode("utf-8")
            )
        if url.endswith("/files/http_only"):
            return _FakeResponse(
                json.dumps({"hdri": {"1k": {"hdr": {"url": "http://insecure.example.com/x.hdr"}}}}).encode("utf-8")
            )
        if url == "https://dl.polyhaven.org/bad_md5.hdr":
            return _FakeResponse(hdr_bytes)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    summary = fetch_open_training_data(
        OpenFetchConfig(
            cache_dir=tmp_path / "fallbacks",
            sources=("ambientcg_hdris", "hf_open_hdri", "polyhaven_hdris"),
            counts={"ambientcg_hdris": 1, "hf_open_hdri": 1, "polyhaven_hdris": 2},
            hdri_resolution="1k",
            retries=0,
            max_workers=2,
            verbose=False,
        ),
        opener=fake_opener,
    )

    assert len(summary["sources"]["ambientcg_hdris"]["files"]) == 1
    assert len(summary["sources"]["hf_open_hdri"]["files"]) == 1
    assert len(summary["sources"]["polyhaven_hdris"]["files"]) == 0
    assert summary["sources"]["polyhaven_hdris"]["failed"] == 2


def test_partial_provider_failure_and_bad_magic_isolation(tmp_path: Path) -> None:
    """If one provider fails (HTTP 503) or returns HTML garbage, other sources still succeed."""
    hdr_bytes = _make_minimal_hdr_bytes()

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        url = req.full_url
        if "ambientcg.com" in url:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
        if "api.polyhaven.com/assets?t=hdris" in url:
            return _FakeResponse(
                json.dumps(
                    {
                        "good_sky": {"category": "Skies"},
                        "html_error_sky": {"category": "Skies"},
                    }
                ).encode("utf-8")
            )
        if url.endswith("/files/good_sky"):
            return _FakeResponse(
                json.dumps({"hdri": {"1k": {"hdr": {"url": "https://dl.polyhaven.org/good.hdr"}}}}).encode("utf-8")
            )
        if url.endswith("/files/html_error_sky"):
            return _FakeResponse(
                json.dumps({"hdri": {"1k": {"hdr": {"url": "https://dl.polyhaven.org/bad.hdr"}}}}).encode("utf-8")
            )
        if url == "https://dl.polyhaven.org/good.hdr":
            return _FakeResponse(hdr_bytes)
        if url == "https://dl.polyhaven.org/bad.hdr":
            return _FakeResponse(b"<html><body>Rate limit error</body></html>")
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    summary = fetch_open_training_data(
        OpenFetchConfig(
            cache_dir=tmp_path / "partial",
            sources=("ambientcg_hdris", "polyhaven_hdris"),
            counts={"ambientcg_hdris": 2, "polyhaven_hdris": 2},
            hdri_resolution="1k",
            retries=0,
            max_workers=2,
            verbose=False,
        ),
        opener=fake_opener,
    )

    assert summary["sources"]["ambientcg_hdris"]["error"] is not None
    assert len(summary["hdr_files"]) == 1
    assert Path(summary["hdr_files"][0]).name == "good_sky_1k.hdr"


def test_fetched_hdr_integrates_with_glint_data_when_torch_present(tmp_path: Path) -> None:
    """When numpy/torch are available, fetched .hdr files feed directly into RealHdrSelfSupervisedDataset."""
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from glint.data import RealHdrSelfSupervisedDataset, discover_image_files

    hdr_bytes = _make_minimal_hdr_bytes(w=16, h=12)

    def fake_opener(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        url = req.full_url
        if "api.polyhaven.com/assets?t=hdris" in url:
            return _FakeResponse(json.dumps({"sun_01": {"category": "Outdoor"}}).encode("utf-8"))
        if url.endswith("/files/sun_01"):
            return _FakeResponse(
                json.dumps({"hdri": {"1k": {"hdr": {"url": "https://dl.polyhaven.org/sun_01.hdr"}}}}).encode("utf-8")
            )
        if url == "https://dl.polyhaven.org/sun_01.hdr":
            return _FakeResponse(hdr_bytes)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    summary = fetch_open_training_data(
        OpenFetchConfig(
            cache_dir=tmp_path / "e2e",
            sources=("polyhaven_hdris",),
            counts={"polyhaven_hdris": 1},
            hdri_resolution="1k",
            verbose=False,
        ),
        opener=fake_opener,
    )
    hdrs, sdrs = discover_image_files([summary["cache_dir"]], filter_decodable=True)
    assert len(hdrs) == 1 and len(sdrs) == 0
    ds = RealHdrSelfSupervisedDataset(hdrs, height=16, width=16, seq_frames=2, seed=7)
    seq = ds.sample_sequence(0)
    assert len(seq) == 2
    assert seq[0]["target_rgb"].shape == (1, 3, 16, 16)
    assert seq[0]["is_true_hdr"] is True


def test_kaggle_notebook_json_and_python_syntax() -> None:
    """Verify notebooks/glint_kaggle_suite.ipynb is valid JSON with valid Python syntax in every code cell."""
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "glint_kaggle_suite.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
    full_code = []
    for cell in code_cells:
        src = "".join(cell.get("source", []))
        ast.parse(src)
        full_code.append(src)
    joined = "\n".join(full_code)
    assert "fetch_open_training_data" in joined
    assert "polyhaven_hdris" in joined
    assert "ambientcg_hdris" in joined
    assert "OPENCV_IO_ENABLE_OPENEXR" in joined
