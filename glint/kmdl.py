"""Bit-exact `.kmdl` v2 binary weight capsule exporter and loader for GLINT.

Byte-for-byte compatible with Industrial Kerf's schema-free `crates/core/kerf-kmdl/src/lib.rs`
and `geode/kmdl.py`, allowing GLINT models to be distributed as content-addressed SHA-256
64-byte-aligned capsules (`family = "glint"`, `version = "0002"`).
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from glint.spec import (
    GLINT_MODEL_FAMILY,
    GLINT_MODEL_GENERATION,
    GLINT_MODEL_VERSION,
    GlintConfig,
    GlintPhysicsConfig,
)

KMDL_MAGIC = b"KMDL\x02\x00\x00\x00"
KMDL_ALIGNMENT = 64
HEADER_BYTES = 48


def _align_up(value: int, align: int = KMDL_ALIGNMENT) -> int:
    rem = value % align
    return value if rem == 0 else value + (align - rem)


def _compute_kmdl_sha256(manifest_json: bytes, tensor_slab: bytes) -> bytes:
    h = hashlib.sha256()
    h.update(KMDL_MAGIC)
    h.update(struct.pack("<Q", len(manifest_json)))
    h.update(manifest_json)
    h.update(struct.pack("<Q", len(tensor_slab)))
    h.update(tensor_slab)
    return h.digest()


def export_glint_to_kmdl(
    module: torch.nn.Module,
    cfg: GlintConfig,
    out_path: str | Path,
    *,
    model_id: str = "kerf.glint",
    version: str = GLINT_MODEL_VERSION,
    dtype: str = "f16",
    physics_cfg: GlintPhysicsConfig | None = None,
    extra_metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Export a GLINT PyTorch module to a verified 64-byte-aligned `.kmdl` v2 capsule."""
    if dtype not in ("f16", "f32"):
        raise ValueError(f"unsupported dtype `{dtype}` (expected `f16` or `f32`)")

    np_dtype = np.float16 if dtype == "f16" else np.float32
    slab = bytearray()
    tensor_specs: list[dict[str, Any]] = []

    for name, param in module.named_parameters():
        arr = param.detach().cpu().numpy()
        # Preserve complex FNO weights as stacked real/imag float pairs for portable .kmdl storage.
        if np.iscomplexobj(arr):
            arr = np.stack([arr.real, arr.imag], axis=-1)
        arr = np.ascontiguousarray(arr.astype(np_dtype))
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"parameter `{name}` contains non-finite values")
        raw = arr.tobytes()
        offset = _align_up(len(slab), KMDL_ALIGNMENT)
        if offset > len(slab):
            slab.extend(b"\x00" * (offset - len(slab)))
        slab.extend(raw)
        tensor_specs.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": [int(d) for d in arr.shape],
                "byte_offset": offset,
                "byte_len": len(raw),
            }
        )

    metadata = {
        "generation": f"{GLINT_MODEL_GENERATION:04d}",
        "param_count": str(sum(p.numel() for p in module.parameters())),
        "dtype": dtype,
        "modality": "unified" if physics_cfg is not None else "optical",
    }
    if extra_metadata:
        metadata.update({str(k): str(v) for k, v in extra_metadata.items()})

    cfg_dict = cfg.to_dict()
    if physics_cfg is not None:
        cfg_dict["physics"] = physics_cfg.to_dict()

    manifest: dict[str, Any] = {
        "model_id": model_id,
        "version": version,
        "family": GLINT_MODEL_FAMILY,
        "config": cfg_dict,
        "tensors": tensor_specs,
        "metadata": metadata,
    }
    manifest_json = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    slab_bytes = bytes(slab)
    digest = _compute_kmdl_sha256(manifest_json, slab_bytes)

    pad_len = _align_up(HEADER_BYTES + len(manifest_json), KMDL_ALIGNMENT) - (
        HEADER_BYTES + len(manifest_json)
    )
    header = KMDL_MAGIC + struct.pack("<II", len(manifest_json), 0) + digest

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(header + manifest_json + (b"\x00" * pad_len) + slab_bytes)
    return {
        "path": str(target),
        "sha256": digest.hex(),
        "bytes": HEADER_BYTES + len(manifest_json) + pad_len + len(slab_bytes),
        "manifest": manifest,
    }


def extract_physics_config(manifest: dict[str, Any]) -> GlintPhysicsConfig | None:
    """Extract optional `GlintPhysicsConfig` from a loaded `.kmdl` manifest (None for 0001/0002 optical capsules)."""
    raw_cfg = manifest.get("config")
    if isinstance(raw_cfg, dict) and isinstance(raw_cfg.get("physics"), dict):
        return GlintPhysicsConfig.from_dict(raw_cfg["physics"])
    return None


def load_glint_from_kmdl(
    kmdl_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[GlintConfig, dict[str, torch.Tensor], dict[str, Any]]:
    """Verify SHA-256 and load `(GlintConfig, state_dict, manifest)` from a `.kmdl` v2 capsule.

    Backward-compatible with GLINT `0001`, `0002`, and `0003` (`GLINT-Physics`) capsules.
    """
    raw = Path(kmdl_path).read_bytes()
    if len(raw) < HEADER_BYTES or raw[:8] != KMDL_MAGIC:
        raise ValueError("invalid .kmdl v2 magic header")
    manifest_len, _flags = struct.unpack_from("<II", raw, 8)
    expected_digest = raw[16:48]
    m_start = HEADER_BYTES
    m_end = m_start + manifest_len
    slab_start = _align_up(m_end, KMDL_ALIGNMENT)
    if m_end > len(raw) or slab_start > len(raw):
        raise ValueError("truncated .kmdl v2 manifest or slab header")
    manifest_json = raw[m_start:m_end]
    slab = raw[slab_start:]
    if _compute_kmdl_sha256(manifest_json, slab) != expected_digest:
        raise ValueError(".kmdl SHA-256 verification failed")

    manifest = json.loads(manifest_json.decode("utf-8"))
    if manifest.get("family") != GLINT_MODEL_FAMILY:
        raise ValueError(f"expected family `{GLINT_MODEL_FAMILY}`, got `{manifest.get('family')}`")
    cfg = GlintConfig.from_dict(manifest.get("config") or {})

    dtype_map = {"f16": np.float16, "f32": np.float32}
    state_dict: dict[str, torch.Tensor] = {}
    for spec in manifest.get("tensors") or []:
        dt_key = str(spec["dtype"]).lower()
        if dt_key not in dtype_map:
            raise ValueError(f"tensor `{spec['name']}` has unsupported dtype `{spec['dtype']}`")
        np_dt = dtype_map[dt_key]
        off = int(spec["byte_offset"])
        length = int(spec["byte_len"])
        if off < 0 or length < 0 or off + length > len(slab):
            raise ValueError(
                f"tensor `{spec['name']}` slice [{off}:{off + length}] out of slab bounds ({len(slab)})"
            )
        if off % KMDL_ALIGNMENT != 0:
            raise ValueError(f"tensor `{spec['name']}` offset {off} is not 64-byte aligned")
        expected_elems = int(np.prod(spec["shape"])) if spec["shape"] else 1
        if length != expected_elems * np.dtype(np_dt).itemsize:
            raise ValueError(
                f"tensor `{spec['name']}` byte_len {length} does not match shape {spec['shape']} ({dt_key})"
            )
        arr = np.frombuffer(slab[off : off + length], dtype=np_dt).reshape(spec["shape"]).copy()
        tensor = torch.from_numpy(arr.astype(np.float32)).to(device=device)
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"tensor `{spec['name']}` contains non-finite values")
        state_dict[spec["name"]] = tensor
    return cfg, state_dict, manifest
