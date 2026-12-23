"""Fast NumPy-backed Posterior v2 (`.kpb2`) binary container codec.

Byte-for-byte compatible with Industrial Kerf (`crates/core/kerf-generate-api/src/kpb2.rs` and
`services/kerf-gen/kerf_gen/kpb2.py`), replacing per-element Python struct loops with zero-copy
NumPy `frombuffer`/`tobytes` for real-time 1080p/4K throughput.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

FORMAT_VERSION = 2
HEADER_LEN = 64
ALIGN = 64
MAX_MANIFEST_LEN = 64 << 20
# Industrial Kerf canonical 64-byte KPB2 header (`crates/core/kerf-generate-api/src/kpb2.rs`):
# magic (4B), version (u32), total_len (u64), manifest_offset (u64=64), manifest_len (u64),
# data_offset (u64, 64B-aligned), data_len (u64, 64B-aligned), seq_id (u64),
# continuity (u8), reserved_zero (3B), flags (u32=0).
HEADER_STRUCT = struct.Struct("<4sIQQQQQQB3sI")

MAGICS: dict[str, bytes] = {
    "file": b"KPB2",
    "request": b"KPRQ",
    "response": b"KPRS",
}
KIND_BY_MAGIC: dict[bytes, str] = {v: k for k, v in MAGICS.items()}

CONTINUITIES: tuple[str, ...] = ("continuous", "cut", "seek", "edit_delta", "drag_preview")
CONTINUITY_CODE: dict[str, int] = {name: idx for idx, name in enumerate(CONTINUITIES)}

DTYPE_NP: dict[str, np.dtype] = {
    "f16": np.dtype("<f2"),
    "f32": np.dtype("<f4"),
    "u8": np.dtype("<u1"),
    "u16": np.dtype("<u2"),
    "u32": np.dtype("<u4"),
    "i32": np.dtype("<i4"),
}
DTYPES: tuple[str, ...] = ("f16", "f32", "u8", "u16", "u32", "i32")

CATALOG: list[dict[str, Any]] = [
    {"name": "direct_radiance", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "footage_rgb", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "albedo", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "footage_alpha", "stream": "photometric", "dtype": "f16", "channels": 1},
    {"name": "viewport_cue", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "indirect_diffuse", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "indirect_specular", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "volume_radiance", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "sss_radiance", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "depth", "stream": "geometric", "dtype": "f32", "channels": 1},
    {"name": "world_xyz", "stream": "geometric", "dtype": "f32", "channels": 3},
    {"name": "canonical_xyz", "stream": "geometric", "dtype": "f32", "channels": 3},
    {"name": "normals_cam", "stream": "geometric", "dtype": "f16", "channels": 3},
    {"name": "pbr", "stream": "geometric", "dtype": "f16", "channels": 4},
    {"name": "motion_bwd", "stream": "geometric", "dtype": "f16", "channels": 2},
    {"name": "motion_fwd", "stream": "geometric", "dtype": "f16", "channels": 2},
    {"name": "disocclusion", "stream": "geometric", "dtype": "f16", "channels": 1},
    {"name": "entity_id", "stream": "geometric", "dtype": "u32", "channels": 1},
    {"name": "surface_uv", "stream": "geometric", "dtype": "f16", "channels": 2},
    {"name": "precision", "stream": "geometric", "dtype": "f32", "channels": 1},
    {"name": "residual", "stream": "geometric", "dtype": "f16", "channels": 1},
    {"name": "anisotropy", "stream": "geometric", "dtype": "f16", "channels": 3},
    {"name": "obs_count", "stream": "geometric", "dtype": "u16", "channels": 1},
    {"name": "ref_rgb", "stream": "reference", "dtype": "f16", "channels": 3},
    {"name": "ref_canonical_xyz", "stream": "reference", "dtype": "f32", "channels": 3},
    {"name": "ref_mask", "stream": "reference", "dtype": "u8", "channels": 1},
    {"name": "target_rgb", "stream": "supervision", "dtype": "f16", "channels": 3},
    {"name": "obs_source_frame", "stream": "supervision", "dtype": "i32", "channels": 1},
    {"name": "exposure_mask", "stream": "supervision", "dtype": "u8", "channels": 1},
    {"name": "hdr_linear_rgb", "stream": "output", "dtype": "f16", "channels": 3},
    {"name": "confidence", "stream": "output", "dtype": "f16", "channels": 1},
]

# Canonical GLINT-Physics Real2Sim & multi-modal sensor catalog — byte-identical to
# `industrial-kerf/crates/core/kerf-generate-api/src/posterior/catalog.rs`.
PHYSICS_CATALOG: list[dict[str, Any]] = [
    {"name": "ir_temperature", "stream": "physical_sensor", "dtype": "f32", "channels": 1},
    {"name": "tactile_normal", "stream": "physical_sensor", "dtype": "f32", "channels": 1},
    {"name": "tactile_shear", "stream": "physical_sensor", "dtype": "f32", "channels": 2},
    {"name": "lidar_range", "stream": "physical_sensor", "dtype": "f32", "channels": 1},
    {"name": "force_torque", "stream": "physical_sensor", "dtype": "f32", "channels": 6},
    {"name": "acoustic_pressure", "stream": "physical_sensor", "dtype": "f32", "channels": 1},
    {"name": "obs_values", "stream": "physical_sensor", "dtype": "f32", "channels": 1},
    {"name": "obs_variance", "stream": "physical_sensor", "dtype": "f32", "channels": 1},
    {"name": "obs_mask", "stream": "physical_sensor", "dtype": "u8", "channels": 1},
    {"name": "pde_state_nom", "stream": "physical_sensor", "dtype": "f32", "channels": 1},
    {"name": "source_prior_var", "stream": "physical_sensor", "dtype": "f32", "channels": 1},
    {"name": "pde_state_posterior", "stream": "output", "dtype": "f32", "channels": 1},
    {"name": "pde_source_posterior", "stream": "output", "dtype": "f32", "channels": 1},
    {"name": "pde_uncertainty", "stream": "output", "dtype": "f32", "channels": 1},
    {"name": "pde_residual", "stream": "output", "dtype": "f32", "channels": 1},
]
ALL_CATALOG: list[dict[str, Any]] = CATALOG + PHYSICS_CATALOG
SPEC: dict[str, dict[str, Any]] = {row["name"]: row for row in ALL_CATALOG}


class Kpb2Error(ValueError):
    """Malformed or incompatible Posterior v2 `.kpb2` binary container."""


def _align_up(value: int, align: int = ALIGN) -> int:
    rem = value % align
    return value if rem == 0 else value + (align - rem)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def byte_length(dtype: str, shape: list[int]) -> int:
    if dtype not in DTYPE_NP:
        raise Kpb2Error(f"unsupported dtype `{dtype}`")
    n = 1
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            raise Kpb2Error(f"invalid shape dimension `{dim}`")
        n *= dim
    return n * int(DTYPE_NP[dtype].itemsize)


def unpack_array(dtype: str, data: bytes | memoryview, shape: list[int] | tuple[int, ...]) -> np.ndarray:
    """Zero-copy view (returned as contiguous array) of raw little-endian bytes."""
    if dtype not in DTYPE_NP:
        raise Kpb2Error(f"unsupported dtype `{dtype}`")
    arr = np.frombuffer(data, dtype=DTYPE_NP[dtype])
    expected = int(np.prod(shape))
    if arr.size != expected:
        raise Kpb2Error(f"tensor byte length mismatch: got {arr.size} elements, expected {expected}")
    return arr.reshape(shape)


def pack_array(dtype: str, array: np.ndarray) -> bytes:
    """Pack a NumPy array into little-endian bytes of `dtype`."""
    if dtype not in DTYPE_NP:
        raise Kpb2Error(f"unsupported dtype `{dtype}`")
    target = DTYPE_NP[dtype]
    arr = np.asarray(array, dtype=target)
    return np.ascontiguousarray(arr).tobytes()


class Container:
    """Parsed `.kpb2` file, request frame, or response frame."""

    def __init__(
        self,
        kind: str,
        seq_id: int,
        continuity: str,
        manifest: dict[str, Any],
        entries: list[dict[str, Any]],
        blob: memoryview,
        total_bytes: int,
    ) -> None:
        self.kind = kind
        self.seq_id = seq_id
        self.continuity = continuity
        self.manifest = manifest
        self.entries = entries
        self._by_name = {entry["name"]: entry for entry in entries}
        self._blob = blob
        self.total_bytes = total_bytes

    def entry(self, name: str) -> dict[str, Any] | None:
        return self._by_name.get(name)

    def data(self, name: str) -> bytes:
        ent = self._by_name[name]
        off = int(ent["offset"])
        length = int(ent["length"])
        return bytes(self._blob[off : off + length])

    def array(self, name: str) -> np.ndarray:
        ent = self._by_name[name]
        off = int(ent["offset"])
        length = int(ent["length"])
        return unpack_array(ent["dtype"], self._blob[off : off + length], ent["shape"])

    def verify_hashes(self) -> None:
        for ent in self.entries:
            expected = ent.get("sha256")
            if expected is not None and "slab" not in ent:
                got = sha256_hex(self.data(ent["name"]))
                if got != expected:
                    raise Kpb2Error(f"sha256 mismatch for tensor `{ent['name']}`")

    def references(self) -> list[dict[str, bytes]]:
        """Extract paired reference slices stored inside a `.kpb2` file container."""
        ref_entries = [e for e in self.entries if SPEC.get(e["name"], {}).get("stream") == "reference"]
        if not ref_entries:
            return []
        count = int(ref_entries[0]["shape"][0])
        out: list[dict[str, bytes]] = []
        for idx in range(count):
            row: dict[str, bytes] = {}
            for ent in ref_entries:
                one_shape = [1] + list(ent["shape"][1:])
                one_len = byte_length(ent["dtype"], one_shape)
                raw = self.data(ent["name"])
                row[ent["name"]] = raw[idx * one_len : (idx + 1) * one_len]
            out.append(row)
        return out


def encode(
    kind: str,
    manifest: dict[str, Any],
    tensors: list[dict[str, Any]],
    *,
    seq_id: int = 0,
    continuity: str = "continuous",
) -> bytes:
    """Encode a `.kpb2` file, request frame, or response frame (64-byte Kerf KPB2 header)."""
    if kind not in MAGICS:
        raise Kpb2Error(f"unknown container kind `{kind}`")
    if continuity not in CONTINUITY_CODE:
        raise Kpb2Error(f"unknown continuity `{continuity}`")

    blob = bytearray()
    entries: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for t in tensors:
        name = str(t["name"])
        if name in seen_names:
            raise Kpb2Error(f"tensor `{name}` is written twice")
        seen_names.add(name)
        dtype = t["dtype"]
        shape = [int(d) for d in t["shape"]]
        expected_len = byte_length(dtype, shape)
        if "slab" in t and t["slab"] is not None:
            if kind == "file":
                raise Kpb2Error(f"tensor `{name}` names a slab in a file container")
            entries.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": shape,
                    "length": expected_len,
                    "slab": t["slab"],
                }
            )
            continue
        raw = t["data"]
        if isinstance(raw, np.ndarray):
            raw = pack_array(dtype, raw)
        if len(raw) != expected_len:
            raise Kpb2Error(
                f"tensor `{name}` has {len(raw)} bytes, expected {expected_len} for {dtype} {shape}"
            )
        offset = len(blob)
        blob.extend(raw)
        end_pad = _align_up(len(blob), ALIGN) - len(blob)
        if end_pad:
            blob.extend(b"\x00" * end_pad)
        ent: dict[str, Any] = {
            "name": name,
            "dtype": dtype,
            "shape": shape,
            "offset": offset,
            "length": expected_len,
        }
        if kind == "file":
            ent["sha256"] = sha256_hex(raw)
        entries.append(ent)

    full_manifest = dict(manifest)
    full_manifest["tensors"] = entries
    manifest_bytes = json.dumps(full_manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(manifest_bytes) > MAX_MANIFEST_LEN:
        raise Kpb2Error("manifest exceeds MAX_MANIFEST_LEN")

    head_plus_manifest = HEADER_LEN + len(manifest_bytes)
    data_offset = _align_up(head_plus_manifest, ALIGN)
    pad_len = data_offset - head_plus_manifest
    data_len = len(blob)
    total_len = data_offset + data_len
    cont_code = CONTINUITY_CODE[continuity] if kind == "request" else 0

    header = HEADER_STRUCT.pack(
        MAGICS[kind],
        FORMAT_VERSION,
        total_len,
        HEADER_LEN,
        len(manifest_bytes),
        data_offset,
        data_len,
        int(seq_id),
        cont_code,
        b"\x00\x00\x00",
        0,
    )
    return header + manifest_bytes + (b"\x00" * pad_len) + bytes(blob)


def parse_at(buf: bytes | memoryview, offset: int = 0, expected_kind: str | None = None) -> Container:
    view = memoryview(buf)
    if len(view) - offset < HEADER_LEN:
        raise Kpb2Error("truncated container header")
    (
        magic,
        version,
        total_len,
        manifest_offset,
        manifest_len,
        data_offset,
        data_len,
        seq_id,
        cont_code,
        reserved_zero,
        flags,
    ) = HEADER_STRUCT.unpack_from(view, offset)
    magic_bytes = bytes(magic)
    kind = KIND_BY_MAGIC.get(magic_bytes)
    if kind is None:
        raise Kpb2Error(f"unknown kpb2 magic {magic_bytes!r}")
    if expected_kind is not None and kind != expected_kind:
        raise Kpb2Error(f"expected `{expected_kind}` container, got `{kind}`")
    if version != FORMAT_VERSION:
        raise Kpb2Error(f"unsupported kpb2 version {version}")
    if flags != 0:
        raise Kpb2Error(f"unsupported kpb2 flags {flags:#x}")
    if reserved_zero != b"\x00\x00\x00" or cont_code >= len(CONTINUITIES):
        raise Kpb2Error(f"invalid kpb2 header reserved/continuity ({cont_code})")
    if manifest_offset != HEADER_LEN or manifest_len > MAX_MANIFEST_LEN:
        raise Kpb2Error("invalid manifest offset or manifest too large")
    if data_offset % ALIGN != 0 or total_len % ALIGN != 0 or HEADER_LEN + manifest_len > data_offset:
        raise Kpb2Error("container data_offset or total_len is not 64-byte aligned")
    if data_offset + data_len != total_len:
        raise Kpb2Error("container data_offset + data_len != total_len")
    if offset + total_len > len(view):
        raise Kpb2Error("truncated container payload")

    m_start = offset + manifest_offset
    m_end = m_start + manifest_len
    blob_start = offset + data_offset
    blob_end = blob_start + data_len

    try:
        manifest = json.loads(bytes(view[m_start:m_end]).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise Kpb2Error(f"invalid manifest JSON: {exc}") from None

    if not isinstance(manifest, dict):
        raise Kpb2Error("manifest is not a JSON object")
    entries = manifest.get("tensors")
    if not isinstance(entries, list):
        raise Kpb2Error("manifest missing `tensors` list")

    blob_view = view[blob_start:blob_end]
    placed: list[tuple[int, int, str]] = []
    seen_names: set[str] = set()
    for ent in entries:
        if not isinstance(ent, dict) or not all(k in ent for k in ("name", "dtype", "shape", "length")):
            raise Kpb2Error("manifest tensor entry missing required fields (name, dtype, shape, length)")
        name = str(ent["name"])
        if name in seen_names:
            raise Kpb2Error(f"tensor `{name}` listed twice")
        seen_names.add(name)
        expected_len = byte_length(ent["dtype"], ent["shape"])
        length = int(ent["length"])
        if length != expected_len:
            raise Kpb2Error(
                f"tensor `{name}` length {length} does not match {ent['dtype']} {ent['shape']} ({expected_len})"
            )
        has_slab = "slab" in ent and ent["slab"] is not None
        has_offset = "offset" in ent and ent["offset"] is not None
        if has_slab and has_offset:
            raise Kpb2Error(f"tensor `{name}` specifies both `offset` and `slab`")
        if has_slab:
            if kind == "file":
                raise Kpb2Error(f"tensor `{name}` names a slab in a file container")
        elif has_offset:
            off = int(ent["offset"])
            if off < 0 or off % ALIGN != 0 or length < 0 or off + length > data_len:
                raise Kpb2Error(f"tensor `{name}` offset/length out of bounds or unaligned")
            placed.append((off, off + length, name))
        else:
            raise Kpb2Error(f"tensor `{name}` missing `offset` or `slab`")
        if kind == "file" and "sha256" not in ent:
            raise Kpb2Error(f"tensor `{name}` missing required file sha256")

    placed.sort()
    for prev_ent, next_ent in zip(placed, placed[1:]):
        if next_ent[0] < prev_ent[1]:
            raise Kpb2Error(f"tensor `{next_ent[2]}` overlaps `{prev_ent[2]}`")

    return Container(
        kind=kind,
        seq_id=int(seq_id),
        continuity=CONTINUITIES[cont_code],
        manifest=manifest,
        entries=entries,
        blob=blob_view,
        total_bytes=total_len,
    )


def parse(buf: bytes | memoryview, expected_kind: str | None = None) -> Container:
    c = parse_at(buf, 0, expected_kind=expected_kind)
    if c.total_bytes != len(buf):
        raise Kpb2Error(f"trailing bytes after kpb2 container ({len(buf) - c.total_bytes} bytes)")
    return c


def read_manifest(path: str | Path) -> dict[str, Any]:
    """The manifest of a `.kpb2` file alone, without reading its tensors."""
    with open(path, "rb") as file:
        head = file.read(HEADER_LEN)
        if len(head) < HEADER_LEN:
            raise Kpb2Error("truncated container header")
        magic, version, _, manifest_offset, manifest_len, *_ = HEADER_STRUCT.unpack(head)
        if KIND_BY_MAGIC.get(bytes(magic)) != "file" or version != FORMAT_VERSION:
            raise Kpb2Error(f"`{path}` is not a version {FORMAT_VERSION} kpb2 file")
        if manifest_offset != HEADER_LEN or manifest_len > MAX_MANIFEST_LEN:
            raise Kpb2Error("invalid manifest offset or manifest too large")
        said = file.read(manifest_len)
    try:
        manifest = json.loads(said.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise Kpb2Error(f"invalid manifest JSON: {exc}") from None
    if len(said) != manifest_len or not isinstance(manifest, dict):
        raise Kpb2Error("manifest is truncated or not a JSON object")
    return manifest


def split(buf: bytes | memoryview, expected_kind: str | None = None) -> list[Container]:
    """Split a stream body of back-to-back self-delimiting KPRQ/KPRS containers."""
    out: list[Container] = []
    pos = 0
    total = len(buf)
    while pos < total:
        c = parse_at(buf, pos, expected_kind=expected_kind)
        out.append(c)
        pos += c.total_bytes
    return out
