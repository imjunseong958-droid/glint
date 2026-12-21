"""Fast NumPy-backed Posterior v2 (`.kpb2`) binary container codec.

Byte-for-byte compatible with Industrial Kerf (`crates/core/kerf-generate-api/src/kpb2.rs` and
`services/kerf-gen/kerf_gen/kpb2.py`), replacing per-element Python struct loops with zero-copy
NumPy `frombuffer`/`tobytes` for real-time 1080p/4K throughput.
"""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any

import numpy as np

FORMAT_VERSION = 2
HEADER_LEN = 32
ALIGN = 64
MAX_MANIFEST_LEN = 4 << 20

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
    {"name": "indirect_diffuse", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "indirect_specular", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "volume_radiance", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "sss_radiance", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "footage_rgb", "stream": "photometric", "dtype": "f16", "channels": 3},
    {"name": "footage_alpha", "stream": "photometric", "dtype": "f16", "channels": 1},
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
SPEC: dict[str, dict[str, Any]] = {row["name"]: row for row in CATALOG}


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
    """Encode a `.kpb2` file, request frame, or response frame."""
    if kind not in MAGICS:
        raise Kpb2Error(f"unknown container kind `{kind}`")
    if continuity not in CONTINUITY_CODE:
        raise Kpb2Error(f"unknown continuity `{continuity}`")

    blob = bytearray()
    entries: list[dict[str, Any]] = []
    for t in tensors:
        dtype = t["dtype"]
        shape = [int(d) for d in t["shape"]]
        expected_len = byte_length(dtype, shape)
        if "slab" in t:
            entries.append(
                {
                    "name": t["name"],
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
                f"tensor `{t['name']}` has {len(raw)} bytes, expected {expected_len} for {dtype} {shape}"
            )
        offset = _align_up(len(blob), ALIGN)
        if offset > len(blob):
            blob.extend(b"\x00" * (offset - len(blob)))
        blob.extend(raw)
        ent: dict[str, Any] = {
            "name": t["name"],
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
    pad_len = _align_up(head_plus_manifest, ALIGN) - head_plus_manifest
    blob_len = len(blob)

    header = struct.pack(
        "<4sHHQQQ",
        MAGICS[kind],
        FORMAT_VERSION,
        CONTINUITY_CODE[continuity],
        int(seq_id),
        len(manifest_bytes),
        blob_len,
    )
    return header + manifest_bytes + (b"\x00" * pad_len) + bytes(blob)


def parse_at(buf: bytes | memoryview, offset: int = 0, expected_kind: str | None = None) -> Container:
    view = memoryview(buf)
    if len(view) - offset < HEADER_LEN:
        raise Kpb2Error("truncated container header")
    magic, version, cont_code, seq_id, manifest_len, blob_len = struct.unpack_from(
        "<4sHHQQQ", view, offset
    )
    magic_bytes = bytes(magic)
    kind = KIND_BY_MAGIC.get(magic_bytes)
    if kind is None:
        raise Kpb2Error(f"unknown kpb2 magic {magic_bytes!r}")
    if expected_kind is not None and kind != expected_kind:
        raise Kpb2Error(f"expected `{expected_kind}` container, got `{kind}`")
    if version != FORMAT_VERSION:
        raise Kpb2Error(f"unsupported kpb2 version {version}")
    if cont_code >= len(CONTINUITIES):
        raise Kpb2Error(f"invalid continuity code {cont_code}")
    if manifest_len > MAX_MANIFEST_LEN:
        raise Kpb2Error("manifest too large")

    m_start = offset + HEADER_LEN
    m_end = m_start + manifest_len
    blob_start = offset + _align_up(HEADER_LEN + manifest_len, ALIGN)
    blob_end = blob_start + blob_len
    if blob_end > len(view):
        raise Kpb2Error("truncated container payload")

    try:
        manifest = json.loads(bytes(view[m_start:m_end]).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise Kpb2Error(f"invalid manifest JSON: {exc}") from None

    entries = manifest.get("tensors")
    if not isinstance(entries, list):
        raise Kpb2Error("manifest missing `tensors` list")

    blob_view = view[blob_start:blob_end]
    for ent in entries:
        if not isinstance(ent, dict) or not all(k in ent for k in ("name", "dtype", "shape", "length")):
            raise Kpb2Error("manifest tensor entry missing required fields (name, dtype, shape, length)")
        expected_len = byte_length(ent["dtype"], ent["shape"])
        length = int(ent["length"])
        if length != expected_len:
            raise Kpb2Error(
                f"tensor `{ent['name']}` length {length} does not match {ent['dtype']} {ent['shape']} ({expected_len})"
            )
        if "slab" not in ent:
            if "offset" not in ent:
                raise Kpb2Error(f"tensor `{ent['name']}` missing `offset`")
            off = int(ent["offset"])
            if off < 0 or length < 0 or off + length > blob_len:
                raise Kpb2Error(f"tensor `{ent.get('name')}` out of bounds")

    return Container(
        kind=kind,
        seq_id=int(seq_id),
        continuity=CONTINUITIES[cont_code],
        manifest=manifest,
        entries=entries,
        blob=blob_view,
        total_bytes=blob_end - offset,
    )


def parse(buf: bytes | memoryview, expected_kind: str | None = None) -> Container:
    c = parse_at(buf, 0, expected_kind=expected_kind)
    if c.total_bytes != len(buf):
        raise Kpb2Error(f"trailing bytes after kpb2 container ({len(buf) - c.total_bytes} bytes)")
    return c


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
