"""GLINT 0002 Datasets & Self-Supervised HDR / `.kpb2` Training Pair Generators.

Supports three complementary zero-manual-label training data sources:
1. **`Kpb2SequenceDataset`**: Reads Industrial Kerf `.kpb2` training containers (both
   `kerf posterior pack --holdout` cross-time footage files and `SimEnv` multi-pass files)
   with LRU caching, one-time SHA-256 verification, and additive `anisotropy / precision`
   normalization.
2. **`RealHdrSelfSupervisedDataset`**: Turns folders of real linear HDR (`.hdr`, `.exr`, `.pfm`,
   `.npy`) and display-referred photos (`.png`, `.jpg`, `.webp`, `.tif`) into physically grounded
   HDR multi-frame sequences using IEC sRGB->linear + stochastic highlight/EV expansion,
   edge-preserving Self-Guided Filter bases (zero fake Stream A/B channel pollution), real
   projective homography anchor-camera resampling with analytical pullback metric `G = J^T J`
   mixed with exact Strang-Fix EWA, cross-view relit `paired_refs`, and causal motion/disocclusion.
3. **`make_synthetic_sequence`**: Fast deterministic procedural HDR generator for unit tests,
   CI invariants, and fallback smoke runs when no external dataset is attached.
"""

from __future__ import annotations

from collections import OrderedDict
import math
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from glint import kpb2
from glint.canonical_ref import PairedRefTensor
from glint.projector import LogRadianceCodec, MetricNyquistOrthogonalProjector
from glint.spec import MODE_TO_ID


def _make_procedural_hdr_frame(
    height: int,
    width: int,
    *,
    phase_x: float = 0.0,
    phase_y: float = 0.0,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a synthetic HDR frame returning `(direct_rgb, indirect_diffuse, micro_detail, target_rgb)`.

    Separates low-frequency Layer 1+2 physical illumination (`direct + indirect_diffuse`) from
    sub-Nyquist high-frequency material micro-texture (`micro_detail`) so GLINT learns the exact
    epistemic residual `L_true - L_init`.
    """
    # CPU generator guarantees identical procedural scenes across CPU and CUDA without GPU sync stalls.
    gen = torch.Generator().manual_seed(int(seed))
    ys = torch.linspace(-1.0, 1.0, height, device=device)
    xs = torch.linspace(-1.0, 1.0, width, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    u = gx + phase_x
    v = gy + phase_y

    # Smooth Layer-1 direct lighting with an HDR specular lobe (peaks > 4.0 linear radiance).
    sun = torch.exp(-((u - 0.25) ** 2 + (v + 0.15) ** 2) * 14.0) * 4.5
    base_albedo = torch.stack(
        [
            0.35 + 0.20 * torch.sin(2.5 * u + 0.5),
            0.32 + 0.18 * torch.cos(2.2 * v - 0.3),
            0.28 + 0.15 * torch.sin(1.8 * (u + v)),
        ],
        dim=0,
    )
    direct = torch.clamp(base_albedo * (0.65 + 0.45 * (1.0 - v)) + sun.unsqueeze(0), min=0.02)

    # Layer-1+2 smooth indirect bounce radiance (warm bounce from left wall).
    bounce_falloff = torch.exp(-((u + 0.85) ** 2) * 2.5)
    indirect_diffuse = torch.stack(
        [0.24 * bounce_falloff, 0.10 * bounce_falloff, 0.05 * bounce_falloff], dim=0
    )

    # Crisp material micro-texture (woven fabric / pores) coupled to canonical surface coords
    # and local albedo so GLINT can learn both local material priors and paired_ref transfer.
    phase_jit = 0.25 * float(torch.rand((), generator=gen).item())
    micro_scalar = (
        0.12
        * torch.sin(16.0 * u + 3.0 * v + phase_jit)
        * torch.cos(16.0 * v - 3.0 * u)
    )
    micro_detail = micro_scalar.unsqueeze(0) * (0.4 + base_albedo)

    target = torch.clamp(direct + indirect_diffuse + micro_detail, min=0.01)
    return direct, indirect_diffuse, micro_detail, target


def make_synthetic_sequence(
    num_frames: int = 4,
    height: int = 32,
    width: int = 32,
    *,
    seed: int = 0,
    device: torch.device = torch.device("cpu"),
    projector: MetricNyquistOrthogonalProjector | None = None,
    rich_hdr: bool = False,
    frame_indices: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Generate a self-supervised multi-frame training sequence covering all 3 Metric-Nyquist regimes.

    Every frame contains:
      - Well-sampled observed footage region (`precision = 10.0, lam_min = 1.0`, bit-exact lock),
      - Stretched / grazing sub-Nyquist footage region (`precision = 10.0, lam_min < 1`,
        where `footage_rgb` is exact Heckbert EWA-blurred `target_rgb`),
      - Unobserved CG / disoccluded region (`precision = 0.0`) with matching `paired_refs` aligned
        by 3D rest-frame `canonical_xyz`.

    When `rich_hdr=True`, randomizes HDR exposure peaks up to 220 linear radiance, rotated 2D EWA
    stretch ellipses (`lam_min in [0.10, 0.42]`, arbitrary angle), multi-frequency material micro-
    textures, decomposed Stream A indirect/specular/volume/SSS passes, camera motion, and modes.
    When `frame_indices` is provided, synthesizes only those exact frame indices bit-identically.
    """
    proj = projector or MetricNyquistOrthogonalProjector(radius=2, prior_tau=1.0)
    seq: list[dict[str, Any]] = []

    ys = torch.linspace(-1.0, 1.0, height, device=device)
    xs = torch.linspace(-1.0, 1.0, width, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    gen = torch.Generator().manual_seed(int(seed) * 7919 + 13)
    if rich_hdr:
        # Log-uniform sunlit HDR peak from 3.0 to 220.0 linear radiance + randomized stretch ellipse.
        log_peak = float(torch.empty(()).uniform_(math.log(3.0), math.log(220.0), generator=gen).item())
        hdr_scale = math.exp(log_peak) / 4.5
        theta = float(torch.empty(()).uniform_(0.0, math.pi, generator=gen).item())
        lam_min_val = float(torch.empty(()).uniform_(0.10, 0.42, generator=gen).item())
        lam_max_val = float(torch.empty(()).uniform_(0.75, 1.0, generator=gen).item())
        dx_px = float(torch.empty(()).uniform_(-2.5, 2.5, generator=gen).item())
        dy_px = float(torch.empty(()).uniform_(-1.5, 1.5, generator=gen).item())
        mode_choices = ("forward", "relight", "harmonize", "complete", "compose_4d")
        mode_idx = MODE_TO_ID[mode_choices[int(seed) % len(mode_choices)]]
        freq_x = float(torch.empty(()).uniform_(12.0, 26.0, generator=gen).item())
        freq_y = float(torch.empty(()).uniform_(12.0, 26.0, generator=gen).item())
    else:
        hdr_scale = 1.0
        theta = 0.0
        lam_min_val = 0.22
        lam_max_val = 1.0
        dx_px = 1.5
        dy_px = 0.0
        mode_idx = MODE_TO_ID["forward"]
        freq_x = 16.0
        freq_y = 16.0

    spec_tint = (
        torch.tensor([1.0, 0.94, 0.85], device=device).view(3, 1, 1) if rich_hdr else None
    )

    def _frame_fields(ph_x: float, ph_y: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d_f, ind_f, micro_f, tgt_f = _make_procedural_hdr_frame(
            height, width, phase_x=ph_x, phase_y=ph_y, seed=seed, device=device
        )
        if not rich_hdr:
            return d_f, ind_f, torch.zeros_like(d_f), micro_f, tgt_f
        u = gx + ph_x
        v = gy + ph_y
        sun_hi = torch.exp(-((u - 0.22) ** 2 + (v + 0.14) ** 2) * 18.0) * (4.5 * hdr_scale)
        assert spec_tint is not None
        spec_pass = sun_hi.unsqueeze(0) * spec_tint
        direct_hi = torch.clamp(d_f + 0.25 * spec_pass, min=0.01)
        # Multi-band anisotropic micro-texture modulated by exposure so relative detail stays realistic.
        tex = (
            0.14 * torch.sin(freq_x * u + 2.5 * v) * torch.cos(freq_y * v - 2.5 * u)
            + 0.08 * torch.sin((freq_x * 1.6) * (u * math.cos(theta) + v * math.sin(theta)))
        )
        micro_hi = tex.unsqueeze(0) * torch.clamp(direct_hi + ind_f, min=0.05, max=25.0)
        tgt_hi = torch.clamp(direct_hi + ind_f + 0.75 * spec_pass + micro_hi, min=0.01)
        return direct_hi, ind_f, 0.75 * spec_pass, micro_hi, tgt_hi

    t_list = list(range(num_frames)) if frame_indices is None else [int(ti) for ti in frame_indices]
    f0_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    f0_cache = _frame_fields(0.0, 0.0)
    tgt0 = f0_cache[4]
    zero_hw = torch.zeros_like(gx)
    ref_canon = torch.stack([gx, gy, zero_hw], dim=0).unsqueeze(0)
    ref_mask = (gx >= 0.0).to(dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    paired_ref = PairedRefTensor(
        entity_id=1,
        ref_rgb=tgt0.unsqueeze(0),
        ref_canonical_xyz=ref_canon,
        ref_mask=ref_mask,
    )

    c_t, s_t = math.cos(theta), math.sin(theta)
    g11_rot = lam_min_val * c_t * c_t + lam_max_val * s_t * s_t
    g12_rot = (lam_min_val - lam_max_val) * c_t * s_t
    g22_rot = lam_min_val * s_t * s_t + lam_max_val * c_t * c_t

    # Hoist frame-invariant precision, anisotropy, EWA gates, and static G-buffer tensors outside frame loop!
    w1 = width // 3
    w2 = (2 * width) // 3
    precision = torch.zeros((1, 1, height, width), device=device)
    precision[:, :, :, :w2] = 10.0

    anisotropy = torch.zeros((1, 3, height, width), device=device)
    anisotropy[:, 0, :, :] = 1.0
    anisotropy[:, 2, :, :] = 1.0
    anisotropy[:, 0, :, w1:w2] = g11_rot
    anisotropy[:, 1, :, w1:w2] = g12_rot
    anisotropy[:, 2, :, w1:w2] = g22_rot

    gates = proj.build_gates(
        precision,
        anisotropy,
        (height, width),
        1,
        device,
        torch.float32,
        preserve_threshold=5.0,
        use_nyquist=True,
    )
    footage_alpha = (precision > 0.0).to(dtype=torch.float32)
    entity_id = torch.ones((1, 1, height, width), device=device, dtype=torch.long)
    mode_t = torch.tensor([mode_idx], device=device, dtype=torch.long)
    if rich_hdr:
        normals = torch.zeros((1, 3, height, width), device=device)
        normals[:, 2] = 1.0
        depth = (2.0 + 0.5 * gx).clamp(min=0.5).view(1, 1, height, width)
        pbr = torch.zeros((1, 4, height, width), device=device)
        pbr[:, 0] = 0.35 + 0.25 * torch.sin(3.0 * gx).unsqueeze(0)  # roughness
        pbr[:, 2] = 0.85  # ao
    else:
        normals = depth = pbr = None

    for t_idx in t_list:
        phase_x = (t_idx * dx_px) * (2.0 / max(1, width - 1))
        phase_y = (t_idx * dy_px) * (2.0 / max(1, height - 1))
        if t_idx == 0:
            direct, ind_diff, ind_spec, _, target = f0_cache
        else:
            direct, ind_diff, ind_spec, _, target = _frame_fields(phase_x, phase_y)

        tgt_b = target.unsqueeze(0)
        if gates["has_sub_nyquist"]:
            footage_rgb = proj.apply_ewa(tgt_b, gates["ewa_weights"], gates["gather_indices"])
        else:
            footage_rgb = tgt_b.clone()
        footage_rgb = footage_rgb * footage_alpha

        motion_bwd = torch.zeros((1, 2, height, width), device=device)
        if t_idx > 0:
            motion_bwd[:, 0, :, :] = -dx_px
            motion_bwd[:, 1, :, :] = -dy_px
        disocclusion = torch.zeros((1, 1, height, width), device=device)
        if t_idx > 0:
            span = max(1, int(math.ceil(abs(dx_px))))
            if dx_px >= 0.0:
                disocclusion[:, :, :, -span:] = 1.0
            else:
                disocclusion[:, :, :, :span] = 1.0

        canonical_xyz = torch.stack([gx + phase_x, gy + phase_y, zero_hw], dim=0).unsqueeze(0)

        frame_dict: dict[str, Any] = {
            "direct_radiance": direct.unsqueeze(0),
            "indirect_diffuse": ind_diff.unsqueeze(0),
            "target_rgb": tgt_b,
            "footage_rgb": footage_rgb,
            "footage_alpha": footage_alpha,
            "precision": precision,
            "anisotropy": anisotropy,
            "motion_bwd": motion_bwd,
            "disocclusion": disocclusion,
            "canonical_xyz": canonical_xyz,
            "entity_id": entity_id,
            "_max_entity_id": 1,
            "paired_refs": [paired_ref],
            "mode_id": mode_t,
            "continuity": "cut" if t_idx == 0 else "continuous",
            "preserve_threshold": 5.0,
            "y_obs_already_filtered": True,
        }
        if rich_hdr:
            frame_dict["indirect_specular"] = ind_spec.unsqueeze(0)
            frame_dict["normals_cam"] = normals
            frame_dict["depth"] = depth
            frame_dict["pbr"] = pbr
        seq.append(frame_dict)
    return seq


def collate_frame_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate `B` single-frame sample dicts into one batched GPU training sample.

    Offsets per-sample `entity_id` and `paired_refs` using dynamic non-overlapping intervals so
    each element in the batch attends strictly to its own canonical 3D references without
    cross-scene leakage even for arbitrary u32 entity IDs.
    """
    if not samples:
        raise ValueError("collate_frame_batch requires at least one sample")
    if len(samples) == 1:
        return samples[0]
    tensor_keys = (
        "direct_radiance",
        "indirect_diffuse",
        "indirect_specular",
        "volume_radiance",
        "sss_radiance",
        "target_rgb",
        "footage_rgb",
        "footage_alpha",
        "normals_cam",
        "depth",
        "pbr",
        "precision",
        "anisotropy",
        "motion_bwd",
        "disocclusion",
        "canonical_xyz",
        "mode_id",
    )
    out: dict[str, Any] = {}
    for key in tensor_keys:
        if all(s.get(key) is not None for s in samples):
            out[key] = torch.cat([s[key] for s in samples], dim=0)

    # Remap entity_id & paired_refs cleanly into disjoint non-overlapping intervals per batch item.
    if all(s.get("entity_id") is not None for s in samples):
        eids = []
        merged_refs: list[PairedRefTensor] = []
        cur_offset = 0
        # Compute any missing max entity IDs in a single packed transfer instead of B separate syncs.
        missing_idxs = [i for i, s in enumerate(samples) if s.get("_max_entity_id") is None]
        packed_max: dict[int, int] = {}
        if missing_idxs:
            max_tensors = [
                samples[i]["entity_id"].max().to(torch.long)
                if samples[i]["entity_id"].numel() > 0
                else torch.zeros((), dtype=torch.long, device=samples[i]["entity_id"].device)
                for i in missing_idxs
            ]
            for i, mv in zip(missing_idxs, torch.stack(max_tensors).tolist()):
                packed_max[i] = int(mv)

        for i, s in enumerate(samples):
            eid = s["entity_id"]
            refs = s.get("paired_refs") or []
            max_e = int(s["_max_entity_id"]) if s.get("_max_entity_id") is not None else packed_max[i]
            for ref in refs:
                max_e = max(max_e, int(ref.entity_id))
            eids.append(torch.where(eid > 0, eid + cur_offset, eid) if cur_offset > 0 else eid)
            for ref in refs:
                ref_eid = int(ref.entity_id)
                merged_refs.append(
                    PairedRefTensor(
                        entity_id=ref_eid + cur_offset if ref_eid > 0 else 0,
                        ref_rgb=ref.ref_rgb,
                        ref_canonical_xyz=ref.ref_canonical_xyz,
                        ref_mask=ref.ref_mask,
                    )
                )
            cur_offset += max(16, max_e + 1)
        out["entity_id"] = torch.cat(eids, dim=0)
        out["paired_refs"] = merged_refs
    else:
        out["paired_refs"] = []

    out["continuity"] = samples[0].get("continuity", "continuous")
    out["continuities"] = [s.get("continuity", "continuous") for s in samples]
    out["preserve_threshold"] = samples[0].get("preserve_threshold")
    out["y_obs_already_filtered"] = all(bool(s.get("y_obs_already_filtered", False)) for s in samples)
    return out


def is_precision_weighted_anisotropy(manifest: dict[str, Any]) -> bool:
    """Detect Kerf `pack --holdout` files storing additive natural-parameter `G = sum(w J^T J)`."""
    if manifest.get("cross_time_holdout") is not None:
        return True
    extra = manifest.get("extra")
    return isinstance(extra, dict) and isinstance(extra.get("holdout"), dict)


def normalize_anisotropy_by_precision(
    anisotropy: torch.Tensor | None,
    precision: torch.Tensor | None,
) -> torch.Tensor | None:
    """Normalize additive Kerf `G = sum(w J^T J)` by `precision = sum(w)` into weighted-mean `J^T J`."""
    if anisotropy is None or precision is None:
        return anisotropy
    prec = torch.clamp(torch.nan_to_num(precision, nan=0.0, posinf=1e6, neginf=0.0), min=0.0)
    valid = prec > 1e-8
    inv_p = torch.where(valid, 1.0 / torch.clamp(prec, min=1e-8), torch.zeros_like(prec))
    return torch.where(valid, anisotropy * inv_p, torch.zeros_like(anisotropy))


class Kpb2SequenceDataset(Dataset):
    """PyTorch Dataset reading `.kpb2` training sequences exported by Industrial Kerf.

    Caches parsed `.kpb2` containers (bounded LRU) and verifies SHA-256 hashes once per file
    instead of re-reading and re-hashing entire containers on every training step. Automatically
    normalizes Kerf `pack --holdout` additive `anisotropy = sum(w J^T J)` by `precision` and
    tracks per-frame `role` (`target` vs `anchor`).
    """

    def __init__(self, paths: list[str | Path], *, max_cached_files: int = 32) -> None:
        from collections import OrderedDict

        self.paths = [Path(p) for p in paths]
        self.max_cached_files = max(1, int(max_cached_files))
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._verified: set[int] = set()

    def __len__(self) -> int:
        return len(self.paths)

    def _load_file(self, idx: int) -> dict[str, Any]:
        cached = self._cache.get(idx)
        if cached is not None:
            self._cache.move_to_end(idx)
            return cached

        raw = self.paths[idx].read_bytes()
        container = kpb2.parse(raw, expected_kind="file")
        if idx not in self._verified:
            container.verify_hashes()
            self._verified.add(idx)

        manifest = container.manifest
        n_frames = int(manifest["frames"])
        width, height = int(manifest["size"][0]), int(manifest["size"][1])
        stream_cs = manifest["stream_c"]
        aniso_weighted = is_precision_weighted_anisotropy(manifest)

        ref_slices: dict[str, tuple[str, bytes]] = {}
        for ref_row in container.references():
            for name, data in ref_row.items():
                ref_slices[kpb2.sha256_hex(data)] = (name, data)

        loaded_arrays: dict[str, np.ndarray] = {}
        for ent in container.entries:
            if kpb2.SPEC.get(ent["name"], {}).get("stream") == "reference":
                continue
            loaded_arrays[ent["name"]] = container.array(ent["name"])

        target_indices = [
            t
            for t in range(n_frames)
            if str((stream_cs[t].get("extra") or {}).get("role", "target")).lower() != "anchor"
        ]
        if not target_indices:
            target_indices = list(range(n_frames))

        entry = {
            "manifest": manifest,
            "n_frames": n_frames,
            "size": (width, height),
            "stream_cs": stream_cs,
            "aniso_weighted": aniso_weighted,
            "ref_slices": ref_slices,
            "loaded_arrays": loaded_arrays,
            "target_indices": target_indices,
        }
        self._cache[idx] = entry
        while len(self._cache) > self.max_cached_files:
            self._cache.popitem(last=False)
        return entry

    def num_frames(self, idx: int) -> int:
        return int(self._load_file(idx)["n_frames"])

    def target_frame_indices(self, idx: int) -> list[int]:
        return list(self._load_file(idx)["target_indices"])

    def get_frame(self, idx: int, t: int) -> dict[str, Any]:
        info = self._load_file(idx)
        n_frames = info["n_frames"]
        t_idx = int(t) % max(1, n_frames)
        width, height = info["size"]
        sc = info["stream_cs"][t_idx]
        loaded_arrays = info["loaded_arrays"]
        ref_slices = info["ref_slices"]

        def frame_tensor(name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
            arr = loaded_arrays.get(name)
            if arr is None:
                return None
            sl = np.ascontiguousarray(arr[t_idx : t_idx + 1])
            ten = torch.from_numpy(sl.astype(np.float32 if dtype.is_floating_point else np.int64))
            return ten.permute(0, 3, 1, 2).contiguous().to(dtype=dtype)

        policy = sc.get("policy") or {}
        mode = str(policy.get("mode", "forward"))
        role = (sc.get("extra") or {}).get("role")
        paired_refs: list[PairedRefTensor] = []
        for pref in sc.get("paired_refs") or []:
            rw, rh = int(pref["size"][0]), int(pref["size"][1])
            rgb_item = ref_slices.get(pref.get("ref_rgb", ""))
            xyz_item = ref_slices.get(pref.get("ref_canonical_xyz", ""))
            if rgb_item is None or xyz_item is None:
                continue
            rgb_arr = kpb2.unpack_array("f16", rgb_item[1], [1, rh, rw, 3]).astype(np.float32)
            xyz_arr = kpb2.unpack_array("f32", xyz_item[1], [1, rh, rw, 3]).astype(np.float32)
            mask_t = None
            if pref.get("ref_mask") in ref_slices:
                m_arr = kpb2.unpack_array("u8", ref_slices[pref["ref_mask"]][1], [1, rh, rw, 1])
                mask_t = (
                    torch.from_numpy(m_arr.astype(np.float32) / 255.0)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
            paired_refs.append(
                PairedRefTensor(
                    entity_id=int(pref.get("entity_id", 0)),
                    ref_rgb=torch.from_numpy(rgb_arr).permute(0, 3, 1, 2).contiguous(),
                    ref_canonical_xyz=torch.from_numpy(xyz_arr).permute(0, 3, 1, 2).contiguous(),
                    ref_mask=mask_t,
                )
            )

        precision_t = frame_tensor("precision")
        anisotropy_t = frame_tensor("anisotropy")
        if info["aniso_weighted"]:
            anisotropy_t = normalize_anisotropy_by_precision(anisotropy_t, precision_t)

        return {
            "direct_radiance": frame_tensor("direct_radiance"),
            "indirect_diffuse": frame_tensor("indirect_diffuse"),
            "indirect_specular": frame_tensor("indirect_specular"),
            "volume_radiance": frame_tensor("volume_radiance"),
            "sss_radiance": frame_tensor("sss_radiance"),
            "target_rgb": frame_tensor("target_rgb"),
            "footage_rgb": frame_tensor("footage_rgb"),
            "footage_alpha": frame_tensor("footage_alpha"),
            "normals_cam": frame_tensor("normals_cam"),
            "depth": frame_tensor("depth"),
            "pbr": frame_tensor("pbr"),
            "precision": precision_t,
            "anisotropy": anisotropy_t,
            "motion_bwd": frame_tensor("motion_bwd"),
            "disocclusion": frame_tensor("disocclusion"),
            "canonical_xyz": frame_tensor("canonical_xyz"),
            "entity_id": frame_tensor("entity_id", dtype=torch.long),
            "paired_refs": paired_refs,
            "mode_id": torch.tensor([MODE_TO_ID.get(mode, 0)], dtype=torch.long),
            "continuity": str((sc.get("clock") or {}).get("continuity", "continuous")),
            "preserve_threshold": policy.get("preserve_observed_min_precision"),
            "y_obs_already_filtered": bool(policy.get("y_obs_already_filtered", False)),
            "role": role,
            "size": (width, height),
        }

    def __getitem__(self, idx: int) -> list[dict[str, Any]]:
        n_frames = self.num_frames(idx)
        return [self.get_frame(idx, t) for t in range(n_frames)]


# ---------------------------------------------------------------------------
# Phase 1: Real Linear-HDR / Display-Referred Photo Self-Supervised Pipeline
# ---------------------------------------------------------------------------

TRUE_HDR_EXTENSIONS: frozenset[str] = frozenset({".hdr", ".pic", ".exr", ".pfm", ".npy", ".npz"})
SDR_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
)
ALL_IMAGE_EXTENSIONS: frozenset[str] = TRUE_HDR_EXTENSIONS | SDR_IMAGE_EXTENSIONS

_HDR_RES_RE = re.compile(r"^([+-][YX])\s+(\d+)\s+([+-][YX])\s+(\d+)$")
_XYZ_TO_LINEAR_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float32,
)


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _can_decode_extension(ext: str) -> bool:
    e = ext.lower()
    if e in (".hdr", ".pic", ".pfm", ".npy", ".npz"):
        return True
    if e == ".exr":
        return _has_module("cv2") or _has_module("imageio")
    if e in SDR_IMAGE_EXTENSIONS:
        return _has_module("cv2") or _has_module("PIL") or _has_module("imageio")
    return False


def discover_image_files(
    roots: list[str | Path],
    *,
    filter_decodable: bool = True,
) -> tuple[list[Path], list[Path]]:
    """Recursively discover `(hdr_paths, sdr_paths)` from folders or explicit file paths.

    True linear HDR files (`.hdr`, `.pic`, `.exr`, `.pfm`, `.npy`, `.npz`) are separated from
    display-referred SDR photos (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`) so
    the trainer can prioritize genuine linear HDR radiance while using SDR for texture diversity.
    """
    hdr_paths: list[Path] = []
    sdr_paths: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        p = Path(root)
        if not p.exists():
            continue
        is_single = p.is_file()
        candidates = [p] if is_single else sorted(p.rglob("*"))
        for item in candidates:
            if not item.is_file():
                continue
            rel_parts = (item.name,) if is_single else item.relative_to(p).parts
            if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
                continue
            ext = item.suffix.lower()
            if ext not in ALL_IMAGE_EXTENSIONS:
                continue
            if filter_decodable and not _can_decode_extension(ext):
                continue
            resolved = item.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if ext in TRUE_HDR_EXTENSIONS:
                hdr_paths.append(item)
            else:
                sdr_paths.append(item)
    return sorted(hdr_paths), sorted(sdr_paths)


def write_radiance_hdr(path: str | Path, rgb: np.ndarray, *, rle: bool = True) -> None:
    """Write a linear float32 `[H, W, 3]` RGB image in Greg Ward's Radiance `.hdr` (RGBE) format."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected [H, W, 3] RGB array, got shape {arr.shape}")
    h, w, _ = arr.shape
    clean = np.clip(np.nan_to_num(arr, nan=0.0, posinf=65504.0, neginf=0.0), 0.0, 65504.0)
    max_c = clean.max(axis=-1)
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    nz = max_c > 1e-32
    if np.any(nz):
        mant, exp = np.frexp(max_c[nz])
        scale = (mant * 256.0) / max_c[nz]
        rgbe[nz, :3] = np.clip(np.floor(clean[nz] * scale[:, None]), 0.0, 255.0).astype(np.uint8)
        rgbe[nz, 3] = np.clip(exp + 128, 1, 255).astype(np.uint8)

    out = bytearray()
    out.extend(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=1.0\n\n")
    out.extend(f"-Y {h} +X {w}\n".encode("ascii"))

    use_rle = bool(rle) and (8 <= w <= 0x7FFF)
    if not use_rle:
        out.extend(np.ascontiguousarray(rgbe).tobytes())
    else:
        scan_hdr = bytes([2, 2, (w >> 8) & 0xFF, w & 0xFF])
        for y in range(h):
            out.extend(scan_hdr)
            row = rgbe[y]
            for ch in range(4):
                col = row[:, ch].tolist()
                i = 0
                while i < w:
                    # Look ahead for a run of >= 4 identical bytes.
                    run = 1
                    v0 = col[i]
                    while i + run < w and run < 127 and col[i + run] == v0:
                        run += 1
                    if run >= 4:
                        out.append(128 + run)
                        out.append(v0)
                        i += run
                        continue
                    # Otherwise emit literal block up to 128 bytes, stopping before a run >= 4.
                    start = i
                    i += 1
                    while i < w and (i - start) < 128:
                        if i + 3 < w and col[i] == col[i + 1] == col[i + 2] == col[i + 3]:
                            break
                        i += 1
                    out.append(i - start)
                    out.extend(col[start:i])

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(out))


def read_radiance_hdr(path: str | Path) -> np.ndarray:
    """Pure-NumPy Radiance `.hdr` (RGBE / XYZE) decoder returning linear float32 `[H, W, 3]`."""
    raw = Path(path).read_bytes()
    pos = 0
    n_bytes = len(raw)
    exposure = 1.0
    is_xyze = False

    # Parse ASCII header lines terminated by an empty line.
    while pos < n_bytes:
        nl = raw.find(b"\n", pos)
        if nl < 0:
            raise ValueError(f"malformed Radiance .hdr header in `{path}`")
        line = raw[pos:nl].rstrip(b"\r").decode("ascii", errors="ignore").strip()
        pos = nl + 1
        if line == "":
            break
        if line.upper().startswith("EXPOSURE="):
            try:
                val = float(line.split("=", 1)[1].strip())
                if math.isfinite(val) and val > 0.0:
                    exposure *= val
            except ValueError:
                pass
        elif line.upper().startswith("FORMAT="):
            fmt = line.split("=", 1)[1].strip().lower()
            if "xyze" in fmt:
                is_xyze = True

    nl = raw.find(b"\n", pos)
    if nl < 0:
        raise ValueError(f"missing resolution line in Radiance .hdr `{path}`")
    res_line = raw[pos:nl].rstrip(b"\r").decode("ascii", errors="ignore").strip()
    pos = nl + 1
    m = _HDR_RES_RE.match(res_line)
    if not m:
        raise ValueError(f"unsupported Radiance .hdr resolution `{res_line}` in `{path}`")
    ax0, d0, ax1, d1 = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    if ax0[1] == "Y" and ax1[1] == "X":
        h, w = d0, d1
        flip_y = ax0[0] == "+"
        flip_x = ax1[0] == "-"
        transpose_xy = False
    elif ax0[1] == "X" and ax1[1] == "Y":
        h, w = d0, d1  # scanlines along major axis
        flip_y = ax1[0] == "+"
        flip_x = ax0[0] == "-"
        transpose_xy = True
    else:
        raise ValueError(f"invalid Radiance .hdr axes `{res_line}` in `{path}`")

    data = memoryview(raw)[pos:]
    dpos = 0
    dlen = len(data)
    rgbe = np.empty((h, w, 4), dtype=np.uint8)

    for y in range(h):
        if dpos + 4 > dlen:
            raise ValueError(f"truncated Radiance .hdr payload at scanline {y}/{h} in `{path}`")
        b0, b1, b2, b3 = data[dpos], data[dpos + 1], data[dpos + 2], data[dpos + 3]
        if (
            8 <= w <= 0x7FFF
            and b0 == 2
            and b1 == 2
            and (b2 & 0x80) == 0
            and (((b2 << 8) | b3) == w)
        ):
            # Modern adaptive channel-separated RLE scanline.
            dpos += 4
            for ch in range(4):
                x = 0
                chan_row = rgbe[y, :, ch]
                while x < w:
                    if dpos >= dlen:
                        raise ValueError(f"truncated RLE stream at scanline {y} in `{path}`")
                    cnt = data[dpos]
                    dpos += 1
                    if cnt > 128:
                        run_len = cnt - 128
                        if dpos >= dlen or x + run_len > w:
                            raise ValueError(f"invalid RLE run at scanline {y} in `{path}`")
                        chan_row[x : x + run_len] = data[dpos]
                        dpos += 1
                        x += run_len
                    else:
                        if cnt == 0 or dpos + cnt > dlen or x + cnt > w:
                            raise ValueError(f"invalid RLE literal at scanline {y} in `{path}`")
                        chan_row[x : x + cnt] = np.frombuffer(data[dpos : dpos + cnt], dtype=np.uint8)
                        dpos += cnt
                        x += cnt
        else:
            # Uncompressed or legacy RGBE RLE scanline.
            x = 0
            rshift = 0
            while x < w:
                if dpos + 4 > dlen:
                    raise ValueError(f"truncated uncompressed scanline {y} in `{path}`")
                r, g, b, e = data[dpos], data[dpos + 1], data[dpos + 2], data[dpos + 3]
                dpos += 4
                if r == 1 and g == 1 and b == 1 and x > 0:
                    rep = int(e) << rshift
                    if x + rep > w:
                        raise ValueError(f"invalid legacy RLE repeat at scanline {y} in `{path}`")
                    rgbe[y, x : x + rep] = rgbe[y, x - 1]
                    x += rep
                    rshift += 8
                else:
                    rgbe[y, x, 0] = r
                    rgbe[y, x, 1] = g
                    rgbe[y, x, 2] = b
                    rgbe[y, x, 3] = e
                    x += 1
                    rshift = 0

    rgb = np.zeros((h, w, 3), dtype=np.float32)
    exp_u8 = rgbe[..., 3]
    nz = exp_u8 > 0
    if np.any(nz):
        scale = np.ldexp(1.0, exp_u8[nz].astype(np.int32) - 136).astype(np.float32)
        mant_rgb = rgbe[nz, :3]
        rgb[nz] = np.where(mant_rgb > 0, (mant_rgb.astype(np.float32) + 0.5) * scale[:, None], 0.0)
    if exposure > 0.0 and abs(exposure - 1.0) > 1e-6:
        rgb /= float(exposure)
    if is_xyze:
        rgb = np.einsum("hwc,oc->hwo", rgb, _XYZ_TO_LINEAR_SRGB)
    if transpose_xy:
        rgb = np.transpose(rgb, (1, 0, 2))
    if flip_y:
        rgb = rgb[::-1, :, :]
    if flip_x:
        rgb = rgb[:, ::-1, :]
    return np.ascontiguousarray(np.clip(np.nan_to_num(rgb, nan=0.0, posinf=65504.0, neginf=0.0), 0.0, 65504.0))


def read_pfm(path: str | Path) -> np.ndarray:
    """Pure-NumPy Portable FloatMap (`.pfm`) HDR reader returning linear float32 `[H, W, 3]`."""
    raw = Path(path).read_bytes()
    nl1 = raw.find(b"\n")
    nl2 = raw.find(b"\n", nl1 + 1)
    nl3 = raw.find(b"\n", nl2 + 1)
    if min(nl1, nl2, nl3) < 0:
        raise ValueError(f"malformed PFM header in `{path}`")
    magic = raw[:nl1].strip()
    if magic not in (b"PF", b"Pf"):
        raise ValueError(f"unsupported PFM magic `{magic!r}` in `{path}`")
    w_s, h_s = raw[nl1 + 1 : nl2].decode("ascii").strip().split()
    w, h = int(w_s), int(h_s)
    scale = float(raw[nl2 + 1 : nl3].decode("ascii").strip())
    dtype = np.dtype("<f4") if scale < 0.0 else np.dtype(">f4")
    ch = 3 if magic == b"PF" else 1
    arr = np.frombuffer(raw[nl3 + 1 :], dtype=dtype, count=h * w * ch).reshape(h, w, ch)
    arr = arr[::-1, :, :].astype(np.float32)  # PFM stores rows bottom-to-top
    if ch == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return np.ascontiguousarray(np.clip(np.nan_to_num(arr, nan=0.0, posinf=65504.0, neginf=0.0), 0.0, 65504.0))


def srgb_to_linear_rgb(srgb: torch.Tensor) -> torch.Tensor:
    """Exact IEC 61966-2-1 sRGB -> linear radiance conversion for `[0, 1]` display-referred images."""
    c = torch.clamp(torch.nan_to_num(srgb, nan=0.0), 0.0, 1.0)
    return torch.where(c <= 0.04045, c / 12.92, torch.pow(torch.clamp((c + 0.055) / 1.055, min=0.0), 2.4))


def expand_sdr_highlights_to_hdr(
    linear_sdr: torch.Tensor,
    *,
    highlight_gain: float = 4.0,
    threshold: float = 0.80,
) -> torch.Tensor:
    """Smooth C^1 inverse-CRF highlight shoulder expansion for clipped display-referred photos."""
    t = float(threshold)
    excess = torch.clamp((linear_sdr - t) / max(1.0 - t, 1e-4), min=0.0)
    return torch.clamp(linear_sdr + float(highlight_gain) * (excess * excess), min=0.0)


def load_linear_hdr_image(
    path: str | Path,
    *,
    max_short_side: int | None = 1024,
) -> tuple[torch.Tensor, bool]:
    """Load an HDR or SDR image from disk as a linear float32 `[3, H, W]` tensor and `is_true_hdr`.

    Supports `.hdr`/`.pic` (fast OpenCV if installed, else zero-dependency pure-NumPy Ward RGBE),
    `.pfm`, `.npy`/`.npz`, `.exr` (via OpenCV / imageio / OpenEXR), and `.png`/`.jpg`/`.webp`/`.tif`
    (via OpenCV / Pillow / imageio, decoded via exact IEC sRGB -> linear radiance).
    """
    p = Path(path)
    ext = p.suffix.lower()
    is_true_hdr = ext in TRUE_HDR_EXTENSIONS
    arr: np.ndarray | None = None

    if ext in (".npy", ".npz"):
        loaded = np.load(p)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            key = next(iter(loaded.files))
            arr = np.asarray(loaded[key], dtype=np.float32)
            loaded.close()
        else:
            arr = np.asarray(loaded, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
            arr = np.transpose(arr, (1, 2, 0))
    elif ext == ".pfm":
        arr = read_pfm(p)
    elif ext in (".hdr", ".pic"):
        if _has_module("cv2"):
            try:
                import cv2

                img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
                if img is not None and img.ndim == 3 and img.shape[2] >= 3:
                    arr = img[:, :, :3][:, :, ::-1].astype(np.float32)
            except Exception:
                arr = None
        if arr is None:
            arr = read_radiance_hdr(p)
    elif ext == ".exr":
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        if _has_module("cv2"):
            try:
                import cv2

                img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
                if img is not None:
                    if img.ndim == 2:
                        arr = np.repeat(img[:, :, None], 3, axis=-1).astype(np.float32)
                    elif img.shape[2] >= 3:
                        arr = img[:, :, :3][:, :, ::-1].astype(np.float32)
            except Exception:
                arr = None
        if arr is None and _has_module("imageio"):
            import imageio.v3 as iio

            img = np.asarray(iio.imread(p), dtype=np.float32)
            arr = img[:, :, :3] if img.ndim == 3 else np.repeat(img[:, :, None], 3, axis=-1)
        if arr is None:
            raise RuntimeError(
                f"Cannot decode OpenEXR `{p}`: install `opencv-python-headless` or `imageio` "
                "(pre-installed on Kaggle, or `pip install -e '.[vision]'`)."
            )
    elif ext in SDR_IMAGE_EXTENSIONS:
        raw_img: np.ndarray | None = None
        if _has_module("cv2"):
            import cv2

            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is not None:
                if img.ndim == 2:
                    raw_img = np.repeat(img[:, :, None], 3, axis=-1)
                elif img.shape[2] >= 3:
                    raw_img = img[:, :, :3][:, :, ::-1]
        if raw_img is None and _has_module("PIL"):
            from PIL import Image

            with Image.open(p) as im:
                raw_img = np.asarray(im.convert("RGB"))
        if raw_img is None and _has_module("imageio"):
            import imageio.v3 as iio

            img = np.asarray(iio.imread(p))
            raw_img = img[:, :, :3] if img.ndim == 3 else np.repeat(img[:, :, None], 3, axis=-1)
        if raw_img is None:
            raise RuntimeError(
                f"Cannot decode image `{p}`: install `pillow` or `opencv-python-headless` "
                "(pre-installed on Kaggle, or `pip install -e '.[vision]'`)."
            )
        if raw_img.dtype == np.uint8:
            srgb_f = raw_img.astype(np.float32) / 255.0
        elif raw_img.dtype == np.uint16:
            srgb_f = raw_img.astype(np.float32) / 65535.0
        else:
            srgb_f = np.clip(raw_img.astype(np.float32), 0.0, 1.0)
        lin_t = srgb_to_linear_rgb(torch.from_numpy(np.ascontiguousarray(srgb_f)))
        arr = lin_t.numpy()
    else:
        raise ValueError(f"unsupported image extension `{ext}` for `{p}`")

    if arr is None or arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"decoded image `{p}` does not have 3 RGB channels")
    arr = np.ascontiguousarray(np.clip(np.nan_to_num(arr[:, :, :3], nan=0.0, posinf=65504.0, neginf=0.0), 0.0, 65504.0))
    ten = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, H, W]

    if max_short_side is not None and max_short_side > 0:
        _, ih, iw = ten.shape
        short = min(ih, iw)
        if short > max_short_side:
            scale = float(max_short_side) / float(short)
            nh = max(8, int(round(ih * scale)))
            nw = max(8, int(round(iw * scale)))
            ten = F.interpolate(ten.unsqueeze(0), size=(nh, nw), mode="area").squeeze(0)
    return ten, is_true_hdr


def guided_filter_log_hdr(
    linear_rgb: torch.Tensor,
    *,
    radius: int = 4,
    eps: float = 0.02,
) -> torch.Tensor:
    """Edge-preserving O(HW) Self-Guided Filter (He et al. 2013) in signed log-radiance space.

    Strips high-frequency surface micro-texture (`var << eps`) while keeping sharp structural
    and shadow edges (`var >> eps`), yielding a Layer 1+2-like shading proxy without Gaussian blur
    haloing or fake indirect-pass pollution.
    """
    _, _, h, w = linear_rgb.shape
    if min(h, w) <= 1:
        return torch.clamp(linear_rgb, min=1e-4)
    r = max(1, min(int(radius), min(h, w) - 1))
    k = 2 * r + 1
    u = LogRadianceCodec.encode(linear_rgb)

    def _box(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="reflect"), kernel_size=k, stride=1)

    mean_u = _box(u)
    mean_uu = _box(u * u)
    var_u = torch.clamp(mean_uu - mean_u * mean_u, min=0.0)
    a = var_u / (var_u + max(float(eps), 1e-6))
    b = (1.0 - a) * mean_u
    u_base = _box(a) * u + _box(b)
    return torch.clamp(LogRadianceCodec.decode(u_base), min=1e-4)


def synthesize_homography_footage(
    target_rgb: torch.Tensor,
    *,
    scale_min: float = 0.35,
    scale_max: float = 0.95,
    theta: float = 0.0,
    out_rot: float = 0.0,
    persp_x: float = 0.0,
    persp_y: float = 0.0,
    supersample: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate a virtual grazing/distant anchor camera via projective homography + supersampled box PSF.

    Maps target pixels `(x, y)` to anchor pixels `(u, v) = H(x, y)`, captures `target_rgb` onto
    the anchor grid with `supersample x supersample` sub-pixel sensor quadrature via `H^{-1}`,
    reprojects the anchor image back onto `(x, y)` with bilinear filtering, and returns:
      - `footage_rgb`: `[1, 3, H, W]` physically resampled linear-HDR observation (no inverse crime),
      - `anisotropy`:  `[1, 3, H, W]` exact analytical pullback metric `G = J^T J = (g11, g12, g22)`.
    """
    _, _, h, w = target_rgb.shape
    dev, dt = target_rgb.device, target_rgb.dtype
    cx = 0.5 * float(w - 1)
    cy = 0.5 * float(h - 1)

    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(out_rot), math.sin(out_rot)
    r_neg = torch.tensor([[ct, st], [-st, ct]], device=dev, dtype=torch.float32)
    r_out = torch.tensor([[cp, -sp], [sp, cp]], device=dev, dtype=torch.float32)
    s_mat = torch.tensor([[float(scale_min), 0.0], [0.0, float(scale_max)]], device=dev, dtype=torch.float32)
    a_lin = r_out @ s_mat @ r_neg

    # Mild perspective tilt bounded so projective denominator w' stays strictly positive everywhere.
    px = float(persp_x) / max(float(w), 1.0)
    py = float(persp_y) / max(float(h), 1.0)
    m_fwd = torch.tensor(
        [
            [float(a_lin[0, 0]), float(a_lin[0, 1]), 0.0],
            [float(a_lin[1, 0]), float(a_lin[1, 1]), 0.0],
            [px, py, 1.0],
        ],
        device=dev,
        dtype=torch.float32,
    )
    m_inv = torch.linalg.inv(m_fwd)

    ys = torch.arange(h, device=dev, dtype=torch.float32)
    xs = torch.arange(w, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    xc = gx - cx
    yc = gy - cy

    # 1. Forward map target -> anchor and exact analytical Jacobian J = d(u, v)/d(x, y).
    u_p = m_fwd[0, 0] * xc + m_fwd[0, 1] * yc
    v_p = m_fwd[1, 0] * xc + m_fwd[1, 1] * yc
    w_p = torch.clamp(px * xc + py * yc + 1.0, min=0.25)
    inv_w = 1.0 / w_p
    inv_w2 = inv_w * inv_w

    u_anchor = u_p * inv_w + cx
    v_anchor = v_p * inv_w + cy

    j00 = (m_fwd[0, 0] * w_p - u_p * px) * inv_w2
    j01 = (m_fwd[0, 1] * w_p - u_p * py) * inv_w2
    j10 = (m_fwd[1, 0] * w_p - v_p * px) * inv_w2
    j11 = (m_fwd[1, 1] * w_p - v_p * py) * inv_w2

    g11 = j00 * j00 + j10 * j10
    g12 = j00 * j01 + j10 * j11
    g22 = j01 * j01 + j11 * j11
    anisotropy = torch.stack([g11, g12, g22], dim=0).unsqueeze(0).to(dtype=dt)

    # 2. Capture virtual anchor camera image via K x K sub-pixel integration over anchor pixel squares.
    k_ss = max(1, int(supersample))
    offs = (torch.arange(k_ss, device=dev, dtype=torch.float32) + 0.5) / float(k_ss) - 0.5
    anchor_acc = torch.zeros_like(target_rgb)
    n_taps = k_ss * k_ss
    for du in offs.tolist():
        uc = xc + du
        for dv in offs.tolist():
            vc = yc + dv
            tx_p = m_inv[0, 0] * uc + m_inv[0, 1] * vc + m_inv[0, 2]
            ty_p = m_inv[1, 0] * uc + m_inv[1, 1] * vc + m_inv[1, 2]
            tw_p = torch.clamp(m_inv[2, 0] * uc + m_inv[2, 1] * vc + m_inv[2, 2], min=0.25)
            src_x = tx_p / tw_p + cx
            src_y = ty_p / tw_p + cy
            nx = (2.0 * (src_x + 0.5) / max(1, w)) - 1.0
            ny = (2.0 * (src_y + 0.5) / max(1, h)) - 1.0
            grid_inv = torch.stack([nx, ny], dim=-1).unsqueeze(0).to(dtype=dt)
            anchor_acc = anchor_acc + F.grid_sample(
                target_rgb, grid_inv, mode="bilinear", padding_mode="border", align_corners=False
            )
    anchor_img = anchor_acc / float(n_taps)

    # 3. Reproject anchor camera back onto target pixel grid (matching multi-view reprojection).
    nx_f = (2.0 * (u_anchor + 0.5) / max(1, w)) - 1.0
    ny_f = (2.0 * (v_anchor + 0.5) / max(1, h)) - 1.0
    grid_fwd = torch.stack([nx_f, ny_f], dim=-1).unsqueeze(0).to(dtype=dt)
    footage_rgb = F.grid_sample(
        anchor_img, grid_fwd, mode="bilinear", padding_mode="border", align_corners=False
    )
    return torch.clamp(footage_rgb, min=0.0), anisotropy


class RealHdrSelfSupervisedDataset(Dataset):
    """Zero-label self-supervised HDR/photo sequence generator for Phase-1 GLINT pretraining.

    Key design properties avoiding naive 2D deblurring pitfalls:
    1. **True Linear HDR priority + Exposure Equivariance**: Prioritizes `.hdr`/`.exr`/`.pfm`/`.npy`
       files (`hdr_sampling_weight`), decodes SDR via exact IEC sRGB->linear + C^1 highlight
       shoulder expansion, and randomizes global exposure across 5+ decades (`-2.5 .. +4.5 EV`).
    2. **Edge-Preserving Layer 1+2 Proxy + Conditioning Dropout**: Uses an O(HW) log-HDR
       Self-Guided Filter for `direct_radiance` and leaves unavailable Stream A/B passes as `None`
       (clean zeros) rather than poisoning them with fabricated Gaussian splits.
    3. **Equivariant Homography Resampling (No Inverse Crime)**: Synthesizes 70% of sub-Nyquist
       observations via virtual grazing/distant anchor camera capture + bilinear reprojection with
       exact analytical pullback metric `G = J^T J`, mixed with 30% exact Strang-Fix EWA.
    4. **Non-Trivial Cross-View Relit `paired_refs` + Causal Motion Sequences**: Applies viewpoint
       and exposure/white-balance shifts to `paired_refs` (with 25% ref dropout) and generates
       multi-frame smooth camera trajectories with exact `motion_bwd`, `disocclusion`, and cuts.
    """

    def __init__(
        self,
        paths: list[str | Path],
        *,
        height: int = 256,
        width: int = 256,
        seq_frames: int = 4,
        projector: MetricNyquistOrthogonalProjector | None = None,
        hdr_sampling_weight: float = 3.0,
        ewa_mix_prob: float = 0.30,
        max_short_side: int = 1024,
        max_cache_bytes: int = 512 * 1024 * 1024,
        seed: int = 42,
        deterministic: bool = False,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        if not self.paths:
            raise ValueError("RealHdrSelfSupervisedDataset requires at least one image path")
        self.height = max(8, int(height))
        self.width = max(8, int(width))
        self.seq_frames = max(1, int(seq_frames))
        self.projector = projector or MetricNyquistOrthogonalProjector(radius=2, prior_tau=1.0)
        self.ewa_mix_prob = float(ewa_mix_prob)
        self.max_short_side = int(max_short_side)
        self.max_cache_bytes = max(32 * 1024 * 1024, int(max_cache_bytes))
        self.seed = int(seed)
        self.deterministic = bool(deterministic)

        weights = [
            float(hdr_sampling_weight) if p.suffix.lower() in TRUE_HDR_EXTENSIONS else 1.0
            for p in self.paths
        ]
        w_sum = sum(weights)
        self._cum_weights: list[float] = []
        acc = 0.0
        for wv in weights:
            acc += wv / max(w_sum, 1e-12)
            self._cum_weights.append(acc)
        self.num_hdr_files = sum(1 for p in self.paths if p.suffix.lower() in TRUE_HDR_EXTENSIONS)
        self.num_sdr_files = len(self.paths) - self.num_hdr_files

        # Byte-bounded FP16 LRU cache prevents OOM when scanning 4K/8K HDRI folders on Kaggle.
        self._cache: OrderedDict[int, tuple[torch.Tensor, bool, int]] = OrderedDict()
        self._cache_bytes = 0
        self._bad_indices: set[int] = set()

    def __len__(self) -> int:
        return len(self.paths)

    def _load_cached(self, idx: int) -> tuple[torch.Tensor, bool]:
        n = len(self.paths)
        for attempt in range(min(n, 8)):
            cand = (idx + attempt) % n
            if cand in self._bad_indices:
                continue
            cached = self._cache.get(cand)
            if cached is not None:
                self._cache.move_to_end(cand)
                return cached[0].float(), cached[1]
            try:
                ten, is_hdr = load_linear_hdr_image(
                    self.paths[cand], max_short_side=self.max_short_side
                )
            except Exception:
                self._bad_indices.add(cand)
                continue
            ten_f16 = ten.to(dtype=torch.float16)
            nbytes = int(ten_f16.numel() * ten_f16.element_size())
            if nbytes <= self.max_cache_bytes:
                while self._cache and (self._cache_bytes + nbytes > self.max_cache_bytes):
                    _, evicted = self._cache.popitem(last=False)
                    self._cache_bytes -= evicted[2]
                self._cache[cand] = (ten_f16, is_hdr, nbytes)
                self._cache_bytes += nbytes
            return ten, is_hdr
        raise RuntimeError(f"Failed to decode any valid image from {len(self.paths)} paths")

    def _pick_image_index(self, gen: torch.Generator, seq_index: int) -> int:
        if self.deterministic:
            return int(seq_index) % len(self.paths)
        u = float(torch.rand((), generator=gen).item())
        for idx, cw in enumerate(self._cum_weights):
            if u <= cw:
                return idx
        return len(self.paths) - 1

    @staticmethod
    def _build_regime_masks(
        height: int,
        width: int,
        gen: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        """Build randomized `(precision [1,1,H,W], stretched_mask, unobs_mask, mode_name)`."""
        ys = torch.linspace(-1.0, 1.0, height)
        xs = torch.linspace(-1.0, 1.0, width)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")

        regime_draw = float(torch.rand((), generator=gen).item())
        prec = torch.zeros((1, 1, height, width), dtype=torch.float32)
        stretched_mask = torch.zeros((1, 1, height, width), dtype=torch.bool)
        unobs_mask = torch.zeros((1, 1, height, width), dtype=torch.bool)

        if regime_draw < 0.20:
            # Regime B: Full-frame anisotropic sub-Nyquist footage super-resolution.
            prec.fill_(10.0)
            stretched_mask.fill_(True)
            return prec, stretched_mask, unobs_mask, "forward"

        if regime_draw < 0.40:
            # Regime C: Unobserved CG / completion (with optional soft/observed border patches).
            unobs_mask.fill_(True)
            if float(torch.rand((), generator=gen).item()) < 0.5:
                # Keep one small observed anchor patch for harmonization context.
                px0 = int(torch.randint(0, max(1, width // 2), (1,), generator=gen).item())
                py0 = int(torch.randint(0, max(1, height // 2), (1,), generator=gen).item())
                pw = max(4, width // 4)
                ph = max(4, height // 4)
                unobs_mask[:, :, py0 : py0 + ph, px0 : px0 + pw] = False
                prec[:, :, py0 : py0 + ph, px0 : px0 + pw] = 10.0
            mode_name = "complete" if float(torch.rand((), generator=gen).item()) < 0.6 else "relight"
            return prec, stretched_mask, unobs_mask, mode_name

        # Regime A (60%): Mixed 3-regime frame (hard-locked + stretched sub-Nyquist + unobserved patches).
        ang = float(torch.empty(()).uniform_(0.0, 2.0 * math.pi, generator=gen).item())
        proj_axis = gx * math.cos(ang) + gy * math.sin(ang)
        t1 = float(torch.empty(()).uniform_(-0.45, -0.05, generator=gen).item())
        t2 = float(torch.empty(()).uniform_(0.10, 0.55, generator=gen).item())

        lock_m = (proj_axis < t1).view(1, 1, height, width)
        sub_m = ((proj_axis >= t1) & (proj_axis < t2)).view(1, 1, height, width)
        unobs_m = (proj_axis >= t2).view(1, 1, height, width)

        # Add Kerf-style block holdout patches (16px or proportional blocks) for realistic hole completion.
        patch_side = max(4, min(16, min(height, width) // 4))
        gh = max(1, (height + patch_side - 1) // patch_side)
        gw = max(1, (width + patch_side - 1) // patch_side)
        drop_grid = (torch.rand((1, 1, gh, gw), generator=gen) < 0.18).to(torch.float32)
        drop_mask = F.interpolate(drop_grid, size=(height, width), mode="nearest") > 0.5
        unobs_m = unobs_m | drop_mask
        lock_m = lock_m & (~unobs_m)
        sub_m = sub_m & (~unobs_m)

        # Occasionally make observed well-sampled region soft-observed (Bayesian Kalman regime).
        obs_prec = 10.0 if float(torch.rand((), generator=gen).item()) < 0.8 else float(
            torch.empty(()).uniform_(0.8, 3.5, generator=gen).item()
        )
        prec = torch.where(lock_m, torch.full_like(prec, obs_prec), prec)
        prec = torch.where(sub_m, torch.full_like(prec, 10.0), prec)
        mode_name = "forward" if float(torch.rand((), generator=gen).item()) < 0.7 else "harmonize"
        return prec, sub_m, unobs_m, mode_name

    def sample_sequence(
        self,
        seq_index: int,
        *,
        frame_indices: list[int] | None = None,
        device: torch.device | str = "cpu",
    ) -> list[dict[str, Any]]:
        """Synthesize a physically grounded HDR multi-frame sequence from a real HDR/SDR image."""
        gen = torch.Generator().manual_seed(self.seed * 1009 + int(seq_index) * 7919 + 17)
        dev = torch.device(device)
        img_idx = self._pick_image_index(gen, seq_index)
        img_lin, is_true_hdr = self._load_cached(img_idx)  # [3, H_img, W_img] FP32

        # 1. Exposure-equivariant linear HDR scaling + smooth C^1 highlight expansion for SDR.
        if not is_true_hdr:
            hi_gain = math.exp(float(torch.empty(()).uniform_(math.log(0.5), math.log(12.0), generator=gen).item()))
            img_lin = expand_sdr_highlights_to_hdr(img_lin, highlight_gain=hi_gain, threshold=0.80)

        lum = 0.2126 * img_lin[0] + 0.7152 * img_lin[1] + 0.0722 * img_lin[2]
        med_lum = max(0.02, min(50.0, float(torch.median(lum).item())))
        delta_ev = float(torch.empty(()).uniform_(-2.5, 4.5, generator=gen).item())
        target_med = 0.18 * (2.0**delta_ev)
        ev_scale = target_med / med_lum
        wb_gain = torch.empty((3, 1, 1)).uniform_(0.90, 1.10, generator=gen)
        img_hdr = torch.clamp(img_lin * ev_scale * wb_gain, min=1e-4, max=2500.0)

        # Random 2D flips (SE(2)/O(2) data symmetry).
        if float(torch.rand((), generator=gen).item()) < 0.5:
            img_hdr = torch.flip(img_hdr, dims=(-1,))
        if float(torch.rand((), generator=gen).item()) < 0.25:
            img_hdr = torch.flip(img_hdr, dims=(-2,))

        # Ensure parent canvas has margin for multi-frame camera motion + cross-view paired_ref crop.
        h, w = self.height, self.width
        max_pan = max(4, min(18, min(h, w) // 6))
        need_h = h + 2 * max_pan
        need_w = w + 2 * max_pan
        _, ih, iw = img_hdr.shape
        if ih < need_h or iw < need_w:
            sc = max(float(need_h) / max(1, ih), float(need_w) / max(1, iw))
            img_hdr = F.interpolate(
                img_hdr.unsqueeze(0),
                size=(max(need_h, int(math.ceil(ih * sc))), max(need_w, int(math.ceil(iw * sc)))),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            _, ih, iw = img_hdr.shape

        # Random crop center inside valid motion margin.
        cx0 = int(torch.randint(max_pan, max(max_pan + 1, iw - w - max_pan + 1), (1,), generator=gen).item())
        cy0 = int(torch.randint(max_pan, max(max_pan + 1, ih - h - max_pan + 1), (1,), generator=gen).item())
        dx_px = float(torch.empty(()).uniform_(-3.5, 3.5, generator=gen).item())
        dy_px = float(torch.empty(()).uniform_(-2.5, 2.5, generator=gen).item())

        # Clamp velocity so all frames remain strictly inside parent image.
        max_step = max(1, self.seq_frames - 1)
        dx_px = max(-float(max_pan) / max_step, min(float(max_pan) / max_step, dx_px))
        dy_px = max(-float(max_pan) / max_step, min(float(max_pan) / max_step, dy_px))

        # Shared canonical surface coordinate grid in metres (normalized [-1, 1] over crop).
        ys = torch.arange(h, dtype=torch.float32)
        xs = torch.arange(w, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        zero_hw = torch.zeros_like(gx)
        scale_x = 2.0 / max(1.0, float(w - 1))
        scale_y = 2.0 / max(1.0, float(h - 1))

        def _extract_frame(shift_x: float, shift_y: float) -> torch.Tensor:
            src_x = (cx0 + gx + shift_x)
            src_y = (cy0 + gy + shift_y)
            nx = (2.0 * (src_x + 0.5) / max(1, iw)) - 1.0
            ny = (2.0 * (src_y + 0.5) / max(1, ih)) - 1.0
            grid = torch.stack([nx, ny], dim=-1).unsqueeze(0)
            return torch.clamp(
                F.grid_sample(
                    img_hdr.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False
                ),
                min=1e-4,
            )

        # Build non-trivial cross-view + relit paired_ref (75% of sequences; 25% ref dropout).
        paired_refs: list[PairedRefTensor] = []
        if float(torch.rand((), generator=gen).item()) < 0.75:
            ref_shift_x = float(torch.empty(()).uniform_(-0.5 * max_pan, 0.5 * max_pan, generator=gen).item())
            ref_shift_y = float(torch.empty(()).uniform_(-0.5 * max_pan, 0.5 * max_pan, generator=gen).item())
            ref_ang = float(torch.empty(()).uniform_(-0.22, 0.22, generator=gen).item())
            ref_zoom = float(torch.empty(()).uniform_(0.88, 1.14, generator=gen).item())
            rc, rs = math.cos(ref_ang) * ref_zoom, math.sin(ref_ang) * ref_zoom
            xc_r = gx - 0.5 * (w - 1)
            yc_r = gy - 0.5 * (h - 1)
            rx_img = cx0 + 0.5 * (w - 1) + rc * xc_r - rs * yc_r + ref_shift_x
            ry_img = cy0 + 0.5 * (h - 1) + rs * xc_r + rc * yc_r + ref_shift_y
            rnx = (2.0 * (rx_img + 0.5) / max(1, iw)) - 1.0
            rny = (2.0 * (ry_img + 0.5) / max(1, ih)) - 1.0
            rgrid = torch.stack([rnx, rny], dim=-1).unsqueeze(0)
            ref_rgb_raw = F.grid_sample(
                img_hdr.unsqueeze(0), rgrid, mode="bilinear", padding_mode="border", align_corners=False
            )
            # Random illumination/white-balance change so CanonicalRefFusion cannot trivially copy-paste.
            ref_relight = torch.empty((1, 3, 1, 1)).uniform_(0.72, 1.35, generator=gen)
            ref_rgb = torch.clamp(ref_rgb_raw * ref_relight, min=1e-4, max=2500.0)
            ref_canon = torch.stack(
                [(rx_img - cx0) * scale_x - 1.0, (ry_img - cy0) * scale_y - 1.0, zero_hw], dim=0
            ).unsqueeze(0)
            # Partial visibility mask covering valid in-bounds pixels (45%..85% of the reference frame).
            m_ang = float(torch.empty(()).uniform_(0.0, 2.0 * math.pi, generator=gen).item())
            m_thr = float(torch.empty(()).uniform_(-0.55, 0.25, generator=gen).item())
            m_proj = (gx * scale_x - 1.0) * math.cos(m_ang) + (gy * scale_y - 1.0) * math.sin(m_ang)
            in_bounds_ref = (rnx.abs() <= 1.0) & (rny.abs() <= 1.0)
            ref_mask = ((m_proj >= m_thr) & in_bounds_ref).to(torch.float32).view(1, 1, h, w)
            paired_refs.append(
                PairedRefTensor(
                    entity_id=1,
                    ref_rgb=ref_rgb,
                    ref_canonical_xyz=ref_canon,
                    ref_mask=ref_mask,
                )
            )

        # Sample per-sequence spatial regimes, homography / EWA parameters, guided filter, & cut.
        prec, stretched_mask, unobs_mask, mode_name = self._build_regime_masks(h, w, gen)
        use_exact_ewa = float(torch.rand((), generator=gen).item()) < self.ewa_mix_prob
        s_min = float(torch.empty(()).uniform_(0.25, 0.68, generator=gen).item())
        s_max = float(torch.empty(()).uniform_(0.72, 1.02, generator=gen).item())
        theta = float(torch.empty(()).uniform_(0.0, math.pi, generator=gen).item())
        out_rot = float(torch.empty(()).uniform_(-0.35, 0.35, generator=gen).item())
        persp_x = float(torch.empty(()).uniform_(-0.14, 0.14, generator=gen).item())
        persp_y = float(torch.empty(()).uniform_(-0.14, 0.14, generator=gen).item())

        gf_radius = int(torch.randint(3, 8, (1,), generator=gen).item())
        gf_eps = math.exp(float(torch.empty(()).uniform_(math.log(0.008), math.log(0.06), generator=gen).item()))
        base_tint = torch.empty((1, 3, 1, 1)).uniform_(0.92, 1.08, generator=gen)

        cut_frame = -1
        if self.seq_frames >= 3 and not self.deterministic and float(torch.rand((), generator=gen).item()) < 0.15:
            cut_frame = int(torch.randint(1, self.seq_frames, (1,), generator=gen).item())

        footage_alpha = (prec > 0.0).to(dtype=torch.float32)
        entity_id = torch.ones((1, 1, h, w), dtype=torch.long)
        mode_t = torch.tensor([MODE_TO_ID[mode_name]], dtype=torch.long)

        # For exact EWA branch, precompute the rotated anisotropy metric tensor once.
        aniso_ewa = torch.zeros((1, 3, h, w), dtype=torch.float32)
        obs_bool = prec > 0.0
        aniso_ewa[:, 0] = obs_bool[:, 0].to(torch.float32)
        aniso_ewa[:, 2] = obs_bool[:, 0].to(torch.float32)
        ct_e, st_e = math.cos(theta), math.sin(theta)
        lmin_e, lmax_e = s_min * s_min, s_max * s_max
        g11_e = lmin_e * ct_e * ct_e + lmax_e * st_e * st_e
        g12_e = (lmin_e - lmax_e) * ct_e * st_e
        g22_e = lmin_e * st_e * st_e + lmax_e * ct_e * ct_e
        sm2d = stretched_mask[:, 0]
        aniso_ewa[:, 0] = torch.where(sm2d, torch.full_like(aniso_ewa[:, 0], g11_e), aniso_ewa[:, 0])
        aniso_ewa[:, 1] = torch.where(sm2d, torch.full_like(aniso_ewa[:, 1], g12_e), aniso_ewa[:, 1])
        aniso_ewa[:, 2] = torch.where(sm2d, torch.full_like(aniso_ewa[:, 2], g22_e), aniso_ewa[:, 2])

        t_list = list(range(self.seq_frames)) if frame_indices is None else [int(ti) for ti in frame_indices]
        seq: list[dict[str, Any]] = []
        for t_idx in t_list:
            shift_x = float(t_idx) * dx_px
            shift_y = float(t_idx) * dy_px
            target_rgb = _extract_frame(shift_x, shift_y)  # [1, 3, H, W]

            # Edge-preserving Layer 1+2 proxy base (preserves sharp geometry/shadows, strips micro-texture).
            direct_rgb = torch.clamp(
                guided_filter_log_hdr(target_rgb, radius=gf_radius, eps=gf_eps) * base_tint,
                min=1e-4,
            )

            # Synthesize sub-Nyquist footage via projective homography resampling (70%) or exact EWA (30%).
            if bool(stretched_mask.any()):
                if use_exact_ewa:
                    aniso_f = aniso_ewa
                    gates_tmp = self.projector.build_gates(
                        prec, aniso_f, (h, w), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
                    )
                    degraded = (
                        self.projector.apply_ewa(target_rgb, gates_tmp["ewa_weights"], gates_tmp["gather_indices"])
                        if gates_tmp["has_sub_nyquist"]
                        else target_rgb.clone()
                    )
                else:
                    degraded, aniso_homog = synthesize_homography_footage(
                        target_rgb,
                        scale_min=s_min,
                        scale_max=s_max,
                        theta=theta,
                        out_rot=out_rot,
                        persp_x=persp_x,
                        persp_y=persp_y,
                        supersample=4,
                    )
                    # Blend homography metric strictly on stretched pixels, identity on well-sampled, 0 on unobs.
                    aniso_id = torch.zeros((1, 3, h, w), dtype=torch.float32)
                    aniso_id[:, 0] = obs_bool[:, 0].to(torch.float32)
                    aniso_id[:, 2] = obs_bool[:, 0].to(torch.float32)
                    aniso_f = torch.where(stretched_mask.expand_as(aniso_homog), aniso_homog, aniso_id)
                    gates_tmp = self.projector.build_gates(
                        prec, aniso_f, (h, w), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
                    )
                # Preserve exact target_rgb on hard-locked well-sampled pixels so E_obs == 0 holds identically.
                footage_rgb = torch.where(gates_tmp["sub_nyquist"].expand_as(target_rgb), degraded, target_rgb)
                footage_rgb = footage_rgb * footage_alpha
            else:
                aniso_f = torch.zeros((1, 3, h, w), dtype=torch.float32)
                aniso_f[:, 0] = obs_bool[:, 0].to(torch.float32)
                aniso_f[:, 2] = obs_bool[:, 0].to(torch.float32)
                footage_rgb = target_rgb * footage_alpha

            is_cut = (t_idx == 0) or (t_idx == cut_frame)
            motion_bwd = torch.zeros((1, 2, h, w), dtype=torch.float32)
            disocc = torch.zeros((1, 1, h, w), dtype=torch.float32)
            if not is_cut:
                # Frame t samples parent image at (x + t*dx, y + t*dy); the same surface point in
                # frame t-1 sits at x' = x + dx_px, y' = y + dy_px, matching warp_feature_backward(x + flow).
                motion_bwd[:, 0] = dx_px
                motion_bwd[:, 1] = dy_px
                # Exact newly entered border strip from camera motion (where x + dx_px falls outside [0, w-1]).
                sx = max(0, int(math.ceil(abs(dx_px))))
                sy = max(0, int(math.ceil(abs(dy_px))))
                if sx > 0:
                    if dx_px > 0.0:
                        disocc[:, :, :, -min(w, sx) :] = 1.0
                    else:
                        disocc[:, :, :, : min(w, sx)] = 1.0
                if sy > 0:
                    if dy_px > 0.0:
                        disocc[:, :, -min(h, sy) :, :] = 1.0
                    else:
                        disocc[:, :, : min(h, sy), :] = 1.0

            canonical_xyz = torch.stack(
                [(gx + shift_x) * scale_x - 1.0, (gy + shift_y) * scale_y - 1.0, zero_hw], dim=0
            ).unsqueeze(0)

            frame_dict: dict[str, Any] = {
                "direct_radiance": direct_rgb.to(dev),
                "target_rgb": target_rgb.to(dev),
                "footage_rgb": footage_rgb.to(dev),
                "footage_alpha": footage_alpha.to(dev),
                "precision": prec.to(dev),
                "anisotropy": aniso_f.to(dev),
                "motion_bwd": motion_bwd.to(dev),
                "disocclusion": disocc.to(dev),
                "canonical_xyz": canonical_xyz.to(dev),
                "entity_id": entity_id.to(dev),
                "_max_entity_id": 1,
                "paired_refs": [
                    PairedRefTensor(
                        entity_id=r.entity_id,
                        ref_rgb=r.ref_rgb.to(dev),
                        ref_canonical_xyz=r.ref_canonical_xyz.to(dev),
                        ref_mask=r.ref_mask.to(dev) if r.ref_mask is not None else None,
                    )
                    for r in paired_refs
                ],
                "mode_id": mode_t.to(dev),
                "continuity": "cut" if is_cut else "continuous",
                "preserve_threshold": 5.0,
                "y_obs_already_filtered": True,
                "role": "target",
                "is_true_hdr": is_true_hdr,
            }
            seq.append(frame_dict)
        return seq

    def __getitem__(self, idx: int) -> list[dict[str, Any]]:
        return self.sample_sequence(idx)

