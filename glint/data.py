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
import importlib
import math
import os
import re
import threading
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
        plate = tgt_b
        if mode_idx == MODE_TO_ID["harmonize"]:
            # The plate was filmed without the light, and where it is locked it stays so.
            light = (ind_diff + ind_spec).unsqueeze(0)
            plate = torch.clamp(tgt_b - light, min=0.01)
            tgt_b = torch.where(gates["hard_lock"], plate, plate + light)
        if gates["has_sub_nyquist"]:
            footage_rgb = proj.apply_ewa(plate, gates["ewa_weights"], gates["gather_indices"])
        else:
            footage_rgb = plate.clone()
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


LIGHT_PASSES = ("indirect_diffuse", "indirect_specular", "volume_radiance", "sss_radiance")
# How many channels these have, and what `pack_conditioning_tensors` takes them as where a frame
# does not say: no such light, a white surface, a material not known.
_WHERE_UNSAID = {**{light: (3, 0.0) for light in LIGHT_PASSES}, "albedo": (3, 1.0), "pbr": (4, 0.0)}


def _added_light(
    direct: torch.Tensor,
    canon_xy: torch.Tensor,
    *,
    ang: torch.Tensor,
    edge: torch.Tensor,
    gain: torch.Tensor,
) -> torch.Tensor:
    """Bounce light an engine adds to a plate: `direct` times a smooth ramp fixed to the surface.

    `canon_xy` is `[B,2,H,W]`, `ang` and `edge` are `[B,1,1,1]`, and `gain` is `[B,3,1,1]`, 0 on
    rows that get none.
    """
    along = canon_xy[:, 0:1] * torch.cos(ang) + canon_xy[:, 1:2] * torch.sin(ang)
    return direct * gain * torch.sigmoid(4.0 * (along - edge))


def _draw_added_light(gen: torch.Generator, mode_name: str) -> tuple[float, float, torch.Tensor]:
    """`(ang, edge, gain [3,1,1])` of `_added_light`; `gain` is 0 but in `harmonize`."""
    ang = float(torch.empty(()).uniform_(0.0, 2.0 * math.pi, generator=gen).item())
    edge = float(torch.empty(()).uniform_(-0.6, 0.6, generator=gen).item())
    gain = torch.empty((3, 1, 1)).uniform_(0.7, 1.3, generator=gen)
    gain = gain * float(torch.empty(()).uniform_(0.1, 0.9, generator=gen).item())
    return ang, edge, gain if mode_name == "harmonize" else torch.zeros_like(gain)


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
        "albedo",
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
        elif key in _WHERE_UNSAID and any(s.get(key) is not None for s in samples):
            # A sample without the pass has none of that light. Leaving the pass out would take it
            # from the samples that have it, whose targets are lit by it.
            channels, value = _WHERE_UNSAID[key]
            out[key] = torch.cat(
                [
                    s["direct_radiance"].new_full(
                        (s["direct_radiance"].shape[0], channels, *s["direct_radiance"].shape[-2:]), value
                    )
                    if s.get(key) is None
                    else s[key]
                    for s in samples
                ],
                dim=0,
            )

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

        bs_total = len(samples)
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
                        batch_idx=i,
                        batch_size=bs_total,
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


def effective_policy(stream_c: dict[str, Any]) -> dict[str, Any]:
    """A frame's policy with the settings Kerf carries for the model (`policy.extra`) beside its own.

    `PosteriorPolicy` in Kerf has no field for a setting only GLINT knows (`glint_nfe`,
    `y_obs_already_filtered`, ...): it can send one in `extra` alone.
    """
    policy = stream_c.get("policy") or {}
    return {**(policy.get("extra") or {}), **policy}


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

    def __init__(
        self, paths: list[str | Path], *, max_cached_files: int = 32, max_cache_bytes: int = 0
    ) -> None:
        """Keeps the last `max_cached_files` in memory, and more while they fit in `max_cache_bytes`."""
        self.paths = [Path(p) for p in paths]
        self.max_cached_files = max(1, int(max_cached_files))
        self.max_cache_bytes = max(0, int(max_cache_bytes))
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._cache_bytes = 0
        self._frames: dict[int, tuple[int, list[int]]] = {}
        self._verified: set[int] = set()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.paths)

    def _load_file(self, idx: int) -> dict[str, Any]:
        with self._lock:
            cached = self._cache.get(idx)
            if cached is not None:
                self._cache.move_to_end(idx)
                return cached
            already_verified = idx in self._verified

        raw = self.paths[idx].read_bytes()
        container = kpb2.parse(raw, expected_kind="file")
        if not already_verified:
            container.verify_hashes()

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

        ent_arr = loaded_arrays.get("entity_id")
        max_entity_id = int(ent_arr.max()) if (ent_arr is not None and ent_arr.size > 0) else 0

        # Pre-decode per-frame paired_refs once per cached file to avoid re-unpacking bytes every step.
        decoded_refs_cache: dict[tuple[str, str, str, int, int, int], PairedRefTensor] = {}
        frame_paired_refs: list[list[PairedRefTensor]] = []
        for t_i in range(n_frames):
            sc = stream_cs[t_i]
            refs_t: list[PairedRefTensor] = []
            for pref in sc.get("paired_refs") or []:
                rw, rh = int(pref["size"][0]), int(pref["size"][1])
                rgb_sha = str(pref.get("ref_rgb", ""))
                xyz_sha = str(pref.get("ref_canonical_xyz", ""))
                mask_sha = str(pref.get("ref_mask", "") or "")
                eid_val = int(pref.get("entity_id", 0))
                if rgb_sha not in ref_slices or xyz_sha not in ref_slices:
                    continue
                ckey = (rgb_sha, xyz_sha, mask_sha, rw, rh, eid_val)
                cached_ref = decoded_refs_cache.get(ckey)
                if cached_ref is None:
                    rgb_arr = kpb2.unpack_array("f16", ref_slices[rgb_sha][1], [1, rh, rw, 3]).astype(np.float32)
                    xyz_arr = kpb2.unpack_array("f32", ref_slices[xyz_sha][1], [1, rh, rw, 3]).astype(np.float32)
                    mask_t = None
                    if mask_sha and mask_sha in ref_slices:
                        m_arr = kpb2.unpack_array("u8", ref_slices[mask_sha][1], [1, rh, rw, 1])
                        mask_t = (
                            torch.from_numpy(m_arr.astype(np.float32) / 255.0)
                            .permute(0, 3, 1, 2)
                            .contiguous()
                        )
                    cached_ref = PairedRefTensor(
                        entity_id=eid_val,
                        ref_rgb=torch.from_numpy(rgb_arr).permute(0, 3, 1, 2).contiguous(),
                        ref_canonical_xyz=torch.from_numpy(xyz_arr).permute(0, 3, 1, 2).contiguous(),
                        ref_mask=mask_t,
                    )
                    decoded_refs_cache[ckey] = cached_ref
                refs_t.append(cached_ref)
            frame_paired_refs.append(refs_t)

        entry = {
            "manifest": manifest,
            "n_frames": n_frames,
            "size": (width, height),
            "stream_cs": stream_cs,
            "aniso_weighted": aniso_weighted,
            "ref_slices": ref_slices,
            "loaded_arrays": loaded_arrays,
            "frame_paired_refs": frame_paired_refs,
            "max_entity_id": max_entity_id,
            "bytes": len(raw),
        }
        with self._lock:
            self._verified.add(idx)
            if idx not in self._cache:
                self._cache_bytes += entry["bytes"]
            self._cache[idx] = entry
            while len(self._cache) > self.max_cached_files and self._cache_bytes > self.max_cache_bytes:
                self._cache_bytes -= self._cache.popitem(last=False)[1]["bytes"]
        return entry

    def _frames_of(self, idx: int) -> tuple[int, list[int]]:
        """How many frames a file has and which are targets, from its manifest and read once.

        A run draws tens of thousands of frames before its first step, too many to read the tensors
        for each.
        """
        known = self._frames.get(idx)
        if known is None:
            manifest = kpb2.read_manifest(self.paths[idx])
            n_frames, said = int(manifest["frames"]), manifest["stream_c"]
            targets = [
                t
                for t in range(n_frames)
                if str((said[t].get("extra") or {}).get("role", "target")).lower() != "anchor"
            ]
            known = self._frames[idx] = (n_frames, targets or list(range(n_frames)))
        return known

    def num_frames(self, idx: int) -> int:
        return self._frames_of(idx)[0]

    def target_frame_indices(self, idx: int) -> list[int]:
        return list(self._frames_of(idx)[1])

    def get_frame(self, idx: int, t: int) -> dict[str, Any]:
        info = self._load_file(idx)
        n_frames = info["n_frames"]
        t_idx = int(t) % max(1, n_frames)
        width, height = info["size"]
        sc = info["stream_cs"][t_idx]
        loaded_arrays = info["loaded_arrays"]

        def frame_tensor(name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
            arr = loaded_arrays.get(name)
            if arr is None:
                return None
            sl = np.ascontiguousarray(arr[t_idx : t_idx + 1])
            ten = torch.from_numpy(sl.astype(np.float32 if dtype.is_floating_point else np.int64))
            return ten.permute(0, 3, 1, 2).contiguous().to(dtype=dtype)

        policy = effective_policy(sc)
        mode = str(policy.get("mode", "forward"))
        role = (sc.get("extra") or {}).get("role")
        paired_refs = list(info["frame_paired_refs"][t_idx])

        precision_t = frame_tensor("precision")
        anisotropy_t = frame_tensor("anisotropy")
        if info["aniso_weighted"]:
            anisotropy_t = normalize_anisotropy_by_precision(anisotropy_t, precision_t)

        continuity = str((sc.get("clock") or {}).get("continuity", "continuous"))
        disocclusion = frame_tensor("disocclusion")
        if disocclusion is not None and continuity in ("cut", "seek"):
            # Kerf says all of such a frame is newly uncovered. The memory is dropped whole there
            # by `continuity`, and the net is told 0, as every other source of frames has it: else
            # files of one frame would teach it that everything is always new.
            disocclusion = torch.zeros_like(disocclusion)

        return {
            "direct_radiance": frame_tensor("direct_radiance"),
            "indirect_diffuse": frame_tensor("indirect_diffuse"),
            "indirect_specular": frame_tensor("indirect_specular"),
            "volume_radiance": frame_tensor("volume_radiance"),
            "sss_radiance": frame_tensor("sss_radiance"),
            "albedo": frame_tensor("albedo"),
            "target_rgb": frame_tensor("target_rgb"),
            "footage_rgb": frame_tensor("footage_rgb"),
            "footage_alpha": frame_tensor("footage_alpha"),
            "normals_cam": frame_tensor("normals_cam"),
            "depth": frame_tensor("depth"),
            "pbr": frame_tensor("pbr"),
            "precision": precision_t,
            "anisotropy": anisotropy_t,
            "motion_bwd": frame_tensor("motion_bwd"),
            "disocclusion": disocclusion,
            "canonical_xyz": frame_tensor("canonical_xyz"),
            "entity_id": frame_tensor("entity_id", dtype=torch.long),
            "_max_entity_id": info["max_entity_id"],
            "paired_refs": paired_refs,
            "mode_id": torch.tensor([MODE_TO_ID.get(mode, 0)], dtype=torch.long),
            "continuity": continuity,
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


_MODULE_LOCK = threading.Lock()


def _has_module(name: str) -> bool:
    """Whether `name` can be imported. It is imported here, by one thread at a time.

    While `cv2` loads it takes itself out of `sys.modules` and puts itself back, and another
    thread that asks for it then gets a `ValueError`. `warmup_cache` decodes in threads, and
    would take the picture for a broken one and leave it out of the training.
    """
    with _MODULE_LOCK:
        try:
            importlib.import_module(name)
        except ImportError:
            return False
        return True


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
    eps: float | torch.Tensor = 0.02,
) -> torch.Tensor:
    """Edge-preserving O(HW) Self-Guided Filter (He et al. 2013) in signed log-radiance space.

    Strips high-frequency surface micro-texture (`var << eps`) while keeping sharp structural
    and shadow edges (`var >> eps`), yielding a Layer 1+2-like shading proxy without Gaussian blur
    haloing or fake indirect-pass pollution. Supports scalar or per-batch `[B, 1, 1, 1]` `eps`.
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
    eps_t = torch.clamp(eps, min=1e-6) if isinstance(eps, torch.Tensor) else max(float(eps), 1e-6)
    a = var_u / (var_u + eps_t)
    b = (1.0 - a) * mean_u
    u_base = _box(a) * u + _box(b)
    return torch.clamp(LogRadianceCodec.decode(u_base), min=1e-4)


def prepare_homography_grids_batched(
    h: int,
    w: int,
    scale_min: torch.Tensor,
    scale_max: torch.Tensor,
    theta: torch.Tensor,
    out_rot: torch.Tensor,
    persp_x: torch.Tensor,
    persp_y: torch.Tensor,
    *,
    supersample: int = 4,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Precompute batched projective homography analytical pullback `G = J^T J` and sampling grids.

    Accepts 1D `[B]` parameter tensors on target device and returns:
      - `anisotropy`: `[B, 3, H, W]` exact analytical `(g11, g12, g22)`,
      - `grids_inv`:  `[B, K^2, H, W, 2]` sensor quadrature grids (`H^{-1}`),
      - `grid_fwd`:   `[B, H, W, 2]` reprojection grid (`H`),
      - `n_taps`:     `K^2`.
    """
    dev = scale_min.device
    b = int(scale_min.shape[0])
    cx = 0.5 * float(w - 1)
    cy = 0.5 * float(h - 1)

    ct, st = torch.cos(theta.float()), torch.sin(theta.float())
    cp, sp = torch.cos(out_rot.float()), torch.sin(out_rot.float())
    smin = scale_min.float()
    smax = scale_max.float()

    # A = R_out @ diag(smin, smax) @ R_neg, computed closed-form across B without tiny 2x2 loops.
    # R_neg = [[ct, st], [-st, ct]], R_out = [[cp, -sp], [sp, cp]]
    a00 = cp * smin * ct + sp * smax * st
    a01 = cp * smin * st - sp * smax * ct
    a10 = sp * smin * ct - cp * smax * st
    a11 = sp * smin * st + cp * smax * ct

    px = persp_x.float() / max(float(w), 1.0)
    py = persp_y.float() / max(float(h), 1.0)
    zeros = torch.zeros_like(px)
    ones = torch.ones_like(px)

    m_fwd = torch.stack(
        [
            torch.stack([a00, a01, zeros], dim=-1),
            torch.stack([a10, a11, zeros], dim=-1),
            torch.stack([px, py, ones], dim=-1),
        ],
        dim=1,
    )  # [B, 3, 3]
    m_inv = torch.linalg.inv(m_fwd)  # [B, 3, 3]

    ys = torch.arange(h, device=dev, dtype=torch.float32) - cy
    xs = torch.arange(w, device=dev, dtype=torch.float32) - cx
    yc, xc = torch.meshgrid(ys, xs, indexing="ij")
    xc_b = xc.unsqueeze(0)  # [1, H, W]
    yc_b = yc.unsqueeze(0)

    a00_v, a01_v = a00.view(b, 1, 1), a01.view(b, 1, 1)
    a10_v, a11_v = a10.view(b, 1, 1), a11.view(b, 1, 1)
    px_v, py_v = px.view(b, 1, 1), py.view(b, 1, 1)

    # 1. Forward map target -> anchor and exact analytical Jacobian J = d(u, v)/d(x, y).
    u_p = a00_v * xc_b + a01_v * yc_b
    v_p = a10_v * xc_b + a11_v * yc_b
    w_p = torch.clamp(px_v * xc_b + py_v * yc_b + 1.0, min=0.25)
    inv_w = 1.0 / w_p
    inv_w2 = inv_w * inv_w

    u_anchor = u_p * inv_w + cx
    v_anchor = v_p * inv_w + cy

    j00 = (a00_v * w_p - u_p * px_v) * inv_w2
    j01 = (a01_v * w_p - u_p * py_v) * inv_w2
    j10 = (a10_v * w_p - v_p * px_v) * inv_w2
    j11 = (a11_v * w_p - v_p * py_v) * inv_w2

    g11 = j00 * j00 + j10 * j10
    g12 = j00 * j01 + j10 * j11
    g22 = j01 * j01 + j11 * j11
    anisotropy = torch.stack([g11, g12, g22], dim=1).to(dtype=dtype)  # [B, 3, H, W]

    nx_f = (2.0 * (u_anchor + 0.5) / max(1, w)) - 1.0
    ny_f = (2.0 * (v_anchor + 0.5) / max(1, h)) - 1.0
    grid_fwd = torch.stack([nx_f, ny_f], dim=-1).to(dtype=dtype)  # [B, H, W, 2]

    # 2. Vectorized K x K sub-pixel sensor quadrature grids [B, K^2, H, W, 2].
    k_ss = max(1, int(supersample))
    offs = (torch.arange(k_ss, device=dev, dtype=torch.float32) + 0.5) / float(k_ss) - 0.5
    du_g, dv_g = torch.meshgrid(offs, offs, indexing="ij")
    du = du_g.reshape(1, -1, 1, 1)  # [1, Taps, 1, 1]
    dv = dv_g.reshape(1, -1, 1, 1)
    n_taps = int(du.shape[1])

    uc = xc.view(1, 1, h, w) + du  # [1, Taps, H, W]
    vc = yc.view(1, 1, h, w) + dv
    mi00, mi01, mi02 = m_inv[:, 0, 0].view(b, 1, 1, 1), m_inv[:, 0, 1].view(b, 1, 1, 1), m_inv[:, 0, 2].view(b, 1, 1, 1)
    mi10, mi11, mi12 = m_inv[:, 1, 0].view(b, 1, 1, 1), m_inv[:, 1, 1].view(b, 1, 1, 1), m_inv[:, 1, 2].view(b, 1, 1, 1)
    mi20, mi21, mi22 = m_inv[:, 2, 0].view(b, 1, 1, 1), m_inv[:, 2, 1].view(b, 1, 1, 1), m_inv[:, 2, 2].view(b, 1, 1, 1)

    tx_p = mi00 * uc + mi01 * vc + mi02
    ty_p = mi10 * uc + mi11 * vc + mi12
    tw_p = torch.clamp(mi20 * uc + mi21 * vc + mi22, min=0.25)
    src_x = tx_p / tw_p + cx
    src_y = ty_p / tw_p + cy
    nx_i = (2.0 * (src_x + 0.5) / max(1, w)) - 1.0
    ny_i = (2.0 * (src_y + 0.5) / max(1, h)) - 1.0
    grids_inv = torch.stack([nx_i, ny_i], dim=-1).to(dtype=dtype)  # [B, Taps, H, W, 2]
    return anisotropy, grids_inv, grid_fwd, n_taps


def apply_homography_grids_batched(
    target_rgb: torch.Tensor,
    grids_inv: torch.Tensor,
    grid_fwd: torch.Tensor,
    n_taps: int,
) -> torch.Tensor:
    """Apply precomputed batched supersampled homography capture & reprojection on `[B, 3, H, W]`."""
    b, c, h, w = target_rgb.shape
    # Chunk tap dimension when B * n_taps is large so peak VRAM stays tiny (~100 MB) while launching 1-4 kernels.
    tap_chunk = max(1, min(n_taps, max(1, 128 // max(1, b))))
    anchor_acc = torch.zeros_like(target_rgb)
    for t0 in range(0, n_taps, tap_chunk):
        t1 = min(n_taps, t0 + tap_chunk)
        k_cur = t1 - t0
        tgt_exp = target_rgb.unsqueeze(1).expand(b, k_cur, c, h, w).reshape(b * k_cur, c, h, w)
        g_cur = grids_inv[:, t0:t1].reshape(b * k_cur, h, w, 2)
        sampled = F.grid_sample(tgt_exp, g_cur, mode="bilinear", padding_mode="border", align_corners=False)
        anchor_acc = anchor_acc + sampled.view(b, k_cur, c, h, w).sum(dim=1)
    anchor_img = anchor_acc / float(n_taps)
    footage_rgb = F.grid_sample(
        anchor_img, grid_fwd, mode="bilinear", padding_mode="border", align_corners=False
    )
    return torch.clamp(footage_rgb, min=0.0)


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
    b, _, h, w = target_rgb.shape
    dev, dt = target_rgb.device, target_rgb.dtype
    anisotropy, grids_inv, grid_fwd, n_taps = prepare_homography_grids_batched(
        h,
        w,
        torch.full((b,), float(scale_min), device=dev, dtype=torch.float32),
        torch.full((b,), float(scale_max), device=dev, dtype=torch.float32),
        torch.full((b,), float(theta), device=dev, dtype=torch.float32),
        torch.full((b,), float(out_rot), device=dev, dtype=torch.float32),
        torch.full((b,), float(persp_x), device=dev, dtype=torch.float32),
        torch.full((b,), float(persp_y), device=dev, dtype=torch.float32),
        supersample=supersample,
        dtype=dt,
    )
    footage_rgb = apply_homography_grids_batched(target_rgb, grids_inv, grid_fwd, n_taps)
    return footage_rgb, anisotropy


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
    5. **High-Throughput GPU Synthesis Mode**: Keeps a thread-safe 4 GiB FP16 RAM cache (zero LRU
       thrashing on Kaggle's 30 GiB RAM), precomputes static `med_lum`, slices compact sub-crops
       before FP32/EV work, and runs batched physics synthesis directly on CUDA via
       `prepare_raw_batch_cpu` + `synthesize_batch_on_device`.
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
        max_cache_bytes: int = 4 * 1024 * 1024 * 1024,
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

        # Thread-safe byte-bounded FP16 LRU cache storing (ten_f16, is_hdr, nbytes, med_lum).
        self._cache: OrderedDict[int, tuple[torch.Tensor, bool, int, float]] = OrderedDict()
        self._cache_bytes = 0
        self._bad_indices: set[int] = set()
        self._lock = threading.Lock()
        self._grid_cache: dict[tuple[int, int, torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def __len__(self) -> int:
        return len(self.paths)

    @staticmethod
    def _estimate_med_lum(ten_f32: torch.Tensor) -> float:
        """Compute static scene median luminance once on image load (strided for large 2K frames)."""
        _, ih, iw = ten_f32.shape
        stride = 2 if min(ih, iw) >= 512 else 1
        sub = ten_f32[:, ::stride, ::stride]
        lum = 0.2126 * sub[0] + 0.7152 * sub[1] + 0.0722 * sub[2]
        return max(0.02, min(50.0, float(torch.median(lum).item())))

    def _load_cached_f16(self, idx: int) -> tuple[torch.Tensor, bool, float]:
        """Thread-safe FP16 cached image lookup returning `(img_f16 [3,H,W], is_true_hdr, med_lum)`."""
        n = len(self.paths)
        for attempt in range(min(n, 8)):
            cand = (idx + attempt) % n
            with self._lock:
                if cand in self._bad_indices:
                    continue
                cached = self._cache.get(cand)
                if cached is not None:
                    self._cache.move_to_end(cand)
                    return cached[0], cached[1], cached[3]
            try:
                ten, is_hdr = load_linear_hdr_image(
                    self.paths[cand], max_short_side=self.max_short_side
                )
            except Exception:
                with self._lock:
                    self._bad_indices.add(cand)
                continue
            med_lum = self._estimate_med_lum(ten)
            ten_f16 = ten.to(dtype=torch.float16)
            nbytes = int(ten_f16.numel() * ten_f16.element_size())
            if nbytes <= self.max_cache_bytes:
                with self._lock:
                    if cand not in self._cache:
                        while self._cache and (self._cache_bytes + nbytes > self.max_cache_bytes):
                            _, evicted = self._cache.popitem(last=False)
                            self._cache_bytes -= evicted[2]
                        self._cache[cand] = (ten_f16, is_hdr, nbytes, med_lum)
                        self._cache_bytes += nbytes
            return ten_f16, is_hdr, med_lum
        raise RuntimeError(f"Failed to decode any valid image from {len(self.paths)} paths")

    def _load_cached(self, idx: int) -> tuple[torch.Tensor, bool]:
        ten_f16, is_hdr, _ = self._load_cached_f16(idx)
        return ten_f16.float(), is_hdr

    def warmup_cache(self, max_workers: int = 4) -> int:
        """Pre-decode images into RAM cache concurrently, and return how many can be decoded."""
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            futs = [pool.submit(self._load_cached_f16, i) for i in range(len(self.paths))]
            for fut in futs:
                try:
                    fut.result()
                except Exception:
                    pass
        # An index whose picture is broken is answered with another's, so answers are not counted.
        return len(self.paths) - len(self._bad_indices)

    def _pick_image_index(self, gen: torch.Generator, seq_index: int) -> int:
        if self.deterministic:
            return int(seq_index) % len(self.paths)
        u = float(torch.rand((), generator=gen).item())
        for idx, cw in enumerate(self._cum_weights):
            if u <= cw:
                return idx
        return len(self.paths) - 1

    def _sub_canvas_margin(self) -> tuple[int, int]:
        """Return `(max_pan, pad_m)` where `pad_m` covers camera pan AND rotated/zoomed `paired_ref`."""
        h, w = self.height, self.width
        max_pan = max(4, min(18, min(h, w) // 6))
        ref_margin = int(math.ceil(0.22 * max(h, w))) + max_pan // 2
        pad_m = max(max_pan, ref_margin)
        return max_pan, pad_m

    def _slice_sub_canvas_f16(
        self, img_f16: torch.Tensor, gen: torch.Generator
    ) -> tuple[torch.Tensor, int, int]:
        """Slice a fixed-size `[3, H + 2*pad_m, W + 2*pad_m]` FP16 sub-canvas BEFORE FP32/EV work.

        Cuts memory traffic by ~15-30x relative to processing full 1024x2048 2K HDRIs on CPU.
        """
        h, w = self.height, self.width
        max_pan, pad_m = self._sub_canvas_margin()
        sub_h = h + 2 * pad_m
        sub_w = w + 2 * pad_m
        _, ih, iw = img_f16.shape

        if ih < sub_h or iw < sub_w:
            sc = max(float(sub_h) / max(1, ih), float(sub_w) / max(1, iw))
            nh = max(sub_h, int(math.ceil(ih * sc)))
            nw = max(sub_w, int(math.ceil(iw * sc)))
            up = F.interpolate(
                img_f16.float().unsqueeze(0),
                size=(nh, nw),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).to(dtype=torch.float16)
            img_src = up
            ih, iw = nh, nw
        else:
            img_src = img_f16

        x0_max = max(1, iw - sub_w + 1)
        y0_max = max(1, ih - sub_h + 1)
        # On 2:1 equirectangular panoramas, avoid polar zenith/nadir distortion bands (top/bottom 12%).
        y_lo = 0
        y_hi_excl = y0_max
        if iw >= int(1.8 * ih) and ih > sub_h:
            pole_pad = int(0.12 * ih)
            cand_hi = ih - pole_pad - sub_h + 1
            if cand_hi > pole_pad:
                y_lo = pole_pad
                y_hi_excl = cand_hi

        def _draw_xy() -> tuple[int, int]:
            rx = int(torch.randint(0, x0_max, (1,), generator=gen).item())
            ry = int(torch.randint(y_lo, y_hi_excl, (1,), generator=gen).item())
            return ry, rx

        if not self.deterministic and (x0_max > 1 or (y_hi_excl - y_lo) > 1):
            # 80%: pick richest-detail crop out of 3 candidates; 20%: keep uniform crop for flat-sky calibration.
            pick_detail = float(torch.rand((), generator=gen).item()) < 0.80
            if pick_detail:
                best_y, best_x = _draw_xy()
                best_score = -1.0
                for c_i in range(3):
                    cy, cx = (best_y, best_x) if c_i == 0 else _draw_xy()
                    patch = img_src[:, cy : cy + sub_h : 4, cx : cx + sub_w : 4].float()
                    lum = torch.log1p(torch.clamp(patch.mean(dim=0), min=0.0))
                    score = 0.0
                    if lum.shape[-1] > 1:
                        score += float((lum[:, 1:] - lum[:, :-1]).abs().mean().item())
                    if lum.shape[-2] > 1:
                        score += float((lum[1:, :] - lum[:-1, :]).abs().mean().item())
                    if score > best_score:
                        best_score = score
                        best_y, best_x = cy, cx
                y0, x0 = best_y, best_x
            else:
                y0, x0 = _draw_xy()
        else:
            y0, x0 = _draw_xy()
        sub = img_src[:, y0 : y0 + sub_h, x0 : x0 + sub_w].contiguous()
        return sub, max_pan, pad_m

    def _get_hw_grid(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (self.height, self.width, device)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        ys = torch.arange(self.height, device=device, dtype=torch.float32)
        xs = torch.arange(self.width, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        zero_hw = torch.zeros_like(gx)
        if len(self._grid_cache) < 8:
            self._grid_cache[key] = (gy, gx, zero_hw)
        return gy, gx, zero_hw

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

    def prepare_raw_batch_cpu(
        self,
        seq_indices: list[int],
        *,
        frame_indices_per_item: list[list[int]] | None = None,
        pin_memory: bool = False,
    ) -> dict[str, Any]:
        """Ultra-lightweight CPU batch prep: slices FP16 sub-crops + RNG metadata (~1ms for B=16).

        Designed to run in a background prefetcher thread while the GPU executes the current step,
        then hand off to `synthesize_batch_on_device()` for 100% batched CUDA physics synthesis.
        """
        b = len(seq_indices)
        h, w = self.height, self.width
        max_pan, pad_m = self._sub_canvas_margin()
        max_step = max(1, self.seq_frames - 1)

        sub_imgs: list[torch.Tensor] = []
        precs: list[torch.Tensor] = []
        stretched_masks: list[torch.Tensor] = []
        is_hdr_l: list[bool] = []
        med_lum_l: list[float] = []
        hi_gain_l: list[float] = []
        ev_scale_l: list[float] = []
        wb_gain_l: list[torch.Tensor] = []
        flip_h_l: list[bool] = []
        flip_v_l: list[bool] = []
        dx_l: list[float] = []
        dy_l: list[float] = []
        has_ref_l: list[bool] = []
        ref_shift_x_l: list[float] = []
        ref_shift_y_l: list[float] = []
        ref_ang_l: list[float] = []
        ref_zoom_l: list[float] = []
        ref_relight_l: list[torch.Tensor] = []
        m_ang_l: list[float] = []
        m_thr_l: list[float] = []
        use_ewa_l: list[bool] = []
        s_min_l: list[float] = []
        s_max_l: list[float] = []
        theta_l: list[float] = []
        out_rot_l: list[float] = []
        persp_x_l: list[float] = []
        persp_y_l: list[float] = []
        gf_radius_l: list[int] = []
        gf_eps_l: list[float] = []
        base_tint_l: list[torch.Tensor] = []
        light_ang_l: list[float] = []
        light_edge_l: list[float] = []
        light_gain_l: list[torch.Tensor] = []
        cut_frame_l: list[int] = []
        mode_id_l: list[int] = []
        f_idx_rows: list[list[int]] = []

        for bi, seq_idx in enumerate(seq_indices):
            gen = torch.Generator().manual_seed(self.seed * 1009 + int(seq_idx) * 7919 + 17)
            img_idx = self._pick_image_index(gen, seq_idx)
            img_f16, is_true_hdr, med_lum = self._load_cached_f16(img_idx)
            sub_f16, _, _ = self._slice_sub_canvas_f16(img_f16, gen)
            sub_imgs.append(sub_f16)

            is_hdr_l.append(is_true_hdr)
            med_lum_l.append(med_lum)
            hi_gain = (
                1.0
                if is_true_hdr
                else math.exp(float(torch.empty(()).uniform_(math.log(0.5), math.log(12.0), generator=gen).item()))
            )
            hi_gain_l.append(hi_gain)
            delta_ev = float(torch.empty(()).uniform_(-2.5, 4.5, generator=gen).item())
            target_med = 0.18 * (2.0**delta_ev)
            ev_scale_l.append(target_med / max(med_lum, 0.02))
            wb_gain_l.append(torch.empty((3, 1, 1)).uniform_(0.90, 1.10, generator=gen))
            flip_h_l.append(float(torch.rand((), generator=gen).item()) < 0.5)
            flip_v_l.append(float(torch.rand((), generator=gen).item()) < 0.25)

            dx_px = float(torch.empty(()).uniform_(-3.5, 3.5, generator=gen).item())
            dy_px = float(torch.empty(()).uniform_(-2.5, 2.5, generator=gen).item())
            dx_px = max(-float(max_pan) / max_step, min(float(max_pan) / max_step, dx_px))
            dy_px = max(-float(max_pan) / max_step, min(float(max_pan) / max_step, dy_px))
            dx_l.append(dx_px)
            dy_l.append(dy_px)

            has_ref = float(torch.rand((), generator=gen).item()) < 0.75
            has_ref_l.append(has_ref)
            if has_ref:
                ref_shift_x_l.append(float(torch.empty(()).uniform_(-0.5 * max_pan, 0.5 * max_pan, generator=gen).item()))
                ref_shift_y_l.append(float(torch.empty(()).uniform_(-0.5 * max_pan, 0.5 * max_pan, generator=gen).item()))
                ref_ang_l.append(float(torch.empty(()).uniform_(-0.22, 0.22, generator=gen).item()))
                ref_zoom_l.append(float(torch.empty(()).uniform_(0.88, 1.14, generator=gen).item()))
                ref_relight_l.append(torch.empty((3, 1, 1)).uniform_(0.72, 1.35, generator=gen))
                m_ang_l.append(float(torch.empty(()).uniform_(0.0, 2.0 * math.pi, generator=gen).item()))
                m_thr_l.append(float(torch.empty(()).uniform_(-0.55, 0.25, generator=gen).item()))
            else:
                ref_shift_x_l.append(0.0)
                ref_shift_y_l.append(0.0)
                ref_ang_l.append(0.0)
                ref_zoom_l.append(1.0)
                ref_relight_l.append(torch.ones((3, 1, 1)))
                m_ang_l.append(0.0)
                m_thr_l.append(0.0)

            prec, stretched_mask, _, mode_name = self._build_regime_masks(h, w, gen)
            precs.append(prec)
            stretched_masks.append(stretched_mask)
            mode_id_l.append(MODE_TO_ID[mode_name])

            use_ewa_l.append(float(torch.rand((), generator=gen).item()) < self.ewa_mix_prob)
            s_min_l.append(float(torch.empty(()).uniform_(0.25, 0.68, generator=gen).item()))
            s_max_l.append(float(torch.empty(()).uniform_(0.72, 1.02, generator=gen).item()))
            theta_l.append(float(torch.empty(()).uniform_(0.0, math.pi, generator=gen).item()))
            out_rot_l.append(float(torch.empty(()).uniform_(-0.35, 0.35, generator=gen).item()))
            persp_x_l.append(float(torch.empty(()).uniform_(-0.14, 0.14, generator=gen).item()))
            persp_y_l.append(float(torch.empty(()).uniform_(-0.14, 0.14, generator=gen).item()))

            gf_radius_l.append(int(torch.randint(3, 8, (1,), generator=gen).item()))
            gf_eps_l.append(
                math.exp(float(torch.empty(()).uniform_(math.log(0.008), math.log(0.06), generator=gen).item()))
            )
            base_tint_l.append(torch.empty((3, 1, 1)).uniform_(0.92, 1.08, generator=gen))

            cut_f = -1
            if self.seq_frames >= 3 and not self.deterministic and float(torch.rand((), generator=gen).item()) < 0.15:
                cut_f = int(torch.randint(1, self.seq_frames, (1,), generator=gen).item())
            cut_frame_l.append(cut_f)

            l_ang, l_edge, l_gain = _draw_added_light(gen, mode_name)
            light_ang_l.append(l_ang)
            light_edge_l.append(l_edge)
            light_gain_l.append(l_gain)

            if frame_indices_per_item is not None:
                f_idx_rows.append([int(ti) for ti in frame_indices_per_item[bi]])
            else:
                f_idx_rows.append(list(range(self.seq_frames)))

        n_t = len(f_idx_rows[0])
        continuities_per_t: list[list[str]] = []
        is_cut_per_t: list[list[bool]] = []
        for ti in range(n_t):
            c_row: list[str] = []
            cut_row: list[bool] = []
            for bi in range(b):
                t_val = f_idx_rows[bi][ti]
                ic = (t_val == 0) or (t_val == cut_frame_l[bi])
                cut_row.append(ic)
                c_row.append("cut" if ic else "continuous")
            continuities_per_t.append(c_row)
            is_cut_per_t.append(cut_row)

        raw: dict[str, Any] = {
            "sub_imgs": torch.stack(sub_imgs, dim=0),  # [B, 3, H_sub, W_sub] FP16
            "prec": torch.cat(precs, dim=0),  # [B, 1, H, W] FP32
            "stretched_mask": torch.cat(stretched_masks, dim=0),  # [B, 1, H, W] bool
            "is_true_hdr": torch.tensor(is_hdr_l, dtype=torch.bool),
            "hi_gain": torch.tensor(hi_gain_l, dtype=torch.float32),
            "ev_scale": torch.tensor(ev_scale_l, dtype=torch.float32),
            "wb_gain": torch.stack(wb_gain_l, dim=0),  # [B, 3, 1, 1]
            "flip_h": torch.tensor(flip_h_l, dtype=torch.bool),
            "flip_v": torch.tensor(flip_v_l, dtype=torch.bool),
            "dx_px": torch.tensor(dx_l, dtype=torch.float32),
            "dy_px": torch.tensor(dy_l, dtype=torch.float32),
            "dx_list": dx_l,
            "dy_list": dy_l,
            "has_ref_list": has_ref_l,
            "ref_shift_x": torch.tensor(ref_shift_x_l, dtype=torch.float32),
            "ref_shift_y": torch.tensor(ref_shift_y_l, dtype=torch.float32),
            "ref_ang": torch.tensor(ref_ang_l, dtype=torch.float32),
            "ref_zoom": torch.tensor(ref_zoom_l, dtype=torch.float32),
            "ref_relight": torch.stack(ref_relight_l, dim=0),  # [B, 3, 1, 1]
            "m_ang": torch.tensor(m_ang_l, dtype=torch.float32),
            "m_thr": torch.tensor(m_thr_l, dtype=torch.float32),
            "use_exact_ewa": torch.tensor(use_ewa_l, dtype=torch.bool),
            "s_min": torch.tensor(s_min_l, dtype=torch.float32),
            "s_max": torch.tensor(s_max_l, dtype=torch.float32),
            "theta": torch.tensor(theta_l, dtype=torch.float32),
            "out_rot": torch.tensor(out_rot_l, dtype=torch.float32),
            "persp_x": torch.tensor(persp_x_l, dtype=torch.float32),
            "persp_y": torch.tensor(persp_y_l, dtype=torch.float32),
            "gf_radius_list": gf_radius_l,
            "gf_eps": torch.tensor(gf_eps_l, dtype=torch.float32).view(b, 1, 1, 1),
            "base_tint": torch.stack(base_tint_l, dim=0),  # [B, 3, 1, 1]
            "light_ang": torch.tensor(light_ang_l, dtype=torch.float32).view(b, 1, 1, 1),
            "light_edge": torch.tensor(light_edge_l, dtype=torch.float32).view(b, 1, 1, 1),
            "light_gain": torch.stack(light_gain_l, dim=0),  # [B, 3, 1, 1]
            "mode_id": torch.tensor(mode_id_l, dtype=torch.long),
            "frame_indices": torch.tensor(f_idx_rows, dtype=torch.float32),  # [B, T]
            "continuities_per_t": continuities_per_t,
            "is_cut_per_t": is_cut_per_t,
            "any_light": MODE_TO_ID["harmonize"] in mode_id_l,
            "pad_m": pad_m,
            "n_t": n_t,
        }
        if pin_memory and torch.cuda.is_available():
            for k, v in raw.items():
                if isinstance(v, torch.Tensor):
                    raw[k] = v.pin_memory()
        return raw

    @torch.no_grad()
    def synthesize_batch_on_device(
        self,
        raw: dict[str, Any],
        device: torch.device | str,
        projector: MetricNyquistOrthogonalProjector | None = None,
        *,
        allow_sync: bool = False,
    ) -> list[dict[str, Any]]:
        """Execute 100% batched GPU physics synthesis (EV, guided filter, 16-tap homography, EWA, refs).

        Returns `list[dict]` (length `T`) of collated device-resident frame batches with precomputed
        `_gates` and GPU-resident `paired_refs` (eliminating CPU synthesis and duplicate `build_gates`).
        """
        dev = torch.device(device)
        proj = projector or self.projector
        nb = dev.type == "cuda"
        h, w = self.height, self.width
        pad_m = int(raw["pad_m"])
        n_t = int(raw["n_t"])

        sub_imgs = raw["sub_imgs"].to(dev, dtype=torch.float32, non_blocking=nb)  # [B, 3, Hs, Ws]
        b, _, ih, iw = sub_imgs.shape
        is_hdr = raw["is_true_hdr"].to(dev, non_blocking=nb).view(b, 1, 1, 1)
        hi_gain = raw["hi_gain"].to(dev, non_blocking=nb).view(b, 1, 1, 1)
        ev_scale = raw["ev_scale"].to(dev, non_blocking=nb).view(b, 1, 1, 1)
        wb_gain = raw["wb_gain"].to(dev, non_blocking=nb)

        # 1. C^1 SDR highlight expansion + exposure-equivariant HDR scaling + random SE(2) flips on GPU.
        excess = torch.clamp((sub_imgs - 0.80) / 0.20, min=0.0)
        expanded = torch.clamp(sub_imgs + hi_gain * (excess * excess), min=0.0)
        img_lin = torch.where(is_hdr, sub_imgs, expanded)
        img_hdr = torch.clamp(img_lin * ev_scale * wb_gain, min=1e-4, max=2500.0)

        flip_h = raw["flip_h"].to(dev, non_blocking=nb).view(b, 1, 1, 1)
        flip_v = raw["flip_v"].to(dev, non_blocking=nb).view(b, 1, 1, 1)
        img_hdr = torch.where(flip_h, torch.flip(img_hdr, dims=(-1,)), img_hdr)
        img_hdr = torch.where(flip_v, torch.flip(img_hdr, dims=(-2,)), img_hdr)

        gy, gx, zero_hw = self._get_hw_grid(dev)
        scale_x = 2.0 / max(1.0, float(w - 1))
        scale_y = 2.0 / max(1.0, float(h - 1))

        # 2. Batched cross-view + relit paired_refs on GPU (ONE F.grid_sample for entire batch!).
        has_ref_list: list[bool] = raw["has_ref_list"]
        paired_refs: list[PairedRefTensor] = []
        if any(has_ref_list):
            ref_ang = raw["ref_ang"].to(dev, non_blocking=nb).view(b, 1, 1)
            ref_zoom = raw["ref_zoom"].to(dev, non_blocking=nb).view(b, 1, 1)
            rc = torch.cos(ref_ang) * ref_zoom
            rs = torch.sin(ref_ang) * ref_zoom
            xc_r = (gx - 0.5 * (w - 1)).unsqueeze(0)
            yc_r = (gy - 0.5 * (h - 1)).unsqueeze(0)
            rx_img = pad_m + 0.5 * (w - 1) + rc * xc_r - rs * yc_r + raw["ref_shift_x"].to(dev, non_blocking=nb).view(b, 1, 1)
            ry_img = pad_m + 0.5 * (h - 1) + rs * xc_r + rc * yc_r + raw["ref_shift_y"].to(dev, non_blocking=nb).view(b, 1, 1)
            rnx = (2.0 * (rx_img + 0.5) / max(1, iw)) - 1.0
            rny = (2.0 * (ry_img + 0.5) / max(1, ih)) - 1.0
            rgrid = torch.stack([rnx, rny], dim=-1)
            ref_rgb_raw = F.grid_sample(
                img_hdr, rgrid, mode="bilinear", padding_mode="border", align_corners=False
            )
            ref_relight = raw["ref_relight"].to(dev, non_blocking=nb)
            ref_rgb_all = torch.clamp(ref_rgb_raw * ref_relight, min=1e-4, max=2500.0)
            ref_canon_all = torch.stack(
                [
                    (rx_img - pad_m) * scale_x - 1.0,
                    (ry_img - pad_m) * scale_y - 1.0,
                    zero_hw.unsqueeze(0).expand(b, -1, -1),
                ],
                dim=1,
            )
            m_ang = raw["m_ang"].to(dev, non_blocking=nb).view(b, 1, 1)
            m_thr = raw["m_thr"].to(dev, non_blocking=nb).view(b, 1, 1)
            m_proj = (gx.unsqueeze(0) * scale_x - 1.0) * torch.cos(m_ang) + (
                gy.unsqueeze(0) * scale_y - 1.0
            ) * torch.sin(m_ang)
            in_bounds_ref = (rnx.abs() <= 1.0) & (rny.abs() <= 1.0)
            ref_mask_all = ((m_proj >= m_thr) & in_bounds_ref).to(torch.float32).unsqueeze(1)

            for bi, active_ref in enumerate(has_ref_list):
                if active_ref:
                    paired_refs.append(
                        PairedRefTensor(
                            entity_id=1 + bi * 16,
                            ref_rgb=ref_rgb_all[bi : bi + 1],
                            ref_canonical_xyz=ref_canon_all[bi : bi + 1],
                            ref_mask=ref_mask_all[bi : bi + 1],
                            batch_idx=bi,
                            batch_size=b,
                        )
                    )

        # 3. Frame-invariant regimes, homography grids, anisotropy, and Metric-Nyquist gates (ONCE per batch!).
        prec = raw["prec"].to(dev, non_blocking=nb)
        stretched_mask = raw["stretched_mask"].to(dev, non_blocking=nb)
        obs_bool = prec > 0.0
        footage_alpha = obs_bool.to(dtype=torch.float32)

        s_min = raw["s_min"].to(dev, non_blocking=nb)
        s_max = raw["s_max"].to(dev, non_blocking=nb)
        theta = raw["theta"].to(dev, non_blocking=nb)
        out_rot = raw["out_rot"].to(dev, non_blocking=nb)
        persp_x = raw["persp_x"].to(dev, non_blocking=nb)
        persp_y = raw["persp_y"].to(dev, non_blocking=nb)
        use_exact_ewa = raw["use_exact_ewa"].to(dev, non_blocking=nb).view(b, 1, 1, 1)

        aniso_homog, grids_inv, grid_fwd, n_taps = prepare_homography_grids_batched(
            h, w, s_min, s_max, theta, out_rot, persp_x, persp_y, supersample=4, dtype=torch.float32
        )

        # Exact-EWA rotated anisotropy tensor [B, 3, H, W]
        ct_e, st_e = torch.cos(theta).view(b, 1, 1), torch.sin(theta).view(b, 1, 1)
        lmin_e = (s_min * s_min).view(b, 1, 1)
        lmax_e = (s_max * s_max).view(b, 1, 1)
        g11_e = lmin_e * ct_e * ct_e + lmax_e * st_e * st_e
        g12_e = (lmin_e - lmax_e) * ct_e * st_e
        g22_e = lmin_e * st_e * st_e + lmax_e * ct_e * ct_e
        aniso_ewa_vals = torch.stack([g11_e, g12_e, g22_e], dim=1).expand(b, 3, h, w)

        obs_f = obs_bool[:, 0].to(torch.float32)
        aniso_id = torch.stack([obs_f, torch.zeros_like(obs_f), obs_f], dim=1)
        aniso_sub = torch.where(use_exact_ewa, aniso_ewa_vals, aniso_homog)
        aniso_f = torch.where(stretched_mask.expand(b, 3, h, w), aniso_sub, aniso_id)

        gates = proj.build_gates(
            prec,
            aniso_f,
            (h, w),
            b,
            dev,
            torch.float32,
            preserve_threshold=5.0,
            use_nyquist=True,
            allow_sync=allow_sync,
        )

        # Disjoint entity IDs matching `paired_refs` (1 + bi * 16)
        entity_id = (
            torch.arange(b, device=dev, dtype=torch.long).mul(16).add(1).view(b, 1, 1, 1).expand(b, 1, h, w).contiguous()
        )
        mode_id = raw["mode_id"].to(dev, non_blocking=nb)
        dx_px = raw["dx_px"].to(dev, non_blocking=nb)
        dy_px = raw["dy_px"].to(dev, non_blocking=nb)
        dx_list: list[float] = raw["dx_list"]
        dy_list: list[float] = raw["dy_list"]
        gf_radius_list: list[int] = raw["gf_radius_list"]
        gf_eps = raw["gf_eps"].to(dev, non_blocking=nb)
        base_tint = raw["base_tint"].to(dev, non_blocking=nb)
        light_at = {k: raw[f"light_{k}"].to(dev, non_blocking=nb) for k in ("ang", "edge", "gain")}
        frame_indices = raw["frame_indices"].to(dev, non_blocking=nb)  # [B, T]

        # Group batch indices by guided-filter radius (at most 5 tiny buckets 3..7).
        rad_groups: dict[int, list[int]] = {}
        for bi, rv in enumerate(gf_radius_list):
            rad_groups.setdefault(rv, []).append(bi)

        out_frames: list[dict[str, Any]] = []
        sub_mask3 = gates["sub_nyquist"].expand(b, 3, h, w)
        for ti in range(n_t):
            t_vals = frame_indices[:, ti]  # [B]
            shift_x = (t_vals * dx_px).view(b, 1, 1)
            shift_y = (t_vals * dy_px).view(b, 1, 1)

            src_x = pad_m + gx.unsqueeze(0) + shift_x
            src_y = pad_m + gy.unsqueeze(0) + shift_y
            nx = (2.0 * (src_x + 0.5) / max(1, iw)) - 1.0
            ny = (2.0 * (src_y + 0.5) / max(1, ih)) - 1.0
            grid = torch.stack([nx, ny], dim=-1)
            target_rgb = torch.clamp(
                F.grid_sample(img_hdr, grid, mode="bilinear", padding_mode="border", align_corners=False),
                min=1e-4,
            )

            # Batched GPU Self-Guided Filter (grouped by integer radius 3..7).
            if len(rad_groups) == 1:
                r_only = next(iter(rad_groups))
                direct_rgb = torch.clamp(
                    guided_filter_log_hdr(target_rgb, radius=r_only, eps=gf_eps) * base_tint,
                    min=1e-4,
                )
            else:
                direct_rgb = torch.empty_like(target_rgb)
                for r_val, idxs in rad_groups.items():
                    direct_rgb[idxs] = torch.clamp(
                        guided_filter_log_hdr(target_rgb[idxs], radius=r_val, eps=gf_eps[idxs]) * base_tint[idxs],
                        min=1e-4,
                    )

            # Batched GPU projective homography (70%) + Triton EWA (30%), preserving exact hard_lock!
            degraded_homog = apply_homography_grids_batched(target_rgb, grids_inv, grid_fwd, n_taps)
            if gates["has_sub_nyquist"]:
                degraded_ewa = proj.apply_ewa(target_rgb, gates["ewa_weights"], gates["gather_indices"])
            else:
                degraded_ewa = target_rgb
            degraded = torch.where(use_exact_ewa, degraded_ewa, degraded_homog)
            footage_rgb = torch.where(sub_mask3, degraded, target_rgb) * footage_alpha

            # Vectorized backward optical flow & border disocclusion on GPU (zero per-item kernel launches).
            is_cut_row: list[bool] = raw["is_cut_per_t"][ti]
            cont_row: list[str] = raw["continuities_per_t"][ti]
            not_cut = (
                ~torch.tensor(is_cut_row, device=dev, dtype=torch.bool)
            ).to(torch.float32).view(b, 1, 1, 1)
            motion_bwd = (
                torch.cat([dx_px.view(b, 1, 1, 1), dy_px.view(b, 1, 1, 1)], dim=1)
                .expand(b, 2, h, w)
                * not_cut
            )
            sx_t = torch.ceil(dx_px.abs()).view(b, 1, 1)
            sy_t = torch.ceil(dy_px.abs()).view(b, 1, 1)
            dis_x = torch.where(
                dx_px.view(b, 1, 1) > 0.0,
                gx.unsqueeze(0) >= (float(w) - sx_t),
                gx.unsqueeze(0) < sx_t,
            ) & (sx_t > 0.0)
            dis_y = torch.where(
                dy_px.view(b, 1, 1) > 0.0,
                gy.unsqueeze(0) >= (float(h) - sy_t),
                gy.unsqueeze(0) < sy_t,
            ) & (sy_t > 0.0)
            disocc = (dis_x | dis_y).to(torch.float32).unsqueeze(1) * not_cut

            canonical_xyz = torch.stack(
                [
                    (gx.unsqueeze(0) + shift_x) * scale_x - 1.0,
                    (gy.unsqueeze(0) + shift_y) * scale_y - 1.0,
                    zero_hw.unsqueeze(0).expand(b, -1, -1),
                ],
                dim=1,
            )

            # A harmonized plate was filmed without the light the engine gives, and is answered
            # with it but where it is locked. `base_tint` is the direct light's error, not this one's.
            light: dict[str, torch.Tensor] = {}
            if raw["any_light"]:
                light_rgb = _added_light(direct_rgb / base_tint, canonical_xyz[:, :2], **light_at)
                light["indirect_diffuse"] = light_rgb
                target_rgb = torch.where(gates["hard_lock"], target_rgb, target_rgb + light_rgb)

            out_frames.append(
                {
                    "direct_radiance": direct_rgb,
                    **light,
                    "target_rgb": target_rgb,
                    "footage_rgb": footage_rgb,
                    "footage_alpha": footage_alpha,
                    "precision": prec,
                    "anisotropy": aniso_f,
                    "motion_bwd": motion_bwd,
                    "disocclusion": disocc,
                    "canonical_xyz": canonical_xyz,
                    "entity_id": entity_id,
                    "_max_entity_id": 1 + (b - 1) * 16,
                    "paired_refs": paired_refs,
                    "mode_id": mode_id,
                    "continuity": cont_row[0],
                    "continuities": cont_row,
                    "preserve_threshold": 5.0,
                    "y_obs_already_filtered": True,
                    "role": "target",
                    "_gates": gates,
                }
            )
        return out_frames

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
        img_f16, is_true_hdr, med_lum = self._load_cached_f16(img_idx)

        # Slice compact sub-canvas FIRST (avoids FP32/EV/flip over full 2K panoramas).
        sub_f16, max_pan, pad_m = self._slice_sub_canvas_f16(img_f16, gen)
        img_lin = sub_f16.float()

        # 1. Exposure-equivariant linear HDR scaling + smooth C^1 highlight expansion for SDR.
        if not is_true_hdr:
            hi_gain = math.exp(float(torch.empty(()).uniform_(math.log(0.5), math.log(12.0), generator=gen).item()))
            img_lin = expand_sdr_highlights_to_hdr(img_lin, highlight_gain=hi_gain, threshold=0.80)

        delta_ev = float(torch.empty(()).uniform_(-2.5, 4.5, generator=gen).item())
        target_med = 0.18 * (2.0**delta_ev)
        ev_scale = target_med / max(med_lum, 0.02)
        wb_gain = torch.empty((3, 1, 1)).uniform_(0.90, 1.10, generator=gen)
        img_hdr = torch.clamp(img_lin * ev_scale * wb_gain, min=1e-4, max=2500.0)

        # Random 2D flips (SE(2)/O(2) data symmetry).
        if float(torch.rand((), generator=gen).item()) < 0.5:
            img_hdr = torch.flip(img_hdr, dims=(-1,))
        if float(torch.rand((), generator=gen).item()) < 0.25:
            img_hdr = torch.flip(img_hdr, dims=(-2,))

        h, w = self.height, self.width
        _, ih, iw = img_hdr.shape
        cx0, cy0 = pad_m, pad_m
        dx_px = float(torch.empty(()).uniform_(-3.5, 3.5, generator=gen).item())
        dy_px = float(torch.empty(()).uniform_(-2.5, 2.5, generator=gen).item())

        # Clamp velocity so all frames remain strictly inside sub-canvas.
        max_step = max(1, self.seq_frames - 1)
        dx_px = max(-float(max_pan) / max_step, min(float(max_pan) / max_step, dx_px))
        dy_px = max(-float(max_pan) / max_step, min(float(max_pan) / max_step, dy_px))

        # Shared canonical surface coordinate grid in metres (normalized [-1, 1] over crop).
        gy, gx, zero_hw = self._get_hw_grid(torch.device("cpu"))
        scale_x = 2.0 / max(1.0, float(w - 1))
        scale_y = 2.0 / max(1.0, float(h - 1))

        def _extract_frame(shift_x: float, shift_y: float) -> torch.Tensor:
            src_x = cx0 + gx + shift_x
            src_y = cy0 + gy + shift_y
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
            ref_relight = torch.empty((1, 3, 1, 1)).uniform_(0.72, 1.35, generator=gen)
            ref_rgb = torch.clamp(ref_rgb_raw * ref_relight, min=1e-4, max=2500.0)
            ref_canon = torch.stack(
                [(rx_img - cx0) * scale_x - 1.0, (ry_img - cy0) * scale_y - 1.0, zero_hw], dim=0
            ).unsqueeze(0)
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
        prec, stretched_mask, _, mode_name = self._build_regime_masks(h, w, gen)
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
        light_ang, light_edge, light_gain = _draw_added_light(gen, mode_name)

        footage_alpha = (prec > 0.0).to(dtype=torch.float32)
        entity_id = torch.ones((1, 1, h, w), dtype=torch.long)
        mode_t = torch.tensor([MODE_TO_ID[mode_name]], dtype=torch.long)
        obs_bool = prec > 0.0

        # Hoist frame-invariant anisotropy, homography grids, and EWA gates OUTSIDE the frame loop!
        has_stretched = bool(stretched_mask.any())
        homog_cache: tuple[torch.Tensor, torch.Tensor, int] | None = None
        gates_tmp: dict[str, Any] | None = None
        if has_stretched:
            if use_exact_ewa:
                aniso_f = torch.zeros((1, 3, h, w), dtype=torch.float32)
                aniso_f[:, 0] = obs_bool[:, 0].to(torch.float32)
                aniso_f[:, 2] = obs_bool[:, 0].to(torch.float32)
                ct_e, st_e = math.cos(theta), math.sin(theta)
                lmin_e, lmax_e = s_min * s_min, s_max * s_max
                g11_e = lmin_e * ct_e * ct_e + lmax_e * st_e * st_e
                g12_e = (lmin_e - lmax_e) * ct_e * st_e
                g22_e = lmin_e * st_e * st_e + lmax_e * ct_e * ct_e
                sm2d = stretched_mask[:, 0]
                aniso_f[:, 0] = torch.where(sm2d, torch.full_like(aniso_f[:, 0], g11_e), aniso_f[:, 0])
                aniso_f[:, 1] = torch.where(sm2d, torch.full_like(aniso_f[:, 1], g12_e), aniso_f[:, 1])
                aniso_f[:, 2] = torch.where(sm2d, torch.full_like(aniso_f[:, 2], g22_e), aniso_f[:, 2])
            else:
                aniso_homog, grids_inv, grid_fwd, n_taps = prepare_homography_grids_batched(
                    h,
                    w,
                    torch.tensor([s_min]),
                    torch.tensor([s_max]),
                    torch.tensor([theta]),
                    torch.tensor([out_rot]),
                    torch.tensor([persp_x]),
                    torch.tensor([persp_y]),
                    supersample=4,
                    dtype=torch.float32,
                )
                homog_cache = (grids_inv, grid_fwd, n_taps)
                aniso_id = torch.zeros((1, 3, h, w), dtype=torch.float32)
                aniso_id[:, 0] = obs_bool[:, 0].to(torch.float32)
                aniso_id[:, 2] = obs_bool[:, 0].to(torch.float32)
                aniso_f = torch.where(stretched_mask.expand_as(aniso_homog), aniso_homog, aniso_id)
            gates_tmp = self.projector.build_gates(
                prec, aniso_f, (h, w), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
            )
        else:
            aniso_f = torch.zeros((1, 3, h, w), dtype=torch.float32)
            aniso_f[:, 0] = obs_bool[:, 0].to(torch.float32)
            aniso_f[:, 2] = obs_bool[:, 0].to(torch.float32)

        # Without stretched pixels all that is observed well enough to be kept is locked.
        hard_lock = gates_tmp["hard_lock"] if gates_tmp is not None else prec >= 5.0

        t_list = list(range(self.seq_frames)) if frame_indices is None else [int(ti) for ti in frame_indices]
        seq: list[dict[str, Any]] = []
        dev_refs = [
            PairedRefTensor(
                entity_id=r.entity_id,
                ref_rgb=r.ref_rgb.to(dev),
                ref_canonical_xyz=r.ref_canonical_xyz.to(dev),
                ref_mask=r.ref_mask.to(dev) if r.ref_mask is not None else None,
            )
            for r in paired_refs
        ]
        prec_dev = prec.to(dev)
        aniso_dev = aniso_f.to(dev)
        alpha_dev = footage_alpha.to(dev)
        ent_dev = entity_id.to(dev)
        mode_dev = mode_t.to(dev)

        for t_idx in t_list:
            shift_x = float(t_idx) * dx_px
            shift_y = float(t_idx) * dy_px
            target_rgb = _extract_frame(shift_x, shift_y)  # [1, 3, H, W]

            direct_rgb = torch.clamp(
                guided_filter_log_hdr(target_rgb, radius=gf_radius, eps=gf_eps) * base_tint,
                min=1e-4,
            )

            if has_stretched and gates_tmp is not None:
                if use_exact_ewa:
                    degraded = (
                        self.projector.apply_ewa(target_rgb, gates_tmp["ewa_weights"], gates_tmp["gather_indices"])
                        if gates_tmp["has_sub_nyquist"]
                        else target_rgb.clone()
                    )
                else:
                    assert homog_cache is not None
                    degraded = apply_homography_grids_batched(target_rgb, *homog_cache)
                footage_rgb = torch.where(gates_tmp["sub_nyquist"].expand_as(target_rgb), degraded, target_rgb)
                footage_rgb = footage_rgb * footage_alpha
            else:
                footage_rgb = target_rgb * footage_alpha

            is_cut = (t_idx == 0) or (t_idx == cut_frame)
            motion_bwd = torch.zeros((1, 2, h, w), dtype=torch.float32)
            disocc = torch.zeros((1, 1, h, w), dtype=torch.float32)
            if not is_cut:
                motion_bwd[:, 0] = dx_px
                motion_bwd[:, 1] = dy_px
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

            light: dict[str, torch.Tensor] = {}
            if mode_name == "harmonize":
                light_rgb = _added_light(
                    direct_rgb / base_tint,
                    canonical_xyz[:, :2],
                    ang=torch.full((1, 1, 1, 1), light_ang),
                    edge=torch.full((1, 1, 1, 1), light_edge),
                    gain=light_gain.unsqueeze(0),
                )
                light["indirect_diffuse"] = light_rgb.to(dev)
                target_rgb = torch.where(hard_lock, target_rgb, target_rgb + light_rgb)

            frame_dict: dict[str, Any] = {
                "direct_radiance": direct_rgb.to(dev),
                **light,
                "target_rgb": target_rgb.to(dev),
                "footage_rgb": footage_rgb.to(dev),
                "footage_alpha": alpha_dev,
                "precision": prec_dev,
                "anisotropy": aniso_dev,
                "motion_bwd": motion_bwd.to(dev),
                "disocclusion": disocc.to(dev),
                "canonical_xyz": canonical_xyz.to(dev),
                "entity_id": ent_dev,
                "_max_entity_id": 1,
                "paired_refs": dev_refs,
                "mode_id": mode_dev,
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
