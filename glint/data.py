"""GLINT 0001 Dataset & Self-Supervised `.kpb2` Training Pair Generators.

Supports two complementary training data sources without external labeling:
1. **`Kpb2SequenceDataset`**: Reads Industrial Kerf `.kpb2` training containers (both
   `kerf posterior pack --holdout` cross-time footage files and `SimEnv` multi-pass files).
2. **`SelfSupervisedGlintDataset` / `make_subnyquist_batch`**: Synthesizes physically grounded
   HDR multi-frame pairs directly from procedural or real HDR images by applying exact
   anisotropic warps (`G = J^T J`), Heckbert EWA low-pass degradation, disocclusion masks,
   canonical 3D paired references, and decomposed Stream A lighting passes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from glint import kpb2
from glint.canonical_ref import PairedRefTensor
from glint.projector import MetricNyquistOrthogonalProjector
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
