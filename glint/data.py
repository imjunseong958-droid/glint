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
    gen = torch.Generator(device=device).manual_seed(int(seed))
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
    phase_jit = 0.25 * float(torch.rand((), generator=gen, device=device).item())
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
) -> list[dict[str, Any]]:
    """Generate a self-supervised multi-frame training sequence covering all 3 Metric-Nyquist regimes.

    Every frame contains:
      - Well-sampled observed footage region (`precision = 10.0, lam_min = 1.0`, bit-exact lock),
      - Stretched / grazing sub-Nyquist footage region (`precision = 10.0, lam_min = 0.20`,
        where `footage_rgb` is exact Heckbert EWA-blurred `target_rgb`),
      - Unobserved CG / disoccluded region (`precision = 0.0`) with matching `paired_refs` aligned
        by 3D rest-frame `canonical_xyz`!
    """
    proj = projector or MetricNyquistOrthogonalProjector(radius=2, prior_tau=1.0)
    seq: list[dict[str, Any]] = []

    # Shared canonical rest-frame reference for entity 1 (anchored at frame 0 geometry).
    ys = torch.linspace(-1.0, 1.0, height, device=device)
    xs = torch.linspace(-1.0, 1.0, width, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    d0, ind0, _, tgt0 = _make_procedural_hdr_frame(
        height, width, phase_x=0.0, phase_y=0.0, seed=seed, device=device
    )
    ref_canon = torch.stack([gx, gy, torch.zeros_like(gx)], dim=0).unsqueeze(0)
    ref_mask = (gx >= 0.0).to(dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    paired_ref = PairedRefTensor(
        entity_id=1,
        ref_rgb=tgt0.unsqueeze(0),
        ref_canonical_xyz=ref_canon,
        ref_mask=ref_mask,
    )

    dx_px = 1.5  # Known sub-pixel horizontal camera pan per frame
    for t_idx in range(num_frames):
        px_shift = t_idx * dx_px
        phase_x = px_shift * (2.0 / max(1, width - 1))
        direct, ind_diff, _, target = _make_procedural_hdr_frame(
            height, width, phase_x=phase_x, phase_y=0.0, seed=seed, device=device
        )

        # Partition frame horizontally into 3 canonical regimes:
        #   left third:  well-sampled observed footage (precision=10, G = I)
        #   mid third:   stretched/grazing observed footage (precision=10, lam_min=0.22 along x)
        #   right third: unobserved CG / newly disoccluded region (precision=0, entity_id=1)
        w1 = width // 3
        w2 = (2 * width) // 3

        precision = torch.zeros((1, 1, height, width), device=device)
        precision[:, :, :, :w2] = 10.0

        anisotropy = torch.zeros((1, 3, height, width), device=device)
        anisotropy[:, 0, :, :] = 1.0  # g11
        anisotropy[:, 2, :, :] = 1.0  # g22
        # Stretched region: 1 footage texel covers ~2.1 output pixels horizontally -> lam_min=0.22
        anisotropy[:, 0, :, w1:w2] = 0.22
        anisotropy[:, 1, :, w1:w2] = 0.0
        anisotropy[:, 2, :, w1:w2] = 1.0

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
        # Exact physical observation formation: EWA-filtered linear radiance on stretched pixels!
        tgt_b = target.unsqueeze(0)
        if gates["has_sub_nyquist"]:
            footage_rgb = proj.apply_ewa(tgt_b, gates["ewa_weights"], gates["gather_indices"])
        else:
            footage_rgb = tgt_b.clone()
        # Unobserved right third has no footage signal.
        footage_alpha = (precision > 0.0).to(dtype=torch.float32)
        footage_rgb = footage_rgb * footage_alpha

        motion_bwd = torch.zeros((1, 2, height, width), device=device)
        if t_idx > 0:
            motion_bwd[:, 0, :, :] = -dx_px
        disocclusion = torch.zeros((1, 1, height, width), device=device)
        if t_idx > 0:
            disocclusion[:, :, :, -max(1, int(math.ceil(dx_px))) :] = 1.0

        canonical_xyz = torch.stack([gx + phase_x, gy, torch.zeros_like(gx)], dim=0).unsqueeze(0)
        entity_id = torch.ones((1, 1, height, width), device=device, dtype=torch.long)

        seq.append(
            {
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
                "paired_refs": [paired_ref],
                "mode_id": torch.tensor([MODE_TO_ID["forward"]], device=device, dtype=torch.long),
                "continuity": "cut" if t_idx == 0 else "continuous",
                "preserve_threshold": 5.0,
            }
        )
    return seq


class Kpb2SequenceDataset(Dataset):
    """PyTorch Dataset reading `.kpb2` training sequences exported by Industrial Kerf."""

    def __init__(self, paths: list[str | Path]) -> None:
        self.paths = [Path(p) for p in paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> list[dict[str, Any]]:
        raw = self.paths[idx].read_bytes()
        container = kpb2.parse(raw, expected_kind="file")
        container.verify_hashes()
        manifest = container.manifest
        n_frames = int(manifest["frames"])
        width, height = int(manifest["size"][0]), int(manifest["size"][1])
        stream_cs = manifest["stream_c"]

        # Decode file-embedded paired references by SHA-256.
        ref_slices: dict[str, tuple[str, bytes]] = {}
        for ref_row in container.references():
            for name, data in ref_row.items():
                ref_slices[kpb2.sha256_hex(data)] = (name, data)

        loaded_arrays: dict[str, np.ndarray] = {}
        for ent in container.entries:
            if kpb2.SPEC.get(ent["name"], {}).get("stream") == "reference":
                continue
            loaded_arrays[ent["name"]] = container.array(ent["name"])

        def frame_tensor(name: str, t: int, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
            arr = loaded_arrays.get(name)
            if arr is None:
                return None
            sl = np.ascontiguousarray(arr[t : t + 1])
            ten = torch.from_numpy(sl.astype(np.float32 if dtype.is_floating_point else np.int64))
            return ten.permute(0, 3, 1, 2).contiguous().to(dtype=dtype)

        frames: list[dict[str, Any]] = []
        for t in range(n_frames):
            sc = stream_cs[t]
            policy = sc.get("policy") or {}
            mode = str(policy.get("mode", "forward"))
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

            frames.append(
                {
                    "direct_radiance": frame_tensor("direct_radiance", t),
                    "indirect_diffuse": frame_tensor("indirect_diffuse", t),
                    "indirect_specular": frame_tensor("indirect_specular", t),
                    "volume_radiance": frame_tensor("volume_radiance", t),
                    "sss_radiance": frame_tensor("sss_radiance", t),
                    "target_rgb": frame_tensor("target_rgb", t),
                    "footage_rgb": frame_tensor("footage_rgb", t),
                    "footage_alpha": frame_tensor("footage_alpha", t),
                    "normals_cam": frame_tensor("normals_cam", t),
                    "depth": frame_tensor("depth", t),
                    "pbr": frame_tensor("pbr", t),
                    "precision": frame_tensor("precision", t),
                    "anisotropy": frame_tensor("anisotropy", t),
                    "motion_bwd": frame_tensor("motion_bwd", t),
                    "disocclusion": frame_tensor("disocclusion", t),
                    "canonical_xyz": frame_tensor("canonical_xyz", t),
                    "entity_id": frame_tensor("entity_id", t, dtype=torch.long),
                    "paired_refs": paired_refs,
                    "mode_id": torch.tensor([MODE_TO_ID.get(mode, 0)], dtype=torch.long),
                    "continuity": str((sc.get("clock") or {}).get("continuity", "continuous")),
                    "preserve_threshold": policy.get("preserve_observed_min_precision"),
                    "size": (width, height),
                }
            )
        return frames
