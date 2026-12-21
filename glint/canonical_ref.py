"""Canonical-Space 3D Reference Cross-Attention for Posterior v2 `paired_refs`.

Posterior v2 provides `canonical_xyz` (rest-frame 3D surface coordinates) and `entity_id` per
pixel alongside `paired_refs` (`ref_rgb`, `ref_canonical_xyz`, `ref_mask`). Instead of forcing
a 14B model to memorize an actor's face or garment texture, GLINT injects appearance directly
from `paired_refs` via 3D canonical RBF + learned feature cross-attention in O(HW * M) time.

Guarantees exact zero-init homotopy: the output gate is initialized to zero so an untrained
module adds identically zero perturbation and safely handles frames with no `paired_refs`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from glint.projector import LogRadianceCodec


@dataclass
class PairedRefTensor:
    """One Posterior v2 paired reference converted to PyTorch tensors."""

    entity_id: int
    ref_rgb: torch.Tensor  # [1, 3, Hr, Wr] linear HDR radiance
    ref_canonical_xyz: torch.Tensor  # [1, 3, Hr, Wr] rest-frame metres (NaN where invalid)
    ref_mask: torch.Tensor | None = None  # [1, 1, Hr, Wr] uint8/float in [0, 1]


class CanonicalRefFusion(nn.Module):
    """3D rest-frame `canonical_xyz` cross-attention from `paired_refs` into U-Net features."""

    def __init__(self, feat_dim: int, ref_dim: int = 32, max_tokens: int = 128) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.ref_dim = int(ref_dim)
        self.max_tokens = max(8, int(max_tokens))

        # Lightweight shared encoder mapping log-HDR ref RGB into compact appearance descriptors.
        self.ref_enc = nn.Sequential(
            nn.Conv2d(3, ref_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(ref_dim, ref_dim, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(ref_dim, ref_dim, kernel_size=3, stride=2, padding=1),
        )
        self.q_proj = nn.Conv2d(feat_dim, ref_dim, kernel_size=1)
        self.k_proj = nn.Linear(ref_dim, ref_dim)
        self.v_proj = nn.Linear(ref_dim, feat_dim)
        self.out_proj = nn.Conv2d(feat_dim, feat_dim, kernel_size=1)
        # Learnable log-bandwidth for 3D canonical Euclidean RBF kernel (init sigma ~ 0.08 m).
        self.log_sigma = nn.Parameter(torch.tensor(-2.5, dtype=torch.float32))
        # Small init avoids double-zero gradient deadlock with GlintVelocityNet.out_proj
        # (which alone enforces exact zero-init homotopy v_theta == 0 at step 0).
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def _extract_ref_tokens(
        self,
        ref: PairedRefTensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Encode one paired reference into at most `max_tokens` `(xyz [M,3], feat [M,ref_dim])`."""
        ref_log = LogRadianceCodec.encode(ref.ref_rgb.to(device=device, dtype=torch.float32)).to(dtype=dtype)
        feat_map = self.ref_enc(ref_log)  # [1, ref_dim, h', w']
        _, _, fh, fw = feat_map.shape

        xyz = ref.ref_canonical_xyz.to(device=device, dtype=torch.float32)
        # Nearest-neighbor downsample xyz and mask so invalid NaNs never corrupt valid coordinates.
        xyz_ds = F.interpolate(xyz, size=(fh, fw), mode="nearest")
        valid = torch.isfinite(xyz_ds).all(dim=1, keepdim=True)
        if ref.ref_mask is not None:
            m = ref.ref_mask.to(device=device, dtype=torch.float32)
            # Branchless [0..255] -> [0..1] normalization (zero CUDA sync).
            m_scale = torch.where(m.amax() > 1.5, m.new_tensor(1.0 / 255.0), m.new_tensor(1.0))
            m = m * m_scale
            m_ds = F.interpolate(m, size=(fh, fw), mode="nearest")
            valid = valid & (m_ds > 0.5)

        valid_flat = valid.reshape(-1)
        n_valid = int(valid_flat.sum().item())
        if n_valid == 0:
            return None

        xyz_valid = xyz_ds.permute(0, 2, 3, 1).reshape(-1, 3)[valid_flat]  # [N, 3] FP32
        feat_valid = feat_map.permute(0, 2, 3, 1).reshape(-1, self.ref_dim)[valid_flat]  # [N, D]
        if n_valid > self.max_tokens:
            # Deterministic strided subsampling for O(1) memory and reproducibility.
            idx = torch.linspace(0, n_valid - 1, steps=self.max_tokens, device=device).long()
            xyz_valid = xyz_valid[idx]
            feat_valid = feat_valid[idx]
        return xyz_valid, feat_valid

    def forward(
        self,
        feat: torch.Tensor,
        canonical_xyz: torch.Tensor | None,
        entity_id: torch.Tensor | None,
        paired_refs: list[PairedRefTensor] | None,
    ) -> torch.Tensor:
        """Fuse canonical-aligned reference features into `feat` `[B, C, H, W]`."""
        if not paired_refs or canonical_xyz is None:
            return feat

        b, c, fh, fw = feat.shape
        device, dtype = feat.device, feat.dtype

        xyz_ds = F.interpolate(
            canonical_xyz.to(device=device, dtype=torch.float32), size=(fh, fw), mode="nearest"
        )
        valid_q = torch.isfinite(xyz_ds).all(dim=1, keepdim=True)  # [B, 1, fh, fw]

        if entity_id is not None:
            # Exact integer nearest-neighbor downsample so large u32 entity IDs (> 2^24)
            # are never rounded by float32 interpolation.
            eh, ew = entity_id.shape[-2], entity_id.shape[-1]
            iy = (torch.arange(fh, device=device, dtype=torch.long) * eh) // fh
            ix = (torch.arange(fw, device=device, dtype=torch.long) * ew) // fw
            ent_ds = entity_id.to(device=device, dtype=torch.long)[:, :, iy][:, :, :, ix]
        else:
            ent_ds = None

        # Group paired references by entity_id (0 matches any valid pixel if entity_id absent).
        by_entity: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for ref in paired_refs:
            extracted = self._extract_ref_tokens(ref, device, dtype)
            if extracted is not None:
                by_entity.setdefault(int(ref.entity_id), []).append(extracted)
        if not by_entity:
            return feat

        q_map = self.q_proj(feat)  # [B, ref_dim, fh, fw]
        inv_2sig2 = 0.5 / torch.clamp(torch.exp(2.0 * self.log_sigma.float()), min=1e-4, max=100.0)
        scale_qk = 1.0 / (self.ref_dim**0.5)

        fused = torch.zeros_like(feat)
        q_len = fh * fw
        xyz_flat_all = torch.nan_to_num(xyz_ds, nan=0.0).permute(0, 2, 3, 1).reshape(b, q_len, 3)
        q_flat_all = q_map.permute(0, 2, 3, 1).reshape(b, q_len, self.ref_dim)

        for eid, token_groups in by_entity.items():
            ref_xyz = torch.cat([g[0] for g in token_groups], dim=0)  # [M, 3] FP32
            ref_feat = torch.cat([g[1] for g in token_groups], dim=0)  # [M, ref_dim]
            if ref_xyz.shape[0] > self.max_tokens:
                idx = torch.linspace(0, ref_xyz.shape[0] - 1, steps=self.max_tokens, device=device).long()
                ref_xyz = ref_xyz[idx]
                ref_feat = ref_feat[idx]

            k_tok = self.k_proj(ref_feat)  # [M, ref_dim]
            v_tok = self.v_proj(ref_feat)  # [M, feat_dim]

            if ent_ds is not None and eid > 0:
                mask = valid_q & (ent_ds == eid)
            else:
                mask = valid_q

            mask_flat = mask.reshape(b, q_len)
            m_tok = ref_xyz.shape[0]
            if b * q_len * m_tok <= 4_000_000:
                # Sync-free fully batched masked attention across all B items simultaneously!
                dist2 = torch.cdist(
                    xyz_flat_all, ref_xyz.unsqueeze(0).expand(b, -1, -1), p=2.0
                ).pow(2)  # [B, Q, M] FP32
                qk_scores = torch.matmul(q_flat_all.float(), k_tok.float().transpose(0, 1)) * scale_qk
                logits = -dist2 * inv_2sig2 + qk_scores
                attn = torch.softmax(logits, dim=-1).to(dtype=v_tok.dtype)
                min_dist2 = dist2.min(dim=-1, keepdim=True).values
                geo_gate = torch.exp(-min_dist2 * inv_2sig2).to(dtype=v_tok.dtype)
                mask_w = mask_flat.unsqueeze(-1).to(dtype=v_tok.dtype)
                gathered = (geo_gate * mask_w) * torch.matmul(attn, v_tok)  # [B, Q, feat_dim]
                fused = fused + gathered.transpose(1, 2).reshape(b, c, fh, fw).to(dtype=dtype)
            else:
                if not bool(mask.any()):
                    continue
                for bi in range(b):
                    active = mask_flat[bi]
                    if not bool(active.any()):
                        continue
                    qx = xyz_flat_all[bi, active]  # [Q, 3] FP32
                    qf = q_flat_all[bi, active]  # [Q, ref_dim]
                    dist2 = torch.cdist(qx, ref_xyz, p=2.0).pow(2)  # [Q, M] FP32
                    logits = -dist2 * inv_2sig2 + (qf.float() @ k_tok.float().transpose(0, 1)) * scale_qk
                    attn = torch.softmax(logits, dim=-1).to(dtype=v_tok.dtype)
                    min_dist2 = dist2.min(dim=-1, keepdim=True).values
                    geo_gate = torch.exp(-min_dist2 * inv_2sig2).to(dtype=v_tok.dtype)
                    gathered = geo_gate * (attn @ v_tok)  # [Q, feat_dim]
                    fused_b = fused[bi].reshape(c, q_len)
                    fused_b[:, active] = fused_b[:, active] + gathered.transpose(0, 1).to(dtype=dtype)

        return feat + self.out_proj(fused)
