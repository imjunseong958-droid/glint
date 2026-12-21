"""Canonical-Space 3D Reference Cross-Attention for Posterior v2 `paired_refs`.

Posterior v2 provides `canonical_xyz` (rest-frame 3D surface coordinates) and `entity_id` per
pixel alongside `paired_refs` (`ref_rgb`, `ref_canonical_xyz`, `ref_mask`). Instead of forcing
a 14B model to memorize an actor's face or garment texture, GLINT injects appearance directly
from `paired_refs` via 3D canonical RBF + learned feature cross-attention in O(HW * M) time.

Optimizations (zero mathematical degradation):
- 100% CPU-GPU sync-free token compaction & strided subsampling (zero `.item()` / `.any()` stalls,
  static `[K, M]` tensor shapes compatible with `torch.compile`).
- Batched `ref_enc` across references sharing spatial dimensions.
- Zero-waste per-item batched attention (`[B, Q, M]`) when collated with `batch_idx` (eliminating
  the old `4_000_000` threshold cliff on Base 256x256 B=4 and 75% cross-batch masked compute).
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
    batch_idx: int | None = None  # Owning batch element index when collated for training
    batch_size: int | None = None  # Collated batch size for safety verification


class CanonicalRefFusion(nn.Module):
    """3D rest-frame `canonical_xyz` cross-attention from `paired_refs` into U-Net features."""

    # Tile query dimension when B*Q*M is large so peak attention VRAM stays bounded without syncs.
    _MAX_ATTN_ELEMS: int = 16_777_216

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

    def _compact_tokens_batch(
        self,
        xyz_ds: torch.Tensor,  # [K, 3, fh, fw] FP32
        feat_map: torch.Tensor,  # [K, ref_dim, fh, fw]
        valid: torch.Tensor,  # [K, 1, fh, fw] bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sync-free GPU compaction & deterministic strided subsampling to `[K, M]` static shape.

        Returns `(ref_xyz [K, M, 3], ref_feat [K, M, ref_dim], tok_valid [K, M] bool)`.
        Bit-equivalent to dynamic valid-pixel filtering + `linspace(0, n_valid - 1, max_tokens)`
        without any `.item()` CPU-GPU synchronization or dynamic output shapes.
        """
        k_n, _, fh, fw = xyz_ds.shape
        device = xyz_ds.device
        n_pix = fh * fw
        m_cap = min(self.max_tokens, n_pix)

        xyz_flat = torch.nan_to_num(xyz_ds, nan=0.0).permute(0, 2, 3, 1).reshape(k_n, n_pix, 3)
        feat_flat = feat_map.permute(0, 2, 3, 1).reshape(k_n, n_pix, self.ref_dim)
        valid_flat = valid.reshape(k_n, n_pix)

        if n_pix <= self.max_tokens:
            return xyz_flat, feat_flat, valid_flat

        # Stable descending sort moves all valid pixels to [0..n_valid-1] preserving exact raster order.
        order = valid_flat.to(torch.int8).argsort(dim=1, descending=True, stable=True)  # [K, N]
        n_valid = valid_flat.sum(dim=1, keepdim=True)  # [K, 1] int64, stays on device!
        m_arange = torch.arange(m_cap, device=device, dtype=torch.long).unsqueeze(0)  # [1, M]
        t_grid = torch.linspace(0.0, 1.0, steps=m_cap, device=device, dtype=torch.float32).unsqueeze(0)
        max_idx = (n_valid - 1).clamp(min=0)
        pos_stride = (t_grid * max_idx.to(torch.float32)).long()
        pos_direct = torch.minimum(m_arange, max_idx)
        use_stride = n_valid > m_cap
        pos = torch.where(use_stride, pos_stride, pos_direct)
        tok_valid = torch.where(use_stride, torch.ones_like(pos, dtype=torch.bool), m_arange < n_valid)

        gather_idx = order.gather(1, pos)  # [K, M]
        ref_xyz = xyz_flat.gather(1, gather_idx.unsqueeze(-1).expand(-1, -1, 3))
        ref_feat = feat_flat.gather(1, gather_idx.unsqueeze(-1).expand(-1, -1, self.ref_dim))
        return ref_xyz, ref_feat, tok_valid

    def _extract_refs_batched(
        self,
        refs: list[PairedRefTensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Encode `refs` in shape-grouped batches through `self.ref_enc` with zero CUDA syncs."""
        groups: dict[tuple[int, int], list[int]] = {}
        for idx, ref in enumerate(refs):
            hw = (int(ref.ref_rgb.shape[-2]), int(ref.ref_rgb.shape[-1]))
            groups.setdefault(hw, []).append(idx)

        results: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * len(refs)
        for idxs in groups.values():
            rgbs = torch.cat(
                [refs[i].ref_rgb.to(device=device, dtype=torch.float32, non_blocking=True) for i in idxs],
                dim=0,
            )
            ref_log = LogRadianceCodec.encode(rgbs).to(dtype=dtype)
            feat_map = self.ref_enc(ref_log)  # [K, ref_dim, fh, fw]
            _, _, fh, fw = feat_map.shape

            xyzs = torch.cat(
                [
                    refs[i].ref_canonical_xyz.to(device=device, dtype=torch.float32, non_blocking=True)
                    for i in idxs
                ],
                dim=0,
            )
            xyz_ds = F.interpolate(xyzs, size=(fh, fw), mode="nearest")
            valid = torch.isfinite(xyz_ds).all(dim=1, keepdim=True)  # [K, 1, fh, fw]

            if any(refs[i].ref_mask is not None for i in idxs):
                mask_list = []
                for i in idxs:
                    rm = refs[i].ref_mask
                    if rm is None:
                        mask_list.append(torch.ones((1, 1, fh, fw), device=device, dtype=torch.bool))
                    else:
                        m = rm.to(device=device, dtype=torch.float32, non_blocking=True)
                        # Branchless [0..255] -> [0..1] normalization (zero CUDA sync).
                        m_scale = torch.where(m.amax() > 1.5, m.new_tensor(1.0 / 255.0), m.new_tensor(1.0))
                        m_ds = F.interpolate(m * m_scale, size=(fh, fw), mode="nearest")
                        mask_list.append(m_ds > 0.5)
                valid = valid & torch.cat(mask_list, dim=0)

            ref_xyz_b, ref_feat_b, tok_valid_b = self._compact_tokens_batch(xyz_ds, feat_map, valid)
            for local_i, orig_i in enumerate(idxs):
                results[orig_i] = (ref_xyz_b[local_i], ref_feat_b[local_i], tok_valid_b[local_i])

        return [r for r in results if r is not None]

    def _attend_batched_per_item(
        self,
        xyz_flat: torch.Tensor,  # [B, Q, 3] FP32
        q_flat: torch.Tensor,  # [B, Q, ref_dim]
        mask_flat: torch.Tensor,  # [B, Q] bool
        ref_xyz: torch.Tensor,  # [B, M, 3] FP32
        ref_feat: torch.Tensor,  # [B, M, ref_dim]
        tok_valid: torch.Tensor,  # [B, M] bool
        inv_2sig2: torch.Tensor,
        scale_qk: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Zero-sync, zero-cross-batch-waste batched RBF + feature cross-attention `[B, Q, feat_dim]`."""
        b, q_len, _ = xyz_flat.shape
        m_tok = ref_xyz.shape[1]

        k_tok = self.k_proj(ref_feat)  # [B, M, ref_dim]
        v_tok = self.v_proj(ref_feat)  # [B, M, feat_dim]
        has_any_tok = tok_valid.any(dim=1, keepdim=True)  # [B, 1] bool
        tok_invalid = ~tok_valid.unsqueeze(1)  # [B, 1, M]
        large_dist = ref_xyz.new_tensor(1e6)
        neg_inf = ref_xyz.new_tensor(-1e4)

        # Tile along Q only when B*Q*M exceeds budget (zero syncs, static chunking).
        q_chunk = q_len
        if b * q_len * m_tok > self._MAX_ATTN_ELEMS:
            q_chunk = max(256, self._MAX_ATTN_ELEMS // max(1, b * m_tok))

        out_chunks: list[torch.Tensor] = []
        k_t = k_tok.float().transpose(1, 2)  # [B, ref_dim, M]
        for q0 in range(0, q_len, q_chunk):
            q1 = min(q_len, q0 + q_chunk)
            xyz_q = xyz_flat[:, q0:q1, :]  # [B, Qc, 3]
            qf = q_flat[:, q0:q1, :].float()  # [B, Qc, ref_dim]
            dist2 = torch.cdist(xyz_q, ref_xyz, p=2.0).pow(2)  # [B, Qc, M] FP32
            dist2_masked = torch.where(tok_invalid, large_dist, dist2)
            qk_scores = torch.bmm(qf, k_t) * scale_qk
            logits = torch.where(tok_invalid, neg_inf, -dist2 * inv_2sig2 + qk_scores)
            attn = torch.softmax(logits, dim=-1)
            attn = torch.where(tok_invalid, torch.zeros_like(attn), attn).to(dtype=v_tok.dtype)
            min_dist2 = dist2_masked.min(dim=-1, keepdim=True).values
            geo_gate = torch.exp(-min_dist2 * inv_2sig2).to(dtype=v_tok.dtype)
            valid_q_mask = (mask_flat[:, q0:q1] & has_any_tok).unsqueeze(-1).to(dtype=v_tok.dtype)
            gathered = (geo_gate * valid_q_mask) * torch.bmm(attn, v_tok)  # [B, Qc, feat_dim]
            out_chunks.append(gathered.to(dtype=out_dtype))

        return out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=1)

    @(
        getattr(getattr(torch, "compiler", None), "disable", None)
        or getattr(getattr(torch, "_dynamo", None), "disable", None)
        or (lambda fn: fn)
    )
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
            canonical_xyz.to(device=device, dtype=torch.float32, non_blocking=True),
            size=(fh, fw),
            mode="nearest",
        )
        valid_q = torch.isfinite(xyz_ds).all(dim=1, keepdim=True)  # [B, 1, fh, fw]

        if entity_id is not None:
            # Exact integer nearest-neighbor downsample so large u32 entity IDs (> 2^24)
            # are never rounded by float32 interpolation.
            eh, ew = entity_id.shape[-2], entity_id.shape[-1]
            iy = (torch.arange(fh, device=device, dtype=torch.long) * eh) // fh
            ix = (torch.arange(fw, device=device, dtype=torch.long) * ew) // fw
            ent_ds = entity_id.to(device=device, dtype=torch.long, non_blocking=True)[:, :, iy][:, :, :, ix]
        else:
            ent_ds = None

        extracted = self._extract_refs_batched(paired_refs, device, dtype)
        if not extracted:
            return feat

        q_map = self.q_proj(feat)  # [B, ref_dim, fh, fw]
        inv_2sig2 = 0.5 / torch.clamp(torch.exp(2.0 * self.log_sigma.float()), min=1e-4, max=100.0)
        scale_qk = 1.0 / (self.ref_dim**0.5)

        q_len = fh * fw
        xyz_flat_all = torch.nan_to_num(xyz_ds, nan=0.0).permute(0, 2, 3, 1).reshape(b, q_len, 3)
        q_flat_all = q_map.permute(0, 2, 3, 1).reshape(b, q_len, self.ref_dim)

        # Fast path: collated training batch where each ref knows its owning `batch_idx` and `batch_size == b`.
        # Group into per-batch-item slots so every batch item attends ONLY to its own tokens (zero waste, zero syncs!).
        can_use_per_item = all(
            (r.batch_idx is not None and r.batch_size == b and 0 <= int(r.batch_idx) < b)
            for r in paired_refs
        )
        if can_use_per_item:
            # Group by (batch_idx, entity_id) into rounds (almost always 1 round of <=1 ref per item!).
            per_b_by_eid: list[dict[int, list[int]]] = [{} for _ in range(b)]
            for idx, r in enumerate(paired_refs):
                per_b_by_eid[int(r.batch_idx)].setdefault(int(r.entity_id), []).append(idx)  # type: ignore[arg-type]
            max_eids_per_item = max((len(d) for d in per_b_by_eid), default=0)
            if max_eids_per_item == 1:
                m_max = max(int(ex[0].shape[0]) for ex in extracted)
                ref_xyz_b = torch.zeros((b, m_max, 3), device=device, dtype=torch.float32)
                ref_feat_b = torch.zeros((b, m_max, self.ref_dim), device=device, dtype=dtype)
                tok_valid_b = torch.zeros((b, m_max), device=device, dtype=torch.bool)
                eids_list = [0] * b
                has_ref_list = [False] * b

                for bi in range(b):
                    if not per_b_by_eid[bi]:
                        continue
                    eid_val, ref_idxs = next(iter(per_b_by_eid[bi].items()))
                    eids_list[bi] = eid_val
                    has_ref_list[bi] = True
                    if len(ref_idxs) == 1:
                        r_xyz, r_feat, r_val = extracted[ref_idxs[0]]
                    else:
                        r_xyz = torch.cat([extracted[ri][0] for ri in ref_idxs], dim=0)
                        r_feat = torch.cat([extracted[ri][1] for ri in ref_idxs], dim=0)
                        r_val = torch.cat([extracted[ri][2] for ri in ref_idxs], dim=0)
                        if r_xyz.shape[0] > self.max_tokens:
                            sub = torch.linspace(0, r_xyz.shape[0] - 1, steps=self.max_tokens, device=device).long()
                            r_xyz, r_feat, r_val = r_xyz[sub], r_feat[sub], r_val[sub]
                    m_cur = min(int(r_xyz.shape[0]), m_max)
                    ref_xyz_b[bi, :m_cur] = r_xyz[:m_cur]
                    ref_feat_b[bi, :m_cur] = r_feat[:m_cur]
                    tok_valid_b[bi, :m_cur] = r_val[:m_cur]

                eids_b = torch.tensor(eids_list, device=device, dtype=torch.long)
                has_ref_b = torch.tensor(has_ref_list, device=device, dtype=torch.bool)

                if ent_ds is not None:
                    eid_match = (eids_b.view(b, 1, 1, 1) == 0) | (ent_ds == eids_b.view(b, 1, 1, 1))
                    mask_b = valid_q & eid_match & has_ref_b.view(b, 1, 1, 1)
                else:
                    mask_b = valid_q & has_ref_b.view(b, 1, 1, 1)

                gathered = self._attend_batched_per_item(
                    xyz_flat_all,
                    q_flat_all,
                    mask_b.reshape(b, q_len),
                    ref_xyz_b,
                    ref_feat_b,
                    tok_valid_b,
                    inv_2sig2,
                    scale_qk,
                    dtype,
                )
                fused = gathered.transpose(1, 2).reshape(b, c, fh, fw)
                return feat + self.out_proj(fused)

        # General path (arbitrary entity_ids across B items, e.g. Posterior v2 server or uncollated test calls).
        by_entity: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        for ref, ex in zip(paired_refs, extracted):
            by_entity.setdefault(int(ref.entity_id), []).append(ex)

        fused = torch.zeros_like(feat)
        for eid, token_groups in by_entity.items():
            ref_xyz = torch.cat([g[0] for g in token_groups], dim=0)  # [M, 3] FP32
            ref_feat = torch.cat([g[1] for g in token_groups], dim=0)  # [M, ref_dim]
            tok_valid = torch.cat([g[2] for g in token_groups], dim=0)  # [M] bool
            if ref_xyz.shape[0] > self.max_tokens:
                idx = torch.linspace(0, ref_xyz.shape[0] - 1, steps=self.max_tokens, device=device).long()
                ref_xyz = ref_xyz[idx]
                ref_feat = ref_feat[idx]
                tok_valid = tok_valid[idx]

            if ent_ds is not None and eid > 0:
                mask = valid_q & (ent_ds == eid)
            else:
                mask = valid_q

            gathered = self._attend_batched_per_item(
                xyz_flat_all,
                q_flat_all,
                mask.reshape(b, q_len),
                ref_xyz.unsqueeze(0).expand(b, -1, -1),
                ref_feat.unsqueeze(0).expand(b, -1, -1),
                tok_valid.unsqueeze(0).expand(b, -1),
                inv_2sig2,
                scale_qk,
                dtype,
            )
            fused = fused + gathered.transpose(1, 2).reshape(b, c, fh, fw)

        return feat + self.out_proj(fused)
