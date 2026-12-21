"""Fused OpenAI Triton CUDA kernels for GLINT 0002 Metric-Nyquist EWA & PCG ops.

Eliminates the 25x memory-bandwidth amplification of `F.unfold`/`F.fold` (75 MiB transient
buffers per call at 256x256 B=4), global scatter atomics in `apply_ewa_adjoint`, and
FP64 full-tensor allocations in Turing (Tesla T4, SM 7.5) Conjugate Gradient reductions.

All entry points automatically check CUDA + Triton availability and fall back cleanly to
PyTorch on CPU or environments without Triton, preserving exact mathematical parity
(`< 1e-5`, exact adjoint `<y, L_G x> == <L_G^T y, x>`).
"""

from __future__ import annotations

import warnings

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

_TRITON_RUNTIME_FAILED = False
_TRITON_WARNED = False


def triton_available() -> bool:
    """Return True if OpenAI Triton CUDA kernels can run in this environment."""
    return bool(_TRITON_AVAILABLE and not _TRITON_RUNTIME_FAILED and torch.cuda.is_available())


def _can_use_triton(t: torch.Tensor) -> bool:
    return bool(_TRITON_AVAILABLE and not _TRITON_RUNTIME_FAILED and t.is_cuda)


def _disable_triton_after_error(op_name: str, err: Exception) -> None:
    global _TRITON_RUNTIME_FAILED, _TRITON_WARNED
    _TRITON_RUNTIME_FAILED = True
    if not _TRITON_WARNED:
        _TRITON_WARNED = True
        warnings.warn(
            f"GLINT Triton kernel `{op_name}` failed ({type(err).__name__}: {err}); "
            "falling back to exact PyTorch implementation.",
            RuntimeWarning,
            stacklevel=3,
        )


if _TRITON_AVAILABLE:

    @triton.jit
    def _ewa_forward_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        B,
        C,
        H,
        W,
        HW,
        R: tl.constexpr,
        K_SIDE: tl.constexpr,
        K_SQ: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        C_BLOCK: tl.constexpr,
    ):
        pid_hw = tl.program_id(0)
        pid_b = tl.program_id(1)
        pid_cb = tl.program_id(2)

        hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        hw_mask = hw_offs < HW
        row = hw_offs // W
        col = hw_offs - row * W

        c_offs = pid_cb * C_BLOCK + tl.arange(0, C_BLOCK)
        c_mask = c_offs < C
        mask_2d = c_mask[:, None] & hw_mask[None, :]

        b64 = pid_b.to(tl.int64)
        base_x = b64 * C * HW

        acc = tl.zeros((C_BLOCK, BLOCK_HW), dtype=tl.float32)
        for iy in tl.static_range(K_SIDE):
            dy = iy - R
            sy = tl.minimum(tl.maximum(row + dy, 0), H - 1)
            sy_w = sy.to(tl.int64) * W
            for ix in tl.static_range(K_SIDE):
                dx = ix - R
                k = iy * K_SIDE + ix
                sx = tl.minimum(tl.maximum(col + dx, 0), W - 1)
                w_off = (b64 * K_SQ + k) * HW + hw_offs
                w_val = tl.load(w_ptr + w_off, mask=hw_mask, other=0.0).to(tl.float32)
                x_idx = base_x + c_offs.to(tl.int64)[:, None] * HW + (sy_w + sx)[None, :]
                x_val = tl.load(x_ptr + x_idx, mask=mask_2d, other=0.0).to(tl.float32)
                acc += w_val[None, :] * x_val

        out_idx = base_x + c_offs.to(tl.int64)[:, None] * HW + hw_offs[None, :]
        tl.store(out_ptr + out_idx, acc.to(out_ptr.dtype.element_ty), mask=mask_2d)

    @triton.jit
    def _ewa_adjoint_kernel(
        y_ptr,
        w_ptr,
        out_ptr,
        B,
        C,
        H,
        W,
        HW,
        R: tl.constexpr,
        K_SIDE: tl.constexpr,
        K_SQ: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        P: tl.constexpr,
        C_BLOCK: tl.constexpr,
    ):
        """Exact gather-only adjoint of replicate-padded EWA (zero atomics, zero F.fold)."""
        pid_x = tl.program_id(0)
        pid_y = tl.program_id(1)
        pid_bc = tl.program_id(2)

        n_cb = (C + C_BLOCK - 1) // C_BLOCK
        pid_b = pid_bc // n_cb
        pid_cb = pid_bc - pid_b * n_cb

        row_start = pid_y * BLOCK_H
        col_start = pid_x * BLOCK_W
        p_offs = tl.arange(0, P)
        local_r = p_offs // BLOCK_W
        local_c = p_offs - local_r * BLOCK_W
        r_flat = row_start + local_r
        c_flat = col_start + local_c
        p_mask = (r_flat < H) & (c_flat < W)

        c_offs = pid_cb * C_BLOCK + tl.arange(0, C_BLOCK)
        c_mask = c_offs < C
        mask_2d = c_mask[:, None] & p_mask[None, :]

        b64 = pid_b.to(tl.int64)
        base_y = b64 * C * HW

        # Uniform block-level check: interior tiles (not touching row 0, H-1 or col 0, W-1)
        # execute a branchless 1-tap-per-offset gather with zero warp divergence.
        is_interior = (
            (row_start > 0)
            & (row_start + BLOCK_H < H)
            & (col_start > 0)
            & (col_start + BLOCK_W < W)
        )

        acc = tl.zeros((C_BLOCK, P), dtype=tl.float32)

        if is_interior:
            for iy in tl.static_range(K_SIDE):
                dy = iy - R
                ro = r_flat - dy
                ro_ok = (ro >= 0) & (ro < H)
                ro_cl = tl.minimum(tl.maximum(ro, 0), H - 1)
                ro_w = ro_cl.to(tl.int64) * W
                for ix in tl.static_range(K_SIDE):
                    dx = ix - R
                    k = iy * K_SIDE + ix
                    co = c_flat - dx
                    ok = p_mask & ro_ok & (co >= 0) & (co < W)
                    co_cl = tl.minimum(tl.maximum(co, 0), W - 1)
                    off = ro_w + co_cl
                    w_val = tl.load(w_ptr + (b64 * K_SQ + k) * HW + off, mask=ok, other=0.0).to(tl.float32)
                    y_idx = base_y + c_offs.to(tl.int64)[:, None] * HW + off[None, :]
                    y_val = tl.load(y_ptr + y_idx, mask=c_mask[:, None] & ok[None, :], other=0.0).to(tl.float32)
                    acc += w_val[None, :] * y_val
        else:
            # Exact replicate-padding transpose on border tiles:
            # For target pixel (r_flat, c_flat) and offset (dy, dx):
            #   if r_flat == 0:     ro in [0, min(H-1, -dy)] (or [0,0] if H==1)
            #   if r_flat == H - 1: ro in [max(0, H-1-dy), H-1]
            #   else:               ro == r_flat - dy (if in [0, H-1])
            for iy in tl.static_range(K_SIDE):
                dy = iy - R
                ro_lo = tl.where(
                    r_flat == 0,
                    0,
                    tl.where(r_flat == H - 1, tl.maximum(H - 1 - dy, 0), r_flat - dy),
                )
                ro_hi = tl.where(
                    r_flat == H - 1,
                    H - 1,
                    tl.where(r_flat == 0, tl.minimum(H - 1, -dy), r_flat - dy),
                )
                ro_lo = tl.maximum(ro_lo, 0)
                ro_hi = tl.minimum(ro_hi, H - 1)
                for ix in tl.static_range(K_SIDE):
                    dx = ix - R
                    k = iy * K_SIDE + ix
                    co_lo = tl.where(
                        c_flat == 0,
                        0,
                        tl.where(c_flat == W - 1, tl.maximum(W - 1 - dx, 0), c_flat - dx),
                    )
                    co_hi = tl.where(
                        c_flat == W - 1,
                        W - 1,
                        tl.where(c_flat == 0, tl.minimum(W - 1, -dx), c_flat - dx),
                    )
                    co_lo = tl.maximum(co_lo, 0)
                    co_hi = tl.minimum(co_hi, W - 1)

                    # At most R + 1 output indices map to any boundary pixel along each axis.
                    for ry in range(R + 1):
                        ro = ro_lo + ry
                        ro_valid = ro <= ro_hi
                        ro_cl = tl.minimum(tl.maximum(ro, 0), H - 1)
                        ro_w = ro_cl.to(tl.int64) * W
                        for rx in range(R + 1):
                            co = co_lo + rx
                            ok = p_mask & ro_valid & (co <= co_hi)
                            co_cl = tl.minimum(tl.maximum(co, 0), W - 1)
                            off = ro_w + co_cl
                            w_val = tl.load(
                                w_ptr + (b64 * K_SQ + k) * HW + off, mask=ok, other=0.0
                            ).to(tl.float32)
                            y_idx = base_y + c_offs.to(tl.int64)[:, None] * HW + off[None, :]
                            y_val = tl.load(
                                y_ptr + y_idx, mask=c_mask[:, None] & ok[None, :], other=0.0
                            ).to(tl.float32)
                            acc += w_val[None, :] * y_val

        out_off = r_flat.to(tl.int64) * W + c_flat
        out_idx = base_y + c_offs.to(tl.int64)[:, None] * HW + out_off[None, :]
        tl.store(out_ptr + out_idx, acc.to(out_ptr.dtype.element_ty), mask=mask_2d)

    @triton.jit
    def _fused_dot_partials_kernel(
        a_ptr,
        b_ptr,
        part_ptr,
        N_ELEMS,
        NUM_TILES,
        BLOCK: tl.constexpr,
    ):
        """Fused FP32 inner product accumulating per-tile sums in FP64 (zero FP64 DRAM traffic)."""
        pid_tile = tl.program_id(0)
        pid_row = tl.program_id(1)

        offs = pid_tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEMS
        base = pid_row.to(tl.int64) * N_ELEMS + offs.to(tl.int64)
        a_val = tl.load(a_ptr + base, mask=mask, other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + base, mask=mask, other=0.0).to(tl.float32)
        tile_sum = tl.sum((a_val * b_val).to(tl.float64), axis=0)
        tl.store(part_ptr + pid_row.to(tl.int64) * NUM_TILES + pid_tile, tile_sum)


def triton_apply_ewa(x: torch.Tensor, weights: torch.Tensor, radius: int) -> torch.Tensor | None:
    """Apply forward EWA `y = L_G(x)` via fused Triton kernel; returns None if unsupported."""
    if not _can_use_triton(x) or not weights.is_cuda:
        return None
    b, c, h, w = x.shape
    k_side = 2 * int(radius) + 1
    k_sq = k_side * k_side
    if weights.shape[0] != b or weights.shape[1] != k_sq or weights.shape[2] != h or weights.shape[3] != w:
        return None
    x_c = x.contiguous()
    w_c = weights.contiguous()
    out = torch.empty_like(x_c)
    hw = h * w
    block_hw = 128 if hw >= 128 else 64
    c_block = 8 if c > 4 else 4
    grid = (triton.cdiv(hw, block_hw), b, triton.cdiv(c, c_block))
    try:
        _ewa_forward_kernel[grid](
            x_c,
            w_c,
            out,
            b,
            c,
            h,
            w,
            hw,
            R=int(radius),
            K_SIDE=k_side,
            K_SQ=k_sq,
            BLOCK_HW=block_hw,
            C_BLOCK=c_block,
            num_warps=4,
        )
        return out
    except Exception as err:
        _disable_triton_after_error("triton_apply_ewa", err)
        return None


def triton_apply_ewa_adjoint(y: torch.Tensor, weights: torch.Tensor, radius: int) -> torch.Tensor | None:
    """Apply exact adjoint `x = L_G^T(y)` via gather-only Triton kernel; returns None if unsupported."""
    if not _can_use_triton(y) or not weights.is_cuda:
        return None
    b, c, h, w = y.shape
    k_side = 2 * int(radius) + 1
    k_sq = k_side * k_side
    if weights.shape[0] != b or weights.shape[1] != k_sq or weights.shape[2] != h or weights.shape[3] != w:
        return None
    y_c = y.contiguous()
    w_c = weights.contiguous()
    out = torch.empty_like(y_c)
    hw = h * w
    block_h = 8
    block_w = 16
    c_block = 8 if c > 4 else 4
    n_cb = triton.cdiv(c, c_block)
    grid = (triton.cdiv(w, block_w), triton.cdiv(h, block_h), b * n_cb)
    try:
        _ewa_adjoint_kernel[grid](
            y_c,
            w_c,
            out,
            b,
            c,
            h,
            w,
            hw,
            R=int(radius),
            K_SIDE=k_side,
            K_SQ=k_sq,
            BLOCK_H=block_h,
            BLOCK_W=block_w,
            P=block_h * block_w,
            C_BLOCK=c_block,
            num_warps=4,
        )
        return out
    except Exception as err:
        _disable_triton_after_error("triton_apply_ewa_adjoint", err)
        return None


def batched_dot_fp64(a: torch.Tensor, b: torch.Tensor, *, groups: int = 1) -> torch.Tensor:
    """Compute per-item (and optional per-group) inner product in FP64 without FP64 tensor copies.

    For `a, b` of shape `[B, G*C, H, W]`, returns `[B, G, 1, 1, 1]` when `groups > 1` or
    `[B, 1, 1, 1]` when `groups == 1` in `torch.float64`.
    Uses a fused Triton FP32-multiply / FP64-accumulate kernel on CUDA (eliminating T4's 1/32
    FP64 multiply penalty and intermediate product allocations), and falls back to
    `torch.sum(a * b, ..., dtype=torch.float64)` on CPU.
    """
    bs, ch, h, w = a.shape
    g = max(1, int(groups))
    cg = ch // g
    n_elems = cg * h * w

    if _can_use_triton(a) and b.is_cuda and a.dtype != torch.float64 and b.dtype != torch.float64:
        try:
            a_2d = a.contiguous().reshape(bs * g, n_elems)
            b_2d = b.contiguous().reshape(bs * g, n_elems)
            block = 1024
            num_tiles = triton.cdiv(n_elems, block)
            partials = torch.empty((bs * g, num_tiles), device=a.device, dtype=torch.float64)
            _fused_dot_partials_kernel[(num_tiles, bs * g)](
                a_2d,
                b_2d,
                partials,
                n_elems,
                num_tiles,
                BLOCK=block,
                num_warps=4,
            )
            res = partials.sum(dim=1)
            if g > 1:
                return res.view(bs, g, 1, 1, 1)
            return res.view(bs, 1, 1, 1)
        except Exception as err:
            _disable_triton_after_error("batched_dot_fp64", err)

    if g > 1:
        a_g = a.reshape(bs, g, cg, h, w)
        b_g = b.reshape(bs, g, cg, h, w)
        return torch.sum(a_g * b_g, dim=(2, 3, 4), keepdim=True, dtype=torch.float64)
    return torch.sum(a * b, dim=(1, 2, 3), keepdim=True, dtype=torch.float64)
