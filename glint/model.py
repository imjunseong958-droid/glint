"""GLINT 0001 Velocity Network: 4-Level Pixel-Preserving U-Net + FNO Global Bottleneck + Canonical Ref Fusion.

Addresses every structural flaw identified during the Kerf-Bridge codebase audit:
1. **Zero spatial VAE**: Full-resolution pixel-aligned residual stem/decoder in signed log-radiance HDR space.
2. **Resolution-Agnostic Spectral Global Bottleneck (`SpectralFnoBlock2d`)**: Operates at `1/8` resolution
   via 2D real FFT low-mode mixing in `O(HW log HW)` across ALL resolutions (`64^2`, `512^2`, `1080p`, `4K`) —
   eliminating the old `bh*bw <= 1024` attention guard that killed bottleneck gradients above `128x128`.
3. **Canonical-Space `paired_refs` Fusion**: Injects 3D rest-frame aligned reference appearance at `1/4` scale.
4. **Causal Motion-Warped 4D Memory (`warp_feature_backward`)**: Linear `O(T)` 1-frame-latency temporal memory
   gated by `1 - disocclusion` and flushed cleanly on `cut`/`seek`.
5. **Exact Zero-Init Homotopy**: `out_proj` is zero-initialized (`v_theta == 0` at step 0), guaranteeing
   bit-identical collapse to the Layer 1+2 + Metric-Nyquist Kalman/EWA base before training.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from glint.canonical_ref import CanonicalRefFusion, PairedRefTensor
from glint.projector import LogRadianceCodec
from glint.spec import (
    GLINT_COND_BEFORE_SURFACES,
    GLINT_COND_PHYS_CHANNELS,
    GLINT_MODES,
    GlintConfig,
)


_WARP_GRID_CACHE: dict[tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_warp_grid(
    h: int, w: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (h, w, device, dtype)
    cached = _WARP_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    ys = torch.arange(h, device=device, dtype=dtype)
    xs = torch.arange(w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    if len(_WARP_GRID_CACHE) < 16:
        _WARP_GRID_CACHE[key] = (gy, gx)
    return gy, gx


def warp_feature_backward(
    prev_feat: torch.Tensor,
    motion_bwd: torch.Tensor | None,
    disocclusion: torch.Tensor | None,
) -> torch.Tensor:
    """Causal backward warp `prev_feat(x + motion_bwd(x)) * (1 - disocclusion)`."""
    dt = prev_feat.dtype
    if dt in (torch.float16, torch.bfloat16):
        # Compute normalized grid coordinates in FP32 to avoid sub-pixel quantization and dtype mismatch under AMP.
        return warp_feature_backward(prev_feat.float(), motion_bwd, disocclusion).to(dtype=dt)
    _, _, h, w = prev_feat.shape
    if motion_bwd is None:
        warped = prev_feat
    else:
        gy, gx = _get_warp_grid(h, w, prev_feat.device, dt)
        flow = torch.nan_to_num(
            motion_bwd.to(device=prev_feat.device, dtype=dt), nan=0.0, posinf=0.0, neginf=0.0
        )
        src_x = gx.unsqueeze(0) + flow[:, 0]
        src_y = gy.unsqueeze(0) + flow[:, 1]
        norm_x = (2.0 * (src_x + 0.5) / max(1, w)) - 1.0
        norm_y = (2.0 * (src_y + 0.5) / max(1, h)) - 1.0
        grid = torch.stack([norm_x, norm_y], dim=-1)
        warped = F.grid_sample(
            prev_feat,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
    if disocclusion is not None:
        dis = torch.clamp(
            torch.nan_to_num(disocclusion.to(device=prev_feat.device, dtype=dt), nan=1.0), 0.0, 1.0
        )
        warped = warped * (1.0 - dis)
    return warped


def warp_unit_noise_backward(
    prev_noise: torch.Tensor,
    motion_bwd: torch.Tensor | None,
    disocclusion: torch.Tensor | None,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Lagrangian nearest-neighbor noise transport with exact unit-variance disocclusion refresh.

    Transports previous raw `N(0, I)` white noise via `mode='nearest'` (avoiding bilinear
    smoothing/variance collapse) and refreshes out-of-bounds or disoccluded pixels using the
    variance-preserving blend `w * warped + sqrt(1 - w^2) * fresh` (`w = 1 - disocclusion`)
    so every pixel retains exact marginal `N(0, 1)` before `H(x_0)^{-1}` projection.
    """
    b, c, h, w = prev_noise.shape
    dev, dt = prev_noise.device, prev_noise.dtype
    if generator is not None and generator.device != dev:
        fresh = torch.randn((b, c, h, w), device=generator.device, dtype=dt, generator=generator).to(dev)
    else:
        fresh = torch.randn((b, c, h, w), device=dev, dtype=dt, generator=generator)

    if motion_bwd is None:
        warped = prev_noise
        in_bounds = torch.ones((b, 1, h, w), device=dev, dtype=dt)
    else:
        gy, gx = _get_warp_grid(h, w, dev, dt)
        flow = torch.nan_to_num(motion_bwd.to(device=dev, dtype=dt), nan=0.0, posinf=0.0, neginf=0.0)
        src_x = gx.unsqueeze(0) + flow[:, 0]
        src_y = gy.unsqueeze(0) + flow[:, 1]
        norm_x = (2.0 * (src_x + 0.5) / max(1, w)) - 1.0
        norm_y = (2.0 * (src_y + 0.5) / max(1, h)) - 1.0
        grid = torch.stack([norm_x, norm_y], dim=-1)
        warped = F.grid_sample(
            prev_noise,
            grid,
            mode="nearest",
            padding_mode="border",
            align_corners=False,
        )
        in_bounds = (
            (norm_x.abs() <= 1.0) & (norm_y.abs() <= 1.0)
        ).to(dtype=dt).unsqueeze(1)

    if disocclusion is not None:
        dis = torch.clamp(torch.nan_to_num(disocclusion.to(device=dev, dtype=dt), nan=1.0), 0.0, 1.0)
        keep_w = (1.0 - dis) * in_bounds
    else:
        keep_w = in_bounds

    fresh_w = torch.sqrt(torch.clamp(1.0 - keep_w * keep_w, min=0.0))
    return keep_w * warped + fresh_w * fresh


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, dtype=torch.float32)
            / max(1, half - 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        freqs = self.freqs.to(device=t.device, dtype=t.dtype)
        args = t.view(-1, 1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class MetricAdaResBlock(nn.Module):
    """Pixel-aligned GroupNorm residual block with AdaGN `(time + mode)` modulation."""

    def __init__(self, channels: int, cond_dim: int) -> None:
        super().__init__()
        groups = min(8, channels)
        while groups > 1 and channels % groups != 0:
            groups -= 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="replicate")
        self.ada = nn.Linear(cond_dim, channels * 2)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, padding_mode="replicate")

    def forward(self, x: torch.Tensor, c_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.ada(c_emb).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        return x + self.conv2(F.silu(h))


_compiler_disable = (
    getattr(getattr(torch, "compiler", None), "disable", None)
    or getattr(getattr(torch, "_dynamo", None), "disable", None)
    or (lambda fn: fn)
)


def apply_channels_last_4d(module: nn.Module) -> nn.Module:
    """Convert only 4D `nn.Conv2d` submodules to `channels_last` (NHWC) memory format.

    PyTorch's `nn.Module.to(memory_format=torch.channels_last)` attempts to apply 4D
    `channels_last` to 5D tensors as well, raising
    `RuntimeError: required rank 4 tensor to use channels_last format` on 5D spectral
    weights (`SpectralFnoBlock2d.w_x` / `w_y`). Converting `nn.Conv2d` submodules
    preserves 5D FNO parameters in contiguous format while enabling NHWC Tensor Cores
    across all 2D convolutions.
    """
    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            sub.to(memory_format=torch.channels_last)
    return module


class SpectralFnoBlock2d(nn.Module):
    """Resolution-agnostic Factorized Group-AFNO global mixing block (Tran et al. ICLR 2023).

    Splits 2D global mixing into group-diagonal 1D real FFT along X and 1D real FFT along Y
    using even-symmetric Neumann mirror extension (`[x, flip(x)]`) so non-periodic image
    borders have exact C^0 continuity with zero periodic wrap-around Gibbs ringing, running
    in `O(HW log(H + W))` across arbitrary resolutions (`64^2` to `4K`) while storing pure
    real/imag float tensors for `.kmdl` FP16/FP32 portability.
    """

    def __init__(self, channels: int, modes: int = 12, groups: int = 8) -> None:
        super().__init__()
        self.channels = int(channels)
        self.modes = max(2, int(modes))
        g = min(groups, channels)
        while g > 1 and channels % g != 0:
            g -= 1
        self.groups = g
        cg = channels // g
        scale = 1.0 / math.sqrt(cg * 2.0)
        self.w_x = nn.Parameter(torch.randn(g, cg, cg, self.modes, 2) * scale)
        self.w_y = nn.Parameter(torch.randn(g, cg, cg, self.modes, 2) * scale)
        self.bypass = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(g, channels)

    @staticmethod
    def _cmul_1d(x_ft: torch.Tensor, w_ri: torch.Tensor) -> torch.Tensor:
        # x_ft: [B, G, Cg, S, M], w_ri: [G, Cg, Cg, M, 2] -> cuBLAS batched GEMM (`torch.bmm`).
        b, g, cg, s, m = x_ft.shape
        gm = g * m
        bs = b * s
        # Force FP32 inside autocast so `torch.bmm` never downcasts to FP16 -> ComplexHalf.
        with torch.amp.autocast(device_type=x_ft.device.type, enabled=False):
            # Rearrange to [G*M, B*S, Cg] and [G*M, Cg, Cg] for direct batched matmul.
            xr = x_ft.real.float().permute(1, 4, 0, 3, 2).reshape(gm, bs, cg)
            xi = x_ft.imag.float().permute(1, 4, 0, 3, 2).reshape(gm, bs, cg)
            wr = w_ri[..., 0].float().permute(0, 3, 1, 2).reshape(gm, cg, cg)
            wi = w_ri[..., 1].float().permute(0, 3, 1, 2).reshape(gm, cg, cg)
            out_r = torch.bmm(xr, wr) - torch.bmm(xi, wi)
            out_i = torch.bmm(xr, wi) + torch.bmm(xi, wr)
            out_r = out_r.view(g, m, b, s, cg).permute(2, 0, 4, 3, 1).contiguous()
            out_i = out_i.view(g, m, b, s, cg).permute(2, 0, 4, 3, 1).contiguous()
            return torch.complex(out_r, out_i)

    @_compiler_disable
    def _spectral_mix(self, x_norm: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x_norm.shape
        g = self.groups
        cg = c // g
        with torch.amp.autocast(device_type=x_norm.device.type, enabled=False):
            # `.reshape` safely handles `channels_last` (NHWC) feature maps without stride errors.
            xg = x_norm.float().reshape(b, g, cg, h, w)

            # Even-symmetric Neumann mirror extension along width (X) prevents periodic Gibbs ringing.
            xg_x = torch.cat([xg, xg.flip(-1)], dim=-1)
            fx = torch.fft.rfft(xg_x, dim=-1, norm="ortho")
            mx = min(self.modes, fx.shape[-1])
            mixed_x = self._cmul_1d(fx[..., :mx], self.w_x[:, :, :, :mx])
            if mx < fx.shape[-1]:
                pad_x = mixed_x.new_zeros((*fx.shape[:-1], fx.shape[-1] - mx))
                out_fx = torch.cat([mixed_x, pad_x], dim=-1)
            else:
                out_fx = mixed_x
            spec_x = torch.fft.irfft(out_fx, n=2 * w, dim=-1, norm="ortho")[..., :w]

            # Even-symmetric Neumann mirror extension along height (Y).
            xg_t = xg.transpose(-2, -1)
            xg_y = torch.cat([xg_t, xg_t.flip(-1)], dim=-1)
            fy = torch.fft.rfft(xg_y, dim=-1, norm="ortho")
            my = min(self.modes, fy.shape[-1])
            mixed_y = self._cmul_1d(fy[..., :my], self.w_y[:, :, :, :my])
            if my < fy.shape[-1]:
                pad_y = mixed_y.new_zeros((*fy.shape[:-1], fy.shape[-1] - my))
                out_fy = torch.cat([mixed_y, pad_y], dim=-1)
            else:
                out_fy = mixed_y
            spec_y = torch.fft.irfft(out_fy, n=2 * h, dim=-1, norm="ortho")[..., :h].transpose(-2, -1)

            return (spec_x + spec_y).reshape(b, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        bypass_out = self.bypass(x_norm)
        spec = self._spectral_mix(x_norm).to(dtype=bypass_out.dtype)
        return x + F.silu(spec + bypass_out)


# Where a surface sends on less than about this much, its light is told by those around it.
_DARK = 0.02
_BASE, _DIFFUSE, _INSIDE, _PBR = slice(0, 3), slice(3, 6), slice(12, 15), slice(19, 23)
_ALBEDO = slice(GLINT_COND_BEFORE_SURFACES, GLINT_COND_BEFORE_SURFACES + 3)


def light_that_came(sent: torch.Tensor, albedo: torch.Tensor) -> torch.Tensor:
    """The light that came to each pixel's surfaces, of what they `sent` on every way.

    That is `sent` over `albedo`: `indirect_diffuse`, and `sss_radiance` of those lit from inside.

    A black surface does not say what came to it. The nearer a surface is to black, the more it is
    given the light of the 9x9 pixels about it: all they sent on over all they would send on.
    """
    sent = torch.clamp(torch.nan_to_num(sent, nan=0.0, posinf=1e4, neginf=0.0), min=0.0)
    around = F.avg_pool2d(torch.cat([sent, albedo], dim=1), 9, stride=1, padding=4)
    near = around[:, :3] / (around[:, 3:] + 1e-4)
    return (sent + _DARK * near) / (albedo + _DARK)


def light_on_surface(
    change: torch.Tensor, base: torch.Tensor, sent: torch.Tensor, albedo: torch.Tensor
) -> torch.Tensor:
    """What `change` of the light that came to a surface does to the picture, both in `log1p`.

    A pixel is `L = r E + S`: the light `E` that came to it by the share `r` it sends on every way
    (`albedo`), and the rest. Changing `log1p(E)` by `d` changes `log1p(L)` by exactly

        log1p(g (e^d - 1)),   g = r (1 + E) / (1 + L) = (r + r E) / (1 + L),

    where `r E` is what it `sent`, so nothing is divided by a colour that may be black. `g` is
    from 0 to 1. An error of the light is then one smooth `d` across any texture, and no texture
    can be blurred by it. `base` is `log1p` of `L`.
    """
    share = torch.clamp((albedo + sent) * torch.exp(-base.abs()), 0.0, 1.0)
    return torch.log1p(share * torch.expm1(torch.clamp(change, -10.0, 20.0)))


def pack_conditioning_tensors(
    base_log_rgb: torch.Tensor,
    *,
    indirect_diffuse: torch.Tensor | None = None,
    indirect_specular: torch.Tensor | None = None,
    volume_radiance: torch.Tensor | None = None,
    sss_radiance: torch.Tensor | None = None,
    albedo: torch.Tensor | None = None,
    normals_cam: torch.Tensor | None = None,
    depth: torch.Tensor | None = None,
    pbr: torch.Tensor | None = None,
    disocclusion: torch.Tensor | None = None,
    gates: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Pack physical Stream A + B tensors into the 35-channel `cond_phys` tensor.

    A surface whose colour nobody said is taken as white.
    """
    b, _, h, w = base_log_rgb.shape
    dev, dt = base_log_rgb.device, base_log_rgb.dtype

    def zero(c: int) -> torch.Tensor:
        return torch.zeros((b, c, h, w), device=dev, dtype=dt)

    def opt_log(t: torch.Tensor | None) -> torch.Tensor:
        return LogRadianceCodec.encode(t) if t is not None else zero(3)

    idiff = opt_log(indirect_diffuse)
    ispec = opt_log(indirect_specular)
    ivol = opt_log(volume_radiance)
    isss = opt_log(sss_radiance)
    nrm = torch.nan_to_num(normals_cam, nan=0.0) if normals_cam is not None else zero(3)
    if depth is not None:
        d_clean = torch.where(torch.isfinite(depth) & (depth > 0.0), depth, torch.zeros_like(depth))
        d_log = torch.log1p(torch.clamp(d_clean, 0.0, 1e4))
    else:
        d_log = zero(1)
    if pbr is not None:
        pbr_t = torch.nan_to_num(pbr, nan=0.0)
        pbr_t = torch.cat([pbr_t[:, :3], torch.log1p(torch.clamp(pbr_t[:, 3:4], 0.0, 1e4))], dim=1)
    else:
        pbr_t = zero(4)
    if albedo is not None:
        colour = torch.clamp(torch.nan_to_num(albedo, nan=0.0), 0.0, 1.0)
    else:
        colour = torch.ones((b, 3, h, w), device=dev, dtype=dt)
    sent = [torch.nan_to_num(t, nan=0.0) for t in (indirect_diffuse, sss_radiance) if t is not None]
    came = torch.log1p(light_that_came(sum(sent), colour)) if sent else zero(3)
    dis_t = (
        torch.clamp(torch.nan_to_num(disocclusion, nan=0.0), 0.0, 1.0)
        if disocclusion is not None
        else zero(1)
    )

    if gates is not None:
        m_obs = gates["m_obs"]
        lmax = torch.log1p(torch.clamp(gates["lam_max"], 0.0, 1e4))
        lmin = torch.log1p(torch.clamp(gates["lam_min"], 0.0, 1e4))
        ux, uy = gates["u_max"][:, 0:1], gates["u_max"][:, 1:2]
        cos2t = ux * ux - uy * uy
        sin2t = 2.0 * ux * uy
    else:
        m_obs, lmax, lmin, cos2t, sin2t = zero(1), zero(1), zero(1), zero(1), zero(1)

    return torch.cat(
        [
            base_log_rgb,
            idiff,
            ispec,
            ivol,
            isss,
            nrm,
            d_log,
            pbr_t,
            dis_t,
            m_obs,
            lmax,
            lmin,
            cos2t,
            sin2t,
            colour,
            came,
        ],
        dim=1,
    )


class GlintVelocityNet(nn.Module):
    """4-Level Pixel-Preserving GLINT 0001 Velocity Network `v_theta(x_t, t, cond, refs, mem)`."""

    def __init__(self, cfg: GlintConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d0 = cfg.base_dim
        d1 = cfg.base_dim * 2
        d2 = cfg.base_dim * 3
        d3 = cfg.base_dim * 4
        td = cfg.time_dim

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(td),
            nn.Linear(td, td),
            nn.SiLU(),
            nn.Linear(td, td),
        )
        self.mode_emb = nn.Embedding(len(GLINT_MODES), td)

        # Level 0 (1x)
        told = GLINT_COND_PHYS_CHANNELS if cfg.surface_light else GLINT_COND_BEFORE_SURFACES
        self.stem = nn.Conv2d(
            3 + told + cfg.mem_dim, d0, kernel_size=3, padding=1, padding_mode="replicate"
        )
        self.enc0 = MetricAdaResBlock(d0, td)

        # Level 1 (1/2x)
        self.down1 = nn.Conv2d(d0, d1, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.enc1 = MetricAdaResBlock(d1, td)

        # Level 2 (1/4x) + Canonical-Space 3D Reference Cross-Attention
        self.down2 = nn.Conv2d(d1, d2, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.enc2 = MetricAdaResBlock(d2, td)
        self.ref_fusion = (
            CanonicalRefFusion(d2, ref_dim=cfg.ref_dim, max_tokens=cfg.max_ref_tokens)
            if cfg.use_canonical_refs
            else None
        )

        # Level 3 (1/8x) + Resolution-Agnostic Spectral Global Bottleneck (FNO-2D)
        self.down3 = nn.Conv2d(d2, d3, kernel_size=3, stride=2, padding=1, padding_mode="replicate")
        self.mid1 = MetricAdaResBlock(d3, td)
        self.mid_fno = (
            SpectralFnoBlock2d(d3, modes=cfg.fno_modes) if cfg.use_fno_bottleneck else None
        )
        self.mid2 = MetricAdaResBlock(d3, td)

        # Decoder (1/4x -> 1/2x -> 1x)
        self.up2_proj = nn.Conv2d(d3 + d2, d2, kernel_size=1)
        self.dec2 = MetricAdaResBlock(d2, td)
        self.up1_proj = nn.Conv2d(d2 + d1, d1, kernel_size=1)
        self.dec1 = MetricAdaResBlock(d1, td)
        self.up0_proj = nn.Conv2d(d1 + d0, d0, kernel_size=1)
        self.dec0 = MetricAdaResBlock(d0, td)

        # Blocks past the first of each level, by its name; none at a depth of 1.
        self.deeper = nn.ModuleDict(
            {
                name: nn.ModuleList(MetricAdaResBlock(d, td) for _ in range(cfg.depth - 1))
                for name, d in (
                    ("enc0", d0),
                    ("enc1", d1),
                    ("enc2", d2),
                    ("mid2", d3),
                    ("dec2", d2),
                    ("dec1", d1),
                    ("dec0", d0),
                )
            }
            if cfg.depth > 1
            else {}
        )

        self.mem_head = nn.Conv2d(d0, cfg.mem_dim, kernel_size=3, padding=1, padding_mode="replicate")
        # The change of the light on the surface, then that of all else.
        self.out_proj = nn.Conv2d(d0, 6 if cfg.surface_light else 3, kernel_size=3, padding=1, padding_mode="replicate")
        # Exact zero-init homotopy: step 0 produces identically zero residual velocity and zero temporal memory
        # so Stage 1 single-frame validation never injects untrained random memory into multi-frame rollouts.
        nn.init.zeros_(self.mem_head.weight)
        nn.init.zeros_(self.mem_head.bias)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        # Optional compiled pure-tensor subgraphs (kept outside `self._modules` / `state_dict`).
        object.__setattr__(self, "_compiled_encode", None)
        object.__setattr__(self, "_compiled_decode", None)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(super().__getstate__())
        state["_compiled_encode"] = None
        state["_compiled_decode"] = None
        return state

    def compile_subgraphs(
        self,
        *,
        mode: str | None = "default",
        **compile_kwargs: Any,
    ) -> "GlintVelocityNet":
        """Compile only the static-shape, zero-graph-break encoder and decoder subgraphs.

        Keeps dynamic-length `CanonicalRefFusion` (`paired_refs`) and complex-FFT
        `SpectralFnoBlock2d` outside compiled boundaries so TorchDynamo never triggers
        recompilation storms when `len(paired_refs)` or `prev_mem` varies across steps or
        DDP ranks.
        """
        if not hasattr(torch, "compile"):
            return self
        kwargs = dict(compile_kwargs)
        if mode is not None and kwargs.get("backend", "inductor") == "inductor":
            kwargs["mode"] = mode
        enc = torch.compile(self._encode_stem_to_l2, **kwargs)
        dec = torch.compile(self._decode_from_l3, **kwargs)
        object.__setattr__(self, "_compiled_encode", enc)
        object.__setattr__(self, "_compiled_decode", dec)
        return self

    def disable_compile(self) -> "GlintVelocityNet":
        """Disable compiled subgraphs and revert to eager execution."""
        object.__setattr__(self, "_compiled_encode", None)
        object.__setattr__(self, "_compiled_decode", None)
        return self

    @property
    def is_compiled(self) -> bool:
        return self._compiled_encode is not None and self._compiled_decode is not None

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def footprint_bytes_fp16(self) -> int:
        return self.num_parameters() * 2

    def _level(self, name: str, h: torch.Tensor, c_emb: torch.Tensor) -> torch.Tensor:
        """The blocks of one level, in turn."""
        h = getattr(self, name)(h, c_emb)
        if name in self.deeper:
            for block in self.deeper[name]:
                h = block(h, c_emb)
        return h

    def _encode_stem_to_l2(
        self,
        inp: torch.Tensor,
        t: torch.Tensor,
        mode_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_emb = self.time_mlp(t) + self.mode_emb(mode_idx)
        h0 = self._level("enc0", self.stem(inp), c_emb)
        h1 = self._level("enc1", self.down1(h0), c_emb)
        h2 = self._level("enc2", self.down2(h1), c_emb)
        return h0, h1, h2, c_emb

    def _decode_from_l3(
        self,
        h3: torch.Tensor,
        h2: torch.Tensor,
        h1: torch.Tensor,
        h0: torch.Tensor,
        c_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h3 = self._level("mid2", h3, c_emb)

        u2 = F.interpolate(h3, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self._level("dec2", self.up2_proj(torch.cat([u2, h2], dim=1)), c_emb)
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self._level("dec1", self.up1_proj(torch.cat([u1, h1], dim=1)), c_emb)
        u0 = F.interpolate(u1, size=h0.shape[-2:], mode="bilinear", align_corners=False)
        u0 = self._level("dec0", self.up0_proj(torch.cat([u0, h0], dim=1)), c_emb)

        raw_v = self.out_proj(u0)
        next_mem = torch.tanh(self.mem_head(u0))
        return raw_v, next_mem, u0

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond_phys: torch.Tensor,
        mode_id: torch.Tensor,
        *,
        prev_mem: torch.Tensor | None = None,
        prev_u0: torch.Tensor | None = None,
        prev_motion_bwd: torch.Tensor | None = None,
        prev_disocc: torch.Tensor | None = None,
        prev_keep_mask: torch.Tensor | None = None,
        canonical_xyz: torch.Tensor | None = None,
        entity_id: torch.Tensor | None = None,
        paired_refs: list[PairedRefTensor] | None = None,
        return_u0: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h, w = x_t.shape
        use_nhwc = x_t.is_cuda and self.stem.weight.is_contiguous(memory_format=torch.channels_last)
        if prev_mem is None:
            if prev_u0 is not None:
                # 1-step-truncated differentiable temporal memory: evaluates `mem_head` on detached
                # `u0_{t-1}` inside the current forward pass so `mem_head` receives exact gradients
                # with 1x VRAM and zero DDP `find_unused_parameters` or compile graph issues.
                u0_in = prev_u0.to(device=x_t.device, dtype=x_t.dtype)
                if use_nhwc:
                    u0_in = u0_in.to(memory_format=torch.channels_last)
                mem_raw = torch.tanh(self.mem_head(u0_in))
                prev_mem = warp_feature_backward(
                    mem_raw.to(dtype=x_t.dtype), prev_motion_bwd, prev_disocc
                )
                if prev_keep_mask is not None:
                    prev_mem = prev_mem * prev_keep_mask.to(
                        device=prev_mem.device, dtype=prev_mem.dtype
                    )
            else:
                prev_mem = torch.zeros(
                    (b, self.cfg.mem_dim, h, w), device=x_t.device, dtype=x_t.dtype
                )

        mode_idx = (
            mode_id if mode_id.device == x_t.device else mode_id.to(device=x_t.device, non_blocking=True)
        )
        if self.cfg.surface_light:
            told = cond_phys
        else:
            # Such a net was trained on files of Kerf's from when it said nothing of materials.
            told = cond_phys[:, :GLINT_COND_BEFORE_SURFACES].clone()
            told[:, _PBR] = 0.0
        inp = torch.cat([x_t, told, prev_mem], dim=1)
        if use_nhwc:
            inp = inp.to(memory_format=torch.channels_last)
        else:
            inp = inp.contiguous()

        enc_fn = self._compiled_encode if self._compiled_encode is not None else self._encode_stem_to_l2
        h0, h1, h2, c_emb = enc_fn(inp, t, mode_idx)

        if self.ref_fusion is not None and paired_refs:
            h2 = self.ref_fusion(h2, canonical_xyz, entity_id, paired_refs)
            if use_nhwc and not h2.is_contiguous(memory_format=torch.channels_last):
                h2 = h2.to(memory_format=torch.channels_last)
            elif not use_nhwc and not h2.is_contiguous():
                h2 = h2.contiguous()

        h3 = self.mid1(self.down3(h2), c_emb)
        if self.mid_fno is not None:
            h3 = self.mid_fno(h3)
        if use_nhwc and not h3.is_contiguous(memory_format=torch.channels_last):
            h3 = h3.to(memory_format=torch.channels_last)
        elif not use_nhwc and not h3.is_contiguous():
            h3 = h3.contiguous()

        dec_fn = self._compiled_decode if self._compiled_decode is not None else self._decode_from_l3
        raw_v, next_mem, u0 = dec_fn(h3, h2, h1, h0, c_emb)
        if self.cfg.surface_light:
            with torch.autocast(raw_v.device.type, enabled=False):
                both, said = raw_v.to(x_t.dtype), cond_phys.to(x_t.dtype)
                sent = torch.expm1(said[:, _DIFFUSE]) + torch.expm1(said[:, _INSIDE])
                raw_v = both[:, 3:] + light_on_surface(both[:, :3], said[:, _BASE], sent, said[:, _ALBEDO])
        if return_u0:
            return raw_v, next_mem, u0.detach()
        return raw_v, next_mem
