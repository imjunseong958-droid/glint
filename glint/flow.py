"""GLINT 0002 Flow Matcher: Stochastic Null-Space Residual Flow, Wavelet Texture Loss, ReFlow & 1–4 NFE ODE Sampler."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from glint.canonical_ref import PairedRefTensor
from glint.model import GlintVelocityNet
from glint.projector import LogRadianceCodec, MetricNyquistOrthogonalProjector
from glint.spec import GlintConfig


def _haar_high_bands(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact orthonormal 2D Haar wavelet detail subbands `(LH, HL, HH)` on even-cropped tensor."""
    h2 = (x.shape[-2] // 2) * 2
    w2 = (x.shape[-1] // 2) * 2
    xc = x[..., :h2, :w2]
    tl = xc[..., 0::2, 0::2]
    tr = xc[..., 0::2, 1::2]
    bl = xc[..., 1::2, 0::2]
    br = xc[..., 1::2, 1::2]
    lh = 0.5 * ((tl + tr) - (bl + br))
    hl = 0.5 * ((tl + bl) - (tr + br))
    hh = 0.5 * ((tl + br) - (tr + bl))
    return lh, hl, hh


def _compute_texture_losses(
    x1_hat: torch.Tensor,
    x1: torch.Tensor,
    active_w: torch.Tensor,
    t_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Active-masked spatial gradient L1 + multi-scale Haar wavelet detail & local RMS energy loss.

    Operates directly in signed log-radiance space where differences encode exposure-invariant
    Weber contrast across 5+ decades of sunlit HDR. Matching local patch wavelet RMS energy
    prevents stochastic high-frequency micro-texture in `ker(L_G)` from collapsing to blurry mean.
    """
    c = max(1, int(x1_hat.shape[1]))
    zero = x1_hat.new_zeros(())

    # 1. Active-masked 1px spatial gradient fidelity (weighted per sample by t_weight).
    grad_loss = zero
    if x1_hat.shape[-1] > 1:
        dx_hat = x1_hat[:, :, :, 1:] - x1_hat[:, :, :, :-1]
        dx_tgt = x1[:, :, :, 1:] - x1[:, :, :, :-1]
        wx = 0.5 * (active_w[:, :, :, 1:] + active_w[:, :, :, :-1]) * t_weight
        grad_loss = grad_loss + ((dx_hat - dx_tgt).abs() * wx).sum() / (wx.sum().clamp(min=1e-6) * c)
    if x1_hat.shape[-2] > 1:
        dy_hat = x1_hat[:, :, 1:, :] - x1_hat[:, :, :-1, :]
        dy_tgt = x1[:, :, 1:, :] - x1[:, :, :-1, :]
        wy = 0.5 * (active_w[:, :, 1:, :] + active_w[:, :, :-1, :]) * t_weight
        grad_loss = grad_loss + ((dy_hat - dy_tgt).abs() * wy).sum() / (wy.sum().clamp(min=1e-6) * c)

    # 2. Multi-scale Haar detail L1 + local 3x3 patch wavelet RMS energy matching (up to 3 dyadic scales).
    xh, xt, ws = x1_hat, x1, active_w
    wav_acc = zero
    n_scales = 0
    for _ in range(3):
        h_s, w_s = xh.shape[-2], xh.shape[-1]
        if h_s < 2 or w_s < 2:
            break
        h2, w2 = (h_s // 2) * 2, (w_s // 2) * 2
        lh_h, hl_h, hh_h = _haar_high_bands(xh)
        lh_t, hl_t, hh_t = _haar_high_bands(xt)
        w_sub = F.avg_pool2d(ws[..., :h2, :w2], kernel_size=2) * t_weight
        w_den = w_sub.sum().clamp(min=1e-6) * c
        scale_loss = zero
        for bh, bt in ((lh_h, lh_t), (hl_h, hl_t), (hh_h, hh_t)):
            l1_band = ((bh - bt).abs() * w_sub).sum() / w_den
            if min(bh.shape[-2], bh.shape[-1]) >= 3:
                ms_h = F.avg_pool2d(bh * bh, kernel_size=3, stride=1, padding=1, count_include_pad=False)
                ms_t = F.avg_pool2d(bt * bt, kernel_size=3, stride=1, padding=1, count_include_pad=False)
            else:
                ms_h = (bh * bh).mean(dim=(-2, -1), keepdim=True)
                ms_t = (bt * bt).mean(dim=(-2, -1), keepdim=True)
            rms_h = torch.sqrt(ms_h + 1e-6)
            rms_t = torch.sqrt(ms_t + 1e-6)
            energy_band = ((rms_h - rms_t).abs() * w_sub).sum() / w_den
            scale_loss = scale_loss + (l1_band + 0.5 * energy_band) / 3.0
        wav_acc = wav_acc + scale_loss
        n_scales += 1
        if min(h2, w2) < 4:
            break
        xh = F.avg_pool2d(xh[..., :h2, :w2], kernel_size=2)
        xt = F.avg_pool2d(xt[..., :h2, :w2], kernel_size=2)
        ws = F.avg_pool2d(ws[..., :h2, :w2], kernel_size=2)

    wavelet_loss = wav_acc / max(1, n_scales)
    return grad_loss, wavelet_loss


# Past this much brighter than made, in log light, a target pulls no harder: a firefly is not to
# outweigh a batch. Light more than e^2 times what is made is so learned as less than its mean.
_MOST_PULL = 2.0


def _off_the_mean(d: torch.Tensor) -> torch.Tensor:
    """`2 (e^d - d - 1)` of the log light `d` a target has over what was made; `d^2` where small.

    It is the Itakura-Saito divergence of `1 + L`, and so a Bregman one: of all losses those alone
    are least at the mean of what is aimed at (Banerjee et al. 2005). A path-traced target is right
    in its mean, `E[T]`, and `d^2` is least at the mean of `log(1 + T)`, which is darker by Jensen's
    inequality, about `Var(T) / (2 (1 + T)^2)` in log light; `|d|` is least at the median.
    """
    held = torch.clamp(d, max=_MOST_PULL)
    return 2.0 * (torch.expm1(held) - held + math.expm1(_MOST_PULL) * (d - held))


def _unwrap_module(mod: nn.Module) -> nn.Module:
    """Unwrap DDP (`.module`) and `torch.compile` (`._orig_mod`) wrappers cleanly."""
    while True:
        if hasattr(mod, "module") and isinstance(mod.module, nn.Module):
            mod = mod.module
        elif hasattr(mod, "_orig_mod") and isinstance(mod._orig_mod, nn.Module):
            mod = mod._orig_mod
        else:
            return mod


class GlintFlowMatcher(nn.Module):
    """Unified GLINT 0002 trainer (Stage 1/2/3) and 1–4 NFE ODE sampler."""

    def __init__(self, cfg: GlintConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.net = GlintVelocityNet(cfg)
        self.projector = MetricNyquistOrthogonalProjector(
            radius=cfg.ewa_radius,
            prior_tau=cfg.prior_tau,
            cg_iters=cfg.proj_cg_iters,
            lock_stiffness=cfg.proj_lock_stiffness,
            linear_hdr_tangent=cfg.linear_hdr_tangent,
            strang_fix_ewa=cfg.strang_fix_ewa,
            fisher_exposure_norm=cfg.fisher_exposure_norm,
            dual_woodbury_proj=cfg.dual_woodbury_proj,
            physics_anchor_weight=cfg.physics_anchor_weight,
        )
        # Replaceable hook so `train.py` can optionally `torch.compile` the multi-scale Haar loss.
        self._texture_loss_fn = _compute_texture_losses

    @property
    def projects_once(self) -> bool:
        """Whether the net is trained on `x1 - x0` as it is, and only what is served is projected.

        `Pi` is linear and, held at `x0`, a function of what the net is given. So
        `Pi E[x1 - x0 | given] = E[Pi (x1 - x0) | given]`: the best net projected afterwards is the
        best net of those trained through the projection, and no training step has to solve for it.
        """
        return self.cfg.project_once and self.cfg.residual_x1_param and self.cfg.frozen_tangent_bridge

    def _sample_time(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.cfg.logit_normal_time:
            t_ln = torch.sigmoid(torch.randn((batch_size,), device=device, dtype=dtype)).clamp(1e-3, 1.0 - 1e-3)
            u = torch.rand((batch_size,), device=device, dtype=dtype)
            t_unif = torch.rand((batch_size,), device=device, dtype=dtype).clamp(0.0, 1.0 - 1e-3)
            # 15% exact t=0 (matches 2-step Heun step-0 evaluation at z0 = x0 + sigma0*eps0),
            # 15% uniform tail coverage, 70% Logit-Normal(0, 1) mid-t focus.
            return torch.where(u < 0.15, torch.zeros_like(t_ln), torch.where(u < 0.30, t_unif, t_ln))
        return torch.rand((batch_size,), device=device, dtype=dtype).clamp(1e-3, 1.0 - 1e-3)

    @staticmethod
    def _but_nothing(change: torch.Tensor, gates: dict[str, Any]) -> torch.Tensor:
        """`change`, and none where the engine drew nothing (`glint.baseline.nothing_drawn`)."""
        nothing = gates.get("nothing")
        return change if nothing is None else change.masked_fill(nothing, 0.0)

    def compute_training_loss(
        self,
        l_init_rgb: torch.Tensor,
        target_rgb: torch.Tensor,
        cond_phys: torch.Tensor,
        gates: dict[str, Any],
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
        bridge_sigma: float | None = None,
        init_noise_sigma: float | None = None,
        init_noise: torch.Tensor | None = None,
        return_next_mem: bool = False,
        return_u0: bool = False,
        use_amp: bool = False,
        solve_ctx: dict[str, Any] | None = None,
        defer_metrics_sync: bool = False,
        allow_sync: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]] | tuple[torch.Tensor, dict[str, Any], torch.Tensor]:
        """Frozen-Tangent Stochastic Null-Space Residual Flow Matching loss.

        When `cfg.residual_x1_param=True` (default), initializes `z0 = x0 + sigma0 * eps0`
        with `eps0 ~ N(0, H(x0)^{-1})`, interpolates `x_t = (1 - t) z0 + t x1`, and trains the
        network to predict the clean null-space residual `Delta_theta = Pi(net(x_t, t)) ~= Pi(x1 - x0)`.
        This preserves exact zero-init homotopy (`Delta_theta == 0 => x(1) == x0`) while breaking
        conditional-mean blur collapse on real multimodal micro-textures.
        """
        x0 = LogRadianceCodec.encode(l_init_rgb)
        x1 = LogRadianceCodec.encode(target_rgb)
        b = x0.shape[0]
        t = self._sample_time(b, x0.device, x0.dtype)
        t_view = t.view(b, 1, 1, 1)

        # Frozen-Tangent metric anchor H(x0) yields an exact flat Euclidean transport metric
        # with zero Itô Christoffel/metric-divergence bias; post-ODE GN retraction handles curvature.
        shared_ctx = (
            solve_ctx
            if solve_ctx is not None
            else (
                self.projector.prepare_solve_context(gates, u_state=x0)
                if self.cfg.frozen_tangent_bridge and not self.projects_once
                else None
            )
        )

        target_v: torch.Tensor | None = None
        if self.cfg.residual_x1_param:
            sigma0 = self.cfg.init_noise_sigma if init_noise_sigma is None else float(init_noise_sigma)
            if init_noise is not None:
                noise = init_noise.to(device=x0.device, dtype=x0.dtype)
                z0 = x0 + sigma0 * self._but_nothing(noise, gates)
            elif sigma0 > 0.0:
                if self.projects_once:
                    eps0 = self.projector.shape_noise(torch.randn_like(x0), gates, u_state=x0)
                elif self.cfg.frozen_tangent_bridge:
                    # Fuse `eps0` sampling + `target_v = Pi(x1 - x0)` into ONE 6-channel Dual Woodbury PCG solve!
                    with torch.no_grad():
                        eps0, target_v = self.projector.sample_bridge_noise_and_project(
                            x1 - x0,
                            gates,
                            u_state=x0,
                            solve_ctx=shared_ctx,
                        )
                else:
                    eps0 = self.projector.sample_bridge_noise(
                        x0.shape,
                        gates,
                        u_state=x0,
                        device=x0.device,
                        dtype=x0.dtype,
                        solve_ctx=shared_ctx,
                    )
                z0 = x0 + sigma0 * self._but_nothing(eps0, gates)
            else:
                z0 = x0
            x_t = (1.0 - t_view) * z0 + t_view * x1
            # Optional mid-bridge fallback noise only when init noise is disabled.
            sigma_b = self.cfg.bridge_sigma if bridge_sigma is None else float(bridge_sigma)
            if sigma0 == 0.0 and init_noise is None and sigma_b > 0.0:
                eps_proj = self.projector.sample_bridge_noise(
                    x0.shape,
                    gates,
                    u_state=x0 if self.cfg.frozen_tangent_bridge else x_t,
                    device=x0.device,
                    dtype=x0.dtype,
                    solve_ctx=shared_ctx,
                )
                x_t = x_t + sigma_b * torch.sqrt(torch.clamp(t_view * (1.0 - t_view), min=0.0)) * eps_proj
        else:
            x_bar = (1.0 - t_view) * x0 + t_view * x1
            sigma = self.cfg.bridge_sigma if bridge_sigma is None else float(bridge_sigma)
            u_anchor = x0 if self.cfg.frozen_tangent_bridge else x_bar
            if sigma > 0.0:
                eps_proj = self.projector.sample_bridge_noise(
                    x0.shape,
                    gates,
                    u_state=u_anchor,
                    device=x0.device,
                    dtype=x0.dtype,
                    solve_ctx=shared_ctx,
                )
                noise_scale = sigma * torch.sqrt(torch.clamp(t_view * (1.0 - t_view), min=0.0))
                x_t = x_bar + noise_scale * eps_proj
            else:
                x_t = x_bar

        amp_enabled = bool(use_amp) and (x0.device.type == "cuda")
        net_out: Any
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            net_out = self.net(
                x_t,
                t,
                cond_phys,
                mode_id,
                prev_mem=prev_mem,
                prev_u0=prev_u0,
                prev_motion_bwd=prev_motion_bwd,
                prev_disocc=prev_disocc,
                prev_keep_mask=prev_keep_mask,
                canonical_xyz=canonical_xyz,
                entity_id=entity_id,
                paired_refs=paired_refs,
                return_u0=return_u0,
            )
        if return_u0:
            raw_v, next_mem, next_u0 = net_out
        else:
            raw_v, next_mem = net_out
            next_u0 = None
        raw_v = raw_v.to(dtype=x0.dtype, memory_format=torch.contiguous_format)
        next_mem = next_mem.to(dtype=x0.dtype, memory_format=torch.contiguous_format)

        if self.projects_once:
            pred_v = self._but_nothing(raw_v * gates["unlocked_f"], gates)
            target_v = (x1 - x0) * gates["unlocked_f"]
        else:
            u_proj = x0 if self.cfg.frozen_tangent_bridge else x_t
            proj_ctx = (
                shared_ctx
                if shared_ctx is not None
                else self.projector.prepare_solve_context(gates, u_state=u_proj)
            )
            pred_v = self._but_nothing(
                self.projector.project_velocity(raw_v, gates, u_state=u_proj, solve_ctx=proj_ctx),
                gates,
            )
            if target_v is None:
                with torch.no_grad():
                    target_v = self.projector.project_velocity(
                        x1 - x0, gates, u_state=u_proj, solve_ctx=proj_ctx
                    )

        target_v = self._but_nothing(target_v, gates)

        # Active-weighted normalized L2 + Charbonnier keeps velocity fidelity dominant across all error scales.
        active_w = torch.clamp(gates["m_obs"] + gates["w_hi_free"], min=0.05, max=1.0)
        c_ch = max(1, int(pred_v.shape[1]))
        w_den = active_w.sum().clamp(min=1e-6) * c_ch
        diff_v = pred_v - target_v
        if self.cfg.mean_light_loss:
            off = (_off_the_mean(-diff_v) * active_w).sum() / w_den
            # As strong when little is off, by one number for the batch, which moves no pixel's best.
            vel_loss = off + 0.25 * off / torch.sqrt(off.detach() + 1e-6)
        else:
            vel_mse = (diff_v * diff_v * active_w).sum() / w_den
            vel_charb = (torch.sqrt(diff_v * diff_v + 1e-6) * active_w).sum() / w_den
            vel_loss = vel_mse + 0.25 * vel_charb

        # Reconstructed clean endpoint x1_hat = x0 + pred_delta with t-weighted texture fidelity.
        x1_hat = x0 + pred_v
        use_stochastic = self.cfg.residual_x1_param and (
            (self.cfg.init_noise_sigma if init_noise_sigma is None else float(init_noise_sigma)) > 0.0
        )
        t_tex_w = (0.25 + 0.75 * t_view * t_view) if use_stochastic else torch.ones_like(t_view)
        grad_loss, wavelet_loss = self._texture_loss_fn(x1_hat, x1, active_w, t_tex_w)

        wav_w = max(0.0, float(self.cfg.wavelet_loss_weight))
        total = vel_loss + 0.05 * grad_loss + wav_w * wavelet_loss

        # Under DDP with `find_unused_parameters=False`, ensure `mem_head` (on frame-0 / single-frame
        # batches) and `ref_fusion` (on ref-dropout batches) participate with exact 0.0 grad.
        if self.training and torch.distributed.is_available() and torch.distributed.is_initialized():
            ddp_zero = next_mem.sum() * 0.0
            raw_net = _unwrap_module(self.net)
            ref_mod = getattr(raw_net, "ref_fusion", None)
            if ref_mod is not None and (not paired_refs or canonical_xyz is None):
                for p in ref_mod.parameters():
                    ddp_zero = ddp_zero + p.sum() * 0.0
            total = total + ddp_zero

        metrics_vec = torch.stack(
            [total.detach(), vel_loss.detach(), grad_loss.detach(), wavelet_loss.detach()]
        )
        if defer_metrics_sync:
            metrics: dict[str, Any] = {"_tensor": metrics_vec}
        else:
            loss_v, vel_v, grad_v, wav_v = metrics_vec.tolist()
            metrics = {
                "loss": float(loss_v),
                "vel_loss": float(vel_v),
                "grad_loss": float(grad_v),
                "wavelet_loss": float(wav_v),
            }
        if return_u0:
            assert next_u0 is not None
            return total, metrics, next_u0
        if return_next_mem:
            return total, metrics, next_mem
        return total, metrics

    def compute_reflow_distill_loss(
        self,
        teacher: "GlintFlowMatcher",
        l_init_rgb: torch.Tensor,
        cond_phys: torch.Tensor,
        gates: dict[str, Any],
        mode_id: torch.Tensor,
        *,
        teacher_steps: int = 4,
        prev_mem: torch.Tensor | None = None,
        canonical_xyz: torch.Tensor | None = None,
        entity_id: torch.Tensor | None = None,
        paired_refs: list[PairedRefTensor] | None = None,
        y_obs_linear: torch.Tensor | None = None,
        y_obs_already_filtered: bool = False,
        use_amp: bool = False,
        solve_ctx: dict[str, Any] | None = None,
        defer_metrics_sync: bool = False,
        allow_sync: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Stage 3 ReFlow straight-trajectory distillation from a multi-step teacher into 1-2 NFEs.

        Draws ONE shared null-space noise sample `eps0 ~ N(0, H(x0)^{-1})` and shares ONE
        precomputed Dual Woodbury `solve_ctx` across noise sampling, teacher ODE rollout,
        and student velocity projection.
        """
        with torch.no_grad():
            x0 = LogRadianceCodec.encode(l_init_rgb)
            shared_ctx = (
                solve_ctx
                if solve_ctx is not None
                else (
                    self.projector.prepare_solve_context(gates, u_state=x0)
                    if self.cfg.frozen_tangent_bridge
                    else None
                )
            )
            coupled_noise = None
            if self.cfg.residual_x1_param and self.cfg.init_noise_sigma > 0.0:
                if teacher.projects_once:
                    coupled_noise = self.projector.shape_noise(torch.randn_like(x0), gates, u_state=x0)
                else:
                    coupled_noise = self.projector.sample_bridge_noise(
                        x0.shape,
                        gates,
                        u_state=x0,
                        device=x0.device,
                        dtype=x0.dtype,
                        solve_ctx=shared_ctx,
                    )
            teacher_rgb, _ = teacher.sample_ode(
                l_init_rgb,
                cond_phys,
                gates,
                mode_id,
                prev_mem=prev_mem,
                canonical_xyz=canonical_xyz,
                entity_id=entity_id,
                paired_refs=paired_refs,
                steps=teacher_steps,
                method="heun",
                y_obs_linear=y_obs_linear,
                y_obs_already_filtered=y_obs_already_filtered,
                init_noise=coupled_noise,
                use_amp=use_amp,
                solve_ctx=shared_ctx,
                allow_sync=allow_sync,
            )
        return self.compute_training_loss(
            l_init_rgb,
            teacher_rgb,
            cond_phys,
            gates,
            mode_id,
            prev_mem=prev_mem,
            canonical_xyz=canonical_xyz,
            entity_id=entity_id,
            paired_refs=paired_refs,
            bridge_sigma=0.0,
            init_noise=coupled_noise,
            use_amp=use_amp,
            solve_ctx=shared_ctx,
            defer_metrics_sync=defer_metrics_sync,
            allow_sync=allow_sync,
        )

    @torch.no_grad()
    def sample_ode(
        self,
        l_init_rgb: torch.Tensor,
        cond_phys: torch.Tensor,
        gates: dict[str, Any],
        mode_id: torch.Tensor,
        *,
        prev_mem: torch.Tensor | None = None,
        canonical_xyz: torch.Tensor | None = None,
        entity_id: torch.Tensor | None = None,
        paired_refs: list[PairedRefTensor] | None = None,
        steps: int | None = None,
        method: str | None = None,
        y_obs_linear: torch.Tensor | None = None,
        retract_steps: int | None = None,
        y_obs_already_filtered: bool = False,
        noise_scale: float | None = None,
        init_noise: torch.Tensor | None = None,
        raw_noise_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
        return_raw_noise: bool = False,
        use_amp: bool = False,
        solve_ctx: dict[str, Any] | None = None,
        allow_sync: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Integrate the Metric-Nyquist residual ODE from `t=0` to `t=1` in 1-4 NFEs,
        followed by optional Gauss-Newton nonlinear manifold retraction onto `y_obs_linear`."""
        n_steps = max(1, int(steps if steps is not None else self.cfg.nfe_steps))
        solver = (method or self.cfg.sampler_method).lower()
        x0 = LogRadianceCodec.encode(l_init_rgb)
        b = x0.shape[0]
        dt = 1.0 / float(n_steps)
        mem_out = prev_mem
        amp_enabled = bool(use_amp) and (x0.device.type == "cuda")
        shared_ctx = (
            solve_ctx
            if solve_ctx is not None
            else (
                self.projector.prepare_solve_context(gates, u_state=x0)
                if self.cfg.frozen_tangent_bridge
                else None
            )
        )

        sigma0 = (
            (self.cfg.init_noise_sigma if self.cfg.residual_x1_param else 0.0)
            if noise_scale is None
            else float(noise_scale)
        )
        used_raw_noise: tuple[torch.Tensor, torch.Tensor] | None = None
        if self.cfg.residual_x1_param and sigma0 > 0.0:
            if init_noise is not None:
                eps0 = init_noise.to(device=x0.device, dtype=x0.dtype)
            else:
                eta1_in, eta2_in = raw_noise_pair if raw_noise_pair is not None else (None, None)
                eps0, used_raw_noise = self.projector.sample_bridge_noise(
                    x0.shape,
                    gates,
                    u_state=x0,
                    device=x0.device,
                    dtype=x0.dtype,
                    solve_ctx=shared_ctx,
                    eta1=eta1_in,
                    eta2=eta2_in,
                    generator=generator,
                    return_raw_noise=True,
                    solve=not self.projects_once,
                )
            x = x0 + sigma0 * self._but_nothing(eps0, gates)
        else:
            x = x0.clone()

        def _eval_step(
            x_cur: torch.Tensor, t_val: torch.Tensor, t_scalar: float
        ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                raw_out, mem_cur = self.net(
                    x_cur,
                    t_val,
                    cond_phys,
                    mode_id,
                    prev_mem=prev_mem,
                    canonical_xyz=canonical_xyz,
                    entity_id=entity_id,
                    paired_refs=paired_refs,
                )
            raw_out = raw_out.to(dtype=x.dtype, memory_format=torch.contiguous_format)
            mem_cur = mem_cur.to(dtype=x.dtype, memory_format=torch.contiguous_format)
            if self.projects_once:
                change = raw_out * gates["unlocked_f"]
            else:
                u_p = x0 if self.cfg.frozen_tangent_bridge else x_cur
                change = self.projector.project_velocity(
                    raw_out, gates, u_state=u_p, solve_ctx=shared_ctx
                )
            proj_out = self._but_nothing(change, gates)
            if self.cfg.residual_x1_param:
                x1_hat = x0 + proj_out
                vel = (x1_hat - x_cur) / max(1.0 - t_scalar, 1e-5)
                return vel, x1_hat, mem_cur
            return proj_out, None, mem_cur

        for i in range(n_steps):
            t0_f = i * dt
            t1_f = (i + 1) * dt
            is_last = i == (n_steps - 1)
            t0 = torch.full((b,), t0_f, device=x.device, dtype=x.dtype)
            v0, x1_hat0, mem0 = _eval_step(x, t0, t0_f)
            mem_out = mem0

            if self.cfg.residual_x1_param and is_last and solver in ("heun", "euler"):
                # Exact endpoint Euler step (EDM Algorithm 1): avoids t=1 singularity in 1/(1-t)
                # and guarantees bit-exact zero-init homotopy (x1_hat0 == x0) plus exact Pi projection.
                assert x1_hat0 is not None
                x = x1_hat0
            elif solver == "heun" and n_steps >= 2:
                x_pred = x + dt * v0
                t1 = torch.full((b,), t1_f, device=x.device, dtype=x.dtype)
                v1, _, mem1 = _eval_step(x_pred, t1, t1_f)
                x = x + 0.5 * dt * (v0 + v1)
                mem_out = mem1
            elif solver == "midpoint" and n_steps >= 2:
                tm_f = (i + 0.5) * dt
                x_mid = x + 0.5 * dt * v0
                tm = torch.full((b,), tm_f, device=x.device, dtype=x.dtype)
                vm, _, mem_m = _eval_step(x_mid, tm, tm_f)
                x = x + dt * vm
                mem_out = mem_m
            else:
                x = x + dt * v0

        walled, open_sky = self.cfg.trust
        if (walled, open_sky) != (1.0, 1.0):
            share = gates.get("open")
            x = x0 + (x - x0) * (walled if share is None else walled + (open_sky - walled) * share)
        if self.projects_once:
            x = x0 + self._but_nothing(
                self.projector.project_velocity(x - x0, gates, u_state=x0, solve_ctx=shared_ctx), gates
            )

        n_retract = self.cfg.gn_retract_steps if retract_steps is None else int(retract_steps)
        if y_obs_linear is not None and n_retract > 0:
            should_retract = True if not allow_sync else bool((x - x0).abs().max().item() > 1e-7)
            if should_retract:
                x = self.projector.retract_to_observation_manifold(
                    x,
                    y_obs_linear,
                    gates,
                    steps=n_retract,
                    y_obs_already_filtered=y_obs_already_filtered,
                    allow_sync=allow_sync,
                )

        out_rgb = torch.clamp(LogRadianceCodec.decode(x), min=0.0)
        # Preserve bit-exact linear radiance on hard-locked pixels (eliminates FP32 sinh(asinh(L))
        # roundtrip ULP drift on >1000.0 sunlit HDR hotspots where x == x0 identically).
        if "hard_lock" in gates:
            out_rgb = torch.where(gates["hard_lock"], torch.clamp(l_init_rgb, min=0.0), out_rgb)
        if return_raw_noise:
            return out_rgb, mem_out, used_raw_noise
        return out_rgb, mem_out
