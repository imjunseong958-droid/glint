"""GLINT 0002 Flow Matcher: Frozen-Tangent Orthogonal-Subspace Schrödinger Bridge, ReFlow & 1–4 NFE ODE Sampler."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from glint.canonical_ref import PairedRefTensor
from glint.model import GlintVelocityNet
from glint.projector import LogRadianceCodec, MetricNyquistOrthogonalProjector
from glint.spec import GlintConfig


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

    def compute_training_loss(
        self,
        l_init_rgb: torch.Tensor,
        target_rgb: torch.Tensor,
        cond_phys: torch.Tensor,
        gates: dict[str, Any],
        mode_id: torch.Tensor,
        *,
        prev_mem: torch.Tensor | None = None,
        canonical_xyz: torch.Tensor | None = None,
        entity_id: torch.Tensor | None = None,
        paired_refs: list[PairedRefTensor] | None = None,
        bridge_sigma: float | None = None,
        return_next_mem: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]] | tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        """Frozen-Tangent Flat Orthogonal-Subspace Schrödinger Bridge / Rectified Flow loss."""
        x0 = LogRadianceCodec.encode(l_init_rgb)
        x1 = LogRadianceCodec.encode(target_rgb)
        b = x0.shape[0]
        t = torch.rand((b,), device=x0.device, dtype=x0.dtype).clamp(1e-3, 1.0 - 1e-3)
        t_view = t.view(b, 1, 1, 1)

        # Deterministic straight path x_bar(t) = (1 - t) x0 + t x1.
        x_bar = (1.0 - t_view) * x0 + t_view * x1
        sigma = self.cfg.bridge_sigma if bridge_sigma is None else float(bridge_sigma)
        # Frozen-Tangent metric anchor H(x0) yields an exact flat Euclidean Schrödinger Bridge
        # with zero Itô Christoffel/metric-divergence bias; post-ODE GN retraction handles curvature.
        u_anchor = x0 if self.cfg.frozen_tangent_bridge else x_bar
        if sigma > 0.0:
            eps_proj = self.projector.sample_bridge_noise(
                x0.shape, gates, u_state=u_anchor, device=x0.device, dtype=x0.dtype
            )
            noise_scale = sigma * torch.sqrt(torch.clamp(t_view * (1.0 - t_view), min=0.0))
            x_t = x_bar + noise_scale * eps_proj
        else:
            x_t = x_bar

        raw_v, next_mem = self.net(
            x_t,
            t,
            cond_phys,
            mode_id,
            prev_mem=prev_mem,
            canonical_xyz=canonical_xyz,
            entity_id=entity_id,
            paired_refs=paired_refs,
        )
        u_proj = x0 if self.cfg.frozen_tangent_bridge else x_t
        pred_v = self.projector.project_velocity(raw_v, gates, u_state=u_proj)
        target_v = self.projector.project_velocity(x1 - x0, gates, u_state=u_proj)

        # Active spatial weighting emphasizes unobserved + sub-Nyquist pixels where flow works.
        active_w = torch.clamp(gates["m_obs"] + gates["w_hi_free"], min=0.05, max=1.0)
        vel_loss = ((pred_v - target_v) ** 2 * active_w).mean()

        # Spatial edge/texture gradient fidelity on reconstructed x1_hat = x0 + pred_v.
        x1_hat = x0 + pred_v
        dx_hat = x1_hat[:, :, :, 1:] - x1_hat[:, :, :, :-1]
        dx_tgt = x1[:, :, :, 1:] - x1[:, :, :, :-1]
        dy_hat = x1_hat[:, :, 1:, :] - x1_hat[:, :, :-1, :]
        dy_tgt = x1[:, :, 1:, :] - x1[:, :, :-1, :]
        grad_loss = F.l1_loss(dx_hat, dx_tgt) + F.l1_loss(dy_hat, dy_tgt)

        total = vel_loss + 0.15 * grad_loss
        metrics = {
            "loss": float(total.detach().item()),
            "vel_loss": float(vel_loss.detach().item()),
            "grad_loss": float(grad_loss.detach().item()),
        }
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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Stage 3 ReFlow straight-trajectory distillation from a multi-step teacher into 1-2 NFEs."""
        with torch.no_grad():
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
            bridge_sigma=0.0,  # Exact deterministic straightening along coupled (x0, x1_teacher) pair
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate the Metric-Nyquist residual ODE from `t=0` (`L_init`) to `t=1` in 1-4 NFEs,
        followed by optional Gauss-Newton nonlinear manifold retraction onto `y_obs_linear`."""
        n_steps = max(1, int(steps if steps is not None else self.cfg.nfe_steps))
        solver = (method or self.cfg.sampler_method).lower()
        x0 = LogRadianceCodec.encode(l_init_rgb)
        x = x0.clone()
        b = x.shape[0]
        dt = 1.0 / float(n_steps)
        mem_out = prev_mem

        for i in range(n_steps):
            t0 = torch.full((b,), i * dt, device=x.device, dtype=x.dtype)
            raw_v0, mem0 = self.net(
                x,
                t0,
                cond_phys,
                mode_id,
                prev_mem=prev_mem,
                canonical_xyz=canonical_xyz,
                entity_id=entity_id,
                paired_refs=paired_refs,
            )
            u_p0 = x0 if self.cfg.frozen_tangent_bridge else x
            v0 = self.projector.project_velocity(raw_v0, gates, u_state=u_p0)
            mem_out = mem0

            if solver == "heun" and n_steps >= 2:
                x_pred = x + dt * v0
                t1 = torch.full((b,), (i + 1) * dt, device=x.device, dtype=x.dtype)
                raw_v1, mem1 = self.net(
                    x_pred,
                    t1,
                    cond_phys,
                    mode_id,
                    prev_mem=prev_mem,
                    canonical_xyz=canonical_xyz,
                    entity_id=entity_id,
                    paired_refs=paired_refs,
                )
                u_p1 = x0 if self.cfg.frozen_tangent_bridge else x_pred
                v1 = self.projector.project_velocity(raw_v1, gates, u_state=u_p1)
                x = x + 0.5 * dt * (v0 + v1)
                mem_out = mem1
            elif solver == "midpoint" and n_steps >= 2:
                x_mid = x + 0.5 * dt * v0
                tm = torch.full((b,), (i + 0.5) * dt, device=x.device, dtype=x.dtype)
                raw_vm, mem_m = self.net(
                    x_mid,
                    tm,
                    cond_phys,
                    mode_id,
                    prev_mem=prev_mem,
                    canonical_xyz=canonical_xyz,
                    entity_id=entity_id,
                    paired_refs=paired_refs,
                )
                u_pm = x0 if self.cfg.frozen_tangent_bridge else x_mid
                vm = self.projector.project_velocity(raw_vm, gates, u_state=u_pm)
                x = x + dt * vm
                mem_out = mem_m
            else:
                x = x + dt * v0

        n_retract = self.cfg.gn_retract_steps if retract_steps is None else int(retract_steps)
        if y_obs_linear is not None and n_retract > 0 and bool((x - x0).abs().max().item() > 1e-7):
            x = self.projector.retract_to_observation_manifold(
                x,
                y_obs_linear,
                gates,
                steps=n_retract,
                y_obs_already_filtered=y_obs_already_filtered,
            )

        out_rgb = torch.clamp(LogRadianceCodec.decode(x), min=0.0)
        return out_rgb, mem_out
