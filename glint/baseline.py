"""Vectorized deterministic Layer 1+2 + Metric-Nyquist Kalman/EWA base `L_init`.

Computes the exact deterministic physical initialization consumed as `x0 = phi(L_init)` by
GLINT 0001:
- Combines all 5 Stream A photometric passes (`direct_radiance` + `indirect_diffuse` +
  `indirect_specular` + `volume_radiance` + `sss_radiance`).
- Supports Differential Radiance Cascades `harmonize` mode (adding decomposed indirect/volume/SSS
  deltas onto real footage surfaces).
- Performs vectorized Metric-Nyquist frequency-split Kalman/Wiener fusion over `footage_rgb`,
  `footage_alpha`, `precision`, and `anisotropy` using the shared `MetricNyquistOrthogonalProjector`
  EWA operator (no slow Python pixel loops!).
"""

from __future__ import annotations

from typing import Any

import torch

from glint.projector import MetricNyquistOrthogonalProjector


def compute_metric_nyquist_base(
    direct_radiance: torch.Tensor,
    *,
    indirect_diffuse: torch.Tensor | None = None,
    indirect_specular: torch.Tensor | None = None,
    volume_radiance: torch.Tensor | None = None,
    sss_radiance: torch.Tensor | None = None,
    footage_rgb: torch.Tensor | None = None,
    footage_alpha: torch.Tensor | None = None,
    gates: dict[str, Any],
    projector: MetricNyquistOrthogonalProjector,
    mode: str = "forward",
    direct_is_beauty: bool = False,
    harmonize_delta_on_observed: bool = False,
    prev_rgb: torch.Tensor | None = None,
    speed_ratio: float = 1.0,
    y_obs_already_filtered: bool = False,
    compute_telemetry: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute vectorized `(l_init_rgb [B,3,H,W], confidence [B,1,H,W], telemetry)`."""
    direct = torch.nan_to_num(direct_radiance, nan=0.0, posinf=1e4, neginf=0.0)
    indirect_passes = [
        (name, t)
        for name, t in (
            ("indirect_diffuse", indirect_diffuse),
            ("indirect_specular", indirect_specular),
            ("volume_radiance", volume_radiance),
            ("sss_radiance", sss_radiance),
        )
        if t is not None
    ]

    indirect_delta = None
    mean_indirect_energy_t: torch.Tensor | None = None
    if indirect_passes:
        indirect_delta = torch.zeros_like(direct)
        for _, buf in indirect_passes:
            indirect_delta = indirect_delta + torch.nan_to_num(buf, nan=0.0, posinf=1e4, neginf=-1e4)
        if compute_telemetry:
            mean_indirect_energy_t = indirect_delta.abs().mean().detach()

    if indirect_delta is not None and not direct_is_beauty:
        candidate = direct + indirect_delta
    else:
        candidate = direct

    diff_rc_harmonize = (
        mode == "harmonize" and footage_rgb is not None and indirect_delta is not None
    )

    prec = gates["prec"]
    lam_min = gates["lam_min"]
    hard_lock = gates["hard_lock"]
    sub_nyquist = gates["sub_nyquist"]
    tau = max(projector.prior_tau, 1e-8)

    if footage_rgb is None:
        fused = candidate
        k_eff = torch.zeros_like(prec)
    else:
        footage = torch.nan_to_num(footage_rgb, nan=0.0, posinf=1e4, neginf=0.0)
        if footage_alpha is not None:
            cover = torch.clamp(torch.nan_to_num(footage_alpha, nan=0.0), 0.0, 1.0)
        else:
            cover = torch.ones_like(prec)
        k_gain = prec / (prec + tau)
        k_eff = cover * k_gain

        if gates["has_sub_nyquist"]:
            y_low = (
                footage
                if y_obs_already_filtered
                else projector.apply_ewa(footage, gates["ewa_weights"], gates["gather_indices"])
            )
            c_low = projector.apply_ewa(candidate, gates["ewa_weights"], gates["gather_indices"])
            w_hi = torch.clamp(torch.sqrt(torch.clamp(lam_min, min=0.0)), max=1.0)
            k_hi = k_eff * w_hi
            fused_sub = ((1.0 - k_eff) * c_low + k_eff * y_low) + (
                (1.0 - k_hi) * (candidate - c_low) + k_hi * (footage - y_low)
            )
            fused_std = (1.0 - k_eff) * candidate + k_eff * footage
            fused = torch.where(sub_nyquist, fused_sub, fused_std)
        else:
            fused = (1.0 - k_eff) * candidate + k_eff * footage

        if diff_rc_harmonize:
            fused = torch.clamp(fused + k_eff * indirect_delta, min=0.0)

        # Pin hard-locked well-sampled observed pixels identically to footage (unless harmonize override).
        if not (diff_rc_harmonize and harmonize_delta_on_observed):
            fused = torch.where(hard_lock, footage, fused)

    if prev_rgb is not None and prev_rgb.shape == fused.shape:
        t_alpha = 0.35 if abs(speed_ratio) <= 1.5 else 0.15
        t_blend = t_alpha * (1.0 - k_eff)
        if not (diff_rc_harmonize and harmonize_delta_on_observed):
            t_blend = torch.where(hard_lock, torch.zeros_like(t_blend), t_blend)
        fused = (1.0 - t_blend) * fused + t_blend * prev_rgb

    fused = torch.clamp(fused, min=0.0)

    nyq_factor = torch.where(
        sub_nyquist,
        torch.clamp(torch.sqrt(torch.clamp(lam_min, min=0.0)), max=1.0),
        torch.ones_like(lam_min),
    )
    confidence = (prec / (tau + prec)) * nyq_factor
    if footage_rgb is not None and not (diff_rc_harmonize and harmonize_delta_on_observed):
        confidence = torch.where(hard_lock, torch.ones_like(confidence), confidence)

    if not compute_telemetry:
        return fused, confidence, {}

    mean_ind_t = (
        mean_indirect_energy_t
        if mean_indirect_energy_t is not None
        else torch.zeros((), dtype=torch.float32, device=fused.device)
    )
    mean_indirect_energy, nyq_cnt, lock_cnt = torch.stack(
        [
            mean_ind_t.to(torch.float32),
            sub_nyquist.sum().to(torch.float32),
            hard_lock.sum().to(torch.float32),
        ]
    ).tolist()
    telemetry = {
        "stream_a_passes": [name for name, _ in indirect_passes],
        "differential_rc_harmonize": diff_rc_harmonize,
        "mean_indirect_energy": round(mean_indirect_energy, 6),
        "nyquist_gated_pixels": int(nyq_cnt),
        "hard_locked_pixels": int(lock_cnt),
    }
    return fused, confidence, telemetry
