"""Strict mathematical & architectural invariant tests for GLINT 0001."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from glint.baseline import compute_metric_nyquist_base
from glint.benchmarks import benchmark_linear_hdr_conservation, benchmark_projector_leakage
from glint.canonical_ref import PairedRefTensor
from glint.data import make_synthetic_sequence
from glint.flow import GlintFlowMatcher
from glint.kmdl import export_glint_to_kmdl, load_glint_from_kmdl
from glint.model import pack_conditioning_tensors, warp_feature_backward
from glint.projector import LogRadianceCodec, MetricNyquistOrthogonalProjector
from glint.spec import GLINT_MODEL_FAMILY, GLINT_MODEL_VERSION, GlintConfig
from glint.train import TrainConfig, train_glint


def test_log_radiance_bijection_and_jacobian() -> None:
    x = torch.tensor([-12.5, -0.3, 0.0, 0.01, 1.0, 25.0, 500.0], dtype=torch.float64)
    u = LogRadianceCodec.encode(x)
    x_rec = LogRadianceCodec.decode(u)
    assert torch.allclose(x, x_rec, atol=1e-10, rtol=1e-10)

    # Check exact analytical Jacobian d(phi^{-1})/du vs central finite differences.
    u_test = torch.tensor([-2.0, -0.5, 0.4, 3.0], dtype=torch.float64)
    eps = 1e-6
    fd = (LogRadianceCodec.decode(u_test + eps) - LogRadianceCodec.decode(u_test - eps)) / (2.0 * eps)
    jac = LogRadianceCodec.decode_jacobian(u_test)
    assert torch.allclose(jac, fd, atol=1e-6, rtol=1e-6)


def test_ewa_exact_adjoint_and_projector_spd_nullspace() -> None:
    """Verify <y, L_G x> == <L_G^T y, x>, symmetry of Pi = H^{-1}, and exact 1/(2*sqrt(gamma)) bound."""
    res = benchmark_projector_leakage(size=32)
    assert res["ewa_adjoint_rel_err"] < 1e-5
    assert res["projector_symmetry_rel_err"] < 1e-3
    # Analytical worst-case leakage for H = I + gamma L_G^T L_G is 1/(2*sqrt(gamma)) ~= 0.0158
    # vs heuristic (I - L_G) worst-case 0.25 (~16x reduction!).
    assert res["glint_lowfreq_leakage"] < 0.02
    assert res["leakage_reduction_x"] >= 14.0


def test_projector_exact_limits_unobserved_hardlock_and_kalman() -> None:
    """Verify all three analytical limits of Pi = H^{-1} simultaneously in one frame."""
    proj = MetricNyquistOrthogonalProjector(
        radius=2, prior_tau=2.0, cg_iters=12, lock_stiffness=1000.0, linear_hdr_tangent=False
    )
    h, w = 16, 24
    prec = torch.zeros((1, 1, h, w))
    prec[:, :, :, 0:8] = 0.0      # unobserved CG
    prec[:, :, :, 8:16] = 6.0     # soft well-sampled -> exact Kalman tau/(Lambda+tau) = 2/8 = 0.25
    prec[:, :, :, 16:24] = 20.0   # hard-locked well-sampled -> exact 0

    aniso = torch.zeros((1, 3, h, w))
    aniso[:, 0] = 1.0
    aniso[:, 2] = 1.0

    gates = proj.build_gates(
        prec, aniso, (h, w), 1, torch.device("cpu"), torch.float32, preserve_threshold=10.0
    )
    v = torch.randn((1, 3, h, w))
    vp = proj.project_velocity(v, gates)

    assert torch.allclose(vp[:, :, :, 0:8], v[:, :, :, 0:8], atol=1e-6)
    assert torch.allclose(vp[:, :, :, 8:16], 0.25 * v[:, :, :, 8:16], atol=1e-6)
    assert float(vp[:, :, :, 16:24].abs().max().item()) == 0.0


def test_riemannian_linear_hdr_tangent_reduces_specular_edge_drift() -> None:
    """Linear-HDR tangent J(u) must significantly reduce EWA drift across an HDR specular edge."""
    res = benchmark_linear_hdr_conservation(size=24)
    assert res["drift_reduction_x"] >= 5.0
    assert res["linear_hdr_ewa_drift_riemannian_proj"] < res["linear_hdr_ewa_drift_log_proj"]


def test_perturb_and_map_covariance_matches_h_inverse() -> None:
    """Papandreou-Yuille sampler Cov(eps) must match H^{-1} on a small 2D stretched patch."""
    torch.manual_seed(123)
    h, w = 6, 6
    proj = MetricNyquistOrthogonalProjector(
        radius=1, prior_tau=1.0, cg_iters=24, lock_stiffness=50.0, linear_hdr_tangent=False
    )
    prec = torch.full((1, 1, h, w), 10.0)
    prec[:, :, :, :2] = 0.0  # mix unobserved + stretched hard-observed
    aniso = torch.zeros((1, 3, h, w))
    aniso[:, 0] = 0.25
    aniso[:, 2] = 1.0
    gates = proj.build_gates(
        prec, aniso, (h, w), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
    )

    # Probe quadratic form E[(c^T eps)^2] == c^T H^{-1} c across random unit directions c.
    c_probe = torch.randn((1, 1, h, w))
    c_probe = c_probe / c_probe.norm()
    exact_var = float((c_probe * proj.project_velocity(c_probe, gates, cg_iters=32)).sum().item())

    n_samples = 400
    proj_vals = []
    for _ in range(n_samples):
        eps = proj.sample_bridge_noise((1, 1, h, w), gates, cg_iters=24)
        proj_vals.append(float((c_probe * eps).sum().item()))
    mc_var = sum(x * x for x in proj_vals) / n_samples
    # Standard error for chi-squared with 400 samples is ~sqrt(2/400) ~= 7%, allow 25% margin.
    assert abs(mc_var - exact_var) <= 0.25 * max(exact_var, 1e-4)


def test_zero_init_homotopy_and_fno_gradients_at_high_resolution() -> None:
    """Step-0 GLINT collapses bit-for-bit to L_init, AND FNO bottleneck receives non-zero grad even at 128x128."""
    cfg = GlintConfig.nano()
    matcher = GlintFlowMatcher(cfg)
    seq = make_synthetic_sequence(num_frames=2, height=32, width=32, seed=5, projector=matcher.projector)
    sample = seq[0]

    gates = matcher.projector.build_gates(
        sample["precision"],
        sample["anisotropy"],
        (32, 32),
        1,
        torch.device("cpu"),
        torch.float32,
        preserve_threshold=5.0,
    )
    l_init, _, _ = compute_metric_nyquist_base(
        sample["direct_radiance"],
        indirect_diffuse=sample["indirect_diffuse"],
        footage_rgb=sample["footage_rgb"],
        footage_alpha=sample["footage_alpha"],
        gates=gates,
        projector=matcher.projector,
    )
    cond = pack_conditioning_tensors(
        LogRadianceCodec.encode(l_init),
        indirect_diffuse=sample["indirect_diffuse"],
        disocclusion=sample["disocclusion"],
        gates=gates,
    )

    # 1. Exact zero-init homotopy: output matches L_init to floating-point precision.
    out_rgb, _ = matcher.sample_ode(
        l_init,
        cond,
        gates,
        sample["mode_id"],
        canonical_xyz=sample["canonical_xyz"],
        entity_id=sample["entity_id"],
        paired_refs=sample["paired_refs"],
        steps=2,
    )
    assert torch.allclose(out_rgb, l_init, atol=1e-5, rtol=1e-5)

    # 2. High-resolution bottleneck gradient check (old Kerf-Bridge skipped mid_attn above 128x128!).
    with torch.no_grad():
        matcher.net.out_proj.weight.fill_(0.01)

    x_hi = torch.randn((1, 3, 128, 128))
    cond_hi = torch.randn((1, 29, 128, 128))
    t_hi = torch.tensor([0.5])
    mode_hi = torch.tensor([0], dtype=torch.long)
    canon_hi = torch.zeros((1, 3, 128, 128))
    ent_hi = torch.ones((1, 1, 128, 128), dtype=torch.long)
    ref_hi = PairedRefTensor(
        entity_id=1,
        ref_rgb=torch.rand((1, 3, 32, 32)),
        ref_canonical_xyz=torch.zeros((1, 3, 32, 32)),
        ref_mask=torch.ones((1, 1, 32, 32)),
    )
    raw_v, _ = matcher.net(
        x_hi,
        t_hi,
        cond_hi,
        mode_hi,
        canonical_xyz=canon_hi,
        entity_id=ent_hi,
        paired_refs=[ref_hi],
    )
    raw_v.pow(2).mean().backward()
    assert matcher.net.mid_fno.w_x.grad is not None
    assert float(matcher.net.mid_fno.w_x.grad.abs().sum().item()) > 0.0
    assert matcher.net.mid_fno.w_y.grad is not None
    assert float(matcher.net.mid_fno.w_y.grad.abs().sum().item()) > 0.0
    assert matcher.net.ref_fusion.k_proj.weight.grad is not None
    assert float(matcher.net.ref_fusion.k_proj.weight.grad.abs().sum().item()) > 0.0


def test_kmdl_export_and_reload_exact_parity(tmp_path: Path) -> None:
    cfg = GlintConfig.nano()
    m1 = GlintFlowMatcher(cfg)
    with torch.no_grad():
        m1.net.out_proj.weight.normal_(0.0, 0.02)

    kmdl_file = tmp_path / "glint_nano.kmdl"
    info = export_glint_to_kmdl(m1.net, cfg, kmdl_file, dtype="f32")
    assert info["manifest"]["family"] == GLINT_MODEL_FAMILY
    assert info["manifest"]["version"] == GLINT_MODEL_VERSION

    cfg2, sd2, manifest2 = load_glint_from_kmdl(kmdl_file)
    assert cfg2 == cfg
    assert manifest2["family"] == GLINT_MODEL_FAMILY
    m2 = GlintFlowMatcher(cfg2)
    m2.net.load_state_dict(sd2, strict=True)

    x = torch.randn((1, 3, 32, 32))
    cond = torch.randn((1, 29, 32, 32))
    t = torch.tensor([0.3])
    mid = torch.tensor([0], dtype=torch.long)
    v1, mem1 = m1.net(x, t, cond, mid)
    v2, mem2 = m2.net(x, t, cond, mid)
    assert torch.allclose(v1, v2, atol=1e-6)
    assert torch.allclose(mem1, mem2, atol=1e-6)


def test_three_stage_training_improves_over_l_init_with_zero_obs_error(tmp_path: Path) -> None:
    """Short CPU curriculum run must strictly improve sub-Nyquist/CG log-MSE while keeping E_obs == 0."""
    kmdl_out = tmp_path / "trained_nano.kmdl"
    _, report = train_glint(
        TrainConfig(
            preset="nano",
            stage1_steps=35,
            stage2_steps=8,
            stage3_steps=6,
            lr=1e-3,
            seq_frames=2,
            height=24,
            width=24,
            seed=7,
            out_kmdl=str(kmdl_out),
        )
    )
    assert kmdl_out.is_file()
    assert math.isfinite(report["last_loss"])
    assert report["val"]["val_max_obs_err"] < 1e-6
    assert report["val"]["val_log_mse_pred"] < report["val"]["val_log_mse_init"]
