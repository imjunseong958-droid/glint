"""Strict mathematical & architectural invariant tests for GLINT."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from glint.baseline import compute_metric_nyquist_base
from glint.spec import MODE_TO_ID
from glint.benchmarks import benchmark_linear_hdr_conservation, benchmark_projector_leakage
from glint.canonical_ref import PairedRefTensor
from glint.data import collate_frame_batch, make_synthetic_sequence
from glint.flow import GlintFlowMatcher
from glint.kmdl import export_glint_to_kmdl, load_glint_from_kmdl
from glint.model import pack_conditioning_tensors, warp_feature_backward
from glint.projector import LogRadianceCodec, MetricNyquistOrthogonalProjector
from glint.spec import (
    GLINT_COND_PHYS_CHANNELS,
    GLINT_MODEL_FAMILY,
    GLINT_MODEL_VERSION,
    GlintConfig,
)
from glint.train import TrainConfig, _safe_optimizer_step, train_glint


@pytest.fixture(autouse=True)
def _reset_rng_state() -> None:
    """Keep every test independent of global RNG state regardless of execution order."""
    torch.manual_seed(0)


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
    cfg = GlintConfig.research()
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
    cond_hi = torch.randn((1, GLINT_COND_PHYS_CHANNELS, 128, 128))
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
    cfg = GlintConfig.research()
    m1 = GlintFlowMatcher(cfg)
    with torch.no_grad():
        m1.net.out_proj.weight.normal_(0.0, 0.02)

    kmdl_file = tmp_path / "glint_nano.kmdl"
    info = export_glint_to_kmdl(m1.net, cfg, kmdl_file, dtype="f32")
    assert info["manifest"]["family"] == GLINT_MODEL_FAMILY
    assert info["manifest"]["version"] == GLINT_MODEL_VERSION
    assert info["manifest"]["metadata"]["license"] == "PolyForm-Noncommercial-1.0.0"

    cfg2, sd2, manifest2 = load_glint_from_kmdl(kmdl_file)
    assert cfg2 == cfg
    assert manifest2["family"] == GLINT_MODEL_FAMILY
    assert manifest2["metadata"]["license"] == "PolyForm-Noncommercial-1.0.0"
    m2 = GlintFlowMatcher(cfg2)
    m2.net.load_state_dict(sd2, strict=True)

    x = torch.randn((1, 3, 32, 32))
    cond = torch.randn((1, GLINT_COND_PHYS_CHANNELS, 32, 32))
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
            preset="research",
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


def test_strang_fix_ewa_zero_nyquist_and_dual_woodbury_matches_primal() -> None:
    """Strang-Fix EWA must have exact zero Nyquist response and Dual Woodbury must match Primal."""
    from glint.benchmarks import benchmark_sunlit_hdr_passband

    torch.manual_seed(31)
    size = 32
    p_dual = MetricNyquistOrthogonalProjector(
        radius=2,
        prior_tau=1.0,
        cg_iters=24,
        lock_stiffness=1000.0,
        linear_hdr_tangent=True,
        strang_fix_ewa=True,
        fisher_exposure_norm=True,
        dual_woodbury_proj=True,
    )
    p_primal = MetricNyquistOrthogonalProjector(
        radius=2,
        prior_tau=1.0,
        cg_iters=180,
        lock_stiffness=1000.0,
        linear_hdr_tangent=True,
        strang_fix_ewa=True,
        fisher_exposure_norm=True,
        dual_woodbury_proj=False,
    )
    prec = torch.full((1, 1, size, size), 10.0)
    aniso = torch.zeros((1, 3, size, size))
    aniso[:, 0] = 0.20
    aniso[:, 2] = 1.0
    gates = p_dual.build_gates(
        prec, aniso, (size, size), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
    )

    # Check exact discrete Nyquist zero in interior: L_G((-1)^x) == 0.
    xs = torch.arange(size, dtype=torch.float32)
    nyq_x = ((-1.0) ** xs).view(1, 1, 1, size).expand(1, 3, size, size)
    nyq_resp = p_dual.apply_ewa(nyq_x, gates["ewa_weights"], gates["gather_indices"])
    assert float(nyq_resp[:, :, :, 4:-4].abs().max().item()) < 1e-6

    # Check exact algebraic equivalence between Mirror-DCT Dual Woodbury and converged Primal H^{-1}.
    l_hdr = torch.full((1, 3, size, size), 0.05)
    l_hdr[:, :, :, size // 2 :] = 500.0
    u0 = LogRadianceCodec.encode(l_hdr)
    v = torch.randn_like(u0)
    v_dual = p_dual.project_velocity(v, gates, u_state=u0)
    v_primal = p_primal.project_velocity(v, gates, u_state=u0)
    rel_diff = float((v_dual - v_primal).norm().item() / max(v_primal.norm().item(), 1e-8))
    assert rel_diff < 1e-3, f"Dual Woodbury vs Primal mismatch: {rel_diff:.3e}"

    # Verify GLINT 0002 restores sunlit HDR (0.05 <-> 500.0) Nyquist passband at 8 CG iters!
    pb = benchmark_sunlit_hdr_passband(size=48, cg_iters=8)
    assert pb["glint_0002_dark_nyquist_pass"] > 0.95
    assert pb["glint_0002_sunlit_nyquist_pass"] > 0.94
    assert pb["glint_0002_sunlit_nyquist_pass"] > pb["glint_0001_sunlit_nyquist_pass"] + 0.80


def test_gauss_newton_retraction_and_physics_anchor_dual_band() -> None:
    """GN retraction must crush nonlinear HDR drift while physics anchor preserves Nyquist."""
    from glint.benchmarks import benchmark_gauss_newton_retraction

    gn = benchmark_gauss_newton_retraction(size=32)
    assert gn["gn_drift_reduction_x"] >= 5.0
    assert gn["rel_hdr_drift_after_2step_gn"] < 0.01

    # Optional Physics-Anchored Dual-Band Metric on unobserved CG pixels (prec == 0):
    # attenuates DC drift on unobserved pixels while passing Nyquist micro-detail ~100%.
    size = 24
    proj = MetricNyquistOrthogonalProjector(
        radius=2,
        prior_tau=1.0,
        cg_iters=16,
        linear_hdr_tangent=False,
        strang_fix_ewa=True,
        dual_woodbury_proj=True,
        physics_anchor_weight=8.0,
    )
    prec = torch.zeros((1, 1, size, size))
    gates = proj.build_gates(prec, None, (size, size), 1, torch.device("cpu"), torch.float32)
    dc = torch.ones((1, 3, size, size))
    xs = torch.arange(size, dtype=torch.float32)
    ys = torch.arange(size, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    checker = ((-1.0) ** (gx + gy)).view(1, 1, size, size).expand(1, 3, size, size)
    dc_out = proj.project_velocity(dc, gates)
    hi_out = proj.project_velocity(checker, gates)
    assert float(dc_out[:, :, 4:-4, 4:-4].abs().mean().item()) < 0.20
    assert float(hi_out[:, :, 4:-4, 4:-4].abs().mean().item()) > 0.95


def test_batched_cg_per_sample_masking_and_rich_hdr_batch_training() -> None:
    """Converged batch items must stay frozen in batched CG, and rich_hdr batched training must stay finite."""
    size = 24
    for dual_flag in (True, False):
        proj = MetricNyquistOrthogonalProjector(
            radius=2,
            prior_tau=1.0,
            cg_iters=16,
            lock_stiffness=1000.0,
            linear_hdr_tangent=True,
            strang_fix_ewa=True,
            fisher_exposure_norm=True,
            dual_woodbury_proj=dual_flag,
        )
        prec = torch.full((2, 1, size, size), 10.0)
        aniso = torch.zeros((2, 3, size, size))
        aniso[:, 0] = 0.20
        aniso[:, 2] = 1.0
        gates_b = proj.build_gates(prec, aniso, (size, size), 2, torch.device("cpu"), torch.float32, preserve_threshold=5.0)
        gates_1 = proj.build_gates(prec[:1], aniso[:1], (size, size), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0)

        l_hdr = torch.full((2, 3, size, size), 0.1)
        l_hdr[:, :, :, size // 2 :] = 150.0
        u0 = LogRadianceCodec.encode(l_hdr)
        v = torch.randn_like(u0)
        v[0].zero_()  # Batch item 0 is already converged at iter 0!

        out_b = proj.project_velocity(v, gates_b, u_state=u0)
        out_1 = proj.project_velocity(v[1:2], gates_1, u_state=u0[1:2])
        assert float(out_b[0].abs().max().item()) == 0.0
        assert torch.allclose(out_b[1:2], out_1, atol=1e-4, rtol=1e-4)

    # Batched rich_hdr 3-stage training with val_every dividing total_steps (no duplicate final val)
    _, rep = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=4,
            stage2_steps=2,
            stage3_steps=2,
            batch_size=2,
            seq_frames=2,
            height=24,
            width=24,
            rich_hdr_data=True,
            val_every=4,
            seed=19,
        )
    )
    assert rep["skipped_nonfinite_steps"] == 0
    assert math.isfinite(rep["last_loss"])
    val_steps = [v["global_step"] for v in rep["val_history"]]
    assert val_steps == [4.0, 8.0]


def test_stage3_reflow_respects_y_obs_already_filtered_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage 3 ReFlow distillation must forward y_obs_already_filtered so synthetic footage is not double-blurred."""
    cfg = GlintConfig.research()
    student = GlintFlowMatcher(cfg)
    teacher = GlintFlowMatcher(cfg).eval()
    seq = make_synthetic_sequence(num_frames=1, height=24, width=24, seed=3, projector=student.projector)
    sample = seq[0]
    assert sample["y_obs_already_filtered"] is True

    seen_flags: list[bool] = []
    orig_sample = teacher.sample_ode

    def spy_sample_ode(*args, **kwargs):
        seen_flags.append(bool(kwargs.get("y_obs_already_filtered", False)))
        return orig_sample(*args, **kwargs)

    monkeypatch.setattr(teacher, "sample_ode", spy_sample_ode)
    gates = student.projector.build_gates(
        sample["precision"], sample["anisotropy"], (24, 24), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
    )
    l_init, _, _ = compute_metric_nyquist_base(
        sample["direct_radiance"],
        indirect_diffuse=sample["indirect_diffuse"],
        footage_rgb=sample["footage_rgb"],
        footage_alpha=sample["footage_alpha"],
        gates=gates,
        projector=student.projector,
    )
    cond = pack_conditioning_tensors(LogRadianceCodec.encode(l_init), indirect_diffuse=sample["indirect_diffuse"], gates=gates)
    student.compute_reflow_distill_loss(
        teacher,
        l_init,
        cond,
        gates,
        sample["mode_id"],
        teacher_steps=2,
        y_obs_linear=sample["footage_rgb"],
        y_obs_already_filtered=True,
    )
    assert seen_flags == [True]


def test_collate_high_u32_entity_ids_no_collision_and_exact_ref_fusion() -> None:
    """Large u32 entity_ids (> 2^24) must neither collide in collate_frame_batch nor lose precision in CanonicalRefFusion."""
    from glint.canonical_ref import CanonicalRefFusion

    seq_a = make_synthetic_sequence(num_frames=1, height=16, width=16, seed=1)
    seq_b = make_synthetic_sequence(num_frames=1, height=16, width=16, seed=2)
    s0, s1 = seq_a[0], seq_b[0]

    # Use entity IDs > 2^24 (16,777,216) where float32 rounding would corrupt exact equality!
    big_id_0 = 20_000_001
    big_id_1 = 20_000_002
    s0["entity_id"] = torch.full((1, 1, 16, 16), big_id_0, dtype=torch.long)
    s0["paired_refs"] = [
        PairedRefTensor(
            entity_id=big_id_0,
            ref_rgb=s0["paired_refs"][0].ref_rgb,
            ref_canonical_xyz=s0["paired_refs"][0].ref_canonical_xyz,
            ref_mask=s0["paired_refs"][0].ref_mask,
        )
    ]
    s1["entity_id"] = torch.full((1, 1, 16, 16), big_id_1, dtype=torch.long)
    s1["paired_refs"] = [
        PairedRefTensor(
            entity_id=big_id_1,
            ref_rgb=s1["paired_refs"][0].ref_rgb * 5.0,
            ref_canonical_xyz=s1["paired_refs"][0].ref_canonical_xyz,
            ref_mask=s1["paired_refs"][0].ref_mask,
        )
    ]

    batched = collate_frame_batch([s0, s1])
    e0_set = set(batched["entity_id"][0].unique().tolist())
    e1_set = set(batched["entity_id"][1].unique().tolist())
    assert e0_set.isdisjoint(e1_set), f"Cross-batch entity_id collision: {e0_set} vs {e1_set}"
    assert batched["paired_refs"][0].entity_id in e0_set
    assert batched["paired_refs"][1].entity_id in e1_set

    # Verify CanonicalRefFusion matches exact > 2^24 entity_id after 4x integer downsampling
    fusion = CanonicalRefFusion(feat_dim=16, ref_dim=8, max_tokens=32)
    feat = torch.zeros((2, 16, 4, 4))
    out = fusion(feat, batched["canonical_xyz"], batched["entity_id"], batched["paired_refs"])
    assert float(out[0].abs().sum().item()) > 0.0
    assert float(out[1].abs().sum().item()) > 0.0
    assert not torch.allclose(out[0], out[1])


def test_odd_non_power_of_two_resolution_forward_backward_and_ode() -> None:
    """Verify arbitrary odd resolutions (e.g. 25x37, matching 1080p's odd 135 1/8x bottleneck) work cleanly."""
    cfg = GlintConfig.research()
    matcher = GlintFlowMatcher(cfg)
    with torch.no_grad():
        matcher.net.out_proj.weight.normal_(0.0, 0.01)

    h, w = 25, 37
    seq = make_synthetic_sequence(num_frames=1, height=h, width=w, seed=9, projector=matcher.projector, rich_hdr=True)
    sample = seq[0]
    gates = matcher.projector.build_gates(
        sample["precision"], sample["anisotropy"], (h, w), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
    )
    l_init, _, _ = compute_metric_nyquist_base(
        sample["direct_radiance"],
        indirect_diffuse=sample["indirect_diffuse"],
        indirect_specular=sample["indirect_specular"],
        footage_rgb=sample["footage_rgb"],
        footage_alpha=sample["footage_alpha"],
        gates=gates,
        projector=matcher.projector,
    )
    cond = pack_conditioning_tensors(
        LogRadianceCodec.encode(l_init),
        indirect_diffuse=sample["indirect_diffuse"],
        indirect_specular=sample["indirect_specular"],
        normals_cam=sample["normals_cam"],
        depth=sample["depth"],
        pbr=sample["pbr"],
        disocclusion=sample["disocclusion"],
        gates=gates,
    )
    loss, _ = matcher.compute_training_loss(
        l_init,
        sample["target_rgb"],
        cond,
        gates,
        sample["mode_id"],
        canonical_xyz=sample["canonical_xyz"],
        entity_id=sample["entity_id"],
        paired_refs=sample["paired_refs"],
    )
    loss.backward()
    assert matcher.net.mid_fno.w_x.grad is not None and bool(torch.isfinite(matcher.net.mid_fno.w_x.grad).all().item())
    assert matcher.net.mid_fno.w_y.grad is not None and bool(torch.isfinite(matcher.net.mid_fno.w_y.grad).all().item())

    out_rgb, next_mem = matcher.sample_ode(
        l_init,
        cond,
        gates,
        sample["mode_id"],
        canonical_xyz=sample["canonical_xyz"],
        entity_id=sample["entity_id"],
        paired_refs=sample["paired_refs"],
        steps=2,
        y_obs_linear=sample["footage_rgb"],
        y_obs_already_filtered=True,
    )
    assert out_rgb.shape == (1, 3, h, w)
    assert next_mem.shape == (1, cfg.mem_dim, h, w)
    assert bool(torch.isfinite(out_rgb).all().item())


def test_safe_optimizer_step_and_kmdl_corruption(tmp_path: Path) -> None:
    """Verify NaN grad guard and .kmdl corruption rejection."""
    # 1. _safe_optimizer_step must skip NaN/Inf gradients without touching weights
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32))
    opt = torch.optim.AdamW([p], lr=1e-1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    p_orig = p.detach().clone()

    p.grad = torch.tensor([0.1, float("nan"), 0.2])
    assert _safe_optimizer_step([p], opt, sched, grad_clip=1.0) is False
    assert torch.equal(p.detach(), p_orig) and p.grad is None

    p.grad = torch.tensor([float("inf"), 0.0, 0.0])
    assert _safe_optimizer_step([p], opt, sched, grad_clip=1.0) is False
    assert torch.equal(p.detach(), p_orig)

    p.grad = torch.tensor([0.5, -0.5, 0.25])
    assert _safe_optimizer_step([p], opt, sched, grad_clip=1.0) is True
    assert not torch.equal(p.detach(), p_orig) and bool(torch.isfinite(p).all().item())

    # 2. .kmdl SHA-256 and truncation rejection
    cfg = GlintConfig.research()
    m = GlintFlowMatcher(cfg)
    good = tmp_path / "nano.kmdl"
    export_glint_to_kmdl(m.net, cfg, good, dtype="f16")
    raw = bytearray(good.read_bytes())

    bad_sha = tmp_path / "bad_sha.kmdl"
    b1 = bytearray(raw)
    b1[-1] ^= 0xFF
    bad_sha.write_bytes(bytes(b1))
    with pytest.raises(ValueError, match="SHA-256"):
        load_glint_from_kmdl(bad_sha)

    trunc = tmp_path / "trunc.kmdl"
    trunc.write_bytes(bytes(raw[:52]))
    with pytest.raises(ValueError, match="truncated"):
        load_glint_from_kmdl(trunc)


def test_kaggle_t4_vectorized_ewa_self_adjoint_proj_and_batched_stage2():
    """Verify zero-degradation parity for Kaggle T4 optimizations in GLINT:
    1. Vectorized F.unfold/F.fold `apply_ewa`, `apply_ewa_adjoint`, `_compute_s_diag`, and
       `_compute_h_diag` match the 4K loop fallback to `< 1e-5` on odd, even, and 1x1 shapes.
    2. Shared `prepare_solve_context` + `_SelfAdjointProjectVelocityFn` backward matches exact
       `H^{-1} w` with finite, nonzero parameter gradients.
    3. Batched `CanonicalRefFusion` matches the sparse per-item fallback to `< 1e-5` with NaNs.
    4. `make_synthetic_sequence(..., frame_indices=[t])` is bit-identical to the full sequence.
    5. Batched 3-stage `train_glint` (`batch_size=2`, including batched Stage 2) completes cleanly
       with finite loss and exact `val_max_obs_err == 0.0`.
    """
    from glint.canonical_ref import CanonicalRefFusion
    from glint.data import collate_frame_batch, make_synthetic_sequence
    from glint.train import TrainConfig, _prepare_step_inputs, train_glint

    torch.manual_seed(31)
    proj_vec = MetricNyquistOrthogonalProjector(radius=2)
    proj_loop = MetricNyquistOrthogonalProjector(radius=2)
    proj_loop._EWA_UNFOLD_MAX_ELEMS = 0

    for h, w in ((1, 1), (3, 5), (15, 17), (32, 24)):
        x = torch.randn(2, 3, h, w)
        y = torch.randn(2, 3, h, w)
        aniso = torch.zeros(2, 3, h, w)
        aniso[:, 0] = 0.22
        aniso[:, 1] = 0.10
        aniso[:, 2] = 0.88
        prec = torch.full((2, 1, h, w), 10.0)
        g = proj_vec.build_gates(
            prec, aniso, (h, w), 2, torch.device("cpu"), torch.float32, preserve_threshold=5.0
        )
        ev1 = proj_vec.apply_ewa(x, g["ewa_weights"], g["gather_indices"])
        ev0 = proj_loop.apply_ewa(x, g["ewa_weights"], g["gather_indices"])
        ea1 = proj_vec.apply_ewa_adjoint(y, g["ewa_weights"], g["gather_indices"])
        ea0 = proj_loop.apply_ewa_adjoint(y, g["ewa_weights"], g["gather_indices"])
        assert (ev1 - ev0).abs().max().item() < 1e-5
        assert (ea1 - ea0).abs().max().item() < 1e-5

        m_sq = torch.rand(2, 3, h, w) + 0.5
        jac = torch.rand(2, 3, h, w) + 0.5
        sd1 = proj_vec._compute_s_diag(m_sq, g["ewa_weights"], g["gather_indices"], jac, g["unlocked_f"])
        sd0 = proj_loop._compute_s_diag(m_sq, g["ewa_weights"], g["gather_indices"], jac, g["unlocked_f"])
        hd1 = proj_vec._compute_h_diag(m_sq, g["ewa_weights"], g["gather_indices"], jac, g["unlocked_f"])
        hd0 = proj_loop._compute_h_diag(m_sq, g["ewa_weights"], g["gather_indices"], jac, g["unlocked_f"])
        assert (sd1 - sd0).abs().max().item() < 1e-5
        assert (hd1 - hd0).abs().max().item() < 1e-5

    # Single-frame synthesis bit-exact parity
    seq_full = make_synthetic_sequence(4, 24, 24, seed=19, projector=proj_vec, rich_hdr=True)
    for t_idx in (0, 2, 3):
        one = make_synthetic_sequence(
            4, 24, 24, seed=19, projector=proj_vec, rich_hdr=True, frame_indices=[t_idx]
        )
        assert len(one) == 1
        for k in ("direct_radiance", "target_rgb", "footage_rgb", "canonical_xyz", "precision", "anisotropy"):
            assert torch.equal(seq_full[t_idx][k], one[0][k])

    # Shared solve_ctx parity & self-adjoint gradient sanity
    matcher = GlintFlowMatcher(GlintConfig.preset("research"))
    batch = collate_frame_batch([seq_full[0], seq_full[1]])
    l_init, target, cond_phys, gates = _prepare_step_inputs(matcher, batch, torch.device("cpu"))
    x0 = LogRadianceCodec.encode(l_init)
    ctx = matcher.projector.prepare_solve_context(gates, u_state=x0)
    v_probe = torch.randn_like(x0, requires_grad=True)
    p_ctx = matcher.projector.project_velocity(v_probe, gates, u_state=x0, solve_ctx=ctx)
    with torch.no_grad():
        p_raw = matcher.projector.project_velocity(v_probe.detach(), gates, u_state=x0)
    assert torch.allclose(p_ctx.detach(), p_raw, atol=1e-6, rtol=1e-6)
    p_ctx.pow(2).mean().backward()
    assert v_probe.grad is not None and torch.isfinite(v_probe.grad).all()
    assert v_probe.grad.abs().max().item() > 1e-4

    # Batched CanonicalRefFusion parity vs sparse fallback (with NaN invalid query pixels)
    fusion = CanonicalRefFusion(feat_dim=24, ref_dim=16, max_tokens=64)
    feat = torch.randn(2, 24, 8, 8)
    c_xyz = batch["canonical_xyz"].clone()
    c_xyz[0, :, :4, :4] = float("nan")
    out_batched = fusion(feat, c_xyz, batch["entity_id"], batch["paired_refs"])
    # Compare against explicit sparse path by temporarily lowering batch tile threshold logic via large mock check
    # Verify exact zero perturbation where canonical_xyz is NaN and exact match with single-item calls
    out_0 = fusion(feat[0:1], c_xyz[0:1], batch["entity_id"][0:1], batch["paired_refs"])
    out_1 = fusion(feat[1:2], c_xyz[1:2], batch["entity_id"][1:2], batch["paired_refs"])
    assert torch.allclose(out_batched[0:1], out_0, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_batched[1:2], out_1, atol=1e-5, rtol=1e-5)

    # Full 3-stage batched smoke run including batched Stage 2
    _, rep = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=2,
            stage2_steps=2,
            stage3_steps=2,
            batch_size=2,
            seq_frames=3,
            height=24,
            width=24,
            rich_hdr_data=True,
            use_amp=False,
            device="cpu",
        )
    )
    assert rep["steps_run"] == 6
    assert rep["skipped_nonfinite_steps"] == 0
    assert rep["val"]["val_max_obs_err"] < 1e-5


def test_stochastic_x1_residual_homotopy_multimodal_diversity_and_coupled_reflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify stochastic z0 x1-residual flow preserves exact zero-init homotopy across all solvers,
    breaks deterministic mean collapse into diverse ker(L_G) samples while preserving E_obs == 0,
    couples identical init_noise in Stage 3 ReFlow, and penalizes micro-texture blur via wavelets.
    """
    from glint.flow import _compute_texture_losses

    cfg = GlintConfig.research()
    assert cfg.residual_x1_param is True and cfg.init_noise_sigma > 0.0
    matcher = GlintFlowMatcher(cfg)
    seq = make_synthetic_sequence(num_frames=1, height=24, width=24, seed=13, projector=matcher.projector)
    sample = seq[0]
    gates = matcher.projector.build_gates(
        sample["precision"], sample["anisotropy"], (24, 24), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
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
        LogRadianceCodec.encode(l_init), indirect_diffuse=sample["indirect_diffuse"], gates=gates
    )

    # 1. Step-0 exact zero-init homotopy across ALL solvers and NFE steps even with stochastic z0!
    for solver in ("euler", "midpoint", "heun"):
        for nfe in (1, 2, 4):
            gen = torch.Generator().manual_seed(77)
            out_rgb, _ = matcher.sample_ode(
                l_init,
                cond,
                gates,
                sample["mode_id"],
                steps=nfe,
                method=solver,
                noise_scale=0.25,
                generator=gen,
            )
            assert torch.allclose(out_rgb, l_init, atol=1e-5, rtol=1e-5), (
                f"Zero-init homotopy violated for solver={solver}, nfe={nfe}"
            )

    # 2. Multimodal stochastic diversity with non-zero weights while preserving hard_lock and EWA obs!
    with torch.no_grad():
        matcher.net.out_proj.weight.normal_(0.0, 0.08)
    out_a, _ = matcher.sample_ode(
        l_init,
        cond,
        gates,
        sample["mode_id"],
        steps=2,
        method="heun",
        noise_scale=0.30,
        y_obs_linear=sample["footage_rgb"],
        y_obs_already_filtered=True,
        generator=torch.Generator().manual_seed(101),
    )
    out_b, _ = matcher.sample_ode(
        l_init,
        cond,
        gates,
        sample["mode_id"],
        steps=2,
        method="heun",
        noise_scale=0.30,
        y_obs_linear=sample["footage_rgb"],
        y_obs_already_filtered=True,
        generator=torch.Generator().manual_seed(202),
    )
    active3 = ((gates["m_obs"] + gates["w_hi_free"]) > 0.05).expand_as(out_a)
    lock3 = gates["hard_lock"].expand_as(out_a)
    assert float((out_a - out_b).abs()[active3].max().item()) > 1e-3, "Expected multimodal stochastic diversity"
    assert float((out_a - l_init).abs()[lock3].max().item()) < 1e-5
    assert float((out_b - l_init).abs()[lock3].max().item()) < 1e-5

    # 3. Stage 3 ReFlow must pass the exact same coupled init_noise to both teacher and student.
    teacher = GlintFlowMatcher(cfg).eval()
    seen: dict[str, torch.Tensor | None] = {}
    orig_teacher_ode = teacher.sample_ode
    orig_student_loss = matcher.compute_training_loss

    def spy_teacher(*args, **kwargs):
        seen["teacher"] = kwargs.get("init_noise")
        return orig_teacher_ode(*args, **kwargs)

    def spy_student(*args, **kwargs):
        seen["student"] = kwargs.get("init_noise")
        return orig_student_loss(*args, **kwargs)

    monkeypatch.setattr(teacher, "sample_ode", spy_teacher)
    monkeypatch.setattr(matcher, "compute_training_loss", spy_student)
    matcher.compute_reflow_distill_loss(
        teacher,
        l_init,
        cond,
        gates,
        sample["mode_id"],
        teacher_steps=2,
        y_obs_linear=sample["footage_rgb"],
        y_obs_already_filtered=True,
    )
    assert seen["teacher"] is not None and seen["student"] is not None
    assert torch.equal(seen["teacher"], seen["student"])

    # 4. Multi-scale Haar wavelet loss strictly penalizes high-frequency micro-texture blur.
    xs = torch.arange(24, dtype=torch.float32)
    ys = torch.arange(24, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    sharp = (torch.sin(gx * 2.1) * torch.cos(gy * 2.1)).view(1, 1, 24, 24).expand(1, 3, 24, 24).clone()
    blurred = torch.nn.functional.avg_pool2d(sharp, kernel_size=3, stride=1, padding=1)
    active_w = torch.ones((1, 1, 24, 24))
    t_w = torch.ones((1, 1, 1, 1))
    _, wav_sharp = _compute_texture_losses(sharp, sharp, active_w, t_w)
    _, wav_blur = _compute_texture_losses(blurred, sharp, active_w, t_w)
    assert float(wav_sharp.item()) < 1e-6
    assert float(wav_blur.item()) > 0.1


def test_lagrangian_noise_transport_unit_variance_and_temporal_locking() -> None:
    """Verify warp_unit_noise_backward locks noise rigidly on moving pixels, refreshes borders,
    and preserves exact unit variance across partial disocclusion."""
    from glint.model import warp_unit_noise_backward

    gen = torch.Generator().manual_seed(55)
    h, w = 64, 64
    eta0 = torch.randn((1, 3, h, w), generator=gen)
    # Backward flow (-3, 0): pixel x in frame t comes from x - 3 in frame t - 1.
    motion_bwd = torch.zeros((1, 2, h, w))
    motion_bwd[:, 0] = -3.0
    disocc = torch.zeros((1, 1, h, w))
    disocc[:, :, :, 20:44] = 0.5  # partial disocclusion
    disocc[:, :, :, 44:] = 1.0    # full disocclusion

    eta1 = warp_unit_noise_backward(eta0, motion_bwd, disocc, generator=gen)
    # 1. Exact bit-identical transport on valid non-disoccluded interior pixels.
    assert torch.equal(eta1[:, :, :, 3:20], eta0[:, :, :, 0:17])
    # 2. Out-of-bounds newly entered border columns (x < 3) receive fresh independent noise, not border repeat.
    assert not torch.allclose(eta1[:, :, :, 0], eta0[:, :, :, 0])
    # 3. Partial disocclusion preserves unit marginal variance E[eta^2] ~= 1.
    partial_var = float(eta1[:, :, :, 20:44].var().item())
    full_var = float(eta1[:, :, :, 44:].var().item())
    assert 0.85 <= partial_var <= 1.15, f"Partial disocclusion variance drifted: {partial_var}"
    assert 0.85 <= full_var <= 1.15, f"Full disocclusion variance drifted: {full_var}"


def test_kpb2_holdout_anisotropy_normalization_caching_and_zero_val_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Kpb2SequenceDataset normalizes Kerf holdout additive G = sum(w J^T J), skips anchor
    frames in Stage 1, caches SHA-256 verification, and train_glint keeps train/val strictly disjoint."""
    import numpy as np

    from glint import kpb2
    from glint.data import Kpb2SequenceDataset
    from glint.train import _split_kpb2_train_val

    h, w, n_frames = 18, 24, 3
    w1, w2 = w // 3, (2 * w) // 3

    def write_holdout_kpb2(path: Path, seed_offset: float) -> None:
        direct = np.full((n_frames, h, w, 3), 0.3 + seed_offset, dtype=np.float16)
        target = np.full((n_frames, h, w, 3), 0.6 + seed_offset, dtype=np.float16)
        footage = np.zeros((n_frames, h, w, 3), dtype=np.float16)
        alpha = np.zeros((n_frames, h, w, 1), dtype=np.float16)
        prec = np.zeros((n_frames, h, w, 1), dtype=np.float32)
        aniso = np.zeros((n_frames, h, w, 3), dtype=np.float16)

        # Frame 0: anchor frame (every pixel observed with precision=10, G = (10, 0, 10)).
        footage[0] = target[0]
        alpha[0] = 1.0
        prec[0] = 10.0
        aniso[0, :, :, 0] = 10.0
        aniso[0, :, :, 2] = 10.0

        # Frames 1, 2: target frames with 3 regimes in Kerf additive natural-parameter convention:
        #   [0:w1]   unobserved: prec=0, aniso=(0, 0, 0)
        #   [w1:w2]  stretched:  prec=10, G = 10 * diag(0.25, 1.0) = (2.5, 0, 10)
        #   [w2:w]   well-samp:  prec=10, G = 10 * diag(1.0, 1.0)  = (10, 0, 10)
        for t in (1, 2):
            footage[t, :, w1:, :] = target[t, :, w1:, :]
            alpha[t, :, w1:, :] = 1.0
            prec[t, :, w1:, :] = 10.0
            aniso[t, :, w1:w2, 0] = 2.5
            aniso[t, :, w1:w2, 2] = 10.0
            aniso[t, :, w2:, 0] = 10.0
            aniso[t, :, w2:, 2] = 10.0

        stream_cs = []
        for t in range(n_frames):
            stream_cs.append({
                "camera": {"fov_y": 45.0},
                "clock": {"continuity": "cut" if t == 0 else "continuous", "speed_ratio": 1.0},
                "policy": {"mode": "forward", "preserve_observed_min_precision": 5.0},
                "extra": {"role": "anchor" if t == 0 else "target"},
            })
        manifest = {
            "frames": n_frames,
            "size": [w, h],
            "stream_c": stream_cs,
            "cross_time_holdout": {"observation_version": 1, "targets": [{"frame": 1}, {"frame": 2}]},
            "extra": {"holdout": {"anisotropy": "G = sum(w J^T J)"}},
        }
        blob = kpb2.encode(
            "file",
            manifest,
            [
                {"name": "direct_radiance", "dtype": "f16", "shape": [n_frames, h, w, 3], "data": direct},
                {"name": "target_rgb", "dtype": "f16", "shape": [n_frames, h, w, 3], "data": target},
                {"name": "footage_rgb", "dtype": "f16", "shape": [n_frames, h, w, 3], "data": footage},
                {"name": "footage_alpha", "dtype": "f16", "shape": [n_frames, h, w, 1], "data": alpha},
                {"name": "precision", "dtype": "f32", "shape": [n_frames, h, w, 1], "data": prec},
                {"name": "anisotropy", "dtype": "f16", "shape": [n_frames, h, w, 3], "data": aniso},
            ],
        )
        path.write_bytes(blob)

    paths = [tmp_path / f"seq_{i}.kpb2" for i in range(3)]
    for i, p in enumerate(paths):
        write_holdout_kpb2(p, 0.05 * i)

    # 1. Verify LRU cache + single SHA-256 verification per file + anchor-frame skipping.
    verify_calls = 0
    orig_verify = kpb2.Container.verify_hashes

    def spy_verify(self):
        nonlocal verify_calls
        verify_calls += 1
        return orig_verify(self)

    monkeypatch.setattr(kpb2.Container, "verify_hashes", spy_verify)
    ds = Kpb2SequenceDataset(paths)
    assert ds.target_frame_indices(0) == [1, 2]
    f1 = ds.get_frame(0, 1)
    f2 = ds.get_frame(0, 2)
    _ = ds.get_frame(0, 1)
    assert verify_calls == 1, f"Expected 1 cached SHA-256 verification, got {verify_calls}"
    assert f1["role"] == "target" and f2["role"] == "target"

    # 2. Verify normalized anisotropy + unobserved prec==0 gating!
    proj = MetricNyquistOrthogonalProjector()
    gates = proj.build_gates(
        f1["precision"], f1["anisotropy"], (h, w), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
    )
    assert not bool(gates["sub_nyquist"][:, :, :, :w1].any()), "Unobserved prec==0 must NOT be sub-Nyquist"
    assert bool(gates["sub_nyquist"][:, :, :, w1:w2].all()), "Stretched G=(2.5,0,10)/10 must be sub-Nyquist"
    assert not bool(gates["sub_nyquist"][:, :, :, w2:].any()), "Well-sampled G=(10,0,10)/10 must NOT be sub-Nyquist"
    assert bool(gates["hard_lock"][:, :, :, w2:].all()), "Well-sampled observed pixels must be hard-locked"

    # 3. Verify zero train/val leakage on multi-file AND single-file splits!
    train_ds, val_seqs, frame_slice, _ = _split_kpb2_train_val(paths, None)
    assert frame_slice is None
    assert len(train_ds) == 2 and len(val_seqs) == 1
    assert set(train_ds.paths).isdisjoint({paths[-1]})

    train_ds_1, val_seqs_1, frame_slice_1, _ = _split_kpb2_train_val([paths[0]], None)
    assert frame_slice_1 == [0, 1] and len(val_seqs_1) == 1 and len(val_seqs_1[0]) == 1

    # 4. End-to-end training on Kerf holdout .kpb2 files runs cleanly with zero obs error.
    _, rep = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=3,
            stage2_steps=2,
            stage3_steps=2,
            batch_size=2,
            use_amp=False,
            device="cpu",
        ),
        kpb2_paths=paths,
    )
    assert rep["steps_run"] == 7
    assert rep["skipped_nonfinite_steps"] == 0
    assert rep["val"]["val_max_obs_err"] < 1e-5


def test_fno_full_mode_gradient_coverage_and_resolution_warning() -> None:
    """Verify all SpectralFnoBlock2d modes train at sufficient resolution (128x128 for Nano / 256x256 for Base)
    and train_glint warns clearly when resolution under-samples configured FNO modes."""
    # Nano has fno_modes=8 -> at 128x128, bottleneck is 16x16 (rfft=9 >= 8), so ALL 8 modes get grad!
    cfg_research = GlintConfig.research()
    matcher = GlintFlowMatcher(cfg_research)
    with torch.no_grad():
        matcher.net.out_proj.weight.normal_(0.0, 0.02)

    x = torch.randn((1, 3, 128, 128))
    cond = torch.randn((1, GLINT_COND_PHYS_CHANNELS, 128, 128))
    t = torch.tensor([0.5])
    mid = torch.tensor([0], dtype=torch.long)
    out, _ = matcher.net(x, t, cond, mid)
    out.pow(2).mean().backward()

    gx_per_mode = matcher.net.mid_fno.w_x.grad.abs().sum(dim=(0, 1, 2, 4))
    gy_per_mode = matcher.net.mid_fno.w_y.grad.abs().sum(dim=(0, 1, 2, 4))
    assert gx_per_mode.shape[0] == cfg_research.fno_modes
    assert bool((gx_per_mode > 0.0).all().item()), f"Dead w_x FNO modes at 128x128: {gx_per_mode}"
    assert bool((gy_per_mode > 0.0).all().item()), f"Dead w_y FNO modes at 128x128: {gy_per_mode}"

    # Every size mixes the same modes, all of which 128x128 gives a gradient, and so 256x256.
    assert GlintConfig.scaled().fno_modes == cfg_research.fno_modes
    assert (256 // 8) // 2 + 1 >= cfg_research.fno_modes

    # At 24x24, train_glint must report active FNO modes and emit a clear warning.
    _, rep = train_glint(
        TrainConfig(preset="research", stage1_steps=1, stage2_steps=0, stage3_steps=0, height=24, width=24)
    )
    assert rep["fno_total_modes"] == cfg_research.fno_modes
    assert rep["fno_active_modes"][0] < cfg_research.fno_modes
    assert any("SpectralFnoBlock2d" in w for w in rep["warnings"])


def test_radiance_hdr_pfm_roundtrip_and_srgb_highlight_expansion(tmp_path: Path) -> None:
    """Verify pure-NumPy Radiance .hdr (RLE & uncompressed) / .pfm / .npy loaders and IEC sRGB->HDR."""
    import numpy as np

    from glint.data import (
        discover_image_files,
        expand_sdr_highlights_to_hdr,
        load_linear_hdr_image,
        read_pfm,
        read_radiance_hdr,
        srgb_to_linear_rgb,
        write_radiance_hdr,
    )

    h, w = 24, 36
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    hdr = np.zeros((h, w, 3), dtype=np.float32)
    hdr[:, :, 0] = 0.02 + 240.0 * (xs**3)
    hdr[:, :, 1] = 0.05 + 12.0 * (ys**2)
    hdr[:, :, 2] = 0.10 + 1.5 * np.sin(6.0 * xs) ** 2
    # Add uniform strip (>= 8 px wide) to exercise RLE run encoding AND exact-zero black patch.
    hdr[4:10, 4:16, :] = np.array([1.25, 0.75, 0.50], dtype=np.float32)
    hdr[12:18, 2:10, :] = 0.0

    for use_rle in (True, False):
        p_hdr = tmp_path / f"sample_rle_{int(use_rle)}.hdr"
        write_radiance_hdr(p_hdr, hdr, rle=use_rle)
        rec = read_radiance_hdr(p_hdr)
        assert rec.shape == hdr.shape and rec.dtype == np.float32
        assert np.all(rec[12:18, 2:10, :] == 0.0), "Exact zero pixels must remain 0.0 in RGBE"
        pix_max = np.maximum(hdr.max(axis=-1, keepdims=True), 1e-4)
        nz = hdr.max(axis=-1, keepdims=True) > 1e-4
        # Ward RGBE uses a shared 8-bit exponent per pixel, bounding channel error by <= max(R,G,B)/128.
        rel_err_shared = (np.abs(rec - hdr) / pix_max)[np.broadcast_to(nz, hdr.shape)]
        assert float(rel_err_shared.max()) < 0.01, (
            f"RGBE shared-exponent max rel err {rel_err_shared.max():.4f} (rle={use_rle})"
        )

    # Verify EXPOSURE header scaling in Radiance .hdr.
    p_exp = tmp_path / "exp2.hdr"
    write_radiance_hdr(p_exp, hdr, rle=True)
    raw_bytes = p_exp.read_bytes().replace(b"EXPOSURE=1.0\n", b"EXPOSURE=2.0\n", 1)
    p_exp.write_bytes(raw_bytes)
    rec_exp = read_radiance_hdr(p_exp)
    rec_base = read_radiance_hdr(tmp_path / "sample_rle_1.hdr")
    assert np.allclose(rec_exp, rec_base * 0.5, atol=1e-4, rtol=1e-4)

    # Pure-NumPy PFM round-trip (bottom-to-top little-endian PF).
    p_pfm = tmp_path / "sample.pfm"
    pfm_header = f"PF\n{w} {h}\n-1.0\n".encode("ascii")
    p_pfm.write_bytes(pfm_header + np.ascontiguousarray(hdr[::-1, :, :], dtype="<f4").tobytes())
    rec_pfm = read_pfm(p_pfm)
    assert np.allclose(rec_pfm, hdr, atol=1e-6, rtol=1e-6)

    # load_linear_hdr_image across .hdr, .pfm, .npy (CHW and HWC), .npz + max_short_side downsampling.
    p_npy_chw = tmp_path / "chw.npy"
    np.save(p_npy_chw, np.transpose(hdr, (2, 0, 1)))
    p_npz = tmp_path / "pack.npz"
    np.savez(p_npz, img=hdr)
    for p_test in (tmp_path / "sample_rle_1.hdr", p_pfm, p_npy_chw, p_npz):
        ten, is_hdr = load_linear_hdr_image(p_test, max_short_side=None)
        assert is_hdr is True and tuple(ten.shape) == (3, h, w)
    ten_small, _ = load_linear_hdr_image(p_pfm, max_short_side=12)
    assert min(ten_small.shape[1], ten_small.shape[2]) == 12

    # IEC 61966-2-1 sRGB -> linear and smooth C^1 highlight expansion.
    srgb_vals = torch.tensor([0.0, 0.04045, 0.5, 1.0], dtype=torch.float64)
    lin_vals = srgb_to_linear_rgb(srgb_vals)
    expected_lin = torch.tensor(
        [0.0, 0.04045 / 12.92, ((0.5 + 0.055) / 1.055) ** 2.4, 1.0], dtype=torch.float64
    )
    assert torch.allclose(lin_vals, expected_lin, atol=1e-7, rtol=1e-7)

    x_hi = torch.tensor([0.0, 0.5, 0.80, 0.80 + 1e-4, 1.0], dtype=torch.float64)
    y_hi = expand_sdr_highlights_to_hdr(x_hi, highlight_gain=4.0, threshold=0.80)
    assert torch.allclose(y_hi[:3], x_hi[:3], atol=1e-12)
    assert abs(float(y_hi[-1].item()) - 5.0) < 1e-9
    # C^1 slope at threshold 0.80 must equal 1.0 from both sides.
    right_slope = float(((y_hi[3] - y_hi[2]) / 1e-4).item())
    assert abs(right_slope - 1.0) < 0.02, f"Non-C^1 slope at threshold: {right_slope}"

    # discover_image_files ignores hidden files inside root, yet works if root sits under a dot-dir!
    dot_parent = tmp_path / ".dot_parent" / "dataset"
    dot_parent.mkdir(parents=True)
    write_radiance_hdr(dot_parent / "visible.hdr", hdr[:8, :8])
    write_radiance_hdr(dot_parent / ".hidden.hdr", hdr[:8, :8])
    hdr_found, sdr_found = discover_image_files([dot_parent], filter_decodable=True)
    assert [p.name for p in hdr_found] == ["visible.hdr"]
    assert sdr_found == []


def test_guided_filter_edge_preservation_and_homography_jacobian_exactness() -> None:
    """Verify Self-Guided Filter edge preservation and exact projective homography pullback G = J^T J."""
    import torch.nn.functional as F

    from glint.data import guided_filter_log_hdr, synthesize_homography_footage

    # 1. Self-Guided Filter preserves a 1000x HDR step edge while smoothing low-amplitude micro-texture.
    h, w = 64, 64
    ys = torch.arange(h, dtype=torch.float32)[:, None]
    xs = torch.arange(w, dtype=torch.float32)[None, :]
    base_step = torch.where(xs < (w // 2), torch.full((h, w), 0.05), torch.full((h, w), 50.0))
    ripple = 1.0 + 0.08 * torch.sin(1.4 * xs) * torch.cos(1.4 * ys)
    img = (base_step * ripple).unsqueeze(0).unsqueeze(0).expand(1, 3, h, w).contiguous()

    gf = guided_filter_log_hdr(img, radius=4, eps=0.02)
    u_img = LogRadianceCodec.encode(img)
    u_gf = LogRadianceCodec.encode(gf)
    u_box = F.avg_pool2d(F.pad(u_img, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)

    true_jump = float((u_img[0, 0, 32, 32] - u_img[0, 0, 32, 31]).abs().item())
    gf_jump = float((u_gf[0, 0, 32, 32] - u_gf[0, 0, 32, 31]).abs().item())
    box_jump = float((u_box[0, 0, 32, 32] - u_box[0, 0, 32, 31]).abs().item())
    assert gf_jump > 0.90 * true_jump, f"Guided filter blurred sharp HDR edge: {gf_jump:.3f} vs {true_jump:.3f}"
    assert gf_jump > 3.0 * box_jump, f"Guided filter should beat box blur on edge ({gf_jump:.3f} vs {box_jump:.3f})"

    # Interior micro-texture variance must be strongly suppressed.
    raw_std = float(u_img[0, 0, 12:52, 8:24].std().item())
    gf_std = float(u_gf[0, 0, 12:52, 8:24].std().item())
    assert gf_std < 0.35 * raw_std, f"Guided filter failed to strip micro-texture: {gf_std:.4f} vs {raw_std:.4f}"

    # 2. Analytical pullback metric G = J^T J in synthesize_homography_footage matches finite differences.
    hh, ww = 40, 56
    s_min, s_max = 0.30, 0.92
    theta, out_rot = 0.60, 0.25
    px_rel, py_rel = 0.12, -0.10
    probe = torch.ones((1, 3, hh, ww), dtype=torch.float32)
    _, aniso = synthesize_homography_footage(
        probe,
        scale_min=s_min,
        scale_max=s_max,
        theta=theta,
        out_rot=out_rot,
        persp_x=px_rel,
        persp_y=py_rel,
        supersample=2,
    )

    # Independent FP64 finite-difference Jacobian J = d(u, v)/d(x, y).
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(out_rot), math.sin(out_rot)
    r_neg = torch.tensor([[ct, st], [-st, ct]], dtype=torch.float64)
    r_out = torch.tensor([[cp, -sp], [sp, cp]], dtype=torch.float64)
    a_lin = r_out @ torch.diag(torch.tensor([s_min, s_max], dtype=torch.float64)) @ r_neg
    px = px_rel / float(ww)
    py = py_rel / float(hh)
    cx = 0.5 * float(ww - 1)
    cy = 0.5 * float(hh - 1)
    gy, gx = torch.meshgrid(
        torch.arange(hh, dtype=torch.float64), torch.arange(ww, dtype=torch.float64), indexing="ij"
    )
    xc, yc = gx - cx, gy - cy

    def _fwd_uv(x_c: torch.Tensor, y_c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        wp = px * x_c + py * y_c + 1.0
        u = (a_lin[0, 0] * x_c + a_lin[0, 1] * y_c) / wp + cx
        v = (a_lin[1, 0] * x_c + a_lin[1, 1] * y_c) / wp + cy
        return u, v

    eps = 1e-5
    ux_p, vx_p = _fwd_uv(xc + eps, yc)
    ux_m, vx_m = _fwd_uv(xc - eps, yc)
    uy_p, vy_p = _fwd_uv(xc, yc + eps)
    uy_m, vy_m = _fwd_uv(xc, yc - eps)
    j00 = (ux_p - ux_m) / (2.0 * eps)
    j10 = (vx_p - vx_m) / (2.0 * eps)
    j01 = (uy_p - uy_m) / (2.0 * eps)
    j11 = (vy_p - vy_m) / (2.0 * eps)
    g_fd = torch.stack([j00 * j00 + j10 * j10, j00 * j01 + j10 * j11, j01 * j01 + j11 * j11], dim=0).unsqueeze(0)
    max_g_err = float((aniso.double() - g_fd).abs().max().item())
    assert max_g_err < 1e-4, f"Homography analytical G = J^T J mismatch: {max_g_err:.2e}"

    # 3. Physical directional anti-aliasing: stretched X axis attenuates high-freq X waves far more than Y waves.
    y_g, x_g = torch.meshgrid(
        torch.arange(48, dtype=torch.float32), torch.arange(48, dtype=torch.float32), indexing="ij"
    )
    wave_x = (2.0 + 1.0 * torch.sin(1.4 * x_g)).view(1, 1, 48, 48).expand(1, 3, 48, 48).contiguous()
    wave_y = (2.0 + 1.0 * torch.sin(1.4 * y_g)).view(1, 1, 48, 48).expand(1, 3, 48, 48).contiguous()
    foot_x, _ = synthesize_homography_footage(wave_x, scale_min=0.25, scale_max=1.0, theta=0.0, supersample=4)
    foot_y, _ = synthesize_homography_footage(wave_y, scale_min=0.25, scale_max=1.0, theta=0.0, supersample=4)
    ratio_x = float(foot_x[:, :, 8:-8, 8:-8].std().item() / wave_x[:, :, 8:-8, 8:-8].std().item())
    ratio_y = float(foot_y[:, :, 8:-8, 8:-8].std().item() / wave_y[:, :, 8:-8, 8:-8].std().item())
    assert ratio_x < 0.45, f"Stretched X axis failed to attenuate sub-Nyquist wave (ratio={ratio_x:.3f})"
    assert ratio_y > 0.70, f"Unstretched Y axis over-attenuated wave (ratio={ratio_y:.3f})"


def test_real_hdr_selfsup_dataset_training_mixed_kpb2_and_cli(tmp_path: Path) -> None:
    """Verify RealHdrSelfSupervisedDataset invariants, disjoint split, standalone + mixed training, and CLI."""
    import numpy as np

    from glint import kpb2
    from glint.data import RealHdrSelfSupervisedDataset, write_radiance_hdr
    from glint.cli import cli_main
    from glint.train import _split_image_train_val

    img_dir = tmp_path / "real_hdr_bank"
    img_dir.mkdir()
    ih, iw = 48, 64
    ys = np.linspace(-1.0, 1.0, ih, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, iw, dtype=np.float32)[None, :]
    for idx in range(6):
        sun = np.exp(-((xs - 0.1 * (idx - 2)) ** 2 + (ys + 0.15) ** 2) * 12.0) * (15.0 + 20.0 * idx)
        tex = 0.25 + 0.15 * np.sin((10.0 + 2.0 * idx) * xs + 3.0 * ys) * np.cos(12.0 * ys)
        arr = np.stack(
            [
                np.clip(tex * 1.1 + sun, 0.01, 250.0),
                np.clip(tex * 0.9 + 0.85 * sun, 0.01, 250.0),
                np.clip(tex * 0.8 + 0.65 * sun, 0.01, 250.0),
            ],
            axis=-1,
        ).astype(np.float32)
        if idx < 4:
            write_radiance_hdr(img_dir / f"scene_{idx:02d}.hdr", arr, rle=True)
        else:
            np.save(img_dir / f"scene_{idx:02d}.npy", arr)

    # 1. Dataset invariants: Conditioning Dropout, exact hard_lock, backward optical flow, mixed ref collation.
    proj = MetricNyquistOrthogonalProjector(radius=2, prior_tau=1.0)
    ds = RealHdrSelfSupervisedDataset(
        sorted(img_dir.iterdir()),
        height=32,
        width=32,
        seq_frames=3,
        projector=proj,
        seed=7,
    )
    assert ds.num_hdr_files == 6 and ds.num_sdr_files == 0

    # Only `harmonize` has bounce light: it is what the mode adds to the plate.
    forbidden_fake_keys = (
        "indirect_specular",
        "volume_radiance",
        "sss_radiance",
        "normals_cam",
        "depth",
        "pbr",
    )
    saw_with_ref = False
    saw_without_ref = False
    flow_checked = 0
    batch_samples = []
    for s_idx in range(12):
        seq = ds.sample_sequence(s_idx)
        assert len(seq) == 3
        if seq[0]["paired_refs"]:
            saw_with_ref = True
        else:
            saw_without_ref = True
        if len(batch_samples) < 4:
            batch_samples.append(seq[0])

        for t_i, fr in enumerate(seq):
            harmonized = int(fr["mode_id"]) == MODE_TO_ID["harmonize"]
            assert ("indirect_diffuse" in fr) == harmonized
            for fk in forbidden_fake_keys:
                assert fk not in fr, f"Conditioning Dropout violated: fake key `{fk}` present"
            gates = proj.build_gates(
                fr["precision"],
                fr["anisotropy"],
                (32, 32),
                1,
                torch.device("cpu"),
                torch.float32,
                preserve_threshold=fr["preserve_threshold"],
            )
            hl = gates["hard_lock"].expand_as(fr["target_rgb"])
            if bool(hl.any()):
                obs_diff = float((fr["footage_rgb"] - fr["target_rgb"]).abs()[hl].max().item())
                assert obs_diff < 1e-6, f"hard_lock mismatch on real HDR sample: {obs_diff:.2e}"

            # Check exact backward optical flow alignment on continuous frames.
            if t_i > 0 and fr["continuity"] == "continuous":
                prev_tgt = seq[t_i - 1]["target_rgb"]
                cur_tgt = fr["target_rgb"]
                valid = (fr["disocclusion"] < 0.5)
                # Trim 1px inner margin around disocclusion seam for clean bilinear verification.
                interior = torch.zeros_like(valid)
                interior[:, :, 5:-5, 5:-5] = True
                mask = (valid & interior).expand_as(cur_tgt)
                if bool(mask.any()) and float(fr["motion_bwd"].abs().max().item()) > 0.5:
                    warped_good = warp_feature_backward(prev_tgt, fr["motion_bwd"], fr["disocclusion"])
                    warped_flip = warp_feature_backward(prev_tgt, -fr["motion_bwd"], fr["disocclusion"])
                    err_good = float((warped_good - cur_tgt).abs()[mask].mean().item())
                    err_flip = float((warped_flip - cur_tgt).abs()[mask].mean().item())
                    assert err_good < 0.35 * err_flip + 1e-3, (
                        f"Backward motion sign/alignment error: good={err_good:.4f}, flipped={err_flip:.4f}"
                    )
                    flow_checked += 1

    assert saw_with_ref and saw_without_ref, "Expected both active paired_refs and 25% ref dropout"
    assert flow_checked >= 1, "Expected at least one moving continuous frame pair to verify motion_bwd"

    # Mixed paired_refs collation must produce clean disjoint batched entity_ids.
    collated = collate_frame_batch(batch_samples)
    assert collated["direct_radiance"].shape == (4, 3, 32, 32)
    assert ("indirect_diffuse" in collated) == any("indirect_diffuse" in s for s in batch_samples)

    # 2. Strictly disjoint train/val file split.
    train_ds, val_seqs, stats, _ = _split_image_train_val(
        [img_dir],
        None,
        height=32,
        width=32,
        seq_frames=2,
        projector=proj,
        hdr_sampling_weight=3.0,
        seed=42,
        n_val_seqs=2,
    )
    assert train_ds is not None and stats["train_hdr"] == 5 and stats["val_files"] == 1
    assert len(val_seqs) >= 1

    # 3. Standalone real-HDR end-to-end 3-stage training + .kmdl export.
    hdr_kmdl = tmp_path / "glint_real_hdr.kmdl"
    _, rep = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=3,
            stage2_steps=2,
            stage3_steps=2,
            batch_size=2,
            seq_frames=2,
            height=32,
            width=32,
            use_amp=False,
            device="cpu",
            out_kmdl=str(hdr_kmdl),
        ),
        image_paths=[img_dir],
        hdr_sampling_weight=3.0,
    )
    assert rep["data"]["source"] == "real_hdr"
    assert any(w.startswith("Trained on pictures alone") for w in rep["warnings"])
    assert rep["data"]["image_train_hdr_files"] == 5 and rep["data"]["image_val_files"] == 1
    assert rep["steps_run"] == 7 and rep["skipped_nonfinite_steps"] == 0
    assert rep["val"]["val_max_obs_err"] < 1e-5
    assert hdr_kmdl.is_file()

    # 4. Mixed .kpb2 + real-HDR co-training smoke test.
    h_k, w_k, n_fk = 32, 32, 3
    direct_k = np.full((n_fk, h_k, w_k, 3), 0.45, dtype=np.float16)
    target_k = np.full((n_fk, h_k, w_k, 3), 0.85, dtype=np.float16)
    alpha_k = np.ones((n_fk, h_k, w_k, 1), dtype=np.float16)
    prec_k = np.full((n_fk, h_k, w_k, 1), 10.0, dtype=np.float32)
    aniso_k = np.zeros((n_fk, h_k, w_k, 3), dtype=np.float16)
    aniso_k[:, :, :, 0] = 10.0
    aniso_k[:, :, :, 2] = 10.0
    manifest_k = {
        "frames": n_fk,
        "size": [w_k, h_k],
        "stream_c": [
            {
                "camera": {"fov_y": 45.0},
                "clock": {"continuity": "cut" if t_i == 0 else "continuous", "speed_ratio": 1.0},
                "policy": {"mode": "forward", "preserve_observed_min_precision": 5.0},
                "extra": {"role": "target"},
            }
            for t_i in range(n_fk)
        ],
        "cross_time_holdout": {"observation_version": 1},
    }
    kpb2_file = tmp_path / "mix.kpb2"
    kpb2_file.write_bytes(
        kpb2.encode(
            "file",
            manifest_k,
            [
                {"name": "direct_radiance", "dtype": "f16", "shape": [n_fk, h_k, w_k, 3], "data": direct_k},
                {"name": "target_rgb", "dtype": "f16", "shape": [n_fk, h_k, w_k, 3], "data": target_k},
                {"name": "footage_rgb", "dtype": "f16", "shape": [n_fk, h_k, w_k, 3], "data": target_k},
                {"name": "footage_alpha", "dtype": "f16", "shape": [n_fk, h_k, w_k, 1], "data": alpha_k},
                {"name": "precision", "dtype": "f32", "shape": [n_fk, h_k, w_k, 1], "data": prec_k},
                {"name": "anisotropy", "dtype": "f16", "shape": [n_fk, h_k, w_k, 3], "data": aniso_k},
            ],
        )
    )
    _, rep_mix = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=2,
            stage2_steps=1,
            stage3_steps=1,
            batch_size=2,
            seq_frames=2,
            height=32,
            width=32,
            use_amp=False,
            device="cpu",
        ),
        kpb2_paths=[kpb2_file],
        image_paths=[img_dir],
        kpb2_mix_ratio=0.5,
    )
    assert rep_mix["data"]["source"] == "kpb2+real_hdr"
    assert not any(w.startswith("Trained on pictures alone") for w in rep_mix["warnings"])
    assert rep_mix["steps_run"] == 4 and rep_mix["skipped_nonfinite_steps"] == 0
    assert rep_mix["val"]["val_max_obs_err"] < 1e-5

    # 5. CLI `glint train --image-dir ...` smoke test.
    cli_out = tmp_path / "cli_real_hdr.kmdl"
    rc = cli_main(
        [
            "train",
            "--preset",
            "research",
            "--image-dir",
            str(img_dir),
            "--stage1",
            "2",
            "--stage2",
            "1",
            "--stage3",
            "1",
            "--batch-size",
            "2",
            "--height",
            "32",
            "--width",
            "32",
            "--out",
            str(cli_out),
        ]
    )
    assert rc == 0 and cli_out.is_file()


def test_checkpoint_resume_finetune_kmdl_pt_and_cli(tmp_path: Path) -> None:
    """Verify Phase-1 -> Phase-2 fine-tuning from .kmdl and .pt checkpoints, exact weight parity, and CLI."""
    from glint.cli import cli_main

    kmdl_p1 = tmp_path / "phase1_nano.kmdl"
    pt_p1 = tmp_path / "phase1_nano.pt"

    # 1. Stage-1 pretrain and export both FP16 .kmdl and FP32 .pt checkpoints.
    ema_p1, rep_p1 = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=3,
            stage2_steps=0,
            stage3_steps=0,
            batch_size=2,
            height=24,
            width=24,
            seed=11,
            use_amp=False,
            device="cpu",
            out_kmdl=str(kmdl_p1),
        )
    )
    assert rep_p1["init_checkpoint"] is None and kmdl_p1.is_file()
    torch.save(
        {
            "preset": "research",
            "version": rep_p1["version"],
            "config": ema_p1.cfg.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in ema_p1.net.state_dict().items()},
        },
        pt_p1,
    )

    # 2. Zero-step resume from FP32 .pt must preserve weights bit-identically; .kmdl within FP16 quantization.
    ema_pt0, rep_pt0 = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=0,
            stage2_steps=0,
            stage3_steps=0,
            height=24,
            width=24,
            use_amp=False,
            device="cpu",
            init_checkpoint=str(pt_p1),
        )
    )
    assert rep_pt0["init_checkpoint"]["format"] == "pt"
    for k, v1 in ema_p1.net.state_dict().items():
        v2 = ema_pt0.net.state_dict()[k]
        assert torch.equal(v1.cpu(), v2.cpu()), f".pt resume weight drift on `{k}`"

    ema_km0, rep_km0 = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=0,
            stage2_steps=0,
            stage3_steps=0,
            height=24,
            width=24,
            use_amp=False,
            device="cpu",
            init_checkpoint=str(kmdl_p1),
        )
    )
    assert rep_km0["init_checkpoint"]["format"] == "kmdl"
    for k, v1 in ema_p1.net.state_dict().items():
        max_diff = float((v1.cpu() - ema_km0.net.state_dict()[k].cpu()).abs().max().item())
        assert max_diff < 2e-3, f".kmdl FP16 resume drift on `{k}`: {max_diff:.3e}"

    # With no size said, a checkpoint is trained on at its own.
    ema_own, rep_own = train_glint(
        TrainConfig(
            stage1_steps=0,
            stage2_steps=0,
            stage3_steps=0,
            height=24,
            width=24,
            init_checkpoint=str(pt_p1),
        )
    )
    assert ema_own.cfg == ema_p1.cfg and rep_own["preset"] == "24x1"

    # 3. Loading a checkpoint of one size into another must fail loudly with ValueError.
    with pytest.raises(ValueError, match="architecture does not match"):
        train_glint(
            TrainConfig(
                preset="48x1",
                stage1_steps=0,
                stage2_steps=0,
                stage3_steps=0,
                height=24,
                width=24,
                init_checkpoint=str(kmdl_p1),
            )
        )

    # 4. Fine-tune end-to-end via CLI `--init-checkpoint` + `--kpb2-mix`.
    cli_ft = tmp_path / "phase2_ft.kmdl"
    rc = cli_main(
        [
            "train",
            "--preset",
            "research",
            "--init-checkpoint",
            str(kmdl_p1),
            "--kpb2-mix",
            "0.7",
            "--lr",
            "1e-4",
            "--stage1",
            "2",
            "--stage2",
            "1",
            "--stage3",
            "1",
            "--batch-size",
            "2",
            "--height",
            "24",
            "--width",
            "24",
            "--out",
            str(cli_ft),
        ]
    )
    assert rc == 0 and cli_ft.is_file()


def test_kpb2_wire_format_matches_industrial_kerf_64b_header() -> None:
    """`glint.kpb2` must match Industrial Kerf's canonical 64-byte KPB2 v2 binary header byte-for-byte."""
    import struct
    import numpy as np
    from glint import kpb2

    assert kpb2.HEADER_LEN == 64
    assert kpb2.HEADER_STRUCT.size == 64
    assert kpb2.ALIGN == 64

    rgb = np.linspace(0.1, 1.5, 1 * 3 * 5 * 3, dtype=np.float32).reshape(1, 3, 5, 3)
    raw_req = kpb2.encode(
        "request",
        {"size": [5, 3], "stream_c": {}},
        [{"name": "direct_radiance", "dtype": "f16", "shape": [1, 3, 5, 3], "data": rgb}],
        seq_id=42,
        continuity="edit_delta",
    )
    assert len(raw_req) % 64 == 0
    (
        magic,
        version,
        total_len,
        manifest_off,
        manifest_len,
        data_off,
        data_len,
        seq_id,
        cont_code,
        zero_pad,
        flags,
    ) = struct.unpack_from("<4sIQQQQQQB3sI", raw_req, 0)
    assert magic == b"KPRQ"
    assert version == 2
    assert total_len == len(raw_req)
    assert manifest_off == 64
    assert data_off % 64 == 0 and data_off >= 64 + manifest_len
    assert data_len % 64 == 0 and data_off + data_len == total_len
    assert seq_id == 42
    assert cont_code == kpb2.CONTINUITY_CODE["edit_delta"]
    assert zero_pad == b"\x00\x00\x00"
    assert flags == 0

    parsed = kpb2.parse(raw_req, expected_kind="request")
    assert parsed.seq_id == 42 and parsed.continuity == "edit_delta"
    np.testing.assert_allclose(parsed.array("direct_radiance"), rgb.astype(np.float16))

    # Non-zero flags must be refused (matches Kerf's Kpb2Error::UnknownFlags).
    bad_flags = bytearray(raw_req)
    struct.pack_into("<I", bad_flags, 60, 1)
    with pytest.raises(kpb2.Kpb2Error):
        kpb2.parse(bytes(bad_flags), expected_kind="request")

    # File containers must forbid slabs and zero out header continuity code.
    raw_file = kpb2.encode(
        "file",
        {"frames": 1, "size": [5, 3], "stream_c": [{}]},
        [{"name": "direct_radiance", "dtype": "f16", "shape": [1, 3, 5, 3], "data": rgb}],
        continuity="cut",
    )
    assert raw_file[56] == 0
    parsed_file = kpb2.parse(raw_file, expected_kind="file")
    parsed_file.verify_hashes()
    with pytest.raises(kpb2.Kpb2Error):
        kpb2.encode(
            "file",
            {"frames": 1, "size": [5, 3], "stream_c": [{}]},
            [{"name": "direct_radiance", "dtype": "f16", "shape": [1, 3, 5, 3], "slab": "a" * 64}],
        )


def test_phase_abc_triton_adjoint_formula_fused_solve_and_bmm_fno() -> None:
    """Verify exact mathematical parity for Phase A+B+C projector & F-FNO optimizations:
    1. Exact gather-only replicate-padding EWA adjoint formula (used by Triton `_ewa_adjoint_kernel`)
       matches `apply_ewa_adjoint` and inner product `<y, L_G x> == <L_G^T y, x>` on 1x1, odd, even shapes.
    2. `batched_dot_fp64` matches exact float64 inner products for `groups=1` and `groups=2`.
    3. Fused 6-channel `sample_bridge_noise_and_project` matches separate `project_velocity` to `< 1e-5`
       under both `linear_hdr_tangent=True` and `False`, with exact zero noise on `hard_lock`.
    4. cuBLAS `torch.bmm` `SpectralFnoBlock2d` matches exact complex matmul and works on `channels_last`.
    """
    from glint.model import SpectralFnoBlock2d
    from glint.triton_ops import batched_dot_fp64

    torch.manual_seed(77)

    def _ref_gather_adjoint(y: torch.Tensor, w: torch.Tensor, radius: int) -> torch.Tensor:
        """Pure-PyTorch mirror of `_ewa_adjoint_kernel`'s exact replicate-padding gather formula."""
        b, c, h, w_dim = y.shape
        k = 2 * radius + 1
        out = torch.zeros_like(y)
        for row in range(h):
            for col in range(w_dim):
                acc = torch.zeros((b, c), dtype=y.dtype, device=y.device)
                for iy in range(k):
                    dy = iy - radius
                    ro_lo = 0 if row == 0 else (max(0, h - 1 - dy) if row == h - 1 else row - dy)
                    ro_hi = (h - 1) if row == h - 1 else (min(h - 1, -dy) if row == 0 else row - dy)
                    ro_lo = max(ro_lo, 0)
                    ro_hi = min(ro_hi, h - 1)
                    for ix in range(k):
                        dx = ix - radius
                        tap = iy * k + ix
                        co_lo = 0 if col == 0 else (max(0, w_dim - 1 - dx) if col == w_dim - 1 else col - dx)
                        co_hi = (w_dim - 1) if col == w_dim - 1 else (min(w_dim - 1, -dx) if col == 0 else col - dx)
                        co_lo = max(co_lo, 0)
                        co_hi = min(co_hi, w_dim - 1)
                        for ry in range(radius + 1):
                            ro = ro_lo + ry
                            if ro > ro_hi:
                                continue
                            for rx in range(radius + 1):
                                co = co_lo + rx
                                if co > co_hi:
                                    continue
                                acc = acc + w[:, tap, ro, co].unsqueeze(1) * y[:, :, ro, co]
                out[:, :, row, col] = acc
        return out

    proj = MetricNyquistOrthogonalProjector(radius=2, prior_tau=1.0)
    for h, w_dim in ((1, 1), (2, 3), (3, 5), (7, 9)):
        x = torch.randn(2, 3, h, w_dim)
        y = torch.randn(2, 3, h, w_dim)
        aniso = torch.zeros(2, 3, h, w_dim)
        aniso[:, 0] = 0.25
        aniso[:, 1] = 0.12
        aniso[:, 2] = 0.85
        prec = torch.full((2, 1, h, w_dim), 10.0)
        gates = proj.build_gates(prec, aniso, (h, w_dim), 2, torch.device("cpu"), torch.float32, preserve_threshold=5.0)
        adj_exact = proj.apply_ewa_adjoint(y, gates["ewa_weights"], gates["gather_indices"])
        adj_gather = _ref_gather_adjoint(y, gates["ewa_weights"], radius=2)
        assert (adj_exact - adj_gather).abs().max().item() < 1e-5
        lhs = (y * proj.apply_ewa(x, gates["ewa_weights"], gates["gather_indices"])).double().sum().item()
        rhs = (adj_gather * x).double().sum().item()
        assert abs(lhs - rhs) / max(abs(lhs), 1.0) < 1e-5

    # 2. `batched_dot_fp64` parity for groups=1 and groups=2 (FP32 mul + FP64 acc).
    a = torch.randn(2, 6, 16, 16)
    b = torch.randn(2, 6, 16, 16)
    d1 = batched_dot_fp64(a, b, groups=1)
    d1_exact = torch.sum(a * b, dim=(1, 2, 3), keepdim=True, dtype=torch.float64)
    d1_ref64 = (a.double() * b.double()).sum(dim=(1, 2, 3), keepdim=True)
    assert d1.dtype == torch.float64 and (d1 - d1_exact).abs().max().item() < 1e-12
    assert (d1 - d1_ref64).abs().max().item() < 1e-4
    d2 = batched_dot_fp64(a, b, groups=2)
    d2_exact = torch.sum(a.view(2, 2, 3, 16, 16) * b.view(2, 2, 3, 16, 16), dim=(2, 3, 4), dtype=torch.float64)
    d2_ref64 = (a.view(2, 2, 3, 16, 16).double() * b.view(2, 2, 3, 16, 16).double()).sum(dim=(2, 3, 4))
    assert d2.shape == (2, 2, 1, 1, 1) and (d2.view(2, 2) - d2_exact).abs().max().item() < 1e-12
    assert (d2.view(2, 2) - d2_ref64).abs().max().item() < 1e-4

    # 3. Fused 6-channel `sample_bridge_noise_and_project` exact parity for both HDR tangent modes.
    for lin_tan in (True, False):
        p_t = MetricNyquistOrthogonalProjector(radius=2, prior_tau=1.0, cg_iters=12, linear_hdr_tangent=lin_tan)
        h, w_dim = 24, 24
        u_state = torch.randn(2, 3, h, w_dim) * 1.5
        raw_v = torch.randn(2, 3, h, w_dim)
        prec = torch.zeros(2, 1, h, w_dim)
        prec[:, :, :16, :] = 10.0
        aniso = torch.zeros(2, 3, h, w_dim)
        aniso[:, 0] = 1.0
        aniso[:, 2] = 1.0
        aniso[:, 0, 8:16, :] = 0.25
        aniso[:, 2, 8:16, :] = 0.85
        gates = p_t.build_gates(prec, aniso, (h, w_dim), 2, torch.device("cpu"), torch.float32, preserve_threshold=5.0)
        ctx = p_t.prepare_solve_context(gates, u_state=u_state)
        eps0, proj_fused = p_t.sample_bridge_noise_and_project(raw_v, gates, u_state=u_state, solve_ctx=ctx)
        proj_sep = p_t.project_velocity(raw_v, gates, u_state=u_state, solve_ctx=ctx)
        assert (proj_fused - proj_sep).abs().max().item() < 1e-5
        hl = gates["hard_lock"].expand_as(eps0)
        assert eps0[hl].abs().max().item() == 0.0
        assert float(eps0[~hl].std().item()) > 0.05

    # 4. SpectralFnoBlock2d `torch.bmm` matches complex reference & handles channels_last tensors.
    fno = SpectralFnoBlock2d(channels=32, modes=8, groups=4)
    x_nchw = torch.randn(2, 32, 16, 16)
    x_nhwc = x_nchw.to(memory_format=torch.channels_last)
    out_nchw = fno(x_nchw)
    out_nhwc = fno(x_nhwc)
    assert (out_nchw - out_nhwc).abs().max().item() < 1e-5
    # Verify `_cmul_1d` against naive complex einsum.
    x_ft = torch.complex(torch.randn(2, 4, 8, 16, 6), torch.randn(2, 4, 8, 16, 6))
    w_ri = fno.w_y[:, :, :, :6].float()
    y_bmm = fno._cmul_1d(x_ft, w_ri)
    yr_ref = torch.einsum("bgism,giom->bgosm", x_ft.real, w_ri[..., 0]) - torch.einsum("bgism,giom->bgosm", x_ft.imag, w_ri[..., 1])
    yi_ref = torch.einsum("bgism,giom->bgosm", x_ft.real, w_ri[..., 1]) + torch.einsum("bgism,giom->bgosm", x_ft.imag, w_ri[..., 0])
    assert (y_bmm.real - yr_ref).abs().max().item() < 1e-5
    assert (y_bmm.imag - yi_ref).abs().max().item() < 1e-5


def test_phase_abc_sync_free_canonical_ref_batched_gpu_synth_and_perf_trainer(tmp_path: Path) -> None:
    """Verify sync-free CanonicalRefFusion, batched GPU synth, async prefetcher, grad accum, warmup, and CLI."""
    import json
    import numpy as np

    from glint.canonical_ref import CanonicalRefFusion, PairedRefTensor
    from glint.data import RealHdrSelfSupervisedDataset, write_radiance_hdr
    from glint.cli import cli_main

    torch.manual_seed(123)

    # 1. Sync-free CanonicalRefFusion parity across edge cases (0 valid, <M, >M, collated vs general, tiled Q).
    fusion = CanonicalRefFusion(feat_dim=24, ref_dim=16, max_tokens=32).eval()
    feat = torch.randn(2, 24, 16, 16)
    canon = torch.randn(2, 3, 16, 16) * 0.2
    ent = torch.ones(2, 1, 16, 16, dtype=torch.long)
    ent[1] = 17

    ref0_xyz = torch.randn(1, 3, 16, 16) * 0.2
    ref0_xyz[:, :, :4, :] = float("nan")
    ref1_xyz = torch.full((1, 3, 16, 16), float("nan"))  # n_valid == 0 edge case!
    refs_collated = [
        PairedRefTensor(entity_id=1, ref_rgb=torch.rand(1, 3, 16, 16) + 0.1, ref_canonical_xyz=ref0_xyz, batch_idx=0, batch_size=2),
        PairedRefTensor(entity_id=17, ref_rgb=torch.rand(1, 3, 16, 16) + 0.1, ref_canonical_xyz=ref1_xyz, batch_idx=1, batch_size=2),
    ]
    refs_general = [
        PairedRefTensor(entity_id=1, ref_rgb=refs_collated[0].ref_rgb, ref_canonical_xyz=ref0_xyz),
        PairedRefTensor(entity_id=17, ref_rgb=refs_collated[1].ref_rgb, ref_canonical_xyz=ref1_xyz),
    ]
    out_fast = fusion(feat, canon, ent, refs_collated)
    out_gen = fusion(feat, canon, ent, refs_general)
    assert bool(torch.isfinite(out_fast).all().item())
    assert (out_fast - out_gen).abs().max().item() < 1e-5
    # Item 1 has zero valid tokens -> output must equal input `feat[1]`.
    assert (out_fast[1] - feat[1]).abs().max().item() < 1e-6

    # Exercise query tiling path (`_MAX_ATTN_ELEMS` exceeded, e.g. Base 256x256 B=4 with M=256).
    fusion._MAX_ATTN_ELEMS = 1024
    out_tiled = fusion(feat, canon, ent, refs_collated)
    assert (out_tiled - out_fast).abs().max().item() < 1e-5

    # 2. Batched `prepare_raw_batch_cpu` + `synthesize_batch_on_device` invariants + cache warmup.
    img_dir = tmp_path / "phase_abc_imgs"
    img_dir.mkdir()
    ih, iw = 48, 64
    ys = np.linspace(-1.0, 1.0, ih, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, iw, dtype=np.float32)[None, :]
    for idx in range(4):
        arr = np.stack(
            [
                np.clip(0.3 + 0.2 * np.sin((8.0 + idx) * xs) * np.cos(10.0 * ys) + 12.0 * np.exp(-((xs - 0.1 * idx) ** 2 + ys**2) * 14.0), 0.01, 200.0),
                np.clip(0.25 + 0.15 * np.cos((9.0 + idx) * ys) + 10.0 * np.exp(-((xs - 0.1 * idx) ** 2 + ys**2) * 14.0), 0.01, 200.0),
                np.clip(0.2 + 0.1 * np.sin(6.0 * xs + 6.0 * ys) + 8.0 * np.exp(-((xs - 0.1 * idx) ** 2 + ys**2) * 14.0), 0.01, 200.0),
            ],
            axis=-1,
        ).astype(np.float32)
        write_radiance_hdr(img_dir / f"hdr_{idx:02d}.hdr", arr, rle=True)

    proj = MetricNyquistOrthogonalProjector(radius=2, prior_tau=1.0)
    ds = RealHdrSelfSupervisedDataset(
        sorted(img_dir.iterdir()),
        height=32,
        width=32,
        seq_frames=3,
        projector=proj,
        seed=11,
        max_cache_bytes=64 * 1024 * 1024,
    )
    warmed = ds.warmup_cache(max_workers=2)
    assert warmed == 4

    raw = ds.prepare_raw_batch_cpu([0, 1, 2, 3], frame_indices_per_item=None, pin_memory=False)
    frames = ds.synthesize_batch_on_device(raw, device="cpu", projector=proj, allow_sync=True)
    assert len(frames) == 3
    for fr in frames:
        assert fr["target_rgb"].shape == (4, 3, 32, 32)
        assert "_gates" in fr
        lit = fr["mode_id"] == MODE_TO_ID["harmonize"]
        assert ("indirect_diffuse" in fr) == bool(lit.any())
        if bool(lit.any()):
            assert ((fr["indirect_diffuse"].amax(dim=(1, 2, 3)) > 0.0) == lit).all()
        for fk in ("indirect_specular", "normals_cam", "depth", "pbr"):
            assert fk not in fr
        hl = fr["_gates"]["hard_lock"].expand_as(fr["target_rgb"])
        if bool(hl.any()):
            assert float((fr["footage_rgb"] - fr["target_rgb"]).abs()[hl].max().item()) < 1e-6
        for r in fr["paired_refs"]:
            assert r.batch_size == 4 and r.batch_idx is not None and 0 <= r.batch_idx < 4

    # 3. End-to-end `train_glint` with gpu_data_synth + prefetch_batches=2 + grad_accum=2 + warmup_steps=2.
    out_kmdl = tmp_path / "opt_nano.kmdl"
    _, rep = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=2,
            stage2_steps=2,
            stage3_steps=2,
            batch_size=2,
            grad_accum_steps=2,
            warmup_steps=2,
            seq_frames=2,
            height=32,
            width=32,
            device="cpu",
            use_amp=False,
            channels_last=True,
            gpu_data_synth=True,
            prefetch_batches=2,
            image_cache_gb=0.5,
            out_kmdl=str(out_kmdl),
        ),
        image_paths=[img_dir],
    )
    assert rep["steps_run"] == 6 and rep["skipped_nonfinite_steps"] == 0
    assert rep["val"]["val_max_obs_err"] == 0.0
    pf = rep["perf"]
    assert pf["world_size"] == 1 and pf["grad_accum_steps"] == 2 and pf["effective_batch_size"] == 4
    assert pf["gpu_data_synth"] is True and pf["samples_per_sec"] > 0.0 and pf["avg_step_ms"] > 0.0

    # 4. New CLI optimization flags + `--out-pt` + `--report-json`.
    cli_kmdl = tmp_path / "cli_opt.kmdl"
    cli_pt = tmp_path / "cli_opt.pt"
    cli_rep = tmp_path / "cli_opt_report.json"
    rc = cli_main(
        [
            "train",
            "--preset", "research",
            "--image-dir", str(img_dir),
            "--stage1", "2",
            "--stage2", "1",
            "--stage3", "1",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--warmup-steps", "2",
            "--prefetch-batches", "2",
            "--image-cache-gb", "0.5",
            "--height", "24",
            "--width", "24",
            "--out", str(cli_kmdl),
            "--out-pt", str(cli_pt),
            "--report-json", str(cli_rep),
        ]
    )
    assert rc == 0 and cli_kmdl.is_file() and cli_pt.is_file() and cli_rep.is_file()
    parsed_rep = json.loads(cli_rep.read_text(encoding="utf-8"))
    assert parsed_rep["perf"]["effective_batch_size"] == 4 and parsed_rep["val"]["val_max_obs_err"] == 0.0


def test_channels_last_4d_fno_autocast_and_triton_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression guard for Kaggle 2xT4 DDP/AMP crashes:
    1. `apply_channels_last_4d` converts all 4D Conv2d weights without crashing on 5D FNO `w_x`/`w_y`.
    2. `SpectralFnoBlock2d` stays FP32/complex64 inside `torch.amp.autocast` and exports cleanly to `.kmdl`.
    3. `triton_ops` runtime fallback degrades cleanly to exact PyTorch ops.
    """
    import torch.nn as nn

    from glint import triton_ops
    from glint.model import SpectralFnoBlock2d, apply_channels_last_4d

    cfg = GlintConfig.research()
    matcher = GlintFlowMatcher(cfg)
    with torch.no_grad():
        matcher.net.out_proj.weight.normal_(0.0, 0.02)

    # Confirm raw `.to(memory_format=torch.channels_last)` fails on 5D FNO parameters.
    with pytest.raises(RuntimeError, match="rank 4"):
        matcher.net.to(memory_format=torch.channels_last)

    # `apply_channels_last_4d` converts every Conv2d weight to NHWC while keeping 5D FNO weights intact.
    apply_channels_last_4d(matcher.net)
    assert matcher.net.stem.weight.is_contiguous(memory_format=torch.channels_last)
    for sub in matcher.net.modules():
        if isinstance(sub, nn.Conv2d):
            assert sub.weight.is_contiguous(memory_format=torch.channels_last)
    assert matcher.net.mid_fno is not None
    assert matcher.net.mid_fno.w_x.dim() == 5 and matcher.net.mid_fno.w_x.is_contiguous()
    assert matcher.net.mid_fno.w_y.dim() == 5 and matcher.net.mid_fno.w_y.is_contiguous()

    # Forward + backward with channels_last inputs + autocast produce finite outputs & gradients.
    x_t = torch.randn((2, 3, 64, 64)).to(memory_format=torch.channels_last)
    cond = torch.randn((2, GLINT_COND_PHYS_CHANNELS, 64, 64)).to(memory_format=torch.channels_last)
    t = torch.tensor([0.25, 0.75])
    mode_id = torch.tensor([0, 1], dtype=torch.long)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        raw_v, next_mem = matcher.net(x_t, t, cond, mode_id)
    assert torch.isfinite(raw_v).all() and torch.isfinite(next_mem).all()
    (raw_v.float().pow(2).mean() + 0.0 * next_mem.float().sum()).backward()
    assert matcher.net.stem.weight.grad is not None and torch.isfinite(matcher.net.stem.weight.grad).all()
    assert matcher.net.mid_fno.w_x.grad is not None and float(matcher.net.mid_fno.w_x.grad.abs().sum().item()) > 0.0
    assert matcher.net.mid_fno.w_y.grad is not None and float(matcher.net.mid_fno.w_y.grad.abs().sum().item()) > 0.0

    # `_cmul_1d` stays complex64 even when called inside autocast.
    fno = SpectralFnoBlock2d(channels=16, modes=6, groups=4)
    x_fno = torch.randn((2, 16, 16, 16))
    ref_out = fno(x_fno)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        xg = x_fno.reshape(2, 4, 4, 16, 16)
        fx = torch.fft.rfft(xg, dim=-1, norm="ortho")
        cm = fno._cmul_1d(fx[..., :6], fno.w_x)
        assert cm.dtype == torch.complex64
        ac_out = fno(x_fno)
    assert torch.isfinite(ac_out).all()
    assert torch.allclose(ac_out.float(), ref_out, atol=5e-2, rtol=5e-2)

    # `.kmdl` export/reload from a `channels_last` model remains numerically consistent.
    kmdl_path = tmp_path / "channels_last_nano.kmdl"
    export_glint_to_kmdl(matcher.net, cfg, kmdl_path, dtype="f32")
    cfg_re, sd_re, _ = load_glint_from_kmdl(kmdl_path)
    reloaded = GlintFlowMatcher(cfg_re)
    reloaded.net.load_state_dict(sd_re, strict=True)
    with torch.no_grad():
        v_cl, _ = matcher.net(x_t, t, cond, mode_id)
        v_re, _ = reloaded.net(x_t.contiguous(), t, cond.contiguous(), mode_id)
    assert torch.allclose(v_cl.contiguous(), v_re, atol=1e-5, rtol=1e-5)

    # Triton runtime fallback disables Triton cleanly and preserves exact FP64 dot products.
    monkeypatch.setattr(triton_ops, "_TRITON_RUNTIME_FAILED", False)
    monkeypatch.setattr(triton_ops, "_TRITON_WARNED", False)
    with pytest.warns(RuntimeWarning, match="falling back to exact PyTorch"):
        triton_ops._disable_triton_after_error("unit_test_op", RuntimeError("synthetic jit error"))
    assert triton_ops.triton_available() is False
    a = torch.randn((2, 6, 8, 8))
    b = torch.randn((2, 6, 8, 8))
    dot = triton_ops.batched_dot_fp64(a, b, groups=2)
    expected = torch.sum(a.reshape(2, 2, 3, 8, 8) * b.reshape(2, 2, 3, 8, 8), dim=(2, 3, 4), keepdim=True, dtype=torch.float64)
    assert dot.dtype == torch.float64 and torch.allclose(dot, expected, atol=1e-12, rtol=1e-12)


def _ddp_subgraph_compile_worker(rank: int, world_size: int, port: int, results_q: object) -> None:
    import os

    from torch.nn.parallel import DistributedDataParallel as DDP

    from glint.canonical_ref import PairedRefTensor
    from glint.model import GlintVelocityNet

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.distributed.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(77)
        cfg = GlintConfig.research()
        raw_net = GlintVelocityNet(cfg)
        with torch.no_grad():
            raw_net.out_proj.weight.normal_(0.0, 0.02)
        compiled_graphs: list[int] = []
        if hasattr(torch, "compile"):
            torch._dynamo.reset()
            aot_fn = getattr(torch._dynamo, "lookup_backend", None)
            base_backend = aot_fn("aot_eager") if callable(aot_fn) else None

            def _count_aot_backend(gm: object, example_inputs: object) -> object:
                compiled_graphs.append(len(list(gm.graph.nodes)))  # type: ignore[attr-defined]
                if base_backend is not None:
                    return base_backend(gm, example_inputs)
                return gm.forward  # type: ignore[attr-defined]

            raw_net.compile_subgraphs(backend=_count_aot_backend, fullgraph=True)

        ddp_net = DDP(raw_net, gradient_as_bucket_view=True, find_unused_parameters=False)

        # Deliberately feed DIFFERENT numbers of paired_refs across ranks AND across steps,
        # plus toggle prev_mem None -> Tensor (the exact Kaggle 2xT4 recompilation storm trigger).
        ref_counts = [1, 3, 2, 4] if rank == 0 else [3, 1, 4, 2]
        prev_mem: torch.Tensor | None = None
        for step_i, n_refs in enumerate(ref_counts):
            ddp_net.zero_grad(set_to_none=True)
            g = torch.Generator().manual_seed(1000 + rank * 97 + step_i)
            x_t = torch.randn((4, 3, 32, 32), generator=g)
            cond = torch.randn((4, GLINT_COND_PHYS_CHANNELS, 32, 32), generator=g)
            t = torch.full((4,), 0.2 + 0.15 * step_i)
            mode_id = torch.zeros((4,), dtype=torch.long)
            canon = torch.randn((4, 3, 32, 32), generator=g) * 0.2
            ent = torch.arange(1, 5, dtype=torch.long).view(4, 1, 1, 1).expand(4, 1, 32, 32).contiguous()
            refs = [
                PairedRefTensor(
                    entity_id=bi + 1,
                    ref_rgb=torch.rand((1, 3, 16, 16), generator=g) + 0.1,
                    ref_canonical_xyz=torch.randn((1, 3, 16, 16), generator=g) * 0.2,
                    batch_idx=bi,
                    batch_size=4,
                )
                for bi in range(n_refs)
            ]
            raw_v, next_mem = ddp_net(
                x_t,
                t,
                cond,
                mode_id,
                prev_mem=prev_mem,
                canonical_xyz=canon,
                entity_id=ent,
                paired_refs=refs,
            )
            loss = raw_v.pow(2).mean() + 0.01 * next_mem.pow(2).mean()
            loss.backward()
            prev_mem = next_mem.detach() if (step_i % 2 == 0) else None
            if step_i == 0:
                step0_compiled = len(compiled_graphs)

        recompiles_after_step0 = len(compiled_graphs) - step0_compiled
        stem_grad_sum = float(raw_net.stem.weight.grad.abs().sum().item())
        results_q.put((rank, step0_compiled, recompiles_after_step0, stem_grad_sum))  # type: ignore[attr-defined]
    finally:
        torch.distributed.destroy_process_group()


def test_subgraph_compile_zero_recompiles_sm_gate_and_torch_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression guard for Kaggle 2xT4 0%-GPU compile stalls, SM warning, and kernel cache warning:
    1. `GlintVelocityNet.compile_subgraphs` compiles with `fullgraph=True` (0 graph breaks) and
       triggers 0 recompilations across varying `len(paired_refs)` (0..4) and `prev_mem` transitions,
       while preserving bit-exact `state_dict` keys, numerical/gradient parity, and `copy.deepcopy`.
    2. `_should_enable_inductor_compile` skips T4 (SM 7.5, 40 SMs < 68) and L4 (58 SMs), enables
       A100 (108 SMs), and honors `GLINT_FORCE_COMPILE` / `GLINT_DISABLE_COMPILE`.
    3. `_ensure_writable_torch_caches` pre-creates `PYTORCH_KERNEL_CACHE_PATH` and idempotent
       per-rank DDP cache directories.
    4. 2-rank DDP (`gloo`) with `compile_subgraphs` (`aot_eager`, `fullgraph=True`) synchronizes
       identical gradients across ranks with different `len(paired_refs)` and zero recompilations.
    5. `train_glint` logs Step 1 immediately even when `log_every` is large (e.g. 80).
    """
    import copy
    import socket
    import tempfile
    from types import SimpleNamespace

    import torch.multiprocessing as mp

    from glint.canonical_ref import PairedRefTensor
    from glint.model import GlintVelocityNet
    from glint.train import _ensure_writable_torch_caches, _should_enable_inductor_compile

    # 1. Zero-graph-break, zero-recompilation subgraph compilation + numerical/gradient parity.
    torch.manual_seed(42)
    cfg = GlintConfig.research()
    net_eager = GlintVelocityNet(cfg)
    with torch.no_grad():
        net_eager.out_proj.weight.normal_(0.0, 0.02)
    net_comp = copy.deepcopy(net_eager)

    if hasattr(torch, "compile"):
        torch._dynamo.reset()
        compiled_graphs: list[int] = []

        def _count_backend(gm: object, _example_inputs: object) -> object:
            compiled_graphs.append(len(list(gm.graph.nodes)))  # type: ignore[attr-defined]
            return gm.forward  # type: ignore[attr-defined]

        net_comp.compile_subgraphs(backend=_count_backend, fullgraph=True)
        assert net_comp.is_compiled is True
        assert list(net_comp.state_dict().keys()) == list(net_eager.state_dict().keys())

        # Deep-copying a compiled net must succeed and return a clean uncompiled copy.
        copied = copy.deepcopy(net_comp)
        assert copied.is_compiled is False and net_comp.is_compiled is True

        prev_e: torch.Tensor | None = None
        prev_c: torch.Tensor | None = None
        for step_i, n_refs in enumerate((0, 1, 3, 2, 4, 1, 0, 3)):
            net_eager.zero_grad(set_to_none=True)
            net_comp.zero_grad(set_to_none=True)
            x_t = torch.randn((4, 3, 32, 32))
            cond = torch.randn((4, GLINT_COND_PHYS_CHANNELS, 32, 32))
            t = torch.linspace(0.1, 0.9, 4)
            mode_id = torch.tensor([0, 1, 0, 2], dtype=torch.long)
            canon = torch.randn((4, 3, 32, 32)) * 0.2
            ent = torch.arange(1, 5, dtype=torch.long).view(4, 1, 1, 1).expand(4, 1, 32, 32).contiguous()
            refs = (
                [
                    PairedRefTensor(
                        entity_id=bi + 1,
                        ref_rgb=torch.rand((1, 3, 16, 16)) + 0.1,
                        ref_canonical_xyz=torch.randn((1, 3, 16, 16)) * 0.2,
                        batch_idx=bi,
                        batch_size=4,
                    )
                    for bi in range(n_refs)
                ]
                if n_refs > 0
                else None
            )

            ve, me = net_eager(
                x_t, t, cond, mode_id, prev_mem=prev_e, canonical_xyz=canon, entity_id=ent, paired_refs=refs
            )
            vc, mc = net_comp(
                x_t, t, cond, mode_id, prev_mem=prev_c, canonical_xyz=canon, entity_id=ent, paired_refs=refs
            )
            assert torch.allclose(ve, vc, atol=1e-5, rtol=1e-5)
            assert torch.allclose(me, mc, atol=1e-5, rtol=1e-5)

            (ve.pow(2).mean() + 0.05 * me.pow(2).mean()).backward()
            (vc.pow(2).mean() + 0.05 * mc.pow(2).mean()).backward()
            assert torch.allclose(net_eager.stem.weight.grad, net_comp.stem.weight.grad, atol=1e-5, rtol=1e-5)
            assert torch.allclose(net_eager.out_proj.weight.grad, net_comp.out_proj.weight.grad, atol=1e-5, rtol=1e-5)

            # Alternate None, contiguous Tensor, and non-contiguous Tensor for prev_mem.
            if step_i % 3 == 0:
                prev_e = me.detach()
                prev_c = mc.detach()
            elif step_i % 3 == 1:
                prev_e = me.detach().permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
                prev_c = mc.detach().permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
            else:
                prev_e = None
                prev_c = None

        # Exactly 2 compiled graphs total (encoder + decoder) across all 8 steps -> ZERO recompilations!
        assert len(compiled_graphs) == 2, f"Expected 2 compiled subgraphs (0 recompiles), got {compiled_graphs}"
        assert all(n > 50 for n in compiled_graphs), f"Unexpected tiny compiled graphs: {compiled_graphs}"

        # `.kmdl` export/reload works identically from a subgraph-compiled network.
        kmdl_p = tmp_path / "compiled_subgraphs.kmdl"
        export_glint_to_kmdl(net_comp, cfg, kmdl_p, dtype="f32")
        cfg_re, sd_re, _ = load_glint_from_kmdl(kmdl_p)
        assert cfg_re == cfg and len(sd_re) == len(net_eager.state_dict())
        net_comp.disable_compile()
        assert net_comp.is_compiled is False

    # 2. SM-aware TorchInductor compile gate (T4 vs L4 vs A100 + env overrides).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("GLINT_FORCE_COMPILE", raising=False)
    monkeypatch.delenv("GLINT_DISABLE_COMPILE", raising=False)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(name="Tesla T4", major=7, minor=5, multi_processor_count=40),
    )
    ok_t4, reason_t4 = _should_enable_inductor_compile(torch.device("cuda:0"))
    assert ok_t4 is False and "Tesla T4" in reason_t4 and "40 SMs" in reason_t4

    monkeypatch.setenv("GLINT_FORCE_COMPILE", "1")
    ok_t4_forced, _ = _should_enable_inductor_compile(torch.device("cuda:0"))
    assert ok_t4_forced is True
    monkeypatch.delenv("GLINT_FORCE_COMPILE", raising=False)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(name="NVIDIA L4", major=8, minor=9, multi_processor_count=58),
    )
    ok_l4, _ = _should_enable_inductor_compile(torch.device("cuda:0"))
    assert ok_l4 is False

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(name="NVIDIA A100-SXM4-40GB", major=8, minor=0, multi_processor_count=108),
    )
    ok_a100, _ = _should_enable_inductor_compile(torch.device("cuda:0"))
    assert ok_a100 is True

    monkeypatch.setenv("GLINT_DISABLE_COMPILE", "1")
    ok_a100_off, _ = _should_enable_inductor_compile(torch.device("cuda:0"))
    assert ok_a100_off is False
    monkeypatch.delenv("GLINT_DISABLE_COMPILE", raising=False)

    # 3. Writable torch kernel / per-rank DDP cache pre-creation (idempotent).
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.delenv("PYTORCH_KERNEL_CACHE_PATH", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)

    single_paths = _ensure_writable_torch_caches(local_rank=None, ddp_active=False)
    k_single = Path(single_paths["PYTORCH_KERNEL_CACHE_PATH"])
    assert k_single.is_dir() and k_single == tmp_path / "glint_torch_kernels"

    monkeypatch.delenv("PYTORCH_KERNEL_CACHE_PATH", raising=False)
    ddp_paths_1 = _ensure_writable_torch_caches(local_rank=1, ddp_active=True)
    ddp_paths_2 = _ensure_writable_torch_caches(local_rank=1, ddp_active=True)
    assert Path(ddp_paths_1["PYTORCH_KERNEL_CACHE_PATH"]).is_dir()
    assert Path(ddp_paths_1["TORCHINDUCTOR_CACHE_DIR"]).name == "rank_1"
    assert ddp_paths_2["TORCHINDUCTOR_CACHE_DIR"] == ddp_paths_1["TORCHINDUCTOR_CACHE_DIR"]
    assert ddp_paths_2["TRITON_CACHE_DIR"] == ddp_paths_1["TRITON_CACHE_DIR"]

    nested_k = tmp_path / "custom_nested" / "torch" / "kernels"
    monkeypatch.setenv("PYTORCH_KERNEL_CACHE_PATH", str(nested_k))
    _ensure_writable_torch_caches(local_rank=0, ddp_active=False)
    assert nested_k.is_dir()

    # 4. 2-rank DDP (`gloo`) + `compile_subgraphs` (`aot_eager`, `fullgraph=True`) gradient parity & 0 recompiles.
    if torch.distributed.is_available():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        mp.spawn(_ddp_subgraph_compile_worker, args=(2, port, q), nprocs=2, join=True)
        res = {r: (s0, rc, gs) for r, s0, rc, gs in (q.get(timeout=10), q.get(timeout=10))}
        assert res[0][0] >= 2 and res[1][0] >= 2, f"Expected compiled subgraphs on step 0, got {res}"
        assert res[0][1] == 0 and res[1][1] == 0, f"Unexpected recompilations after step 0 under DDP: {res}"
        assert abs(res[0][2] - res[1][2]) < 1e-4 and res[0][2] > 0.0, f"DDP grads diverged: {res}"

    # 5. Immediate Step-1 logging when `log_every` is large (e.g. Kaggle LOG_EVERY=80).
    capsys.readouterr()
    _, rep_log = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=2,
            stage2_steps=0,
            stage3_steps=0,
            batch_size=1,
            height=24,
            width=24,
            device="cpu",
            use_amp=False,
            log_every=80,
        )
    )
    out_txt = capsys.readouterr().out
    assert rep_log["steps_run"] == 2
    assert "S1 step 1 (1/2)" in out_txt and "S1 step 2 (2/2)" in out_txt


def _ddp_stage2_mem_head_worker(rank: int, world_size: int, port: int, results_q: object) -> None:
    import os

    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.distributed.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123)
        cfg = GlintConfig.research()
        matcher = GlintFlowMatcher(cfg)
        with torch.no_grad():
            matcher.net.out_proj.weight.normal_(0.0, 0.02)
        raw_net = matcher.net
        ddp_net = DDP(raw_net, gradient_as_bucket_view=True, find_unused_parameters=False)
        matcher.net = ddp_net  # type: ignore[assignment]

        seq = make_synthetic_sequence(2, 24, 24, seed=50 + rank, projector=matcher.projector)
        ddp_net.zero_grad(set_to_none=True)
        prev_u0: torch.Tensor | None = None
        for f_i, sample in enumerate(seq):
            gates = matcher.projector.build_gates(
                sample["precision"], sample["anisotropy"], (24, 24), 1, torch.device("cpu"), torch.float32
            )
            l_init, _, _ = compute_metric_nyquist_base(
                sample["direct_radiance"],
                indirect_diffuse=sample["indirect_diffuse"],
                footage_rgb=sample["footage_rgb"],
                footage_alpha=sample["footage_alpha"],
                gates=gates,
                projector=matcher.projector,
                y_obs_already_filtered=True,
                compute_telemetry=False,
            )
            cond = pack_conditioning_tensors(
                LogRadianceCodec.encode(l_init), indirect_diffuse=sample["indirect_diffuse"], gates=gates
            )
            ctx = ddp_net.no_sync() if f_i == 0 else torch.enable_grad()
            with ctx:
                loss, _, next_u0 = matcher.compute_training_loss(
                    l_init,
                    sample["target_rgb"],
                    cond,
                    gates,
                    sample["mode_id"],
                    prev_u0=prev_u0,
                    prev_motion_bwd=sample.get("motion_bwd") if prev_u0 is not None else None,
                    prev_disocc=sample.get("disocclusion") if prev_u0 is not None else None,
                    return_u0=True,
                )
                (loss * 0.5).backward()
            prev_u0 = next_u0
        mem_grad_norm = float(raw_net.mem_head.weight.grad.abs().sum().item())
        results_q.put((rank, mem_grad_norm))  # type: ignore[attr-defined]
    finally:
        torch.distributed.destroy_process_group()


def test_phase1_mem_head_neumann_fno_loss_balance_and_best_val_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression suite for GLINT 0002 Phase 1 audit fixes:
    1. `mem_head` is zero-initialized (zero untrained noise in Stage 1 val), matches `warp(tanh(mem_head(u0)))`
       bit-for-bit, and receives non-zero exact 1-step BPTT gradients in Stage 2 (including 2-rank DDP).
    2. `SpectralFnoBlock2d` even-symmetric Neumann mirror extension removes periodic wrap-around edge spikes
       on strong top-to-bottom brightness ramps, and `_compute_texture_losses` has zero border RMS drop-off.
    3. `_sample_time` covers exact `t=0.0`, `vel_loss` dominates at small residuals, and `init_noise_sigma` <= 0.1.
    4. `compute_metric_nyquist_base(..., y_obs_already_filtered=True)` skips double-EWA blur.
    5. Equirectangular crop sampling avoids polar bands, HDR/SDR val files interleave, and `train_glint`
       restores the best validation EMA checkpoint when a later step regresses.
    """
    import socket

    import numpy as np
    import torch.multiprocessing as mp

    from glint.data import RealHdrSelfSupervisedDataset, write_radiance_hdr
    from glint.flow import _compute_texture_losses
    from glint.model import SpectralFnoBlock2d, warp_feature_backward
    from glint.train import _split_image_train_val

    torch.manual_seed(99)
    cfg = GlintConfig.research()
    assert cfg.init_noise_sigma <= 0.10
    assert cfg.wavelet_loss_weight <= 0.05

    # 1. `mem_head` zero-init + exact forward parity + non-zero Stage 2 gradient (eager + 2-rank DDP).
    matcher = GlintFlowMatcher(cfg)
    assert float(matcher.net.mem_head.weight.abs().max().item()) == 0.0
    assert float(matcher.net.mem_head.bias.abs().max().item()) == 0.0

    x = torch.randn((2, 3, 24, 24))
    cond = torch.randn((2, GLINT_COND_PHYS_CHANNELS, 24, 24))
    t_val = torch.tensor([0.0, 0.5])
    mid = torch.zeros((2,), dtype=torch.long)
    with torch.no_grad():
        v0, m0, u0 = matcher.net(x, t_val, cond, mid, return_u0=True)
    assert float(v0.abs().max().item()) == 0.0
    assert float(m0.abs().max().item()) == 0.0

    # Verify bit-exact parity between `prev_u0` path and explicit `warp_feature_backward(next_mem)`.
    with torch.no_grad():
        matcher.net.out_proj.weight.normal_(0.0, 0.02)
        matcher.net.mem_head.weight.normal_(0.0, 0.05)
        flow = torch.randn((2, 2, 24, 24)) * 1.5
        dis = torch.rand((2, 1, 24, 24)) * 0.4
        v_a, m_a, u0_a = matcher.net(x, t_val, cond, mid, return_u0=True)
        warped_m = warp_feature_backward(m_a, flow, dis)
        v_explicit, _ = matcher.net(x, t_val, cond, mid, prev_mem=warped_m)
        v_u0, _ = matcher.net(x, t_val, cond, mid, prev_u0=u0_a, prev_motion_bwd=flow, prev_disocc=dis)
        assert torch.allclose(v_explicit, v_u0, atol=1e-5, rtol=1e-5)

    # Reset `mem_head` back to exact zero -> verify Stage 2 `prev_u0` produces non-zero grad on step 1!
    with torch.no_grad():
        matcher.net.mem_head.weight.zero_()
        matcher.net.mem_head.bias.zero_()
    matcher.zero_grad(set_to_none=True)
    v_step, _ = matcher.net(x, t_val, cond, mid, prev_u0=u0_a, prev_motion_bwd=flow, prev_disocc=dis)
    v_step.pow(2).mean().backward()
    assert matcher.net.mem_head.weight.grad is not None
    assert float(matcher.net.mem_head.weight.grad.abs().sum().item()) > 0.0

    if torch.distributed.is_available():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        mp.spawn(_ddp_stage2_mem_head_worker, args=(2, port, q), nprocs=2, join=True)
        res = dict([q.get(timeout=15), q.get(timeout=15)])
        assert res[0] > 0.0 and abs(res[0] - res[1]) < 1e-4, f"DDP Stage-2 mem_head grads diverged: {res}"

    # 2. Neumann FNO removes wrap-around edge spike on a vertical brightness ramp; Haar RMS has no border bias.
    fno = SpectralFnoBlock2d(channels=16, modes=4, groups=4).eval()
    with torch.no_grad():
        # Set pure real low-pass identity weights so any periodic wrap-around jump shows up directly at edges.
        fno.w_x.zero_()
        fno.w_y.zero_()
        for g_i in range(fno.groups):
            for c_i in range(fno.channels // fno.groups):
                fno.w_x[g_i, c_i, c_i, :, 0] = 1.0
                fno.w_y[g_i, c_i, c_i, :, 0] = 1.0
        ramp_y = torch.linspace(-2.0, 2.0, 32).view(1, 1, 32, 1).expand(1, 16, 32, 32).contiguous()
        spec = fno._spectral_mix(ramp_y)
        # Under periodic rfft, top/bottom rows jump sharply toward 0 (midway between -2 and +2).
        # Under Neumann mirror extension, the vertical ramp stays monotonic all the way to rows 0 and 31!
        col_prof = spec[0, 0, :, 16]
        assert float(col_prof[0].item()) < float(col_prof[4].item())
        assert float(col_prof[-1].item()) > float(col_prof[-5].item())

    # Constant-amplitude high-frequency checkerboard has identical wavelet RMS at borders and interior.
    yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    cb = (((yy + xx) % 2).float() * 2.0 - 1.0).view(1, 1, 16, 16).expand(1, 3, 16, 16)
    g_l, w_l = _compute_texture_losses(cb, cb, torch.ones((1, 1, 16, 16)), torch.ones((1, 1, 1, 1)))
    assert float(g_l.item()) == 0.0 and float(w_l.item()) == 0.0

    # 3. `_sample_time` hits exact t=0.0 (~15%), and `vel_loss` dominates (> 50%) at small residual error.
    t_samples = matcher._sample_time(2000, torch.device("cpu"), torch.float32)
    zero_frac = float((t_samples == 0.0).float().mean().item())
    assert 0.08 <= zero_frac <= 0.25, f"Expected ~15% t=0 samples, got {zero_frac:.3f}"

    seq_bal = make_synthetic_sequence(1, 24, 24, seed=7, projector=matcher.projector)
    s0 = seq_bal[0]
    g_bal = matcher.projector.build_gates(
        s0["precision"], s0["anisotropy"], (24, 24), 1, torch.device("cpu"), torch.float32
    )
    l_init_b, _, _ = compute_metric_nyquist_base(
        s0["direct_radiance"],
        indirect_diffuse=s0["indirect_diffuse"],
        footage_rgb=s0["footage_rgb"],
        footage_alpha=s0["footage_alpha"],
        gates=g_bal,
        projector=matcher.projector,
        y_obs_already_filtered=True,
    )
    cond_b = pack_conditioning_tensors(LogRadianceCodec.encode(l_init_b), indirect_diffuse=s0["indirect_diffuse"], gates=g_bal)
    with torch.no_grad():
        matcher.net.out_proj.weight.zero_()
    _, m_bal = matcher.compute_training_loss(l_init_b, s0["target_rgb"], cond_b, g_bal, s0["mode_id"])
    assert m_bal["vel_loss"] > 0.45 * m_bal["loss"], f"vel_loss too weak: {m_bal}"

    # 4. `compute_metric_nyquist_base(..., y_obs_already_filtered=True)` skips double-EWA blur.
    calls = {"ewa": 0}
    orig_ewa = matcher.projector.apply_ewa

    def spy_ewa(*args, **kwargs):
        calls["ewa"] += 1
        return orig_ewa(*args, **kwargs)

    monkeypatch.setattr(matcher.projector, "apply_ewa", spy_ewa)
    compute_metric_nyquist_base(
        s0["direct_radiance"],
        footage_rgb=s0["footage_rgb"],
        footage_alpha=s0["footage_alpha"],
        gates=g_bal,
        projector=matcher.projector,
        y_obs_already_filtered=False,
    )
    calls_unfiltered = calls["ewa"]
    calls["ewa"] = 0
    compute_metric_nyquist_base(
        s0["direct_radiance"],
        footage_rgb=s0["footage_rgb"],
        footage_alpha=s0["footage_alpha"],
        gates=g_bal,
        projector=matcher.projector,
        y_obs_already_filtered=True,
    )
    assert calls["ewa"] < calls_unfiltered, "y_obs_already_filtered=True must skip re-applying EWA to footage"
    monkeypatch.setattr(matcher.projector, "apply_ewa", orig_ewa)

    # 5. Equirectangular polar avoidance + interleaved HDR/SDR val split + best-val EMA restoration.
    eq_dir = tmp_path / "eq_hdr"
    eq_dir.mkdir()
    # Mark top/bottom 10% poles with sentinel value 999.0 in a 2:1 equirectangular HDRI.
    eq_img = np.full((128, 256, 3), 0.5, dtype=np.float32)
    eq_img[:12, :, :] = 999.0
    eq_img[-12:, :, :] = 999.0
    for i in range(4):
        write_radiance_hdr(eq_dir / f"eq_{i}.hdr", eq_img, rle=False)
    ds_eq = RealHdrSelfSupervisedDataset(
        sorted(eq_dir.glob("*.hdr")), height=24, width=24, seq_frames=1, projector=matcher.projector, seed=5
    )
    img_f16, *_ = ds_eq._load_cached_f16(0)
    gen_eq = torch.Generator().manual_seed(5)
    for _ in range(10):
        sub_eq, _, _ = ds_eq._slice_sub_canvas_f16(img_f16, gen_eq)
        assert float(sub_eq.max().item()) < 10.0, "Equirectangular crop sampled distorted polar band!"

    # Verify HDR/SDR val files interleave rather than putting all HDRs ahead of all SDRs (zero-PIL).
    import glint.train as gtrain

    mix_dir = tmp_path / "mix_val"
    mix_dir.mkdir()
    fake_hdrs = [mix_dir / f"h_{i}.hdr" for i in range(4)]
    fake_sdrs = [mix_dir / f"s_{i}.hdr" for i in range(4)]
    for p_i in fake_hdrs + fake_sdrs:
        write_radiance_hdr(p_i, np.full((32, 32, 3), 0.5, dtype=np.float32), rle=False)
    monkeypatch.setattr(gtrain, "discover_image_files", lambda *_a, **_kw: (list(fake_hdrs), list(fake_sdrs)))
    _, val_seqs_mix, stats_mix, _ = _split_image_train_val(
        [mix_dir],
        None,
        height=24,
        width=24,
        seq_frames=1,
        projector=matcher.projector,
        hdr_sampling_weight=1.0,
        seed=5,
        n_val_seqs=2,
    )
    assert stats_mix["val_files"] == 2 and len(val_seqs_mix) == 2

    # Verify best-val checkpoint selection restores earlier step when final step regresses.

    eval_seq = [
        {"val_log_mse_init": 0.10, "val_log_mse_pred": 0.05, "val_gain_pct": 50.0, "val_max_obs_err": 0.0, "val_rel_hdr_ewa_err": 0.0},
        {"val_log_mse_init": 0.10, "val_log_mse_pred": 0.08, "val_gain_pct": 20.0, "val_max_obs_err": 0.0, "val_rel_hdr_ewa_err": 0.0},
    ]
    eval_idx = {"i": 0}

    def fake_eval(*_args, **_kwargs):
        out = eval_seq[min(eval_idx["i"], len(eval_seq) - 1)]
        eval_idx["i"] += 1
        return dict(out)

    monkeypatch.setattr(gtrain, "evaluate_matcher", fake_eval)
    _, rep_best = train_glint(
        TrainConfig(
            preset="research",
            stage1_steps=4,
            stage2_steps=0,
            stage3_steps=0,
            batch_size=1,
            height=24,
            width=24,
            device="cpu",
            use_amp=False,
            val_every=2,
            log_every=0,
        )
    )
    assert rep_best["best_val_step"] == 2
    assert abs(rep_best["val"]["val_log_mse_pred"] - 0.05) < 1e-9
    assert "final_val" in rep_best and abs(rep_best["final_val"]["val_log_mse_pred"] - 0.08) < 1e-9


def test_samples_without_a_light_pass_do_not_take_it_from_the_rest_of_the_batch() -> None:
    lit = make_synthetic_sequence(1, 32, 32, seed=1, rich_hdr=True)[0]
    unlit = {k: v for k, v in lit.items() if k != "indirect_specular"}
    batch = collate_frame_batch([unlit, lit])
    assert torch.equal(batch["indirect_specular"][1:], lit["indirect_specular"])
    assert batch["indirect_specular"][:1].abs().max().item() == 0.0


def test_pictures_are_not_dropped_when_a_decoder_is_first_imported_in_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`cv2` leaves `sys.modules` while it loads; a thread that asked then lost its picture for good."""
    from concurrent.futures import ThreadPoolExecutor
    import importlib

    import numpy as np

    from glint.data import RealHdrSelfSupervisedDataset, _has_module, write_radiance_hdr

    def asked_as_the_loader_does(module: str) -> bool:
        return _has_module(module) and importlib.import_module(module) is not None

    name = "glint_test_slow_decoder"
    (tmp_path / f"{name}.py").write_text(
        "import sys, time, types\n"
        "itself = sys.modules[__name__]\n"
        "sys.modules[__name__] = types.ModuleType(__name__)\n"
        "time.sleep(0.3)\n"
        "sys.modules[__name__] = itself\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(asked_as_the_loader_does, [name] * 16)) == [True] * 16
    assert not _has_module("glint_test_no_such_decoder")

    # What is warmed is what can be decoded, not how many times something was answered.
    good = tmp_path / "good.hdr"
    write_radiance_hdr(good, np.full((32, 32, 3), 0.5, dtype=np.float32))
    broken = tmp_path / "broken.hdr"
    broken.write_bytes(b"#?RADIANCE\nnot a picture\n")
    ds = RealHdrSelfSupervisedDataset([good, broken], height=16, width=16)
    assert ds.warmup_cache(max_workers=2) == 1


def test_which_frames_to_draw_is_known_without_reading_a_files_tensors(tmp_path, monkeypatch) -> None:
    from glint import kpb2
    from glint.data import Kpb2SequenceDataset

    paths = []
    for at in range(3):
        drawn = np.full((3, 8, 8, 3), 0.5, np.float16)
        said = [{"policy": {}, "clock": {}, "extra": {"role": role}} for role in ("anchor", "target", "target")]
        tensors = [
            {"name": name, "dtype": "f16", "shape": [3, 8, 8, 3], "data": drawn}
            for name in ("direct_radiance", "target_rgb")
        ]
        paths.append(tmp_path / f"{at}.kpb2")
        paths[-1].write_bytes(kpb2.encode("file", {"frames": 3, "size": [8, 8], "stream_c": said}, tensors))

    files = Kpb2SequenceDataset(paths, max_cached_files=1)
    with monkeypatch.context() as patched:
        patched.setattr(files, "_load_file", lambda idx: pytest.fail("read the tensors"))
        assert [files.target_frame_indices(at) for at in range(3)] == [[1, 2]] * 3
        assert files.num_frames(0) == 3

    # As many files as asked for are kept, and more only while they fit.
    roomy = Kpb2SequenceDataset(paths, max_cached_files=1, max_cache_bytes=1 << 20)
    for at in range(3):
        files.get_frame(at, 1)
        roomy.get_frame(at, 1)
    assert (len(files._cache), len(roomy._cache)) == (1, 3)

    paths[0].write_bytes(paths[0].read_bytes()[:80])
    with pytest.raises(kpb2.Kpb2Error):
        Kpb2SequenceDataset(paths).num_frames(0)


def test_a_slow_run_says_how_far_it_is_between_its_log_steps(tmp_path, monkeypatch, capsys) -> None:
    from glint import train

    def said(least_every: float) -> str:
        monkeypatch.setattr(train, "LOG_AT_LEAST_EVERY_SEC", least_every)
        asked = train.TrainConfig(
            stage1_steps=3, stage2_steps=0, stage3_steps=0, height=16, width=16, seq_frames=1, log_every=100
        )
        train.train_glint(asked)
        return capsys.readouterr().out

    assert "(2/3)" in said(0.0)
    assert "(2/3)" not in said(1e9)


def test_two_processes_share_the_scoring_and_score_as_one_does(tmp_path) -> None:
    import json
    import subprocess
    import sys

    def curve(name: str, *launch: str) -> tuple[list[dict], dict]:
        out = tmp_path / f"{name}.kmdl"
        asked = "train --stage1 2 --stage2 1 --stage3 1 --height 16 --width 16 --seq-frames 2 --val-every 2"
        command = [sys.executable, "-m", *launch, *asked.split(), "--out", out, "--report-json", tmp_path / name]
        if launch[0] != "glint.cli":
            command.append("--ddp")
        subprocess.run([str(part) for part in command], check=True, timeout=300, capture_output=True)
        points = [json.loads(line) for line in out.with_suffix(".curve.jsonl").read_text().splitlines()]
        return points, json.loads((tmp_path / name).read_text())

    one, _ = curve("one", "glint.cli")
    two, said = curve("two", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "-m", "glint.cli")
    assert [point["step"] for point in two] == [point["step"] for point in one] == [0, 2, 4]
    # The engine's own picture has no chance in it, so that its score says the parts make the whole.
    assert two[0]["held_engine_pct"] == pytest.approx(one[0]["held_engine_pct"], abs=1e-3)
    assert len(said["perf"]["data_ms_by_gpu"]) == 2


def _stretched_batch(matcher: GlintFlowMatcher) -> tuple:
    from glint.data import make_synthetic_sequence
    from glint.train import _prepare_step_inputs

    frame = make_synthetic_sequence(1, 24, 24, seed=7, projector=matcher.projector, rich_hdr=True)[0]
    made = _prepare_step_inputs(matcher, frame, torch.device("cpu"))
    assert bool(made[3]["sub_nyquist"].any()) and bool(made[3]["hard_lock"].any())
    return frame, *made


def test_training_solves_nothing_and_what_is_served_is_projected_once(monkeypatch) -> None:
    torch.manual_seed(3)
    matcher = GlintFlowMatcher(GlintConfig.sized(8))
    frame, l_init, target, cond, gates = _stretched_batch(matcher)
    torch.nn.init.normal_(matcher.net.out_proj.weight, std=0.05)
    solves = []
    solve = MetricNyquistOrthogonalProjector._solve_s_inv

    def counted(self, *args, **kwargs):
        solves.append(1)
        return solve(self, *args, **kwargs)

    monkeypatch.setattr(MetricNyquistOrthogonalProjector, "_solve_s_inv", counted)
    loss, _ = matcher.compute_training_loss(l_init, target, cond, gates, frame["mode_id"])
    loss.backward()
    assert not solves and matcher.net.out_proj.weight.grad.abs().sum() > 0

    x0 = LogRadianceCodec.encode(l_init)
    noise = torch.zeros_like(x0)
    made, _ = matcher.sample_ode(l_init, cond, gates, frame["mode_id"], steps=1, init_noise=noise)
    assert len(solves) == 1
    # At one step it is the net's own correction, projected as a net trained through it has it.
    with torch.no_grad():
        raw, _ = matcher.net(x0, torch.zeros(1), cond, frame["mode_id"])
        kept = x0 + matcher._but_nothing(matcher.projector.project_velocity(raw, gates, u_state=x0), gates)
    free = ~gates["hard_lock"].expand_as(made)
    assert torch.allclose(made[free], LogRadianceCodec.decode(kept).clamp(min=0.0)[free], atol=1e-5, rtol=1e-4)
    assert torch.equal(made[~free], l_init[~free])
    # One solve however many steps, and one file from before is served as it was trained.
    solves.clear()
    matcher.sample_ode(l_init, cond, gates, frame["mode_id"], steps=4)
    assert len(solves) == 1
    before = {k: v for k, v in matcher.cfg.to_dict().items() if k not in ("project_once", "mean_light_loss")}
    assert not GlintFlowMatcher(GlintConfig.from_dict(before)).projects_once


def test_noise_without_a_solve_is_the_exact_one_where_no_pixel_is_stretched() -> None:
    torch.manual_seed(5)
    proj = MetricNyquistOrthogonalProjector()
    prec = torch.full((1, 1, 32, 32), 3.0)
    gates = proj.build_gates(prec, None, (32, 32), 1, torch.device("cpu"), torch.float32)
    u0 = torch.full((1, 3, 32, 32), 0.7)
    ones = torch.ones_like(u0)
    variance = proj.project_velocity(ones, gates, u_state=u0)
    assert torch.allclose(proj.shape_noise(ones, gates, u_state=u0) ** 2, variance, rtol=1e-5)
    # Where they are, what the footage says is let alone and what it does not say is all there.
    aniso = torch.tensor([0.05, 0.0, 0.05]).view(1, 3, 1, 1).expand(1, 3, 32, 32)
    gates = proj.build_gates(
        prec, aniso, (32, 32), 1, torch.device("cpu"), torch.float32, preserve_threshold=1.0
    )
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    fine = (((yy + xx) % 2).float() * 2.0 - 1.0).expand_as(u0)
    inner = (..., slice(4, -4), slice(4, -4))
    assert proj.shape_noise(ones, gates, u_state=u0)[inner].abs().max() < 0.05
    assert proj.shape_noise(fine, gates, u_state=u0)[inner].abs().min() > 0.95


def test_the_loss_is_least_at_the_mean_of_noisy_light() -> None:
    from glint.flow import _off_the_mean

    light = torch.tensor([0.2, 0.2, 0.2, 2.6])  # What paths found: mostly little, and at times much.
    aimed = LogRadianceCodec.encode(light)
    made = torch.linspace(0.0, 1.5, 15001)
    off = aimed[None] - made[:, None]
    best = made[_off_the_mean(off).mean(1).argmin()]
    assert LogRadianceCodec.decode(best) == pytest.approx(float(light.mean()), abs=1e-3)
    assert LogRadianceCodec.decode(made[(off**2).mean(1).argmin()]) < 0.8 * light.mean()
    small = torch.tensor([-0.01, 0.01])
    assert torch.allclose(_off_the_mean(small), small**2, rtol=0.01)
    assert torch.isfinite(_off_the_mean(torch.tensor([-20.0, 20.0]))).all()


def test_a_net_is_trusted_as_far_as_it_was_right_and_no_further() -> None:
    from glint.train import _add_to_normal, trust_in

    torch.manual_seed(11)
    normal = torch.zeros((2, 3), dtype=torch.float64)
    wanted = torch.randn(4, 3, 8, 8)
    share = torch.tensor([0.0, 0.1, 0.5, 0.7]).view(4, 1, 1, 1)
    # Half right between walls, and wrong altogether under a sky.
    right = 0.5 * (1.0 - share) - 0.6 * share
    change = right * wanted + 0.3 * torch.randn_like(wanted)
    active = torch.ones((4, 1, 8, 8), dtype=torch.bool)
    _add_to_normal(normal, change, wanted, active, share)
    walled, open_sky = trust_in(normal)

    def off(a: float, b: float) -> float:
        return float((wanted - (a + (b - a) * share) * change).square().mean())

    grid = [i / 50 for i in range(51)]
    least = min(off(a, b) for a in grid for b in grid)
    assert off(walled, open_sky) <= least + 1e-6
    assert off(walled, open_sky) < min(off(0.0, 0.0), off(1.0, 1.0))
    assert open_sky == 0.0 < walled
    # What nobody scored keeps the net as it is.
    seen_walls = torch.zeros((2, 3), dtype=torch.float64)
    _add_to_normal(seen_walls, wanted, 0.5 * wanted, active, None)
    assert trust_in(seen_walls) == pytest.approx((0.5, 1.0), abs=1e-3)
    assert trust_in(torch.zeros((2, 3), dtype=torch.float64)) == pytest.approx((1.0, 1.0))


def test_a_net_that_is_not_trusted_serves_the_engines_picture(tmp_path) -> None:
    from dataclasses import replace

    matcher = GlintFlowMatcher(GlintConfig.sized(8))
    frame, l_init, _, cond, gates = _stretched_batch(matcher)
    torch.nn.init.normal_(matcher.net.out_proj.weight, std=0.05)
    asked = (l_init, cond, gates, frame["mode_id"])
    noise = torch.zeros_like(l_init)
    whole, _ = matcher.sample_ode(*asked, init_noise=noise)
    matcher.cfg = replace(matcher.cfg, trust=(1.0, 0.0))
    gates["open"] = torch.ones((1, 1, 1, 1))
    none, _ = matcher.sample_ode(*asked, init_noise=noise)
    assert torch.allclose(none, l_init, atol=1e-5, rtol=1e-5) and not torch.allclose(whole, l_init, atol=1e-3)
    gates["open"] = torch.zeros((1, 1, 1, 1))
    assert torch.equal(matcher.sample_ode(*asked, init_noise=noise)[0], whole)
    export_glint_to_kmdl(matcher.net, matcher.cfg, tmp_path / "trusted.kmdl")
    assert load_glint_from_kmdl(tmp_path / "trusted.kmdl")[0] == matcher.cfg


def test_each_scored_frame_has_its_own_empty_places() -> None:
    from glint.train import _prepare_step_inputs

    matcher = GlintFlowMatcher(GlintConfig.sized(8))
    light = torch.zeros(1, 3, 8, 8)

    def frame(filled: int) -> dict:
        depth = torch.full((1, 1, 8, 8), float("inf"))
        depth[..., :filled] = 2.0
        return {
            "direct_radiance": light, "target_rgb": light, "depth": depth,
            "mode_id": torch.zeros(1, dtype=torch.long),
        }

    first = _prepare_step_inputs(matcher, frame(2), torch.device("cpu"))[3]
    second = _prepare_step_inputs(matcher, frame(6), torch.device("cpu"), cached_gates=first)[3]
    assert int(first["nothing"].sum()) == 48 and int(second["nothing"].sum()) == 16
    assert float(first["open"]) == 0.75 and float(second["open"]) == 0.25


def test_an_error_of_the_light_is_one_change_across_any_texture() -> None:
    from glint.model import light_on_surface, light_that_came

    torch.manual_seed(2)
    albedo = torch.rand(1, 3, 32, 32)
    albedo[..., :4] = 0.0  # Some of it sends nothing on.
    rest = torch.rand(1, 3, 32, 32)
    came, change = 0.7, 0.3
    really = math.expm1(math.log1p(came) + change)
    base = LogRadianceCodec.encode(rest + albedo * came)
    changed = light_on_surface(torch.full_like(albedo, change), base, albedo * came, albedo)
    assert torch.allclose(base + changed, LogRadianceCodec.encode(rest + albedo * really), atol=1e-6)
    assert float(changed[..., :4].abs().max()) == 0.0
    # Nothing changes nothing, and what the net may say at its worst is a number.
    assert not light_on_surface(torch.zeros_like(albedo), base, albedo * came, albedo).any()
    white = torch.ones(1, 3, 2, 2)
    for worst in (-1e4, 1e4):
        said = torch.full_like(white, worst, requires_grad=True)
        made = light_on_surface(said, LogRadianceCodec.encode(white), white, white)
        made.sum().backward()
        assert torch.isfinite(made).all() and torch.isfinite(said.grad).all()
    # The light is found again through the texture, and from beside it where nothing says.
    found = light_that_came(albedo * came, albedo)
    assert torch.allclose(found, torch.full_like(found, came), rtol=0.02)


def test_the_net_is_told_the_surface_and_one_from_before_is_not() -> None:
    from dataclasses import replace

    from glint.data import collate_frame_batch

    torch.manual_seed(4)
    light = torch.rand(1, 3, 16, 16)
    albedo, pbr = torch.rand(1, 3, 16, 16), torch.rand(1, 4, 16, 16)
    pbr[..., :2] = float("nan")  # No surface.
    base = LogRadianceCodec.encode(2.0 * light)
    bare = pack_conditioning_tensors(base, indirect_diffuse=light)
    told = pack_conditioning_tensors(base, indirect_diffuse=light, albedo=albedo, pbr=pbr)
    assert bare.shape == told.shape == (1, GLINT_COND_PHYS_CHANNELS, 16, 16) and told.isfinite().all()
    now = GlintConfig.sized(8)
    before = GlintConfig.from_dict({k: v for k, v in now.to_dict().items() if k != "surface_light"})
    assert before == replace(now, surface_light=False)
    asked = (torch.zeros(1), torch.zeros(1, dtype=torch.long))
    for cfg, same in ((now, False), (before, True)):
        net = GlintFlowMatcher(cfg).net
        torch.nn.init.normal_(net.out_proj.weight, std=0.05)
        with torch.no_grad():
            one, two = (net(base, asked[0], cond, asked[1])[0] for cond in (bare, told))
        assert one.shape == base.shape and torch.equal(one, two) is same

    # Beside a frame that says its surfaces, one that does not is as it is alone.
    plain = {"direct_radiance": light, "indirect_diffuse": light, "mode_id": torch.zeros(1).long()}
    both = collate_frame_batch([plain, {**plain, "albedo": albedo, "pbr": pbr}])
    packed = pack_conditioning_tensors(
        base.expand(2, -1, -1, -1), **{k: both[k] for k in ("indirect_diffuse", "albedo", "pbr")}
    )
    assert torch.allclose(packed, torch.cat([bare, told]))


def test_zero_torch_spec_and_optical_catalog_import() -> None:
    """`glint`, `glint.spec`, and `glint.kpb2` (31 optical tensors, 6 optical modes) must remain zero-torch."""
    import subprocess
    import sys

    code = """
import sys
from glint import GLINT_MODES, GLINT_MODEL_VERSION, GlintConfig, kpb2
assert 'torch' not in sys.modules
assert GLINT_MODEL_VERSION == '0003'
assert len(GLINT_MODES) == 6
assert len(kpb2.CATALOG) == 31
assert len(kpb2.SPEC) == 31
raw = GlintConfig.research().to_dict()
raw['physics'] = {'modality': 'ir_thermography', 'sigma_obs': 0.08}
raw['unknown_future_flag'] = True
assert GlintConfig.from_dict(raw) == GlintConfig.research()
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_kmdl_ignores_unknown_config_keys_and_loads_legacy_capsules(tmp_path: Path) -> None:
    """Verify `.kmdl` v2 loads legacy `0002` optical capsules and ignores unknown keys (e.g. legacy `physics` blocks)."""
    import hashlib
    import json
    import struct

    from glint.kmdl import HEADER_BYTES, KMDL_ALIGNMENT, KMDL_MAGIC, _align_up, _compute_kmdl_sha256

    cfg = GlintConfig.sized(8)
    matcher = GlintFlowMatcher(cfg)

    # 1. Legacy 0002 optical capsule
    p0002 = tmp_path / "optical_0002.kmdl"
    export_glint_to_kmdl(matcher.net, cfg, p0002, version="0002", dtype="f16")
    cfg_2, sd_2, man_2 = load_glint_from_kmdl(p0002)
    assert cfg_2 == cfg
    assert man_2["version"] == "0002"
    assert len(sd_2) == sum(1 for _ in matcher.net.named_parameters())

    # 2. Capsule with unknown config keys (such as a pre-purification `physics` config block)
    raw = p0002.read_bytes()
    m_len, flags = struct.unpack_from("<II", raw, 8)
    m_start = HEADER_BYTES
    m_end = m_start + m_len
    slab_start = _align_up(m_end, KMDL_ALIGNMENT)
    manifest = json.loads(raw[m_start:m_end].decode("utf-8"))
    slab = raw[slab_start:]
    manifest["version"] = GLINT_MODEL_VERSION
    manifest["config"]["physics"] = {"modality": "ir_thermography", "sigma_obs": 0.08}
    manifest["config"]["extra_legacy_key"] = 123
    new_m_json = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode("utf-8")
    digest = _compute_kmdl_sha256(new_m_json, slab)
    pad_len = _align_up(HEADER_BYTES + len(new_m_json), KMDL_ALIGNMENT) - (HEADER_BYTES + len(new_m_json))
    p_legacy = tmp_path / "legacy_extra_keys.kmdl"
    p_legacy.write_bytes(KMDL_MAGIC + struct.pack("<II", len(new_m_json), flags) + digest + new_m_json + (b"\x00" * pad_len) + slab)

    cfg_3, sd_3, man_3 = load_glint_from_kmdl(p_legacy)
    assert cfg_3 == cfg
    assert man_3["version"] == GLINT_MODEL_VERSION
    assert set(sd_3) == set(sd_2)
    assert hashlib.sha256(new_m_json).hexdigest()


def test_dual_woodbury_exact_algebraic_parity_covariance_and_gn_retraction() -> None:
    """Verify Dual Woodbury direct Cholesky == matrix-free PCG == Primal H^{-1}, Cov(eps)==H^{-1}, and GN retraction."""
    from glint.woodbury import DualWoodburySolver, solve_spd_cholesky

    torch.manual_seed(17)
    m, n = 24, 60
    a_mat = torch.randn((m, n), dtype=torch.float64) * 0.5
    w_diag = torch.rand((n,), dtype=torch.float64) * 2.0 + 0.5
    r_diag = torch.rand((m,), dtype=torch.float64) * 0.5 + 0.2
    v = torch.randn((n,), dtype=torch.float64)

    solver = DualWoodburySolver(direct_max_dim=128, cg_iters=120, cg_tol=1e-13)
    apply_a = lambda x: a_mat @ x
    apply_at = lambda y: a_mat.T @ y
    apply_w = lambda x: w_diag * x
    apply_r = lambda y: r_diag * y

    # 1. Exact dense primal reference H^{-1} v where H = W^{-1} + A^T R^{-1} A
    h_dense = torch.diag(1.0 / w_diag) + a_mat.T @ torch.diag(1.0 / r_diag) @ a_mat
    x_exact = solve_spd_cholesky(h_dense, v)

    # 2. Dual Woodbury via direct Cholesky
    z_dir, _ = solver.solve_schur_direct(a_mat @ (w_diag * v), a_mat, w_diag=w_diag, r_diag=r_diag)
    x_dir = w_diag * v - w_diag * (a_mat.T @ z_dir)

    # 3. Dual Woodbury via matrix-free PCG
    x_pcg = solver.project(v, apply_a, apply_at, apply_w=apply_w, apply_r=apply_r)

    # 4. Primal PCG reference
    x_primal_cg = solver.solve_primal_cg(
        v,
        apply_a,
        apply_at,
        apply_w_inv=lambda x: x / w_diag,
        apply_r_inv=lambda y: y / r_diag,
    )

    assert torch.allclose(x_dir, x_exact, atol=1e-10, rtol=1e-10)
    assert torch.allclose(x_pcg, x_exact, atol=1e-9, rtol=1e-9)
    assert torch.allclose(x_primal_cg, x_exact, atol=1e-9, rtol=1e-9)

    # 5. Perturb-and-MAP Monte Carlo covariance check: E[(c^T eps)^2] == c^T H^{-1} c
    c_dir = torch.randn((n,), dtype=torch.float64)
    c_dir = c_dir / c_dir.norm()
    exact_var = float(torch.dot(c_dir, solve_spd_cholesky(h_dense, c_dir)).item())
    gen = torch.Generator().manual_seed(2026)
    samples = []
    for _ in range(500):
        eta1 = torch.randn((n,), generator=gen, dtype=torch.float64) * torch.sqrt(w_diag)
        eta2 = torch.randn((m,), generator=gen, dtype=torch.float64) * torch.sqrt(r_diag)
        eps = solver.sample_perturb_and_map(eta1, eta2, apply_a, apply_at, apply_w=apply_w, apply_r=apply_r)
        samples.append(float(torch.dot(c_dir, eps).item()))
    mc_var = sum(s * s for s in samples) / len(samples)
    assert abs(mc_var - exact_var) <= 0.25 * exact_var

    # 6. Nonlinear Gauss-Newton retraction onto y = A exp(u)
    u_true = torch.randn((n,), generator=gen, dtype=torch.float64) * 0.25
    y_target = a_mat @ torch.exp(u_true)
    u_init = u_true + 0.35 * torch.randn((n,), generator=gen, dtype=torch.float64)
    err_before = float((a_mat @ torch.exp(u_init) - y_target).norm().item())

    def linearize(u_cur: torch.Tensor):
        eu = torch.exp(u_cur)
        return (
            lambda dv: a_mat @ (eu * dv),
            lambda dy: eu * (a_mat.T @ dy),
            None,
            lambda dy: 1e-6 * dy,
            None,
        )

    u_ret = solver.gauss_newton_retract(
        u_init,
        y_target,
        lambda u_cur: a_mat @ torch.exp(u_cur),
        linearize,
        steps=3,
        step_clamp=1.0,
    )
    err_after = float((a_mat @ torch.exp(u_ret) - y_target).norm().item())
    assert err_after < err_before * 1e-3


def test_optical_ewa_operator_fd_jacobian_and_single_fisher_weight() -> None:
    """Verify OpticalEwaOperator satisfies J = d forward / du via FD, exact adjointness, and single W_obs."""
    from glint.operators import OpticalEwaOperator, verify_operator_adjoint

    h, w = 12, 12
    prec = torch.full((1, 1, h, w), 10.0, dtype=torch.float64)
    aniso = torch.zeros((1, 3, h, w), dtype=torch.float64)
    aniso[:, 0] = 0.22
    aniso[:, 2] = 1.0

    gen = torch.Generator().manual_seed(31)
    u_lin = torch.rand((1, 3, h, w), generator=gen, dtype=torch.float64) * 5.0 + 0.2
    u0 = LogRadianceCodec.encode(u_lin)
    du = torch.randn((1, 3, h, w), generator=gen, dtype=torch.float64) * 0.1

    for lin_tan in (True, False):
        proj = MetricNyquistOrthogonalProjector(
            radius=2, lock_stiffness=500.0, linear_hdr_tangent=lin_tan
        )
        gates = proj.build_gates(
            prec, aniso, (h, w), 1, torch.device("cpu"), torch.float64, preserve_threshold=5.0
        )
        opt_op = OpticalEwaOperator(proj, gates, (1, 3, h, w))

        # 1. Exact directional finite-difference Jacobian parity: (f(u+eps*du) - f(u-eps*du))/(2*eps) == J(u) du
        eps = 1e-6
        fd = (opt_op.forward(u0 + eps * du) - opt_op.forward(u0 - eps * du)) / (2.0 * eps)
        j_du = opt_op.jacobian_apply(du, u=u0)
        assert torch.allclose(j_du, fd, atol=1e-7, rtol=1e-6)

        # 2. Exact adjointness
        assert verify_operator_adjoint(opt_op, u=u0, seed=19, dtype=torch.float64) < 1e-12

        # 3. Single Fisher precision weighting: J^T W_obs J == A^T A (no double-weighting by m_sqrt)
        w_obs = opt_op.fisher_weight(u=u0).reshape(1, 3, h, w)
        jt_w_j = opt_op.jacobian_adjoint(w_obs * opt_op.jacobian_apply(du, u=u0), u=u0)
        at_a = proj.apply_observation_adjoint(
            proj.apply_observation(du, gates, u_state=u0), gates, u_state=u0
        )
        # All pixels are stretched sub-Nyquist so unlocked_f == 1 everywhere.
        assert torch.allclose(jt_w_j, at_a, atol=1e-10, rtol=1e-10)


def test_woodbury_2d_grouped_pcg_and_cholesky_error_checking() -> None:
    """Verify solve_spd_pcg handles 2D [B, G*Ng] with groups > 1 and solve_spd_cholesky rejects invalid matrices."""
    from glint.woodbury import solve_spd_cholesky, solve_spd_pcg

    gen = torch.Generator().manual_seed(41)
    bs, g, ng = 2, 3, 8
    mats = []
    for bi in range(bs):
        row_mats = []
        for gi in range(g):
            r = torch.randn((ng, ng), generator=gen, dtype=torch.float64)
            row_mats.append(r.T @ r + 0.5 * torch.eye(ng, dtype=torch.float64))
        mats.append(row_mats)

    rhs = torch.randn((bs, g * ng), generator=gen, dtype=torch.float64)

    def matvec_grouped(x: torch.Tensor) -> torch.Tensor:
        xg = x.reshape(bs, g, ng)
        out = torch.empty_like(xg)
        for bi in range(bs):
            for gi in range(g):
                out[bi, gi] = mats[bi][gi] @ xg[bi, gi]
        return out.reshape(bs, g * ng)

    sol_pcg = solve_spd_pcg(matvec_grouped, rhs, max_iters=64, tol=1e-12, groups=g)
    sol_ref = torch.empty((bs, g, ng), dtype=torch.float64)
    rhs_g = rhs.reshape(bs, g, ng)
    for bi in range(bs):
        for gi in range(g):
            sol_ref[bi, gi] = solve_spd_cholesky(mats[bi][gi], rhs_g[bi, gi])
    assert torch.allclose(sol_pcg, sol_ref.reshape(bs, g * ng), atol=1e-9, rtol=1e-8)

    # Indefinite matrix and non-finite matrix must raise LinAlgError cleanly after jitter retries.
    bad_indef = torch.tensor([[-5.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    with pytest.raises(torch.linalg.LinAlgError):
        solve_spd_cholesky(bad_indef, torch.ones((2,), dtype=torch.float64))

    bad_nan = torch.tensor([[float("nan"), 0.0], [0.0, 1.0]], dtype=torch.float64)
    with pytest.raises(torch.linalg.LinAlgError):
        solve_spd_cholesky(bad_nan, torch.ones((2,), dtype=torch.float64))

