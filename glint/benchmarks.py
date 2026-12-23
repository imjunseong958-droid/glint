"""Quantitative mathematical & architectural benchmarks for GLINT 0002.

Directly compares:
1. Old heuristic `(I - L_G)` low-frequency leakage vs GLINT's exact SPD Bayesian null-space
   projector `Pi = H(u)^{-1}` (with Mirror-DCT Fisher-Spectral Dual Woodbury PCG).
2. Exact adjoint consistency `<y, L_G x> == <L_G^T y, x>` and self-adjointness `<a, Pi b> == <Pi a, b>`.
3. Linear-HDR tangent-space + 1-step GN retraction drift vs naive log-space projection across
   an HDR specular step edge.
4. Sunlit HDR (`0.05 <-> 500.0`) Nyquist passband: GLINT 0001 vs GLINT 0002 (Strang-Fix EWA +
   Fisher-Exposure Dual Woodbury).
5. Large-step nonlinear Gauss-Newton manifold retraction drift reduction.
6. Actual parameter counts and FP16 footprints of the research model and the scaled one.
"""

from __future__ import annotations

from typing import Any

import torch

from glint.flow import GlintFlowMatcher
from glint.projector import LogRadianceCodec, MetricNyquistOrthogonalProjector
from glint.spec import GLINT_MODEL_VERSION, GlintConfig


def benchmark_projector_leakage(size: int = 48) -> dict[str, float]:
    """Compare heuristic `(I - L_G)` vs exact SPD `Pi = H^{-1}` on stretched observed pixels."""
    torch.manual_seed(7)
    proj = MetricNyquistOrthogonalProjector(
        radius=2, prior_tau=1.0, cg_iters=16, lock_stiffness=1000.0, linear_hdr_tangent=False
    )
    prec = torch.full((1, 1, size, size), 10.0)
    aniso = torch.zeros((1, 3, size, size))
    aniso[:, 0] = 0.20  # strong horizontal stretch
    aniso[:, 2] = 1.0
    gates = proj.build_gates(
        prec, aniso, (size, size), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
    )

    v = torch.randn((1, 3, size, size))
    # Heuristic (I - L_G)(v)
    v_heur = v - proj.apply_ewa(v, gates["ewa_weights"], gates["gather_indices"])
    # Exact GLINT SPD null-space Pi(v) = H^{-1}(v)
    v_glint = proj.project_velocity(v, gates)

    ref_norm = proj.apply_ewa(v, gates["ewa_weights"], gates["gather_indices"]).norm().item()
    leak_heur = proj.apply_ewa(v_heur, gates["ewa_weights"], gates["gather_indices"]).norm().item() / max(ref_norm, 1e-12)
    leak_glint = proj.apply_ewa(v_glint, gates["ewa_weights"], gates["gather_indices"]).norm().item() / max(ref_norm, 1e-12)

    # Check exact adjoint & self-adjointness errors.
    x = torch.randn((1, 3, size, size))
    y = torch.randn((1, 3, size, size))
    lhs = float((y * proj.apply_ewa(x, gates["ewa_weights"], gates["gather_indices"])).sum().item())
    rhs = float((proj.apply_ewa_adjoint(y, gates["ewa_weights"], gates["gather_indices"]) * x).sum().item())
    adj_rel_err = abs(lhs - rhs) / max(abs(lhs), 1e-12)

    s_lhs = float((x * proj.project_velocity(y, gates)).sum().item())
    s_rhs = float((proj.project_velocity(x, gates) * y).sum().item())
    sym_rel_err = abs(s_lhs - s_rhs) / max(abs(s_lhs), 1e-12)

    return {
        "heuristic_lowfreq_leakage": round(leak_heur, 6),
        "glint_lowfreq_leakage": round(leak_glint, 6),
        "leakage_reduction_x": round(leak_heur / max(leak_glint, 1e-12), 2),
        "ewa_adjoint_rel_err": adj_rel_err,
        "projector_symmetry_rel_err": sym_rel_err,
    }


def benchmark_linear_hdr_conservation(size: int = 32) -> dict[str, float]:
    """Compare linear-HDR EWA drift: naive log-space vs GLINT 0002 Riemannian tangent + 1-step GN."""
    torch.manual_seed(11)
    # High-contrast HDR edge: dark shadow (0.05) next to bright sun highlight (30.0).
    l_hdr = torch.full((1, 3, size, size), 0.05)
    l_hdr[:, :, :, size // 2 :] = 30.0
    u0 = LogRadianceCodec.encode(l_hdr)
    v_raw = torch.randn_like(u0) * 0.25

    prec = torch.full((1, 1, size, size), 10.0)
    aniso = torch.zeros((1, 3, size, size))
    aniso[:, 0] = 0.22
    aniso[:, 2] = 1.0

    proj_log = MetricNyquistOrthogonalProjector(
        radius=2, prior_tau=1.0, cg_iters=16, lock_stiffness=1000.0, linear_hdr_tangent=False
    )
    proj_riem = MetricNyquistOrthogonalProjector(
        radius=2, prior_tau=1.0, cg_iters=16, lock_stiffness=1000.0, linear_hdr_tangent=True
    )
    gates = proj_riem.build_gates(
        prec, aniso, (size, size), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
    )

    dt = 0.05
    v_log = proj_log.project_velocity(v_raw, gates, u_state=u0)
    v_riem = proj_riem.project_velocity(v_raw, gates, u_state=u0)
    u_riem_tan = u0 + dt * v_riem
    u_riem_gn = proj_riem.retract_to_observation_manifold(u_riem_tan, l_hdr, gates, steps=1)

    l_base_low = proj_riem.apply_ewa(l_hdr, gates["ewa_weights"], gates["gather_indices"])
    l_log_low = proj_riem.apply_ewa(
        LogRadianceCodec.decode(u0 + dt * v_log), gates["ewa_weights"], gates["gather_indices"]
    )
    l_tan_low = proj_riem.apply_ewa(
        LogRadianceCodec.decode(u_riem_tan), gates["ewa_weights"], gates["gather_indices"]
    )
    l_riem_low = proj_riem.apply_ewa(
        LogRadianceCodec.decode(u_riem_gn), gates["ewa_weights"], gates["gather_indices"]
    )
    drift_log = float((l_log_low - l_base_low).abs().mean().item())
    drift_tan = float((l_tan_low - l_base_low).abs().mean().item())
    drift_riem = float((l_riem_low - l_base_low).abs().mean().item())
    edge = slice(size // 2 - 2, size // 2 + 2)
    edge_log = float((l_log_low[:, :, :, edge] - l_base_low[:, :, :, edge]).abs().mean().item())
    edge_tan = float((l_tan_low[:, :, :, edge] - l_base_low[:, :, :, edge]).abs().mean().item())
    return {
        "linear_hdr_ewa_drift_log_proj": round(drift_log, 6),
        "linear_hdr_ewa_drift_riem_tangent_only": round(drift_tan, 6),
        "linear_hdr_ewa_drift_riemannian_proj": round(drift_riem, 6),
        "edge_tangent_reduction_x": round(edge_log / max(edge_tan, 1e-12), 2),
        "drift_reduction_x": round(drift_log / max(drift_riem, 1e-12), 2),
    }


def benchmark_sunlit_hdr_passband(size: int = 48, cg_iters: int = 8) -> dict[str, float]:
    """Compare GLINT 0001 vs GLINT 0002 high-frequency Nyquist passband on sunlit HDR (0.05 <-> 500)."""
    l_hdr = torch.full((1, 3, size, size), 0.05)
    l_hdr[:, :, :, size // 2 :] = 500.0
    u0 = LogRadianceCodec.encode(l_hdr)

    xs = torch.arange(size, dtype=torch.float32)
    nyq = ((-1.0) ** xs).view(1, 1, 1, size).expand(1, 3, size, size).clone()
    prec = torch.full((1, 1, size, size), 10.0)
    aniso = torch.zeros((1, 3, size, size))
    aniso[:, 0] = 0.22
    aniso[:, 2] = 1.0

    p0001 = MetricNyquistOrthogonalProjector(
        radius=2,
        prior_tau=1.0,
        cg_iters=cg_iters,
        lock_stiffness=1000.0,
        linear_hdr_tangent=True,
        strang_fix_ewa=False,
        fisher_exposure_norm=False,
        dual_woodbury_proj=False,
    )
    p0002 = MetricNyquistOrthogonalProjector(
        radius=2,
        prior_tau=1.0,
        cg_iters=cg_iters,
        lock_stiffness=1000.0,
        linear_hdr_tangent=True,
        strang_fix_ewa=True,
        fisher_exposure_norm=True,
        dual_woodbury_proj=True,
    )
    g1 = p0001.build_gates(prec, aniso, (size, size), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0)
    g2 = p0002.build_gates(prec, aniso, (size, size), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0)

    v1 = p0001.project_velocity(nyq, g1, u_state=u0)
    v2 = p0002.project_velocity(nyq, g2, u_state=u0)

    # Interior dark & sunlit strips away from boundary/edge seam
    q1 = slice(4, size // 2 - 4)
    q2 = slice(size // 2 + 4, size - 4)
    return {
        "glint_0001_dark_nyquist_pass": round(float(v1[:, :, :, q1].abs().mean().item()), 4),
        "glint_0001_sunlit_nyquist_pass": round(float(v1[:, :, :, q2].abs().mean().item()), 4),
        "glint_0002_dark_nyquist_pass": round(float(v2[:, :, :, q1].abs().mean().item()), 4),
        "glint_0002_sunlit_nyquist_pass": round(float(v2[:, :, :, q2].abs().mean().item()), 4),
    }


def benchmark_gauss_newton_retraction(size: int = 32) -> dict[str, float]:
    """Measure nonlinear linear-HDR observation drift before and after GN manifold retraction."""
    torch.manual_seed(17)
    l_hdr = torch.full((1, 3, size, size), 0.1)
    l_hdr[:, :, :, size // 2 :] = 120.0
    u0 = LogRadianceCodec.encode(l_hdr)
    prec = torch.full((1, 1, size, size), 10.0)
    aniso = torch.zeros((1, 3, size, size))
    aniso[:, 0] = 0.22
    aniso[:, 2] = 1.0

    proj = MetricNyquistOrthogonalProjector(
        radius=2,
        prior_tau=1.0,
        cg_iters=16,
        lock_stiffness=1000.0,
        linear_hdr_tangent=True,
        strang_fix_ewa=True,
        fisher_exposure_norm=True,
        dual_woodbury_proj=True,
    )
    gates = proj.build_gates(
        prec, aniso, (size, size), 1, torch.device("cpu"), torch.float32, preserve_threshold=5.0
    )
    # Large 1-NFE step in the linear tangent space accumulates 2nd-order exp(|u|) curvature drift.
    v_tan = proj.project_velocity(torch.randn_like(u0) * 0.45, gates, u_state=u0)
    u_pre = u0 + v_tan
    u_post1 = proj.retract_to_observation_manifold(u_pre, l_hdr, gates, steps=1)
    u_post2 = proj.retract_to_observation_manifold(u_pre, l_hdr, gates, steps=2)

    y_ref = proj.apply_ewa(l_hdr, gates["ewa_weights"], gates["gather_indices"])
    y_pre = proj.apply_ewa(LogRadianceCodec.decode(u_pre), gates["ewa_weights"], gates["gather_indices"])
    y_post1 = proj.apply_ewa(LogRadianceCodec.decode(u_post1), gates["ewa_weights"], gates["gather_indices"])
    y_post2 = proj.apply_ewa(LogRadianceCodec.decode(u_post2), gates["ewa_weights"], gates["gather_indices"])
    rel_pre = float(((y_pre - y_ref).abs() / (1.0 + y_ref)).mean().item())
    rel_post1 = float(((y_post1 - y_ref).abs() / (1.0 + y_ref)).mean().item())
    rel_post2 = float(((y_post2 - y_ref).abs() / (1.0 + y_ref)).mean().item())
    return {
        "rel_hdr_drift_before_gn": round(rel_pre, 6),
        "rel_hdr_drift_after_1step_gn": round(rel_post1, 6),
        "rel_hdr_drift_after_2step_gn": round(rel_post2, 6),
        "gn_1step_reduction_x": round(rel_pre / max(rel_post1, 1e-12), 2),
        "gn_drift_reduction_x": round(rel_pre / max(rel_post2, 1e-12), 2),
    }


def benchmark_operator_adjoints() -> dict[str, float]:
    """Certify exact FP64 adjointness `<y, L_obs x> == <L_obs^T y, x>` across all physical sensor operators."""
    from glint.operators import (
        BlockAverageSensorOperator,
        CompositeSensorOperator,
        ForceTorqueOperator,
        LidarRayOperator,
        PointProbeOperator,
        verify_operator_adjoint,
    )

    ir = BlockAverageSensorOperator((16, 16), stride_hw=4, psf_sigma=0.8)
    coords = torch.tensor([[2.3, 4.7], [8.1, 11.4], [13.5, 3.2]], dtype=torch.float64)
    tactile = PointProbeOperator.from_grid_coords((16, 16), coords, modality="tactile_array")
    comp = CompositeSensorOperator([ir, tactile])
    ft = ForceTorqueOperator(
        num_nodes=12,
        node_indices=torch.tensor([1, 3, 5, 9]),
        positions=torch.randn(4, 3, dtype=torch.float64),
    )
    lidar = LidarRayOperator(
        num_nodes=12,
        indices=torch.tensor([[0, 1], [2, 3], [4, 5]]),
        channels=3,
    )
    return {
        "ir_block_avg_adjoint_err": verify_operator_adjoint(ir, seed=1),
        "tactile_probe_adjoint_err": verify_operator_adjoint(tactile, seed=2),
        "composite_sensor_adjoint_err": verify_operator_adjoint(comp, seed=3),
        "force_torque_adjoint_err": verify_operator_adjoint(ft, seed=4),
        "lidar_ray_adjoint_err": verify_operator_adjoint(lidar, seed=5),
    }


def benchmark_chip_ir_real2sim(size: int = 32, downsample: int = 4, noise_std: float = 0.08) -> dict[str, float]:
    """Experiment 6: 32x32 chip hidden defect & temperature super-resolution from noisy 8x8 IR camera."""
    import time

    from glint.physics_posterior import PhysicsPosteriorEngine, make_chip_ir_real2sim_scene
    from glint.spec import GlintPhysicsConfig

    scene = make_chip_ir_real2sim_scene(size=size, downsample=downsample, noise_std=noise_std, seed=42)
    u_true = scene["u_true"]
    y_obs = scene["y_obs"]
    grid_hw = scene["grid_hw"]

    # Baseline 1: naive 4x nearest/block upsampling (no physics)
    oh, ow = scene["ir_op"].obs_hw
    u_up = (
        y_obs.reshape(oh, 1, ow, 1)
        .expand(oh, downsample, ow, downsample)
        .reshape(-1)
    )
    rmse_up = float(torch.sqrt(torch.mean((u_up - u_true) ** 2)).item())
    peak_err_up = float(abs(float(u_up.max().item()) - float(u_true.max().item())))
    pde_res_up = scene["model"].pde_residual(u_up, scene["f_nom"])

    # GLINT-Physics Dual Woodbury (IRLS sparse + strict passivity Q >= 0)
    t0 = time.perf_counter()
    engine = PhysicsPosteriorEngine(
        GlintPhysicsConfig(
            modality="ir_thermography",
            sigma_obs=noise_std,
            sigma_prior=4.0,
            prior_kind="irls_sparse",
            passivity_lower=0.0,
            active_set_iters=8,
            irls_iters=3,
        )
    )
    res = engine.invert_source(scene["model"], scene["ir_op"], y_obs, scene["f_nom"], u_nom=scene["u_nom"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    rmse_phys = float(torch.sqrt(torch.mean((res.u_posterior - u_true) ** 2)).item())
    peak_err_phys = float(abs(float(res.u_posterior.max().item()) - float(u_true.max().item())))
    q_2d = res.q_posterior.reshape(grid_hw)
    yy, xx = torch.meshgrid(
        torch.arange(grid_hw[0], dtype=torch.float64),
        torch.arange(grid_hw[1], dtype=torch.float64),
        indexing="ij",
    )
    hot_q = q_2d > 0.25 * q_2d.max().clamp(min=1e-12)
    q_sum = q_2d[hot_q].sum().clamp(min=1e-12)
    est_cy = float((yy[hot_q] * q_2d[hot_q]).sum().item() / q_sum.item())
    est_cx = float((xx[hot_q] * q_2d[hot_q]).sum().item() / q_sum.item())
    true_yx = scene["defect_yx"]
    loc_err_cells = float(((est_cy - true_yx[0]) ** 2 + (est_cx - true_yx[1]) ** 2) ** 0.5)
    du_2d = (res.u_posterior - res.u_nominal).reshape(grid_hw)
    du_arg = int(torch.argmax(du_2d).item())
    du_yx = (du_arg // grid_hw[1], du_arg % grid_hw[1])
    hotspot_peak_err_cells = float(((du_yx[0] - true_yx[0]) ** 2 + (du_yx[1] - true_yx[1]) ** 2) ** 0.5)

    return {
        "upsample_rmse_c": round(rmse_up, 4),
        "upsample_peak_err_c": round(peak_err_up, 4),
        "upsample_pde_residual": round(pde_res_up, 4),
        "physics_rmse_c": round(rmse_phys, 4),
        "physics_peak_err_c": round(peak_err_phys, 4),
        "physics_obs_residual": round(res.obs_residual, 6),
        "physics_pde_residual": res.pde_residual,
        "defect_loc_err_cells": round(loc_err_cells, 3),
        "hotspot_peak_err_cells": round(hotspot_peak_err_cells, 3),
        "min_q_posterior": float(res.q_posterior.min().item()),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def benchmark_model_lineup() -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    for name, cfg in (
        ("research", GlintConfig.research()),
        ("scaled", GlintConfig.scaled()),
    ):
        net = GlintFlowMatcher(cfg).net
        params = net.num_parameters()
        out[name] = {
            "params": params,
            "fp16_mb": round(net.footprint_bytes_fp16() / (1024 * 1024), 2),
            "vs_14b_reduction_x": round(14_000_000_000 / max(1, params), 1),
        }
    return out


def run_all_benchmarks(size: int = 48, *, include_physics: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {
        "version": GLINT_MODEL_VERSION,
        "lineup": benchmark_model_lineup(),
        "projector": benchmark_projector_leakage(size=size),
        "linear_hdr_tangent": benchmark_linear_hdr_conservation(size=min(32, size)),
        "sunlit_hdr_passband": benchmark_sunlit_hdr_passband(size=size),
        "gauss_newton_retraction": benchmark_gauss_newton_retraction(size=min(32, size)),
    }
    if include_physics:
        out["operator_adjoints"] = benchmark_operator_adjoints()
        out["chip_ir_real2sim"] = benchmark_chip_ir_real2sim()
    return out
