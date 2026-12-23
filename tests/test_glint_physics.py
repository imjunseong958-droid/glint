"""Strict mathematical & Real2Sim invariant tests for GLINT-Physics (0003).

Verifies:
1. Zero-torch import discipline for `glint`, `glint.spec`, `glint.kpb2` (including `PHYSICS_CATALOG`).
2. Exact FP64 adjointness `<y, L_obs x> == <L_obs^T y, x>` (`< 1e-12`) for ALL `ObservationOperator`
   implementations: `OpticalEwaOperator`, `BlockAverageSensorOperator` (IR thermography + PSF),
   `PointProbeOperator` (tactile/acoustic), `ForceTorqueOperator` (6-axis F/T), `LidarRayOperator`,
   `LinearMatrixOperator`, and `CompositeSensorOperator`.
3. Algebraic equivalence of `DualWoodburySolver` (direct FP64 Cholesky vs matrix-free FP64 PCG vs
   primal reference `H^{-1}`), exact Perturb-and-MAP Monte Carlo covariance `Cov(eps) == H^{-1}`,
   and nonlinear Gauss-Newton manifold retraction drift collapse.
4. Discrete de Rham exactness `||d1 @ d0||_inf == 0.0` of `ExteriorDiffusionOperator`.
5. Experiment 6 Chip IR Real2Sim benchmark (`32x32` heterogeneous Cu/Si chip observed via noisy
   4x downsampled `8x8` IR, `sigma = 0.08 C`):
   - Temperature RMSE `< 0.30 C` (and >4x lower than naive upsampling)
   - Peak temperature error `< 1.0 C`
   - Defect localization `<= 1.0` grid cell
   - Strict physical passivity `Q_posterior >= 0`
   - Certified PDE conservation residual `< 1e-10` (target `< 1e-13`)
6. SPDE-Matérn prior covariance (`(I + l^2 d0^T d0)^{-p}`) & matrix-free large-M PCG parity.
7. Multi-modal sensor fusion (`IR + PointProbe`) strictly improving RMSE over single modality.
8. Nonlinear material inversion (`invert_edge_conductivity`) recovering positive `k_edge > 0`
   via IFT Gauss-Newton Dual Woodbury with PDE residual `< 1e-10`.
9. `GEODE 0006` pluggable forward/adjoint solver callback parity (exact match to direct LU).
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch

from glint.benchmarks import benchmark_chip_ir_real2sim, benchmark_operator_adjoints
from glint.operators import (
    BlockAverageSensorOperator,
    CompositeSensorOperator,
    ForceTorqueOperator,
    LidarRayOperator,
    LinearMatrixOperator,
    OpticalEwaOperator,
    PointProbeOperator,
    verify_operator_adjoint,
)
from glint.physics_posterior import (
    ExteriorDiffusionOperator,
    PhysicsPosteriorEngine,
    make_chip_ir_real2sim_scene,
)
from glint.projector import LogRadianceCodec, MetricNyquistOrthogonalProjector
from glint.spec import GLINT_MODEL_VERSION, GlintPhysicsConfig
from glint.woodbury import DualWoodburySolver, solve_spd_cholesky


def test_zero_torch_spec_and_physics_catalog_import() -> None:
    """`glint`, `glint.spec`, and `glint.kpb2` (with all 15 PHYSICS_CATALOG entries) must remain zero-torch."""
    code = """
import sys
from glint import GLINT_MODEL_VERSION, GLINT_PHYSICS_MODES, GlintConfig, GlintPhysicsConfig, kpb2
assert 'torch' not in sys.modules
assert GLINT_MODEL_VERSION == '0003'
assert 'real2sim' in GLINT_PHYSICS_MODES
assert len(kpb2.CATALOG) == 31
assert len(kpb2.PHYSICS_CATALOG) == 15
assert len(kpb2.ALL_CATALOG) == 46
cfg = GlintPhysicsConfig()
assert GlintPhysicsConfig.from_dict(cfg.to_dict()) == cfg
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_all_observation_operators_exact_adjointness() -> None:
    """Every physical & optical ObservationOperator must satisfy `<y, J x> == <J^T y, x>` to `< 1e-12` (FP64)."""
    # Physical sensor suite
    phys_errs = benchmark_operator_adjoints()
    for name, err in phys_errs.items():
        assert err < 1e-12, f"{name} adjoint error too large: {err:.3e}"

    # Linear matrix operator
    gen = torch.Generator().manual_seed(9)
    lin = LinearMatrixOperator(torch.randn((12, 40), generator=gen, dtype=torch.float64), sigma_obs=0.2)
    assert verify_operator_adjoint(lin, seed=6) < 1e-12

    # 1D/scalar LiDAR & direct-index PointProbe
    probe_idx = PointProbeOperator(64, torch.tensor([0, 7, 19, 31, 63]), modality="acoustic_mic")
    assert verify_operator_adjoint(probe_idx, seed=7) < 1e-12
    lidar_1ch = LidarRayOperator(20, torch.tensor([[1, 2], [5, 6], [10, 11]]), channels=1)
    assert verify_operator_adjoint(lidar_1ch, seed=8) < 1e-12

    # Optical EWA operator adapter (FP64 precision check)
    proj = MetricNyquistOrthogonalProjector(radius=2, lock_stiffness=500.0)
    h, w = 16, 16
    prec = torch.full((1, 1, h, w), 10.0, dtype=torch.float64)
    aniso = torch.zeros((1, 3, h, w), dtype=torch.float64)
    aniso[:, 0] = 0.22
    aniso[:, 2] = 1.0
    gates = proj.build_gates(prec, aniso, (h, w), 1, torch.device("cpu"), torch.float64, preserve_threshold=5.0)
    u0 = LogRadianceCodec.encode(torch.full((1, 3, h, w), 2.5, dtype=torch.float64))
    opt_op = OpticalEwaOperator(proj, gates, (1, 3, h, w))
    assert verify_operator_adjoint(opt_op, u=u0, seed=10, dtype=torch.float64) < 1e-12


def test_dual_woodbury_exact_algebraic_parity_covariance_and_gn_retraction() -> None:
    """Verify Dual Woodbury direct Cholesky == matrix-free PCG == Primal H^{-1}, Cov(eps)==H^{-1}, and GN retraction."""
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


def test_experiment6_chip_ir_real2sim_passivity_localization_and_pde_conservation() -> None:
    """Experiment 6: 32x32 Cu/Si chip hidden hotspot inversion from 8x8 noisy IR camera."""
    scene = make_chip_ir_real2sim_scene(size=32, downsample=4, noise_std=0.08, seed=42)
    # Discrete exterior calculus de Rham exactness: ||d1 @ d0||_inf == 0 identically!
    assert scene["model"].verify_de_rham_exactness() == 0.0

    rep = benchmark_chip_ir_real2sim(size=32, downsample=4, noise_std=0.08)
    assert rep["physics_rmse_c"] < 0.30, f"RMSE too high: {rep}"
    assert rep["physics_rmse_c"] < rep["upsample_rmse_c"] * 0.35
    assert rep["physics_peak_err_c"] < 1.0, f"Peak error too high: {rep}"
    assert rep["physics_peak_err_c"] < rep["upsample_peak_err_c"] * 0.35
    assert rep["defect_loc_err_cells"] <= 1.0, f"Defect centroid loc error > 1 cell: {rep}"
    assert rep["hotspot_peak_err_cells"] <= 1.0, f"Hotspot peak loc error > 1 cell: {rep}"
    assert rep["min_q_posterior"] >= 0.0, f"Passivity Q >= 0 violated: {rep}"
    assert rep["physics_pde_residual"] < 1e-10, f"PDE residual too large: {rep}"


def test_spde_matern_prior_matrix_free_parity_and_geode_callback_hook() -> None:
    """Verify SPDE-Matérn prior, matrix-free PCG parity vs direct Cholesky, and GEODE 0006 solver hook."""
    scene = make_chip_ir_real2sim_scene(size=16, downsample=4, noise_std=0.05, seed=7)
    model = scene["model"]
    ir_op = scene["ir_op"]
    f_nom = scene["f_nom"]
    y_obs = scene["y_obs"]

    # 1. SPDE-Matérn prior with strict passivity and PDE conservation
    cfg_spde = GlintPhysicsConfig(
        prior_kind="spde_matern",
        prior_corr_length=1.5,
        prior_spde_power=1,
        sigma_obs=0.05,
        sigma_prior=4.0,
        passivity_lower=0.0,
    )
    res_spde = PhysicsPosteriorEngine(cfg_spde).invert_source(model, ir_op, y_obs, f_nom)
    assert res_spde.pde_residual < 1e-12
    assert float(res_spde.q_posterior.min().item()) >= 0.0

    # 2. Direct Cholesky vs Matrix-Free PCG exact parity (unconstrained isotropic prior)
    cfg_dir = GlintPhysicsConfig(
        prior_kind="isotropic",
        sigma_obs=0.05,
        sigma_prior=3.0,
        passivity_lower=None,
        direct_schur_max_dim=1024,
    )
    cfg_mf = GlintPhysicsConfig(
        prior_kind="isotropic",
        sigma_obs=0.05,
        sigma_prior=3.0,
        passivity_lower=None,
        direct_schur_max_dim=0,  # Force matrix-free PCG path!
        cg_iters=64,
        cg_tol=1e-12,
    )
    res_dir = PhysicsPosteriorEngine(cfg_dir).invert_source(model, ir_op, y_obs, f_nom)
    res_mf = PhysicsPosteriorEngine(cfg_mf).invert_source(model, ir_op, y_obs, f_nom)
    assert res_dir.solver_mode == "direct_cholesky"
    assert res_mf.solver_mode == "matrix_free_pcg"
    assert torch.allclose(res_dir.q_posterior, res_mf.q_posterior, atol=1e-7, rtol=1e-6)
    assert torch.allclose(res_dir.u_posterior, res_mf.u_posterior, atol=1e-7, rtol=1e-6)
    assert res_mf.pde_residual < 1e-12

    # 3. Pluggable GEODE 0006 solver callback produces bit-identical posterior
    calls = {"n": 0}

    def geode_like_solver(rhs: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        return model.solve_forward(rhs)

    model_hooked = ExteriorDiffusionOperator(
        scene["grid_hw"],
        scene["k_node"],
        robin_h=0.08,
        solve_callback=geode_like_solver,
    )
    res_hooked = PhysicsPosteriorEngine(cfg_dir).invert_source(model_hooked, ir_op, y_obs, f_nom)
    assert calls["n"] >= 2
    assert torch.allclose(res_hooked.u_posterior, res_dir.u_posterior, atol=1e-10)
    assert res_hooked.pde_residual < 1e-12


def test_multimodal_sensor_fusion_beats_single_sensor() -> None:
    """Fusing coarse IR + sparse point thermocouples via CompositeSensorOperator reduces RMSE and uncertainty."""
    scene = make_chip_ir_real2sim_scene(size=24, downsample=4, noise_std=0.10, seed=11)
    model = scene["model"]
    u_true = scene["u_true"]
    f_nom = scene["f_nom"]
    ir_op = scene["ir_op"]

    # Add 16 high-precision thermocouple probes across the die (including near hotspot)
    rng = np.random.default_rng(123)
    ys = np.linspace(3.0, 20.0, 4)
    xs = np.linspace(3.0, 20.0, 4)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    coords = torch.from_numpy(np.stack([gy.reshape(-1), gx.reshape(-1)], axis=-1))
    probe_op = PointProbeOperator.from_grid_coords(
        scene["grid_hw"], coords, sigma_obs=0.02, modality="tactile_array"
    )
    y_probe = probe_op.forward(u_true) + torch.from_numpy(rng.normal(0.0, 0.02, size=(probe_op.obs_dim,)))

    comp_op = CompositeSensorOperator([ir_op, probe_op])
    y_joint = torch.cat([scene["y_obs"], y_probe], dim=0)

    cfg = GlintPhysicsConfig(
        modality="composite",
        prior_kind="irls_sparse",
        sigma_prior=4.0,
        passivity_lower=0.0,
        irls_iters=3,
    )
    engine = PhysicsPosteriorEngine(cfg)
    res_ir_only = engine.invert_source(model, ir_op, scene["y_obs"], f_nom)
    res_joint = engine.invert_source(model, comp_op, y_joint, f_nom)

    rmse_ir = float(torch.sqrt(torch.mean((res_ir_only.u_posterior - u_true) ** 2)).item())
    rmse_joint = float(torch.sqrt(torch.mean((res_joint.u_posterior - u_true) ** 2)).item())
    assert rmse_joint < rmse_ir
    assert float(res_joint.confidence.mean().item()) >= float(res_ir_only.confidence.mean().item())
    assert res_joint.pde_residual < 1e-12
    assert float(res_joint.q_posterior.min().item()) >= 0.0


def test_nonlinear_material_conductivity_inversion_gauss_newton() -> None:
    """IFT Gauss-Newton Physics-Metric Dual Woodbury recovers hidden conductivity anomaly with k > 0 & PDE res < 1e-10."""
    ny, nx = 12, 12
    base_model = ExteriorDiffusionOperator((ny, nx), 1.0, robin_h=0.05)
    n_edges = base_model.star1.size
    k_init = torch.ones((n_edges,), dtype=torch.float64)

    # True conductivity has a high-conductivity bridge (3.0x) in the central band.
    k_true = k_init.clone()
    nh = ny * (nx - 1)
    for y in range(4, 8):
        for x in range(3, 8):
            k_true[y * (nx - 1) + x] = 3.0
    for y in range(4, 7):
        for x in range(3, 9):
            k_true[nh + y * nx + x] = 3.0

    # Non-uniform forcing so temperature gradients illuminate the conductivity field
    yy, xx = np.mgrid[0:ny, 0:nx]
    f_nom = torch.from_numpy((2.0 * np.exp(-((yy - 2.0) ** 2 + (xx - 2.0) ** 2) / 6.0) + 0.05 * 20.0).reshape(-1))
    true_model = base_model.with_edge_conductivity(k_true)
    u_true = true_model.solve_forward(f_nom)
    u_init = base_model.solve_forward(f_nom)

    # Observe via 2x downsampled IR camera (6x6 = 36 sensors)
    obs_op = BlockAverageSensorOperator((ny, nx), stride_hw=2, sigma_obs=0.01)
    y_obs = obs_op.forward(u_true)

    engine = PhysicsPosteriorEngine(GlintPhysicsConfig(gn_steps=5))
    res = engine.invert_edge_conductivity(
        base_model,
        obs_op,
        y_obs,
        f_nom,
        k_init,
        bounds=(0.1, 20.0),
        sigma_log_prior=1.0,
        gn_steps=5,
    )

    obs_err_init = float(torch.sqrt(torch.mean((obs_op.forward(u_init) - y_obs) ** 2)).item())
    state_err_init = float(torch.sqrt(torch.mean((u_init - u_true) ** 2)).item())
    state_err_post = float(torch.sqrt(torch.mean((res.u_posterior - u_true) ** 2)).item())
    assert float(res.theta_posterior.min().item()) >= 0.1
    assert res.pde_residual < 1e-12
    assert res.obs_residual < obs_err_init * 0.25
    assert state_err_post < state_err_init * 0.40


def test_optical_ewa_operator_fd_jacobian_and_single_fisher_weight() -> None:
    """Verify OpticalEwaOperator satisfies J = d forward / du via FD and does not double-weight W_obs."""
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
    from glint.woodbury import solve_spd_pcg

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


def test_spde_matern_passivity_preserves_covariance_and_matrix_free_kkt_parity() -> None:
    """SPDE-Matérn + passivity_lower=0.0 must preserve W_spde (KKT optimal) on both direct and matrix-free paths."""
    scene = make_chip_ir_real2sim_scene(size=12, downsample=4, noise_std=0.05, seed=7)
    model = scene["model"]
    ir_op = scene["ir_op"]
    f_nom = scene["f_nom"]
    y_obs = scene["y_obs"]

    cfg_spde = GlintPhysicsConfig(
        prior_kind="spde_matern",
        prior_corr_length=2.0,
        prior_spde_power=1,
        sigma_obs=0.05,
        sigma_prior=4.0,
        passivity_lower=0.0,
        active_set_iters=16,
    )
    cfg_iso = GlintPhysicsConfig(
        prior_kind="isotropic",
        sigma_obs=0.05,
        sigma_prior=4.0,
        passivity_lower=0.0,
        active_set_iters=16,
    )
    res_spde = PhysicsPosteriorEngine(cfg_spde).invert_source(model, ir_op, y_obs, f_nom)
    res_iso = PhysicsPosteriorEngine(cfg_iso).invert_source(model, ir_op, y_obs, f_nom)

    assert float(res_spde.q_posterior.min().item()) >= 0.0
    assert res_spde.pde_residual < 1e-12
    # Must NOT have silently collapsed to diagonal isotropic solution!
    assert not torch.allclose(res_spde.q_posterior, res_iso.q_posterior, atol=1e-3, rtol=1e-2)

    # SPDE-Matérn posterior source must be spatially smoother (lower normalized Dirichlet energy ||d0 q||^2 / ||q||^2).
    q_s_np = res_spde.q_posterior.to(torch.float64).numpy()
    q_i_np = res_iso.q_posterior.to(torch.float64).numpy()
    e_spde = float(np.sum((model.d0 @ q_s_np) ** 2) / max(np.sum(q_s_np**2), 1e-12))
    e_iso = float(np.sum((model.d0 @ q_i_np) ** 2) / max(np.sum(q_i_np**2), 1e-12))
    assert e_spde < e_iso

    # Directly verify exact SPDE-Matérn KKT optimality: grad J(q) = G^T R^{-1} (G q - r) + W_spde^{-1} q.
    g_mat = PhysicsPosteriorEngine._assemble_green_rows(model, ir_op, device=y_obs.device, dtype=torch.float64)
    r_obs = y_obs.to(torch.float64) - ir_op.forward(scene["u_nom"]).to(torch.float64)
    r_inv = ir_op.fisher_weight(scene["u_nom"]).to(torch.float64)
    q64 = res_spde.q_posterior.to(torch.float64)
    grad = g_mat.T @ (r_inv * (g_mat @ q64 - r_obs)) + model.apply_spde_precision(
        q64, corr_length=cfg_spde.prior_corr_length, power=cfg_spde.prior_spde_power, scale_var=cfg_spde.sigma_prior**2
    )
    interior = q64 > 1e-8
    clamped = q64 <= 1e-12
    assert bool(interior.any()) and bool(clamped.any())
    assert float(grad[interior].abs().max().item()) < 1e-7
    assert float(grad[clamped].min().item()) >= -1e-7

    # Matrix-free PCG path must match direct Cholesky for BOTH SPDE+passivity and IRLS+passivity!
    cfg_spde_mf = GlintPhysicsConfig(
        prior_kind="spde_matern",
        prior_corr_length=2.0,
        prior_spde_power=1,
        sigma_obs=0.05,
        sigma_prior=4.0,
        passivity_lower=0.0,
        active_set_iters=16,
        direct_schur_max_dim=0,
        cg_iters=64,
        cg_tol=1e-12,
    )
    res_spde_mf = PhysicsPosteriorEngine(cfg_spde_mf).invert_source(model, ir_op, y_obs, f_nom)
    assert res_spde_mf.solver_mode == "matrix_free_pcg"
    assert torch.allclose(res_spde_mf.q_posterior, res_spde.q_posterior, atol=1e-5, rtol=1e-4)
    assert torch.allclose(res_spde_mf.u_posterior, res_spde.u_posterior, atol=1e-5, rtol=1e-4)

    cfg_irls_dir = GlintPhysicsConfig(
        prior_kind="irls_sparse",
        sigma_obs=0.05,
        sigma_prior=4.0,
        passivity_lower=0.0,
        irls_iters=2,
        active_set_iters=12,
    )
    cfg_irls_mf = GlintPhysicsConfig(
        prior_kind="irls_sparse",
        sigma_obs=0.05,
        sigma_prior=4.0,
        passivity_lower=0.0,
        irls_iters=2,
        active_set_iters=12,
        direct_schur_max_dim=0,
        cg_iters=64,
        cg_tol=1e-12,
    )
    res_irls_dir = PhysicsPosteriorEngine(cfg_irls_dir).invert_source(model, ir_op, y_obs, f_nom)
    res_irls_mf = PhysicsPosteriorEngine(cfg_irls_mf).invert_source(model, ir_op, y_obs, f_nom)
    assert res_irls_mf.solver_mode == "matrix_free_pcg"
    assert torch.allclose(res_irls_mf.q_posterior, res_irls_dir.q_posterior, atol=1e-5, rtol=1e-4)
    assert torch.allclose(res_irls_mf.u_posterior, res_irls_dir.u_posterior, atol=1e-5, rtol=1e-4)


def test_posterior_state_variance_calibration_direct_and_matrix_free() -> None:
    """Verify u_uncertainty == diag(K^{-1} Cov(q|y) K^{-T}) ("state units squared") on direct and PCG paths."""
    ny, nx = 8, 8
    n = ny * nx
    model = ExteriorDiffusionOperator((ny, nx), 1.5, robin_h=0.1, dx=1.0)
    ir_op = BlockAverageSensorOperator((ny, nx), stride_hw=2, sigma_obs=0.1)
    f_nom = torch.full((n,), 2.0, dtype=torch.float64)
    u_nom = model.solve_forward(f_nom)
    y_obs = ir_op.forward(u_nom) + 0.1

    k_dense = torch.from_numpy(model.k_csc.toarray()).to(torch.float64)
    k_inv = torch.linalg.inv(k_dense)
    g_mat = PhysicsPosteriorEngine._assemble_green_rows(model, ir_op, device=torch.device("cpu"), dtype=torch.float64)
    r_inv = ir_op.fisher_weight(u_nom).to(torch.float64)

    for prior_kind in ("isotropic", "spde_matern"):
        cfg_dir = GlintPhysicsConfig(
            prior_kind=prior_kind,
            prior_corr_length=1.5,
            prior_spde_power=1,
            sigma_obs=0.1,
            sigma_prior=2.5,
            passivity_lower=None,
            direct_schur_max_dim=1024,
        )
        res_dir = PhysicsPosteriorEngine(cfg_dir).invert_source(model, ir_op, y_obs, f_nom, u_nom=u_nom)

        if prior_kind == "isotropic":
            q_prec = torch.eye(n, dtype=torch.float64) / (cfg_dir.sigma_prior**2)
        else:
            q_prec = torch.from_numpy(
                model.spde_precision_csc(
                    corr_length=cfg_dir.prior_corr_length,
                    power=cfg_dir.prior_spde_power,
                    scale_var=cfg_dir.sigma_prior**2,
                ).toarray()
            ).to(torch.float64)
        h_q = q_prec + g_mat.T @ torch.diag(r_inv) @ g_mat
        cov_q_exact = torch.linalg.inv(h_q)
        cov_u_exact = k_inv @ cov_q_exact @ k_inv.T
        var_u_exact = torch.diag(cov_u_exact)

        # Direct Schur variance must match exact analytical diag(K^{-1} Cov(q|y) K^{-T}) to machine precision!
        assert torch.allclose(res_dir.u_uncertainty, var_u_exact, atol=1e-10, rtol=1e-9)

        # Matrix-free PCG variance estimator must closely track exact variance and emit non-constant confidence!
        cfg_mf = GlintPhysicsConfig(
            prior_kind=prior_kind,
            prior_corr_length=1.5,
            prior_spde_power=1,
            sigma_obs=0.1,
            sigma_prior=2.5,
            passivity_lower=None,
            direct_schur_max_dim=0,
            cg_iters=64,
            cg_tol=1e-12,
        )
        res_mf = PhysicsPosteriorEngine(cfg_mf).invert_source(model, ir_op, y_obs, f_nom, u_nom=u_nom)
        assert res_mf.solver_mode == "matrix_free_pcg"
        mean_exact = float(var_u_exact.mean().item())
        mean_mf = float(res_mf.u_uncertainty.mean().item())
        assert abs(mean_mf - mean_exact) <= 0.25 * mean_exact
        assert float(res_mf.confidence.std().item()) > 1e-4

    # Adding a second sensor must monotonically reduce (or preserve) exact posterior state variance everywhere!
    probe = PointProbeOperator(n, torch.tensor([9, 18, 27, 36, 45, 54]), sigma_obs=0.05)
    comp = CompositeSensorOperator([ir_op, probe])
    y_comp = torch.cat([y_obs, probe.forward(u_nom)], dim=0)
    cfg_iso = GlintPhysicsConfig(prior_kind="isotropic", sigma_obs=0.1, sigma_prior=2.5, passivity_lower=None)
    res_single = PhysicsPosteriorEngine(cfg_iso).invert_source(model, ir_op, y_obs, f_nom, u_nom=u_nom)
    res_joint = PhysicsPosteriorEngine(cfg_iso).invert_source(model, comp, y_comp, f_nom, u_nom=u_nom)
    assert bool((res_joint.u_uncertainty <= res_single.u_uncertainty + 1e-10).all())
    assert float(res_joint.u_uncertainty.mean().item()) < float(res_single.u_uncertainty.mean().item())

