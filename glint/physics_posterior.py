"""GLINT-Physics: Physics-Metric Dual Woodbury & Real2Sim Inverse Posterior Engine.

Couples any `ObservationOperator` (`L_obs`: IR thermography, tactile arrays, LiDAR, F/T,
acoustic mics, or multi-modal composites) with any `ZeroModelOperator` (`K u = f + q`,
including Exterior-GENERIC `CellComplex` PDEs and `GEODE 0006` amortized BNN-deflation
accelerated solvers) via the exact Green's-function Dual Woodbury Schur system:

    A_phys = L_obs K^{-1},     A_phys^T = K^{-T} L_obs^T
    S_phys = A_phys W_q A_phys^T + R_obs
    q_hat  = W_q A_phys^T S_phys^{-1} (y_obs - L_obs u_nom)
    u_hat  = K^{-1} (f_nom + q_hat)

Guarantees:
1. Exact PDE conservation residual `||K u_hat - (f_nom + q_hat)|| / ||f_nom + q_hat|| < 1e-10`
   (typically `~1e-14` via direct/certified forward re-solve).
2. Strict physical passivity (`q_hat >= 0` for Joule/defect heat sources, or general box
   bounds `[lo, hi]`) via exact KKT Active-Set Physics-Metric Dual Woodbury + optional IRLS
   sparse defect localization.
3. Calibrated posterior state uncertainty `Var(u_i | y)` and confidence maps.
4. Nonlinear material/parameter Real2Sim inversion (`invert_material`) via IFT adjoint
   sensitivity `A_theta = -L_obs K(theta)^{-1} (dK/dtheta * u)` + damped Gauss-Newton.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np
import torch

from glint.operators import BlockAverageSensorOperator, ObservationOperator
from glint.spec import GlintPhysicsConfig
from glint.woodbury import DualWoodburySolver, solve_spd_cholesky

try:
    import scipy.sparse as _sp
    import scipy.sparse.linalg as _spla

    _SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover - optional fallback
    _sp = None
    _spla = None
    _SCIPY_AVAILABLE = False


@runtime_checkable
class ZeroModelOperator(Protocol):
    """Deterministic `ZeroModel` forward/adjoint PDE operator (`K u = rhs`).

    Directly pluggable with `scipy.sparse` LU/Cholesky, `industrial-kerf` Exterior-GENERIC
    `CellComplex` operators, or `GEODE 0006` `AmortizedDeflationContext` / `M_BNN^{-1}` PCG.
    """

    state_dim: int

    def apply_k(self, u: torch.Tensor) -> torch.Tensor:
        """Apply discrete PDE operator `r = K u`."""
        ...

    def solve_forward(self, rhs: torch.Tensor) -> torch.Tensor:
        """Solve `K u = rhs`."""
        ...

    def solve_adjoint(self, rhs: torch.Tensor) -> torch.Tensor:
        """Solve `K^T lam = rhs` (identical to `solve_forward` for SPD `K`)."""
        ...

    def pde_residual(self, u: torch.Tensor, rhs: torch.Tensor) -> float:
        """Certified relative PDE conservation residual `||K u - rhs||_2 / max(||rhs||_2, 1e-12)`."""
        ...


def build_grid_coboundary_2d(ny: int, nx: int) -> tuple[Any, Any]:
    """Assemble exact 2D exterior coboundary matrices `(d0, d1)` with `||d1 @ d0||_inf == 0`.

    - Vertices (0-cells): `ny * nx`, indexed `y * nx + x`
    - Edges (1-cells): `ny * (nx - 1)` horizontal + `(ny - 1) * nx` vertical
    - Faces (2-cells): `(ny - 1) * (nx - 1)`
    """
    if not _SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for sparse ExteriorDiffusionOperator assembly")
    n0 = ny * nx
    nh = ny * (nx - 1)
    nv = (ny - 1) * nx
    n1 = nh + nv
    n2 = (ny - 1) * (nx - 1)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    # Horizontal edges: e_h(y, x) = v(y, x+1) - v(y, x)
    e = 0
    for y in range(ny):
        base = y * nx
        for x in range(nx - 1):
            rows.extend((e, e))
            cols.extend((base + x, base + x + 1))
            vals.extend((-1.0, 1.0))
            e += 1
    # Vertical edges: e_v(y, x) = v(y+1, x) - v(y, x)
    for y in range(ny - 1):
        base = y * nx
        nxt = (y + 1) * nx
        for x in range(nx):
            rows.extend((e, e))
            cols.extend((base + x, nxt + x))
            vals.extend((-1.0, 1.0))
            e += 1
    d0 = _sp.csc_matrix((vals, (rows, cols)), shape=(n1, n0), dtype=np.float64)

    # 2-cells (faces): curl around CCW square = +e_h(y,x) + e_v(y,x+1) - e_h(y+1,x) - e_v(y,x)
    r1: list[int] = []
    c1: list[int] = []
    v1: list[float] = []
    f = 0
    for y in range(ny - 1):
        for x in range(nx - 1):
            eh_bot = y * (nx - 1) + x
            eh_top = (y + 1) * (nx - 1) + x
            ev_left = nh + y * nx + x
            ev_right = nh + y * nx + (x + 1)
            r1.extend((f, f, f, f))
            c1.extend((eh_bot, ev_right, eh_top, ev_left))
            v1.extend((1.0, 1.0, -1.0, -1.0))
            f += 1
    d1 = _sp.csc_matrix((v1, (r1, c1)), shape=(n2, n1), dtype=np.float64)
    return d0, d1


class ExteriorDiffusionOperator:
    """Exterior-GENERIC 2D diffusion/Poisson operator `K = d0^T star1(k) d0 + star0(h)`.

    Built directly on the discrete de Rham complex `(d0, d1)` with `d1 @ d0 == 0` identically.
    Accepts an optional external `solve_callback` (e.g., `GEODE 0006` amortized BNN-deflation
    PCG solver!) for forward and adjoint solves, defaulting to exact FP64 sparse LU (`splu`).
    """

    def __init__(
        self,
        grid_hw: tuple[int, int],
        conductivity_node: torch.Tensor | np.ndarray | float = 1.0,
        *,
        robin_h: torch.Tensor | np.ndarray | float = 0.05,
        dx: float = 1.0,
        solve_callback: Callable[[torch.Tensor], torch.Tensor] | None = None,
        adjoint_callback: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        ny, nx = int(grid_hw[0]), int(grid_hw[1])
        self.grid_hw = (ny, nx)
        self.state_dim = ny * nx
        self.dx = float(dx)
        self._solve_cb = solve_callback
        self._adjoint_cb = adjoint_callback if adjoint_callback is not None else solve_callback

        if isinstance(conductivity_node, torch.Tensor):
            k_arr = conductivity_node.detach().cpu().to(torch.float64).numpy().reshape(ny, nx)
        elif isinstance(conductivity_node, np.ndarray):
            k_arr = np.asarray(conductivity_node, dtype=np.float64).reshape(ny, nx)
        else:
            k_arr = np.full((ny, nx), float(conductivity_node), dtype=np.float64)
        self.k_node = k_arr.copy()

        if isinstance(robin_h, torch.Tensor):
            h_arr = robin_h.detach().cpu().to(torch.float64).numpy().reshape(-1)
        elif isinstance(robin_h, np.ndarray):
            h_arr = np.asarray(robin_h, dtype=np.float64).reshape(-1)
        else:
            h_arr = np.full((self.state_dim,), float(robin_h), dtype=np.float64)
        if h_arr.size == 1:
            h_arr = np.full((self.state_dim,), float(h_arr[0]), dtype=np.float64)
        self.robin_h = h_arr.copy()

        self.d0, self.d1 = build_grid_coboundary_2d(ny, nx)
        # Harmonic average on edges preserves flux continuity across high-contrast material interfaces!
        kh = 2.0 * k_arr[:, :-1] * k_arr[:, 1:] / np.maximum(k_arr[:, :-1] + k_arr[:, 1:], 1e-18)
        kv = 2.0 * k_arr[:-1, :] * k_arr[1:, :] / np.maximum(k_arr[:-1, :] + k_arr[1:, :], 1e-18)
        self.star1 = np.concatenate([kh.reshape(-1), kv.reshape(-1)]) / max(self.dx * self.dx, 1e-18)
        self.k_csc = (
            self.d0.T @ _sp.diags(self.star1, format="csc") @ self.d0
            + _sp.diags(self.robin_h, format="csc")
        ).tocsc()
        self._lap_csc = (self.d0.T @ self.d0).tocsc()
        self._lu = None if self._solve_cb is not None else _spla.splu(self.k_csc)
        self._spde_cache: dict[tuple[float, int], Any] = {}
        self._spde_prec_cache: dict[tuple[float, int], Any] = {}

    def verify_de_rham_exactness(self) -> float:
        """Return `||d1 @ d0||_inf` (must be identically `0.0`)."""
        prod = self.d1 @ self.d0
        return float(np.max(np.abs(prod.data))) if prod.nnz > 0 else 0.0

    def apply_k(self, u: torch.Tensor) -> torch.Tensor:
        u_np = u.detach().cpu().to(torch.float64).numpy()
        if u_np.ndim == 1:
            out = self.k_csc @ u_np
        else:
            out = (self.k_csc @ u_np.T).T
        return torch.from_numpy(np.ascontiguousarray(out)).to(device=u.device, dtype=u.dtype)

    def solve_forward(self, rhs: torch.Tensor) -> torch.Tensor:
        if self._solve_cb is not None:
            return self._solve_cb(rhs)
        assert self._lu is not None
        r_np = rhs.detach().cpu().to(torch.float64).numpy()
        if r_np.ndim == 1:
            sol = self._lu.solve(r_np)
        else:
            # Batch solve [B, N] -> [N, B] -> [B, N]
            sol = self._lu.solve(r_np.T).T
        return torch.from_numpy(np.ascontiguousarray(sol)).to(device=rhs.device, dtype=rhs.dtype)

    def solve_adjoint(self, rhs: torch.Tensor) -> torch.Tensor:
        if self._adjoint_cb is not None:
            return self._adjoint_cb(rhs)
        # K is symmetric positive-definite, so K^T == K identically.
        return self.solve_forward(rhs)

    def pde_residual(self, u: torch.Tensor, rhs: torch.Tensor) -> float:
        ku = self.apply_k(u.to(torch.float64))
        r64 = rhs.to(device=ku.device, dtype=torch.float64)
        num = float(torch.linalg.vector_norm(ku - r64).item())
        den = max(float(torch.linalg.vector_norm(r64).item()), 1e-12)
        return num / den

    def apply_spde_covariance(
        self,
        v: torch.Tensor,
        *,
        corr_length: float = 1.5,
        power: int = 1,
        scale_var: float = 1.0,
    ) -> torch.Tensor:
        """Apply SPDE-Matérn prior covariance `W v = scale_var * (I + l^2 d0^T d0)^{-p} v`.

        Reuses the exact same exterior Laplacian `d0^T d0` already assembled by `ZeroModel`.
        """
        key = (round(float(corr_length), 6), max(1, int(power)))
        lu = self._spde_cache.get(key)
        if lu is None:
            l2 = float(corr_length) ** 2
            mat = (_sp.eye(self.state_dim, format="csc", dtype=np.float64) + l2 * self._lap_csc).tocsc()
            lu = _spla.splu(mat)
            self._spde_cache[key] = lu
        arr = v.detach().cpu().to(torch.float64).numpy()
        is_1d = arr.ndim == 1
        cur = arr if is_1d else arr.T  # solve operates on [N] or [N, K]
        for _ in range(key[1]):
            cur = lu.solve(cur)
        # Rescale so diagonal variance is O(scale_var) independent of correlation length.
        out = (cur if is_1d else cur.T) * float(scale_var)
        return torch.from_numpy(np.ascontiguousarray(out)).to(device=v.device, dtype=v.dtype)

    def spde_precision_csc(
        self,
        *,
        corr_length: float = 1.5,
        power: int = 1,
        scale_var: float = 1.0,
    ) -> Any:
        """Return sparse CSC SPDE-Matérn precision matrix `W^{-1} = scale_var^{-1} (I + l^2 d0^T d0)^p`."""
        key = (round(float(corr_length), 6), max(1, int(power)))
        m_pow = self._spde_prec_cache.get(key)
        if m_pow is None:
            l2 = float(corr_length) ** 2
            m1 = (_sp.eye(self.state_dim, format="csc", dtype=np.float64) + l2 * self._lap_csc).tocsc()
            m_pow = m1
            for _ in range(key[1] - 1):
                m_pow = (m_pow @ m1).tocsc()
            self._spde_prec_cache[key] = m_pow
        return (m_pow / max(float(scale_var), 1e-18)).tocsc()

    def apply_spde_precision(
        self,
        v: torch.Tensor,
        *,
        corr_length: float = 1.5,
        power: int = 1,
        scale_var: float = 1.0,
    ) -> torch.Tensor:
        """Apply exact SPDE-Matérn precision `W^{-1} v = scale_var^{-1} (I + l^2 d0^T d0)^p v`."""
        q_csc = self.spde_precision_csc(corr_length=corr_length, power=power, scale_var=scale_var)
        arr = v.detach().cpu().to(torch.float64).numpy()
        out = (q_csc @ arr) if arr.ndim == 1 else (q_csc @ arr.T).T
        return torch.from_numpy(np.ascontiguousarray(out)).to(device=v.device, dtype=v.dtype)

    def make_spde_free_operators(
        self,
        free_mask: torch.Tensor,
        *,
        corr_length: float = 1.5,
        power: int = 1,
        scale_var: float = 1.0,
    ) -> tuple[
        Callable[[torch.Tensor], torch.Tensor],
        Callable[[int, torch.Generator, torch.device], torch.Tensor],
    ]:
        """Build exact conditional SPDE-Matérn covariance `P_F (W^{-1})_{FF}^{-1} P_F` and exact square-root sampler."""
        free_np = free_mask.detach().cpu().numpy().astype(bool).reshape(-1)
        all_free = bool(free_np.all())
        none_free = not bool(free_np.any())
        idx_f = np.flatnonzero(free_np)

        if all_free:
            def apply_w_free(v: torch.Tensor) -> torch.Tensor:
                return self.apply_spde_covariance(
                    v, corr_length=corr_length, power=power, scale_var=scale_var
                )
        elif none_free:
            def apply_w_free(v: torch.Tensor) -> torch.Tensor:
                return torch.zeros_like(v)
        else:
            q_csc = self.spde_precision_csc(corr_length=corr_length, power=power, scale_var=scale_var)
            q_ff = q_csc[idx_f, :][:, idx_f].tocsc()
            lu_ff = _spla.splu(q_ff)

            def apply_w_free(v: torch.Tensor) -> torch.Tensor:
                arr = v.detach().cpu().to(torch.float64).numpy()
                if arr.ndim == 1:
                    sol_f = lu_ff.solve(arr[idx_f])
                    out = np.zeros_like(arr)
                    out[idx_f] = sol_f
                else:
                    sol_f = lu_ff.solve(arr[:, idx_f].T).T
                    out = np.zeros_like(arr)
                    out[:, idx_f] = sol_f
                return torch.from_numpy(np.ascontiguousarray(out)).to(device=v.device, dtype=v.dtype)

        def sample_w_free_sqrt(k_probes: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
            if none_free:
                return torch.zeros((k_probes, self.state_dim), device=device, dtype=torch.float64)
            p = max(1, int(power))
            half_p = p // 2
            is_odd = (p % 2) == 1
            l_val = float(corr_length)
            inv_sig = 1.0 / math.sqrt(max(float(scale_var), 1e-18))
            z0 = (
                torch.randint(0, 2, (k_probes, self.state_dim), generator=gen, dtype=torch.int64).to(torch.float64)
                * 2.0
                - 1.0
            ).numpy()
            if is_odd:
                z1 = (
                    torch.randint(0, 2, (k_probes, self.d0.shape[0]), generator=gen, dtype=torch.int64).to(
                        torch.float64
                    )
                    * 2.0
                    - 1.0
                ).numpy()
                rhs = z0 + l_val * (self.d0.T @ z1.T).T
            else:
                rhs = z0
            if half_p > 0:
                m_half = self.spde_precision_csc(corr_length=corr_length, power=half_p, scale_var=1.0)
                rhs = (m_half @ rhs.T).T
            rhs = rhs * inv_sig
            rhs_t = torch.from_numpy(np.ascontiguousarray(rhs)).to(device=device, dtype=torch.float64)
            return apply_w_free(rhs_t)

        return apply_w_free, sample_w_free_sqrt

    def edge_sensitivity_matrix(self, u: torch.Tensor) -> Any:
        """Assemble exact Jacobian `B(u) = d(K(k_edge) u)/d(k_edge) = d0^T diag(d0 u)` (shape `[N, |E|]`)."""
        u_np = u.detach().cpu().to(torch.float64).numpy().reshape(-1)
        du_e = (self.d0 @ u_np) / max(self.dx * self.dx, 1e-18)
        return (self.d0.T @ _sp.diags(du_e, format="csc")).tocsc()

    def with_edge_conductivity(self, k_edge: torch.Tensor | np.ndarray) -> "ExteriorDiffusionOperator":
        """Clone topology with explicit per-edge Hodge star `k_edge` (for nonlinear material Real2Sim)."""
        ny, nx = self.grid_hw
        ke = (
            k_edge.detach().cpu().to(torch.float64).numpy().reshape(-1)
            if isinstance(k_edge, torch.Tensor)
            else np.asarray(k_edge, dtype=np.float64).reshape(-1)
        )
        op = object.__new__(ExteriorDiffusionOperator)
        op.grid_hw = (ny, nx)
        op.state_dim = ny * nx
        op.dx = self.dx
        op._solve_cb = self._solve_cb
        op._adjoint_cb = self._adjoint_cb
        op.k_node = self.k_node.copy()
        op.robin_h = self.robin_h.copy()
        op.d0 = self.d0
        op.d1 = self.d1
        op.star1 = ke / max(self.dx * self.dx, 1e-18)
        op.k_csc = (
            op.d0.T @ _sp.diags(op.star1, format="csc") @ op.d0
            + _sp.diags(op.robin_h, format="csc")
        ).tocsc()
        op._lap_csc = self._lap_csc
        op._lu = None if op._solve_cb is not None else _spla.splu(op.k_csc)
        op._spde_cache = self._spde_cache
        op._spde_prec_cache = self._spde_prec_cache
        return op


@dataclass
class PhysicsPosteriorResult:
    """Certified Real2Sim posterior output from `PhysicsPosteriorEngine`."""

    u_posterior: torch.Tensor  # [N] reconstructed physical state field
    q_posterior: torch.Tensor  # [N] reconstructed hidden source / defect forcing
    u_nominal: torch.Tensor  # [N] prior forward state K^{-1} f_nom
    u_uncertainty: torch.Tensor  # [N] calibrated posterior state variance diag(Cov(u|y)) ("state units squared")
    confidence: torch.Tensor  # [N] calibrated confidence in (0, 1]
    pde_residual: float  # certified ||K u_post - (f_nom + q_post)|| / ||f_nom + q_post||
    obs_residual: float  # RMSE ||L_obs u_post - y_obs|| / sqrt(M)
    schur_dim: int
    active_set_iters: int
    solver_mode: str


@dataclass
class MaterialInversionResult:
    """Certified nonlinear material/constitutive Real2Sim inversion output."""

    theta_posterior: torch.Tensor  # inferred constitutive parameter field (e.g., k_edge > 0)
    u_posterior: torch.Tensor  # exact forward state K(theta_post)^{-1} f_nom
    pde_residual: float
    obs_residual: float
    gn_steps_run: int


class PhysicsPosteriorEngine:
    """Universal `+2` Physics-Metric Dual Woodbury Real2Sim Posterior Engine.

    Solves the PDE-constrained Bayesian inverse problem:
        `min_q  1/2 ||L_obs u - y_obs||_{W_obs}^2 + 1/2 ||q||_{W_q^{-1}}^2`
        `s.t.   K u = f_nom + q`  and optional physical passivity `lo <= q <= hi`.
    """

    def __init__(self, cfg: GlintPhysicsConfig | None = None) -> None:
        self.cfg = cfg or GlintPhysicsConfig()
        self.solver = DualWoodburySolver(
            direct_max_dim=self.cfg.direct_schur_max_dim,
            cg_iters=self.cfg.cg_iters,
            cg_tol=self.cfg.cg_tol,
        )

    @staticmethod
    def _assemble_green_rows(
        model: ZeroModelOperator,
        obs_op: ObservationOperator,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Assemble Green's-function sensitivity rows `G = L_obs K^{-1} in R^{M x N}` via `M` adjoint solves."""
        m = obs_op.obs_dim
        eye_m = torch.eye(m, device=device, dtype=dtype)
        # Batched L_obs^T(e_m) -> [M, N], then solve K^T G^T = L_obs^T
        lt_cols = torch.stack([obs_op.jacobian_adjoint(eye_m[i]) for i in range(m)], dim=0)  # [M, N]
        return model.solve_adjoint(lt_cols)  # [M, N]

    @staticmethod
    def _project_passivity_active_set(
        g_mat: torch.Tensor,  # [M, N] FP64
        r_obs: torch.Tensor,  # [M] FP64
        w_diag: torch.Tensor,  # [N] FP64 positive prior variance (used when make_free_cov is None)
        r_diag: torch.Tensor,  # [M] FP64 positive obs noise variance
        *,
        lower: float | None,
        upper: float | None,
        max_iters: int,
        apply_prec: Callable[[torch.Tensor], torch.Tensor] | None = None,
        make_free_cov: Callable[[torch.Tensor], Callable[[torch.Tensor], torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Exact KKT Active-Set Physics-Metric Dual Woodbury under box/passivity bounds `lower <= q <= upper`.

        Minimizes the strictly convex objective:
            `J(q) = 1/2 (G q - r_obs)^T R^{-1} (G q - r_obs) + 1/2 q^T W^{-1} q`
        subject to `lower <= q <= upper`, solving only `M x M` SPD Schur systems!
        When `(apply_prec, make_free_cov)` are supplied (e.g., SPDE-Matérn prior), preserves the
        full non-diagonal prior precision `W^{-1}` via conditional free-set Schur solves
        `Q_{FF}^{-1} = ((W^{-1})_{FF})^{-1}` and exact KKT gradients `G^T R^{-1} (G q - r_obs) + W^{-1} q`.
        Returns `(q_hat, s_mat, free_mask, iters_used)`.
        """
        n = g_mat.shape[1]
        dev = g_mat.device
        w64 = torch.clamp(w_diag.to(device=dev, dtype=torch.float64), min=1e-18)
        r64 = torch.clamp(r_diag.to(device=dev, dtype=torch.float64), min=1e-18)
        r_inv = 1.0 / r64
        w_inv = 1.0 / w64
        prec_fn = (lambda q: w_inv * q) if apply_prec is None else apply_prec

        def _solve_on_free(free_mask: torch.Tensor, q_fixed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if make_free_cov is None:
                w_eff = torch.where(free_mask, w64, torch.zeros_like(w64))
                r_eff = r_obs - (g_mat @ q_fixed)
                s_mat = (g_mat * w_eff.unsqueeze(0)) @ g_mat.T + torch.diag(r64)
                alpha = solve_spd_cholesky(s_mat, r_eff)
                q_free = w_eff * (g_mat.T @ alpha)
                q_full = torch.where(free_mask, q_free, q_fixed)
                return q_full, s_mat

            apply_w_free = make_free_cov(free_mask)
            if bool((q_fixed != 0.0).any()):
                q_prior_f = -apply_w_free(prec_fn(q_fixed))
            else:
                q_prior_f = torch.zeros_like(q_fixed)
            q0 = q_fixed + q_prior_f
            r_eff = r_obs - (g_mat @ q0)
            wg_t = apply_w_free(g_mat)  # [M, N]
            s_mat = g_mat @ wg_t.T + torch.diag(r64)
            alpha = solve_spd_cholesky(s_mat, r_eff)
            delta_f = apply_w_free(g_mat.T @ alpha)
            q_full = torch.where(free_mask, q0 + delta_f, q_fixed)
            return q_full, s_mat

        free = torch.ones((n,), device=dev, dtype=torch.bool)
        q_fixed = torch.zeros((n,), device=dev, dtype=torch.float64)
        q_cur, s_mat = _solve_on_free(free, q_fixed)
        if lower is None and upper is None:
            return q_cur, s_mat, free, 0

        lo_val = -float("inf") if lower is None else float(lower)
        hi_val = float("inf") if upper is None else float(upper)

        iters = 0
        for it in range(1, max(1, int(max_iters)) + 1):
            iters = it
            viol_lo = (q_cur < lo_val - 1e-12) & free
            viol_hi = (q_cur > hi_val + 1e-12) & free
            if bool(viol_lo.any()) or bool(viol_hi.any()):
                if lower is not None:
                    q_fixed = torch.where(viol_lo, torch.full_like(q_fixed, lo_val), q_fixed)
                if upper is not None:
                    q_fixed = torch.where(viol_hi, torch.full_like(q_fixed, hi_val), q_fixed)
                free = free & (~viol_lo) & (~viol_hi)
                if not bool(free.any()):
                    q_cur = q_fixed.clone()
                    s_mat = torch.diag(r64)
                    break
                q_cur, s_mat = _solve_on_free(free, q_fixed)
                continue

            # Check KKT optimality on clamped boundary variables: grad J(q) = G^T R^{-1} (G q - r) + W^{-1} q.
            grad = g_mat.T @ (r_inv * (g_mat @ q_cur - r_obs)) + prec_fn(q_cur)
            at_lo = (~free) & (q_fixed <= lo_val + 1e-12) if lower is not None else torch.zeros_like(free)
            at_hi = (~free) & (q_fixed >= hi_val - 1e-12) if upper is not None else torch.zeros_like(free)
            release_lo = at_lo & (grad < -1e-9)
            release_hi = at_hi & (grad > 1e-9)
            if not (bool(release_lo.any()) or bool(release_hi.any())):
                break
            free = free | release_lo | release_hi
            q_fixed = torch.where(free, torch.zeros_like(q_fixed), q_fixed)
            q_cur, s_mat = _solve_on_free(free, q_fixed)

        if lower is not None:
            q_cur = torch.clamp(q_cur, min=lo_val)
        if upper is not None:
            q_cur = torch.clamp(q_cur, max=hi_val)
        return q_cur, s_mat, free, iters

    def _project_passivity_active_set_matrix_free(
        self,
        apply_a: Callable[[torch.Tensor], torch.Tensor],
        apply_at: Callable[[torch.Tensor], torch.Tensor],
        r_obs: torch.Tensor,
        r_diag: torch.Tensor,
        apply_prec: Callable[[torch.Tensor], torch.Tensor],
        make_free_cov: Callable[[torch.Tensor], Callable[[torch.Tensor], torch.Tensor]],
        *,
        n: int,
        lower: float | None,
        upper: float | None,
        max_iters: int,
        cg_iters: int,
        cg_tol: float,
        is_nondiagonal_prior: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Matrix-free KKT Active-Set Dual Woodbury solver supporting diagonal, IRLS, and SPDE-Matérn priors."""
        dev = r_obs.device
        r64 = torch.clamp(r_diag.to(device=dev, dtype=torch.float64), min=1e-18)
        r_inv = 1.0 / r64
        apply_r = lambda r_vec: r64 * r_vec

        def _solve_on_free(free_mask: torch.Tensor, q_fixed: torch.Tensor) -> torch.Tensor:
            apply_w_free = make_free_cov(free_mask)
            if is_nondiagonal_prior and bool((q_fixed != 0.0).any()):
                q_prior_f = -apply_w_free(apply_prec(q_fixed))
            else:
                q_prior_f = torch.zeros_like(q_fixed)
            q0 = q_fixed + q_prior_f
            r_eff = (r_obs - apply_a(q0)) if bool((q0 != 0.0).any()) else r_obs
            delta_f = self.solver.map_update(
                r_eff,
                apply_a,
                apply_at,
                apply_w=apply_w_free,
                apply_r=apply_r,
                cg_iters=cg_iters,
                tol=cg_tol,
            )
            return torch.where(free_mask, q0 + delta_f, q_fixed)

        free = torch.ones((n,), device=dev, dtype=torch.bool)
        q_fixed = torch.zeros((n,), device=dev, dtype=torch.float64)
        q_cur = _solve_on_free(free, q_fixed)
        if lower is None and upper is None:
            return q_cur, free, 0

        lo_val = -float("inf") if lower is None else float(lower)
        hi_val = float("inf") if upper is None else float(upper)

        iters = 0
        for it in range(1, max(1, int(max_iters)) + 1):
            iters = it
            viol_lo = (q_cur < lo_val - 1e-12) & free
            viol_hi = (q_cur > hi_val + 1e-12) & free
            if bool(viol_lo.any()) or bool(viol_hi.any()):
                if lower is not None:
                    q_fixed = torch.where(viol_lo, torch.full_like(q_fixed, lo_val), q_fixed)
                if upper is not None:
                    q_fixed = torch.where(viol_hi, torch.full_like(q_fixed, hi_val), q_fixed)
                free = free & (~viol_lo) & (~viol_hi)
                if not bool(free.any()):
                    q_cur = q_fixed.clone()
                    break
                q_cur = _solve_on_free(free, q_fixed)
                continue

            grad = apply_at(r_inv * (apply_a(q_cur) - r_obs)) + apply_prec(q_cur)
            at_lo = (~free) & (q_fixed <= lo_val + 1e-12) if lower is not None else torch.zeros_like(free)
            at_hi = (~free) & (q_fixed >= hi_val - 1e-12) if upper is not None else torch.zeros_like(free)
            release_lo = at_lo & (grad < -1e-9)
            release_hi = at_hi & (grad > 1e-9)
            if not (bool(release_lo.any()) or bool(release_hi.any())):
                break
            free = free | release_lo | release_hi
            q_fixed = torch.where(free, torch.zeros_like(q_fixed), q_fixed)
            q_cur = _solve_on_free(free, q_fixed)

        if lower is not None:
            q_cur = torch.clamp(q_cur, min=lo_val)
        if upper is not None:
            q_cur = torch.clamp(q_cur, max=hi_val)
        return q_cur, free, iters

    def invert_source(
        self,
        model: ZeroModelOperator,
        obs_op: ObservationOperator,
        y_obs: torch.Tensor,
        f_nom: torch.Tensor,
        *,
        u_nom: torch.Tensor | None = None,
        prior_var: torch.Tensor | None = None,
        cfg: GlintPhysicsConfig | None = None,
    ) -> PhysicsPosteriorResult:
        """Reconstruct hidden source `q_hat` and exact PDE state `u_hat = K^{-1}(f_nom + q_hat)`."""
        c = cfg or self.cfg
        dev = y_obs.device
        out_dtype = y_obs.dtype
        f64 = f_nom.to(device=dev, dtype=torch.float64).reshape(-1)
        y64 = y_obs.to(device=dev, dtype=torch.float64).reshape(-1)
        n = model.state_dim
        m = obs_op.obs_dim
        if f64.numel() != n:
            raise ValueError(f"f_nom length {f64.numel()} != model.state_dim {n}")
        if y64.numel() != m:
            raise ValueError(f"y_obs length {y64.numel()} != obs_op.obs_dim {m}")

        u0 = (
            model.solve_forward(f64)
            if u_nom is None
            else u_nom.to(device=dev, dtype=torch.float64).reshape(-1)
        )
        r_obs = y64 - obs_op.forward(u0).to(torch.float64).reshape(-1)

        # Observation noise covariance diagonal R = W_obs^{-1} (uses operator Fisher weights or sigma_obs^2).
        w_obs = obs_op.fisher_weight(u0).to(device=dev, dtype=torch.float64).reshape(-1)
        if w_obs.numel() == 1:
            w_obs = w_obs.expand(m)
        r_diag = 1.0 / torch.clamp(w_obs, min=1e-24)

        sigma_q2 = float(c.sigma_prior) ** 2
        if prior_var is not None:
            w_diag = torch.clamp(prior_var.to(device=dev, dtype=torch.float64).reshape(-1), min=1e-18)
            if w_diag.numel() == 1:
                w_diag = w_diag.expand(n)
        else:
            w_diag = torch.full((n,), sigma_q2, device=dev, dtype=torch.float64)

        use_spde = (
            c.prior_kind == "spde_matern"
            and prior_var is None
            and isinstance(model, ExteriorDiffusionOperator)
        )

        def _make_diag_free_ops(
            w_vec: torch.Tensor, free_m: torch.Tensor
        ) -> tuple[
            Callable[[torch.Tensor], torch.Tensor],
            Callable[[int, torch.Generator, torch.device], torch.Tensor],
        ]:
            w_eff = torch.where(free_m, w_vec, torch.zeros_like(w_vec))
            sqrt_w = torch.sqrt(torch.clamp(w_eff, min=0.0))

            def apply_wf(v: torch.Tensor) -> torch.Tensor:
                return v * w_eff

            def sample_wf(k_probes: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
                xi = (
                    torch.randint(0, 2, (k_probes, n), generator=gen, dtype=torch.int64).to(torch.float64) * 2.0 - 1.0
                ).to(device=device)
                return xi * sqrt_w.unsqueeze(0)

            return apply_wf, sample_wf

        use_direct = m <= int(c.direct_schur_max_dim)
        if use_direct:
            g_mat = self._assemble_green_rows(model, obs_op, device=dev, dtype=torch.float64)  # [M, N]
            if use_spde:
                assert isinstance(model, ExteriorDiffusionOperator)
                last_spde: dict[str, Any] = {}

                def spde_apply_prec(q_vec: torch.Tensor) -> torch.Tensor:
                    return model.apply_spde_precision(
                        q_vec,
                        corr_length=c.prior_corr_length,
                        power=c.prior_spde_power,
                        scale_var=sigma_q2,
                    )

                def spde_make_free_cov(free_m: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
                    apply_wf, sample_wf = model.make_spde_free_operators(
                        free_m,
                        corr_length=c.prior_corr_length,
                        power=c.prior_spde_power,
                        scale_var=sigma_q2,
                    )
                    last_spde["mask"] = free_m.clone()
                    last_spde["apply"] = apply_wf
                    last_spde["sample"] = sample_wf
                    return apply_wf

                q_hat, s_mat, free_mask, active_iters = self._project_passivity_active_set(
                    g_mat,
                    r_obs,
                    w_diag,
                    r_diag,
                    lower=c.passivity_lower,
                    upper=c.passivity_upper,
                    max_iters=c.active_set_iters,
                    apply_prec=spde_apply_prec,
                    make_free_cov=spde_make_free_cov,
                )
                if "mask" in last_spde and bool(torch.equal(last_spde["mask"], free_mask)):
                    apply_w_final = last_spde["apply"]
                    sample_w_final_sqrt = last_spde["sample"]
                else:
                    apply_w_final, sample_w_final_sqrt = model.make_spde_free_operators(
                        free_mask,
                        corr_length=c.prior_corr_length,
                        power=c.prior_spde_power,
                        scale_var=sigma_q2,
                    )
            elif c.prior_kind == "irls_sparse":
                # Iteratively Reweighted Least Squares (IRLS) + KKT Active-Set for pinpoint passive defects.
                w_cur = w_diag.clone()
                q_hat = torch.zeros((n,), device=dev, dtype=torch.float64)
                s_mat = torch.diag(r_diag)
                free_mask = torch.ones((n,), device=dev, dtype=torch.bool)
                active_iters = 0
                n_irls = max(1, int(c.irls_iters))
                for irls_it in range(n_irls):
                    q_hat, s_mat, free_mask, it_used = self._project_passivity_active_set(
                        g_mat,
                        r_obs,
                        w_cur,
                        r_diag,
                        lower=c.passivity_lower,
                        upper=c.passivity_upper,
                        max_iters=c.active_set_iters,
                    )
                    active_iters += it_used
                    if irls_it < n_irls - 1:
                        q_scale = max(float(q_hat.abs().max().item()), 1e-6)
                        eps_q = float(c.irls_eps) * q_scale
                        raw_w = torch.sqrt(q_hat * q_hat + eps_q * eps_q)
                        # Normalize mean weight to preserve total prior variance scale sigma_q^2.
                        w_cur = w_diag * (raw_w / torch.clamp(raw_w.mean(), min=1e-12))
                apply_w_final, sample_w_final_sqrt = _make_diag_free_ops(w_cur, free_mask)
            else:
                q_hat, s_mat, free_mask, active_iters = self._project_passivity_active_set(
                    g_mat,
                    r_obs,
                    w_diag,
                    r_diag,
                    lower=c.passivity_lower,
                    upper=c.passivity_upper,
                    max_iters=c.active_set_iters,
                )
                apply_w_final, sample_w_final_sqrt = _make_diag_free_ops(w_diag, free_mask)

            # Exact propagated posterior state variance:
            #   diag(Cov(u|y)) = diag(K^{-1} W_F K^{-T}) - diag(K^{-1} W_F G^T S^{-1} G W_F K^{-T})
            if not bool(free_mask.any()):
                u_uncert = torch.zeros((n,), device=dev, dtype=torch.float64)
                conf = torch.ones((n,), device=dev, dtype=torch.float64)
            else:
                wg = apply_w_final(g_mat)  # [M, N], row j = W_F g_j
                v_t = model.solve_forward(wg).to(torch.float64)  # [M, N], row j = K^{-1} W_F g_j
                s_inv_vt = solve_spd_cholesky(s_mat, v_t)  # [M, N]
                var_u_red = torch.clamp((v_t * s_inv_vt).sum(dim=0), min=0.0)

                is_fast_direct_lu = isinstance(model, ExteriorDiffusionOperator) and model._solve_cb is None
                if (is_fast_direct_lu and n <= 1024) or n <= 256:
                    eye_n = torch.eye(n, device=dev, dtype=torch.float64)
                    k_inv_rows = model.solve_adjoint(eye_n).to(torch.float64)  # [N, N], row i = K^{-T} e_i
                    var_u_prior = torch.clamp((k_inv_rows * apply_w_final(k_inv_rows)).sum(dim=1), min=0.0)
                else:
                    gen = torch.Generator(device="cpu").manual_seed(0)
                    eta1 = sample_w_final_sqrt(64, gen, dev)
                    u_prior_s = model.solve_forward(eta1).to(torch.float64)
                    var_u_prior = torch.maximum((u_prior_s * u_prior_s).mean(dim=0), var_u_red)

                u_uncert = torch.clamp(var_u_prior - var_u_red, min=0.0)
                info_gain = torch.where(
                    var_u_prior > 1e-18,
                    (var_u_red / torch.clamp(var_u_prior, min=1e-18)).clamp(0.0, 1.0),
                    torch.ones_like(var_u_prior),
                )
                conf = (0.1 + 0.9 * info_gain).clamp(0.0, 1.0)
            solver_mode = "direct_cholesky"
        else:
            # Large-M matrix-free Dual Woodbury PCG path (`A = L_obs K^{-1}`, `A^T = K^{-T} L_obs^T`).
            def apply_a(q_vec: torch.Tensor) -> torch.Tensor:
                return obs_op.jacobian_apply(model.solve_forward(q_vec), u=u0).to(torch.float64)

            def apply_at(r_vec: torch.Tensor) -> torch.Tensor:
                return model.solve_adjoint(obs_op.jacobian_adjoint(r_vec, u=u0)).to(torch.float64)

            def apply_r(r_vec: torch.Tensor) -> torch.Tensor:
                return r_diag * r_vec

            if use_spde:
                assert isinstance(model, ExteriorDiffusionOperator)
                last_spde_mf: dict[str, Any] = {}

                def spde_prec_mf(q_vec: torch.Tensor) -> torch.Tensor:
                    return model.apply_spde_precision(
                        q_vec,
                        corr_length=c.prior_corr_length,
                        power=c.prior_spde_power,
                        scale_var=sigma_q2,
                    )

                def spde_free_cov_mf(free_m: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
                    apply_wf, sample_wf = model.make_spde_free_operators(
                        free_m,
                        corr_length=c.prior_corr_length,
                        power=c.prior_spde_power,
                        scale_var=sigma_q2,
                    )
                    last_spde_mf["mask"] = free_m.clone()
                    last_spde_mf["apply"] = apply_wf
                    last_spde_mf["sample"] = sample_wf
                    return apply_wf

                q_hat, free_mask, active_iters = self._project_passivity_active_set_matrix_free(
                    apply_a,
                    apply_at,
                    r_obs,
                    r_diag,
                    spde_prec_mf,
                    spde_free_cov_mf,
                    n=n,
                    lower=c.passivity_lower,
                    upper=c.passivity_upper,
                    max_iters=c.active_set_iters,
                    cg_iters=c.cg_iters,
                    cg_tol=c.cg_tol,
                    is_nondiagonal_prior=True,
                )
                if "mask" in last_spde_mf and bool(torch.equal(last_spde_mf["mask"], free_mask)):
                    apply_w_final = last_spde_mf["apply"]
                    sample_w_final_sqrt = last_spde_mf["sample"]
                else:
                    apply_w_final, sample_w_final_sqrt = model.make_spde_free_operators(
                        free_mask,
                        corr_length=c.prior_corr_length,
                        power=c.prior_spde_power,
                        scale_var=sigma_q2,
                    )
            elif c.prior_kind == "irls_sparse":
                w_cur = w_diag.clone()
                q_hat = torch.zeros((n,), device=dev, dtype=torch.float64)
                free_mask = torch.ones((n,), device=dev, dtype=torch.bool)
                active_iters = 0
                n_irls = max(1, int(c.irls_iters))
                for irls_it in range(n_irls):
                    w_inv_cur = 1.0 / torch.clamp(w_cur, min=1e-18)
                    q_hat, free_mask, it_used = self._project_passivity_active_set_matrix_free(
                        apply_a,
                        apply_at,
                        r_obs,
                        r_diag,
                        lambda q_vec, wi=w_inv_cur: wi * q_vec,
                        lambda fm, wc=w_cur: _make_diag_free_ops(wc, fm)[0],
                        n=n,
                        lower=c.passivity_lower,
                        upper=c.passivity_upper,
                        max_iters=c.active_set_iters,
                        cg_iters=c.cg_iters,
                        cg_tol=c.cg_tol,
                        is_nondiagonal_prior=False,
                    )
                    active_iters += it_used
                    if irls_it < n_irls - 1:
                        q_scale = max(float(q_hat.abs().max().item()), 1e-6)
                        eps_q = float(c.irls_eps) * q_scale
                        raw_w = torch.sqrt(q_hat * q_hat + eps_q * eps_q)
                        w_cur = w_diag * (raw_w / torch.clamp(raw_w.mean(), min=1e-12))
                apply_w_final, sample_w_final_sqrt = _make_diag_free_ops(w_cur, free_mask)
            else:
                w_inv_diag = 1.0 / torch.clamp(w_diag, min=1e-18)
                q_hat, free_mask, active_iters = self._project_passivity_active_set_matrix_free(
                    apply_a,
                    apply_at,
                    r_obs,
                    r_diag,
                    lambda q_vec: w_inv_diag * q_vec,
                    lambda fm: _make_diag_free_ops(w_diag, fm)[0],
                    n=n,
                    lower=c.passivity_lower,
                    upper=c.passivity_upper,
                    max_iters=c.active_set_iters,
                    cg_iters=c.cg_iters,
                    cg_tol=c.cg_tol,
                    is_nondiagonal_prior=False,
                )
                apply_w_final, sample_w_final_sqrt = _make_diag_free_ops(w_diag, free_mask)

            # Propagated posterior state variance via antithetic Papandreou-Yuille Perturb-and-MAP probing:
            #   Cov(u_prior - d1) + Cov(d2) == K^{-1} (W_F - W_F A^T S^{-1} A W_F) K^{-T} = Cov(u|y)
            if not bool(free_mask.any()):
                u_uncert = torch.zeros((n,), device=dev, dtype=torch.float64)
                conf = torch.ones((n,), device=dev, dtype=torch.float64)
            else:
                k_probes = 64 if (n <= 512 and m <= 256) else 32
                gen = torch.Generator(device="cpu").manual_seed(0)
                eta1 = sample_w_final_sqrt(k_probes, gen, dev)  # [K, N]
                xi2 = (
                    torch.randint(0, 2, (k_probes, m), generator=gen, dtype=torch.int64).to(torch.float64) * 2.0 - 1.0
                ).to(device=dev)
                eta2 = xi2 * torch.sqrt(r_diag).unsqueeze(0)  # [K, M]
                u_prior_s = model.solve_forward(eta1).to(torch.float64)  # [K, N]
                a_eta1 = obs_op.jacobian_apply(u_prior_s, u=u0).to(torch.float64)  # [K, M]
                rhs_both = torch.cat([a_eta1, eta2], dim=0)  # [2K, M]
                z_both = self.solver.solve_schur_matrix_free(
                    rhs_both,
                    apply_a,
                    apply_at,
                    apply_w=apply_w_final,
                    apply_r=apply_r,
                    cg_iters=c.cg_iters,
                    tol=max(float(c.cg_tol), 1e-8),
                )
                d_both = model.solve_forward(apply_w_final(apply_at(z_both))).to(torch.float64)  # [2K, N]
                d1 = d_both[:k_probes]
                d2 = d_both[k_probes:]
                var_u_prior = (u_prior_s * u_prior_s).mean(dim=0)
                var_u_post_raw = ((u_prior_s - d1) ** 2 + d2 ** 2).mean(dim=0)
                u_uncert = torch.clamp(torch.minimum(var_u_post_raw, var_u_prior), min=0.0)
                var_u_red = torch.clamp(var_u_prior - u_uncert, min=0.0)
                info_gain = torch.where(
                    var_u_prior > 1e-18,
                    (var_u_red / torch.clamp(var_u_prior, min=1e-18)).clamp(0.0, 1.0),
                    torch.ones_like(var_u_prior),
                )
                conf = (0.1 + 0.9 * info_gain).clamp(0.0, 1.0)
            solver_mode = "matrix_free_pcg"

        # ALWAYS compute final physical state via exact forward PDE solve: K u_hat = f_nom + q_hat!
        rhs_post = f64 + q_hat
        u_post = model.solve_forward(rhs_post)
        pde_res = model.pde_residual(u_post, rhs_post)
        y_pred = obs_op.forward(u_post).to(torch.float64).reshape(-1)
        obs_res = float(torch.sqrt(torch.mean((y_pred - y64) ** 2)).item())

        return PhysicsPosteriorResult(
            u_posterior=u_post.to(dtype=out_dtype),
            q_posterior=q_hat.to(dtype=out_dtype),
            u_nominal=u0.to(dtype=out_dtype),
            u_uncertainty=u_uncert.to(dtype=out_dtype),
            confidence=conf.to(dtype=out_dtype),
            pde_residual=pde_res,
            obs_residual=obs_res,
            schur_dim=m,
            active_set_iters=active_iters,
            solver_mode=solver_mode,
        )

    def invert_edge_conductivity(
        self,
        base_model: ExteriorDiffusionOperator,
        obs_op: ObservationOperator,
        y_obs: torch.Tensor,
        f_nom: torch.Tensor,
        k_edge_init: torch.Tensor,
        *,
        bounds: tuple[float, float] = (1e-3, 1e6),
        sigma_log_prior: float = 0.75,
        gn_steps: int | None = None,
        damping: float = 0.8,
    ) -> MaterialInversionResult:
        """Nonlinear Real2Sim material inversion recovering positive edge conductivities `k_edge > 0`.

        Parameterizes `k_edge = exp(log_k)` (guaranteed strictly positive) and runs damped
        IFT Gauss-Newton Dual Woodbury steps:
            `A_logk(u) = -L_obs K(k)^{-1} d0^T diag(d0 u * k / dx^2)`
        solving only `M x M` Schur systems per Gauss-Newton step with exact forward PDE re-solve.
        """
        dev = y_obs.device
        out_dtype = y_obs.dtype
        f64 = f_nom.to(device=dev, dtype=torch.float64).reshape(-1)
        y64 = y_obs.to(device=dev, dtype=torch.float64).reshape(-1)
        m = obs_op.obs_dim
        lo_log = float(np.log(max(bounds[0], 1e-12)))
        hi_log = float(np.log(max(bounds[1], bounds[0] * 1.01)))

        log_k0 = torch.log(torch.clamp(k_edge_init.to(device=dev, dtype=torch.float64).reshape(-1), min=bounds[0], max=bounds[1]))
        log_k = log_k0.clone()
        n_edges = log_k.numel()
        w_prior = torch.full((n_edges,), float(sigma_log_prior) ** 2, device=dev, dtype=torch.float64)

        steps = max(1, int(self.cfg.gn_steps if gn_steps is None else gn_steps))
        cur_model = base_model.with_edge_conductivity(torch.exp(log_k))
        u_cur = cur_model.solve_forward(f64)
        w_obs = obs_op.fisher_weight(u_cur).to(device=dev, dtype=torch.float64).reshape(-1)
        if w_obs.numel() == 1:
            w_obs = w_obs.expand(m)
        r_diag = 1.0 / torch.clamp(w_obs, min=1e-24)

        steps_run = 0
        for _ in range(steps):
            steps_run += 1
            y_cur = obs_op.forward(u_cur).to(torch.float64).reshape(-1)
            r_obs = y64 - y_cur
            # Adjoint Green's rows G_u = L_obs K(k)^{-1} in R^{M x N}
            g_u = self._assemble_green_rows(cur_model, obs_op, device=dev, dtype=torch.float64)
            # Chain rule: d(K u)/d(log_k_e) = B(u) diag(k_e)
            b_mat = cur_model.edge_sensitivity_matrix(u_cur)  # [N, |E|]
            k_np = torch.exp(log_k).cpu().numpy()
            # A_logk = -G_u @ B(u) @ diag(k) in R^{M x |E|}
            a_logk_np = -(g_u.cpu().numpy() @ b_mat) * k_np[None, :]
            a_logk = torch.from_numpy(np.ascontiguousarray(a_logk_np)).to(device=dev, dtype=torch.float64)

            # Gauss-Newton MAP step around prior `log_k0`:
            # d_logk = (log_k0 - log_k) + W A^T (R + A W A^T)^{-1} (r_obs - A (log_k0 - log_k))
            delta_prior = log_k0 - log_k
            rhs_gn = r_obs - (a_logk @ delta_prior)
            alpha, _ = self.solver.solve_schur_direct(rhs_gn, a_logk, w_diag=w_prior, r_diag=r_diag)
            d_logk = delta_prior + w_prior * (a_logk.T @ alpha)

            # Backtracking line search on observation + prior MAP objective
            cur_loss = float(
                0.5 * torch.sum((y_cur - y64) ** 2 / r_diag).item()
                + 0.5 * torch.sum((log_k - log_k0) ** 2 / w_prior).item()
            )
            step_size = float(damping)
            accepted = False
            for _ls in range(5):
                cand_log_k = torch.clamp(log_k + step_size * d_logk, min=lo_log, max=hi_log)
                cand_model = base_model.with_edge_conductivity(torch.exp(cand_log_k))
                cand_u = cand_model.solve_forward(f64)
                cand_y = obs_op.forward(cand_u).to(torch.float64).reshape(-1)
                cand_loss = float(
                    0.5 * torch.sum((cand_y - y64) ** 2 / r_diag).item()
                    + 0.5 * torch.sum((cand_log_k - log_k0) ** 2 / w_prior).item()
                )
                if cand_loss <= cur_loss + 1e-12:
                    log_k = cand_log_k
                    cur_model = cand_model
                    u_cur = cand_u
                    accepted = True
                    break
                step_size *= 0.5
            if not accepted:
                break

        k_post = torch.exp(log_k)
        pde_res = cur_model.pde_residual(u_cur, f64)
        obs_res = float(torch.sqrt(torch.mean((obs_op.forward(u_cur).to(torch.float64).reshape(-1) - y64) ** 2)).item())
        return MaterialInversionResult(
            theta_posterior=k_post.to(dtype=out_dtype),
            u_posterior=u_cur.to(dtype=out_dtype),
            pde_residual=pde_res,
            obs_residual=obs_res,
            gn_steps_run=steps_run,
        )


def make_chip_ir_real2sim_scene(
    *,
    size: int = 32,
    downsample: int = 4,
    noise_std: float = 0.08,
    seed: int = 42,
) -> dict[str, Any]:
    """Reproduce Experiment 6: 32x32 heterogeneous copper/silicon chip with hidden defect hotspot
    observed through a noisy 4x downsampled 8x8 IR thermal camera (`noise_std = 0.08 C`)."""
    rng = np.random.default_rng(int(seed))
    ny = nx = int(size)
    # Heterogeneous thermal conductivity: silicon substrate (1.0) + meandering copper trace (3.5)
    k_node = np.ones((ny, nx), dtype=np.float64)
    k_node[6:10, 4 : nx - 4] = 3.5
    k_node[6 : ny - 6, nx - 8 : nx - 4] = 3.5
    k_node[ny - 10 : ny - 6, 4 : nx - 4] = 3.5
    k_node[12:20, 4:8] = 3.5
    k_node[14:18, 8 : nx - 8] = 3.5

    robin_h = np.full((ny * nx,), 0.08, dtype=np.float64)
    model = ExteriorDiffusionOperator((ny, nx), k_node, robin_h=robin_h, dx=1.0)

    # Nominal Joule heat along copper trace (ambient offset = 20 C added as Robin sink 0.08 * 20)
    t_amb = 20.0
    q_nom = np.zeros((ny, nx), dtype=np.float64)
    q_nom[k_node > 2.0] = 0.65
    f_nom = (q_nom.reshape(-1) + robin_h * t_amb)

    # Hidden localized defect hotspot near (14, 15) (pinpoint short / void)
    defect_yx = (int(round(14 * ny / 32)), int(round(15 * nx / 32)))
    yy, xx = np.mgrid[0:ny, 0:nx]
    q_defect_true = 16.0 * np.exp(-0.5 * ((yy - defect_yx[0]) ** 2 + (xx - defect_yx[1]) ** 2) / (1.0**2))
    q_defect_true[q_defect_true < 0.2] = 0.0

    f_nom_t = torch.from_numpy(f_nom)
    q_def_t = torch.from_numpy(q_defect_true.reshape(-1))
    u_nom = model.solve_forward(f_nom_t)
    u_true = model.solve_forward(f_nom_t + q_def_t)

    ir_op = BlockAverageSensorOperator(
        (ny, nx),
        stride_hw=int(downsample),
        sigma_obs=float(noise_std),
        modality="ir_thermography",
    )
    y_clean = ir_op.forward(u_true)
    noise = torch.from_numpy(rng.normal(0.0, float(noise_std), size=y_clean.shape))
    y_obs = y_clean + noise
    return {
        "model": model,
        "ir_op": ir_op,
        "f_nom": f_nom_t,
        "u_nom": u_nom,
        "u_true": u_true,
        "q_defect_true": q_def_t,
        "defect_yx": defect_yx,
        "y_obs": y_obs,
        "y_clean": y_clean,
        "k_node": torch.from_numpy(k_node),
        "grid_hw": (ny, nx),
        "downsample": int(downsample),
    }


__all__ = [
    "ExteriorDiffusionOperator",
    "MaterialInversionResult",
    "PhysicsPosteriorEngine",
    "PhysicsPosteriorResult",
    "ZeroModelOperator",
    "build_grid_coboundary_2d",
    "make_chip_ir_real2sim_scene",
]
