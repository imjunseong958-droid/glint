"""Domain-agnostic Dual Woodbury Posterior Solver, Matrix-Free FP64 PCG & Gauss-Newton Retraction.

Unifies the linear-algebraic posterior core shared by:
- Optical HDR null-space projection (`GLINT 0002` / `MetricNyquistOrthogonalProjector`), and
- Physical PDE-constrained Real2Sim inversion (`GLINT-Physics` / `PhysicsPosteriorEngine`).

Given prior covariance `W > 0`, observation sensitivity `A: X -> Y`, and observation noise
covariance `R > 0`:
    - Primal normal operator:   `H = W^{-1} + A^T R^{-1} A`
    - Dual Schur complement:    `S = R + A W A^T`   (SPD)
    - Posterior covariance:     `Pi_W(v) = H^{-1} v = W v - W A^T S^{-1} (A W v)`
    - Innovation MAP update:    `delta_hat = W A^T S^{-1} r_obs`
    - Perturb-and-MAP sampler:  `eps = eta1 - W A^T S^{-1} (A eta1 - eta2)`,  `Cov(eps) = H^{-1}`
    - Gauss-Newton retraction:  `du = -W A(u)^T S(u)^{-1} (H(u) - y_obs)`

Uses `torch.linalg.cholesky` + `torch.linalg.solve_triangular` (never `cholesky_solve`, keeping
T4 SM 7.5 MAGMA parity) for compact observation spaces, and fused FP64-inner-product matrix-free
PCG (`batched_dot_fp64`) for dense high-dimensional frames.
"""

from __future__ import annotations

from typing import Callable

import torch

from glint.triton_ops import batched_dot_fp64


def _dot_fp64(a: torch.Tensor, b: torch.Tensor, *, groups: int = 1) -> torch.Tensor:
    """Per-item (and optional per-group) FP64 inner product for 1D, 2D, or 4D tensors."""
    if a.ndim == 4:
        return batched_dot_fp64(a, b, groups=groups)
    if a.ndim == 1:
        return torch.sum(a.to(torch.float64) * b.to(torch.float64)).view(1)
    # 2D [B, N] or [B, G*Cg]
    bs, n = a.shape[0], a.shape[1]
    g = max(1, int(groups))
    if g > 1:
        if n % g != 0:
            raise ValueError(f"2D feature dim {n} is not divisible by groups={g}")
        a64 = a.reshape(bs, g, n // g).to(torch.float64)
        b64 = b.reshape(bs, g, n // g).to(torch.float64)
        return torch.sum(a64 * b64, dim=2, keepdim=True)
    return torch.sum(a.to(torch.float64) * b.to(torch.float64), dim=tuple(range(1, a.ndim)), keepdim=True)


def solve_spd_cholesky(s_mat: torch.Tensor, rhs: torch.Tensor, *, jitter: float = 1e-12) -> torch.Tensor:
    """Solve SPD linear system `S x = rhs` in FP64 via `cholesky` + `solve_triangular` (MAGMA-safe)."""
    orig_dtype = rhs.dtype
    s64 = 0.5 * (s_mat.to(torch.float64) + s_mat.to(torch.float64).transpose(-1, -2))
    m = s64.shape[-1]
    if m == 0:
        return rhs.clone()
    if not bool(torch.isfinite(s64).all().item()):
        raise torch.linalg.LinAlgError("solve_spd_cholesky received non-finite matrix")
    eye = torch.eye(m, device=s64.device, dtype=torch.float64)
    rhs_was_1d = rhs.ndim == 1
    b64 = rhs.to(torch.float64).unsqueeze(-1) if rhs_was_1d else rhs.to(torch.float64)

    chol: torch.Tensor | None = None
    last_info = -1
    succeeded = False
    reg = float(jitter)
    for _ in range(6):
        chol, info = torch.linalg.cholesky_ex(s64 + reg * eye)
        last_info = int(info.max().item())
        if last_info == 0:
            succeeded = True
            break
        reg = max(reg * 100.0, 1e-10)
    if not succeeded or chol is None:
        raise torch.linalg.LinAlgError(
            f"solve_spd_cholesky failed after jitter retries (last info={last_info}, final reg={reg:.3e})"
        )
    y = torch.linalg.solve_triangular(chol, b64, upper=False)
    x = torch.linalg.solve_triangular(chol.transpose(-1, -2), y, upper=True)
    if rhs_was_1d:
        x = x.squeeze(-1)
    return x.to(dtype=orig_dtype)


def solve_spd_pcg(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    *,
    precond: Callable[[torch.Tensor], torch.Tensor] | None = None,
    x0: torch.Tensor | None = None,
    max_iters: int = 16,
    tol: float = 1e-7,
    groups: int = 1,
    check_early: bool | None = None,
) -> torch.Tensor:
    """Matrix-free Preconditioned Conjugate Gradient with FP64 inner products and per-sample masking.

    Supports 1D `[N]`, 2D `[B, N]` (with `groups >= 1`), and 4D `[B, G*C, H, W]` tensors cleanly,
    eliminating duplicated PCG loops across optical and physical Dual Woodbury solvers.
    """
    n_iters = max(1, int(max_iters))
    g = max(1, int(groups))
    is_4d_grouped = rhs.ndim == 4 and g > 1
    is_2d_grouped = rhs.ndim == 2 and g > 1
    if is_4d_grouped:
        bs, ch, h, w = rhs.shape
        if ch % g != 0:
            raise ValueError(f"4D channel dim {ch} is not divisible by groups={g}")
        cg = ch // g
    elif is_2d_grouped:
        bs, n_dim = rhs.shape
        if n_dim % g != 0:
            raise ValueError(f"2D feature dim {n_dim} is not divisible by groups={g}")
        ng = n_dim // g

    def _apply_m(v: torch.Tensor) -> torch.Tensor:
        return v if precond is None else precond(v)

    def _axpy(dst: torch.Tensor, alpha: torch.Tensor, vec: torch.Tensor, *, sign: float = 1.0) -> torch.Tensor:
        a_s = alpha * sign
        if is_4d_grouped:
            return (dst.reshape(bs, g, cg, h, w) + a_s * vec.reshape(bs, g, cg, h, w)).reshape(bs, ch, h, w)
        if is_2d_grouped:
            return (dst.reshape(bs, g, ng) + a_s * vec.reshape(bs, g, ng)).reshape(bs, n_dim)
        return dst + a_s * vec

    if x0 is None:
        x = torch.zeros_like(rhs)
        r = rhs
    else:
        x = x0.clone()
        r = rhs - matvec(x)

    z = _apply_m(r)
    p = z
    rz = _dot_fp64(r, z, groups=g)
    b_norm2 = torch.clamp(_dot_fp64(rhs, rhs, groups=g), min=1e-24)
    zeros_s = torch.zeros_like(rz)
    do_early = ((not rhs.is_cuda) or (n_iters > 16)) if check_early is None else bool(check_early)
    tol2 = float(tol) * float(tol)

    for it in range(n_iters):
        r_norm2 = b_norm2 if (it == 0 and x0 is None) else _dot_fp64(r, r, groups=g)
        active = r_norm2 > tol2 * b_norm2
        if do_early and (it == 0 or (it + 1) % 4 == 0) and not bool(active.any()):
            break
        ap = matvec(p)
        pap = _dot_fp64(p, ap, groups=g)
        step_ok = active & (pap > 1e-24) & (rz > 1e-24)
        alpha = torch.where(step_ok, rz / torch.clamp(pap, min=1e-24), zeros_s).to(dtype=x.dtype)
        x = _axpy(x, alpha, p, sign=1.0)
        if it == n_iters - 1:
            break
        r = _axpy(r, alpha, ap, sign=-1.0)
        z = _apply_m(r)
        rz_new = _dot_fp64(r, z, groups=g)
        beta = torch.where(step_ok, rz_new / torch.clamp(rz, min=1e-24), zeros_s).to(dtype=x.dtype)
        if is_4d_grouped:
            p_next = z.reshape(bs, g, cg, h, w) + beta * p.reshape(bs, g, cg, h, w)
            p = torch.where(step_ok, p_next, torch.zeros_like(p_next)).reshape(bs, ch, h, w)
        elif is_2d_grouped:
            p_next = z.reshape(bs, g, ng) + beta * p.reshape(bs, g, ng)
            p = torch.where(step_ok, p_next, torch.zeros_like(p_next)).reshape(bs, n_dim)
        else:
            p = torch.where(step_ok, z + beta * p, torch.zeros_like(p))
        rz = torch.where(step_ok, rz_new, rz)
    return x


class DualWoodburySolver:
    """Domain-agnostic Dual Woodbury posterior engine (`S = R + A W A^T`).

    Works identically for:
    - Compact physical sensor arrays (exact FP64 Cholesky when `obs_dim <= direct_max_dim`), and
    - Dense high-dimensional fields/images (matrix-free FP64 PCG with optional preconditioner).
    """

    def __init__(
        self,
        *,
        direct_max_dim: int = 1024,
        cg_iters: int = 64,
        cg_tol: float = 1e-10,
    ) -> None:
        self.direct_max_dim = max(0, int(direct_max_dim))
        self.cg_iters = max(1, int(cg_iters))
        self.cg_tol = float(cg_tol)

    @staticmethod
    def _ident(v: torch.Tensor) -> torch.Tensor:
        return v

    def solve_schur_matrix_free(
        self,
        rhs_obs: torch.Tensor,
        apply_a: Callable[[torch.Tensor], torch.Tensor],
        apply_at: Callable[[torch.Tensor], torch.Tensor],
        *,
        apply_w: Callable[[torch.Tensor], torch.Tensor] | None = None,
        apply_r: Callable[[torch.Tensor], torch.Tensor] | None = None,
        precond: Callable[[torch.Tensor], torch.Tensor] | None = None,
        cg_iters: int | None = None,
        tol: float | None = None,
        groups: int = 1,
    ) -> torch.Tensor:
        """Solve dual Schur system `(R + A W A^T) z = rhs_obs` matrix-free via FP64 PCG."""
        w_fn = self._ident if apply_w is None else apply_w
        r_fn = self._ident if apply_r is None else apply_r

        def apply_s(vec: torch.Tensor) -> torch.Tensor:
            return r_fn(vec) + apply_a(w_fn(apply_at(vec)))

        return solve_spd_pcg(
            apply_s,
            rhs_obs,
            precond=precond,
            max_iters=self.cg_iters if cg_iters is None else int(cg_iters),
            tol=self.cg_tol if tol is None else float(tol),
            groups=groups,
        )

    def solve_schur_direct(
        self,
        rhs_obs: torch.Tensor,
        a_rows: torch.Tensor,
        *,
        w_diag: torch.Tensor | None = None,
        apply_w_cols: Callable[[torch.Tensor], torch.Tensor] | None = None,
        r_diag: torch.Tensor | float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve `S z = rhs_obs` directly in FP64 where `a_rows` (`[M, N]`) holds the rows of `A`.

        Returns `(z, S_matrix)` so callers can reuse `S_matrix` for posterior uncertainty/variance.
        """
        g64 = a_rows.to(torch.float64)
        m = g64.shape[0]
        if apply_w_cols is not None:
            # `apply_w_cols` maps [N, M] -> [N, M] (applies W to each column of G^T)
            w_gt = apply_w_cols(g64.T).to(torch.float64)
            s_mat = g64 @ w_gt
        elif w_diag is not None:
            w64 = w_diag.to(device=g64.device, dtype=torch.float64).reshape(1, -1)
            s_mat = (g64 * w64) @ g64.T
        else:
            s_mat = g64 @ g64.T

        if isinstance(r_diag, torch.Tensor):
            r64 = r_diag.to(device=g64.device, dtype=torch.float64).reshape(-1)
            if r64.numel() == 1:
                r64 = r64.expand(m)
            s_mat = s_mat + torch.diag(r64)
        else:
            s_mat = s_mat + float(r_diag) * torch.eye(m, device=g64.device, dtype=torch.float64)

        z = solve_spd_cholesky(s_mat, rhs_obs)
        return z, s_mat

    def project(
        self,
        v: torch.Tensor,
        apply_a: Callable[[torch.Tensor], torch.Tensor],
        apply_at: Callable[[torch.Tensor], torch.Tensor],
        *,
        apply_w: Callable[[torch.Tensor], torch.Tensor] | None = None,
        apply_r: Callable[[torch.Tensor], torch.Tensor] | None = None,
        precond: Callable[[torch.Tensor], torch.Tensor] | None = None,
        cg_iters: int | None = None,
        tol: float | None = None,
    ) -> torch.Tensor:
        """Apply exact posterior covariance / null-space projector `H^{-1} v = W v - W A^T S^{-1} (A W v)`."""
        w_fn = self._ident if apply_w is None else apply_w
        wv = w_fn(v)
        awv = apply_a(wv)
        z = self.solve_schur_matrix_free(
            awv,
            apply_a,
            apply_at,
            apply_w=w_fn,
            apply_r=apply_r,
            precond=precond,
            cg_iters=cg_iters,
            tol=tol,
        )
        return wv - w_fn(apply_at(z))

    def map_update(
        self,
        innovation: torch.Tensor,
        apply_a: Callable[[torch.Tensor], torch.Tensor],
        apply_at: Callable[[torch.Tensor], torch.Tensor],
        *,
        apply_w: Callable[[torch.Tensor], torch.Tensor] | None = None,
        apply_r: Callable[[torch.Tensor], torch.Tensor] | None = None,
        precond: Callable[[torch.Tensor], torch.Tensor] | None = None,
        cg_iters: int | None = None,
        tol: float | None = None,
    ) -> torch.Tensor:
        """Compute exact MAP update `delta = W A^T (R + A W A^T)^{-1} innovation`."""
        w_fn = self._ident if apply_w is None else apply_w
        z = self.solve_schur_matrix_free(
            innovation,
            apply_a,
            apply_at,
            apply_w=w_fn,
            apply_r=apply_r,
            precond=precond,
            cg_iters=cg_iters,
            tol=tol,
        )
        return w_fn(apply_at(z))

    def sample_perturb_and_map(
        self,
        eta1: torch.Tensor,
        eta2: torch.Tensor,
        apply_a: Callable[[torch.Tensor], torch.Tensor],
        apply_at: Callable[[torch.Tensor], torch.Tensor],
        *,
        apply_w: Callable[[torch.Tensor], torch.Tensor] | None = None,
        apply_r: Callable[[torch.Tensor], torch.Tensor] | None = None,
        precond: Callable[[torch.Tensor], torch.Tensor] | None = None,
        cg_iters: int | None = None,
        tol: float | None = None,
    ) -> torch.Tensor:
        """Exact Dual Perturb-and-MAP sampler `eps = eta1 - W A^T S^{-1} (A eta1 - eta2)`.

        When `eta1 ~ N(0, W)` and `eta2 ~ N(0, R)` are independent, `Cov(eps) == H^{-1}` algebraically.
        """
        w_fn = self._ident if apply_w is None else apply_w
        rhs_obs = apply_a(eta1) - eta2
        z = self.solve_schur_matrix_free(
            rhs_obs,
            apply_a,
            apply_at,
            apply_w=w_fn,
            apply_r=apply_r,
            precond=precond,
            cg_iters=cg_iters,
            tol=tol,
        )
        return eta1 - w_fn(apply_at(z))

    def gauss_newton_retract(
        self,
        u_init: torch.Tensor,
        y_obs: torch.Tensor,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        linearize_fn: Callable[
            [torch.Tensor],
            tuple[
                Callable[[torch.Tensor], torch.Tensor],
                Callable[[torch.Tensor], torch.Tensor],
                Callable[[torch.Tensor], torch.Tensor] | None,
                Callable[[torch.Tensor], torch.Tensor] | None,
                Callable[[torch.Tensor], torch.Tensor] | None,
            ],
        ],
        *,
        steps: int = 1,
        step_clamp: float | None = None,
        state_bounds: tuple[float, float] | None = None,
        cg_iters: int | None = None,
        tol: float | None = None,
    ) -> torch.Tensor:
        """Damped Gauss-Newton manifold retraction onto nonlinear manifold `H(u) = y_obs`.

        At each step solves `du = -W A(u)^T (R + A(u) W A(u)^T)^{-1} (H(u) - y_obs)`,
        eliminating 2nd-order curvature drift while staying strictly orthogonal to `ker(A(u))`.
        """
        u = u_init
        for _ in range(max(0, int(steps))):
            apply_a, apply_at, apply_w, apply_r, precond = linearize_fn(u)
            res = forward_fn(u) - y_obs
            du = -self.map_update(
                res,
                apply_a,
                apply_at,
                apply_w=apply_w,
                apply_r=apply_r,
                precond=precond,
                cg_iters=cg_iters,
                tol=tol,
            )
            if step_clamp is not None:
                du = torch.clamp(du, -abs(float(step_clamp)), abs(float(step_clamp)))
            u = u + du
            if state_bounds is not None:
                u = torch.clamp(u, float(state_bounds[0]), float(state_bounds[1]))
        return u

    def solve_primal_cg(
        self,
        rhs: torch.Tensor,
        apply_a: Callable[[torch.Tensor], torch.Tensor],
        apply_at: Callable[[torch.Tensor], torch.Tensor],
        *,
        apply_w_inv: Callable[[torch.Tensor], torch.Tensor] | None = None,
        apply_r_inv: Callable[[torch.Tensor], torch.Tensor] | None = None,
        precond: Callable[[torch.Tensor], torch.Tensor] | None = None,
        x0: torch.Tensor | None = None,
        cg_iters: int | None = None,
        tol: float | None = None,
    ) -> torch.Tensor:
        """Reference primal PCG solver for `(W^{-1} + A^T R^{-1} A) x = rhs` (for parity verification)."""
        w_inv = self._ident if apply_w_inv is None else apply_w_inv
        r_inv = self._ident if apply_r_inv is None else apply_r_inv

        def apply_h(vec: torch.Tensor) -> torch.Tensor:
            return w_inv(vec) + apply_at(r_inv(apply_a(vec)))

        return solve_spd_pcg(
            apply_h,
            rhs,
            precond=precond,
            x0=x0,
            max_iters=self.cg_iters if cg_iters is None else int(cg_iters),
            tol=self.cg_tol if tol is None else float(tol),
        )


__all__ = [
    "DualWoodburySolver",
    "solve_spd_cholesky",
    "solve_spd_pcg",
]
