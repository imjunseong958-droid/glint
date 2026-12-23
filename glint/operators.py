"""Universal ObservationOperator (`L_obs`) abstraction for GLINT-Physics & Optical HDR.

Unifies optical cinema HDR camera observations (`OpticalEwaOperator`, Strang-Fix EWA `L_G`)
with physical multi-modal sensors (`BlockAverageSensorOperator` for IR thermography,
`PointProbeOperator` for tactile arrays / thermocouples / acoustic microphones,
`ForceTorqueOperator` for 6-axis F/T sensors, `LidarRayOperator` for sparse range/surface
probes, and `CompositeSensorOperator` for joint multi-modal sensor fusion).

Every operator exposes:
- `forward(u) -> y`
- `jacobian_apply(du, u=None) -> dy` (`L_obs J(u) du`)
- `jacobian_adjoint(dy, u=None) -> g` (`J(u)^T L_obs^T dy`)
- `fisher_weight(u=None) -> W_obs` (observation inverse-variance / Fisher metric)

satisfying the exact adjoint identity `<dy, jacobian_apply(du, u)> == <jacobian_adjoint(dy, u), du>`
to machine precision.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import torch
import torch.nn.functional as F


@runtime_checkable
class ObservationOperator(Protocol):
    """Protocol for any optical or physical observation operator `L_obs`."""

    modality: str
    state_dim: int
    obs_dim: int

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Evaluate forward observation map `y = H(u)`."""
        ...

    def jacobian_apply(self, du: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        """Apply linearized tangent operator `dy = L_obs J(u) du`."""
        ...

    def jacobian_adjoint(self, dy: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        """Apply exact mathematical adjoint `g = J(u)^T L_obs^T dy`."""
        ...

    def fisher_weight(self, u: torch.Tensor | None = None) -> torch.Tensor:
        """Return positive observation precision / Fisher diagonal weight `W_obs` (`[obs_dim]` or broadcastable)."""
        ...


def verify_operator_adjoint(
    op: ObservationOperator,
    *,
    u: torch.Tensor | None = None,
    seed: int = 0,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> float:
    """Certify exact adjointness `|<dy, J du> - <J^T dy, du>| / max(|<dy, J du>|, 1e-12)`."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    dev = torch.device(device)
    du = torch.randn((op.state_dim,), generator=gen, dtype=dtype).to(dev)
    dy = torch.randn((op.obs_dim,), generator=gen, dtype=dtype).to(dev)
    u_eval = u.to(device=dev, dtype=dtype) if u is not None else None
    j_du = op.jacobian_apply(du, u=u_eval).reshape(-1)
    jt_dy = op.jacobian_adjoint(dy, u=u_eval).reshape(-1)
    lhs = float(torch.dot(dy.reshape(-1).to(torch.float64), j_du.to(torch.float64)).item())
    rhs = float(torch.dot(jt_dy.to(torch.float64), du.reshape(-1).to(torch.float64)).item())
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12)


class LinearMatrixOperator:
    """Explicit dense/sparse linear observation operator `y = L u` with exact transpose adjoint."""

    def __init__(
        self,
        matrix: torch.Tensor,
        *,
        sigma_obs: float | torch.Tensor = 1.0,
        modality: str = "linear",
    ) -> None:
        if matrix.ndim != 2:
            raise ValueError(f"expected 2D matrix [obs_dim, state_dim], got {tuple(matrix.shape)}")
        self.matrix = matrix
        self.obs_dim = int(matrix.shape[0])
        self.state_dim = int(matrix.shape[1])
        self.modality = str(modality)
        self._sigma_obs = sigma_obs

    def _mat(self, ref: torch.Tensor) -> torch.Tensor:
        return self.matrix.to(device=ref.device, dtype=ref.dtype)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        m = self._mat(u)
        if u.ndim == 1:
            return m @ u
        return u @ m.T

    def jacobian_apply(self, du: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward(du)

    def jacobian_adjoint(self, dy: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        m = self._mat(dy)
        if dy.ndim == 1:
            return m.T @ dy
        return dy @ m

    def fisher_weight(self, u: torch.Tensor | None = None) -> torch.Tensor:
        dev = u.device if u is not None else self.matrix.device
        dt = u.dtype if u is not None else self.matrix.dtype
        if isinstance(self._sigma_obs, torch.Tensor):
            sig = self._sigma_obs.to(device=dev, dtype=dt).reshape(-1)
            if sig.numel() == 1:
                sig = sig.expand(self.obs_dim)
        else:
            sig = torch.full((self.obs_dim,), float(self._sigma_obs), device=dev, dtype=dt)
        return 1.0 / torch.clamp(sig * sig, min=1e-24)


class BlockAverageSensorOperator:
    """2D area-averaging + optional separable PSF sensor (e.g., IR thermography `32x32 -> 8x8`).

    Forward map:
        `L_obs(u) = BlockAvg_{(sy, sx)}(PSF(u))`
    Adjoint map:
        `L_obs^T(y) = PSF^T(BlockAvg^T(y))` (exact transpose with zero padding/rounding discrepancy).
    """

    def __init__(
        self,
        grid_hw: tuple[int, int],
        stride_hw: tuple[int, int] | int = 4,
        *,
        sigma_obs: float | torch.Tensor = 0.08,
        psf_sigma: float = 0.0,
        psf_radius: int = 1,
        modality: str = "ir_thermography",
    ) -> None:
        h, w = int(grid_hw[0]), int(grid_hw[1])
        if isinstance(stride_hw, int):
            sy = sx = int(stride_hw)
        else:
            sy, sx = int(stride_hw[0]), int(stride_hw[1])
        if h <= 0 or w <= 0 or sy <= 0 or sx <= 0:
            raise ValueError(f"grid_hw={grid_hw} and stride_hw={stride_hw} must be positive")
        if h % sy != 0 or w % sx != 0:
            raise ValueError(f"grid_hw={grid_hw} must be divisible by stride_hw={(sy, sx)}")
        self.grid_hw = (h, w)
        self.stride_hw = (sy, sx)
        self.obs_hw = (h // sy, w // sx)
        self.state_dim = h * w
        self.obs_dim = self.obs_hw[0] * self.obs_hw[1]
        self.modality = str(modality)
        self._sigma_obs = sigma_obs
        self.psf_sigma = max(0.0, float(psf_sigma))
        self.psf_radius = max(0, int(psf_radius))
        self._psf_kernel: torch.Tensor | None = None
        if self.psf_sigma > 0.0 and self.psf_radius > 0:
            offs = torch.arange(-self.psf_radius, self.psf_radius + 1, dtype=torch.float64)
            k1d = torch.exp(-0.5 * (offs / self.psf_sigma) ** 2)
            k1d = k1d / k1d.sum()
            self._psf_kernel = torch.outer(k1d, k1d).view(1, 1, 2 * self.psf_radius + 1, 2 * self.psf_radius + 1)

    def _apply_psf(self, x_2d: torch.Tensor) -> torch.Tensor:
        if self._psf_kernel is None:
            return x_2d
        r = self.psf_radius
        ker = self._psf_kernel.to(device=x_2d.device, dtype=x_2d.dtype)
        # Zero-padded symmetric convolution has exact transpose `F.conv2d(..., ker.flip)`!
        return F.conv2d(x_2d, ker, padding=r)

    def _apply_psf_adjoint(self, y_2d: torch.Tensor) -> torch.Tensor:
        if self._psf_kernel is None:
            return y_2d
        r = self.psf_radius
        ker = self._psf_kernel.to(device=y_2d.device, dtype=y_2d.dtype).flip(-2, -1)
        return F.conv2d(y_2d, ker, padding=r)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h, w = self.grid_hw
        sy, sx = self.stride_hw
        oh, ow = self.obs_hw
        was_1d = u.ndim == 1
        x = u.reshape(-1, 1, h, w)
        x = self._apply_psf(x)
        y = x.reshape(x.shape[0], oh, sy, ow, sx).mean(dim=(2, 4))
        return y.reshape(-1) if was_1d else y.reshape(x.shape[0], self.obs_dim)

    def jacobian_apply(self, du: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward(du)

    def jacobian_adjoint(self, dy: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        h, w = self.grid_hw
        sy, sx = self.stride_hw
        oh, ow = self.obs_hw
        was_1d = dy.ndim == 1
        y = dy.reshape(-1, oh, ow)
        scale = 1.0 / float(sy * sx)
        x = (
            y.unsqueeze(2)
            .unsqueeze(4)
            .expand(-1, oh, sy, ow, sx)
            .reshape(y.shape[0], 1, h, w)
            * scale
        )
        x = self._apply_psf_adjoint(x)
        return x.reshape(-1) if was_1d else x.reshape(y.shape[0], self.state_dim)

    def fisher_weight(self, u: torch.Tensor | None = None) -> torch.Tensor:
        dev = u.device if u is not None else torch.device("cpu")
        dt = u.dtype if u is not None else torch.float64
        if isinstance(self._sigma_obs, torch.Tensor):
            sig = self._sigma_obs.to(device=dev, dtype=dt).reshape(-1)
            if sig.numel() == 1:
                sig = sig.expand(self.obs_dim)
        else:
            sig = torch.full((self.obs_dim,), float(self._sigma_obs), device=dev, dtype=dt)
        return 1.0 / torch.clamp(sig * sig, min=1e-24)


class PointProbeOperator:
    """Sparse point/bilinear probe operator for tactile arrays, thermocouples, and acoustic mics.

    Supports both direct node-index probing and bilinear/barycentric weighted interpolation
    `y_m = sum_k w_{m,k} u[idx_{m,k}]`, with exact `index_add_` scatter adjoint.
    """

    def __init__(
        self,
        state_dim: int,
        indices: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        sigma_obs: float | torch.Tensor = 0.05,
        modality: str = "tactile_array",
    ) -> None:
        idx = indices.long()
        if idx.ndim == 1:
            idx = idx.unsqueeze(-1)
        if idx.ndim != 2:
            raise ValueError(f"expected indices [M] or [M, K], got {tuple(idx.shape)}")
        if weights is None:
            w_t = torch.ones_like(idx, dtype=torch.float64) / float(idx.shape[1])
        else:
            w_t = weights.to(dtype=torch.float64)
            if w_t.ndim == 1:
                w_t = w_t.unsqueeze(-1)
            if w_t.shape != idx.shape:
                raise ValueError(f"weights shape {tuple(w_t.shape)} != indices shape {tuple(idx.shape)}")
        if idx.numel() > 0 and (int(idx.min().item()) < 0 or int(idx.max().item()) >= int(state_dim)):
            raise ValueError(f"probe indices out of bounds for state_dim={state_dim}")
        self.state_dim = int(state_dim)
        self.obs_dim = int(idx.shape[0])
        self.indices = idx
        self.weights = w_t
        self.modality = str(modality)
        self._sigma_obs = sigma_obs

    @classmethod
    def from_grid_coords(
        cls,
        grid_hw: tuple[int, int],
        coords_yx: torch.Tensor,
        *,
        sigma_obs: float | torch.Tensor = 0.05,
        modality: str = "tactile_array",
    ) -> "PointProbeOperator":
        """Build exact bilinear interpolation probes from continuous `(y, x)` coordinates in `[0, H-1] x [0, W-1]`."""
        h, w = int(grid_hw[0]), int(grid_hw[1])
        pts = coords_yx.to(dtype=torch.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"expected coords_yx [M, 2], got {tuple(pts.shape)}")
        yc = pts[:, 0].clamp(0.0, float(h - 1))
        xc = pts[:, 1].clamp(0.0, float(w - 1))
        y0 = torch.floor(yc).long().clamp(0, max(0, h - 2))
        x0 = torch.floor(xc).long().clamp(0, max(0, w - 2))
        y1 = (y0 + 1).clamp(max=h - 1)
        x1 = (x0 + 1).clamp(max=w - 1)
        fy = (yc - y0.to(torch.float64)).clamp(0.0, 1.0)
        fx = (xc - x0.to(torch.float64)).clamp(0.0, 1.0)

        idx = torch.stack(
            [y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1],
            dim=-1,
        )
        wts = torch.stack(
            [(1.0 - fy) * (1.0 - fx), (1.0 - fy) * fx, fy * (1.0 - fx), fy * fx],
            dim=-1,
        )
        return cls(h * w, idx, wts, sigma_obs=sigma_obs, modality=modality)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        was_1d = u.ndim == 1
        x = u.unsqueeze(0) if was_1d else u
        idx = self.indices.to(device=x.device)
        wts = self.weights.to(device=x.device, dtype=x.dtype)
        gathered = x[:, idx]  # [B, M, K]
        y = (gathered * wts.unsqueeze(0)).sum(dim=-1)
        return y.squeeze(0) if was_1d else y

    def jacobian_apply(self, du: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward(du)

    def jacobian_adjoint(self, dy: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        was_1d = dy.ndim == 1
        y = dy.unsqueeze(0) if was_1d else dy
        b = y.shape[0]
        idx = self.indices.to(device=y.device)  # [M, K]
        wts = self.weights.to(device=y.device, dtype=y.dtype)  # [M, K]
        out = torch.zeros((b, self.state_dim), device=y.device, dtype=y.dtype)
        contrib = (y.unsqueeze(-1) * wts.unsqueeze(0)).reshape(b, -1)  # [B, M*K]
        flat_idx = idx.reshape(-1)
        out.index_add_(1, flat_idx, contrib)
        return out.squeeze(0) if was_1d else out

    def fisher_weight(self, u: torch.Tensor | None = None) -> torch.Tensor:
        dev = u.device if u is not None else self.indices.device
        dt = u.dtype if u is not None else torch.float64
        if isinstance(self._sigma_obs, torch.Tensor):
            sig = self._sigma_obs.to(device=dev, dtype=dt).reshape(-1)
            if sig.numel() == 1:
                sig = sig.expand(self.obs_dim)
        else:
            sig = torch.full((self.obs_dim,), float(self._sigma_obs), device=dev, dtype=dt)
        return 1.0 / torch.clamp(sig * sig, min=1e-24)


class ForceTorqueOperator:
    """6-axis Force/Torque boundary wrench sensor `[Fx, Fy, Fz, Tx, Ty, Tz]`.

    Maps a flattened 3D nodal force/traction state `f in R^{3 * N_nodes}` to the 6-DOF resultant
    wrench summed over `node_indices` about `origin`:
        `F = sum_{i in S} f_i`,   `tau = sum_{i in S} (p_i - origin) x f_i`.
    """

    def __init__(
        self,
        num_nodes: int,
        node_indices: torch.Tensor,
        positions: torch.Tensor,
        *,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        sigma_obs: float | torch.Tensor = 0.1,
        modality: str = "force_torque",
    ) -> None:
        self.num_nodes = int(num_nodes)
        self.state_dim = 3 * self.num_nodes
        self.obs_dim = 6
        self.modality = str(modality)
        self.node_indices = node_indices.long().reshape(-1)
        pos = positions.to(dtype=torch.float64)
        if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] != self.node_indices.numel():
            raise ValueError("positions must have shape [len(node_indices), 3]")
        orig = torch.tensor(list(origin), dtype=torch.float64).view(1, 3)
        self.lever_arms = pos - orig  # [K, 3]
        self._sigma_obs = sigma_obs

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        was_1d = u.ndim == 1
        x = u.reshape(-1, self.num_nodes, 3)
        idx = self.node_indices.to(device=x.device)
        r = self.lever_arms.to(device=x.device, dtype=x.dtype).unsqueeze(0)  # [1, K, 3]
        f_sub = x[:, idx, :]  # [B, K, 3]
        force = f_sub.sum(dim=1)  # [B, 3]
        torque = torch.linalg.cross(r.expand_as(f_sub), f_sub, dim=-1).sum(dim=1)  # [B, 3]
        wrench = torch.cat([force, torque], dim=-1)  # [B, 6]
        return wrench.squeeze(0) if was_1d else wrench

    def jacobian_apply(self, du: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward(du)

    def jacobian_adjoint(self, dy: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        was_1d = dy.ndim == 1
        y = dy.reshape(-1, 6)
        b = y.shape[0]
        idx = self.node_indices.to(device=y.device)
        r = self.lever_arms.to(device=y.device, dtype=y.dtype).unsqueeze(0)  # [1, K, 3]
        df = y[:, :3].unsqueeze(1).expand(b, idx.numel(), 3)
        dtau = y[:, 3:].unsqueeze(1).expand(b, idx.numel(), 3)
        # Adjoint of `r x f` wrt `f` is `dtau x r` (since `<dtau, r x f> = <dtau x r, f>`).
        contrib = df + torch.linalg.cross(dtau, r.expand_as(dtau), dim=-1)  # [B, K, 3]
        out = torch.zeros((b, self.num_nodes, 3), device=y.device, dtype=y.dtype)
        out.index_add_(1, idx, contrib)
        flat = out.reshape(b, self.state_dim)
        return flat.squeeze(0) if was_1d else flat

    def fisher_weight(self, u: torch.Tensor | None = None) -> torch.Tensor:
        dev = u.device if u is not None else self.node_indices.device
        dt = u.dtype if u is not None else torch.float64
        if isinstance(self._sigma_obs, torch.Tensor):
            sig = self._sigma_obs.to(device=dev, dtype=dt).reshape(-1)
            if sig.numel() == 1:
                sig = sig.expand(6)
        else:
            sig = torch.full((6,), float(self._sigma_obs), device=dev, dtype=dt)
        return 1.0 / torch.clamp(sig * sig, min=1e-24)


class LidarRayOperator:
    """Sparse LiDAR ray-hit range/surface projection operator.

    For vector states (`channels == 3`, e.g., surface displacement fields), projects the
    interpolated hit-point vector onto each ray's unit direction `d_m`:
        `y_m = <d_m, sum_k w_{m,k} u[idx_{m,k}]>`.
    For scalar states (`channels == 1`, e.g., height/depth field), scales by optional `ray_cos`.
    """

    def __init__(
        self,
        num_nodes: int,
        indices: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
        ray_dirs: torch.Tensor | None = None,
        channels: int = 3,
        sigma_obs: float | torch.Tensor = 0.02,
        modality: str = "lidar",
    ) -> None:
        idx = indices.long()
        if idx.ndim == 1:
            idx = idx.unsqueeze(-1)
        m, k = idx.shape
        if weights is None:
            w_t = torch.ones((m, k), dtype=torch.float64) / float(k)
        else:
            w_t = weights.to(dtype=torch.float64)
            if w_t.ndim == 1:
                w_t = w_t.unsqueeze(-1)
        ch = int(channels)
        if ray_dirs is None:
            dirs = torch.ones((m, ch), dtype=torch.float64) / float(ch) ** 0.5
        else:
            dirs = ray_dirs.to(dtype=torch.float64).reshape(m, ch)
        self.num_nodes = int(num_nodes)
        self.channels = ch
        self.state_dim = self.num_nodes * ch
        self.obs_dim = m
        self.indices = idx
        self.weights = w_t
        self.ray_dirs = dirs
        self.modality = str(modality)
        self._sigma_obs = sigma_obs

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        was_1d = u.ndim == 1
        x = u.reshape(-1, self.num_nodes, self.channels)
        idx = self.indices.to(device=x.device)
        wts = self.weights.to(device=x.device, dtype=x.dtype)
        dirs = self.ray_dirs.to(device=x.device, dtype=x.dtype)
        # x[:, idx, :]: [B, M, K, C] -> weighted sum over K -> [B, M, C]
        interp = (x[:, idx, :] * wts.unsqueeze(0).unsqueeze(-1)).sum(dim=2)
        y = (interp * dirs.unsqueeze(0)).sum(dim=-1)  # [B, M]
        return y.squeeze(0) if was_1d else y

    def jacobian_apply(self, du: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward(du)

    def jacobian_adjoint(self, dy: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        was_1d = dy.ndim == 1
        y = dy.reshape(-1, self.obs_dim)
        b = y.shape[0]
        idx = self.indices.to(device=y.device)
        wts = self.weights.to(device=y.device, dtype=y.dtype)
        dirs = self.ray_dirs.to(device=y.device, dtype=y.dtype)
        # [B, M, 1, C] * [1, M, K, 1] -> [B, M*K, C]
        contrib = (
            (y.unsqueeze(-1) * dirs.unsqueeze(0)).unsqueeze(2)
            * wts.unsqueeze(0).unsqueeze(-1)
        ).reshape(b, -1, self.channels)
        out = torch.zeros((b, self.num_nodes, self.channels), device=y.device, dtype=y.dtype)
        out.index_add_(1, idx.reshape(-1), contrib)
        flat = out.reshape(b, self.state_dim)
        return flat.squeeze(0) if was_1d else flat

    def fisher_weight(self, u: torch.Tensor | None = None) -> torch.Tensor:
        dev = u.device if u is not None else self.indices.device
        dt = u.dtype if u is not None else torch.float64
        if isinstance(self._sigma_obs, torch.Tensor):
            sig = self._sigma_obs.to(device=dev, dtype=dt).reshape(-1)
            if sig.numel() == 1:
                sig = sig.expand(self.obs_dim)
        else:
            sig = torch.full((self.obs_dim,), float(self._sigma_obs), device=dev, dtype=dt)
        return 1.0 / torch.clamp(sig * sig, min=1e-24)


class CompositeSensorOperator:
    """Block-stacked multi-modal sensor fusion operator `[L_1; L_2; ...; L_K]`.

    Fuses heterogeneous sensors (e.g., IR thermography + tactile probes + F/T + acoustic mics)
    sharing one underlying physical state vector `u in R^{state_dim}` in a single Dual Woodbury solve.
    """

    def __init__(self, operators: Sequence[ObservationOperator], *, modality: str = "composite") -> None:
        ops = list(operators)
        if not ops:
            raise ValueError("CompositeSensorOperator requires at least one child operator")
        state_dim = ops[0].state_dim
        for op in ops[1:]:
            if op.state_dim != state_dim:
                raise ValueError(
                    f"child operator `{op.modality}` has state_dim={op.state_dim}, expected {state_dim}"
                )
        self.operators = ops
        self.state_dim = int(state_dim)
        self.obs_dim = int(sum(op.obs_dim for op in ops))
        self.modality = str(modality)
        self._slices: list[slice] = []
        off = 0
        for op in ops:
            self._slices.append(slice(off, off + op.obs_dim))
            off += op.obs_dim

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return torch.cat([op.forward(u) for op in self.operators], dim=-1)

    def jacobian_apply(self, du: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        return torch.cat([op.jacobian_apply(du, u=u) for op in self.operators], dim=-1)

    def jacobian_adjoint(self, dy: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        acc: torch.Tensor | None = None
        for op, sl in zip(self.operators, self._slices):
            part = op.jacobian_adjoint(dy[..., sl], u=u)
            acc = part if acc is None else (acc + part)
        assert acc is not None
        return acc

    def fisher_weight(self, u: torch.Tensor | None = None) -> torch.Tensor:
        return torch.cat([op.fisher_weight(u=u).reshape(-1) for op in self.operators], dim=0)


class OpticalEwaOperator:
    """Adapter exposing GLINT's optical Strang-Fix EWA + Log-Radiance HDR map as an `ObservationOperator`.

    Wraps an existing `MetricNyquistOrthogonalProjector` and per-frame `gates` dict so optical
    cinema HDR conforms to the exact same `ObservationOperator` interface as physical sensors
    with zero overhead on the dense `[B, C, H, W]` CUDA/Triton path.
    """

    def __init__(
        self,
        projector: Any,
        gates: dict[str, Any],
        shape_bchw: tuple[int, int, int, int],
        *,
        modality: str = "optical_hdr",
    ) -> None:
        self.projector = projector
        self.gates = gates
        self.shape_bchw = tuple(int(d) for d in shape_bchw)
        n = 1
        for d in self.shape_bchw:
            n *= d
        self.state_dim = n
        self.obs_dim = n
        self.modality = str(modality)

    def _to_4d(self, vec: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if vec.ndim == 4:
            return vec, False
        return vec.reshape(self.shape_bchw), True

    def _decode_jac(self, u4: torch.Tensor | None) -> torch.Tensor | None:
        if not self.projector.linear_hdr_tangent or u4 is None:
            return None
        from glint.projector import LogRadianceCodec

        jac = LogRadianceCodec.decode_jacobian(u4, max_abs_u=10.0)
        return torch.where(torch.abs(u4) < 10.0, jac, torch.zeros_like(jac))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        u4, was_flat = self._to_4d(u)
        if self.projector.linear_hdr_tangent:
            from glint.projector import LogRadianceCodec

            x = LogRadianceCodec.decode(u4)
        else:
            x = u4
        if self.gates["has_sub_nyquist"]:
            y = self.projector.apply_ewa(x, self.gates["ewa_weights"], self.gates["gather_indices"])
        else:
            y = x
        return y.reshape(-1) if was_flat else y

    def jacobian_apply(self, du: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        du4, was_flat = self._to_4d(du)
        u4 = None if u is None else self._to_4d(u)[0]
        jac = self._decode_jac(u4)
        v = du4 * jac if jac is not None else du4
        if self.gates["has_sub_nyquist"]:
            out = self.projector.apply_ewa(v, self.gates["ewa_weights"], self.gates["gather_indices"])
        else:
            out = v
        return out.reshape(-1) if was_flat else out

    def jacobian_adjoint(self, dy: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        dy4, was_flat = self._to_4d(dy)
        u4 = None if u is None else self._to_4d(u)[0]
        if self.gates["has_sub_nyquist"]:
            g = self.projector.apply_ewa_adjoint(dy4, self.gates["ewa_weights"], self.gates["gather_indices"])
        else:
            g = dy4
        jac = self._decode_jac(u4)
        if jac is not None:
            g = g * jac
        return g.reshape(-1) if was_flat else g

    def fisher_weight(self, u: torch.Tensor | None = None) -> torch.Tensor:
        u4 = None if u is None else self._to_4d(u)[0]
        m_sqrt, _ = self.projector._compute_obs_weight_sqrt(self.gates, u4)
        b, c, h, w = self.shape_bchw
        return (m_sqrt * m_sqrt).expand(b, c, h, w).reshape(-1)


__all__ = [
    "BlockAverageSensorOperator",
    "CompositeSensorOperator",
    "ForceTorqueOperator",
    "LidarRayOperator",
    "LinearMatrixOperator",
    "ObservationOperator",
    "OpticalEwaOperator",
    "PointProbeOperator",
    "verify_operator_adjoint",
]
