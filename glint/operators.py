"""ObservationOperator (`L_obs`) protocol and optical EWA adapter for GLINT.

Exposes GLINT's optical Strang-Fix EWA + Log-Radiance HDR observation map (`OpticalEwaOperator`)
under a minimal tangent/adjoint protocol:
- `forward(u) -> y`
- `jacobian_apply(du, u=None) -> dy` (`L_obs J(u) du`)
- `jacobian_adjoint(dy, u=None) -> g` (`J(u)^T L_obs^T dy`)
- `fisher_weight(u=None) -> W_obs` (observation inverse-variance / Fisher metric)

satisfying the exact adjoint identity `<dy, jacobian_apply(du, u)> == <jacobian_adjoint(dy, u), du>`
to machine precision. Deterministic physical sensor operators live in Rust (`gauge-sim::sensors`).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch


@runtime_checkable
class ObservationOperator(Protocol):
    """Protocol for an observation operator `L_obs` with exact tangent and adjoint maps."""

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


class OpticalEwaOperator:
    """Adapter exposing GLINT's optical Strang-Fix EWA + Log-Radiance HDR map as an `ObservationOperator`.

    Wraps an existing `MetricNyquistOrthogonalProjector` and per-frame `gates` dict with zero
    overhead on the dense `[B, C, H, W]` CUDA/Triton path.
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
    "ObservationOperator",
    "OpticalEwaOperator",
    "verify_operator_adjoint",
]
