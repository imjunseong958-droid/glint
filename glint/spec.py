"""Pure-Python (zero-torch) GLINT 0002 architectural specification — Single Source of Truth.

GLINT — Geometric Log-radiance Invariant Nyquist Transport.

Versioning policy: GLINT uses 4-digit zero-padded sequential revisions (`0001`, `0002`, ...),
matching GEODE's model-centric versioning policy. Industrial Kerf consumes GLINT strictly
through the Posterior v2 (`/v2`) protocol and `.kpb2` tensor contract (plus optional `.kmdl`
v2 capsules for local native runtimes), keeping PyTorch/CUDA training and inference decoupled
from the Rust engine.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

GLINT_MODEL_FAMILY = "glint"
GLINT_MODEL_GENERATION = 2  # Bump by +1 on every GLINT revision (0001 -> 0002 -> ...)
GLINT_MODEL_VERSION = f"{GLINT_MODEL_GENERATION:04d}"
GLINT_POSTERIOR_PROTOCOL_VERSION = 2

# Canonical Posterior v2 conditioning modes supported by GLINT.
GLINT_MODES: tuple[str, ...] = (
    "forward",
    "inverse",
    "relight",
    "harmonize",
    "complete",
    "compose_4d",
)
MODE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(GLINT_MODES)}

# Exact Stream A + Stream B physical conditioning channel layout (32 channels = 3 x_t + 29 cond_phys).
#   - x_t:              3  (current signed log-radiance state u_t)
#   - base_log_rgb:     3  (deterministic physical + Metric-Nyquist Kalman base phi(L_init))
#   - indirect_diffuse: 3  (Layer 1 Split RC diffuse GI in log-radiance)
#   - indirect_specular:3  (Layer 1 RCPG glossy reflection / Fresnel transmission in log-radiance)
#   - volume_radiance:  3  (Layer 1+2 Volumetric RC-DSA multi-scattering + blackbody in log-radiance)
#   - sss_radiance:     3  (Layer 2 GEODE Screened-Poisson Mesh SSS in log-radiance)
#   - normals_cam:      3  (unit camera-space surface normals)
#   - depth_log:        1  (log1p(depth_m), 0 where infinite/invalid)
#   - pbr:              4  (roughness, metallic, ao, emissive)
#   - disocclusion:     1  ([0, 1] newly uncovered mask)
#   - m_obs:            1  (free-generation weight tau / (Lambda + tau), 0 on hard-locked pixels)
#   - log_lam_max:      1  (log1p(lambda_max) of pullback metric G = J^T J)
#   - log_lam_min:      1  (log1p(lambda_min) of pullback metric G = J^T J)
#   - orient_cos2t:     1  (rotation-invariant cos(2*theta) of principal eigenvector u_max)
#   - orient_sin2t:     1  (rotation-invariant sin(2*theta) of principal eigenvector u_max)
GLINT_COND_PHYS_CHANNELS = 29
GLINT_IN_PHYS_CHANNELS = 3 + GLINT_COND_PHYS_CHANNELS  # 32

# Posterior v2 tensor requirements matching `kerf_generate_api::posterior::CATALOG`.
GLINT_REQUIRED_TENSORS: tuple[str, ...] = ("direct_radiance",)
GLINT_OPTIONAL_TENSORS: tuple[str, ...] = (
    "indirect_diffuse",
    "indirect_specular",
    "volume_radiance",
    "sss_radiance",
    "footage_rgb",
    "footage_alpha",
    "normals_cam",
    "depth",
    "world_xyz",
    "canonical_xyz",
    "pbr",
    "motion_bwd",
    "disocclusion",
    "precision",
    "residual",
    "anisotropy",
    "entity_id",
)
GLINT_OUTPUT_TENSORS: tuple[str, ...] = ("hdr_linear_rgb", "confidence")


@dataclass(frozen=True)
class GlintConfig:
    """Architecture and physics-projection configuration for GLINT 0002."""

    # Multi-scale pixel-preserving U-Net widths (1x, 1/2x, 1/4x, 1/8x)
    base_dim: int = 32
    mem_dim: int = 16
    time_dim: int = 64
    ref_dim: int = 32
    fno_modes: int = 12  # Resolution-agnostic 2D Fourier mixing modes at 1/8x bottleneck
    max_ref_tokens: int = 128

    # GLINT 0002 Metric-Nyquist Orthogonal Null-Space Projector
    #   H(u) = I + A(u)^T A(u),  Pi(v) = v - A^T (I + A A^T)^{-1} A v
    ewa_radius: int = 2
    prior_tau: float = 1.0
    proj_cg_iters: int = 8
    proj_lock_stiffness: float = 1000.0  # Effective Lambda/tau on stretched hard-observed pixels
    linear_hdr_tangent: bool = True  # Project in Riemannian linear-HDR tangent space J_phi^{-1}(u)
    strang_fix_ewa: bool = True  # Hann-windowed parity-balanced EWA with exact zero Nyquist leakage
    fisher_exposure_norm: bool = True  # Relative-exposure Fisher metric W_obs(u) = (1 + |L_G phi^{-1}(u)|)^{-2}
    dual_woodbury_proj: bool = True  # Dual Woodbury solver Pi = I - A^T (I + A A^T)^{-1} A
    frozen_tangent_bridge: bool = True  # Anchor flat Euclidean Schrödinger Bridge metric at H(x_0)
    gn_retract_steps: int = 1  # Post-ODE Gauss-Newton retraction steps onto nonlinear linear-HDR manifold
    physics_anchor_weight: float = 0.0  # Optional low-freq Layer 1+2 physical anchor on unobserved CG pixels

    # Residual Schrödinger Bridge / Rectified Flow parameters
    nfe_steps: int = 2
    bridge_sigma: float = 0.08
    init_noise_sigma: float = 0.20  # Stochastic null-space initial noise std in H(x_0)^{-1}
    residual_x1_param: bool = True  # Predict clean residual in Range(Pi) -> exact zero-init homotopy + multimodal sampling
    logit_normal_time: bool = True  # Logit-Normal(0, 1) training time sampling concentrating on mid-t
    wavelet_loss_weight: float = 0.10  # Exposure-adaptive multi-scale Haar detail + local energy loss weight
    sampler_method: str = "heun"
    use_canonical_refs: bool = True
    use_fno_bottleneck: bool = True

    @classmethod
    def nano(cls) -> "GlintConfig":
        """Ultra-compact (~0.6M params) preset for CPU tests, CI invariants, and ablations."""
        return cls(
            base_dim=24,
            mem_dim=12,
            time_dim=48,
            ref_dim=24,
            fno_modes=8,
            max_ref_tokens=64,
            nfe_steps=2,
            proj_cg_iters=8,
        )

    @classmethod
    def base(cls) -> "GlintConfig":
        """Studio real-time 1080p preset (~18M params, 2-4 NFEs, zero spatial VAE)."""
        return cls(
            base_dim=96,
            mem_dim=32,
            time_dim=128,
            ref_dim=64,
            fno_modes=16,
            max_ref_tokens=256,
            nfe_steps=4,
            proj_cg_iters=8,
        )

    @classmethod
    def pro(cls) -> "GlintConfig":
        """4K cinema mastering preset (~70M params, ~200x lighter than 14B video DiTs)."""
        return cls(
            base_dim=192,
            mem_dim=48,
            time_dim=256,
            ref_dim=96,
            fno_modes=20,
            max_ref_tokens=384,
            nfe_steps=4,
            proj_cg_iters=10,
        )

    @classmethod
    def preset(cls, name: str) -> "GlintConfig":
        key = name.strip().lower()
        if key in ("nano", "tiny"):
            return cls.nano()
        if key == "base":
            return cls.base()
        if key == "pro":
            return cls.pro()
        raise ValueError(f"unknown GLINT preset `{name}` (expected nano, base, or pro)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GlintConfig":
        known = cls().__dict__.keys()
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)
