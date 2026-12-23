"""Pure-Python (zero-torch) GLINT 0003 (`GLINT-Physics`) architectural specification — Single Source of Truth.

GLINT — Geometric Log-radiance Invariant Nyquist Transport & Universal Observation-Space Posterior.

Versioning policy: GLINT uses 4-digit zero-padded sequential revisions (`0001`, `0002`, `0003`, ...),
matching GEODE's model-centric versioning policy. Industrial Kerf consumes GLINT strictly
through the Posterior v2 (`/v2`) protocol and `.kpb2` tensor contract (plus `.kmdl` v2 capsules
for local native runtimes), keeping PyTorch/CUDA training and inference decoupled from the Rust
engine while supporting both optical HDR cinema (`glint`, backward-compatible with `0002` capsules)
and physical Real2Sim sensor inversion (`glint-physics`, `0003`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

GLINT_MODEL_FAMILY = "glint"
GLINT_MODEL_GENERATION = 3  # Bump by +1 on every GLINT revision (0001 -> 0002 -> 0003 -> ...)
GLINT_MODEL_VERSION = f"{GLINT_MODEL_GENERATION:04d}"
GLINT_POSTERIOR_PROTOCOL_VERSION = 2

# Canonical Posterior v2 optical conditioning modes supported by GLINT.
GLINT_MODES: tuple[str, ...] = (
    "forward",
    "inverse",
    "relight",
    "harmonize",
    "complete",
    "compose_4d",
)
# Physical Real2Sim & PDE-constrained posterior modes (`Mode::Real2Sim` + `Mode::Inverse`).
GLINT_PHYSICS_MODES: tuple[str, ...] = (
    "real2sim",
    "inverse",
)
GLINT_ALL_MODES: tuple[str, ...] = GLINT_MODES + ("real2sim",)
MODE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(GLINT_MODES)}

# Supported observation modalities for universal `ObservationOperator` (`L_obs`).
GLINT_SENSOR_MODALITIES: tuple[str, ...] = (
    "optical_hdr",
    "ir_thermography",
    "tactile_array",
    "lidar",
    "force_torque",
    "acoustic_mic",
    "composite",
)

# Exact Stream A + Stream B physical conditioning channel layout (38 channels = 3 x_t + 35 cond_phys).
#   - x_t:              3  (current signed log-radiance state u_t)
#   - base_log_rgb:     3  (deterministic physical + Metric-Nyquist Kalman base phi(L_init))
#   - indirect_diffuse: 3  (Layer 1 Split RC diffuse GI in log-radiance)
#   - indirect_specular:3  (Layer 1 RCPG glossy reflection / Fresnel transmission in log-radiance)
#   - volume_radiance:  3  (Layer 1+2 Volumetric RC-DSA multi-scattering + blackbody in log-radiance)
#   - sss_radiance:     3  (Layer 2 GEODE Screened-Poisson Mesh SSS in log-radiance)
#   - normals_cam:      3  (unit camera-space surface normals)
#   - depth_log:        1  (log1p(depth_m), 0 where infinite/invalid)
#   - pbr:              4  (roughness, metallic, ao, log1p(emissive))
#   - disocclusion:     1  ([0, 1] newly uncovered mask)
#   - m_obs:            1  (free-generation weight tau / (Lambda + tau), 0 on hard-locked pixels)
#   - log_lam_max:      1  (log1p(lambda_max) of pullback metric G = J^T J)
#   - log_lam_min:      1  (log1p(lambda_min) of pullback metric G = J^T J)
#   - orient_cos2t:     1  (rotation-invariant cos(2*theta) of principal eigenvector u_max)
#   - orient_sin2t:     1  (rotation-invariant sin(2*theta) of principal eigenvector u_max)
#   - albedo:           3  (diffuse reflectance, 1 where nobody said)
#   - light_log:        3  (log1p of the diffuse light that came to the surface: no texture is in it)
# A net without `surface_light` has the first 29 alone, and no pbr in them.
GLINT_COND_PHYS_CHANNELS = 35
GLINT_COND_BEFORE_SURFACES = 29
GLINT_IN_PHYS_CHANNELS = 3 + GLINT_COND_PHYS_CHANNELS  # 38

# Posterior v2 optical tensor requirements matching `kerf_generate_api::posterior::CATALOG`.
GLINT_REQUIRED_TENSORS: tuple[str, ...] = ("direct_radiance",)
GLINT_OPTIONAL_TENSORS: tuple[str, ...] = (
    "indirect_diffuse",
    "indirect_specular",
    "volume_radiance",
    "sss_radiance",
    "albedo",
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

# Posterior v2 physical sensor tensor declarations matching `PHYSICS_CATALOG` in `glint/kpb2.py`
# and `kerf_generate_api::posterior::CATALOG`.
GLINT_PHYSICS_REQUIRED_TENSORS: tuple[str, ...] = ()
GLINT_PHYSICS_OPTIONAL_TENSORS: tuple[str, ...] = (
    "ir_temperature",
    "tactile_normal",
    "tactile_shear",
    "lidar_range",
    "force_torque",
    "acoustic_pressure",
    "obs_values",
    "obs_variance",
    "obs_mask",
    "pde_state_nom",
    "source_prior_var",
)
GLINT_PHYSICS_OUTPUT_TENSORS: tuple[str, ...] = (
    "pde_state_posterior",
    "pde_source_posterior",
    "pde_uncertainty",
    "pde_residual",
    "confidence",
)


@dataclass(frozen=True)
class GlintConfig:
    """Architecture and physics-projection configuration for optical GLINT (`0002`/`0003`)."""

    # Multi-scale pixel-preserving U-Net widths (1x, 1/2x, 1/4x, 1/8x)
    base_dim: int = 32
    depth: int = 1  # Residual blocks at each level, on the way down and up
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
    init_noise_sigma: float = 0.06  # Stochastic null-space initial noise std in H(x_0)^{-1}
    residual_x1_param: bool = True  # Predict clean residual in Range(Pi) -> exact zero-init homotopy + multimodal sampling
    logit_normal_time: bool = True  # Logit-Normal(0, 1) + t=0 endpoint training time sampling
    # Train on the correction itself and project once, on what is served. False in files from before.
    project_once: bool = False
    # Seek the mean of the light, not of its logarithm. False in files from before.
    mean_light_loss: bool = False
    # Know the surface's colour and material, and change the light on it apart from it
    # (`glint.model.light_on_surface`). False in files from before.
    surface_light: bool = False
    # How much of the net's change is served: where the frame is all surfaces, and where it is all
    # open sky. Between the two it is between them (`glint.train.trust_in`).
    trust: tuple[float, float] = (1.0, 1.0)
    wavelet_loss_weight: float = 0.04  # Exposure-adaptive multi-scale Haar detail + local energy loss weight
    sampler_method: str = "heun"
    use_canonical_refs: bool = True
    use_fno_bottleneck: bool = True

    @classmethod
    def sized(cls, width: int, depth: int = 1) -> "GlintConfig":
        """The one shape GLINT has, at any size: every width in it follows from `width`.

        What is not a size (how many steps it samples in, how it is projected, how far across a
        frame its bottleneck mixes) is the same at each, so what is found out on a small one is
        true of a large one.
        """
        if width < 8 or width % 8 or depth < 1:
            raise ValueError(f"a width is a multiple of 8 and a depth 1 or more, not {width} and {depth}")
        return cls(
            base_dim=width,
            depth=depth,
            mem_dim=width // 2,
            time_dim=2 * width,
            ref_dim=width,
            fno_modes=8,
            max_ref_tokens=64,
            nfe_steps=2,
            proj_cg_iters=8,
            project_once=True,
            mean_light_loss=True,
            surface_light=True,
        )

    @classmethod
    def research(cls) -> "GlintConfig":
        """Small and quick to train: what every idea is tried and measured on first."""
        return cls.sized(24)

    @classmethod
    def scaled(cls) -> "GlintConfig":
        """The one to ship: the research model grown as far as it still gains (`glint study`)."""
        return cls.sized(96, 2)

    @classmethod
    def preset(cls, name: str) -> "GlintConfig":
        """`research`, `scaled`, or any other size as `<width>x<depth>`."""
        key = name.strip().lower()
        if key == "research":
            return cls.research()
        if key == "scaled":
            return cls.scaled()
        width, _, depth = key.partition("x")
        if width.isdigit() and depth.isdigit():
            return cls.sized(int(width), int(depth))
        raise ValueError(
            f"unknown GLINT size `{name}`: `research`, `scaled` or `<width>x<depth>`, as `48x1` "
            "(`nano` was `research`; a trained `base` or `pro` is loaded by its own file)"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GlintConfig":
        known = cls().__dict__.keys()
        filtered = {k: v for k, v in raw.items() if k in known}
        if "trust" in filtered:
            walled, open_sky = filtered["trust"]
            filtered["trust"] = (float(walled), float(open_sky))
        return cls(**filtered)


@dataclass(frozen=True)
class GlintPhysicsConfig:
    """Configuration for `GLINT-Physics` (`0003`) Physics-Metric Dual Woodbury & Real2Sim inversion."""

    modality: str = "ir_thermography"
    sigma_obs: float = 0.08
    sigma_prior: float = 5.0
    prior_kind: str = "irls_sparse"  # "isotropic", "diagonal", "spde_matern", "irls_sparse"
    prior_corr_length: float = 1.5
    prior_spde_power: int = 1
    passivity_lower: float | None = 0.0
    passivity_upper: float | None = None
    active_set_iters: int = 8
    irls_iters: int = 3
    irls_eps: float = 0.02
    gn_steps: int = 3
    direct_schur_max_dim: int = 1024
    cg_iters: int = 64
    cg_tol: float = 1e-10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GlintPhysicsConfig":
        known = cls().__dict__.keys()
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)
