# GLINT 0001 — Geometric Log-radiance Invariant Nyquist Transport

`GLINT` is the standalone custom Layer-3 residual generative posterior for [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf), decoupled from the Rust engine via the **Posterior v2 (`/v2`)** protocol and `.kpb2` / `.kmdl` contracts (following the same model-centric architecture as `geode`).

## Why GLINT Exists

In Industrial Kerf's 3-layer stack, Layer 1 (`ZeroModel + Radiance Cascades`) and Layer 2 (`GEODE 0003`) already solve deterministic direct lighting, diffuse GI, glossy reflections (RCPG), volumetric multi-scattering, subsurface scattering, and 4D physics. Rather than asking a 14B latent video DiT to re-synthesize global illumination from Gaussian noise, **GLINT operates directly in invertible signed log-radiance HDR space (zero spatial VAE)** and learns only the bounded epistemic residual (sub-Nyquist micro-detail, disoccluded completion, camera sensor finish) in **1–4 NFEs**.

## Key Mathematical Design (`0001`)

1. **Exact SPD Metric-Nyquist Null-Space Projector** ($\Pi = H(u)^{-1}$):
   Replaces non-idempotent heuristic $(I - L_G)$ filtering (which leaks up to 25% of mid-low frequency energy back into observed footage) with the exact Woodbury / Bayesian posterior covariance operator:
   $$H(u) = I + \frac{1}{\tau} J(u)\, L_G^\top \operatorname{diag}(\Lambda_{\text{eff}})\, L_G\, J(u)$$
   solved matrix-free via Jacobi-preconditioned CG using an exact replicate-clamped adjoint pair $(L_G, L_G^\top)$. Includes the log-to-linear Jacobian $J(u) = e^{|u|}$ so linear-HDR low-frequency observations stay invariant across high-contrast specular edges.
2. **Exact Perturb-and-MAP Schrödinger Bridge Sampling** (Papandreou & Yuille, 2010):
   Draws $\xi = \eta_1 + A^\top \eta_2$ ($\eta_1, \eta_2 \sim \mathcal{N}(0, I)$) and solves $H \varepsilon = \tilde{\xi}$ in a single PCG solve, yielding exact Gaussian bridge noise with $\operatorname{Cov}(\varepsilon) = H^{-1}$ matched to the Riemannian observation metric (zero noise on hard-locked pixels, unit isotropic noise on unobserved CG, null-space-restricted noise on stretched observed pixels).
3. **Canonical-Space 3D Reference Cross-Attention**:
   Consumes Posterior v2 `paired_refs` (`ref_rgb`, `ref_canonical_xyz`, `ref_mask`) at `1/4` scale via 3D rest-frame Euclidean RBF + feature cross-attention in $O(HW \cdot M)$ time.
4. **Resolution-Agnostic 2D Spectral Bottleneck (FNO-2D)** + **Exact Zero-Init Homotopy**:
   Global receptive field at `1/8` scale in $O(HW \log HW)$ across arbitrary resolutions (`64²` to `4K`), with zero-initialized velocity head so an untrained model collapses bit-for-bit to the Layer 1+2 + Metric-Nyquist Kalman/EWA base (`E_obs = 0`).

> **Formal Verification Note**: Newly derived claims (Riemannian tangent linear-HDR drift bound and curved-manifold Schrödinger Bridge step error) are currently **unverified** by a theorem prover (Lean 4 is not installed in this environment).

## Model Family (`GLINT 0001`)

| Tier | Config `(base_dim, mem_dim, ref_dim, F-FNO modes)` | Parameters | FP16 Size | vs. 14B Video DiT |
|---|---|---:|---:|---:|
| `GLINT 0001 Nano` | `(24, 12, 24, 8)` | `880,264` | `1.68 MB` | `~15,900×` lighter |
| `GLINT 0001 Base` | `(96, 32, 64, 16)` | `14,081,796` | `26.86 MB` | `~994×` lighter |
| `GLINT 0001 Pro` | `(192, 48, 96, 20)` | `57,173,492` | `109.05 MB` | `~245×` lighter |

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v

# Run quantitative mathematical & projector benchmarks
glint benchmark --size 48

# Train a Nano capsule on self-supervised sub-Nyquist sequences
glint train --preset nano --stage1 50 --stage2 20 --stage3 20 --out glint_nano.kmdl

# Serve Posterior v2 (/v2) for Industrial Kerf (`protocol: "posterior-v2"`)
glint serve --data /tmp/glint-data --listen 127.0.0.1:8191 --preset base --kmdl glint_base.kmdl
```
