# GLINT 0002 — Geometric Log-radiance Invariant Nyquist Transport

`GLINT` is the standalone custom Layer-3 residual generative posterior for [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf), decoupled from the Rust engine via the **Posterior v2 (`/v2`)** protocol and `.kpb2` / `.kmdl` contracts (following the same model-centric architecture as `geode`).

## Why GLINT Exists

In Industrial Kerf's 3-layer stack, Layer 1 (`ZeroModel + Radiance Cascades`) and Layer 2 (`GEODE 0003`) already solve deterministic direct lighting, diffuse GI, glossy reflections (RCPG), volumetric multi-scattering, subsurface scattering, and 4D physics. Rather than asking a 14B latent video DiT to re-synthesize global illumination from Gaussian noise, **GLINT operates directly in invertible signed log-radiance HDR space (zero spatial VAE)** and learns only the bounded epistemic residual (sub-Nyquist micro-detail, disoccluded completion, camera sensor finish) in **1–4 NFEs**.

## Key Mathematical Design (`0002`)

1. **Strang–Fix Zero-Nyquist Windowed EWA + Fisher–Exposure Dual Woodbury Projector** ($\Pi = H(u)^{-1}$):
   Upgrades `GLINT 0001`'s truncated-Gaussian primal CG projector with:
   - **Strang–Fix Hann-Windowed Parity-Balanced EWA**: enforces $\hat{L}_G(\pi) = 0$ while keeping $w_k \ge 0$, $\sum_k w_k = 1$, and exact adjoint $\langle y, L_G x \rangle = \langle L_G^\top y, x \rangle$ (eliminating the 92% high-frequency attenuation of truncated Gaussian EWA at $\gamma = 1000$).
   - **Relative-Exposure Fisher Metric**: $W_{\text{obs}}(u) = (1 + |L_G \phi^{-1}(u)|)^{-2}$ preserves $\ker(L_G J(u))$ identically while keeping $\kappa(H)$ exposure-invariant across 5+ decades of sunlit HDR (`0.05 <-> 500.0`).
   - **Dual Woodbury Solver with Symmetry-Adaptive Fisher–Spectral PCG**: solves $S = I + A A^\top$ via an unconditionally SPD $D_2$-Mirror-DCT / $C_2$-Zero-Padded Fisher–Spectral preconditioner and returns $\Pi(v) = v_u - A^\top S^{-1} (A v_u)$, passing high-frequency sub-Nyquist modes untouched in 0 CG iterations and matching primal $H^{-1}$ algebraically.
2. **Stochastic Null-Space $x_1$-Residual Flow + Lagrangian Noise Transport + 1-Step Gauss–Newton Retraction**:
   - Initializes $z_0 = x_0 + \sigma_0 \varepsilon_0$ from the Frozen-Tangent Perturb-and-MAP Dual sampler $\varepsilon_0 = \tilde{\eta}_1 - A^\top S^{-1}(A \tilde{\eta}_1 - \eta_2)$ ($\operatorname{Cov}(\varepsilon_0) = H(x_0)^{-1}$) and predicts the projected clean residual $\hat{\Delta}_\theta \in \operatorname{Range}(\Pi)$ with induced ODE velocity $v_\theta = (x_0 + \hat{\Delta}_\theta - x_t)/(1 - t)$ — preserving bit-exact step-0 homotopy ($\hat{\Delta}_\theta \equiv 0 \Rightarrow x(1) = x_0$) while enabling multimodal high-frequency synthesis in $\ker(L_G)$ with Logit-Normal time sampling, active-masked multi-scale Haar wavelet detail/energy loss, coupled ReFlow distillation, and variance-preserving Lagrangian motion-warped noise across video frames.
   - Applies a single post-ODE Gauss–Newton retraction $\Delta u = -A^\top S(u_{\text{pred}})^{-1} r$ onto the nonlinear linear-HDR observation manifold $L_G \phi^{-1}(u) = y_{\text{obs}}$, eliminating 2nd-order curvature drift while staying strictly orthogonal to the high-frequency sub-Nyquist detail subspace.
3. **Canonical-Space 3D Reference Cross-Attention + Resolution-Agnostic Factorized Group-AFNO**:
   Consumes Posterior v2 `paired_refs` (`ref_rgb`, `ref_canonical_xyz`, `ref_mask`) at `1/4` scale in $O(HW \cdot M)$, mixes global context at `1/8` scale via Factorized Group-AFNO in $O(HW \log(H + W))$ across arbitrary resolutions (`64²` to `4K`, trained at `256×256` on CUDA so all 16 Base spectral modes receive full gradients), and zero-initializes `out_proj` for bit-exact step-0 homotopy (`E_obs = 0`).

> **Formal Verification Note**: Newly derived claims (Strang–Fix parity-balanced EWA passband bound, Symmetry-Adaptive Mirror-DCT / Zero-Padded Fisher–Spectral Dual Woodbury preconditioner, post-ODE Gauss–Newton retraction curvature bound, and stochastic $x_1$-residual ODE zero-init homotopy / Lagrangian unit-variance noise transport) are numerically verified in tests and currently **unverified** by a theorem prover (Lean 4 is not installed in this environment).

## Model Family (`GLINT 0002`)

GLINT has one shape in two sizes. An idea is tried and measured on the **research** model, which trains in minutes. The **scaled** model is the same net grown wider and deeper: the steps it samples in, its projector and its spectral modes stay as they are, so what holds on the small one is worth trying on the large one.

| Model | `width x depth` | Parameters | FP16 size | Work at 1080p, one evaluation |
|---|---|---:|---:|---:|
| `research` | `24x1` | 880,264 | 1.68 MB | 167 GMAC |
| `scaled` | `96x2` | 21,824,788 | 41.63 MB | 4,336 GMAC |

Any other size is `--preset <width>x<depth>`. The size of `scaled` is a starting point, not a measured best: no GPU run has chosen it yet. `glint study` is how to choose it. It trains each size on the same files for as long, scores each on scenes it was not trained on, and says what share of the error twice the parameters take off:

```bash
glint study --sizes research,48x1,96x1,96x2 --kpb2-dir ./kerf_kpb2 --held-dir ./held_rooms --held-dir ./held_open --stage1 20000 --batch-size 16 --device cuda --out study.json
```

## Quick Start & Kaggle `GPU T4 x2` Training

```bash
pip install -e ".[dev]"
pytest -v

# Run quantitative mathematical, sunlit HDR passband, & GN retraction benchmarks
glint benchmark --size 48

# Random rooms with every light Kerf sends, a quarter of them open ground under a sun; projects of
# your own can go beside them
glint make-rooms --out-dir ./rooms --count 400 --frames 8

# The data to train on: what a live Kerf session sends the model, and a path-traced target beside
# it. An hour on four CPU cores. The Kerf that makes it is to be the one the model will serve:
# files from before industrial-kerf#880 have no motion_bwd, and are to be made again
kerf posterior dataset rooms/* --each 8 --scale 0.5 --target across=2,paths=4 -o kerf_kpb2

# Pictures, for texture and footage: CC0 linear HDRIs + PBR albedo textures via keyless public APIs
glint fetch-data --out-dir ./hdris --sources polyhaven_hdris,ambientcg_hdris,polyhaven_textures

# Pictures first, then Kerf's files from there; the steps are for a trial, more are better
glint train --preset research --image-dir ./hdris --height 256 --width 256 --batch-size 16 --stage1 400 --stage2 120 --stage3 120 --device cuda --out glint_pictures.kmdl --out-pt glint_pictures.pt
glint train --init-checkpoint glint_pictures.pt --kpb2-dir ./kerf_kpb2 --batch-size 16 --stage1 800 --stage2 240 --stage3 240 --device cuda --out glint_research.kmdl

# Serve Posterior v2 (/v2) for Industrial Kerf (`protocol: "posterior-v2"`)
glint serve --data /tmp/glint-data --listen 127.0.0.1:8191 --kmdl glint_research.kmdl
```

Once the research model says the data is right, `--preset scaled` trains the large one the same way.

**What to train on.** Kerf's files teach light. Pictures teach texture and footage, not light: a picture is its own target and its own light, cut out of a panorama, so the net never sees a scene's reflected light, normals, depth or materials. Mean error against a path-traced target, as a share of its light, on Kerf scenes no net was trained on (the research model, 800 stage-1 steps in all, one frame a scene, 128×72, CPU; two numbers are two seeds):

| Trained on | 24 rooms | 40 with every light | 10 under a sky |
|---|---|---|---|
| Nothing: the engine's own picture | 4.52% | 4.26% | 2.94% |
| 440 Kerf scenes | 3.46%, 3.50% | 3.22%, 3.25% | 3.06%, 3.08% |
| 160 Kerf scenes | 3.52% | 3.32% | 2.98% |
| 40 Kerf scenes | 3.86% | 3.53% | 3.11% |
| Pictures for half the steps, then 440 Kerf scenes | 3.60%, 3.63% | 3.38%, 3.41% | 3.05%, 3.12% |
| Pictures for half the steps, then 40 Kerf scenes | 3.78%, 3.70% | 3.57%, 3.44% | 3.36%, 3.10% |
| Both at once, 7 batches of 10 from Kerf's 440 | 3.84%, 3.88% | 3.53%, 3.59% | 3.12%, 3.21% |

- **Pictures first, not both at once.** Mixed in, they spoil the light most. Before Kerf's files they cost little, and nothing where there are few of those. For light alone, leave them out.
- **`paths=4` is enough.** Targets four times as clean (`paths=16`) taught 160 rooms no better: 3.52% and 3.58%, against 3.53% and 3.55%.
- **Every light has to be there.** Trained on rooms without smoke or skin, a net is worse than the engine where those are: 4.46% and 4.52% of the light there, against the engine's 4.13%. With them it is 3.70% and 4.11%.
- **Size does not show in so short a run.** 0.4, 0.9 and 3.5 million parameters came within 0.1% of each other.

What this does not say: under a sky no net here beat the engine yet. Nothing here measured texture, footage, or how steady a sequence is, and so not what pictures are worth there.

For dual-GPU cloud training, upload [`notebooks/glint_kaggle_suite.ipynb`](notebooks/glint_kaggle_suite.ipynb) to Kaggle with **Accelerator: GPU T4 x2**, **Internet: ON**, and a read-only GitHub PAT stored in Kaggle Secrets as `GITHUB_TOKEN`. Attach a dataset of Kerf's `.kpb2` files with **Add Input**: it is what teaches the net light. When nothing is attached under `/kaggle/input`, the notebook still runs, on pictures alone: Cell 1 fetches CC0 linear HDRIs and photoscanned PBR albedo textures via keyless public APIs (**Powered by [Poly Haven](https://polyhaven.com)**, **[ambientCG](https://ambientcg.com)**, and optional Hugging Face `leodriesch/open-hdri-1k` / Openverse CC0) into `/tmp/glint_open_data`, trains the research model on both GPUs at `256×256` (`TRAIN_SIZES` adds the scaled one), runs held-out HDR benchmarks, and exports verified FP16 `.kmdl` capsules. Any `.kpb2` bundles, local HDR/SDR folders, or Phase-1 `glint_{size}.{pt,kmdl}` fine-tuning checkpoints attached under `/kaggle/input` are still auto-discovered automatically.

> **Open Asset Credits**: Live API pretraining data uses CC0 1.0 assets powered by [Poly Haven](https://polyhaven.com) (free and CC0 thanks to donations: https://polyhaven.com/support-us) and [ambientCG](https://ambientcg.com).

