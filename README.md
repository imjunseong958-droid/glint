# GLINT 0003 — Null-Space Rectified Flow / Diffusion Realism Residual Oracle

`GLINT` is the standalone observation-space realism residual oracle for [GAUGE](https://github.com/imjunseong958-droid/gauge), embedded natively inside the Rust/WGPU engine (`crates/compute/gauge-glint`) via `.gmdl` v2 capsules and `python3 -m glint.export_rust_mirror --check`, while `.gpb2` remains the offline training and benchmarking dataset format (backward-compatible with `0001`/`0002` optical `.gmdl` capsules).

## Why GLINT Exists

In GAUGE, the deterministic `ZeroModel` core (Discrete Exterior Calculus + GENERIC multi-physics, Radiance Cascades, and deterministic Real2Sim sensor inversion in Rust `gauge-sim::sensors`) and the `GEODE` operator-space preconditioner already solve forward physics, inverse Real2Sim, and direct/indirect light transport. Rather than training an unconstrained 14B latent video DiT that violates physical observations, **GLINT** is strictly a **Null-Space Rectified Flow / Diffusion realism residual oracle** operating directly on physical observation manifolds via exact Dual Woodbury null-space projection and Gauss–Newton retraction:
- **Optical Cinema HDR (`glint`):** Operates directly in invertible signed log-radiance HDR space (zero spatial VAE) and learns only the bounded epistemic residual (sub-Nyquist micro-detail, disoccluded completion, camera sensor finish) in **1–4 NFEs**.
- **Clean Separation from Deterministic Real2Sim:** Deterministic PDE-constrained sensor inversion (IR thermography, tactile arrays, LiDAR, 6-axis F/T, acoustic probes, conductivity inversion) is owned by `ZeroModel` in Rust (`gauge-sim::sensors`), while GLINT remains dedicated to learned generative realism residuals (`glint` optical today, and future learned `glint-residual` closures where deterministic physics leaves sub-Nyquist epistemic uncertainty).

## Key Mathematical Design

1. **Optical `ObservationOperator` (`OpticalEwaOperator`) + Dual Woodbury Core ($\Pi_W = H^{-1}$):**
   - Strang–Fix Hann-windowed parity-balanced EWA ($\hat{L}_G(\pi) = 0$, $w_k \ge 0$, $\sum_k w_k = 1$, exact adjoint), Relative-Exposure Fisher Metric $W_{\text{obs}}(u) = (1 + |L_G \phi^{-1}(u)|)^{-2}$ (exposure-invariant across 5+ decades of sunlit HDR `0.05 <-> 500.0`), and Symmetry-Adaptive $D_2$ Mirror-DCT / $C_2$ Zero-Padded Fisher–Spectral Dual Woodbury PCG.
2. **Stochastic Null-Space $x_1$-Residual Flow + Lagrangian Noise Transport + 1-Step Gauss–Newton Retraction:**
   - Initializes $z_0 = x_0 + \sigma_0 \varepsilon_0$ from the Frozen-Tangent Perturb-and-MAP Dual sampler $\varepsilon_0 = \tilde{\eta}_1 - A^\top S^{-1}(A \tilde{\eta}_1 - \eta_2)$ ($\operatorname{Cov}(\varepsilon_0) = H(x_0)^{-1}$) and predicts the projected clean residual $\hat{\Delta}_\theta \in \operatorname{Range}(\Pi)$ with induced ODE velocity $v_\theta = (x_0 + \hat{\Delta}_\theta - x_t)/(1 - t)$ — preserving bit-exact step-0 homotopy ($\hat{\Delta}_\theta \equiv 0 \Rightarrow x(1) = x_0$) while enabling multimodal high-frequency synthesis in $\ker(L_G)$ with Logit-Normal time sampling, active-masked multi-scale Haar wavelet detail/energy loss, coupled ReFlow distillation, and variance-preserving Lagrangian motion-warped noise across video frames.
   - Applies a single post-ODE Gauss–Newton retraction $\Delta u = -A^\top S(u_{\text{pred}})^{-1} r$ onto the nonlinear linear-HDR observation manifold $L_G \phi^{-1}(u) = y_{\text{obs}}$, eliminating 2nd-order curvature drift while staying strictly orthogonal to the high-frequency sub-Nyquist detail subspace.
   - **Trains without a solve.** $\Pi$ is linear and, held at $x_0$, a function of what the net is given, so $\Pi\,\mathbb{E}[x_1 - x_0 \mid \cdot] = \mathbb{E}[\Pi (x_1 - x_0) \mid \cdot]$: the net learns $x_1 - x_0$ itself, and only what is served is projected, once, however many steps it is sampled in. Its noise is then $\tilde{\eta} - c\,L_G \tilde{\eta}$, one smoothing: a flow may start from any law, if it is sampled from the one it was trained from.
   - **Learns the mean of the light.** The loss is $e^d - d - 1$ of the log light $d$ a target has over what was made, the Itakura–Saito divergence of $1 + L$. A path-traced target is right in its mean; the square of $d$ is least at the mean of the logarithm, which is darker the noisier the target. This holds in full where the net sees no part of the target ($t = 0$), and up to light $e^2$ times what is made.
   - **Corrects the light, not the paint.** A pixel is $L = \rho E + S$: the light $E$ that came to a surface, by the share $\rho$ it sends on every way (Gauge's `albedo`), and the rest. The net is shown $\log(1 + E)$, which no texture is in, and says two changes: $d$ of that light, and one of all else. The first changes the picture by exactly $\log(1 + g(e^d - 1))$ with $g = (\rho + \rho E)/(1 + L) \in [0, 1]$, where $\rho E$ is `indirect_diffuse` and `sss_radiance`, so nothing is divided by a colour that may be black. A wrong light on a checkered wall is then one smooth $d$, where before it was a change as fine as the checks. A surface whose colour nobody said is taken as white.
   - **Is trusted as far as it was right.** At the end of training, how much of the net's change to serve is solved for by least squares on the held-out scenes, once for what is all surfaces and once for what is all open sky, each from 0 (the engine's own picture) to 1. The squared error is convex, so on those scenes it is no more than the engine's or the net's; it is kept if the light that is off is less too. On other scenes nothing is promised. `trust` in the report and the file.
   - A file from before these says so and is served as it was trained.
3. **Canonical-Space 3D Reference Cross-Attention + Resolution-Agnostic Factorized Group-AFNO:**
   Consumes Posterior v2 `paired_refs` (`ref_rgb`, `ref_canonical_xyz`, `ref_mask`) at `1/4` scale in $O(HW \cdot M)$, mixes global context at `1/8` scale via Factorized Group-AFNO in $O(HW \log(H + W))$ across arbitrary resolutions (`64²` to `4K`, trained at `256×256` on CUDA so all 16 Base spectral modes receive full gradients), and zero-initializes `out_proj` for bit-exact step-0 homotopy (`E_obs = 0`).

> **Formal Verification Note**: Machine-checked in Lean 4 under `lean/` (`(cd lean && lake build && lake test)` with `0 sorry`, `0` custom axioms): Dual Woodbury inverse & SPD (`H^{-1} = W - W A^T S^{-1} A W`), Perturb-and-MAP covariance identity, Gauss–Newton retraction exact linear landing & orthogonality to `ker(A)`, 4-quadrant Symmetry-Adaptive embedding Gram identity `E_\alpha^T E_\alpha = (1 + 3\alpha^2) I` and spectral preconditioner SPD, 1D/2D Strang–Fix parity-balanced EWA non-negativity / unit sum / exact Nyquist zeros / unit passband / gather–scatter adjointness, 2D Haar Parseval identity, signed log-radiance bijection, Relative-Exposure Fisher invariance, surface-light share bounds & exact log-change identity, Itakura–Saito Bregman mean-optimality, step-0 residual-flow homotopy, `projects_once` linearity, and exact 2D `trust_in` box-QP global optimality. Nonlinear curvature-drift magnitudes and spectral PCG iteration counts remain empirically verified in tests and benchmarks.

## Model Family (`GLINT 0003`)

GLINT has one shape in two sizes. An idea is tried and measured on the **research** model, which trains in minutes. The **scaled** model is the same net grown wider and deeper: the steps it samples in, its projector and its spectral modes stay as they are, so what holds on the small one is worth trying on the large one.

| Model | `width x depth` | Parameters | FP16 size | Work at 1080p, one evaluation |
|---|---|---:|---:|---:|
| `research` | `24x1` | 882,211 | 1.68 MB | 171 GMAC |
| `scaled` | `96x2` | 21,832,567 | 41.64 MB | 4,352 GMAC |

Any other size is `--preset <width>x<depth>`. The size of `scaled` is a starting point, not a measured best: no GPU run has chosen it yet. `glint study` is how to choose it. It trains each size on the same files for as long, scores each on scenes it was not trained on, and says what share of the error twice the parameters take off:

```bash
glint study --sizes research,48x1,96x1,96x2 --gpb2-dir ./gauge_gpb2 --held-dir ./held_rooms --held-dir ./held_open --stage1 20000 --batch-size 16 --device cuda --out study.json
```

## How good, and how fast

`glint bench` scores trained models by the measures rendering papers report, times them the way MLPerf times a single stream, and writes one page of charts, tables and pictures (`bench/report.html`, its numbers in `bench/bench.json`):

```bash
pip install -e ".[bench]"
gauge posterior dataset held_rooms/* --each 8 --scale 0.5 --target across=2,paths=16 -o held
gauge posterior dataset held_rooms/* --each 8 --scale 0.5 --target across=1,paths=1 -o 1_path_a_pixel
glint bench --gmdl glint_research.gmdl --gmdl glint_scaled.gmdl --held-dir held --traced-dir 1_path_a_pixel --device cuda
```

| | What is measured | Against |
|---|---|---|
| Training | Error on what is taught and on scenes never seen, by step, with how long it took | The engine's own picture |
| Picture | HDR- and LDR-FLIP (NVIDIA's own code), PSNR, SSIM, relMSE, SMAPE, and tPSNR for flicker | The engine's own picture, that through Intel's Open Image Denoise, and few-path tracing bare and denoised (`--traced-dir`) |
| Speed | p50, p90 and p99 of a frame at 720p, 1080p, 1440p and 4K, drawn and over footage, and where its time goes | 60 and 24 frames a second, and Open Image Denoise on the same device |
| GPU | Memory, watts, joules a frame, how busy it is, and FP32 beside FP16 | |

- `glint train --val-every N` writes the two training curves as it goes, to `.curve.jsonl` beside `--out`. The bench finds them there; `glint kaggle` draws them live when run inside a notebook cell.
- Score on files the models were not trained on. The bench does not know what they were trained on.
- A frame's time is measured in-process from raw frame tensors to refined HDR output.

## Quick Start & Kaggle `GPU T4 x2` Training

```bash
pip install -e ".[dev]"
pytest -v

# Machine-checked Lean 4 proofs & kernel axiom audit (0 sorry, 0 custom axioms)
(cd lean && lake build && lake test)

# Verify Rust schema mirror stays byte-exact with GAUGE (`crates/compute/gauge-glint/src/generated/schema.rs`)
python3 -m glint.export_rust_mirror --check

# Run quantitative mathematical, sunlit HDR passband, & GN retraction benchmarks
glint benchmark --size 48

# Random rooms with every light Gauge sends, a quarter of them open ground under a sun, and patterns
# on some of the walls and boxes; projects of your own can go beside them
glint make-rooms --out-dir ./rooms --count 400 --frames 8

# The data to train on: what Gauge renders for the model, and a path-traced target beside
# it. The Gauge that makes it is to be the one the model will run inside:
# files from before it wrote `albedo` and `pbr` teach nothing of surfaces, and are to be made again
gauge posterior dataset rooms/* --each 8 --scale 0.5 --target across=2,paths=16 -o gauge_gpb2

# Pictures, for texture and footage: CC0 linear HDRIs + PBR albedo textures via keyless public APIs
glint fetch-data --out-dir ./hdris --sources polyhaven_hdris,ambientcg_hdris,polyhaven_textures

# Pictures first, then Gauge's files from there; the steps are for a trial, more are better
glint train --preset research --image-dir ./hdris --height 256 --width 256 --batch-size 16 --stage1 400 --stage2 120 --stage3 120 --device cuda --out glint_pictures.gmdl --out-pt glint_pictures.pt
glint train --init-checkpoint glint_pictures.pt --gpb2-dir ./gauge_gpb2 --batch-size 16 --stage1 800 --stage2 240 --stage3 240 --device cuda --out glint_research.gmdl

# Install the trained .gmdl capsule for GAUGE's embedded Rust/WGPU runtime (`gauge-glint`)
mkdir -p ~/.gauge/models && cp glint_research.gmdl ~/.gauge/models/
```

Once the research model says the data is right, `--preset scaled` trains the large one the same way.

**What to train on.** Gauge's files teach light. Pictures teach texture and footage, not light: a picture is its own target and its own light, cut out of a panorama, so the net never sees a scene's reflected light, normals, depth or materials. These numbers are from before the net knew surfaces (`surface_light`), on rooms without patterns. Mean error against a path-traced target, as a share of its light, on Gauge scenes no net was trained on (the research model, 800 stage-1 steps in all, one frame a scene, 128×72, CPU; two numbers are two seeds):

| Trained on | 24 rooms | 40 with every light | 10 under a sky |
|---|---|---|---|
| Nothing: the engine's own picture | 4.52% | 4.26% | 2.94% |
| 440 Gauge scenes | 3.46%, 3.50% | 3.22%, 3.25% | 3.06%, 3.08% |
| 160 Gauge scenes | 3.52% | 3.32% | 2.98% |
| 40 Gauge scenes | 3.86% | 3.53% | 3.11% |
| Pictures for half the steps, then 440 Gauge scenes | 3.60%, 3.63% | 3.38%, 3.41% | 3.05%, 3.12% |
| Pictures for half the steps, then 40 Gauge scenes | 3.78%, 3.70% | 3.57%, 3.44% | 3.36%, 3.10% |
| Both at once, 7 batches of 10 from Gauge's 440 | 3.84%, 3.88% | 3.53%, 3.59% | 3.12%, 3.21% |

- **Pictures first, not both at once.** Mixed in, they spoil the light most. Before Gauge's files they cost little, and nothing where there are few of those. For light alone, leave them out.
- **Targets have to be clean: `paths=16`, not `paths=4`.** In 800 steps they teach alike. In 2,400 a net learns the noise of `paths=4` as if it were texture, and makes some of its own: 160 rooms at `paths=4` then leave it at 3.90% and 3.92% as served, against 3.52% and 3.51% at `paths=16`. This was measured with the loss from before `mean_light_loss`. The table was scored without the noise a served model starts from, which hides this; `glint study` and `glint bench` score with it.
- **Every light has to be there.** Trained on rooms without smoke or skin, a net is worse than the engine where those are: 4.46% and 4.52% of the light there, against the engine's 4.13%. With them it is 3.70% and 4.11%.
- **Size does not show in so short a run.** 0.4, 0.9 and 3.5 million parameters came within 0.1% of each other.

What this does not say: under a sky no net here beat the engine yet. Nothing here measured texture, footage, or how steady a sequence is, and so not what pictures are worth there.

**On Kaggle (console one-command, no `.ipynb` needed):** with **Accelerator: `GPU T4 x2`**, **Internet: `ON`**, and a read-only GitHub token in **Add-ons → Secrets → `GITHUB_TOKEN`**, run one line directly in a Kaggle code cell or IPython Console:

```bash
!python3 -c 'import os,urllib.request as u;t=(os.getenv("GITHUB_TOKEN") or __import__("kaggle_secrets").UserSecretsClient().get_secret("GITHUB_TOKEN")).strip();exec(u.urlopen(u.Request("https://raw.githubusercontent.com/imjunseong958-droid/glint/main/kaggle_run.py",headers={"Authorization":f"Bearer {t}"})).read())'
```

Or from a Kaggle Bash Terminal (`GITHUB_TOKEN` exported):

```bash
curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" https://raw.githubusercontent.com/imjunseong958-droid/glint/main/kaggle_run.py | python3 -
```

Pass any flags directly at the end (for example `--branch <pr-branch> --preset kaggle-fast --steps 800,200,200 --size 128`). Once installed in the session, re-run directly with `glint kaggle [options]` (or `python -m glint.kaggle [options]`). It sorts attached `.gpb2` inputs (`held` is never trained on; `1_path_a_pixel` is benched against; without `held`, whole scenes are held out; without `.gpb2`, it fetches CC0 pictures), trains across both T4 GPUs via DDP, verifies the `.gmdl` capsule in-process, runs `glint benchmark` and `glint bench`, and writes outputs plus `kaggle_summary.json` under `/kaggle/working/glint`.

> **Open Asset Credits**: Live API pretraining data uses CC0 1.0 assets powered by [Poly Haven](https://polyhaven.com) (free and CC0 thanks to donations: https://polyhaven.com/support-us) and [ambientCG](https://ambientcg.com).

