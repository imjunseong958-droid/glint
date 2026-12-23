# GLINT 0003 (`GLINT-Physics`) — Universal Observation-Space Posterior & Real2Sim Bridge

`GLINT` is the standalone `+2` observation-space posterior and Real2Sim bridge for [Industrial Kerf](https://github.com/imjunseong958-droid/industrial-kerf)'s `5+2` unified 4D spacetime engine, decoupled from the Rust engine via the **Posterior v2 (`/v2`)** protocol and `.kpb2` / `.kmdl` contracts (serving both optical cinema HDR as `glint` and PDE-constrained physical sensor inversion as `glint-physics`, backward-compatible with `0002` optical `.kmdl` capsules).

## Why GLINT Exists

In Industrial Kerf's `5+2` stack, the deterministic `ZeroModel` core (`Exterior-GENERIC` 5-Atom physics + Radiance Cascades) and `+1` `GEODE` operator-space foundation already solve forward multi-physics and direct/indirect light transport. Rather than training an unconstrained 14B latent video DiT or an unconstrained sensor upsampler that violates conservation laws, **GLINT** operates directly on physical observation manifolds via exact Dual Woodbury null-space projection and Gauss–Newton retraction:
- **Optical Cinema HDR (`glint`):** Operates directly in invertible signed log-radiance HDR space (zero spatial VAE) and learns only the bounded epistemic residual (sub-Nyquist micro-detail, disoccluded completion, camera sensor finish) in **1–4 NFEs**.
- **Physical Real2Sim (`glint-physics`):** Couples arbitrary physical sensors (`ObservationOperator`: IR thermography, tactile arrays, LiDAR, 6-axis F/T, acoustic microphones, or multi-modal composites) with `ZeroModel` / `GEODE` forward & adjoint PDE operators ($A = L_{\text{obs}} K^{-1}$) to reconstruct high-resolution states, hidden sources/defects, and constitutive parameters while preserving exact PDE conservation (`< 1e-10`) and physical passivity ($Q \ge 0$, $k > 0$).

## Key Mathematical Design (`0002` Optical + `0003` Physics)

1. **Universal `ObservationOperator` (`L_obs`) + Domain-Agnostic Dual Woodbury Core ($\Pi_W = H^{-1}$):**
   - **Optical HDR (`OpticalEwaOperator`):** Strang–Fix Hann-windowed parity-balanced EWA ($\hat{L}_G(\pi) = 0$, $w_k \ge 0$, $\sum_k w_k = 1$, exact adjoint), Relative-Exposure Fisher Metric $W_{\text{obs}}(u) = (1 + |L_G \phi^{-1}(u)|)^{-2}$ (exposure-invariant across 5+ decades of sunlit HDR `0.05 <-> 500.0`), and Symmetry-Adaptive $D_2$ Mirror-DCT / $C_2$ Zero-Padded Fisher–Spectral Dual Woodbury PCG.
   - **Physics-Metric Dual Woodbury (`PhysicsPosteriorEngine`):** Given any `ZeroModel` operator $K u = f_{\text{nom}} + q$ and sensor $L_{\text{obs}}$, forms the Green's-function sensitivity $A_{\text{phys}} = L_{\text{obs}} K^{-1}$ and solves the $M \times M$ SPD Schur system $S_{\text{phys}} = A_{\text{phys}} W_q A_{\text{phys}}^\top + R_{\text{obs}}$ (exact FP64 Cholesky for compact sensors or matrix-free FP64 PCG for large grids), with SPDE-Matérn / IRLS sparse defect priors, KKT active-set passivity ($Q \ge 0$), calibrated posterior uncertainty, and IFT Gauss–Newton nonlinear material inversion ($k > 0$). Final states are always computed via exact forward PDE solve $K \hat{u} = f_{\text{nom}} + \hat{q}$ (PDE residual `< 1e-10`).
2. **Stochastic Null-Space $x_1$-Residual Flow + Lagrangian Noise Transport + 1-Step Gauss–Newton Retraction:**
   - Initializes $z_0 = x_0 + \sigma_0 \varepsilon_0$ from the Frozen-Tangent Perturb-and-MAP Dual sampler $\varepsilon_0 = \tilde{\eta}_1 - A^\top S^{-1}(A \tilde{\eta}_1 - \eta_2)$ ($\operatorname{Cov}(\varepsilon_0) = H(x_0)^{-1}$) and predicts the projected clean residual $\hat{\Delta}_\theta \in \operatorname{Range}(\Pi)$ with induced ODE velocity $v_\theta = (x_0 + \hat{\Delta}_\theta - x_t)/(1 - t)$ — preserving bit-exact step-0 homotopy ($\hat{\Delta}_\theta \equiv 0 \Rightarrow x(1) = x_0$) while enabling multimodal high-frequency synthesis in $\ker(L_G)$ with Logit-Normal time sampling, active-masked multi-scale Haar wavelet detail/energy loss, coupled ReFlow distillation, and variance-preserving Lagrangian motion-warped noise across video frames.
   - Applies a single post-ODE Gauss–Newton retraction $\Delta u = -A^\top S(u_{\text{pred}})^{-1} r$ onto the nonlinear linear-HDR observation manifold $L_G \phi^{-1}(u) = y_{\text{obs}}$, eliminating 2nd-order curvature drift while staying strictly orthogonal to the high-frequency sub-Nyquist detail subspace.
   - **Trains without a solve.** $\Pi$ is linear and, held at $x_0$, a function of what the net is given, so $\Pi\,\mathbb{E}[x_1 - x_0 \mid \cdot] = \mathbb{E}[\Pi (x_1 - x_0) \mid \cdot]$: the net learns $x_1 - x_0$ itself, and only what is served is projected, once, however many steps it is sampled in. Its noise is then $\tilde{\eta} - c\,L_G \tilde{\eta}$, one smoothing: a flow may start from any law, if it is sampled from the one it was trained from.
   - **Learns the mean of the light.** The loss is $e^d - d - 1$ of the log light $d$ a target has over what was made, the Itakura–Saito divergence of $1 + L$. A path-traced target is right in its mean; the square of $d$ is least at the mean of the logarithm, which is darker the noisier the target. This holds in full where the net sees no part of the target ($t = 0$), and up to light $e^2$ times what is made.
   - **Corrects the light, not the paint.** A pixel is $L = \rho E + S$: the light $E$ that came to a surface, by the share $\rho$ it sends on every way (Kerf's `albedo`), and the rest. The net is shown $\log(1 + E)$, which no texture is in, and says two changes: $d$ of that light, and one of all else. The first changes the picture by exactly $\log(1 + g(e^d - 1))$ with $g = (\rho + \rho E)/(1 + L) \in [0, 1]$, where $\rho E$ is `indirect_diffuse` and `sss_radiance`, so nothing is divided by a colour that may be black. A wrong light on a checkered wall is then one smooth $d$, where before it was a change as fine as the checks. A surface whose colour nobody said is taken as white.
   - **Is trusted as far as it was right.** At the end of training, how much of the net's change to serve is solved for by least squares on the held-out scenes, once for what is all surfaces and once for what is all open sky, each from 0 (the engine's own picture) to 1. The squared error is convex, so on those scenes it is no more than the engine's or the net's; it is kept if the light that is off is less too. On other scenes nothing is promised. `trust` in the report and the file.
   - A file from before these says so and is served as it was trained.
3. **Canonical-Space 3D Reference Cross-Attention + Resolution-Agnostic Factorized Group-AFNO:**
   Consumes Posterior v2 `paired_refs` (`ref_rgb`, `ref_canonical_xyz`, `ref_mask`) at `1/4` scale in $O(HW \cdot M)$, mixes global context at `1/8` scale via Factorized Group-AFNO in $O(HW \log(H + W))$ across arbitrary resolutions (`64²` to `4K`, trained at `256×256` on CUDA so all 16 Base spectral modes receive full gradients), and zero-initializes `out_proj` for bit-exact step-0 homotopy (`E_obs = 0`).

> **Formal Verification Note**: Established theorems cited (Sherman–Morrison–Woodbury identity, RKHS Representer Theorem, Perturb-and-MAP covariance, SPDE-Matérn precision, de Rham exactness $d_1 d_0 = 0$) require no proof. Newly derived/combined claims (Strang–Fix parity-balanced EWA passband bound, Symmetry-Adaptive Mirror-DCT / Zero-Padded Fisher–Spectral Dual Woodbury preconditioner, post-ODE Gauss–Newton retraction curvature bound, active-set/IRLS convergence under sparse passivity constraints, and nonlinear IFT Gauss–Newton basin bounds) are numerically verified in tests and currently **unverified** by a theorem prover (Lean 4 is not installed in this environment).

## Model Family (`GLINT 0003` — Optical `glint` + Real2Sim `glint-physics`)

GLINT has one shape in two sizes. An idea is tried and measured on the **research** model, which trains in minutes. The **scaled** model is the same net grown wider and deeper: the steps it samples in, its projector and its spectral modes stay as they are, so what holds on the small one is worth trying on the large one.

| Model | `width x depth` | Parameters | FP16 size | Work at 1080p, one evaluation |
|---|---|---:|---:|---:|
| `research` | `24x1` | 882,211 | 1.68 MB | 171 GMAC |
| `scaled` | `96x2` | 21,832,567 | 41.64 MB | 4,352 GMAC |

Any other size is `--preset <width>x<depth>`. The size of `scaled` is a starting point, not a measured best: no GPU run has chosen it yet. `glint study` is how to choose it. It trains each size on the same files for as long, scores each on scenes it was not trained on, and says what share of the error twice the parameters take off:

```bash
glint study --sizes research,48x1,96x1,96x2 --kpb2-dir ./kerf_kpb2 --held-dir ./held_rooms --held-dir ./held_open --stage1 20000 --batch-size 16 --device cuda --out study.json
```

## How good, and how fast

`glint bench` scores trained models by the measures rendering papers report, times them the way MLPerf times a single stream, and writes one page of charts, tables and pictures (`bench/report.html`, its numbers in `bench/bench.json`):

```bash
pip install -e ".[bench]"
kerf posterior dataset held_rooms/* --each 8 --scale 0.5 --target across=2,paths=16 -o held
kerf posterior dataset held_rooms/* --each 8 --scale 0.5 --target across=1,paths=1 -o 1_path_a_pixel
glint bench --kmdl glint_research.kmdl --kmdl glint_scaled.kmdl --held-dir held --traced-dir 1_path_a_pixel --device cuda
```

| | What is measured | Against |
|---|---|---|
| Training | Error on what is taught and on scenes never seen, by step, with how long it took | The engine's own picture |
| Picture | HDR- and LDR-FLIP (NVIDIA's own code), PSNR, SSIM, relMSE, SMAPE, and tPSNR for flicker | The engine's own picture, that through Intel's Open Image Denoise, and few-path tracing bare and denoised (`--traced-dir`) |
| Speed | p50, p90 and p99 of a frame at 720p, 1080p, 1440p and 4K, drawn and over footage, and where its time goes | 60 and 24 frames a second, and Open Image Denoise on the same device |
| GPU | Memory, watts, joules a frame, how busy it is, and FP32 beside FP16 | |

- `glint train --val-every N` writes the two training curves as it goes, to `.curve.jsonl` beside `--out`. The bench finds them there; the notebook draws them while it trains.
- Score on files the models were not trained on. The bench does not know what they were trained on.
- A frame's time is from the bytes Kerf sends to the bytes it gets back, without the connection.
- `glint serve --amp` runs the net in FP16. It is off until a bench on the GPU at hand says it is quicker and as good.

## Quick Start & Kaggle `GPU T4 x2` Training

```bash
pip install -e ".[dev]"
pytest -v

# Run quantitative mathematical, sunlit HDR passband, & GN retraction benchmarks
glint benchmark --size 48

# Random rooms with every light Kerf sends, a quarter of them open ground under a sun, and patterns
# on some of the walls and boxes; projects of your own can go beside them
glint make-rooms --out-dir ./rooms --count 400 --frames 8

# The data to train on: what a live Kerf session sends the model, and a path-traced target beside
# it. The Kerf that makes it is to be the one the model will serve:
# files from before it sent `albedo` and `pbr` teach nothing of surfaces, and are to be made again
kerf posterior dataset rooms/* --each 8 --scale 0.5 --target across=2,paths=16 -o kerf_kpb2

# Pictures, for texture and footage: CC0 linear HDRIs + PBR albedo textures via keyless public APIs
glint fetch-data --out-dir ./hdris --sources polyhaven_hdris,ambientcg_hdris,polyhaven_textures

# Pictures first, then Kerf's files from there; the steps are for a trial, more are better
glint train --preset research --image-dir ./hdris --height 256 --width 256 --batch-size 16 --stage1 400 --stage2 120 --stage3 120 --device cuda --out glint_pictures.kmdl --out-pt glint_pictures.pt
glint train --init-checkpoint glint_pictures.pt --kpb2-dir ./kerf_kpb2 --batch-size 16 --stage1 800 --stage2 240 --stage3 240 --device cuda --out glint_research.kmdl

# Serve Posterior v2 (/v2) for Industrial Kerf (`protocol: "posterior-v2"`)
glint serve --data /tmp/glint-data --listen 127.0.0.1:8191 --kmdl glint_research.kmdl
```

Once the research model says the data is right, `--preset scaled` trains the large one the same way.

**What to train on.** Kerf's files teach light. Pictures teach texture and footage, not light: a picture is its own target and its own light, cut out of a panorama, so the net never sees a scene's reflected light, normals, depth or materials. These numbers are from before the net knew surfaces (`surface_light`), on rooms without patterns. Mean error against a path-traced target, as a share of its light, on Kerf scenes no net was trained on (the research model, 800 stage-1 steps in all, one frame a scene, 128×72, CPU; two numbers are two seeds):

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
- **Targets have to be clean: `paths=16`, not `paths=4`.** In 800 steps they teach alike. In 2,400 a net learns the noise of `paths=4` as if it were texture, and makes some of its own: 160 rooms at `paths=4` then leave it at 3.90% and 3.92% as served, against 3.52% and 3.51% at `paths=16`. This was measured with the loss from before `mean_light_loss`. The table was scored without the noise a served model starts from, which hides this; `glint study` and `glint bench` score with it.
- **Every light has to be there.** Trained on rooms without smoke or skin, a net is worse than the engine where those are: 4.46% and 4.52% of the light there, against the engine's 4.13%. With them it is 3.70% and 4.11%.
- **Size does not show in so short a run.** 0.4, 0.9 and 3.5 million parameters came within 0.1% of each other.

What this does not say: under a sky no net here beat the engine yet. Nothing here measured texture, footage, or how steady a sequence is, and so not what pictures are worth there.

**On Kaggle:** [`notebooks/glint_research.ipynb`](notebooks/glint_research.ipynb) trains the research model, and only that one, on both GPUs of **GPU T4 x2**. It draws the curves as they grow, writes `glint_research.kmdl`, checks that `glint serve` answers a file of Kerf's with it, and runs `glint benchmark` and `glint bench`. All there is to change between two tries is in its first cell. It needs **Internet: On** and a read-only GitHub token as the secret `GITHUB_TOKEN`.

Attach the folders `kerf posterior dataset` wrote with **Add Input**. One called `held` is scored and never trained on; without it a few scenes are held out of the rest, whole. One called `1_path_a_pixel` is benched against. With no `.kpb2` files it trains on attached pictures, or on CC0 ones it fetches, which shows that everything runs and teaches no light.

> **Open Asset Credits**: Live API pretraining data uses CC0 1.0 assets powered by [Poly Haven](https://polyhaven.com) (free and CC0 thanks to donations: https://polyhaven.com/support-us) and [ambientCG](https://ambientcg.com).

