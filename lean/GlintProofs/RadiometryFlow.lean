import GlintProofs.Algebra

/-!
# GlintProofs.RadiometryFlow

Formal verification of GLINT 0003 Radiometry, Flow-Matching, Surface-Light Factorization,
Itakura-Saito Mean-Light Optimality, and Trust Calibration (`glint/projector.py`, `glint/model.py`,
`glint/flow.py`, `glint/train.py`):
- Signed log-radiance bijection (`LogRadianceCodec`): `decode (encode L) = L` and `encode (decode u) = u`.
- Exact Relative-Exposure Fisher invariance (`W_obs * J(u)^2 == 1` across all exposures `L >= 0`).
- Exact surface-light share bounds (`g = (rho + rho E)/(1 + L) ∈ [0, 1]`) and exact log-change
  identity `log(1 + rho E' + S) - log(1 + L) = log(1 + g (exp d - 1))` (`light_on_surface`).
- Itakura-Saito Bregman divergence `_off_the_mean` (`ell(d) = 2(exp d - d - 1) >= 0`, `ell(d) = 0 <-> d = 0`)
  and exact finite-ensemble Bregman mean-optimality (`Banerjee et al. 2005`): uniquely minimized at `y_hat = E[y]`.
- Exact step-0 residual-flow homotopy (`Delta_theta = 0 ==> v_theta = 0` and `x(1) = x_0`).
- Exact `projects_once` linearity (`Pi(E[X]) = E[Pi(X)]`).
- Exact Lagrangian noise unit-variance preservation (`w^2 + (1 - w^2) = 1`).
- Exact global optimality of the 2D box-constrained convex QP solver `trust_in` over `[0, 1]^2`
  (guaranteeing `cost(best) <= cost(0, 0)` and `cost(best) <= cost(1, 1)`).
-/

namespace GlintProofs

open Lean.Grind

section RadiometryExp

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]
  [ExpOrderedField K]

open ExpOrderedField

/-- Signed log-radiance encoder `phi(L) = sign(L) * log(1 + |L|)` (`LogRadianceCodec.encode`). -/
noncomputable def logRadEncode (L : K) : K :=
  open Classical in
  if (0 : K) ≤ L then log (1 + L) else -log (1 - L)

/-- Signed log-radiance decoder `phi^{-1}(u) = sign(u) * (exp(|u|) - 1)` (`LogRadianceCodec.decode`). -/
noncomputable def logRadDecode (u : K) : K :=
  open Classical in
  if (0 : K) ≤ u then exp u - 1 else -(exp (-u) - 1)

theorem exp_ge_one_of_nonneg {x : K} (hx : (0 : K) ≤ x) : (1 : K) ≤ exp x := by
  have h := exp_ge_one_add x
  grind

theorem log_nonneg_of_ge_one {y : K} (hy : (1 : K) ≤ y) : (0 : K) ≤ log y := by
  have hypos : (0 : K) < y := by have := zero_lt_one_of_ordered (K := K); grind
  cases Std.IsLinearOrder.le_total (0 : K) (log y) with
  | inl h => exact h
  | inr hneg =>
    have hge := exp_ge_one_add (-log y)
    have hmul : exp (-log y) = (1 : K) / y := by
      rw [exp_neg, exp_log hypos]
    rw [hmul] at hge
    have hyne : y ≠ 0 := by grind
    have hprod : (1 + (-log y)) * y ≤ ((1 : K) / y) * y := by
      have hd : (0 : K) ≤ (1 : K) / y - (1 + (-log y)) := by grind
      have hm := OrderedRing.mul_nonneg hd (by grind : (0 : K) ≤ y)
      grind
    have h1 : ((1 : K) / y) * y = 1 := by grind
    have h2 : (1 : K) ≤ (1 + (-log y)) * y := by
      have hb : (0 : K) ≤ y - 1 := by grind
      have hm1 := OrderedRing.mul_nonneg (by grind : (0 : K) ≤ 1 + (-log y)) hb
      grind
    have hsum : (-log y) * y + (y - 1) = 0 := by grind
    have ha : (0 : K) ≤ (-log y) * y := OrderedRing.mul_nonneg (by grind) (by grind)
    have hb : (0 : K) ≤ y - 1 := by grind
    have h0 := add_nonneg_eq_zero_left ha hb hsum
    have hlog0 : -log y = 0 := mul_left_cancel_zero (a := y) hyne (by grind)
    grind

theorem log_pos_of_gt_one {y : K} (hy : (1 : K) < y) : (0 : K) < log y := by
  have hge := log_nonneg_of_ge_one (by grind : (1 : K) ≤ y)
  by_cases hz : log y = 0
  · have hypos : (0 : K) < y := by have := zero_lt_one_of_ordered (K := K); grind
    have he := exp_log hypos
    rw [hz, exp_zero] at he
    grind
  · grind

/-- Exact signed log-radiance left inverse: `decode (encode L) = L` for ALL `L ∈ K`. -/
theorem signed_log_radiance_decode_encode (L : K) :
    logRadDecode (logRadEncode L) = L := by
  by_cases hL : (0 : K) ≤ L
  · have hlog : (0 : K) ≤ log (1 + L) := log_nonneg_of_ge_one (by grind)
    have hpos : (0 : K) < 1 + L := by have := zero_lt_one_of_ordered (K := K); grind
    simp only [logRadEncode, logRadDecode, hL, ↓reduceIte, hlog]
    rw [exp_log hpos]
    grind
  · have hgt : (1 : K) < 1 - L := by grind
    have hlogpos : (0 : K) < log (1 - L) := log_pos_of_gt_one hgt
    have hnot : ¬ (0 : K) ≤ -log (1 - L) := by grind
    have hpos : (0 : K) < 1 - L := by have := zero_lt_one_of_ordered (K := K); grind
    simp only [logRadEncode, logRadDecode, hL, ↓reduceIte, hnot]
    have hneg : -(-log (1 - L)) = log (1 - L) := by grind
    rw [hneg, exp_log hpos]
    grind

/-- Exact signed log-radiance right inverse: `encode (decode u) = u` for ALL `u ∈ K`. -/
theorem signed_log_radiance_encode_decode (u : K) :
    logRadEncode (logRadDecode u) = u := by
  by_cases hu : (0 : K) ≤ u
  · have hexp : (1 : K) ≤ exp u := exp_ge_one_of_nonneg hu
    have hge : (0 : K) ≤ exp u - 1 := by grind
    simp only [logRadEncode, logRadDecode, hu, ↓reduceIte, hge]
    have h1 : 1 + (exp u - 1) = exp u := by grind
    rw [h1, log_exp]
  · have hnegpos : (0 : K) < -u := by grind
    have hexpgt : (1 : K) < exp (-u) := by
      have hge := exp_ge_one_add (-u)
      grind
    have hnot : ¬ (0 : K) ≤ -(exp (-u) - 1) := by grind
    simp only [logRadEncode, logRadDecode, hu, ↓reduceIte, hnot]
    have h1 : 1 - -(exp (-u) - 1) = exp (-u) := by grind
    rw [h1, log_exp]
    grind

/-- Exact Relative-Exposure Fisher invariance (`glint/projector.py:_compute_obs_weight_sqrt`):
    for ANY non-negative linear radiance `L >= 0`, with `u = log(1 + L)`,
    `s_obs = (1 + L)^{-1}` and `J(u) = exp(u)`, the Fisher-normalized Jacobian product is
    identically `1`: `s_obs * J(u) = 1` and `W_obs * J(u)^2 = 1` across arbitrary HDR decades. -/
theorem fisher_exposure_invariance {L : K} (hL : (0 : K) ≤ L) :
    let u := log (1 + L)
    let sObs := (1 : K) / (1 + L)
    let jac := exp u
    sObs * jac = 1 ∧ (sObs * sObs) * (jac * jac) = 1 := by
  have h1 : (0 : K) < 1 + L := by have := zero_lt_one_of_ordered (K := K); grind
  have hne : 1 + L ≠ 0 := by grind
  dsimp only
  rw [exp_log h1]
  constructor <;> grind

omit [ExpOrderedField K] in
/-- Surface-light share `g = (rho + rho * E) / (1 + L)` (`glint/model.py:light_on_surface`):
    bounded strictly in `[0, 1]` and algebraically equal to `rho * (1 + E) / (1 + L)`
    without dividing by `rho` (safe at black albedo `rho = 0`). -/
theorem surface_light_share_bounds {rho E S : K}
    (hrho0 : (0 : K) ≤ rho) (hrho1 : rho ≤ 1) (hE : (0 : K) ≤ E) (hS : (0 : K) ≤ S) :
    let L := rho * E + S
    let g := (rho + rho * E) / (1 + L)
    (0 : K) ≤ g ∧ g ≤ 1 ∧ g = rho * (1 + E) / (1 + L) := by
  have h1L : (0 : K) < 1 + (rho * E + S) := by
    have h1 := zero_lt_one_of_ordered (K := K)
    have hrE := OrderedRing.mul_nonneg hrho0 hE
    grind
  have hne : 1 + (rho * E + S) ≠ 0 := by grind
  have hnum0 : (0 : K) ≤ rho + rho * E := by
    have hrE := OrderedRing.mul_nonneg hrho0 hE
    grind
  dsimp only
  refine ⟨div_nonneg_of_nonneg_of_pos hnum0 h1L, ?_, by grind⟩
  have hdiff : (0 : K) ≤ (1 + (rho * E + S)) - (rho + rho * E) := by grind
  have hdiv := div_nonneg_of_nonneg_of_pos hdiff h1L
  have heq : ((1 + (rho * E + S)) - (rho + rho * E)) / (1 + (rho * E + S)) =
      1 - (rho + rho * E) / (1 + (rho * E + S)) := by grind
  rw [heq] at hdiv
  grind

/-- Exact surface-light log-change identity (`glint/model.py:light_on_surface`):
    for energy-conserving albedo `0 <= rho <= 1`, incident light `E >= 0`, other light `S >= 0`,
    `L = rho * E + S`, `g = (rho + rho * E) / (1 + L)`, and ANY log-irradiance change `d`
    (`1 + E' = (1 + E) * exp d`), the resulting log-radiance change is IDENTICALLY:
      `log(1 + L') - log(1 + L) = log(1 + g * (exp d - 1))`. -/
theorem surface_light_exact_log_change {rho E S d : K}
    (hrho0 : (0 : K) ≤ rho) (hrho1 : rho ≤ 1) (hE : (0 : K) ≤ E) (hS : (0 : K) ≤ S) :
    let L := rho * E + S
    let E' := (1 + E) * exp d - 1
    let L' := rho * E' + S
    let g := (rho + rho * E) / (1 + L)
    log (1 + L') - log (1 + L) = log (1 + g * (exp d - 1)) := by
  have h1 : (0 : K) < (1 : K) := zero_lt_one_of_ordered
  have h1L : (0 : K) < 1 + (rho * E + S) := by
    have hrE := OrderedRing.mul_nonneg hrho0 hE
    grind
  have h1Lne : 1 + (rho * E + S) ≠ 0 := by grind
  have hE1 : (0 : K) < 1 + E := by grind
  have hed : (0 : K) < exp d := exp_pos d
  have hprod : (0 : K) < (1 + E) * exp d := OrderedRing.mul_pos hE1 hed
  have h1L' : (0 : K) < 1 + (rho * ((1 + E) * exp d - 1) + S) := by
    have hrew : 1 + (rho * ((1 + E) * exp d - 1) + S) =
        (1 - rho) + S + rho * ((1 + E) * exp d) := by grind
    rw [hrew]
    by_cases hr0 : rho = 0
    · subst hr0; grind
    · have hrpos : (0 : K) < rho := by grind
      have hterm : (0 : K) < rho * ((1 + E) * exp d) := OrderedRing.mul_pos hrpos hprod
      grind
  dsimp only
  rw [← log_div h1L' h1L]
  congr 1
  grind

/-- Unclamped Itakura-Saito log-light loss `ell(d) = 2 * (exp d - d - 1)` (`glint/flow.py:_off_the_mean`). -/
def itakuraSaito (d : K) : K := (2 : K) * (exp d - d - 1)

/-- Non-negativity of Itakura-Saito loss: `ell(d) >= 0` for all `d ∈ K`. -/
theorem itakura_saito_nonneg (d : K) : (0 : K) ≤ itakuraSaito d := by
  unfold itakuraSaito
  have h := exp_ge_one_add d
  have h2 : (0 : K) < (2 : K) := two_pos
  have hd : (0 : K) ≤ exp d - d - 1 := by grind
  exact OrderedRing.mul_nonneg (by grind) hd

/-- Strict uniqueness of minimum at `d = 0`: `ell(d) = 0 <-> d = 0`. -/
theorem itakura_saito_eq_zero_iff (d : K) : itakuraSaito d = 0 ↔ d = 0 := by
  unfold itakuraSaito
  have h2ne : (2 : K) ≠ 0 := two_ne_zero
  constructor
  · intro hz
    have h0 : exp d - d - 1 = 0 := mul_left_cancel_zero h2ne hz
    exact (exp_eq_one_add_iff d).mp (by grind)
  · intro hd
    subst hd
    rw [exp_zero]
    grind

private theorem itakura_saito_diff_pointwise {yi yMean yHat : K}
    (hyi : (0 : K) < yi) (hyMean : (0 : K) < yMean) (hyHat : (0 : K) < yHat) :
    itakuraSaito (log (yi / yHat)) - itakuraSaito (log (yi / yMean)) =
    (2 : K) * (yi * ((1 : K) / yHat - (1 : K) / yMean) - log (yMean / yHat)) := by
  unfold itakuraSaito
  have hd1 : (0 : K) < yi / yHat := div_pos_of_pos_of_pos hyi hyHat
  have hd2 : (0 : K) < yi / yMean := div_pos_of_pos_of_pos hyi hyMean
  have hMeanNe : yMean ≠ 0 := by grind
  have hHatNe : yHat ≠ 0 := by grind
  rw [exp_log hd1, exp_log hd2]
  rw [log_div hyi hyHat, log_div hyi hyMean, log_div hyMean hyHat]
  grind

/-- Exact Banerjee et al. (2005) Bregman mean-optimality decomposition for GLINT's `_off_the_mean`:
    Given positive Monte Carlo targets `y i = 1 + T i > 0` with probability weights `w i`,
    `∑ w i = 1`, positive mean `yMean = ∑ w i * y i > 0`, and ANY positive prediction `yHat > 0`:
      `∑ w i * ell(log(y i / yHat)) = ∑ w i * ell(log(y i / yMean)) + ell(log(yMean / yHat))`.
    Consequently, expected Itakura-Saito loss is minimized uniquely at `yHat = E[y]` (unbiased mean
    radiance `E[T]`, NOT the darker Jensen-biased geometric mean). -/
theorem itakura_saito_bregman_mean_decomposition {m : Nat}
    (w y : Vec K m) (yHat : K)
    (hwSum : finSum w = 1)
    (hyPos : ∀ i, (0 : K) < y i)
    (hyMeanPos : (0 : K) < finSum (fun i => w i * y i))
    (hyHatPos : (0 : K) < yHat) :
    let yMean := finSum (fun i => w i * y i)
    finSum (fun i => w i * itakuraSaito (log (y i / yHat))) =
    finSum (fun i => w i * itakuraSaito (log (y i / yMean))) +
      itakuraSaito (log (yMean / yHat)) := by
  let yMean := finSum (fun i => w i * y i)
  have hyMeanNe : yMean ≠ 0 := by grind
  have hyHatNe : yHat ≠ 0 := by grind
  have hdiff : finSum (fun i => w i * itakuraSaito (log (y i / yHat))) -
      finSum (fun i => w i * itakuraSaito (log (y i / yMean))) =
      itakuraSaito (log (yMean / yHat)) := by
    rw [← finSum_sub]
    have hcongr : finSum (fun i => w i * itakuraSaito (log (y i / yHat)) -
        w i * itakuraSaito (log (y i / yMean))) =
        finSum (fun i => (2 : K) * ((1 : K) / yHat - (1 : K) / yMean) * (w i * y i)) -
        finSum (fun i => ((2 : K) * log (yMean / yHat)) * w i) := by
      rw [← finSum_sub]
      refine finSum_congr (fun i => ?_)
      have hi := itakura_saito_diff_pointwise (hyPos i) hyMeanPos hyHatPos
      have hfactor : w i * itakuraSaito (log (y i / yHat)) - w i * itakuraSaito (log (y i / yMean)) =
          w i * (itakuraSaito (log (y i / yHat)) - itakuraSaito (log (y i / yMean))) := by grind
      rw [hfactor, hi]
      grind
    rw [hcongr, finSum_smul_left, finSum_smul_left, hwSum]
    unfold itakuraSaito
    have hdm : (0 : K) < yMean / yHat := div_pos_of_pos_of_pos hyMeanPos hyHatPos
    rw [exp_log hdm]
    change (2 : K) * ((1 : K) / yHat - (1 : K) / yMean) * yMean -
        (2 : K) * log (yMean / yHat) * 1 =
      (2 : K) * (yMean / yHat - log (yMean / yHat) - 1)
    grind
  dsimp only
  grind

/-- Corollary: `yHat = E[y]` globally dominates every other prediction under Itakura-Saito loss. -/
theorem itakura_saito_bregman_mean_optimal {m : Nat}
    (w y : Vec K m) (yHat : K)
    (hwSum : finSum w = 1)
    (hyPos : ∀ i, (0 : K) < y i)
    (hyMeanPos : (0 : K) < finSum (fun i => w i * y i))
    (hyHatPos : (0 : K) < yHat) :
    let yMean := finSum (fun i => w i * y i)
    finSum (fun i => w i * itakuraSaito (log (y i / yMean))) ≤
    finSum (fun i => w i * itakuraSaito (log (y i / yHat))) := by
  have hdec := itakura_saito_bregman_mean_decomposition w y yHat hwSum hyPos hyMeanPos hyHatPos
  have hnn := itakura_saito_nonneg (log (finSum (fun i => w i * y i) / yHat))
  dsimp only at hdec ⊢
  grind

end RadiometryExp

section FlowAndTrust

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

omit [LE K] [LT K] [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K] in
/-- Exact step-0 residual-flow homotopy (`glint/flow.py` & `glint/model.py`):
    when `Delta_theta = 0` and `x_t = x_0`, the induced ODE velocity `(x_0 + Delta_theta - x_t) / (1 - t)`
    vanishes identically and any Euler/Heun step of size `dt` leaves `x_0` unchanged. -/
theorem residual_flow_step0_homotopy {n : Nat} (x0 : Vec K n) (t dt : K) (_ht : 1 - t ≠ 0) :
    let v : Vec K n := fun i => (x0 i + 0 - x0 i) / (1 - t)
    v = vZero ∧ vAdd x0 (vSmul dt v) = x0 := by
  dsimp only
  have hv : (fun i => (x0 i + (0 : K) - x0 i) / (1 - t)) = vZero := by
    funext i; unfold vZero; grind
  refine ⟨hv, ?_⟩
  rw [hv]
  funext i; unfold vAdd vSmul vZero; grind

omit [LE K] [LT K] [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K] in
/-- Exact `projects_once` linearity (`glint/flow.py:projects_once`):
    for ANY linear projector `Pi`, sample weights `p`, and target residuals `X`,
    `Pi (∑_k p_k X_k) = ∑_k p_k (Pi X_k)`. -/
theorem projects_once_linearity {n m : Nat} (Pi : Mat K n n) (p : Vec K m) (X : Fin m → Vec K n) :
    matVec Pi (fun j => finSum (fun k => p k * X k j)) =
    fun i => finSum (fun k => p k * matVec Pi (X k) i) := by
  funext i
  unfold matVec
  calc
    finSum (fun j => Pi i j * finSum (fun k => p k * X k j))
      = finSum (fun j => finSum (fun k => Pi i j * (p k * X k j))) :=
        finSum_congr (fun j => (finSum_smul_left (Pi i j) _).symm)
    _ = finSum (fun k => finSum (fun j => Pi i j * (p k * X k j))) := finSum_comm _
    _ = finSum (fun k => finSum (fun j => p k * (Pi i j * X k j))) :=
        finSum_congr (fun k => finSum_congr (fun j => by grind))
    _ = finSum (fun k => p k * finSum (fun j => Pi i j * X k j)) :=
        finSum_congr (fun k => finSum_smul_left (p k) _)

omit [LE K] [LT K] [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K] in
/-- Exact Lagrangian disocclusion noise unit-variance preservation
    (`glint/model.py:warp_unit_noise_backward`):
    if `s^2 = 1 - w^2`, blending independent unit-variance noise `w * warped + s * fresh`
    preserves exact unit variance `w^2 + s^2 = 1`. -/
theorem lagrangian_noise_unit_variance (w s : K) (hs : s * s = 1 - w * w) :
    w * w + s * s = 1 := by
  grind

/-- Clamping a scalar into `[0, 1]`. -/
noncomputable def clamp01 (x : K) : K :=
  open Classical in
  if x ≤ 0 then 0 else if (1 : K) ≤ x then 1 else x

theorem clamp01_bounds (x : K) : (0 : K) ≤ clamp01 x ∧ clamp01 x ≤ 1 := by
  have h1 : (0 : K) < (1 : K) := zero_lt_one_of_ordered
  unfold clamp01
  split
  · constructor <;> grind
  · split
    · constructor <;> grind
    · constructor <;> grind

/-- Exact 1D box-constrained convex quadratic minimizer:
    for `c > 0`, `t* = clamp01(b / c)` globally minimizes `f(t) = c t^2 - 2 b t` on `[0, 1]`. -/
theorem quad1d_clamp01_optimal {c b t : K} (hc : (0 : K) < c) (ht0 : (0 : K) ≤ t) (ht1 : t ≤ 1) :
    let tStar := clamp01 (b / c)
    c * (tStar * tStar) - (2 : K) * b * tStar ≤ c * (t * t) - (2 : K) * b * t := by
  have hne : c ≠ 0 := by grind
  let tStar := clamp01 (b / c)
  have hdiff : (c * (t * t) - (2 : K) * b * t) - (c * (tStar * tStar) - (2 : K) * b * tStar) =
      c * ((t - tStar) * (t - tStar)) + (2 : K) * (c * tStar - b) * (t - tStar) := by
    grind
  have hsq : (0 : K) ≤ c * ((t - tStar) * (t - tStar)) :=
    OrderedRing.mul_nonneg (by grind) (sq_nonneg _)
  have hlin : (0 : K) ≤ (c * tStar - b) * (t - tStar) := by
    unfold tStar clamp01
    split
    · rename_i hle0
      have hm := OrderedRing.mul_nonneg (by grind : (0 : K) ≤ -(b / c)) (by grind : (0 : K) ≤ c)
      have heq : (-(b / c)) * c = -b := by grind
      rw [heq] at hm
      exact OrderedRing.mul_nonneg (by grind) (by grind)
    · split
      · rename_i _ hge1
        have hm := OrderedRing.mul_nonneg (by grind : (0 : K) ≤ b / c - 1) (by grind : (0 : K) ≤ c)
        have heq : (b / c - 1) * c = b - c := by grind
        rw [heq] at hm
        have h1 : (0 : K) ≤ -(c * 1 - b) := by grind
        have h2 : (0 : K) ≤ -(t - 1) := by grind
        have hprod := OrderedRing.mul_nonneg h1 h2
        grind
      · have heq : c * (b / c) - b = 0 := by grind
        rw [heq]
        have h0 : (0 : K) * (t - b / c) = 0 := by grind
        rw [h0]
        exact Std.IsPreorder.le_refl 0
  have h2 : (0 : K) < (2 : K) := two_pos
  have h2lin : (0 : K) ≤ (2 : K) * ((c * tStar - b) * (t - tStar)) :=
    OrderedRing.mul_nonneg (by grind) hlin
  dsimp only
  grind

/-- 2D quadratic objective minimized by `glint/train.py:trust_in`:
    `q(a0, a1) = h00 a0^2 + 2 h01 a0 a1 + h11 a1^2 - 2 r0 a0 - 2 r1 a1`. -/
def trustCost2D (h00 h01 h11 r0 r1 a0 a1 : K) : K :=
  h00 * (a0 * a0) + (2 : K) * h01 * a0 * a1 + h11 * (a1 * a1) - (2 : K) * r0 * a0 - (2 : K) * r1 * a1

/-- 2D quadratic form `x^T H x` for symmetric 2×2 `H = [[h00, h01], [h01, h11]]`. -/
def quad2D (h00 h01 h11 d0 d1 : K) : K :=
  h00 * (d0 * d0) + (2 : K) * h01 * d0 * d1 + h11 * (d1 * d1)

theorem quad2D_nonneg_of_spd {h00 h01 h11 : K}
    (hh00 : (0 : K) < h00) (hdet : (0 : K) < h00 * h11 - h01 * h01) (d0 d1 : K) :
    (0 : K) ≤ quad2D h00 h01 h11 d0 d1 := by
  have hne : h00 ≠ 0 := by grind
  have hcomplete : h00 * quad2D h00 h01 h11 d0 d1 =
      (h00 * d0 + h01 * d1) * (h00 * d0 + h01 * d1) + (h00 * h11 - h01 * h01) * (d1 * d1) := by
    unfold quad2D; grind
  have h1 : (0 : K) ≤ (h00 * d0 + h01 * d1) * (h00 * d0 + h01 * d1) := sq_nonneg _
  have h2 : (0 : K) ≤ (h00 * h11 - h01 * h01) * (d1 * d1) :=
    OrderedRing.mul_nonneg (by grind) (sq_nonneg _)
  have hprod : (0 : K) ≤ h00 * quad2D h00 h01 h11 d0 d1 := by grind
  have hdiv := div_nonneg_of_nonneg_of_pos hprod hh00
  grind

private theorem trustCost2D_center {h00 h01 h11 r0 r1 s0 s1 x0 x1 : K}
    (hs0 : h00 * s0 + h01 * s1 = r0) (hs1 : h01 * s0 + h11 * s1 = r1) :
    trustCost2D h00 h01 h11 r0 r1 x0 x1 =
    trustCost2D h00 h01 h11 r0 r1 s0 s1 + quad2D h00 h01 h11 (x0 - s0) (x1 - s1) := by
  unfold trustCost2D quad2D
  grind

private theorem trustCost2D_ray_monotone {h00 h01 h11 r0 r1 s0 s1 a0 a1 lam : K}
    (hh00 : (0 : K) < h00) (hdet : (0 : K) < h00 * h11 - h01 * h01)
    (hs0 : h00 * s0 + h01 * s1 = r0) (hs1 : h01 * s0 + h11 * s1 = r1)
    (hl0 : (0 : K) ≤ lam) (hl1 : lam ≤ 1) :
    trustCost2D h00 h01 h11 r0 r1 ((1 - lam) * a0 + lam * s0) ((1 - lam) * a1 + lam * s1) ≤
    trustCost2D h00 h01 h11 r0 r1 a0 a1 := by
  have hc1 := trustCost2D_center (x0 := (1 - lam) * a0 + lam * s0) (x1 := (1 - lam) * a1 + lam * s1) hs0 hs1
  have hc2 := trustCost2D_center (x0 := a0) (x1 := a1) hs0 hs1
  rw [hc1, hc2]
  have hscale : quad2D h00 h01 h11 (((1 - lam) * a0 + lam * s0) - s0)
      (((1 - lam) * a1 + lam * s1) - s1) =
      ((1 - lam) * (1 - lam)) * quad2D h00 h01 h11 (a0 - s0) (a1 - s1) := by
    unfold quad2D; grind
  rw [hscale]
  let q := quad2D h00 h01 h11 (a0 - s0) (a1 - s1)
  have hqnn : (0 : K) ≤ q := quad2D_nonneg_of_spd hh00 hdet (a0 - s0) (a1 - s1)
  have h1ml : (0 : K) ≤ 1 - lam := by grind
  have hsqle : (1 - lam) * (1 - lam) ≤ 1 := by
    have hm := OrderedRing.mul_nonneg h1ml (by grind : (0 : K) ≤ 1 - (1 - lam))
    grind
  have hdiff := OrderedRing.mul_nonneg (by grind : (0 : K) ≤ 1 - (1 - lam) * (1 - lam)) hqnn
  have heq : (1 - (1 - lam) * (1 - lam)) * q = q - ((1 - lam) * (1 - lam)) * q := by grind
  rw [heq] at hdiff
  change trustCost2D h00 h01 h11 r0 r1 s0 s1 + ((1 - lam) * (1 - lam)) * q ≤
      trustCost2D h00 h01 h11 r0 r1 s0 s1 + q
  grind

private theorem trustCost2D_edge_left {h00 h01 h11 r0 r1 t : K}
    (hh11 : (0 : K) < h11) (ht0 : (0 : K) ≤ t) (ht1 : t ≤ 1) :
    trustCost2D h00 h01 h11 r0 r1 0 (clamp01 (r1 / h11)) ≤ trustCost2D h00 h01 h11 r0 r1 0 t := by
  have h := quad1d_clamp01_optimal (b := r1) hh11 ht0 ht1
  unfold trustCost2D
  grind

private theorem trustCost2D_edge_right {h00 h01 h11 r0 r1 t : K}
    (hh11 : (0 : K) < h11) (ht0 : (0 : K) ≤ t) (ht1 : t ≤ 1) :
    trustCost2D h00 h01 h11 r0 r1 1 (clamp01 ((r1 - h01) / h11)) ≤ trustCost2D h00 h01 h11 r0 r1 1 t := by
  have h := quad1d_clamp01_optimal (b := r1 - h01) hh11 ht0 ht1
  unfold trustCost2D
  grind

private theorem trustCost2D_edge_bottom {h00 h01 h11 r0 r1 t : K}
    (hh00 : (0 : K) < h00) (ht0 : (0 : K) ≤ t) (ht1 : t ≤ 1) :
    trustCost2D h00 h01 h11 r0 r1 (clamp01 (r0 / h00)) 0 ≤ trustCost2D h00 h01 h11 r0 r1 t 0 := by
  have h := quad1d_clamp01_optimal (b := r0) hh00 ht0 ht1
  unfold trustCost2D
  grind

private theorem trustCost2D_edge_top {h00 h01 h11 r0 r1 t : K}
    (hh00 : (0 : K) < h00) (ht0 : (0 : K) ≤ t) (ht1 : t ≤ 1) :
    trustCost2D h00 h01 h11 r0 r1 (clamp01 ((r0 - h01) / h00)) 1 ≤ trustCost2D h00 h01 h11 r0 r1 t 1 := by
  have h := quad1d_clamp01_optimal (b := r0 - h01) hh00 ht0 ht1
  unfold trustCost2D
  grind

private theorem segment_exit_1d {x sx : K} (hx0 : (0 : K) ≤ x) (hx1 : x ≤ 1) :
    (∃ (lam b : K), (b = 0 ∨ b = 1) ∧ (0 : K) ≤ lam ∧ lam ≤ 1 ∧
      (1 - lam) * x + lam * sx = b ∧
      ∀ mu, (0 : K) ≤ mu → mu ≤ lam → (0 : K) ≤ (1 - mu) * x + mu * sx ∧ (1 - mu) * x + mu * sx ≤ 1) ∨
    ((0 : K) ≤ sx ∧ sx ≤ 1 ∧
      ∀ mu, (0 : K) ≤ mu → mu ≤ 1 → (0 : K) ≤ (1 - mu) * x + mu * sx ∧ (1 - mu) * x + mu * sx ≤ 1) := by
  by_cases hs0 : sx < 0
  · left
    have hden : (0 : K) < x - sx := by grind
    have hdenNe : x - sx ≠ 0 := by grind
    refine ⟨x / (x - sx), 0, Or.inl rfl, div_nonneg_of_nonneg_of_pos hx0 hden, ?_, by grind, ?_⟩
    · have hd := div_nonneg_of_nonneg_of_pos (by grind : (0 : K) ≤ -sx) hden
      have hsub : (-sx) / (x - sx) = 1 - x / (x - sx) := by grind
      rw [hsub] at hd
      grind
    · intro mu hmu0 hmulam
      have h1 : (0 : K) ≤ (x / (x - sx) - mu) * (x - sx) :=
        OrderedRing.mul_nonneg (by grind) (by grind)
      have heq1 : (x / (x - sx) - mu) * (x - sx) = (1 - mu) * x + mu * sx := by grind
      rw [heq1] at h1
      have h2 : (0 : K) ≤ mu * (x - sx) := OrderedRing.mul_nonneg hmu0 (by grind)
      have heq2 : (1 - mu) * x + mu * sx = x - mu * (x - sx) := by grind
      constructor <;> grind
  · by_cases hs1 : 1 < sx
    · left
      have hden : (0 : K) < sx - x := by grind
      have hdenNe : sx - x ≠ 0 := by grind
      refine ⟨(1 - x) / (sx - x), 1, Or.inr rfl, div_nonneg_of_nonneg_of_pos (by grind) hden, ?_, by grind, ?_⟩
      · have hd := div_nonneg_of_nonneg_of_pos (by grind : (0 : K) ≤ sx - 1) hden
        have hsub : (sx - 1) / (sx - x) = 1 - (1 - x) / (sx - x) := by grind
        rw [hsub] at hd
        grind
      · intro mu hmu0 hmulam
        have h1 : (0 : K) ≤ ((1 - x) / (sx - x) - mu) * (sx - x) :=
          OrderedRing.mul_nonneg (by grind) (by grind)
        have heq1 : ((1 - x) / (sx - x) - mu) * (sx - x) = 1 - ((1 - mu) * x + mu * sx) := by grind
        rw [heq1] at h1
        have h2 : (0 : K) ≤ mu * (sx - x) := OrderedRing.mul_nonneg hmu0 (by grind)
        have heq2 : (1 - mu) * x + mu * sx = x + mu * (sx - x) := by grind
        constructor <;> grind
    · right
      refine ⟨by grind, by grind, ?_⟩
      intro mu hmu0 hmu1
      have h1 := OrderedRing.mul_nonneg (by grind : (0 : K) ≤ 1 - mu) hx0
      have h2 := OrderedRing.mul_nonneg hmu0 (by grind : (0 : K) ≤ sx)
      have h3 := OrderedRing.mul_nonneg (by grind : (0 : K) ≤ 1 - mu) (by grind : (0 : K) ≤ 1 - x)
      have h4 := OrderedRing.mul_nonneg hmu0 (by grind : (0 : K) ≤ 1 - sx)
      have heq : 1 - ((1 - mu) * x + mu * sx) = (1 - mu) * (1 - x) + mu * (1 - sx) := by grind
      constructor <;> grind

/-- Exact global optimality of the 5-candidate 2D box-constrained convex QP solver `glint/train.py:trust_in`:
    Given ANY 2×2 SPD Hessian `H` (`h00 > 0, h11 > 0, det H > 0`) and linear term `r`,
    let `a* = H^{-1} r` be the unconstrained minimizer and let the 4 clamped edge minimizers be:
      `eL = (0, clamp01(r1 / h11))`,         `eR = (1, clamp01((r1 - h01) / h11))`,
      `eB = (clamp01(r0 / h00), 0)`,         `eT = (clamp01((r0 - h01) / h00), 1)`.
    Then for EVERY feasible `(a0, a1) ∈ [0, 1]^2`, at least one feasible candidate among those
    exact 5 points checked by `trust_in` achieves `<= trustCost2D(a0, a1)`.
    In particular, the minimum over those 5 feasible candidates globally minimizes `trustCost2D`
    on `[0, 1]^2` and is NEVER worse than `(0, 0)` (engine's own picture) or `(1, 1)` (raw net). -/
theorem trust_in_2d_box_optimal {h00 h01 h11 r0 r1 : K}
    (hh00 : (0 : K) < h00) (hh11 : (0 : K) < h11) (hdet : (0 : K) < h00 * h11 - h01 * h01)
    {a0 a1 : K} (ha0_0 : (0 : K) ≤ a0) (ha0_1 : a0 ≤ 1) (ha1_0 : (0 : K) ≤ a1) (ha1_1 : a1 ≤ 1) :
    let det := h00 * h11 - h01 * h01
    let s0 := (h11 * r0 - h01 * r1) / det
    let s1 := (h00 * r1 - h01 * r0) / det
    let cost := trustCost2D h00 h01 h11 r0 r1
    let cL := cost 0 (clamp01 (r1 / h11))
    let cR := cost 1 (clamp01 ((r1 - h01) / h11))
    let cB := cost (clamp01 (r0 / h00)) 0
    let cT := cost (clamp01 ((r0 - h01) / h00)) 1
    (((0 : K) ≤ s0 ∧ s0 ≤ 1 ∧ (0 : K) ≤ s1 ∧ s1 ≤ 1) ∧ cost s0 s1 ≤ cost a0 a1) ∨
    cL ≤ cost a0 a1 ∨ cR ≤ cost a0 a1 ∨ cB ≤ cost a0 a1 ∨ cT ≤ cost a0 a1 := by
  let det := h00 * h11 - h01 * h01
  let s0 := (h11 * r0 - h01 * r1) / det
  let s1 := (h00 * r1 - h01 * r0) / det
  have hdetNe : det ≠ 0 := by grind
  have hstat0 : h00 * s0 + h01 * s1 = r0 := by grind
  have hstat1 : h01 * s0 + h11 * s1 = r1 := by grind
  have finish0 : ∀ {lam b0 : K}, (b0 = 0 ∨ b0 = 1) → (0 : K) ≤ lam → lam ≤ 1 →
      (1 - lam) * a0 + lam * s0 = b0 →
      (0 : K) ≤ (1 - lam) * a1 + lam * s1 → (1 - lam) * a1 + lam * s1 ≤ 1 →
      trustCost2D h00 h01 h11 r0 r1 0 (clamp01 (r1 / h11)) ≤ trustCost2D h00 h01 h11 r0 r1 a0 a1 ∨
      trustCost2D h00 h01 h11 r0 r1 1 (clamp01 ((r1 - h01) / h11)) ≤ trustCost2D h00 h01 h11 r0 r1 a0 a1 := by
    intro lam b0 hb0 hl0 hl1 heq hy0 hy1
    have hr := trustCost2D_ray_monotone (a0 := a0) (a1 := a1) hh00 hdet hstat0 hstat1 hl0 hl1
    rw [heq] at hr
    cases hb0 with
    | inl h0 =>
      subst h0
      exact Or.inl (Std.IsPreorder.le_trans _ _ _ (trustCost2D_edge_left hh11 hy0 hy1) hr)
    | inr h1 =>
      subst h1
      exact Or.inr (Std.IsPreorder.le_trans _ _ _ (trustCost2D_edge_right hh11 hy0 hy1) hr)
  have finish1 : ∀ {lam b1 : K}, (b1 = 0 ∨ b1 = 1) → (0 : K) ≤ lam → lam ≤ 1 →
      (1 - lam) * a1 + lam * s1 = b1 →
      (0 : K) ≤ (1 - lam) * a0 + lam * s0 → (1 - lam) * a0 + lam * s0 ≤ 1 →
      trustCost2D h00 h01 h11 r0 r1 (clamp01 (r0 / h00)) 0 ≤ trustCost2D h00 h01 h11 r0 r1 a0 a1 ∨
      trustCost2D h00 h01 h11 r0 r1 (clamp01 ((r0 - h01) / h00)) 1 ≤ trustCost2D h00 h01 h11 r0 r1 a0 a1 := by
    intro lam b1 hb1 hl0 hl1 heq hx0 hx1
    have hr := trustCost2D_ray_monotone (a0 := a0) (a1 := a1) hh00 hdet hstat0 hstat1 hl0 hl1
    rw [heq] at hr
    cases hb1 with
    | inl h0 =>
      subst h0
      exact Or.inl (Std.IsPreorder.le_trans _ _ _ (trustCost2D_edge_bottom hh00 hx0 hx1) hr)
    | inr h1 =>
      subst h1
      exact Or.inr (Std.IsPreorder.le_trans _ _ _ (trustCost2D_edge_top hh00 hx0 hx1) hr)
  dsimp only
  rcases segment_exit_1d (sx := s0) ha0_0 ha0_1 with
    ⟨lam0, b0, hb0, hl0_0, hl0_1, heq0, hstay0⟩ | ⟨hs0_0, hs0_1, hall0⟩
  · rcases segment_exit_1d (sx := s1) ha1_0 ha1_1 with
      ⟨lam1, b1, hb1, hl1_0, hl1_1, heq1, hstay1⟩ | ⟨hs1_0, hs1_1, hall1⟩
    · cases Std.IsLinearOrder.le_total lam0 lam1 with
      | inl hle =>
        have ⟨hy0, hy1⟩ := hstay1 lam0 hl0_0 hle
        rcases finish0 hb0 hl0_0 hl0_1 heq0 hy0 hy1 with hL | hR
        · exact Or.inr (Or.inl hL)
        · exact Or.inr (Or.inr (Or.inl hR))
      | inr hle =>
        have ⟨hx0, hx1⟩ := hstay0 lam1 hl1_0 hle
        rcases finish1 hb1 hl1_0 hl1_1 heq1 hx0 hx1 with hB | hT
        · exact Or.inr (Or.inr (Or.inr (Or.inl hB)))
        · exact Or.inr (Or.inr (Or.inr (Or.inr hT)))
    · have ⟨hy0, hy1⟩ := hall1 lam0 hl0_0 hl0_1
      rcases finish0 hb0 hl0_0 hl0_1 heq0 hy0 hy1 with hL | hR
      · exact Or.inr (Or.inl hL)
      · exact Or.inr (Or.inr (Or.inl hR))
  · rcases segment_exit_1d (sx := s1) ha1_0 ha1_1 with
      ⟨lam1, b1, hb1, hl1_0, hl1_1, heq1, _⟩ | ⟨hs1_0, hs1_1, _⟩
    · have ⟨hx0, hx1⟩ := hall0 lam1 hl1_0 hl1_1
      rcases finish1 hb1 hl1_0 hl1_1 heq1 hx0 hx1 with hB | hT
      · exact Or.inr (Or.inr (Or.inr (Or.inl hB)))
      · exact Or.inr (Or.inr (Or.inr (Or.inr hT)))
    · left
      refine ⟨⟨hs0_0, hs0_1, hs1_0, hs1_1⟩, ?_⟩
      have hc := trustCost2D_center (x0 := a0) (x1 := a1) hstat0 hstat1
      have hqnn := quad2D_nonneg_of_spd hh00 hdet (a0 - s0) (a1 - s1)
      have hsum : trustCost2D h00 h01 h11 r0 r1 s0 s1 ≤
          trustCost2D h00 h01 h11 r0 r1 s0 s1 + quad2D h00 h01 h11 (a0 - s0) (a1 - s1) := by
        clear finish0 finish1 hstat0 hstat1 hdetNe
        grind
      rw [← hc] at hsum
      exact hsum

end FlowAndTrust

end GlintProofs
