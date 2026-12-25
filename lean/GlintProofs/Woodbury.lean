import GlintProofs.Algebra

/-!
# GlintProofs.Woodbury

Formal verification of GLINT 0003 Dual Woodbury Posterior Solver, Perturb-and-MAP Covariance,
Gauss-Newton Manifold Retraction, and Symmetry-Adaptive Mirror-DCT / Zero-Pad Spectral Preconditioner
(`glint/woodbury.py` & `glint/projector.py`):
- Strict SPD of primal normal `H = W^{-1} + A^T R^{-1} A` and dual Schur `S = R + A W A^T`.
- Exact Dual Woodbury inverse identity: `Pi_W = W - W A^T S^{-1} A W` satisfies `H Pi_W = I`
  and `Pi_W H = I` identically.
- Strict self-adjointness and SPD of `Pi_W` (certifying `_SelfAdjointProjectVelocityFn` backward = forward).
- Exact null-space preservation: `A W v = 0 ==> Pi_W v = W v` (and `Pi v = v` for `W = I`).
- Exact Perturb-and-MAP covariance operator identity:
    `(I - W A^T S^{-1} A) W (I - W A^T S^{-1} A)^T + (W A^T S^{-1}) R (W A^T S^{-1})^T = H^{-1}`.
- Gauss-Newton retraction exact linear manifold landing (`R = 0`) and exact orthogonality to `ker(A)`.
- Exact 4-quadrant Symmetry-Adaptive embedding Gram identity `E_alpha^T E_alpha = (1 + 3 alpha^2) I`
  and strict SPD of the D2 Mirror-DCT / C2 Zero-Pad Fisher-Spectral Dual Woodbury preconditioner.
-/

namespace GlintProofs

open Lean.Grind

section WoodburyField

variable {K : Type} [Field K]

/-- Primal normal operator `H = W^{-1} + A^T R^{-1} A`. -/
def normalOp {n m : Nat} (Winv : Mat K n n) (A : Mat K m n) (Rinv : Mat K m m) : Mat K n n :=
  matAdd Winv (matMul (transpose A) (matMul Rinv A))

/-- Dual Schur complement `S = R + A W A^T`. -/
def schurOp {n m : Nat} (R : Mat K m m) (A : Mat K m n) (W : Mat K n n) : Mat K m m :=
  matAdd R (matMul A (matMul W (transpose A)))

/-- Dual Woodbury posterior covariance / null-space projector action:
    `Pi_W(v) = W v - W A^T S^{-1} A W v`. -/
def woodburyMat {n m : Nat} (W : Mat K n n) (A : Mat K m n) (Sinv : Mat K m m) : Mat K n n :=
  matSub W (matMul W (matMul (transpose A) (matMul Sinv (matMul A W))))

/-- Exact right-inverse Dual Woodbury identity: `H * Pi_W = I` (`glint/woodbury.py:DualWoodburySolver.project`). -/
theorem dual_woodbury_right_inv {n m : Nat}
    {W Winv : Mat K n n} {R Rinv Sinv : Mat K m m} (A : Mat K m n)
    (hW : IsInverse W Winv) (hR : IsInverse R Rinv)
    (hS : IsInverse (schurOp R A W) Sinv) (v : Vec K n) :
    matVec (normalOp Winv A Rinv) (matVec (woodburyMat W A Sinv) v) = v := by
  let wv : Vec K n := matVec W v
  let z : Vec K m := matVec Sinv (matVec A wv)
  have hPi : matVec (woodburyMat W A Sinv) v = vSub wv (matVec W (matVec (transpose A) z)) := by
    unfold woodburyMat
    rw [matVec_matSub, matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
  have hS_z : vAdd (matVec R z) (matVec A (matVec W (matVec (transpose A) z))) = matVec A wv := by
    have hs := hS.1 (matVec A wv)
    unfold schurOp at hs
    rw [matVec_matAdd, matVec_matMul, matVec_matMul] at hs
    exact hs
  have hA_Pi : matVec A (matVec (woodburyMat W A Sinv) v) = matVec R z := by
    rw [hPi, matVec_sub]
    funext i
    have hi : matVec R z i + matVec A (matVec W (matVec (transpose A) z)) i = matVec A wv i :=
      congrFun hS_z i
    unfold vSub
    grind
  unfold normalOp
  rw [matVec_matAdd, matVec_matMul, matVec_matMul, hA_Pi, hR.2 z]
  rw [hPi, matVec_sub, hW.2 v, hW.2 (matVec (transpose A) z)]
  funext i
  unfold vAdd vSub
  grind

/-- Exact left-inverse Dual Woodbury identity: `Pi_W * H = I`. -/
theorem dual_woodbury_left_inv {n m : Nat}
    {W Winv : Mat K n n} {R Rinv Sinv : Mat K m m} (A : Mat K m n)
    (hW : IsInverse W Winv) (hR : IsInverse R Rinv)
    (hS : IsInverse (schurOp R A W) Sinv) (x : Vec K n) :
    matVec (woodburyMat W A Sinv) (matVec (normalOp Winv A Rinv) x) = x := by
  let q : Vec K m := matVec Rinv (matVec A x)
  have hHx : matVec (normalOp Winv A Rinv) x = vAdd (matVec Winv x) (matVec (transpose A) q) := by
    unfold normalOp
    rw [matVec_matAdd, matVec_matMul, matVec_matMul]
  have hWHx : matVec W (matVec (normalOp Winv A Rinv) x) =
      vAdd x (matVec W (matVec (transpose A) q)) := by
    rw [hHx, matVec_add, hW.1 x]
  have hAWHx : matVec A (matVec W (matVec (normalOp Winv A Rinv) x)) =
      matVec (schurOp R A W) q := by
    rw [hWHx, matVec_add]
    unfold schurOp
    rw [matVec_matAdd, matVec_matMul, matVec_matMul, hR.1 (matVec A x)]
  unfold woodburyMat
  rw [matVec_matSub, matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
  rw [hAWHx, hS.2 q, hWHx]
  funext i
  unfold vAdd vSub
  grind

/-- Combined Dual Woodbury exact matrix inverse theorem: `IsInverse H Pi_W`. -/
theorem dual_woodbury_is_inverse {n m : Nat}
    {W Winv : Mat K n n} {R Rinv Sinv : Mat K m m} (A : Mat K m n)
    (hW : IsInverse W Winv) (hR : IsInverse R Rinv)
    (hS : IsInverse (schurOp R A W) Sinv) :
    IsInverse (normalOp Winv A Rinv) (woodburyMat W A Sinv) :=
  ⟨dual_woodbury_right_inv A hW hR hS, dual_woodbury_left_inv A hW hR hS⟩

/-- Exact null-space preservation: for any `v` with `A (W v) = 0`, `Pi_W v = W v` identically. -/
theorem dual_woodbury_preserves_nullspace {n m : Nat}
    (W : Mat K n n) (A : Mat K m n) (Sinv : Mat K m m)
    {v : Vec K n} (hNull : matVec A (matVec W v) = vZero) :
    matVec (woodburyMat W A Sinv) v = matVec W v := by
  unfold woodburyMat
  rw [matVec_matSub, matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
  rw [hNull, matVec_zero, matVec_zero, matVec_zero]
  funext i
  unfold vSub vZero
  grind

/-- Exact identity action on `ker(A)` when `W = I` (`MetricNyquistOrthogonalProjector`):
    if `A v = 0` then `Pi v = v` with zero attenuation regardless of observation stiffness. -/
theorem dual_woodbury_id_on_nullspace {n m : Nat}
    (A : Mat K m n) (Sinv : Mat K m m)
    {v : Vec K n} (hNull : matVec A v = vZero) :
    matVec (woodburyMat matId A Sinv) v = v := by
  have h1 : matVec A (matVec matId v) = vZero := by rw [matVec_id]; exact hNull
  rw [dual_woodbury_preserves_nullspace matId A Sinv h1, matVec_id]

/-- Exact Dual Perturb-and-MAP covariance operator identity (`glint/woodbury.py:sample_perturb_and_map`):
    Let `K_g = W A^T S^{-1}`, `M_1 = I - K_g A`, `M_2 = K_g` so `eps = M_1 eta1 + M_2 eta2`.
    Then for symmetric `W, R` and exact Schur inverse `Sinv` of `S = R + A W A^T`,
      `M_1 W M_1^T + M_2 R M_2^T = W - W A^T S^{-1} A W = Pi_W = H^{-1}` identically. -/
theorem perturb_and_map_covariance_identity {n m : Nat}
    {W : Mat K n n} {R Sinv : Mat K m m} (A : Mat K m n)
    (hWsym : IsSym W) (hRsym : IsSym R)
    (hS : IsInverse (schurOp R A W) Sinv) :
    let Kg : Mat K n m := matMul W (matMul (transpose A) Sinv)
    let M1 : Mat K n n := matSub matId (matMul Kg A)
    matAdd (matMul M1 (matMul W (transpose M1))) (matMul Kg (matMul R (transpose Kg))) =
    woodburyMat W A Sinv := by
  have hSsym : IsSym (schurOp R A W) := by
    intro i j
    rw [← dot_stdBasis_matVec (schurOp R A W) i j, ← dot_stdBasis_matVec (schurOp R A W) j i]
    unfold schurOp
    rw [matVec_matAdd, matVec_matAdd, dot_add_right, dot_add_right]
    have h1 : dot (stdBasis i) (matVec R (stdBasis j)) = dot (stdBasis j) (matVec R (stdBasis i)) := by
      rw [dot_matVec_sym hRsym, dot_comm]
    have h2 : dot (stdBasis i) (matVec (matMul A (matMul W (transpose A))) (stdBasis j)) =
              dot (stdBasis j) (matVec (matMul A (matMul W (transpose A))) (stdBasis i)) := by
      rw [matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
      rw [dot_matVec_transpose A, dot_matVec_transpose A, dot_matVec_sym hWsym, dot_comm]
    rw [h1, h2]
  have hSinvSym : IsSym Sinv := isSym_inv hSsym hS
  have hWtr : transpose W = W := by funext i j; exact hWsym j i
  have hSinvTr : transpose Sinv = Sinv := by funext i j; exact hSinvSym j i
  dsimp only
  refine mat_ext_of_matVec (fun x => ?_)
  let Kg : Mat K n m := matMul W (matMul (transpose A) Sinv)
  let M1 : Mat K n n := matSub matId (matMul Kg A)
  have hKgT : ∀ y : Vec K n, matVec (transpose Kg) y = matVec Sinv (matVec A (matVec W y)) := by
    intro y
    change matVec (transpose (matMul W (matMul (transpose A) Sinv))) y = _
    rw [transpose_matMul, transpose_matMul, transpose_transpose, hWtr, hSinvTr]
    rw [matVec_matMul, matVec_matMul]
  have hM1T : ∀ y : Vec K n,
      matVec (transpose M1) y = vSub y (matVec (transpose A) (matVec (transpose Kg) y)) := by
    intro y
    have htrM1 : transpose M1 = matSub matId (matMul (transpose A) (transpose Kg)) := by
      funext i j
      unfold M1 transpose matSub matId
      have hprod := congrFun (congrFun (transpose_matMul Kg A) i) j
      unfold transpose at hprod
      rw [← hprod]
      by_cases hij : i = j
      · subst hij; simp
      · have hji : j ≠ i := Ne.symm hij
        simp [hij, hji]
    rw [htrM1, matVec_matSub, matVec_id, matVec_matMul]
  let z : Vec K m := matVec Sinv (matVec A (matVec W x))
  have hKgTx : matVec (transpose Kg) x = z := hKgT x
  have hWM1Tx : matVec W (matVec (transpose M1) x) =
      vSub (matVec W x) (matVec W (matVec (transpose A) z)) := by
    rw [hM1T x, hKgTx, matVec_sub]
  have hterm1 : matVec M1 (matVec W (matVec (transpose M1) x)) =
      vSub (vSub (matVec W x) (matVec W (matVec (transpose A) z)))
           (matVec Kg (vSub (matVec A (matVec W x)) (matVec A (matVec W (matVec (transpose A) z))))) := by
    rw [hWM1Tx]
    unfold M1
    rw [matVec_matSub, matVec_id, matVec_matMul, matVec_sub]
  have hterm2 : matVec Kg (matVec R (matVec (transpose Kg) x)) = matVec Kg (matVec R z) := by
    rw [hKgTx]
  have hS_cancel : vAdd (matVec R z) (matVec A (matVec W (matVec (transpose A) z))) =
      matVec A (matVec W x) := by
    have hs := hS.1 (matVec A (matVec W x))
    unfold schurOp at hs
    rw [matVec_matAdd, matVec_matMul, matVec_matMul] at hs
    exact hs
  have hdiff_eq : vSub (matVec A (matVec W x)) (matVec A (matVec W (matVec (transpose A) z))) =
      matVec R z := by
    funext i
    have hi := congrFun hS_cancel i
    unfold vAdd at hi
    unfold vSub
    grind
  rw [matVec_matAdd, matVec_matMul M1, matVec_matMul W, matVec_matMul Kg, matVec_matMul R]
  rw [hterm1, hterm2, hdiff_eq]
  have hcancel : vAdd (vSub (vSub (matVec W x) (matVec W (matVec (transpose A) z))) (matVec Kg (matVec R z)))
      (matVec Kg (matVec R z)) =
      vSub (matVec W x) (matVec W (matVec (transpose A) z)) := by
    funext i; unfold vAdd vSub; grind
  rw [hcancel]
  unfold woodburyMat
  rw [matVec_matSub, matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]

/-- Gauss-Newton linear manifold landing (`R = 0`):
    for `du = -W A^T (A W A^T)^{-1} (A u - y)`, `A (u + du) = y` identically. -/
theorem gauss_newton_retraction_exact_linear {n m : Nat}
    {W : Mat K n n} {S0inv : Mat K m m} (A : Mat K m n)
    (hS0 : IsInverse (matMul A (matMul W (transpose A))) S0inv)
    (u : Vec K n) (y : Vec K m) :
    let du := vNeg (matVec W (matVec (transpose A) (matVec S0inv (vSub (matVec A u) y))))
    matVec A (vAdd u du) = y := by
  dsimp only
  rw [matVec_add, matVec_neg]
  have h1 : matVec A (matVec W (matVec (transpose A) (matVec S0inv (vSub (matVec A u) y)))) =
      vSub (matVec A u) y := by
    have hmul : matVec A (matVec W (matVec (transpose A) (matVec S0inv (vSub (matVec A u) y)))) =
        matVec (matMul A (matMul W (transpose A))) (matVec S0inv (vSub (matVec A u) y)) := by
      rw [matVec_matMul, matVec_matMul]
    rw [hmul, hS0.1]
  rw [h1]
  funext i
  unfold vAdd vNeg vSub
  grind

/-- Gauss-Newton retraction strict orthogonality to `ker(A)` (`glint/woodbury.py:gauss_newton_retract`):
    for ANY damped Schur inverse `Sinv`, ANY residual `r`, and ANY `v ∈ ker(A)`,
    `<du, W^{-1} v> = 0` (so `du ⊥ ker(A)` in the prior metric `W^{-1}`, and `<du, v> = 0` when `W = I`). -/
theorem gauss_newton_retraction_orthogonal_to_nullspace {n m : Nat}
    {W Winv : Mat K n n} (A : Mat K m n) (Sinv : Mat K m m)
    (hW : IsInverse W Winv) (hWsym : IsSym W)
    (r : Vec K m) {v : Vec K n} (hNull : matVec A v = vZero) :
    let du := vNeg (matVec W (matVec (transpose A) (matVec Sinv r)))
    dot du (matVec Winv v) = 0 := by
  dsimp only
  rw [dot_neg_left, ← dot_matVec_sym hWsym, hW.1 v, ← dot_matVec_transpose A, hNull, dot_zero_right]
  grind

/-- 4-quadrant Symmetry-Adaptive mirror/zero-pad embedding Gram identity (`glint/projector.py:528`):
    Given three orthogonal flip operators `Rx, Ry, Rxy` (`R^T R = I`), the stacked embedding
    `E_alpha(x) = (x, alpha Rx x, alpha Ry x, alpha Rxy x)` satisfies
      `E_alpha^T E_alpha = (1 + 3 alpha^2) I` identically (covering both `alpha = 1` D2 Mirror-DCT
      with norm factor `4` and `alpha = 0` C2 Zero-Pad with norm factor `1`). -/
theorem mirror_embedding_gram_identity {n : Nat}
    (Rx Ry Rxy : Mat K n n)
    (hRx : ∀ x : Vec K n, matVec (transpose Rx) (matVec Rx x) = x)
    (hRy : ∀ x : Vec K n, matVec (transpose Ry) (matVec Ry x) = x)
    (hRxy : ∀ x : Vec K n, matVec (transpose Rxy) (matVec Rxy x) = x)
    (alpha : K) (x : Vec K n) :
    vAdd x (vAdd (matVec (transpose Rx) (vSmul alpha (vSmul alpha (matVec Rx x))))
           (vAdd (matVec (transpose Ry) (vSmul alpha (vSmul alpha (matVec Ry x))))
                 (matVec (transpose Rxy) (vSmul alpha (vSmul alpha (matVec Rxy x)))))) =
    vSmul ((1 : K) + (3 : K) * (alpha * alpha)) x := by
  rw [matVec_smul, matVec_smul, hRx, matVec_smul, matVec_smul, hRy,
      matVec_smul, matVec_smul, hRxy]
  funext i
  unfold vAdd vSmul
  grind

end WoodburyField

section WoodburyOrdered

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- Primal normal operator `H = W^{-1} + A^T R^{-1} A` is strictly SPD whenever `W^{-1}` is SPD
    and `R^{-1}` is symmetric PSD. -/
theorem normal_spd {n m : Nat} {Winv : Mat K n n} {Rinv : Mat K m m} (A : Mat K m n)
    (hW : IsSPD Winv) (hRsym : IsSym Rinv) (hRpsd : IsPSD Rinv) :
    IsSPD (normalOp Winv A Rinv) := by
  constructor
  · intro i j
    rw [← dot_stdBasis_matVec (normalOp Winv A Rinv) i j,
        ← dot_stdBasis_matVec (normalOp Winv A Rinv) j i]
    unfold normalOp
    rw [matVec_matAdd, matVec_matAdd, dot_add_right, dot_add_right]
    have h1 : dot (stdBasis i) (matVec Winv (stdBasis j)) =
              dot (stdBasis j) (matVec Winv (stdBasis i)) := by
      rw [dot_matVec_sym hW.1, dot_comm]
    have h2 : dot (stdBasis i) (matVec (matMul (transpose A) (matMul Rinv A)) (stdBasis j)) =
              dot (stdBasis j) (matVec (matMul (transpose A) (matMul Rinv A)) (stdBasis i)) := by
      rw [matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
      rw [dot_matVec_transpose (transpose A), dot_matVec_transpose (transpose A), transpose_transpose]
      rw [dot_matVec_sym hRsym, dot_comm]
    rw [h1, h2]
  · intro x hx
    unfold quadForm normalOp
    rw [matVec_matAdd, dot_add_right, matVec_matMul, matVec_matMul]
    rw [dot_matVec_transpose (transpose A), transpose_transpose]
    exact add_pos_of_pos_of_nonneg (hW.2 x hx) (hRpsd (matVec A x))

/-- Dual Schur complement `S = R + A W A^T` is strictly SPD whenever `R` is SPD and `W` is symmetric PSD. -/
theorem schur_spd {n m : Nat} {R : Mat K m m} {W : Mat K n n} (A : Mat K m n)
    (hR : IsSPD R) (hWsym : IsSym W) (hWpsd : IsPSD W) :
    IsSPD (schurOp R A W) := by
  constructor
  · intro i j
    rw [← dot_stdBasis_matVec (schurOp R A W) i j,
        ← dot_stdBasis_matVec (schurOp R A W) j i]
    unfold schurOp
    rw [matVec_matAdd, matVec_matAdd, dot_add_right, dot_add_right]
    have h1 : dot (stdBasis i) (matVec R (stdBasis j)) =
              dot (stdBasis j) (matVec R (stdBasis i)) := by
      rw [dot_matVec_sym hR.1, dot_comm]
    have h2 : dot (stdBasis i) (matVec (matMul A (matMul W (transpose A))) (stdBasis j)) =
              dot (stdBasis j) (matVec (matMul A (matMul W (transpose A))) (stdBasis i)) := by
      rw [matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
      rw [dot_matVec_transpose A, dot_matVec_transpose A]
      rw [dot_matVec_sym hWsym, dot_comm]
    rw [h1, h2]
  · intro z hz
    unfold quadForm schurOp
    rw [matVec_matAdd, dot_add_right, matVec_matMul, matVec_matMul, dot_matVec_transpose A]
    exact add_pos_of_pos_of_nonneg (hR.2 z hz) (hWpsd (matVec (transpose A) z))

/-- Self-adjointness and strict SPD of `Pi_W = W - W A^T S^{-1} A W = H^{-1}`,
    certifying `_SelfAdjointProjectVelocityFn` (`Pi^T = Pi`, backward = forward). -/
theorem dual_woodbury_spd {n m : Nat}
    {W Winv : Mat K n n} {R Rinv Sinv : Mat K m m} (A : Mat K m n)
    (hW : IsSPD W) (hWinv : IsInverse W Winv)
    (hR : IsSPD R) (hRinv : IsInverse R Rinv)
    (hS : IsInverse (schurOp R A W) Sinv) :
    IsSPD (woodburyMat W A Sinv) := by
  have hWinvSPD : IsSPD Winv := isSPD_inv hW hWinv
  have hRinvSPD : IsSPD Rinv := isSPD_inv hR hRinv
  have hHSPD : IsSPD (normalOp Winv A Rinv) := normal_spd A hWinvSPD hRinvSPD.1 (isPSD_of_isSPD hRinvSPD)
  exact isSPD_inv hHSPD (dual_woodbury_is_inverse A hWinv hRinv hS)

/-- Strict SPD of the Symmetry-Adaptive Fisher-Spectral Dual Woodbury Preconditioner
    (`glint/projector.py:_build_spectral_preconditioner`, line 529):
    `M = diag(inact_inv_d) + B^T (norm_mir * E^T D_spec E) B` is strictly SPD whenever:
    - `inact_inv_d i > 0` on inactive pixels (`b i = 0`) and `>= 0` everywhere,
    - `b i > 0` on active pixels (`inact_inv_d i = 0`),
    - `norm_mir > 0`, `D_spec` is SPD, and `E` is injective (`E u = 0 ==> u = 0`). -/
theorem spectral_precond_spd {n p : Nat}
    (inactInvD b : Vec K n) (E : Mat K p n) (Dspec : Mat K p p) (normMir : K)
    (hInactNonneg : ∀ i, (0 : K) ≤ inactInvD i)
    (hCover : ∀ i, (0 : K) < inactInvD i ∨ b i ≠ 0)
    (hNormPos : (0 : K) < normMir)
    (hDspecSPD : IsSPD Dspec)
    (hEinj : ∀ u : Vec K n, matVec E u = vZero → u = vZero) :
    let B : Mat K n n := fun i j => if i = j then b i else 0
    let M : Mat K n n :=
      matAdd (fun i j => if i = j then inactInvD i else 0)
             (matSmul normMir (matMul B (matMul (transpose E) (matMul Dspec (matMul E B)))))
    IsSPD M := by
  dsimp only
  let Ddiag : Mat K n n := fun i j => if i = j then inactInvD i else 0
  let B : Mat K n n := fun i j => if i = j then b i else 0
  have hBsym : IsSym B := by
    intro i j; unfold B; by_cases h : i = j
    · subst h; simp
    · have h2 : j ≠ i := Ne.symm h; simp [h, h2]
  have hDsym : IsSym Ddiag := by
    intro i j; unfold Ddiag; by_cases h : i = j
    · subst h; simp
    · have h2 : j ≠ i := Ne.symm h; simp [h, h2]
  have hBvec : ∀ (x : Vec K n) (i : Fin n), matVec B x i = b i * x i := by
    intro x i; unfold matVec B
    refine Eq.trans (finSum_congr (fun j => ?_)) (finSum_ite_eq i (fun j => b i * x j))
    split <;> grind
  have hDvec : ∀ (x : Vec K n) (i : Fin n), matVec Ddiag x i = inactInvD i * x i := by
    intro x i; unfold matVec Ddiag
    refine Eq.trans (finSum_congr (fun j => ?_)) (finSum_ite_eq i (fun j => inactInvD i * x j))
    split <;> grind
  constructor
  · intro i j
    let M := matAdd Ddiag (matSmul normMir (matMul B (matMul (transpose E) (matMul Dspec (matMul E B)))))
    change M i j = M j i
    rw [← dot_stdBasis_matVec M i j, ← dot_stdBasis_matVec M j i]
    unfold M
    rw [matVec_matAdd, matVec_matAdd, dot_add_right, dot_add_right]
    have h1 : dot (stdBasis i) (matVec Ddiag (stdBasis j)) =
              dot (stdBasis j) (matVec Ddiag (stdBasis i)) := by
      rw [dot_matVec_sym hDsym, dot_comm]
    have h2 : dot (stdBasis i) (matVec (matSmul normMir (matMul B (matMul (transpose E) (matMul Dspec (matMul E B))))) (stdBasis j)) =
              dot (stdBasis j) (matVec (matSmul normMir (matMul B (matMul (transpose E) (matMul Dspec (matMul E B))))) (stdBasis i)) := by
      rw [matVec_matSmul, matVec_matSmul, dot_smul_right, dot_smul_right]
      congr 1
      rw [matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
      rw [matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
      rw [dot_matVec_sym hBsym, dot_matVec_transpose (transpose E), transpose_transpose]
      rw [dot_matVec_sym hDspecSPD.1]
      rw [dot_matVec_transpose E, dot_matVec_sym hBsym, dot_comm]
    rw [h1, h2]
  · intro x hx
    unfold quadForm
    rw [matVec_matAdd, dot_add_right, matVec_matSmul, dot_smul_right]
    rw [matVec_matMul, matVec_matMul, matVec_matMul, matVec_matMul]
    rw [dot_matVec_sym hBsym, dot_matVec_transpose (transpose E), transpose_transpose]
    have hq1 : dot x (matVec Ddiag x) = finSum (fun i => inactInvD i * (x i * x i)) := by
      unfold dot
      refine finSum_congr (fun i => ?_)
      rw [hDvec x i]
      grind
    have h1 : (0 : K) ≤ dot x (matVec Ddiag x) := by
      rw [hq1]
      exact finSum_nonneg (fun i => OrderedRing.mul_nonneg (hInactNonneg i) (sq_nonneg (x i)))
    have h2 : (0 : K) ≤ normMir * quadForm Dspec (matVec E (matVec B x)) :=
      OrderedRing.mul_nonneg (by grind) (isPSD_of_isSPD hDspecSPD _)
    by_cases hBx : matVec B x = vZero
    · have hq1_ne : dot x (matVec Ddiag x) ≠ 0 := by
        intro hz
        rw [hq1] at hz
        have hall := (finSum_eq_zero_iff_of_nonneg
          (fun i => OrderedRing.mul_nonneg (hInactNonneg i) (sq_nonneg (x i)))).mp hz
        apply hx
        funext i
        have hi := hall i
        have hbi : b i * x i = 0 := by
          have := congrFun hBx i
          rw [hBvec x i] at this
          exact this
        cases hCover i with
        | inl hpos =>
          have hsq : x i * x i = 0 := mul_left_cancel_zero (by grind) hi
          exact sq_eq_zero_iff.mp hsq
        | inr hbne =>
          exact mul_left_cancel_zero hbne hbi
      have h1pos : (0 : K) < dot x (matVec Ddiag x) := by grind
      exact add_pos_of_pos_of_nonneg h1pos h2
    · have hEBx : matVec E (matVec B x) ≠ vZero := fun hz => hBx (hEinj _ hz)
      have h2pos : (0 : K) < normMir * quadForm Dspec (matVec E (matVec B x)) :=
        OrderedRing.mul_pos hNormPos (hDspecSPD.2 _ hEBx)
      exact add_pos_of_nonneg_of_pos h1 h2pos

end WoodburyOrdered

end GlintProofs
