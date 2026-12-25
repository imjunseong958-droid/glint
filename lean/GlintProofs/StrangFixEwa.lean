import GlintProofs.Algebra
import GlintProofs.Woodbury

/-!
# GlintProofs.StrangFixEwa

Formal verification of GLINT 0003 Strang-Fix Zero-Nyquist Parity-Balanced EWA, exact gather/scatter
adjointness, and orthonormal 2D Haar wavelet Parseval identity (`glint/projector.py` & `glint/flow.py`):
- 1D parity balancing (`_balance_1d`): exact non-negativity (`w >= 0`), unit sum (`sum w = 1`),
  closed-form Nyquist frequency response `L_hat_G(pi) = (1 - alpha) * (s_even - s_odd)`, and
  exact zero Nyquist response `L_hat_G(pi) == 0` at `alpha = 1`.
- Zero Nyquist passband collapse: any Nyquist mode with `L_G v = 0` passes through the Dual
  Woodbury projector `(I + A^T A)^{-1}` with exact gain `1.0` regardless of stiffness `gamma`.
- 2D 4-coset parity balancing: exact non-negativity (`w >= 0`), unit sum (`sum w = 1`), and
  simultaneous exact zeros at ALL THREE 2D Nyquist frequencies `(pi, 0)`, `(0, pi)`, `(pi, pi)`
  at `alpha_2d = 1`.
- Exact forward-gather / backward-scatter-add EWA adjoint `<y, L_G x> = <L_G^T y, x>` for
  arbitrary image dimensions, tap counts, index maps, and spatially varying weights.
- Exact orthonormal 2D Haar wavelet Parseval identity `LL^2 + LH^2 + HL^2 + HH^2 = tl^2 + tr^2 + bl^2 + br^2`.
-/

namespace GlintProofs

open Lean.Grind

section StrangFix1D

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- 1D parity-balanced EWA weight formula matching `glint/projector.py:_balance_1d`. -/
def balance1D {k : Nat} (w : Vec K k) (isOdd : Fin k → Bool) (alpha : K) : Vec K k :=
  let sOdd := finSum (fun i => if isOdd i then w i else 0)
  let sEven := finSum (fun i => if isOdd i then 0 else w i)
  let tOdd := (1 - alpha) * sOdd + alpha * ((1 : K) / 2)
  let tEven := 1 - tOdd
  fun i => if isOdd i then w i * (tOdd / sOdd) else w i * (tEven / sEven)

/-- 1D parity balancing preserves non-negativity `w_bal i >= 0` for all `alpha ∈ [0, 1]`. -/
theorem balance_1d_nonneg {k : Nat} (w : Vec K k) (isOdd : Fin k → Bool) (alpha : K)
    (hw : ∀ i, (0 : K) ≤ w i)
    (hsum : finSum w = 1)
    (hOddPos : (0 : K) < finSum (fun i => if isOdd i then w i else 0))
    (hEvenPos : (0 : K) < finSum (fun i => if isOdd i then 0 else w i))
    (ha0 : (0 : K) ≤ alpha) (ha1 : alpha ≤ 1) (i : Fin k) :
    (0 : K) ≤ balance1D w isOdd alpha i := by
  let sOdd := finSum (fun j => if isOdd j then w j else 0)
  let sEven := finSum (fun j => if isOdd j then 0 else w j)
  have hSplit : sOdd + sEven = 1 := by
    rw [← finSum_add]
    have heq : finSum (fun j => (if isOdd j then w j else 0) + (if isOdd j then 0 else w j)) =
        finSum w := finSum_congr (fun j => by cases isOdd j <;> simp <;> grind)
    rw [heq, hsum]
  have h1ma : (0 : K) ≤ 1 - alpha := by grind
  have hhalf : (0 : K) < (1 : K) / 2 := half_pos
  have htOdd_ge : (0 : K) ≤ (1 - alpha) * sOdd + alpha * ((1 : K) / 2) := by
    have h1 := OrderedRing.mul_nonneg h1ma (by grind : (0 : K) ≤ sOdd)
    have h2 := OrderedRing.mul_nonneg ha0 (by grind : (0 : K) ≤ (1 : K) / 2)
    grind
  have htEven_eq : 1 - ((1 - alpha) * sOdd + alpha * ((1 : K) / 2)) =
      (1 - alpha) * sEven + alpha * ((1 : K) / 2) := by
    have h2 : (2 : K) ≠ 0 := two_ne_zero
    grind
  have htEven_ge : (0 : K) ≤ 1 - ((1 - alpha) * sOdd + alpha * ((1 : K) / 2)) := by
    rw [htEven_eq]
    have h1 := OrderedRing.mul_nonneg h1ma (by grind : (0 : K) ≤ sEven)
    have h2 := OrderedRing.mul_nonneg ha0 (by grind : (0 : K) ≤ (1 : K) / 2)
    grind
  unfold balance1D
  cases h : isOdd i
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact OrderedRing.mul_nonneg (hw i) (div_nonneg_of_nonneg_of_pos htEven_ge hEvenPos)
  · simp only [↓reduceIte]
    exact OrderedRing.mul_nonneg (hw i) (div_nonneg_of_nonneg_of_pos htOdd_ge hOddPos)

/-- 1D parity balancing preserves exact partition of unity `∑ w_bal = 1` for ALL `alpha`. -/
theorem balance_1d_unit_sum {k : Nat} (w : Vec K k) (isOdd : Fin k → Bool) (alpha : K)
    (hOddNe : finSum (fun i => if isOdd i then w i else 0) ≠ 0)
    (hEvenNe : finSum (fun i => if isOdd i then 0 else w i) ≠ 0) :
    finSum (balance1D w isOdd alpha) = 1 := by
  let sOdd := finSum (fun j => if isOdd j then w j else 0)
  let sEven := finSum (fun j => if isOdd j then 0 else w j)
  let tOdd := (1 - alpha) * sOdd + alpha * ((1 : K) / 2)
  let tEven := 1 - tOdd
  have hsplit : finSum (balance1D w isOdd alpha) =
      finSum (fun i => (if isOdd i then w i else 0) * (tOdd / sOdd)) +
      finSum (fun i => (if isOdd i then 0 else w i) * (tEven / sEven)) := by
    rw [← finSum_add]
    refine finSum_congr (fun i => ?_)
    unfold balance1D
    cases isOdd i <;> simp <;> grind
  rw [hsplit, finSum_smul_right, finSum_smul_right]
  grind

/-- Exact closed-form 1D Nyquist response `L_hat_G(pi) = ∑ (-1)^{odd(i)} w_bal(i) = (1 - alpha) * (sEven - sOdd)`. -/
theorem balance_1d_nyquist_response {k : Nat} (w : Vec K k) (isOdd : Fin k → Bool) (alpha : K)
    (hsum : finSum w = 1)
    (hOddNe : finSum (fun i => if isOdd i then w i else 0) ≠ 0)
    (hEvenNe : finSum (fun i => if isOdd i then 0 else w i) ≠ 0) :
    finSum (fun i => (if isOdd i then (-1 : K) else 1) * balance1D w isOdd alpha i) =
    (1 - alpha) * (finSum (fun i => if isOdd i then 0 else w i) -
                   finSum (fun i => if isOdd i then w i else 0)) := by
  let sOdd := finSum (fun j => if isOdd j then w j else 0)
  let sEven := finSum (fun j => if isOdd j then 0 else w j)
  let tOdd := (1 - alpha) * sOdd + alpha * ((1 : K) / 2)
  let tEven := 1 - tOdd
  have hSplit : sOdd + sEven = 1 := by
    rw [← finSum_add]
    have heq : finSum (fun j => (if isOdd j then w j else 0) + (if isOdd j then 0 else w j)) =
        finSum w := finSum_congr (fun j => by cases isOdd j <;> simp <;> grind)
    rw [heq, hsum]
  have hdecomp : finSum (fun i => (if isOdd i then (-1 : K) else 1) * balance1D w isOdd alpha i) =
      finSum (fun i => (if isOdd i then 0 else w i) * (tEven / sEven)) -
      finSum (fun i => (if isOdd i then w i else 0) * (tOdd / sOdd)) := by
    rw [← finSum_sub]
    refine finSum_congr (fun i => ?_)
    unfold balance1D
    cases isOdd i <;> simp <;> grind
  rw [hdecomp, finSum_smul_right, finSum_smul_right]
  have h2 : (2 : K) ≠ 0 := two_ne_zero
  grind

/-- Exact Strang-Fix 1D Nyquist zero at `alpha = 1`: `L_hat_G(pi) == 0` identically. -/
theorem balance_1d_nyquist_zero {k : Nat} (w : Vec K k) (isOdd : Fin k → Bool)
    (hsum : finSum w = 1)
    (hOddNe : finSum (fun i => if isOdd i then w i else 0) ≠ 0)
    (hEvenNe : finSum (fun i => if isOdd i then 0 else w i) ≠ 0) :
    finSum (fun i => (if isOdd i then (-1 : K) else 1) * balance1D w isOdd 1 i) = 0 := by
  rw [balance_1d_nyquist_response w isOdd 1 hsum hOddNe hEvenNe]
  grind

omit [LE K] [LT K] [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K] in
/-- Zero Nyquist passband collapse: if `L_G v = 0` (guaranteed at Nyquist by `balance_1d_nyquist_zero`),
    then for ANY diagonal observation scaling `M_obs` and ANY stiffness `gamma`,
    `A v = M_obs L_G v = 0`, so the Dual Woodbury projector acts as exact identity `Pi v = v` (`gain = 1.0`). -/
theorem nyquist_zero_implies_exact_unit_passband {n m : Nat}
    (Mobs : Mat K m m) (LG : Mat K m n) (Sinv : Mat K m m)
    {v : Vec K n} (hNyq : matVec LG v = vZero) :
    matVec (woodburyMat matId (matMul Mobs LG) Sinv) v = v := by
  refine dual_woodbury_id_on_nullspace (matMul Mobs LG) Sinv ?_
  rw [matVec_matMul, hNyq, matVec_zero]

end StrangFix1D

section StrangFix2D

variable {K : Type} [Field K] [LE K] [LT K]
  [Std.IsLinearOrder K] [Std.LawfulOrderLT K] [OrderedRing K]

/-- 2D 4-coset parity-balanced EWA weight formula matching `glint/projector.py:299-313`. -/
def balance2D {k : Nat} (w : Vec K k) (oddX oddY : Fin k → Bool) (alpha : K) : Vec K k :=
  let s00 := finSum (fun i => if !oddX i && !oddY i then w i else 0)
  let s01 := finSum (fun i => if oddX i && !oddY i then w i else 0)
  let s10 := finSum (fun i => if !oddX i && oddY i then w i else 0)
  let s11 := finSum (fun i => if oddX i && oddY i then w i else 0)
  let q : K := (1 : K) / 4
  fun i =>
    match oddX i, oddY i with
    | false, false => w i * (((1 - alpha) * s00 + alpha * q) / s00)
    | true,  false => w i * (((1 - alpha) * s01 + alpha * q) / s01)
    | false, true  => w i * (((1 - alpha) * s10 + alpha * q) / s10)
    | true,  true  => w i * (((1 - alpha) * s11 + alpha * q) / s11)

/-- 2D 4-coset parity balancing preserves non-negativity `w_2d i >= 0` for all `alpha ∈ [0, 1]`. -/
theorem balance_2d_nonneg {k : Nat} (w : Vec K k) (oddX oddY : Fin k → Bool) (alpha : K)
    (hw : ∀ i, (0 : K) ≤ w i)
    (h00 : (0 : K) < finSum (fun i => if !oddX i && !oddY i then w i else 0))
    (h01 : (0 : K) < finSum (fun i => if oddX i && !oddY i then w i else 0))
    (h10 : (0 : K) < finSum (fun i => if !oddX i && oddY i then w i else 0))
    (h11 : (0 : K) < finSum (fun i => if oddX i && oddY i then w i else 0))
    (ha0 : (0 : K) ≤ alpha) (ha1 : alpha ≤ 1) (i : Fin k) :
    (0 : K) ≤ balance2D w oddX oddY alpha i := by
  have h4pos : (0 : K) < (4 : K) := by have := two_pos (K := K); grind
  have hq : (0 : K) < (1 : K) / 4 := pos_inv_of_pos h4pos
  have h1ma : (0 : K) ≤ 1 - alpha := by grind
  unfold balance2D
  cases hx : oddX i <;> cases hy : oddY i
  · have hnum : (0 : K) ≤ (1 - alpha) * finSum (fun j => if !oddX j && !oddY j then w j else 0) + alpha * ((1 : K) / 4) := by
      have a := OrderedRing.mul_nonneg h1ma (by grind : (0 : K) ≤ finSum (fun j => if !oddX j && !oddY j then w j else 0))
      have b := OrderedRing.mul_nonneg ha0 (by grind : (0 : K) ≤ (1 : K) / 4)
      grind
    exact OrderedRing.mul_nonneg (hw i) (div_nonneg_of_nonneg_of_pos hnum h00)
  · have hnum : (0 : K) ≤ (1 - alpha) * finSum (fun j => if !oddX j && oddY j then w j else 0) + alpha * ((1 : K) / 4) := by
      have a := OrderedRing.mul_nonneg h1ma (by grind : (0 : K) ≤ finSum (fun j => if !oddX j && oddY j then w j else 0))
      have b := OrderedRing.mul_nonneg ha0 (by grind : (0 : K) ≤ (1 : K) / 4)
      grind
    exact OrderedRing.mul_nonneg (hw i) (div_nonneg_of_nonneg_of_pos hnum h10)
  · have hnum : (0 : K) ≤ (1 - alpha) * finSum (fun j => if oddX j && !oddY j then w j else 0) + alpha * ((1 : K) / 4) := by
      have a := OrderedRing.mul_nonneg h1ma (by grind : (0 : K) ≤ finSum (fun j => if oddX j && !oddY j then w j else 0))
      have b := OrderedRing.mul_nonneg ha0 (by grind : (0 : K) ≤ (1 : K) / 4)
      grind
    exact OrderedRing.mul_nonneg (hw i) (div_nonneg_of_nonneg_of_pos hnum h01)
  · have hnum : (0 : K) ≤ (1 - alpha) * finSum (fun j => if oddX j && oddY j then w j else 0) + alpha * ((1 : K) / 4) := by
      have a := OrderedRing.mul_nonneg h1ma (by grind : (0 : K) ≤ finSum (fun j => if oddX j && oddY j then w j else 0))
      have b := OrderedRing.mul_nonneg ha0 (by grind : (0 : K) ≤ (1 : K) / 4)
      grind
    exact OrderedRing.mul_nonneg (hw i) (div_nonneg_of_nonneg_of_pos hnum h11)

/-- 2D 4-coset parity balancing preserves exact unit sum `∑ w_2d = 1` for ALL `alpha`. -/
theorem balance_2d_unit_sum {k : Nat} (w : Vec K k) (oddX oddY : Fin k → Bool) (alpha : K)
    (hsum : finSum w = 1)
    (h00 : finSum (fun i => if !oddX i && !oddY i then w i else 0) ≠ 0)
    (h01 : finSum (fun i => if oddX i && !oddY i then w i else 0) ≠ 0)
    (h10 : finSum (fun i => if !oddX i && oddY i then w i else 0) ≠ 0)
    (h11 : finSum (fun i => if oddX i && oddY i then w i else 0) ≠ 0) :
    finSum (balance2D w oddX oddY alpha) = 1 := by
  let s00 := finSum (fun i => if !oddX i && !oddY i then w i else 0)
  let s01 := finSum (fun i => if oddX i && !oddY i then w i else 0)
  let s10 := finSum (fun i => if !oddX i && oddY i then w i else 0)
  let s11 := finSum (fun i => if oddX i && oddY i then w i else 0)
  let q : K := (1 : K) / 4
  have hcoset : s00 + s01 + s10 + s11 = 1 := by
    rw [← finSum_add, ← finSum_add, ← finSum_add]
    have heq : finSum (fun i =>
        ((if !oddX i && !oddY i then w i else 0) + (if oddX i && !oddY i then w i else 0)) +
        (if !oddX i && oddY i then w i else 0) + (if oddX i && oddY i then w i else 0)) =
        finSum w :=
      finSum_congr (fun i => by cases oddX i <;> cases oddY i <;> simp <;> grind)
    rw [heq, hsum]
  have hsplit : finSum (balance2D w oddX oddY alpha) =
      finSum (fun i => (if !oddX i && !oddY i then w i else 0) * (((1 - alpha) * s00 + alpha * q) / s00)) +
      finSum (fun i => (if oddX i && !oddY i then w i else 0) * (((1 - alpha) * s01 + alpha * q) / s01)) +
      finSum (fun i => (if !oddX i && oddY i then w i else 0) * (((1 - alpha) * s10 + alpha * q) / s10)) +
      finSum (fun i => (if oddX i && oddY i then w i else 0) * (((1 - alpha) * s11 + alpha * q) / s11)) := by
    rw [← finSum_add, ← finSum_add, ← finSum_add]
    refine finSum_congr (fun i => ?_)
    unfold balance2D
    cases oddX i <;> cases oddY i <;> simp <;> grind
  rw [hsplit, finSum_smul_right, finSum_smul_right, finSum_smul_right, finSum_smul_right]
  have h4ne : (4 : K) ≠ 0 := by have := two_pos (K := K); grind
  grind

/-- Exact simultaneous zeros at ALL THREE 2D Nyquist frequencies `(pi, 0)`, `(0, pi)`, `(pi, pi)`
    at `alpha = 1` for 4-coset parity-balanced EWA. -/
theorem balance_2d_nyquist_zeros {k : Nat} (w : Vec K k) (oddX oddY : Fin k → Bool)
    (h00 : finSum (fun i => if !oddX i && !oddY i then w i else 0) ≠ 0)
    (h01 : finSum (fun i => if oddX i && !oddY i then w i else 0) ≠ 0)
    (h10 : finSum (fun i => if !oddX i && oddY i then w i else 0) ≠ 0)
    (h11 : finSum (fun i => if oddX i && oddY i then w i else 0) ≠ 0) :
    (finSum (fun i => (if oddX i then (-1 : K) else 1) * balance2D w oddX oddY 1 i) = 0) ∧
    (finSum (fun i => (if oddY i then (-1 : K) else 1) * balance2D w oddX oddY 1 i) = 0) ∧
    (finSum (fun i => (if oddX i != oddY i then (-1 : K) else 1) * balance2D w oddX oddY 1 i) = 0) := by
  let s00 := finSum (fun i => if !oddX i && !oddY i then w i else 0)
  let s01 := finSum (fun i => if oddX i && !oddY i then w i else 0)
  let s10 := finSum (fun i => if !oddX i && oddY i then w i else 0)
  let s11 := finSum (fun i => if oddX i && oddY i then w i else 0)
  let q : K := (1 : K) / 4
  have hcosets : ∀ (c00 c01 c10 c11 : K),
      finSum (fun i =>
        (match oddX i, oddY i with
         | false, false => c00
         | true,  false => c01
         | false, true  => c10
         | true,  true  => c11) * balance2D w oddX oddY 1 i) =
      (c00 + c01 + c10 + c11) * q := by
    intro c00 c01 c10 c11
    have hsplit : finSum (fun i =>
        (match oddX i, oddY i with
         | false, false => c00
         | true,  false => c01
         | false, true  => c10
         | true,  true  => c11) * balance2D w oddX oddY 1 i) =
        finSum (fun i => (if !oddX i && !oddY i then w i else 0) * (c00 * (((1 - (1 : K)) * s00 + 1 * q) / s00))) +
        finSum (fun i => (if oddX i && !oddY i then w i else 0) * (c01 * (((1 - (1 : K)) * s01 + 1 * q) / s01))) +
        finSum (fun i => (if !oddX i && oddY i then w i else 0) * (c10 * (((1 - (1 : K)) * s10 + 1 * q) / s10))) +
        finSum (fun i => (if oddX i && oddY i then w i else 0) * (c11 * (((1 - (1 : K)) * s11 + 1 * q) / s11))) := by
      rw [← finSum_add, ← finSum_add, ← finSum_add]
      refine finSum_congr (fun i => ?_)
      unfold balance2D
      cases oddX i <;> cases oddY i <;> simp <;> grind
    rw [hsplit, finSum_smul_right, finSum_smul_right, finSum_smul_right, finSum_smul_right]
    grind
  refine ⟨?_, ?_, ?_⟩
  · have h := hcosets 1 (-1) 1 (-1)
    have hcongr : finSum (fun i => (if oddX i then (-1 : K) else 1) * balance2D w oddX oddY 1 i) =
        finSum (fun i => (match oddX i, oddY i with
          | false, false => (1 : K) | true, false => -1 | false, true => 1 | true, true => -1) *
          balance2D w oddX oddY 1 i) :=
      finSum_congr (fun i => by cases oddX i <;> cases oddY i <;> simp)
    rw [hcongr, h]; grind
  · have h := hcosets 1 1 (-1) (-1)
    have hcongr : finSum (fun i => (if oddY i then (-1 : K) else 1) * balance2D w oddX oddY 1 i) =
        finSum (fun i => (match oddX i, oddY i with
          | false, false => (1 : K) | true, false => 1 | false, true => -1 | true, true => -1) *
          balance2D w oddX oddY 1 i) :=
      finSum_congr (fun i => by cases oddX i <;> cases oddY i <;> simp)
    rw [hcongr, h]; grind
  · have h := hcosets 1 (-1) (-1) 1
    have hcongr : finSum (fun i => (if oddX i != oddY i then (-1 : K) else 1) * balance2D w oddX oddY 1 i) =
        finSum (fun i => (match oddX i, oddY i with
          | false, false => (1 : K) | true, false => -1 | false, true => -1 | true, true => 1) *
          balance2D w oddX oddY 1 i) :=
      finSum_congr (fun i => by cases oddX i <;> cases oddY i <;> simp)
    rw [hcongr, h]; grind

end StrangFix2D

section EwaAdjointAndHaar

variable {K : Type} [Field K]

/-- Forward gather EWA operator `(L_G x)[p] = ∑_k w k p * x (idx k p)` (`glint/projector.py:apply_ewa`). -/
def ewaGather {hw k : Nat} (w : Fin k → Vec K hw) (idx : Fin k → Fin hw → Fin hw)
    (x : Vec K hw) : Vec K hw :=
  fun p => finSum (fun t => w t p * x (idx t p))

/-- Adjoint scatter-add EWA operator `(L_G^T y)[q] = ∑_k ∑_{p : idx k p = q} w k p * y p`
    (`glint/projector.py:apply_ewa_adjoint`). -/
def ewaScatterAdjoint {hw k : Nat} (w : Fin k → Vec K hw) (idx : Fin k → Fin hw → Fin hw)
    (y : Vec K hw) : Vec K hw :=
  fun q => finSum (fun t => finSum (fun p => if idx t p = q then w t p * y p else 0))

/-- Exact EWA gather / scatter-add adjoint identity `<y, L_G x> = <L_G^T y, x>` for ALL image
    dimensions `hw`, ALL kernel tap counts `k`, ALL gather maps `idx`, and ALL weights `w`. -/
theorem ewa_gather_scatter_adjoint {hw k : Nat} (w : Fin k → Vec K hw)
    (idx : Fin k → Fin hw → Fin hw) (x y : Vec K hw) :
    dot y (ewaGather w idx x) = dot (ewaScatterAdjoint w idx y) x := by
  unfold dot ewaGather ewaScatterAdjoint
  calc
    finSum (fun p => y p * finSum (fun t => w t p * x (idx t p)))
      = finSum (fun p => finSum (fun t => y p * (w t p * x (idx t p)))) :=
        finSum_congr (fun p => (finSum_smul_left (y p) _).symm)
    _ = finSum (fun t => finSum (fun p => y p * (w t p * x (idx t p)))) := finSum_comm _
    _ = finSum (fun t => finSum (fun p =>
          finSum (fun q => if idx t p = q then (w t p * y p) * x q else 0))) := by
        refine finSum_congr (fun t => finSum_congr (fun p => ?_))
        rw [finSum_ite_eq (idx t p) (fun q => (w t p * y p) * x q)]
        grind
    _ = finSum (fun t => finSum (fun q =>
          finSum (fun p => if idx t p = q then (w t p * y p) * x q else 0))) :=
        finSum_congr (fun t => finSum_comm _)
    _ = finSum (fun q => finSum (fun t =>
          finSum (fun p => if idx t p = q then (w t p * y p) * x q else 0))) := finSum_comm _
    _ = finSum (fun q => finSum (fun t =>
          finSum (fun p => if idx t p = q then w t p * y p else 0)) * x q) := by
        refine finSum_congr (fun q => ?_)
        rw [← finSum_smul_right]
        refine finSum_congr (fun t => ?_)
        rw [← finSum_smul_right]
        refine finSum_congr (fun p => ?_)
        split <;> grind

/-- Exact orthonormal 2D Haar wavelet Parseval identity (`glint/flow.py:_haar_high_bands`):
    `LL^2 + LH^2 + HL^2 + HH^2 = tl^2 + tr^2 + bl^2 + br^2`. -/
theorem haar_2d_orthonormal_parseval (tl tr bl br : K) (h2 : (2 : K) ≠ 0) :
    let h := (1 : K) / 2
    let ll := h * ((tl + tr) + (bl + br))
    let lh := h * ((tl + tr) - (bl + br))
    let hl := h * ((tl + bl) - (tr + br))
    let hh := h * ((tl + br) - (tr + bl))
    ll * ll + lh * lh + hl * hl + hh * hh = tl * tl + tr * tr + bl * bl + br * br := by
  dsimp only
  grind

end EwaAdjointAndHaar

end GlintProofs
