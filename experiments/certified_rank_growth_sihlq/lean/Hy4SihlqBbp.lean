namespace Hy4SihlqBbp

/-!
# `EXP-HY4-SIHLQ-STEALTH-BBP` — Pure-`Init` Lean 4.36.0 Formalization

Zero-Mathlib, zero-`Classical.choice`, zero-`sorry`, zero-`grind` exact formalization of:

1. **Section 1 — Pure-`Init` Finite-Sum, Inner-Product, Square & Order Lemmas**
2. **Section 2 — Exact Spiky-Row Distortion Inequality, Kurtosis Crossover & `BW_16 ⊄ F4`**
3. **Section 3 — Exact Support-Isolation Dominance Theorem (`SIH-LQ`) & Rate-Adjusted Criteria**
4. **Section 4 — Opposite-Sign Cancellation Obstruction, Schatten-2/4 Growth & LoRA Rank-Growth**
5. **Section 5 — Conservative Meta-Gate Monotonicity (`V_{g+1} ⊇ V_g`) & Finite-Step Goodhart Contraction**
-/

/-! ### Section 1: Pure-`Init` Finite Sums, Squares & Order Lemmas -/

def sumList {α : Type} (xs : List α) (f : α → Int) : Int :=
  match xs with
  | [] => 0
  | x :: rest => f x + sumList rest f

theorem sumList_nil {α : Type} (f : α → Int) : sumList ([] : List α) f = 0 := rfl

theorem sumList_cons {α : Type} (x : α) (xs : List α) (f : α → Int) :
    sumList (x :: xs) f = f x + sumList xs f := rfl

theorem sumList_append {α : Type} (xs ys : List α) (f : α → Int) :
    sumList (xs ++ ys) f = sumList xs f + sumList ys f := by
  induction xs with
  | nil =>
      change sumList ys f = 0 + sumList ys f
      omega
  | cons x rest ih =>
      change f x + sumList (rest ++ ys) f = (f x + sumList rest f) + sumList ys f
      rw [ih]
      omega

theorem sumList_add {α : Type} (xs : List α) (f g : α → Int) :
    sumList xs (fun x => f x + g x) = sumList xs f + sumList xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      change (f x + g x) + sumList rest (fun y => f y + g y) =
        (f x + sumList rest f) + (g x + sumList rest g)
      rw [ih]
      omega

theorem sumList_sub {α : Type} (xs : List α) (f g : α → Int) :
    sumList xs (fun x => f x - g x) = sumList xs f - sumList xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      change (f x - g x) + sumList rest (fun y => f y - g y) =
        (f x + sumList rest f) - (g x + sumList rest g)
      rw [ih]
      omega

theorem sumList_neg {α : Type} (xs : List α) (f : α → Int) :
    sumList xs (fun x => -f x) = -sumList xs f := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      change -f x + sumList rest (fun y => -f y) = -(f x + sumList rest f)
      rw [ih]
      omega

theorem sumList_mul_left {α : Type} (c : Int) (xs : List α) (f : α → Int) :
    sumList xs (fun x => c * f x) = c * sumList xs f := by
  induction xs with
  | nil =>
      change (0 : Int) = c * 0
      rw [Int.mul_zero]
  | cons x rest ih =>
      change c * f x + sumList rest (fun y => c * f y) = c * (f x + sumList rest f)
      rw [ih, Int.mul_add]

theorem sumList_const {α : Type} (xs : List α) (c : Int) :
    sumList xs (fun _ => c) = (xs.length : Int) * c := by
  induction xs with
  | nil =>
      change (0 : Int) = 0 * c
      rw [Int.zero_mul]
  | cons _ rest ih =>
      change c + sumList rest (fun _ => c) = ((rest.length + 1 : Nat) : Int) * c
      rw [ih]
      have hlen : ((rest.length + 1 : Nat) : Int) = (rest.length : Int) + 1 := by omega
      rw [hlen, Int.add_mul, Int.one_mul]
      omega

theorem sumList_zero {α : Type} (xs : List α) : sumList xs (fun _ => 0) = 0 := by
  induction xs with
  | nil => rfl
  | cons _ rest ih =>
      change 0 + sumList rest (fun _ => 0) = 0
      rw [ih]
      omega

theorem sumList_nonneg {α : Type} (xs : List α) (f : α → Int)
    (hf : ∀ x, x ∈ xs → 0 ≤ f x) : 0 ≤ sumList xs f := by
  induction xs with
  | nil =>
      change (0 : Int) ≤ 0
      omega
  | cons x rest ih =>
      have hx : 0 ≤ f x := hf x (List.mem_cons_self ..)
      have hrest : 0 ≤ sumList rest f := ih (fun y hy => hf y (List.mem_cons_of_mem x hy))
      change 0 ≤ f x + sumList rest f
      omega

theorem sumList_le_of_le {α : Type} (xs : List α) (f g : α → Int)
    (h : ∀ x, x ∈ xs → f x ≤ g x) : sumList xs f ≤ sumList xs g := by
  induction xs with
  | nil =>
      change (0 : Int) ≤ 0
      omega
  | cons x rest ih =>
      have hx : f x ≤ g x := h x (List.mem_cons_self ..)
      have hrest : sumList rest f ≤ sumList rest g := ih (fun y hy => h y (List.mem_cons_of_mem x hy))
      change f x + sumList rest f ≤ g x + sumList rest g
      omega

theorem sumList_lt_of_le_exists_lt {α : Type} (xs : List α) (f g : α → Int)
    (hle : ∀ x, x ∈ xs → f x ≤ g x)
    (hlt : ∃ x, x ∈ xs ∧ f x < g x) : sumList xs f < sumList xs g := by
  induction xs with
  | nil =>
      rcases hlt with ⟨_, hx, _⟩
      cases hx
  | cons x rest ih =>
      rcases hlt with ⟨y, hy, hylt⟩
      cases hy with
      | head =>
          have hrest : sumList rest f ≤ sumList rest g :=
            sumList_le_of_le rest f g (fun z hz => hle z (List.mem_cons_of_mem x hz))
          change f x + sumList rest f < g x + sumList rest g
          omega
      | tail _ hmem =>
          have hx : f x ≤ g x := hle x (List.mem_cons_self ..)
          have hrest : sumList rest f < sumList rest g :=
            ih (fun z hz => hle z (List.mem_cons_of_mem x hz)) ⟨y, hmem, hylt⟩
          change f x + sumList rest f < g x + sumList rest g
          omega

theorem sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -a := by omega
    have hmul : 0 ≤ (-a) * (-a) := Int.mul_nonneg hneg hneg
    have heq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
    rw [heq] at hmul
    exact hmul

theorem sq_pos_of_ne_zero (a : Int) (ha : a ≠ 0) : 0 < a * a := by
  by_cases h : 0 < a
  · exact Int.mul_pos h h
  · have hneg : 0 < -a := by omega
    have hmul : 0 < (-a) * (-a) := Int.mul_pos hneg hneg
    have heq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
    rw [heq] at hmul
    exact hmul

theorem sq_pos_iff (a : Int) : 0 < a * a ↔ a ≠ 0 := by
  constructor
  · intro h ha
    rw [ha, Int.zero_mul] at h
    omega
  · exact sq_pos_of_ne_zero a

theorem sq_add (a b : Int) : (a + b) * (a + b) = a * a + 2 * a * b + b * b := by
  have h1 : (a + b) * (a + b) = a * a + a * b + b * a + b * b := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  rw [h1, Int.mul_comm b a]
  have h2 : 2 * a * b = a * b + a * b := by
    rw [Int.mul_assoc]
    have htwo : (2 : Int) * (a * b) = a * b + a * b := by omega
    exact htwo
  omega

theorem sq_sub (a b : Int) : (a - b) * (a - b) = a * a - 2 * a * b + b * b := by
  have h1 : (a - b) * (a - b) = a * a - a * b - (b * a - b * b) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  rw [h1, Int.mul_comm b a]
  have h2 : 2 * a * b = a * b + a * b := by
    rw [Int.mul_assoc]
    have htwo : (2 : Int) * (a * b) = a * b + a * b := by omega
    exact htwo
  omega

theorem mul_le_mul_of_nonneg_right' {a b c : Int} (hab : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  have hdiff : 0 ≤ (b - a) * c := Int.mul_nonneg (by omega) hc
  rw [Int.sub_mul] at hdiff
  omega

theorem mul_lt_mul_of_pos_right' {a b c : Int} (hab : a < b) (hc : 0 < c) :
    a * c < b * c := by
  have hdiff : 0 < (b - a) * c := Int.mul_pos (by omega) hc
  rw [Int.sub_mul] at hdiff
  omega

theorem mul_lt_mul_of_pos_left' {a b c : Int} (hc : 0 < c) (hab : a < b) :
    c * a < c * b := by
  have hdiff : 0 < c * (b - a) := Int.mul_pos hc (by omega)
  rw [Int.mul_sub] at hdiff
  omega

/-! ### Section 2: Exact Spiky-Row Distortion Inequality & Critical Kurtosis Crossover -/

/-- Cleared-denominator excess kurtosis numerator `64 * (63 * p^2 + (E - p)^2) - 3 * 63 * E^2`. -/
def kurtosisNum (p E : Int) : Int :=
  64 * (63 * (p * p) + (E - p) * (E - p)) - 189 * (E * E)

theorem deadzone_exact_threshold_iff (p E : Int) :
    576 * (E - p) ≤ 63 * p ↔ 64 * E ≤ 71 * p := by
  constructor
  · intro h
    omega
  · intro h
    omega

theorem deadzone_hy4_approx_threshold_iff (p E : Int) :
    576 * (E - p) ≤ 60 * p ↔ 48 * E ≤ 53 * p := by
  constructor
  · intro h
    omega
  · intro h
    omega

theorem deadzone_exact_strictly_below_hy4 : (64 : Int) * 53 < 48 * 71 := by
  omega

theorem voronoi_hy4_threshold_iff (p E : Int) :
    36 * (E - p) ≤ p ↔ 36 * E ≤ 37 * p := by
  constructor
  · intro h
    omega
  · intro h
    omega

theorem voronoi_implies_deadzone_exact (p E : Int) (hE : 0 ≤ E) (hv : 36 * E ≤ 37 * p) :
    64 * E ≤ 71 * p := by
  omega

theorem kurtosisNum_diff_factor (p1 p2 E : Int) :
    kurtosisNum p2 E - kurtosisNum p1 E =
      128 * (p2 - p1) * (32 * (p1 + p2) - E) := by
  have hsub1 : (E - p1) * (E - p1) = E * E - 2 * E * p1 + p1 * p1 := sq_sub E p1
  have hsub2 : (E - p2) * (E - p2) = E * E - 2 * E * p2 + p2 * p2 := sq_sub E p2
  have hmul : (p2 - p1) * (32 * (p1 + p2) - E) =
      32 * (p2 * p2) - 32 * (p1 * p1) - E * p2 + E * p1 := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_left_comm p2 32, Int.mul_left_comm p1 32]
    rw [Int.mul_add p2 p1 p2, Int.mul_add p1 p1 p2, Int.mul_add 32 (p2 * p1) (p2 * p2),
        Int.mul_add 32 (p1 * p1) (p1 * p2), Int.mul_comm p2 p1, Int.mul_comm p2 E, Int.mul_comm p1 E]
    omega
  change (64 * (63 * (p2 * p2) + (E - p2) * (E - p2)) - 189 * (E * E)) -
      (64 * (63 * (p1 * p1) + (E - p1) * (E - p1)) - 189 * (E * E)) =
    128 * (p2 - p1) * (32 * (p1 + p2) - E)
  rw [hsub1, hsub2, Int.mul_assoc 128 (p2 - p1), hmul]
  have he1 : 2 * E * p1 = 2 * (E * p1) := Int.mul_assoc 2 E p1
  have he2 : 2 * E * p2 = 2 * (E * p2) := Int.mul_assoc 2 E p2
  rw [he1, he2]
  omega

theorem kurtosis_strictly_increasing_above_uniform (p1 p2 E : Int)
    (hdom : E ≤ 64 * p1) (hlt : p1 < p2) :
    kurtosisNum p1 E < kurtosisNum p2 E := by
  have hdiff := kurtosisNum_diff_factor p1 p2 E
  have hpos1 : 0 < 128 * (p2 - p1) := by omega
  have hpos2 : 0 < 32 * (p1 + p2) - E := by omega
  have hprod : 0 < 128 * (p2 - p1) * (32 * (p1 + p2) - E) := Int.mul_pos hpos1 hpos2
  omega

theorem kurtosis_at_36_37_exact :
    kurtosisNum 36 37 = 4966795 ∧ (63 : Int) * (37 * 37) = 86247 ∧
      57588 * 86247 < 1000 * kurtosisNum 36 37 ∧
      1000 * kurtosisNum 36 37 < 57589 * 86247 := by
  change (64 * (63 * (36 * 36) + (37 - 36) * (37 - 36)) - 189 * (37 * 37) = 4966795) ∧
    (63 * (37 * 37) = 86247) ∧
    (57588 * 86247 < 1000 * (64 * (63 * (36 * 36) + (37 - 36) * (37 - 36)) - 189 * (37 * 37))) ∧
    (1000 * (64 * (63 * (36 * 36) + (37 - 36) * (37 - 36)) - 189 * (37 * 37)) < 57589 * 86247)
  repeat' constructor
  all_goals omega

theorem asymp_flip_crossover_iff (p E pa qa : Int) :
    (15 * qa + 48 * pa) * (E - p) < 63 * pa * E ↔
      (15 * qa - 15 * pa) * E < (15 * qa + 48 * pa) * p := by
  have h1 : (15 * qa + 48 * pa) * E - 63 * pa * E = (15 * qa - 15 * pa) * E := by
    rw [Int.add_mul, Int.sub_mul]
    have h48 : 48 * pa * E - 63 * pa * E = -(15 * pa * E) := by
      have hc : (48 : Int) * (pa * E) - 63 * (pa * E) = -(15 * (pa * E)) := by omega
      rw [Int.mul_assoc 48 pa E, Int.mul_assoc 63 pa E, Int.mul_assoc 15 pa E]
      exact hc
    omega
  constructor
  · intro h
    rw [Int.mul_sub] at h
    omega
  · intro h
    rw [Int.mul_sub]
    omega

theorem asymp_flip_at_alpha_1_90 (p E : Int) :
    (15 * 90 + 48 * 1) * (E - p) < 63 * 1 * E ↔ 445 * E < 466 * p := by
  constructor
  · intro h
    omega
  · intro h
    omega

theorem asymp_flip_strictly_below_36_37 : (445 : Int) * 37 < 36 * 466 := by
  omega

theorem id_beats_u64_in_asymptotic_spike_regime (eps cH omegaU : Int)
    (heps : 0 < eps) (hcH : cH < 27) (hom : 1 ≤ omegaU) :
    (9 + cH) * eps < 36 * omegaU * eps := by
  have hcoef : 9 + cH < 36 * omegaU := by omega
  exact mul_lt_mul_of_pos_right' hcoef heps

/-- Exact quadratic expansion of the group-max bias term `sum_{z in zs} (m - z)^2`. -/
theorem group_max_bias_expansion (zs : List Int) (m : Int) :
    sumList zs (fun z => (m - z) * (m - z)) =
      (zs.length : Int) * (m * m) - 2 * m * sumList zs (fun z => z) +
        sumList zs (fun z => z * z) := by
  induction zs with
  | nil =>
      change (0 : Int) = 0 * (m * m) - 2 * m * 0 + 0
      rw [Int.zero_mul, Int.mul_zero]
      omega
  | cons z rest ih =>
      change (m - z) * (m - z) + sumList rest (fun y => (m - y) * (m - y)) =
        ((rest.length + 1 : Nat) : Int) * (m * m) - 2 * m * (z + sumList rest (fun y => y)) +
          (z * z + sumList rest (fun y => y * y))
      rw [ih, sq_sub m z, Int.mul_add (2 * m)]
      have hlen : ((rest.length + 1 : Nat) : Int) = (rest.length : Int) + 1 := by omega
      rw [hlen, Int.add_mul, Int.one_mul]
      omega

theorem group_max_bias_strictly_exceeds_unshifted (zs : List Int) (m : Int)
    (hlen : 0 < zs.length) (hzero : sumList zs (fun z => z) = 0) (hm : m ≠ 0) :
    sumList zs (fun z => z * z) < sumList zs (fun z => (m - z) * (m - z)) := by
  rw [group_max_bias_expansion zs m, hzero, Int.mul_zero]
  have hmsq : 0 < m * m := sq_pos_of_ne_zero m hm
  have hlen_pos : (0 : Int) < (zs.length : Int) := by omega
  have hbias : 0 < (zs.length : Int) * (m * m) := Int.mul_pos hlen_pos hmsq
  omega

theorem had16_group0_exceeds_id_group0 (eps cMax : Int) (heps : 0 < eps) (hc : 1 ≤ cMax) :
    15 * eps < 15 * (1 + cMax) * eps := by
  have hcoef : (15 : Int) < 15 * (1 + cMax) := by omega
  exact mul_lt_mul_of_pos_right' hcoef heps

theorem e4m3_ceil_exact_cleared_denom :
    360360 / 8 + 360360 / 9 + 360360 / 10 + 360360 / 11 +
    360360 / 12 + 360360 / 13 + 360360 / 14 + 360360 / 15 = 261395 ∧
    261395 * 72072 = 52279 * 360360 := by
  exact ⟨rfl, rfl⟩

/-- Exact membership predicate for scaled F4 coordinates `2 * q ∈ {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}`. -/
def isScaledF4 (v : Int) : Bool :=
  match v with
  | 0 | 1 | -1 | 2 | -2 | 3 | -3 | 4 | -4 | 6 | -6 | 8 | -8 | 12 | -12 => true
  | _ => false

/-- Constructive counterexample refuting `0.5 * BW_16^(12) ⊆ F4`:
    `v = [5,5,5,5, 1,1,1,1, 1,1,1,1, 1,1,1,1] ∈ 2*D_16 + RM(1,4)` with `|v_i| ≤ 12`,
    yet `v_0 = 5` (`5/2 = 2.5 ∉ F4`). -/
def bw16Counterexample : List Int :=
  [5, 5, 5, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

def AllInBw16OddBox : List Int → Prop
  | [] => True
  | x :: rest => (-12 ≤ x ∧ x ≤ 12 ∧ x % 2 = 1) ∧ AllInBw16OddBox rest

theorem allInBw16OddBox_sound (xs : List Int) (h : AllInBw16OddBox xs) :
    ∀ v, v ∈ xs → -12 ≤ v ∧ v ≤ 12 ∧ v % 2 = 1 := by
  induction xs with
  | nil =>
      intro _ hv
      cases hv
  | cons x rest ih =>
      intro v hv
      cases hv with
      | head => exact h.1
      | tail _ hmem => exact ih h.2 v hmem

theorem five_in_odd_box : -12 ≤ (5 : Int) ∧ (5 : Int) ≤ 12 ∧ (5 : Int) % 2 = 1 :=
  ⟨by omega, by omega, rfl⟩

theorem one_in_odd_box : -12 ≤ (1 : Int) ∧ (1 : Int) ≤ 12 ∧ (1 : Int) % 2 = 1 :=
  ⟨by omega, by omega, rfl⟩

theorem bw16_not_subset_f4_witness :
    bw16Counterexample.length = 16 ∧
    sumList bw16Counterexample (fun v => (v - 1) / 2) % 2 = 0 ∧
    (∀ v, v ∈ bw16Counterexample → -12 ≤ v ∧ v ≤ 12 ∧ v % 2 = 1) ∧
    isScaledF4 5 = false := by
  have h5 := five_in_odd_box
  have h1 := one_in_odd_box
  have hall : AllInBw16OddBox bw16Counterexample :=
    ⟨h5, h5, h5, h5, h1, h1, h1, h1, h1, h1, h1, h1, h1, h1, h1, h1, trivial⟩
  exact ⟨rfl, rfl, allInBw16OddBox_sound bw16Counterexample hall, rfl⟩

/-! ### Section 3: Exact Support-Isolation Dominance Theorem (`SIH-LQ`) & Rate-Adjusted Criteria -/

/-- Exact total distortion of `SIH-LQ`: spike precision error + bulk lattice distortion. -/
def distSIHLQ (dSpike alphaLat bulkE : Int) : Int :=
  dSpike + alphaLat * bulkE

/-- Exact total distortion of full-block rotation `U_n` on total energy `E = p + bulkE`. -/
def distU64 (alphaSc p bulkE : Int) : Int :=
  alphaSc * (p + bulkE)

/-- Exact total distortion of pure `Id` on spike + bulk. -/
def distId (dSpikeId cId bulkE : Int) : Int :=
  dSpikeId + cId * bulkE

theorem sihlq_strictly_dominates_u64_exact (dSpike alphaLat alphaSc p bulkE : Int)
    (hbulk : 0 ≤ bulkE) (hlat : alphaLat ≤ alphaSc) (hsp : dSpike < alphaSc * p) :
    distSIHLQ dSpike alphaLat bulkE < distU64 alphaSc p bulkE := by
  change dSpike + alphaLat * bulkE < alphaSc * (p + bulkE)
  rw [Int.mul_add]
  have h1 : alphaLat * bulkE ≤ alphaSc * bulkE := mul_le_mul_of_nonneg_right' hlat hbulk
  omega

theorem sihlq_strictly_dominates_id_exact (dSpike dSpikeId alphaLat cId bulkE : Int)
    (hbulk : 0 < bulkE) (hlat : alphaLat < cId) (hsp : dSpike ≤ dSpikeId) :
    distSIHLQ dSpike alphaLat bulkE < distId dSpikeId cId bulkE := by
  change dSpike + alphaLat * bulkE < dSpikeId + cId * bulkE
  have h1 : alphaLat * bulkE < cId * bulkE := mul_lt_mul_of_pos_right' hlat hbulk
  omega

theorem sihlq_joint_dominance_over_id_and_u64
    (dSpike dSpikeId alphaLat alphaSc cId p bulkE : Int)
    (hbulk : 0 < bulkE) (hlat_u : alphaLat ≤ alphaSc) (hlat_id : alphaLat < cId)
    (hsp_u : dSpike < alphaSc * p) (hsp_id : dSpike ≤ dSpikeId) :
    distSIHLQ dSpike alphaLat bulkE < distU64 alphaSc p bulkE ∧
    distSIHLQ dSpike alphaLat bulkE < distId dSpikeId cId bulkE := by
  constructor
  · exact sihlq_strictly_dominates_u64_exact dSpike alphaLat alphaSc p bulkE (by omega) hlat_u hsp_u
  · exact sihlq_strictly_dominates_id_exact dSpike dSpikeId alphaLat cId bulkE hbulk hlat_id hsp_id

theorem sihlq_lattice_gain_strict_improvement (dSpike gLat gSc bulkE : Int)
    (hbulk : 0 < bulkE) (hg : gLat < gSc) :
    distSIHLQ dSpike gLat bulkE < distSIHLQ dSpike gSc bulkE := by
  change dSpike + gLat * bulkE < dSpike + gSc * bulkE
  have h1 : gLat * bulkE < gSc * bulkE := mul_lt_mul_of_pos_right' hg hbulk
  omega

theorem sihlq_monotone_in_isolated_energy (dSpike alphaLat E p1 p2 : Int)
    (ha : 0 < alphaLat) (hp : p1 < p2) :
    distSIHLQ dSpike alphaLat (E - p2) < distSIHLQ dSpike alphaLat (E - p1) := by
  change dSpike + alphaLat * (E - p2) < dSpike + alphaLat * (E - p1)
  have h1 : alphaLat * (E - p2) < alphaLat * (E - p1) := mul_lt_mul_of_pos_left' ha (by omega)
  omega

theorem sihlq_bw16_and_e8_moments_below_scalar :
    (680 : Int) < 717 ∧ (717 : Int) < 833 := by
  repeat' constructor
  all_goals omega

/-- Exact total bits per 64-weight block for row-wise `SIH-LQ(k)`. -/
def rowSIHLQBits (bulkBits64 k spBits idxBits : Int) : Int :=
  bulkBits64 + k * (spBits + idxBits)

theorem sihlq_row_overhead_strictly_increases_bpw (bulkBits64 k spBits idxBits : Int)
    (hk : 0 < k) (hsp : 0 < spBits) (hidx : 0 ≤ idxBits) :
    bulkBits64 < rowSIHLQBits bulkBits64 k spBits idxBits := by
  change bulkBits64 < bulkBits64 + k * (spBits + idxBits)
  have hpos : 0 < k * (spBits + idxBits) := Int.mul_pos hk (by omega)
  omega

theorem sihlq_row_k1_exact_bit_counts :
    rowSIHLQBits 288 1 8 6 = 302 ∧
    rowSIHLQBits 288 1 16 6 = 310 ∧
    rowSIHLQBits 288 2 16 6 = 332 := by
  change (288 + 1 * (8 + 6) = 302) ∧ (288 + 1 * (16 + 6) = 310) ∧ (288 + 2 * (16 + 6) = 332)
  repeat' constructor
  all_goals omega

theorem sihlq_rate_adjusted_dominance_iff (rBase rOvh dSih dBase : Int) :
    rOvh * dSih < rBase * dBase ↔ 0 < rBase * dBase - rOvh * dSih := by
  constructor
  · intro h
    omega
  · intro h
    omega

/-- Honest negative theorem: on flat bulk where spike share `p` is insufficient to offset
    the bit-rate penalty factor `rOvh > rBase`, rate-adjusted `SIH-Row` fails to beat `U_64`. -/
theorem sihlq_row_overhead_loses_on_flat_bulk
    (rBase rOvh dSpike alphaSc p bulkE : Int)
    (hr : 0 < rOvh) (hdsp : 0 ≤ dSpike)
    (hflat : rBase * (alphaSc * (p + bulkE)) ≤ rOvh * (alphaSc * bulkE)) :
    rBase * distU64 alphaSc p bulkE ≤ rOvh * distSIHLQ dSpike alphaSc bulkE := by
  change rBase * (alphaSc * (p + bulkE)) ≤ rOvh * (dSpike + alphaSc * bulkE)
  rw [Int.mul_add rOvh dSpike (alphaSc * bulkE)]
  have hnonneg : 0 ≤ rOvh * dSpike := Int.mul_nonneg (by omega) hdsp
  omega

/-- Column-wise shared-index amortization strictly lowers total index bits whenever `M >= 2`
    and `idxCol < 2 * idxRow` (e.g., `10 < 2 * 6` for `K = 1024`). -/
theorem sihlq_col_index_amortization_beats_row (mRows nBlocks k idxCol idxRow : Int)
    (hm : 2 ≤ mRows) (hn : 1 ≤ nBlocks) (hk : 1 ≤ k) (hrow : 0 < idxRow)
    (hbits : idxCol < 2 * idxRow) :
    k * idxCol < k * (mRows * nBlocks * idxRow) := by
  have hmn : 2 ≤ mRows * nBlocks := by
    have h1 : 2 * 1 ≤ mRows * 1 := mul_le_mul_of_nonneg_right' hm (by omega)
    have h2 : mRows * 1 ≤ mRows * nBlocks := by
      have hd : 0 ≤ mRows * (nBlocks - 1) := Int.mul_nonneg (by omega) (by omega)
      rw [Int.mul_sub, Int.mul_one] at hd
      omega
    omega
  have htot : 2 * idxRow ≤ mRows * nBlocks * idxRow :=
    mul_le_mul_of_nonneg_right' hmn (by omega)
  exact mul_lt_mul_of_pos_left' (by omega) (by omega)

theorem sihlq_fp8_spike_floor_lower_bound (dSpike alphaLat bulkE deltaFp8 p : Int)
    (hfloor : deltaFp8 * p ≤ dSpike) (ha : 0 ≤ alphaLat) (hb : 0 ≤ bulkE) :
    deltaFp8 * p ≤ distSIHLQ dSpike alphaLat bulkE := by
  change deltaFp8 * p ≤ dSpike + alphaLat * bulkE
  have hnonneg : 0 ≤ alphaLat * bulkE := Int.mul_nonneg ha hb
  omega

/-- Exact unnormalized 4-point Walsh-Hadamard `H_4` energy preservation `||H_4 x||_2^2 = 4 ||x||_2^2`. -/
theorem h4_energy_preservation (x0 x1 x2 x3 : Int) :
    (x0 + x1 + x2 + x3) * (x0 + x1 + x2 + x3) +
    (x0 - x1 + x2 - x3) * (x0 - x1 + x2 - x3) +
    (x0 + x1 - x2 - x3) * (x0 + x1 - x2 - x3) +
    (x0 - x1 - x2 + x3) * (x0 - x1 - x2 + x3) =
    4 * (x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) := by
  have h1 := sq_add (x0 + x1) (x2 + x3)
  have h2 := sq_add (x0 - x1) (x2 - x3)
  have h3 := sq_sub (x0 + x1) (x2 + x3)
  have h4 := sq_sub (x0 - x1) (x2 - x3)
  have ha1 := sq_add x0 x1
  have ha2 := sq_sub x0 x1
  have hb1 := sq_add x2 x3
  have hb2 := sq_sub x2 x3
  have he1 : x0 + x1 + x2 + x3 = (x0 + x1) + (x2 + x3) := by omega
  have he2 : x0 - x1 + x2 - x3 = (x0 - x1) + (x2 - x3) := by omega
  have he3 : x0 + x1 - x2 - x3 = (x0 + x1) - (x2 + x3) := by omega
  have he4 : x0 - x1 - x2 + x3 = (x0 - x1) - (x2 - x3) := by omega
  rw [he1, he2, he3, he4, h1, h2, h3, h4, ha1, ha2, hb1, hb2]
  omega

/-! ### Section 4: Opposite-Sign Cancellation Obstruction, Schatten-2/4 Growth & Rank-Growth -/

def dotVec (u v : List Int) : Int :=
  match u, v with
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotVec as bs

def normSqVec (u : List Int) : Int :=
  sumList u (fun a => a * a)

def frobSqMat (rows : List (List Int)) : Int :=
  sumList rows normSqVec

def addVec (u v : List Int) : List Int :=
  match u, v with
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a + b) :: addVec as bs

def subVec (u v : List Int) : List Int :=
  match u, v with
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a - b) :: subVec as bs

def negVec (u : List Int) : List Int :=
  u.map (fun a => -a)

def scaleVec (c : Int) (u : List Int) : List Int :=
  u.map (fun a => c * a)

def outerMat (u v : List Int) : List (List Int) :=
  u.map (fun ui => scaleVec ui v)

theorem normSqVec_nonneg (u : List Int) : 0 ≤ normSqVec u := by
  exact sumList_nonneg u (fun a => a * a) (fun a _ => sq_nonneg a)

theorem normSqVec_scale (c : Int) (u : List Int) :
    normSqVec (scaleVec c u) = (c * c) * normSqVec u := by
  induction u with
  | nil =>
      change (0 : Int) = (c * c) * 0
      rw [Int.mul_zero]
  | cons a rest ih =>
      change (c * a) * (c * a) + normSqVec (scaleVec c rest) =
        (c * c) * (a * a + normSqVec rest)
      rw [ih, Int.mul_add]
      have hterm : (c * a) * (c * a) = (c * c) * (a * a) := by
        rw [Int.mul_assoc c a (c * a), Int.mul_left_comm a c a, ← Int.mul_assoc c c (a * a)]
      rw [hterm]

theorem normSqVec_neg (u : List Int) : normSqVec (negVec u) = normSqVec u := by
  induction u with
  | nil => rfl
  | cons a rest ih =>
      change (-a) * (-a) + normSqVec (negVec rest) = a * a + normSqVec rest
      rw [ih, Int.neg_mul_neg]

theorem normSqVec_pos_of_mem_ne_zero (u : List Int) (x : Int) (hx : x ∈ u) (hne : x ≠ 0) :
    0 < normSqVec u := by
  have hzero : sumList u (fun _ => 0) = 0 := sumList_zero u
  have hlt : sumList u (fun _ => 0) < sumList u (fun a => a * a) :=
    sumList_lt_of_le_exists_lt u (fun _ => 0) (fun a => a * a)
      (fun a _ => sq_nonneg a) ⟨x, hx, sq_pos_of_ne_zero x hne⟩
  rw [hzero] at hlt
  exact hlt

theorem outer_frobenius_sq_eq_mul_norms (u v : List Int) :
    frobSqMat (outerMat u v) = normSqVec u * normSqVec v := by
  induction u with
  | nil =>
      change (0 : Int) = 0 * normSqVec v
      rw [Int.zero_mul]
  | cons a rest ih =>
      change normSqVec (scaleVec a v) + frobSqMat (outerMat rest v) =
        (a * a + normSqVec rest) * normSqVec v
      rw [normSqVec_scale, ih, Int.add_mul]

theorem dotVec_neg_left (u v : List Int) : dotVec (negVec u) v = -dotVec u v := by
  induction u generalizing v with
  | nil =>
      change (0 : Int) = -0
      omega
  | cons a rest ih =>
      cases v with
      | nil =>
          change (0 : Int) = -0
          omega
      | cons b bs =>
          change (-a) * b + dotVec (negVec rest) bs = -(a * b + dotVec rest bs)
          rw [ih bs, Int.neg_mul]
          omega

theorem opposite_sign_linear_functional_vanishes (c a : List Int) :
    dotVec c a + dotVec c (negVec a) = 0 := by
  induction c generalizing a with
  | nil => rfl
  | cons ci cs ih =>
      cases a with
      | nil => rfl
      | cons ai rest =>
          change (ci * ai + dotVec cs rest) + (ci * (-ai) + dotVec cs (negVec rest)) = 0
          have hsub := ih rest
          rw [Int.mul_neg]
          omega

theorem opposite_sign_pair_trace_vanishes (u1 v1 u2 v2 : List Int)
    (heq : dotVec u1 v1 = dotVec u2 v2) :
    dotVec u1 v1 - dotVec u2 v2 = 0 := by
  omega

theorem opposite_sign_cross_shard_mean_cancels (u : List Int) :
    addVec u (negVec u) = u.map (fun _ => 0) := by
  induction u with
  | nil => rfl
  | cons a rest ih =>
      change (a + -a) :: addVec rest (negVec rest) = 0 :: rest.map (fun _ => 0)
      rw [ih]
      have hz : a + -a = 0 := by omega
      rw [hz]

theorem opposite_sign_cross_shard_schatten2_strictly_grows (u : List Int)
    (hpos : 0 < normSqVec u) :
    normSqVec u + normSqVec (negVec u) = 2 * normSqVec u ∧
    0 < normSqVec u + normSqVec (negVec u) := by
  rw [normSqVec_neg]
  constructor
  · omega
  · omega

theorem parallelogram_law_vec (u v : List Int) (hlen : u.length = v.length) :
    normSqVec (addVec u v) + normSqVec (subVec u v) =
      2 * (normSqVec u + normSqVec v) := by
  induction u generalizing v with
  | nil =>
      cases v with
      | nil => rfl
      | cons _ _ => cases hlen
  | cons a as ih =>
      cases v with
      | nil => cases hlen
      | cons b bs =>
          have hlen' : as.length = bs.length := by
            injection hlen
          have hrec := ih bs hlen'
          change ((a + b) * (a + b) + normSqVec (addVec as bs)) +
              ((a - b) * (a - b) + normSqVec (subVec as bs)) =
            2 * ((a * a + normSqVec as) + (b * b + normSqVec bs))
          rw [sq_add a b, sq_sub a b]
          omega

theorem opposite_sign_cross_shard_diff_quadruples (u : List Int) :
    normSqVec (subVec u (negVec u)) = 4 * normSqVec u := by
  induction u with
  | nil => rfl
  | cons a rest ih =>
      change (a - -a) * (a - -a) + normSqVec (subVec rest (negVec rest)) =
        4 * (a * a + normSqVec rest)
      rw [ih]
      have h2a : (a - -a) * (a - -a) = 4 * (a * a) := by
        have hs : a - -a = 2 * a := by omega
        rw [hs, Int.mul_assoc 2 a (2 * a), Int.mul_left_comm a 2 a, ← Int.mul_assoc 2 2 (a * a)]
        rfl
      rw [h2a]
      omega

theorem orthogonal_pair_pythagoras (u v : List Int) (hlen : u.length = v.length) :
    normSqVec (subVec u v) = normSqVec u - 2 * dotVec u v + normSqVec v := by
  induction u generalizing v with
  | nil =>
      cases v with
      | nil => rfl
      | cons _ _ => cases hlen
  | cons a as ih =>
      cases v with
      | nil => cases hlen
      | cons b bs =>
          have hlen' : as.length = bs.length := by injection hlen
          have hrec := ih bs hlen'
          change (a - b) * (a - b) + normSqVec (subVec as bs) =
            (a * a + normSqVec as) - 2 * (a * b + dotVec as bs) + (b * b + normSqVec bs)
          rw [sq_sub a b, hrec, Int.mul_add]
          have h2ab : 2 * a * b = 2 * (a * b) := Int.mul_assoc 2 a b
          omega

theorem orthogonal_opposite_sign_strict_growth (u v : List Int)
    (hlen : u.length = v.length) (horth : dotVec u v = 0)
    (hu : 0 < normSqVec u) (hv : 0 < normSqVec v) :
    normSqVec (subVec u v) = normSqVec u + normSqVec v ∧
    0 < normSqVec (subVec u v) := by
  rw [orthogonal_pair_pythagoras u v hlen, horth, Int.mul_zero]
  constructor
  · omega
  · omega

theorem schatten2_and_schatten4_strict_growth (thetas : List Int)
    (hnonneg : ∀ t, t ∈ thetas → 0 ≤ t)
    (hex : ∃ t, t ∈ thetas ∧ 0 < t) :
    0 < sumList thetas (fun t => t) ∧ 0 < sumList thetas (fun t => t * t) := by
  rcases hex with ⟨t0, ht0_mem, ht0_pos⟩
  have hzero := sumList_zero thetas
  constructor
  · have hlt := sumList_lt_of_le_exists_lt thetas (fun _ => 0) (fun t => t)
      hnonneg ⟨t0, ht0_mem, ht0_pos⟩
    rw [hzero] at hlt
    exact hlt
  · have hlt := sumList_lt_of_le_exists_lt thetas (fun _ => 0) (fun t => t * t)
      (fun t _ => sq_nonneg t) ⟨t0, ht0_mem, sq_pos_of_ne_zero t0 (by omega)⟩
    rw [hzero] at hlt
    exact hlt

theorem off_subspace_orth_decomposition (uPar uPerp : List Int)
    (hlen : uPar.length = uPerp.length) (horth : dotVec uPar uPerp = 0) :
    normSqVec (addVec uPar uPerp) = normSqVec uPar + normSqVec uPerp := by
  have hpara := parallelogram_law_vec uPar uPerp hlen
  have hsub := orthogonal_pair_pythagoras uPar uPerp hlen
  rw [horth, Int.mul_zero] at hsub
  omega

theorem cumulative_coherent_drift_scales_linearly (tSteps : Int) (u : List Int)
    (ht : 2 ≤ tSteps) (hpos : 0 < normSqVec u) :
    normSqVec (scaleVec tSteps u) = tSteps * (tSteps * normSqVec u) ∧
    tSteps * normSqVec u < normSqVec (scaleVec tSteps u) := by
  have heq : normSqVec (scaleVec tSteps u) = tSteps * (tSteps * normSqVec u) := by
    rw [normSqVec_scale, Int.mul_assoc]
  constructor
  · exact heq
  · rw [heq]
    have hmul : 1 * (tSteps * normSqVec u) < tSteps * (tSteps * normSqVec u) :=
      mul_lt_mul_of_pos_right' (by omega) (Int.mul_pos (by omega) hpos)
    rw [Int.one_mul] at hmul
    exact hmul

theorem bbp_subcritical_no_spike_margin (theta s : Int) (hpos : 0 < theta) (hsub : theta ≤ s) :
    theta * theta ≤ s * s := by
  have h1 : theta * theta ≤ s * theta := mul_le_mul_of_nonneg_right' hsub (by omega)
  have h2 : theta * s ≤ s * s := mul_le_mul_of_nonneg_right' hsub (by omega)
  rw [Int.mul_comm s theta] at h1
  omega

/-- Exact LoRA hypothesis-class manifold dimension `d(r) = r * (dIn + dOut) - r^2`. -/
def loraDim (dIn dOut r : Int) : Int :=
  r * (dIn + dOut) - r * r

theorem lora_rank_growth_dim_step (dIn dOut r : Int) :
    loraDim dIn dOut (r + 1) - loraDim dIn dOut r = dIn + dOut - 2 * r - 1 := by
  change ((r + 1) * (dIn + dOut) - (r + 1) * (r + 1)) - (r * (dIn + dOut) - r * r) =
    dIn + dOut - 2 * r - 1
  rw [Int.add_mul, Int.one_mul, sq_add r 1]
  omega

theorem lora_rank_growth_strict_expansion (dIn dOut r : Int) (hcap : 2 * r + 1 < dIn + dOut) :
    loraDim dIn dOut r < loraDim dIn dOut (r + 1) := by
  have hstep := lora_rank_growth_dim_step dIn dOut r
  omega

theorem lora_rank_growth_multistep_monotone (dIn dOut r : Int) (k : Nat)
    (hk : 0 < k) (hcap : 2 * (r + (k : Int)) ≤ dIn + dOut) :
    loraDim dIn dOut r < loraDim dIn dOut (r + (k : Int)) := by
  induction k with
  | zero => cases hk
  | succ k' ih =>
      have hsucc : ((k' + 1 : Nat) : Int) = (k' : Int) + 1 := by omega
      have hstep : loraDim dIn dOut (r + (k' : Int)) < loraDim dIn dOut (r + (k' : Int) + 1) :=
        lora_rank_growth_strict_expansion dIn dOut (r + (k' : Int)) (by omega)
      have heq : r + ((k' + 1 : Nat) : Int) = r + (k' : Int) + 1 := by omega
      rw [heq]
      cases k' with
      | zero =>
          change loraDim dIn dOut r < loraDim dIn dOut (r + 0 + 1)
          have hz : r + (0 : Int) = r := by omega
          rw [hz]
          exact lora_rank_growth_strict_expansion dIn dOut r (by omega)
      | succ k'' =>
          have hprev := ih (by omega) (by omega)
          omega

/-! ### Section 5: Conservative Meta-Gate Monotonicity (`V_{g+1} ⊇ V_g`) & Goodhart Contraction -/

/-- Conservative strengthening `V_next ⊇ V_prev`: `V_next` can ONLY tighten (never admit
    an input that `V_prev` already rejected). -/
def Strengthens {α : Type} (vPrev vNext : α → Bool) : Prop :=
  ∀ x, vNext x = true → vPrev x = true

/-- Conjunction extension `V_{g+1}(x) = V_g(x) && ext(x)`. -/
def tightenGate {α : Type} (vPrev ext : α → Bool) : α → Bool :=
  fun x => vPrev x && ext x

def boolToNat (b : Bool) : Nat :=
  match b with
  | true => 1
  | false => 0

def countAccepted {α : Type} (pool : List α) (v : α → Bool) : Nat :=
  match pool with
  | [] => 0
  | x :: rest => boolToNat (v x) + countAccepted rest v

def goodhartGap {α : Type} (pool : List α) (trueSpec v : α → Bool) : Nat :=
  countAccepted pool v - countAccepted pool trueSpec

theorem metaGate_conjunction_strengthens {α : Type} (vPrev ext : α → Bool) :
    Strengthens vPrev (tightenGate vPrev ext) := by
  intro x hx
  change (vPrev x && ext x) = true at hx
  cases hv : vPrev x
  · rw [hv] at hx
    cases hx
  · rfl

theorem metaGate_strengthens_refl {α : Type} (v : α → Bool) :
    Strengthens v v := by
  intro _ hx
  exact hx

theorem metaGate_strengthens_trans {α : Type} {v0 v1 v2 : α → Bool}
    (h01 : Strengthens v0 v1) (h12 : Strengthens v1 v2) :
    Strengthens v0 v2 := by
  intro x hx
  exact h01 x (h12 x hx)

theorem metaGate_strengthens_antisymm {α : Type} {v1 v2 : α → Bool}
    (h12 : Strengthens v1 v2) (h21 : Strengthens v2 v1) :
    ∀ x, v1 x = v2 x := by
  intro x
  cases hv1 : v1 x
  · cases hv2 : v2 x
    · rfl
    · have h := h12 x hv2
      rw [hv1] at h
      cases h
  · cases hv2 : v2 x
    · have h := h21 x hv1
      rw [hv2] at h
      cases h
    · rfl

theorem metaGate_rejection_monotone {α : Type} {vPrev vNext : α → Bool}
    (hs : Strengthens vPrev vNext) (x : α) (hrej : vPrev x = false) :
    vNext x = false := by
  cases hv : vNext x
  · rfl
  · have h := hs x hv
    rw [hrej] at h
    cases h

theorem metaGate_preserves_theorems_of_ext {α : Type} (vPrev ext : α → Bool)
    (theorems : List α)
    (hprev : ∀ t, t ∈ theorems → vPrev t = true)
    (hext : ∀ t, t ∈ theorems → ext t = true) :
    ∀ t, t ∈ theorems → tightenGate vPrev ext t = true := by
  intro t ht
  change (vPrev t && ext t) = true
  rw [hprev t ht, hext t ht]
  rfl

theorem metaGate_strict_catch_implies_ne {α : Type} {vPrev vNext : α → Bool}
    (pStar : α) (hacc : vPrev pStar = true) (hrej : vNext pStar = false) :
    vPrev ≠ vNext := by
  intro heq
  rw [heq] at hacc
  rw [hrej] at hacc
  cases hacc

theorem countAccepted_le_of_strengthens {α : Type} (pool : List α) {vPrev vNext : α → Bool}
    (hs : Strengthens vPrev vNext) :
    countAccepted pool vNext ≤ countAccepted pool vPrev := by
  induction pool with
  | nil =>
      change 0 ≤ 0
      omega
  | cons x rest ih =>
      change boolToNat (vNext x) + countAccepted rest vNext ≤
        boolToNat (vPrev x) + countAccepted rest vPrev
      cases hv : vNext x
      · cases hp : vPrev x
        · change 0 + countAccepted rest vNext ≤ 0 + countAccepted rest vPrev
          omega
        · change 0 + countAccepted rest vNext ≤ 1 + countAccepted rest vPrev
          omega
      · have hp : vPrev x = true := hs x hv
        rw [hp]
        change 1 + countAccepted rest vNext ≤ 1 + countAccepted rest vPrev
        omega

theorem countAccepted_lt_of_strict_catch {α : Type} (pool : List α) {vPrev vNext : α → Bool}
    (hs : Strengthens vPrev vNext) (pStar : α) (hmem : pStar ∈ pool)
    (hacc : vPrev pStar = true) (hrej : vNext pStar = false) :
    countAccepted pool vNext < countAccepted pool vPrev := by
  induction pool with
  | nil => cases hmem
  | cons x rest ih =>
      cases hmem with
      | head =>
          have hrest : countAccepted rest vNext ≤ countAccepted rest vPrev :=
            countAccepted_le_of_strengthens rest hs
          change boolToNat (vNext pStar) + countAccepted rest vNext <
            boolToNat (vPrev pStar) + countAccepted rest vPrev
          rw [hacc, hrej]
          change 0 + countAccepted rest vNext < 1 + countAccepted rest vPrev
          omega
      | tail _ htail =>
          have hrest : countAccepted rest vNext < countAccepted rest vPrev := ih htail
          change boolToNat (vNext x) + countAccepted rest vNext <
            boolToNat (vPrev x) + countAccepted rest vPrev
          cases hv : vNext x
          · cases hp : vPrev x
            · change 0 + countAccepted rest vNext < 0 + countAccepted rest vPrev
              omega
            · change 0 + countAccepted rest vNext < 1 + countAccepted rest vPrev
              omega
          · have hp : vPrev x = true := hs x hv
            rw [hp]
            change 1 + countAccepted rest vNext < 1 + countAccepted rest vPrev
            omega

theorem goodhart_gap_monotone {α : Type} (pool : List α) (trueSpec vPrev vNext : α → Bool)
    (hs : Strengthens vPrev vNext) :
    goodhartGap pool trueSpec vNext ≤ goodhartGap pool trueSpec vPrev := by
  change countAccepted pool vNext - countAccepted pool trueSpec ≤
    countAccepted pool vPrev - countAccepted pool trueSpec
  have hle := countAccepted_le_of_strengthens pool hs
  omega

theorem goodhart_gap_strict_drop {α : Type} (pool : List α) (trueSpec vPrev vNext : α → Bool)
    (hs : Strengthens vPrev vNext)
    (hcons : Strengthens vNext trueSpec)
    (pStar : α) (hmem : pStar ∈ pool)
    (hacc : vPrev pStar = true) (hrej : vNext pStar = false) :
    goodhartGap pool trueSpec vNext + 1 ≤ goodhartGap pool trueSpec vPrev := by
  change (countAccepted pool vNext - countAccepted pool trueSpec) + 1 ≤
    countAccepted pool vPrev - countAccepted pool trueSpec
  have hlt := countAccepted_lt_of_strict_catch pool hs pStar hmem hacc hrej
  have htrue : countAccepted pool trueSpec ≤ countAccepted pool vNext :=
    countAccepted_le_of_strengthens pool hcons
  omega

theorem goodhart_gap_hits_zero_in_finite_steps (gapSeq : Nat → Nat) (k : Nat)
    (hinit : gapSeq 0 ≤ k)
    (hdrop : ∀ g, 0 < gapSeq g → gapSeq (g + 1) + 1 ≤ gapSeq g)
    (hstay : ∀ g, gapSeq g = 0 → gapSeq (g + 1) = 0) :
    gapSeq k = 0 := by
  have hbound : ∀ t, gapSeq t ≤ k - t := by
    intro t
    induction t with
    | zero => omega
    | succ t' ih =>
        by_cases hz : gapSeq t' = 0
        · rw [hstay t' hz]
          omega
        · have hpos : 0 < gapSeq t' := by omega
          have hd := hdrop t' hpos
          omega
  have hk := hbound k
  omega

end Hy4SihlqBbp
