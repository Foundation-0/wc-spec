/-
  PureInitTomo.lean — Pure-Init Lean 4.36.0 Formalization (EXP-PURE-INIT-AXIOM-TOMOGRAPHY)

  Zero Mathlib, zero Classical.choice, zero sorry, zero native_decide,
  zero warnings (-DwarningAsError=true), #print axioms ⊆ {propext, Quot.sound}.

  91 theorems across three sections:
    1. Constructive Decidable Closure Algebra (30 theorems)
    2. Abstract TAU-Ladder Rank Lattice & Propositional Eq-Transport Model (27 theorems)
       (Abstract finite-state/algebraic model; does NOT mechanize the Python rewriter or leanchecker)
    3. wc-spec Round 06 Pure-Init Arithmetic, QRat, V4 & Bounded-Sum Fuel (34 theorems)
-/

namespace PureInitTomo

-- ============================================================================
-- Section 1: Constructive Decidable Closure Algebra (30 Theorems)
-- ============================================================================

theorem dec_not_iff (P : Prop) [Decidable P] :
    (decide (¬ P) = true) ↔ ¬ P :=
  decide_eq_true_iff

theorem dec_and_iff (P Q : Prop) [Decidable P] [Decidable Q] :
    (decide (P ∧ Q) = true) ↔ (P ∧ Q) :=
  decide_eq_true_iff

theorem dec_or_iff (P Q : Prop) [Decidable P] [Decidable Q] :
    (decide (P ∨ Q) = true) ↔ (P ∨ Q) :=
  decide_eq_true_iff

theorem dec_imp_iff (P Q : Prop) [Decidable P] [Decidable Q] :
    (decide (P → Q) = true) ↔ (P → Q) :=
  decide_eq_true_iff

theorem dec_iff_iff (P Q : Prop) [Decidable P] [Decidable Q] :
    (decide (P ↔ Q) = true) ↔ (P ↔ Q) :=
  decide_eq_true_iff

theorem dec_em_pure (P : Prop) [Decidable P] : P ∨ ¬ P :=
  Decidable.em P

theorem dec_dne_pure (P : Prop) [Decidable P] (h : ¬¬ P) : P :=
  Decidable.of_not_not h

theorem dec_dne_iff (P : Prop) [Decidable P] : ¬¬ P ↔ P :=
  ⟨Decidable.of_not_not, fun hp hnp => hnp hp⟩

theorem dec_contrapositive_iff (P Q : Prop) [Decidable P] [Decidable Q] :
    (¬ Q → ¬ P) ↔ (P → Q) := by
  constructor
  · intro h hp
    cases Decidable.em Q with
    | inl hq => exact hq
    | inr hnq => exact False.elim (h hnq hp)
  · intro h hnq hp
    exact hnq (h hp)

theorem dec_de_morgan_and (P Q : Prop) [Decidable P] [Decidable Q] :
    ¬ (P ∧ Q) ↔ (¬ P ∨ ¬ Q) := by
  constructor
  · intro h
    cases Decidable.em P with
    | inl hp =>
      cases Decidable.em Q with
      | inl hq => exact False.elim (h ⟨hp, hq⟩)
      | inr hnq => exact Or.inr hnq
    | inr hnp => exact Or.inl hnp
  · intro h hpq
    cases h with
    | inl hnp => exact hnp hpq.1
    | inr hnq => exact hnq hpq.2

theorem dec_de_morgan_or (P Q : Prop) :
    ¬ (P ∨ Q) ↔ (¬ P ∧ ¬ Q) :=
  ⟨fun h => ⟨fun hp => h (Or.inl hp), fun hq => h (Or.inr hq)⟩,
   fun h hpq => Or.elim hpq h.1 h.2⟩

theorem dec_imp_to_or (P Q : Prop) [Decidable P] :
    (P → Q) ↔ (¬ P ∨ Q) := by
  constructor
  · intro h
    cases Decidable.em P with
    | inl hp => exact Or.inr (h hp)
    | inr hnp => exact Or.inl hnp
  · intro h hp
    cases h with
    | inl hnp => exact False.elim (hnp hp)
    | inr hq => exact hq

theorem dec_ite_eq_true {α : Type} (P : Prop) [Decidable P] (a b : α) (h : P) :
    (if P then a else b) = a := by
  split
  · rfl
  · contradiction

theorem dec_ite_eq_false {α : Type} (P : Prop) [Decidable P] (a b : α) (h : ¬ P) :
    (if P then a else b) = b := by
  split
  · contradiction
  · rfl

theorem dec_ite_const {α : Type} (P : Prop) [Decidable P] (a : α) :
    (if P then a else a) = a := by
  split <;> rfl

theorem dec_ite_elim {α : Type} (P : Prop) [Decidable P] (R : α → Prop) (a b : α)
    (ht : P → R a) (hf : ¬ P → R b) : R (if P then a else b) := by
  split
  · exact ht ‹_›
  · exact hf ‹_›

theorem dec_decide_true_iff (P : Prop) [Decidable P] :
    decide P = true ↔ P :=
  decide_eq_true_iff

theorem dec_decide_false_iff (P : Prop) [Decidable P] :
    decide P = false ↔ ¬ P :=
  decide_eq_false_iff_not

theorem dec_decide_not (P : Prop) [Decidable P] :
    decide (¬ P) = !decide P := by
  cases Decidable.em P with
  | inl hp =>
    have h1 : decide P = true := decide_eq_true hp
    have h2 : decide (¬ P) = false := decide_eq_false (fun hnp => hnp hp)
    rw [h1, h2]
    rfl
  | inr hnp =>
    have h1 : decide P = false := decide_eq_false hnp
    have h2 : decide (¬ P) = true := decide_eq_true hnp
    rw [h1, h2]
    rfl

theorem dec_decide_and (P Q : Prop) [Decidable P] [Decidable Q] :
    decide (P ∧ Q) = (decide P && decide Q) := by
  cases Decidable.em P with
  | inl hp =>
    rw [decide_eq_true hp]
    cases Decidable.em Q with
    | inl hq =>
      rw [decide_eq_true hq, decide_eq_true ⟨hp, hq⟩]
      rfl
    | inr hnq =>
      rw [decide_eq_false hnq, decide_eq_false (fun h => hnq h.2)]
      rfl
  | inr hnp =>
    rw [decide_eq_false hnp, decide_eq_false (fun h => hnp h.1)]
    rfl

theorem dec_decide_or (P Q : Prop) [Decidable P] [Decidable Q] :
    decide (P ∨ Q) = (decide P || decide Q) := by
  cases Decidable.em P with
  | inl hp =>
    rw [decide_eq_true hp, decide_eq_true (Or.inl hp)]
    rfl
  | inr hnp =>
    rw [decide_eq_false hnp]
    cases Decidable.em Q with
    | inl hq =>
      rw [decide_eq_true hq, decide_eq_true (Or.inr hq)]
      rfl
    | inr hnq =>
      rw [decide_eq_false hnq, decide_eq_false (fun h => Or.elim h hnp hnq)]
      rfl

def decForallLt (P : Nat → Prop) [∀ i, Decidable (P i)] :
    (n : Nat) → Decidable (∀ i, i < n → P i)
  | 0 => isTrue (fun _ hi => False.elim (Nat.not_lt_zero _ hi))
  | n + 1 =>
    match decForallLt P n, inferInstanceAs (Decidable (P n)) with
    | isTrue hprev, isTrue hn =>
      isTrue fun i hi =>
        match Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with
        | Or.inl hlt => hprev i hlt
        | Or.inr heq => heq ▸ hn
    | isFalse hprev, _ =>
      isFalse fun hall => hprev (fun i hi => hall i (Nat.lt_succ_of_lt hi))
    | _, isFalse hn =>
      isFalse fun hall => hn (hall n (Nat.lt_succ_self n))

theorem dec_forall_lt_zero (P : Nat → Prop) : ∀ i, i < 0 → P i :=
  fun _ hi => False.elim (Nat.not_lt_zero _ hi)

theorem dec_forall_lt_succ_iff (P : Nat → Prop) (n : Nat) :
    (∀ i, i < n + 1 → P i) ↔ ((∀ i, i < n → P i) ∧ P n) := by
  constructor
  · intro h
    exact ⟨fun i hi => h i (Nat.lt_succ_of_lt hi), h n (Nat.lt_succ_self n)⟩
  · intro h i hi
    cases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with
    | inl hlt => exact h.1 i hlt
    | inr heq => exact heq ▸ h.2

theorem dec_forall_lt_sound (P : Nat → Prop) [∀ i, Decidable (P i)] (n : Nat) :
    (@decide (∀ i, i < n → P i) (decForallLt P n) = true) ↔ (∀ i, i < n → P i) :=
  @decide_eq_true_iff (∀ i, i < n → P i) (decForallLt P n)

def decExistsLt (P : Nat → Prop) [∀ i, Decidable (P i)] :
    (n : Nat) → Decidable (∃ i, i < n ∧ P i)
  | 0 => isFalse (fun ⟨_, hi, _⟩ => Nat.not_lt_zero _ hi)
  | n + 1 =>
    match decExistsLt P n, (inferInstance : Decidable (P n)) with
    | isTrue hprev, _ =>
      isTrue (let ⟨i, hi, hp⟩ := hprev; ⟨i, Nat.lt_succ_of_lt hi, hp⟩)
    | _, isTrue hn =>
      isTrue ⟨n, Nat.lt_succ_self n, hn⟩
    | isFalse hprev, isFalse hn =>
      isFalse fun ⟨i, hi, hp⟩ =>
        match Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with
        | Or.inl hlt => hprev ⟨i, hlt, hp⟩
        | Or.inr heq => hn (heq ▸ hp)

theorem dec_exists_lt_zero (P : Nat → Prop) : ¬ (∃ i, i < 0 ∧ P i) :=
  fun ⟨_, hi, _⟩ => Nat.not_lt_zero _ hi

theorem dec_exists_lt_succ_iff (P : Nat → Prop) (n : Nat) :
    (∃ i, i < n + 1 ∧ P i) ↔ ((∃ i, i < n ∧ P i) ∨ P n) := by
  constructor
  · intro ⟨i, hi, hp⟩
    cases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with
    | inl hlt => exact Or.inl ⟨i, hlt, hp⟩
    | inr heq => exact Or.inr (heq ▸ hp)
  · intro h
    cases h with
    | inl h1 =>
      rcases h1 with ⟨i, hi, hp⟩
      exact ⟨i, Nat.lt_succ_of_lt hi, hp⟩
    | inr hn => exact ⟨n, Nat.lt_succ_self n, hn⟩

theorem dec_exists_lt_sound (P : Nat → Prop) [∀ i, Decidable (P i)] (n : Nat) :
    (@decide (∃ i, i < n ∧ P i) (decExistsLt P n) = true) ↔ (∃ i, i < n ∧ P i) :=
  @decide_eq_true_iff (∃ i, i < n ∧ P i) (decExistsLt P n)

theorem dec_not_forall_lt_iff_exists (P : Nat → Prop) [∀ i, Decidable (P i)] (n : Nat) :
    (¬ (∀ i, i < n → P i)) ↔ (∃ i, i < n ∧ ¬ P i) := by
  induction n with
  | zero =>
    constructor
    · intro h
      exact False.elim (h (dec_forall_lt_zero P))
    · intro ⟨_, hi, _⟩
      exact False.elim (Nat.not_lt_zero _ hi)
  | succ k ih =>
    constructor
    · intro h
      cases @Decidable.em (∀ i, i < k → P i) (decForallLt P k) with
      | inl hall =>
        cases Decidable.em (P k) with
        | inl hk =>
          exact False.elim (h ((dec_forall_lt_succ_iff P k).mpr ⟨hall, hk⟩))
        | inr hnk =>
          exact ⟨k, Nat.lt_succ_self k, hnk⟩
      | inr hnot =>
        rcases ih.mp hnot with ⟨i, hi, hnp⟩
        exact ⟨i, Nat.lt_succ_of_lt hi, hnp⟩
    · intro ⟨i, hi, hnp⟩ hall
      exact hnp (hall i hi)

theorem dec_nat_trichotomy (a b : Nat) : a < b ∨ a = b ∨ b < a := by
  omega

theorem dec_int_trichotomy (x y : Int) : x < y ∨ x = y ∨ y < x := by
  omega

-- ============================================================================
-- Section 2: Abstract TAU-Ladder Rank Lattice & Eq-Transport Model (27 Theorems)
-- Scope: Abstract finite-state model of AxiomKind/ProbeStatus rank monotonicity
-- and propositional Eq substitution (not a formalization of the Python rewriter).
-- ============================================================================

inductive AxiomKind where
  | propext
  | quotSound
  | classicalChoice
  | nativeDecide
  | incompleteAx
  | customAx
  deriving DecidableEq

def isAllowedAxiom : AxiomKind → Bool
  | .propext => true
  | .quotSound => true
  | _ => false

def isPureInitAxioms : List AxiomKind → Bool
  | [] => true
  | a :: rest => isAllowedAxiom a && isPureInitAxioms rest

inductive ProbeStatus where
  | cleanZero
  | cleanPropext
  | cleanPureInit
  | leakChoice
  | leakCompilerTrust
  | leakOther
  | leakIncomplete
  | compileErr
  deriving DecidableEq

def tauRank : ProbeStatus → Nat
  | .cleanZero => 0
  | .cleanPropext => 1
  | .cleanPureInit => 2
  | .leakChoice => 3
  | .leakCompilerTrust => 4
  | .leakOther => 5
  | .leakIncomplete => 6
  | .compileErr => 7

def tauScoreX100 : ProbeStatus → Int
  | .cleanZero => 300
  | .cleanPropext => 200
  | .cleanPureInit => 100
  | .leakChoice => -500
  | .leakCompilerTrust => -600
  | .leakOther => -700
  | .leakIncomplete => -900
  | .compileErr => -1000

def isCleanStatus (s : ProbeStatus) : Bool :=
  decide (tauRank s ≤ 2)

def tauStep (cur cand : ProbeStatus) : ProbeStatus :=
  if tauRank cand < tauRank cur then cand else cur

def runTauLadder (cur : ProbeStatus) : List ProbeStatus → ProbeStatus
  | [] => cur
  | c :: cs =>
    if tauRank cur = 0 then cur
    else runTauLadder (tauStep cur c) cs

def runTauLadderSteps (cur : ProbeStatus) : List ProbeStatus → Nat
  | [] => 0
  | c :: cs =>
    if tauRank cur = 0 then 0
    else 1 + runTauLadderSteps (tauStep cur c) cs

theorem allowed_propext : isAllowedAxiom .propext = true := rfl

theorem allowed_quotSound : isAllowedAxiom .quotSound = true := rfl

theorem forbidden_classicalChoice : isAllowedAxiom .classicalChoice = false := rfl

theorem forbidden_nativeDecide : isAllowedAxiom .nativeDecide = false := rfl

theorem forbidden_incompleteAx : isAllowedAxiom .incompleteAx = false := rfl

theorem pure_init_nil : isPureInitAxioms [] = true := rfl

theorem pure_init_append (a b : List AxiomKind) :
    isPureInitAxioms (a ++ b) = (isPureInitAxioms a && isPureInitAxioms b) := by
  induction a with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, isPureInitAxioms, ih, Bool.and_assoc]

theorem pure_init_mem_allowed (axs : List AxiomKind) (a : AxiomKind)
    (hp : isPureInitAxioms axs = true) (hm : a ∈ axs) :
    isAllowedAxiom a = true := by
  induction axs with
  | nil => cases hm
  | cons x xs ih =>
    simp only [isPureInitAxioms, Bool.and_eq_true] at hp
    cases hm with
    | head => exact hp.1
    | tail _ htail => exact ih hp.2 htail

theorem pure_init_no_choice (axs : List AxiomKind) (hp : isPureInitAxioms axs = true) :
    AxiomKind.classicalChoice ∉ axs := by
  intro hm
  have h := pure_init_mem_allowed axs .classicalChoice hp hm
  cases h

theorem pure_init_no_native (axs : List AxiomKind) (hp : isPureInitAxioms axs = true) :
    AxiomKind.nativeDecide ∉ axs := by
  intro hm
  have h := pure_init_mem_allowed axs .nativeDecide hp hm
  cases h

theorem pure_init_no_incomplete (axs : List AxiomKind) (hp : isPureInitAxioms axs = true) :
    AxiomKind.incompleteAx ∉ axs := by
  intro hm
  have h := pure_init_mem_allowed axs .incompleteAx hp hm
  cases h

theorem tau_clean_iff_rank_le_two (s : ProbeStatus) :
    isCleanStatus s = true ↔ tauRank s ≤ 2 :=
  decide_eq_true_iff

theorem tau_clean_beats_leak_rank (s1 s2 : ProbeStatus)
    (h1 : isCleanStatus s1 = true) (h2 : isCleanStatus s2 = false) :
    tauRank s1 < tauRank s2 := by
  cases s1 <;> cases s2 <;> simp_all [isCleanStatus, tauRank]

theorem tau_clean_beats_leak_score (s1 s2 : ProbeStatus)
    (h1 : isCleanStatus s1 = true) (h2 : isCleanStatus s2 = false) :
    tauScoreX100 s2 < tauScoreX100 s1 := by
  cases s1 <;> cases s2 <;> simp_all [isCleanStatus, tauRank, tauScoreX100]

theorem tau_score_strict_antitone (s1 s2 : ProbeStatus)
    (h : tauRank s1 < tauRank s2) :
    tauScoreX100 s2 < tauScoreX100 s1 := by
  cases s1 <;> cases s2 <;> simp_all [tauRank, tauScoreX100]

theorem tau_cliff_gap (s1 s2 : ProbeStatus)
    (h1 : isCleanStatus s1 = true) (h2 : isCleanStatus s2 = false) :
    tauScoreX100 s1 - tauScoreX100 s2 ≥ 600 := by
  cases s1 <;> cases s2 <;>
    simp only [isCleanStatus, tauRank, tauScoreX100] at h1 h2 ⊢ <;>
    first | (exfalso; revert h1; decide) | (exfalso; revert h2; decide) | decide

theorem tau_step_rank_le (cur cand : ProbeStatus) :
    tauRank (tauStep cur cand) ≤ tauRank cur := by
  unfold tauStep
  split <;> omega

theorem tau_step_rank_le_cand (cur cand : ProbeStatus) :
    tauRank (tauStep cur cand) ≤ tauRank cand := by
  unfold tauStep
  split <;> omega

theorem tau_ladder_monotone (cur : ProbeStatus) (cands : List ProbeStatus) :
    tauRank (runTauLadder cur cands) ≤ tauRank cur := by
  induction cands generalizing cur with
  | nil =>
    unfold runTauLadder
    exact Nat.le_refl _
  | cons c cs ih =>
    unfold runTauLadder
    split
    · exact Nat.le_refl _
    · exact Nat.le_trans (ih (tauStep cur c)) (tau_step_rank_le cur c)

theorem tau_ladder_steps_le_length (cur : ProbeStatus) (cands : List ProbeStatus) :
    runTauLadderSteps cur cands ≤ cands.length := by
  induction cands generalizing cur with
  | nil =>
    unfold runTauLadderSteps
    exact Nat.le_refl 0
  | cons c cs ih =>
    unfold runTauLadderSteps
    split
    · exact Nat.zero_le _
    · have h := ih (tauStep cur c)
      simp only [List.length_cons]
      omega

theorem tau_ladder_idempotent_zero (cur : ProbeStatus) (cands : List ProbeStatus)
    (hz : tauRank cur = 0) :
    runTauLadder cur cands = cur := by
  cases cands with
  | nil => rfl
  | cons c cs =>
    unfold runTauLadder
    simp only [hz, ite_true]

theorem tau_ladder_preserves_clean (cur : ProbeStatus) (cands : List ProbeStatus)
    (hc : isCleanStatus cur = true) :
    isCleanStatus (runTauLadder cur cands) = true := by
  have hle := tau_ladder_monotone cur cands
  have hcur : tauRank cur ≤ 2 := (tau_clean_iff_rank_le_two cur).mp hc
  exact (tau_clean_iff_rank_le_two _).mpr (Nat.le_trans hle hcur)

theorem statement_invariance_soundness (P Q : Prop)
    (h_inv : P = Q) (h_cert : Q) : P :=
  h_inv ▸ h_cert

theorem statement_invariance_trans (P Q R : Prop)
    (h1 : P = Q) (h2 : Q = R) : P = R :=
  Eq.trans h1 h2

theorem tau_rescue_cert_sound (P Q : Prop) (axs : List AxiomKind)
    (h_inv : P = Q) (h_pure : isPureInitAxioms axs = true) (h_cert : Q) :
    P ∧ AxiomKind.classicalChoice ∉ axs ∧ AxiomKind.nativeDecide ∉ axs ∧ AxiomKind.incompleteAx ∉ axs :=
  ⟨statement_invariance_soundness P Q h_inv h_cert,
   pure_init_no_choice axs h_pure,
   pure_init_no_native axs h_pure,
   pure_init_no_incomplete axs h_pure⟩

-- ============================================================================
-- Section 3: wc-spec Round 06 Pure-Init Arithmetic, QRat, V4 & Bounded-Sum Fuel (34 Theorems)
-- ============================================================================

def intAbs (x : Int) : Int :=
  if x < 0 then -x else x

theorem int_abs_nonneg (x : Int) : 0 ≤ intAbs x := by
  unfold intAbs
  split <;> omega

theorem int_abs_ge_self (x : Int) : x ≤ intAbs x := by
  unfold intAbs
  split <;> omega

theorem int_abs_ge_neg (x : Int) : -x ≤ intAbs x := by
  unfold intAbs
  split <;> omega

theorem int_abs_neg (x : Int) : intAbs (-x) = intAbs x := by
  unfold intAbs
  split <;> split <;> omega

theorem int_abs_zero : intAbs 0 = 0 := rfl

theorem int_abs_eq_zero_iff (x : Int) : intAbs x = 0 ↔ x = 0 := by
  unfold intAbs
  constructor
  · split <;> omega
  · intro hx
    rw [hx]
    rfl

theorem int_abs_triangle (x y : Int) : intAbs (x + y) ≤ intAbs x + intAbs y := by
  unfold intAbs
  split <;> split <;> split <;> omega

theorem int_abs_mul_nonneg (x y : Int) : 0 ≤ intAbs x * intAbs y :=
  Int.mul_nonneg (int_abs_nonneg x) (int_abs_nonneg y)

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  match Int.decLe 0 x with
  | isTrue h => exact Int.mul_nonneg h h
  | isFalse h =>
    have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hmul
    exact hmul

theorem int_am_gm_two (a b : Int) : 2 * (a * b) ≤ a * a + b * b := by
  have hsq : 0 ≤ (a - b) * (a - b) := int_sq_nonneg (a - b)
  have hexp : (a - b) * (a - b) = a * a - 2 * (a * b) + b * b := by
    simp only [Int.mul_sub, Int.sub_mul, Int.mul_comm b a]
    omega
  omega

theorem int_min_le_left (a b : Int) : min a b ≤ a := by
  omega

theorem int_min_le_right (a b : Int) : min a b ≤ b := by
  omega

theorem int_le_max_left (a b : Int) : a ≤ max a b := by
  omega

theorem int_le_max_right (a b : Int) : b ≤ max a b := by
  omega

theorem int_min_add_max (a b : Int) : min a b + max a b = a + b := by
  omega

theorem nat_div_mod_identity (n d : Nat) : d * (n / d) + n % d = n :=
  Nat.div_add_mod n d

theorem nat_mod_lt_of_pos (n d : Nat) (hd : 0 < d) : n % d < d :=
  Nat.mod_lt n hd

theorem nat_div_le_self (n d : Nat) : n / d ≤ n :=
  Nat.div_le_self n d

theorem int_ediv_emod_identity (x d : Int) : d * (x / d) + x % d = x :=
  Int.mul_ediv_add_emod x d

theorem int_emod_nonneg_of_pos (x d : Int) (hd : 0 < d) : 0 ≤ x % d :=
  Int.emod_nonneg x (by omega)

theorem int_emod_lt_of_pos (x d : Int) (hd : 0 < d) : x % d < d :=
  Int.emod_lt_of_pos x hd

structure QRat where
  num : Int
  den : Nat
  den_pos : 0 < den
  deriving DecidableEq

def QRat.add (a b : QRat) : QRat :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def QRat.mul (a b : QRat) : QRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def QRat.le (a b : QRat) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

def QRat.lt (a b : QRat) : Prop :=
  a.num * (b.den : Int) < b.num * (a.den : Int)

def QRat.equiv (a b : QRat) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

instance : DecidableRel QRat.le := fun a b =>
  inferInstanceAs (Decidable (a.num * (b.den : Int) ≤ b.num * (a.den : Int)))

instance : DecidableRel QRat.lt := fun a b =>
  inferInstanceAs (Decidable (a.num * (b.den : Int) < b.num * (a.den : Int)))

instance : DecidableRel QRat.equiv := fun a b =>
  inferInstanceAs (Decidable (a.num * (b.den : Int) = b.num * (a.den : Int)))

theorem qrat_add_comm (a b : QRat) : QRat.add a b = QRat.add b a := by
  cases a; cases b
  simp only [QRat.add, QRat.mk.injEq]
  exact ⟨Int.add_comm _ _, Nat.mul_comm _ _⟩

theorem qrat_mul_comm (a b : QRat) : QRat.mul a b = QRat.mul b a := by
  cases a; cases b
  simp only [QRat.mul, QRat.mk.injEq]
  exact ⟨Int.mul_comm _ _, Nat.mul_comm _ _⟩

theorem qrat_le_refl (a : QRat) : QRat.le a a := by
  unfold QRat.le
  omega

theorem qrat_le_total (a b : QRat) : QRat.le a b ∨ QRat.le b a := by
  unfold QRat.le
  omega

theorem qrat_trichotomy (a b : QRat) : QRat.lt a b ∨ QRat.equiv a b ∨ QRat.lt b a := by
  unfold QRat.lt QRat.equiv
  omega

theorem qrat_equiv_refl (a : QRat) : QRat.equiv a a := rfl

theorem qrat_equiv_symm (a b : QRat) (h : QRat.equiv a b) : QRat.equiv b a :=
  Eq.symm h

structure V4 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
  deriving DecidableEq

def V4.had4 (u : V4) : V4 :=
  ⟨u.x0 + u.x1 + u.x2 + u.x3,
   u.x0 - u.x1 + u.x2 - u.x3,
   u.x0 + u.x1 - u.x2 - u.x3,
   u.x0 - u.x1 - u.x2 + u.x3⟩

def V4.scale4 (k : Int) (u : V4) : V4 :=
  ⟨k * u.x0, k * u.x1, k * u.x2, k * u.x3⟩

theorem v4_ext_pure (u w : V4)
    (h0 : u.x0 = w.x0) (h1 : u.x1 = w.x1) (h2 : u.x2 = w.x2) (h3 : u.x3 = w.x3) :
    u = w := by
  cases u; cases w
  simp only [V4.mk.injEq]
  exact ⟨h0, h1, h2, h3⟩

theorem v4_had4_involution_scale (k : Int) (u : V4) :
    V4.had4 (V4.had4 (V4.scale4 k u)) = V4.scale4 (4 * k) u := by
  cases u with
  | mk x0 x1 x2 x3 =>
    apply v4_ext_pure
    · simp only [V4.had4, V4.scale4, Int.mul_assoc]
      omega
    · simp only [V4.had4, V4.scale4, Int.mul_assoc]
      omega
    · simp only [V4.had4, V4.scale4, Int.mul_assoc]
      omega
    · simp only [V4.had4, V4.scale4, Int.mul_assoc]
      omega

def rangeSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => rangeSum f n + f n

theorem bounded_sum_mono (f g : Nat → Nat) (n : Nat)
    (h : ∀ i, i < n → f i ≤ g i) :
    rangeSum f n ≤ rangeSum g n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ k ih =>
    have hprev := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have hlast := h k (Nat.lt_succ_self k)
    simp only [rangeSum]
    omega

theorem bounded_sum_const_bound (f : Nat → Nat) (n c : Nat)
    (h : ∀ i, i < n → f i ≤ c) :
    rangeSum f n ≤ n * c := by
  induction n with
  | zero =>
    simp only [rangeSum, Nat.zero_mul]
    exact Nat.le_refl 0
  | succ k ih =>
    have hprev := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have hlast := h k (Nat.lt_succ_self k)
    simp only [rangeSum, Nat.succ_mul]
    omega

theorem bounded_sum_add (f g : Nat → Nat) (n : Nat) :
    rangeSum (fun i => f i + g i) n = rangeSum f n + rangeSum g n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [rangeSum, ih]
    omega

theorem nat_beq_self_pure (n : Nat) : (n == n) = true :=
  Nat.beq_refl n

theorem int_deceq_self_pure (x : Int) : (@decide (x = x) (Int.decEq x x)) = true :=
  @decide_eq_true (x = x) (Int.decEq x x) rfl

theorem list_filter_false_pure {α : Type} (xs : List α) :
    xs.filter (fun _ => false) = [] := by
  induction xs with
  | nil => rfl
  | cons _ _ ih =>
    simp only [List.filter_cons]
    exact ih

end PureInitTomo
