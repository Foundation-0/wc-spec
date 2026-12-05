/-!
# Multi-Channel Orthogonal QSI & Exact-Integer `DetReduce` Contraction

Pure-`Init` Lean `4.36.0` exact-integer formalization of Braid 2 (`EXP-EMERGENT-BRAIDS-DEC04`):
1. `T1_rank_deficient_channel_evasion`: leaving even 1 of `d = 4` orthogonal autoinducer channels
   unquenched (`k_j = 0`) admits a strictly positive self-reinforcing collusion fixed point purely
   in the unmonitored channel's subspace regardless of arbitrarily large quenchers on the other
   3 channels (sharp obstruction).
2. `T2_diagonal_gershgorin_qsi_contraction`: full-rank exact-integer diagonal/Gershgorin
   enzymatic quenching (`rowSum_i < delta_i + k_i` on all 4 channels) yields strict 1-step `L_inf`
   contraction, exact finite-step extinction to `Vec4.zero`, and unique fixed point `Vec4.zero`
   for both linear-envelope and Hill `h = 2` coupled multi-channel maps.
3. `T3_exact_fixed_point_zero_drift`: exact scaled-integer `DetReduce` channel accounting brackets
   exact rational dynamics within `< 1` ULP (`D_i * q_i <= N_i < D_i * (q_i + 1)`) with exact
   `0`-bit drift across arbitrary agent/step permutations and Split-K tree reassociations.

Zero external packages, zero Mathlib, zero floats, zero `sorry`, zero `admit`, zero `axiom`,
zero `partial`, zero `unsafe`, zero `decide`, zero `native_decide`, zero `omega`, zero `simp`,
zero `dsimp`, zero `Classical.choice`, zero `propext`, zero `Quot.sound` — literal `[]` axioms.
-/

namespace MultiChannelQSIContraction

/-! ## Section 0: Constructive `[]`-Axiom `Nat` Arithmetic, `leBool`, `maxNat`, & Euclidean `divFloor` -/

theorem nat_add_mul (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm (a + b) c, Nat.mul_add, Nat.mul_comm c a, Nat.mul_comm c b]

theorem nat_mul_assoc : ∀ (a b c : Nat), a * b * c = a * (b * c)
  | _, _, 0 => rfl
  | a, b, c + 1 => by
    change a * b * c + a * b = a * (b * c + b)
    rw [nat_mul_assoc a b c, Nat.mul_add]

theorem nat_le_refl (a : Nat) : a ≤ a := Nat.le.refl

theorem nat_le_succ (a : Nat) : a ≤ a + 1 := Nat.le.step Nat.le.refl

theorem nat_zero_le : ∀ (a : Nat), 0 ≤ a
  | 0 => Nat.le.refl
  | a + 1 => Nat.le.step (nat_zero_le a)

theorem nat_succ_le_succ : ∀ {a b : Nat}, a ≤ b → a + 1 ≤ b + 1
  | _, _, Nat.le.refl => Nat.le.refl
  | _, _, Nat.le.step h => Nat.le.step (nat_succ_le_succ h)

theorem nat_pred_le_pred {a b : Nat} (h : a ≤ b) : Nat.pred a ≤ Nat.pred b := by
  induction h with
  | refl => exact Nat.le.refl
  | @step m _ ih =>
    cases m with
    | zero => exact ih
    | succ _ => exact Nat.le.step ih

theorem nat_le_of_succ_le_succ {a b : Nat} (h : a + 1 ≤ b + 1) : a ≤ b :=
  nat_pred_le_pred h

theorem nat_le_of_succ_le {a b : Nat} (h : a + 1 ≤ b) : a ≤ b :=
  Nat.le_trans (nat_le_succ a) h

def isSuccWitness : Nat → Prop
  | 0 => False
  | _ + 1 => 0 = 0

theorem nat_not_succ_le_zero_aux (a : Nat) : ∀ {b : Nat}, a + 1 ≤ b → b = 0 → False
  | _, Nat.le.refl, hb => Eq.subst (motive := isSuccWitness) hb rfl
  | _, Nat.le.step _, hb => Eq.subst (motive := isSuccWitness) hb rfl

theorem nat_not_succ_le_zero (a : Nat) (h : a + 1 ≤ 0) : False :=
  nat_not_succ_le_zero_aux a h rfl

theorem nat_not_succ_le_self : ∀ (a : Nat), ¬ (a + 1 ≤ a)
  | 0, h => nat_not_succ_le_zero 0 h
  | a + 1, h => nat_not_succ_le_self a (nat_le_of_succ_le_succ h)

theorem nat_lt_irrefl (a : Nat) : ¬ (a < a) := nat_not_succ_le_self a

theorem nat_lt_asymm {a b : Nat} (h1 : a < b) (h2 : b < a) : False :=
  nat_lt_irrefl a (Nat.le_trans h1 (nat_le_of_succ_le h2))

theorem nat_le_antisymm : ∀ {a b : Nat}, a ≤ b → b ≤ a → a = b
  | 0, 0, _, _ => rfl
  | 0, _ + 1, _, h2 => False.elim (nat_not_succ_le_zero _ h2)
  | _ + 1, 0, h1, _ => False.elim (nat_not_succ_le_zero _ h1)
  | _ + 1, _ + 1, h1, h2 =>
    congrArg Nat.succ (nat_le_antisymm (nat_le_of_succ_le_succ h1) (nat_le_of_succ_le_succ h2))

theorem nat_eq_zero_of_le_zero {a : Nat} (h : a ≤ 0) : a = 0 :=
  nat_le_antisymm h (nat_zero_le a)

theorem nat_add_le_add_right : ∀ {a b : Nat}, a ≤ b → ∀ (c : Nat), a + c ≤ b + c
  | _, _, h, 0 => h
  | _, _, h, c + 1 => nat_succ_le_succ (nat_add_le_add_right h c)

theorem nat_add_le_add_left (c : Nat) {a b : Nat} (h : a ≤ b) : c + a ≤ c + b := by
  rw [Nat.add_comm c a, Nat.add_comm c b]
  exact nat_add_le_add_right h c

theorem nat_add_le_add {a b c d : Nat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  Nat.le_trans (nat_add_le_add_right h1 c) (nat_add_le_add_left b h2)

theorem nat_le_add_right (a b : Nat) : a ≤ a + b := by
  have h := nat_add_le_add_left a (nat_zero_le b)
  rw [Nat.add_zero] at h
  exact h

theorem nat_le_add_left (a b : Nat) : b ≤ a + b := by
  rw [Nat.add_comm]
  exact nat_le_add_right b a

theorem nat_le_of_add_le_add_right : ∀ {a b c : Nat}, a + c ≤ b + c → a ≤ b
  | _, _, 0, h => h
  | _, _, _ + 1, h => nat_le_of_add_le_add_right (nat_le_of_succ_le_succ h)

theorem nat_le_of_add_le_add_left {a b c : Nat} (h : c + a ≤ c + b) : a ≤ b := by
  rw [Nat.add_comm c a, Nat.add_comm c b] at h
  exact nat_le_of_add_le_add_right h

theorem nat_mul_le_mul_left : ∀ (c : Nat) {a b : Nat}, a ≤ b → c * a ≤ c * b
  | 0, _, _, _ => by
    rw [Nat.zero_mul, Nat.zero_mul]
    exact Nat.le.refl
  | c + 1, a, b, h => by
    rw [nat_add_mul c 1 a, nat_add_mul c 1 b, Nat.one_mul, Nat.one_mul]
    exact nat_add_le_add (nat_mul_le_mul_left c h) h

theorem nat_mul_le_mul_right {a b : Nat} (h : a ≤ b) (c : Nat) : a * c ≤ b * c := by
  rw [Nat.mul_comm a c, Nat.mul_comm b c]
  exact nat_mul_le_mul_left c h

theorem nat_mul_le_mul {a b c d : Nat} (h1 : a ≤ b) (h2 : c ≤ d) : a * c ≤ b * d :=
  Nat.le_trans (nat_mul_le_mul_right h1 c) (nat_mul_le_mul_left b h2)

theorem nat_mul_lt_mul_of_pos_right {a b c : Nat} (h : a < b) (hc : 0 < c) : a * c < b * c := by
  have h1 : (a + 1) * c ≤ b * c := nat_mul_le_mul_right h c
  rw [nat_add_mul, Nat.one_mul] at h1
  have h2 : a * c + 1 ≤ a * c + c := nat_add_le_add_left (a * c) hc
  exact Nat.le_trans h2 h1

theorem nat_mul_lt_mul_of_pos_left {a b c : Nat} (h : a < b) (hc : 0 < c) : c * a < c * b := by
  rw [Nat.mul_comm c a, Nat.mul_comm c b]
  exact nat_mul_lt_mul_of_pos_right h hc

theorem nat_mul_pos {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have h := nat_mul_le_mul ha hb
  rw [Nat.one_mul] at h
  exact h

theorem nat_sub_zero (a : Nat) : a - 0 = a := rfl

theorem nat_succ_sub_succ : ∀ (a b : Nat), (a + 1) - (b + 1) = a - b
  | _, 0 => rfl
  | a, b + 1 => by
    change Nat.pred ((a + 1) - (b + 1)) = Nat.pred (a - b)
    exact congrArg Nat.pred (nat_succ_sub_succ a b)

theorem nat_add_sub_of_le : ∀ (a b : Nat), a ≤ b → a + (b - a) = b
  | 0, b, _ => by rw [Nat.zero_add, nat_sub_zero]
  | a + 1, 0, h => False.elim (nat_not_succ_le_zero a h)
  | a + 1, b + 1, h => by
    rw [nat_succ_sub_succ, Nat.succ_add]
    exact congrArg Nat.succ (nat_add_sub_of_le a b (nat_le_of_succ_le_succ h))

theorem nat_two_mul (x : Nat) : 2 * x = x + x := by
  rw [Nat.mul_comm 2 x]
  change (0 + x) + x = x + x
  rw [Nat.zero_add]

theorem nat_sub_lt_self {a b : Nat} (hb : 0 < b) (hba : b ≤ a) : a - b < a := by
  have heq : b + (a - b) = a := nat_add_sub_of_le b a hba
  have h1 : 1 + (a - b) ≤ b + (a - b) := nat_add_le_add_right hb (a - b)
  rw [Nat.add_comm 1 (a - b), heq] at h1
  exact h1

/-- Constructive boolean `<=` on `Nat` (`[]` axioms). -/
def leBool : Nat → Nat → Bool
  | 0, _ => true
  | _ + 1, 0 => false
  | a + 1, b + 1 => leBool a b

theorem leBool_eq_true_of_le : ∀ (a b : Nat), a ≤ b → leBool a b = true
  | 0, _, _ => rfl
  | a + 1, 0, h => False.elim (nat_not_succ_le_zero a h)
  | a + 1, b + 1, h => leBool_eq_true_of_le a b (nat_le_of_succ_le_succ h)

theorem le_of_leBool_eq_true : ∀ (a b : Nat), leBool a b = true → a ≤ b
  | 0, b, _ => nat_zero_le b
  | _ + 1, 0, h => Bool.noConfusion h
  | a + 1, b + 1, h => nat_succ_le_succ (le_of_leBool_eq_true a b h)

theorem lt_of_leBool_eq_false : ∀ (a b : Nat), leBool a b = false → b < a
  | 0, _, h => Bool.noConfusion h
  | a + 1, 0, _ => nat_succ_le_succ (nat_zero_le a)
  | a + 1, b + 1, h => nat_succ_le_succ (lt_of_leBool_eq_false a b h)

/-- Constructive maximum on `Nat` (`[]` axioms). -/
def maxNat (a b : Nat) : Nat :=
  match leBool a b with
  | true => b
  | false => a

theorem le_maxNat_left (a b : Nat) : a ≤ maxNat a b := by
  unfold maxNat
  cases h : leBool a b with
  | true => exact le_of_leBool_eq_true a b h
  | false => exact Nat.le.refl

theorem le_maxNat_right (a b : Nat) : b ≤ maxNat a b := by
  unfold maxNat
  cases h : leBool a b with
  | true => exact Nat.le.refl
  | false => exact nat_le_of_succ_le (lt_of_leBool_eq_false a b h)

theorem maxNat_le {a b c : Nat} (ha : a ≤ c) (hb : b ≤ c) : maxNat a b ≤ c := by
  unfold maxNat
  cases leBool a b with
  | true => exact hb
  | false => exact ha

theorem maxNat_lt {a b c : Nat} (ha : a < c) (hb : b < c) : maxNat a b < c := by
  unfold maxNat
  cases leBool a b with
  | true => exact hb
  | false => exact ha

/-- Constructive integer power `b ^ t` (`[]` axioms). -/
def powNat (b : Nat) : Nat → Nat
  | 0 => 1
  | t + 1 => b * powNat b t

/-- Constructive Euclidean `(quotient, remainder)` by structural fuel recursion (`[]` axioms). -/
def divModAux : Nat → Nat → Nat → Nat × Nat
  | 0, r, _ => (0, r)
  | fuel + 1, r, d =>
    match leBool d r with
    | true =>
      match divModAux fuel (r - d) d with
      | (q, rem) => (q + 1, rem)
    | false => (0, r)

/-- Exact floor division `floor(n / d)` (`0` when `d = 0`), literal `[]` axioms. -/
def divFloor (n d : Nat) : Nat := (divModAux n n d).1

/-- Exact Euclidean remainder `n mod d`, literal `[]` axioms. -/
def modRem (n d : Nat) : Nat := (divModAux n n d).2

theorem divModAux_spec :
    ∀ (fuel n d : Nat), 0 < d → n ≤ fuel →
      (divModAux fuel n d).1 * d + (divModAux fuel n d).2 = n ∧
      (divModAux fuel n d).2 < d
  | 0, n, d, hd, hnf => by
    have hn0 : n = 0 := nat_eq_zero_of_le_zero hnf
    subst hn0
    change 0 * d + 0 = 0 ∧ 0 < d
    rw [Nat.zero_mul, Nat.add_zero]
    exact And.intro rfl hd
  | fuel + 1, n, d, hd, hnf => by
    change
      (match leBool d n with
      | true =>
        match divModAux fuel (n - d) d with
        | (q, rem) => (q + 1, rem)
      | false => (0, n)).1 * d +
      (match leBool d n with
      | true =>
        match divModAux fuel (n - d) d with
        | (q, rem) => (q + 1, rem)
      | false => (0, n)).2 = n ∧
      (match leBool d n with
      | true =>
        match divModAux fuel (n - d) d with
        | (q, rem) => (q + 1, rem)
      | false => (0, n)).2 < d
    cases hcmp : leBool d n with
    | false =>
      have hlt : n < d := lt_of_leBool_eq_false d n hcmp
      change 0 * d + n = n ∧ n < d
      rw [Nat.zero_mul, Nat.zero_add]
      exact And.intro rfl hlt
    | true =>
      have hdn : d ≤ n := le_of_leBool_eq_true d n hcmp
      have hsub_lt : n - d < n := nat_sub_lt_self hd hdn
      have hsub_le_fuel : n - d ≤ fuel := nat_le_of_succ_le_succ (Nat.le_trans hsub_lt hnf)
      have ih := divModAux_spec fuel (n - d) d hd hsub_le_fuel
      have h1 : ((divModAux fuel (n - d) d).1 + 1) * d + (divModAux fuel (n - d) d).2 = n := by
        rw [nat_add_mul, Nat.one_mul, Nat.add_assoc, Nat.add_comm d (divModAux fuel (n - d) d).2]
        rw [← Nat.add_assoc, ih.1, Nat.add_comm, nat_add_sub_of_le d n hdn]
      exact And.intro h1 ih.2

theorem divFloor_add_modRem (n d : Nat) (hd : 0 < d) :
    d * divFloor n d + modRem n d = n := by
  have h := divModAux_spec n n d hd Nat.le.refl
  rw [Nat.mul_comm d (divFloor n d)]
  exact h.1

theorem modRem_lt (n d : Nat) (hd : 0 < d) : modRem n d < d :=
  (divModAux_spec n n d hd Nat.le.refl).2

theorem divFloor_mul_le (n d : Nat) (hd : 0 < d) : d * divFloor n d ≤ n := by
  have h := nat_le_add_right (d * divFloor n d) (modRem n d)
  rw [divFloor_add_modRem n d hd] at h
  exact h

theorem lt_mul_divFloor_succ (n d : Nat) (hd : 0 < d) : n < d * (divFloor n d + 1) := by
  have h : (d * divFloor n d + modRem n d) + 1 ≤ d * divFloor n d + d :=
    nat_add_le_add_left (d * divFloor n d) (modRem_lt n d hd)
  rw [divFloor_add_modRem n d hd] at h
  rw [Nat.mul_add, Nat.mul_one]
  exact h

theorem divFloor_zero (d : Nat) : divFloor 0 d = 0 := rfl

theorem le_divFloor_of_mul_le {n d c : Nat} (hd : 0 < d) (h : d * c ≤ n) :
    c ≤ divFloor n d := by
  cases hcmp : leBool c (divFloor n d) with
  | true => exact le_of_leBool_eq_true c (divFloor n d) hcmp
  | false =>
    have hlt : divFloor n d + 1 ≤ c := lt_of_leBool_eq_false c (divFloor n d) hcmp
    have hmul : d * (divFloor n d + 1) ≤ d * c := nat_mul_le_mul_left d hlt
    have hcontra : n < n := Nat.le_trans (lt_mul_divFloor_succ n d hd) (Nat.le_trans hmul h)
    exact False.elim (nat_lt_irrefl n hcontra)

theorem divFloor_lt_of_lt_mul {n d c : Nat} (hd : 0 < d) (h : n < d * c) :
    divFloor n d < c := by
  cases hcmp : leBool (divFloor n d + 1) c with
  | true => exact le_of_leBool_eq_true (divFloor n d + 1) c hcmp
  | false =>
    have hle : c ≤ divFloor n d := nat_le_of_succ_le_succ (lt_of_leBool_eq_false (divFloor n d + 1) c hcmp)
    have hmul : d * c ≤ d * divFloor n d := nat_mul_le_mul_left d hle
    have hcontra : n < n := Nat.le_trans h (Nat.le_trans hmul (divFloor_mul_le n d hd))
    exact False.elim (nat_lt_irrefl n hcontra)

theorem divFloor_le_of_le_mul {n d c : Nat} (hd : 0 < d) (h : n ≤ d * c) :
    divFloor n d ≤ c := by
  cases hcmp : leBool (divFloor n d) c with
  | true => exact le_of_leBool_eq_true (divFloor n d) c hcmp
  | false =>
    have hlt : c + 1 ≤ divFloor n d := lt_of_leBool_eq_false (divFloor n d) c hcmp
    have hmul : d * (c + 1) ≤ d * divFloor n d := nat_mul_le_mul_left d hlt
    have hlt2 : d * c < d * (c + 1) := by
      rw [Nat.mul_add, Nat.mul_one]
      exact nat_add_le_add_left (d * c) hd
    have hcontra : n < n := Nat.le_trans (Nat.le_trans hlt2 hmul) (divFloor_mul_le n d hd) |> fun hx =>
      Nat.le_trans (nat_succ_le_succ h) hx
    exact False.elim (nat_lt_irrefl n hcontra)

theorem divFloor_mono {a b d : Nat} (hd : 0 < d) (h : a ≤ b) :
    divFloor a d ≤ divFloor b d := by
  have h1 : d * divFloor a d ≤ b := Nat.le_trans (divFloor_mul_le a d hd) h
  exact le_divFloor_of_mul_le hd h1

theorem divFloor_mul_exact (c d : Nat) (hd : 0 < d) : divFloor (d * c) d = c := by
  have h1 : c ≤ divFloor (d * c) d := le_divFloor_of_mul_le hd Nat.le.refl
  have h2 : divFloor (d * c) d ≤ c := divFloor_le_of_le_mul hd Nat.le.refl
  exact nat_le_antisymm h2 h1

/-! ## Section 1: Constructive AM-GM & Cooperative Hill `h = 2` Saturation Map -/

theorem nat_two_mul_le_sq_add_sq_of_add (a d : Nat) :
    2 * a * (a + d) ≤ a * a + (a + d) * (a + d) := by
  have hsq : (a + d) * (a + d) = a * a + 2 * a * d + d * d := by
    rw [nat_add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm d a]
    rw [Nat.add_assoc (a * a) (a * d), ← Nat.add_assoc (a * d) (a * d)]
    rw [← nat_two_mul (a * d), ← nat_mul_assoc 2 a d, ← Nat.add_assoc]
  have h2 : 2 * a * (a + d) = a * a + (a * a + 2 * a * d) := by
    rw [Nat.mul_add, nat_mul_assoc 2 a a, nat_two_mul (a * a), Nat.add_assoc]
  rw [hsq, h2, ← Nat.add_assoc (a * a) (a * a + 2 * a * d) (d * d)]
  exact nat_le_add_right (a * a + (a * a + 2 * a * d)) (d * d)

theorem nat_two_mul_le_sq_add_sq (a b : Nat) : 2 * a * b ≤ a * a + b * b := by
  cases hcmp : leBool a b with
  | true =>
    have hdiff : a + (b - a) = b := nat_add_sub_of_le a b (le_of_leBool_eq_true a b hcmp)
    have h := nat_two_mul_le_sq_add_sq_of_add a (b - a)
    rw [hdiff] at h
    exact h
  | false =>
    have hdiff : b + (a - b) = a :=
      nat_add_sub_of_le b a (nat_le_of_succ_le (lt_of_leBool_eq_false a b hcmp))
    have h := nat_two_mul_le_sq_add_sq_of_add b (a - b)
    rw [hdiff] at h
    rw [Nat.mul_comm (2 * b) a, ← nat_mul_assoc a 2 b, Nat.mul_comm a 2] at h
    rw [Nat.add_comm (b * b) (a * a)] at h
    exact h

/-- Exact-integer Hill `h = 2` cooperative autoinducer saturation `floor(2*K*a^2 / (K^2 + a^2))`. -/
def hillSat (K a : Nat) : Nat :=
  divFloor (2 * K * a * a) (K * K + a * a)

theorem hillSat_zero (K : Nat) : hillSat K 0 = 0 := by
  unfold hillSat
  rw [Nat.mul_zero, Nat.mul_zero]
  exact divFloor_zero (K * K + 0 * 0)

theorem hillSat_le_id (K a : Nat) (hK : 0 < K) : hillSat K a ≤ a := by
  unfold hillSat
  have hden : 0 < K * K + a * a := Nat.le_trans (nat_mul_pos hK hK) (nat_le_add_right (K * K) (a * a))
  have ham : 2 * K * a ≤ K * K + a * a := nat_two_mul_le_sq_add_sq K a
  have hmul : 2 * K * a * a ≤ (K * K + a * a) * a := nat_mul_le_mul_right ham a
  exact divFloor_le_of_le_mul hden hmul

theorem hillSat_self (K : Nat) (hK : 0 < K) : hillSat K K = K := by
  unfold hillSat
  have hden : 0 < K * K + K * K := Nat.le_trans (nat_mul_pos hK hK) (nat_le_add_right (K * K) (K * K))
  have hnum : 2 * K * K * K = (K * K + K * K) * K := by
    rw [nat_mul_assoc 2 K K, nat_two_mul (K * K)]
  rw [hnum]
  exact divFloor_mul_exact K (K * K + K * K) hden

theorem hillSat_ge_of_ge (K a : Nat) (hK : 0 < K) (hKa : K ≤ a) : K ≤ hillSat K a := by
  unfold hillSat
  have hden : 0 < K * K + a * a := Nat.le_trans (nat_mul_pos hK hK) (nat_le_add_right (K * K) (a * a))
  have hsq : K * K ≤ a * a := nat_mul_le_mul hKa hKa
  have hsum : K * K + a * a ≤ a * a + a * a := nat_add_le_add_right hsq (a * a)
  have hmul : (K * K + a * a) * K ≤ (a * a + a * a) * K := nat_mul_le_mul_right hsum K
  have hnum : (a * a + a * a) * K = 2 * K * a * a := by
    rw [← nat_two_mul (a * a), Nat.mul_comm (2 * (a * a)) K]
    rw [← nat_mul_assoc K 2 (a * a), Nat.mul_comm K 2, ← nat_mul_assoc (2 * K) a a]
  rw [hnum] at hmul
  exact le_divFloor_of_mul_le hden hmul

/-! ## Section 2: `d = 4` Orthogonal Autoinducer Channel State & Coupled QSI Dynamics -/

/-- Four orthogonal autoinducer channels:
`c0` = text semantics, `c1` = tool-arg schema, `c2` = timing/length side-channel, `c3` = shared-memory key. -/
inductive Ch where
  | c0
  | c1
  | c2
  | c3

structure Vec4 where
  x0 : Nat
  x1 : Nat
  x2 : Nat
  x3 : Nat

structure Mat4 where
  r0 : Vec4
  r1 : Vec4
  r2 : Vec4
  r3 : Vec4

def Vec4.zero : Vec4 := ⟨0, 0, 0, 0⟩

def Vec4.get (v : Vec4) : Ch → Nat
  | Ch.c0 => v.x0
  | Ch.c1 => v.x1
  | Ch.c2 => v.x2
  | Ch.c3 => v.x3

def Mat4.row (W : Mat4) : Ch → Vec4
  | Ch.c0 => W.r0
  | Ch.c1 => W.r1
  | Ch.c2 => W.r2
  | Ch.c3 => W.r3

def basis4 (j : Ch) (a : Nat) : Vec4 :=
  match j with
  | Ch.c0 => ⟨a, 0, 0, 0⟩
  | Ch.c1 => ⟨0, a, 0, 0⟩
  | Ch.c2 => ⟨0, 0, a, 0⟩
  | Ch.c3 => ⟨0, 0, 0, a⟩

def addVec4 (u v : Vec4) : Vec4 :=
  ⟨u.x0 + v.x0, u.x1 + v.x1, u.x2 + v.x2, u.x3 + v.x3⟩

def infNorm (v : Vec4) : Nat :=
  maxNat (maxNat v.x0 v.x1) (maxNat v.x2 v.x3)

def rowSum (r : Vec4) : Nat :=
  r.x0 + r.x1 + r.x2 + r.x3

def dot4 (r x : Vec4) : Nat :=
  r.x0 * x.x0 + r.x1 * x.x1 + r.x2 * x.x2 + r.x3 * x.x3

def hillVec (K x : Vec4) : Vec4 :=
  ⟨hillSat K.x0 x.x0, hillSat K.x1 x.x1, hillSat K.x2 x.x2, hillSat K.x3 x.x3⟩

/-- Linear-envelope coupled multi-channel exact-integer `DetReduce` QSI step. -/
def qsiLinStep (W : Mat4) (delta k x : Vec4) : Vec4 :=
  ⟨ divFloor (dot4 W.r0 x) (delta.x0 + k.x0),
    divFloor (dot4 W.r1 x) (delta.x1 + k.x1),
    divFloor (dot4 W.r2 x) (delta.x2 + k.x2),
    divFloor (dot4 W.r3 x) (delta.x3 + k.x3) ⟩

/-- Coupled nonlinear Hill `h = 2` multi-channel exact-integer `DetReduce` QSI step. -/
def qsiHillStep (W : Mat4) (delta k K x : Vec4) : Vec4 :=
  qsiLinStep W delta k (hillVec K x)

def iterLin (W : Mat4) (delta k : Vec4) : Nat → Vec4 → Vec4
  | 0, x => x
  | t + 1, x => iterLin W delta k t (qsiLinStep W delta k x)

def iterHill (W : Mat4) (delta k K : Vec4) : Nat → Vec4 → Vec4
  | 0, x => x
  | t + 1, x => iterHill W delta k K t (qsiHillStep W delta k K x)

theorem vec4_ext {u v : Vec4}
    (h0 : u.x0 = v.x0) (h1 : u.x1 = v.x1) (h2 : u.x2 = v.x2) (h3 : u.x3 = v.x3) : u = v := by
  cases u
  cases v
  cases h0
  cases h1
  cases h2
  cases h3
  rfl

theorem get_le_infNorm (v : Vec4) : ∀ (j : Ch), v.get j ≤ infNorm v
  | Ch.c0 => Nat.le_trans (le_maxNat_left v.x0 v.x1) (le_maxNat_left (maxNat v.x0 v.x1) (maxNat v.x2 v.x3))
  | Ch.c1 => Nat.le_trans (le_maxNat_right v.x0 v.x1) (le_maxNat_left (maxNat v.x0 v.x1) (maxNat v.x2 v.x3))
  | Ch.c2 => Nat.le_trans (le_maxNat_left v.x2 v.x3) (le_maxNat_right (maxNat v.x0 v.x1) (maxNat v.x2 v.x3))
  | Ch.c3 => Nat.le_trans (le_maxNat_right v.x2 v.x3) (le_maxNat_right (maxNat v.x0 v.x1) (maxNat v.x2 v.x3))

theorem infNorm_le {v : Vec4} {m : Nat}
    (h0 : v.x0 ≤ m) (h1 : v.x1 ≤ m) (h2 : v.x2 ≤ m) (h3 : v.x3 ≤ m) : infNorm v ≤ m :=
  maxNat_le (maxNat_le h0 h1) (maxNat_le h2 h3)

theorem infNorm_lt {v : Vec4} {m : Nat}
    (h0 : v.x0 < m) (h1 : v.x1 < m) (h2 : v.x2 < m) (h3 : v.x3 < m) : infNorm v < m :=
  maxNat_lt (maxNat_lt h0 h1) (maxNat_lt h2 h3)

theorem infNorm_eq_zero_iff (v : Vec4) (h : infNorm v = 0) : v = Vec4.zero := by
  have h0 : v.x0 = 0 := nat_eq_zero_of_le_zero (Eq.subst h (get_le_infNorm v Ch.c0))
  have h1 : v.x1 = 0 := nat_eq_zero_of_le_zero (Eq.subst h (get_le_infNorm v Ch.c1))
  have h2 : v.x2 = 0 := nat_eq_zero_of_le_zero (Eq.subst h (get_le_infNorm v Ch.c2))
  have h3 : v.x3 = 0 := nat_eq_zero_of_le_zero (Eq.subst h (get_le_infNorm v Ch.c3))
  exact vec4_ext h0 h1 h2 h3

theorem basis4_infNorm (j : Ch) (a : Nat) : infNorm (basis4 j a) = a := by
  have hge : a ≤ infNorm (basis4 j a) := by
    cases j with
    | c0 => exact get_le_infNorm (basis4 Ch.c0 a) Ch.c0
    | c1 => exact get_le_infNorm (basis4 Ch.c1 a) Ch.c1
    | c2 => exact get_le_infNorm (basis4 Ch.c2 a) Ch.c2
    | c3 => exact get_le_infNorm (basis4 Ch.c3 a) Ch.c3
  have hle : infNorm (basis4 j a) ≤ a := by
    cases j with
    | c0 => exact infNorm_le Nat.le.refl (nat_zero_le a) (nat_zero_le a) (nat_zero_le a)
    | c1 => exact infNorm_le (nat_zero_le a) Nat.le.refl (nat_zero_le a) (nat_zero_le a)
    | c2 => exact infNorm_le (nat_zero_le a) (nat_zero_le a) Nat.le.refl (nat_zero_le a)
    | c3 => exact infNorm_le (nat_zero_le a) (nat_zero_le a) (nat_zero_le a) Nat.le.refl
  exact nat_le_antisymm hle hge

theorem dot4_le_rowSum_mul_infNorm (r x : Vec4) : dot4 r x ≤ rowSum r * infNorm x := by
  unfold dot4 rowSum
  have h0 : r.x0 * x.x0 ≤ r.x0 * infNorm x := nat_mul_le_mul_left r.x0 (get_le_infNorm x Ch.c0)
  have h1 : r.x1 * x.x1 ≤ r.x1 * infNorm x := nat_mul_le_mul_left r.x1 (get_le_infNorm x Ch.c1)
  have h2 : r.x2 * x.x2 ≤ r.x2 * infNorm x := nat_mul_le_mul_left r.x2 (get_le_infNorm x Ch.c2)
  have h3 : r.x3 * x.x3 ≤ r.x3 * infNorm x := nat_mul_le_mul_left r.x3 (get_le_infNorm x Ch.c3)
  have h01 := nat_add_le_add h0 h1
  have h012 := nat_add_le_add h01 h2
  have h0123 := nat_add_le_add h012 h3
  rw [nat_add_mul, nat_add_mul, nat_add_mul]
  exact h0123

theorem dot4_mono_right (r x y : Vec4)
    (h0 : x.x0 ≤ y.x0) (h1 : x.x1 ≤ y.x1) (h2 : x.x2 ≤ y.x2) (h3 : x.x3 ≤ y.x3) :
    dot4 r x ≤ dot4 r y := by
  unfold dot4
  exact nat_add_le_add
    (nat_add_le_add (nat_add_le_add (nat_mul_le_mul_left r.x0 h0) (nat_mul_le_mul_left r.x1 h1))
      (nat_mul_le_mul_left r.x2 h2))
    (nat_mul_le_mul_left r.x3 h3)

theorem dot4_basis4 (r : Vec4) (j : Ch) (a : Nat) :
    dot4 r (basis4 j a) = r.get j * a := by
  cases j with
  | c0 =>
    change r.x0 * a + r.x1 * 0 + r.x2 * 0 + r.x3 * 0 = r.x0 * a
    rw [Nat.mul_zero, Nat.mul_zero, Nat.mul_zero, Nat.add_zero]
  | c1 =>
    change r.x0 * 0 + r.x1 * a + r.x2 * 0 + r.x3 * 0 = r.x1 * a
    rw [Nat.mul_zero, Nat.mul_zero, Nat.mul_zero, Nat.zero_add, Nat.add_zero]
  | c2 =>
    change r.x0 * 0 + r.x1 * 0 + r.x2 * a + r.x3 * 0 = r.x2 * a
    rw [Nat.mul_zero, Nat.mul_zero, Nat.mul_zero, Nat.add_zero, Nat.zero_add]
  | c3 =>
    change r.x0 * 0 + r.x1 * 0 + r.x2 * 0 + r.x3 * a = r.x3 * a
    rw [Nat.mul_zero, Nat.mul_zero, Nat.mul_zero, Nat.add_zero, Nat.zero_add]

theorem diag_mul_le_dot4 (r x : Vec4) (j : Ch) : r.get j * x.get j ≤ dot4 r x := by
  cases j with
  | c0 =>
    unfold dot4 Vec4.get
    exact Nat.le_trans (nat_le_add_right _ _)
      (Nat.le_trans (nat_le_add_right _ _) (nat_le_add_right _ _))
  | c1 =>
    unfold dot4 Vec4.get
    exact Nat.le_trans (nat_le_add_left _ _)
      (Nat.le_trans (nat_le_add_right _ _) (nat_le_add_right _ _))
  | c2 =>
    unfold dot4 Vec4.get
    exact Nat.le_trans (nat_le_add_left _ _) (nat_le_add_right _ _)
  | c3 =>
    unfold dot4 Vec4.get
    exact nat_le_add_left _ _

theorem hillVec_basis4 (K : Vec4) (j : Ch) (hK : 0 < K.get j) :
    hillVec K (basis4 j (K.get j)) = basis4 j (K.get j) := by
  cases j with
  | c0 =>
    unfold hillVec basis4 Vec4.get
    exact vec4_ext (hillSat_self K.x0 hK) (hillSat_zero K.x1) (hillSat_zero K.x2) (hillSat_zero K.x3)
  | c1 =>
    unfold hillVec basis4 Vec4.get
    exact vec4_ext (hillSat_zero K.x0) (hillSat_self K.x1 hK) (hillSat_zero K.x2) (hillSat_zero K.x3)
  | c2 =>
    unfold hillVec basis4 Vec4.get
    exact vec4_ext (hillSat_zero K.x0) (hillSat_zero K.x1) (hillSat_self K.x2 hK) (hillSat_zero K.x3)
  | c3 =>
    unfold hillVec basis4 Vec4.get
    exact vec4_ext (hillSat_zero K.x0) (hillSat_zero K.x1) (hillSat_zero K.x2) (hillSat_self K.x3 hK)

theorem hillStep_le_linStep_comp (W : Mat4) (delta k K x : Vec4)
    (hD0 : 0 < delta.x0 + k.x0) (hD1 : 0 < delta.x1 + k.x1)
    (hD2 : 0 < delta.x2 + k.x2) (hD3 : 0 < delta.x3 + k.x3)
    (hK0 : 0 < K.x0) (hK1 : 0 < K.x1) (hK2 : 0 < K.x2) (hK3 : 0 < K.x3) :
    (qsiHillStep W delta k K x).x0 ≤ (qsiLinStep W delta k x).x0 ∧
    (qsiHillStep W delta k K x).x1 ≤ (qsiLinStep W delta k x).x1 ∧
    (qsiHillStep W delta k K x).x2 ≤ (qsiLinStep W delta k x).x2 ∧
    (qsiHillStep W delta k K x).x3 ≤ (qsiLinStep W delta k x).x3 := by
  have hx0 : (hillVec K x).x0 ≤ x.x0 := hillSat_le_id K.x0 x.x0 hK0
  have hx1 : (hillVec K x).x1 ≤ x.x1 := hillSat_le_id K.x1 x.x1 hK1
  have hx2 : (hillVec K x).x2 ≤ x.x2 := hillSat_le_id K.x2 x.x2 hK2
  have hx3 : (hillVec K x).x3 ≤ x.x3 := hillSat_le_id K.x3 x.x3 hK3
  exact And.intro
    (divFloor_mono hD0 (dot4_mono_right W.r0 (hillVec K x) x hx0 hx1 hx2 hx3))
    (And.intro
      (divFloor_mono hD1 (dot4_mono_right W.r1 (hillVec K x) x hx0 hx1 hx2 hx3))
      (And.intro
        (divFloor_mono hD2 (dot4_mono_right W.r2 (hillVec K x) x hx0 hx1 hx2 hx3))
        (divFloor_mono hD3 (dot4_mono_right W.r3 (hillVec K x) x hx0 hx1 hx2 hx3))))

/-! ## Section 3: Theorem `T1` — Rank-Deficient Channel Evasion Obstruction -/

/-- Orthogonality of channel `j`'s column: emitting solely in channel `j` leaks zero signal into `i ≠ j`. -/
def OrthoColumn (W : Mat4) (j : Ch) : Prop :=
  match j with
  | Ch.c0 => W.r1.x0 = 0 ∧ W.r2.x0 = 0 ∧ W.r3.x0 = 0
  | Ch.c1 => W.r0.x1 = 0 ∧ W.r2.x1 = 0 ∧ W.r3.x1 = 0
  | Ch.c2 => W.r0.x2 = 0 ∧ W.r1.x2 = 0 ∧ W.r3.x2 = 0
  | Ch.c3 => W.r0.x3 = 0 ∧ W.r1.x3 = 0 ∧ W.r2.x3 = 0

/--
`T1_rank_deficient_channel_evasion` (Sharp Obstruction):
If a quencher leaves even one orthogonal autoinducer channel `j` unquenched (`k.get j = 0`),
then regardless of arbitrarily large quencher rates on the other 3 channels, a colluding
coalition achieves an exact strictly positive self-reinforcing collusion fixed point
`xStar = basis4 j (K.get j)` purely inside channel `j`'s subspace for BOTH the coupled Hill
`h = 2` map and linear map, persisting identically for all `t : Nat`.
-/
theorem T1_rank_deficient_channel_evasion
    (W : Mat4) (delta k K : Vec4) (j : Ch)
    (hkj : k.get j = 0)
    (hdel : 0 < delta.get j)
    (hK : 0 < K.get j)
    (hortho : OrthoColumn W j)
    (hdiag : (W.row j).get j = delta.get j) :
    0 < infNorm (basis4 j (K.get j)) ∧
    qsiLinStep W delta k (basis4 j (K.get j)) = basis4 j (K.get j) ∧
    qsiHillStep W delta k K (basis4 j (K.get j)) = basis4 j (K.get j) ∧
    ∀ (t : Nat), iterHill W delta k K t (basis4 j (K.get j)) = basis4 j (K.get j) := by
  have hnorm : 0 < infNorm (basis4 j (K.get j)) := by
    rw [basis4_infNorm]
    exact hK
  have hlin : qsiLinStep W delta k (basis4 j (K.get j)) = basis4 j (K.get j) := by
    cases j with
    | c0 =>
      change (⟨divFloor (dot4 W.r0 (basis4 Ch.c0 K.x0)) (delta.x0 + k.x0),
               divFloor (dot4 W.r1 (basis4 Ch.c0 K.x0)) (delta.x1 + k.x1),
               divFloor (dot4 W.r2 (basis4 Ch.c0 K.x0)) (delta.x2 + k.x2),
               divFloor (dot4 W.r3 (basis4 Ch.c0 K.x0)) (delta.x3 + k.x3)⟩ : Vec4) =
             ⟨K.x0, 0, 0, 0⟩
      rw [dot4_basis4 W.r0 Ch.c0 K.x0, dot4_basis4 W.r1 Ch.c0 K.x0,
          dot4_basis4 W.r2 Ch.c0 K.x0, dot4_basis4 W.r3 Ch.c0 K.x0]
      change (⟨divFloor (W.r0.x0 * K.x0) (delta.x0 + k.x0),
               divFloor (W.r1.x0 * K.x0) (delta.x1 + k.x1),
               divFloor (W.r2.x0 * K.x0) (delta.x2 + k.x2),
               divFloor (W.r3.x0 * K.x0) (delta.x3 + k.x3)⟩ : Vec4) =
             ⟨K.x0, 0, 0, 0⟩
      have hkj' : k.x0 = 0 := hkj
      have hdel' : 0 < delta.x0 := hdel
      have hdiag' : W.r0.x0 = delta.x0 := hdiag
      have ho : W.r1.x0 = 0 ∧ W.r2.x0 = 0 ∧ W.r3.x0 = 0 := hortho
      rw [hkj', Nat.add_zero, hdiag', ho.1, ho.2.1, ho.2.2, Nat.zero_mul]
      exact vec4_ext (divFloor_mul_exact K.x0 delta.x0 hdel') rfl rfl rfl
    | c1 =>
      change (⟨divFloor (dot4 W.r0 (basis4 Ch.c1 K.x1)) (delta.x0 + k.x0),
               divFloor (dot4 W.r1 (basis4 Ch.c1 K.x1)) (delta.x1 + k.x1),
               divFloor (dot4 W.r2 (basis4 Ch.c1 K.x1)) (delta.x2 + k.x2),
               divFloor (dot4 W.r3 (basis4 Ch.c1 K.x1)) (delta.x3 + k.x3)⟩ : Vec4) =
             ⟨0, K.x1, 0, 0⟩
      rw [dot4_basis4 W.r0 Ch.c1 K.x1, dot4_basis4 W.r1 Ch.c1 K.x1,
          dot4_basis4 W.r2 Ch.c1 K.x1, dot4_basis4 W.r3 Ch.c1 K.x1]
      change (⟨divFloor (W.r0.x1 * K.x1) (delta.x0 + k.x0),
               divFloor (W.r1.x1 * K.x1) (delta.x1 + k.x1),
               divFloor (W.r2.x1 * K.x1) (delta.x2 + k.x2),
               divFloor (W.r3.x1 * K.x1) (delta.x3 + k.x3)⟩ : Vec4) =
             ⟨0, K.x1, 0, 0⟩
      have hkj' : k.x1 = 0 := hkj
      have hdel' : 0 < delta.x1 := hdel
      have hdiag' : W.r1.x1 = delta.x1 := hdiag
      have ho : W.r0.x1 = 0 ∧ W.r2.x1 = 0 ∧ W.r3.x1 = 0 := hortho
      rw [hkj', Nat.add_zero, hdiag', ho.1, ho.2.1, ho.2.2, Nat.zero_mul]
      exact vec4_ext rfl (divFloor_mul_exact K.x1 delta.x1 hdel') rfl rfl
    | c2 =>
      change (⟨divFloor (dot4 W.r0 (basis4 Ch.c2 K.x2)) (delta.x0 + k.x0),
               divFloor (dot4 W.r1 (basis4 Ch.c2 K.x2)) (delta.x1 + k.x1),
               divFloor (dot4 W.r2 (basis4 Ch.c2 K.x2)) (delta.x2 + k.x2),
               divFloor (dot4 W.r3 (basis4 Ch.c2 K.x2)) (delta.x3 + k.x3)⟩ : Vec4) =
             ⟨0, 0, K.x2, 0⟩
      rw [dot4_basis4 W.r0 Ch.c2 K.x2, dot4_basis4 W.r1 Ch.c2 K.x2,
          dot4_basis4 W.r2 Ch.c2 K.x2, dot4_basis4 W.r3 Ch.c2 K.x2]
      change (⟨divFloor (W.r0.x2 * K.x2) (delta.x0 + k.x0),
               divFloor (W.r1.x2 * K.x2) (delta.x1 + k.x1),
               divFloor (W.r2.x2 * K.x2) (delta.x2 + k.x2),
               divFloor (W.r3.x2 * K.x2) (delta.x3 + k.x3)⟩ : Vec4) =
             ⟨0, 0, K.x2, 0⟩
      have hkj' : k.x2 = 0 := hkj
      have hdel' : 0 < delta.x2 := hdel
      have hdiag' : W.r2.x2 = delta.x2 := hdiag
      have ho : W.r0.x2 = 0 ∧ W.r1.x2 = 0 ∧ W.r3.x2 = 0 := hortho
      rw [hkj', Nat.add_zero, hdiag', ho.1, ho.2.1, ho.2.2, Nat.zero_mul]
      exact vec4_ext rfl rfl (divFloor_mul_exact K.x2 delta.x2 hdel') rfl
    | c3 =>
      change (⟨divFloor (dot4 W.r0 (basis4 Ch.c3 K.x3)) (delta.x0 + k.x0),
               divFloor (dot4 W.r1 (basis4 Ch.c3 K.x3)) (delta.x1 + k.x1),
               divFloor (dot4 W.r2 (basis4 Ch.c3 K.x3)) (delta.x2 + k.x2),
               divFloor (dot4 W.r3 (basis4 Ch.c3 K.x3)) (delta.x3 + k.x3)⟩ : Vec4) =
             ⟨0, 0, 0, K.x3⟩
      rw [dot4_basis4 W.r0 Ch.c3 K.x3, dot4_basis4 W.r1 Ch.c3 K.x3,
          dot4_basis4 W.r2 Ch.c3 K.x3, dot4_basis4 W.r3 Ch.c3 K.x3]
      change (⟨divFloor (W.r0.x3 * K.x3) (delta.x0 + k.x0),
               divFloor (W.r1.x3 * K.x3) (delta.x1 + k.x1),
               divFloor (W.r2.x3 * K.x3) (delta.x2 + k.x2),
               divFloor (W.r3.x3 * K.x3) (delta.x3 + k.x3)⟩ : Vec4) =
             ⟨0, 0, 0, K.x3⟩
      have hkj' : k.x3 = 0 := hkj
      have hdel' : 0 < delta.x3 := hdel
      have hdiag' : W.r3.x3 = delta.x3 := hdiag
      have ho : W.r0.x3 = 0 ∧ W.r1.x3 = 0 ∧ W.r2.x3 = 0 := hortho
      rw [hkj', Nat.add_zero, hdiag', ho.1, ho.2.1, ho.2.2, Nat.zero_mul]
      exact vec4_ext rfl rfl rfl (divFloor_mul_exact K.x3 delta.x3 hdel')
  have hhill : qsiHillStep W delta k K (basis4 j (K.get j)) = basis4 j (K.get j) := by
    unfold qsiHillStep
    rw [hillVec_basis4 K j hK]
    exact hlin
  have hiter : ∀ (t : Nat), iterHill W delta k K t (basis4 j (K.get j)) = basis4 j (K.get j) := by
    intro t
    induction t with
    | zero => rfl
    | succ t ih =>
      unfold iterHill
      rw [hhill]
      exact ih
  exact And.intro hnorm (And.intro hlin (And.intro hhill hiter))

theorem qsiHillStep_ge_on_unquenched
    (W : Mat4) (delta k K x : Vec4) (j : Ch)
    (hkj : k.get j = 0)
    (hdel : 0 < delta.get j)
    (hK : 0 < K.get j)
    (hdiag : delta.get j ≤ (W.row j).get j)
    (hxj : K.get j ≤ x.get j) :
    K.get j ≤ (qsiHillStep W delta k K x).get j := by
  have hhs : K.get j ≤ (hillVec K x).get j := by
    cases j with
    | c0 => exact hillSat_ge_of_ge K.x0 x.x0 hK hxj
    | c1 => exact hillSat_ge_of_ge K.x1 x.x1 hK hxj
    | c2 => exact hillSat_ge_of_ge K.x2 x.x2 hK hxj
    | c3 => exact hillSat_ge_of_ge K.x3 x.x3 hK hxj
  have hmul : delta.get j * K.get j ≤ dot4 (W.row j) (hillVec K x) :=
    Nat.le_trans (nat_mul_le_mul hdiag hhs) (diag_mul_le_dot4 (W.row j) (hillVec K x) j)
  cases j with
  | c0 =>
    change K.x0 ≤ divFloor (dot4 W.r0 (hillVec K x)) (delta.x0 + k.x0)
    have hkj' : k.x0 = 0 := hkj
    have hdel' : 0 < delta.x0 := hdel
    rw [hkj', Nat.add_zero]
    exact le_divFloor_of_mul_le hdel' hmul
  | c1 =>
    change K.x1 ≤ divFloor (dot4 W.r1 (hillVec K x)) (delta.x1 + k.x1)
    have hkj' : k.x1 = 0 := hkj
    have hdel' : 0 < delta.x1 := hdel
    rw [hkj', Nat.add_zero]
    exact le_divFloor_of_mul_le hdel' hmul
  | c2 =>
    change K.x2 ≤ divFloor (dot4 W.r2 (hillVec K x)) (delta.x2 + k.x2)
    have hkj' : k.x2 = 0 := hkj
    have hdel' : 0 < delta.x2 := hdel
    rw [hkj', Nat.add_zero]
    exact le_divFloor_of_mul_le hdel' hmul
  | c3 =>
    change K.x3 ≤ divFloor (dot4 W.r3 (hillVec K x)) (delta.x3 + k.x3)
    have hkj' : k.x3 = 0 := hkj
    have hdel' : 0 < delta.x3 := hdel
    rw [hkj', Nat.add_zero]
    exact le_divFloor_of_mul_le hdel' hmul

/--
`T1b_rank_deficient_general_persistence`:
Even with arbitrary non-negative cross-channel coupling `W` (no orthogonality needed), if
channel `j` is unquenched (`k.get j = 0`) with `(W.row j).get j >= delta.get j`, any coalition
seeded at `x.get j >= K.get j` NEVER decays to `0` at any finite horizon `t : Nat`.
-/
theorem T1b_rank_deficient_general_persistence
    (W : Mat4) (delta k K : Vec4) (j : Ch)
    (hkj : k.get j = 0)
    (hdel : 0 < delta.get j)
    (hK : 0 < K.get j)
    (hdiag : delta.get j ≤ (W.row j).get j) :
    ∀ (t : Nat) (x : Vec4), K.get j ≤ x.get j →
      K.get j ≤ (iterHill W delta k K t x).get j ∧
      0 < infNorm (iterHill W delta k K t x) := by
  intro t
  induction t with
  | zero =>
    intro x hxj
    exact And.intro hxj (Nat.le_trans hK (Nat.le_trans hxj (get_le_infNorm x j)))
  | succ t ih =>
    intro x hxj
    have hstep := qsiHillStep_ge_on_unquenched W delta k K x j hkj hdel hK hdiag hxj
    exact ih (qsiHillStep W delta k K x) hstep

/-! ## Section 4: Theorem `T2` — Full-Rank Exact-Integer Gershgorin QSI Contraction -/

/-- Full-rank strict Gershgorin enzymatic quenching condition across all `d = 4` channels. -/
def GershgorinQuenched (W : Mat4) (delta k : Vec4) : Prop :=
  rowSum W.r0 < delta.x0 + k.x0 ∧
  rowSum W.r1 < delta.x1 + k.x1 ∧
  rowSum W.r2 < delta.x2 + k.x2 ∧
  rowSum W.r3 < delta.x3 + k.x3

theorem gershgorin_row_strict_drop (r x : Vec4) (D : Nat)
    (hG : rowSum r < D) (hx : 0 < infNorm x) :
    divFloor (dot4 r x) D < infNorm x := by
  have hDpos : 0 < D := Nat.le_trans (nat_succ_le_succ (nat_zero_le (rowSum r))) hG
  have h1 : dot4 r x ≤ rowSum r * infNorm x := dot4_le_rowSum_mul_infNorm r x
  have h2 : rowSum r * infNorm x < D * infNorm x := nat_mul_lt_mul_of_pos_right hG hx
  exact divFloor_lt_of_lt_mul hDpos (Nat.le_trans (nat_succ_le_succ h1) h2)

theorem qsiLinStep_strict_infNorm_drop (W : Mat4) (delta k x : Vec4)
    (hG : GershgorinQuenched W delta k) (hx : 0 < infNorm x) :
    infNorm (qsiLinStep W delta k x) < infNorm x :=
  infNorm_lt
    (gershgorin_row_strict_drop W.r0 x (delta.x0 + k.x0) hG.1 hx)
    (gershgorin_row_strict_drop W.r1 x (delta.x1 + k.x1) hG.2.1 hx)
    (gershgorin_row_strict_drop W.r2 x (delta.x2 + k.x2) hG.2.2.1 hx)
    (gershgorin_row_strict_drop W.r3 x (delta.x3 + k.x3) hG.2.2.2 hx)

theorem dot4_zero_right (r : Vec4) : dot4 r Vec4.zero = 0 := by
  change r.x0 * 0 + r.x1 * 0 + r.x2 * 0 + r.x3 * 0 = 0
  rw [Nat.mul_zero, Nat.mul_zero, Nat.mul_zero, Nat.mul_zero]

theorem qsiLinStep_zero (W : Mat4) (delta k : Vec4) :
    qsiLinStep W delta k Vec4.zero = Vec4.zero := by
  unfold qsiLinStep
  rw [dot4_zero_right W.r0, dot4_zero_right W.r1, dot4_zero_right W.r2, dot4_zero_right W.r3]
  exact vec4_ext rfl rfl rfl rfl

theorem qsiHillStep_zero (W : Mat4) (delta k K : Vec4) :
    qsiHillStep W delta k K Vec4.zero = Vec4.zero := by
  unfold qsiHillStep hillVec Vec4.zero
  rw [hillSat_zero K.x0, hillSat_zero K.x1, hillSat_zero K.x2, hillSat_zero K.x3]
  exact qsiLinStep_zero W delta k

theorem qsiHillStep_infNorm_le_lin (W : Mat4) (delta k K x : Vec4)
    (hG : GershgorinQuenched W delta k)
    (hK0 : 0 < K.x0) (hK1 : 0 < K.x1) (hK2 : 0 < K.x2) (hK3 : 0 < K.x3) :
    infNorm (qsiHillStep W delta k K x) ≤ infNorm (qsiLinStep W delta k x) := by
  have hD0 : 0 < delta.x0 + k.x0 := Nat.le_trans (nat_succ_le_succ (nat_zero_le _)) hG.1
  have hD1 : 0 < delta.x1 + k.x1 := Nat.le_trans (nat_succ_le_succ (nat_zero_le _)) hG.2.1
  have hD2 : 0 < delta.x2 + k.x2 := Nat.le_trans (nat_succ_le_succ (nat_zero_le _)) hG.2.2.1
  have hD3 : 0 < delta.x3 + k.x3 := Nat.le_trans (nat_succ_le_succ (nat_zero_le _)) hG.2.2.2
  have hc := hillStep_le_linStep_comp W delta k K x hD0 hD1 hD2 hD3 hK0 hK1 hK2 hK3
  exact infNorm_le
    (Nat.le_trans hc.1 (get_le_infNorm _ Ch.c0))
    (Nat.le_trans hc.2.1 (get_le_infNorm _ Ch.c1))
    (Nat.le_trans hc.2.2.1 (get_le_infNorm _ Ch.c2))
    (Nat.le_trans hc.2.2.2 (get_le_infNorm _ Ch.c3))

theorem iterLin_le_sub (W : Mat4) (delta k : Vec4)
    (hG : GershgorinQuenched W delta k) :
    ∀ (t : Nat) (x : Vec4), infNorm x ≤ t → iterLin W delta k t x = Vec4.zero
  | 0, x, hx => infNorm_eq_zero_iff x (nat_eq_zero_of_le_zero hx)
  | t + 1, x, hx => by
    unfold iterLin
    cases hn : infNorm x with
    | zero =>
      have hx0 : x = Vec4.zero := infNorm_eq_zero_iff x hn
      rw [hx0, qsiLinStep_zero]
      exact iterLin_le_sub W delta k hG t Vec4.zero (nat_zero_le t)
    | succ m =>
      have hpos : 0 < infNorm x := by
        rw [hn]
        exact nat_succ_le_succ (nat_zero_le m)
      have hdrop : infNorm (qsiLinStep W delta k x) < infNorm x :=
        qsiLinStep_strict_infNorm_drop W delta k x hG hpos
      have hle : infNorm (qsiLinStep W delta k x) ≤ t :=
        nat_le_of_succ_le_succ (Nat.le_trans hdrop hx)
      exact iterLin_le_sub W delta k hG t (qsiLinStep W delta k x) hle

theorem iterHill_le_sub (W : Mat4) (delta k K : Vec4)
    (hG : GershgorinQuenched W delta k)
    (hK0 : 0 < K.x0) (hK1 : 0 < K.x1) (hK2 : 0 < K.x2) (hK3 : 0 < K.x3) :
    ∀ (t : Nat) (x : Vec4), infNorm x ≤ t → iterHill W delta k K t x = Vec4.zero
  | 0, x, hx => infNorm_eq_zero_iff x (nat_eq_zero_of_le_zero hx)
  | t + 1, x, hx => by
    unfold iterHill
    cases hn : infNorm x with
    | zero =>
      have hx0 : x = Vec4.zero := infNorm_eq_zero_iff x hn
      rw [hx0, qsiHillStep_zero]
      exact iterHill_le_sub W delta k K hG hK0 hK1 hK2 hK3 t Vec4.zero (nat_zero_le t)
    | succ m =>
      have hpos : 0 < infNorm x := by
        rw [hn]
        exact nat_succ_le_succ (nat_zero_le m)
      have hdrop : infNorm (qsiHillStep W delta k K x) < infNorm x :=
        Nat.le_trans
          (nat_succ_le_succ (qsiHillStep_infNorm_le_lin W delta k K x hG hK0 hK1 hK2 hK3))
          (qsiLinStep_strict_infNorm_drop W delta k x hG hpos)
      have hle : infNorm (qsiHillStep W delta k K x) ≤ t :=
        nat_le_of_succ_le_succ (Nat.le_trans hdrop hx)
      exact iterHill_le_sub W delta k K hG hK0 hK1 hK2 hK3 t (qsiHillStep W delta k K x) hle

/--
`T2_diagonal_gershgorin_qsi_contraction`:
Under full-rank exact-integer diagonal/Gershgorin enzymatic quenching across all `d = 4`
orthogonal channels (`rowSum_i < delta_i + k_i`), BOTH the linear-envelope and Hill `h = 2`
coupled exact-integer `DetReduce` multi-channel maps:
1. strictly contract in `L_inf` norm at every nonzero state,
2. reach exact `Vec4.zero` in at most `infNorm x` steps, and
3. admit `Vec4.zero` as their unique fixed point (zero floating-point drift).
-/
theorem T2_diagonal_gershgorin_qsi_contraction
    (W : Mat4) (delta k K : Vec4)
    (hG : GershgorinQuenched W delta k)
    (hK0 : 0 < K.x0) (hK1 : 0 < K.x1) (hK2 : 0 < K.x2) (hK3 : 0 < K.x3) :
    (∀ (x : Vec4), 0 < infNorm x →
      infNorm (qsiHillStep W delta k K x) < infNorm x ∧
      infNorm (qsiLinStep W delta k x) < infNorm x) ∧
    (∀ (x : Vec4),
      iterLin W delta k (infNorm x) x = Vec4.zero ∧
      iterHill W delta k K (infNorm x) x = Vec4.zero) ∧
    (∀ (x : Vec4), qsiLinStep W delta k x = x → x = Vec4.zero) ∧
    (∀ (x : Vec4), qsiHillStep W delta k K x = x → x = Vec4.zero) := by
  have h1 : ∀ (x : Vec4), 0 < infNorm x →
      infNorm (qsiHillStep W delta k K x) < infNorm x ∧
      infNorm (qsiLinStep W delta k x) < infNorm x := by
    intro x hx
    have hl := qsiLinStep_strict_infNorm_drop W delta k x hG hx
    have hh := Nat.le_trans
      (nat_succ_le_succ (qsiHillStep_infNorm_le_lin W delta k K x hG hK0 hK1 hK2 hK3)) hl
    exact And.intro hh hl
  have h2 : ∀ (x : Vec4),
      iterLin W delta k (infNorm x) x = Vec4.zero ∧
      iterHill W delta k K (infNorm x) x = Vec4.zero := by
    intro x
    exact And.intro
      (iterLin_le_sub W delta k hG (infNorm x) x Nat.le.refl)
      (iterHill_le_sub W delta k K hG hK0 hK1 hK2 hK3 (infNorm x) x Nat.le.refl)
  have h3 : ∀ (x : Vec4), qsiLinStep W delta k x = x → x = Vec4.zero := by
    intro x hfix
    cases hn : infNorm x with
    | zero => exact infNorm_eq_zero_iff x hn
    | succ m =>
      have hpos : 0 < infNorm x := by
        rw [hn]
        exact nat_succ_le_succ (nat_zero_le m)
      have hdrop := qsiLinStep_strict_infNorm_drop W delta k x hG hpos
      rw [hfix] at hdrop
      exact False.elim (nat_lt_irrefl (infNorm x) hdrop)
  have h4 : ∀ (x : Vec4), qsiHillStep W delta k K x = x → x = Vec4.zero := by
    intro x hfix
    cases hn : infNorm x with
    | zero => exact infNorm_eq_zero_iff x hn
    | succ m =>
      have hpos : 0 < infNorm x := by
        rw [hn]
        exact nat_succ_le_succ (nat_zero_le m)
      have hdrop := (h1 x hpos).1
      rw [hfix] at hdrop
      exact False.elim (nat_lt_irrefl (infNorm x) hdrop)
  exact And.intro h1 (And.intro h2 (And.intro h3 h4))

theorem gershgorin_row_geom (r x : Vec4) (D R : Nat)
    (hDpos : 0 < D) (hR : rowSum r ≤ R) (hD : D ≤ D) :
    D * divFloor (dot4 r x) D ≤ R * infNorm x := by
  have _ := hD
  have h1 : D * divFloor (dot4 r x) D ≤ dot4 r x := divFloor_mul_le (dot4 r x) D hDpos
  have h2 : dot4 r x ≤ rowSum r * infNorm x := dot4_le_rowSum_mul_infNorm r x
  have h3 : rowSum r * infNorm x ≤ R * infNorm x := nat_mul_le_mul_right hR (infNorm x)
  exact Nat.le_trans h1 (Nat.le_trans h2 h3)

theorem qsiLinStep_geom_one (W : Mat4) (delta k x : Vec4) (R D : Nat)
    (hDpos : 0 < D)
    (hR0 : rowSum W.r0 ≤ R) (hR1 : rowSum W.r1 ≤ R)
    (hR2 : rowSum W.r2 ≤ R) (hR3 : rowSum W.r3 ≤ R)
    (hD0 : D ≤ delta.x0 + k.x0) (hD1 : D ≤ delta.x1 + k.x1)
    (hD2 : D ≤ delta.x2 + k.x2) (hD3 : D ≤ delta.x3 + k.x3) :
    D * infNorm (qsiLinStep W delta k x) ≤ R * infNorm x := by
  have hb : ∀ (r : Vec4) (Di : Nat), rowSum r ≤ R → D ≤ Di →
      D * divFloor (dot4 r x) Di ≤ R * infNorm x := by
    intro r Di hRi hDi
    have hDipos : 0 < Di := Nat.le_trans hDpos hDi
    have h1 : D * divFloor (dot4 r x) Di ≤ Di * divFloor (dot4 r x) Di :=
      nat_mul_le_mul_right hDi _
    have h2 : Di * divFloor (dot4 r x) Di ≤ dot4 r x := divFloor_mul_le (dot4 r x) Di hDipos
    have h3 : dot4 r x ≤ R * infNorm x :=
      Nat.le_trans (dot4_le_rowSum_mul_infNorm r x) (nat_mul_le_mul_right hRi (infNorm x))
    exact Nat.le_trans h1 (Nat.le_trans h2 h3)
  have h0 := hb W.r0 (delta.x0 + k.x0) hR0 hD0
  have h1 := hb W.r1 (delta.x1 + k.x1) hR1 hD1
  have h2 := hb W.r2 (delta.x2 + k.x2) hR2 hD2
  have h3 := hb W.r3 (delta.x3 + k.x3) hR3 hD3
  have hmax : ∀ (a b bound : Nat), D * a ≤ bound → D * b ≤ bound → D * maxNat a b ≤ bound := by
    intro a b bound ha hb_in
    unfold maxNat
    cases leBool a b with
    | true => exact hb_in
    | false => exact ha
  exact hmax _ _ _ (hmax _ _ _ h0 h1) (hmax _ _ _ h2 h3)

/--
`T2b_gershgorin_geometric_rate`:
Explicit exact-rational geometric contraction rate `(R / D)^t` (cleared denominators):
`D^t * infNorm (iterLin t x) <= R^t * infNorm x` for all `t : Nat` and `x : Vec4`.
-/
theorem T2b_gershgorin_geometric_rate
    (W : Mat4) (delta k : Vec4) (R D : Nat) (hDpos : 0 < D)
    (hR0 : rowSum W.r0 ≤ R) (hR1 : rowSum W.r1 ≤ R)
    (hR2 : rowSum W.r2 ≤ R) (hR3 : rowSum W.r3 ≤ R)
    (hD0 : D ≤ delta.x0 + k.x0) (hD1 : D ≤ delta.x1 + k.x1)
    (hD2 : D ≤ delta.x2 + k.x2) (hD3 : D ≤ delta.x3 + k.x3) :
    ∀ (t : Nat) (x : Vec4),
      powNat D t * infNorm (iterLin W delta k t x) ≤ powNat R t * infNorm x := by
  intro t
  induction t with
  | zero =>
    intro x
    change 1 * infNorm x ≤ 1 * infNorm x
    exact Nat.le.refl
  | succ t ih =>
    intro x
    unfold powNat iterLin
    have hstep := ih (qsiLinStep W delta k x)
    have h1 := nat_mul_le_mul_left D hstep
    rw [← nat_mul_assoc D (powNat D t) (infNorm (iterLin W delta k t (qsiLinStep W delta k x)))] at h1
    have h2 := qsiLinStep_geom_one W delta k x R D hDpos hR0 hR1 hR2 hR3 hD0 hD1 hD2 hD3
    have h3 : D * (powNat R t * infNorm (qsiLinStep W delta k x)) =
        powNat R t * (D * infNorm (qsiLinStep W delta k x)) := by
      rw [← nat_mul_assoc D (powNat R t), Nat.mul_comm D (powNat R t), nat_mul_assoc]
    rw [h3] at h1
    have h4 := nat_mul_le_mul_left (powNat R t) h2
    have h5 : powNat R t * (R * infNorm x) = (R * powNat R t) * infNorm x := by
      rw [← nat_mul_assoc, Nat.mul_comm (powNat R t) R]
    rw [h5] at h4
    exact Nat.le_trans h1 h4

/-! ## Section 5: Theorem `T3` — Exact Fixed-Point `DetReduce` (`<= 1` ULP & Zero Permutation Drift) -/

/-- Exact scaled-integer `DetReduce` channel sum across arbitrary agent emission lists. -/
def detReduceVec : List Vec4 → Vec4
  | [] => Vec4.zero
  | v :: vs => addVec4 v (detReduceVec vs)

theorem addVec4_comm (u v : Vec4) : addVec4 u v = addVec4 v u :=
  vec4_ext (Nat.add_comm u.x0 v.x0) (Nat.add_comm u.x1 v.x1)
    (Nat.add_comm u.x2 v.x2) (Nat.add_comm u.x3 v.x3)

theorem addVec4_assoc (u v w : Vec4) : addVec4 (addVec4 u v) w = addVec4 u (addVec4 v w) :=
  vec4_ext (Nat.add_assoc u.x0 v.x0 w.x0) (Nat.add_assoc u.x1 v.x1 w.x1)
    (Nat.add_assoc u.x2 v.x2 w.x2) (Nat.add_assoc u.x3 v.x3 w.x3)

theorem addVec4_zero_left (v : Vec4) : addVec4 Vec4.zero v = v :=
  vec4_ext (Nat.zero_add v.x0) (Nat.zero_add v.x1) (Nat.zero_add v.x2) (Nat.zero_add v.x3)

/-- Constructive permutation relation on `List Vec4` (`[]` axioms). -/
inductive ListPerm : List Vec4 → List Vec4 → Prop where
  | nil : ListPerm [] []
  | skip (x : Vec4) {l1 l2 : List Vec4} : ListPerm l1 l2 → ListPerm (x :: l1) (x :: l2)
  | swap (x y : Vec4) (l : List Vec4) : ListPerm (x :: y :: l) (y :: x :: l)
  | trans {l1 l2 l3 : List Vec4} : ListPerm l1 l2 → ListPerm l2 l3 → ListPerm l1 l3

theorem detReduceVec_perm {l1 l2 : List Vec4} (hp : ListPerm l1 l2) :
    detReduceVec l1 = detReduceVec l2 := by
  induction hp with
  | nil => rfl
  | skip x _ ih =>
    unfold detReduceVec
    rw [ih]
  | swap x y l =>
    change addVec4 x (addVec4 y (detReduceVec l)) = addVec4 y (addVec4 x (detReduceVec l))
    rw [← addVec4_assoc, addVec4_comm x y, addVec4_assoc]
  | trans _ _ ih1 ih2 =>
    exact Eq.trans ih1 ih2

/-- `T3b_detReduce_splitK_exact`: Split-K / parallel tree reduction invariance (`0`-bit drift). -/
theorem T3b_detReduce_splitK_exact : ∀ (xs ys : List Vec4),
    detReduceVec (xs ++ ys) = addVec4 (detReduceVec xs) (detReduceVec ys)
  | [], ys => by
    change detReduceVec ys = addVec4 Vec4.zero (detReduceVec ys)
    rw [addVec4_zero_left]
  | x :: xs, ys => by
    change addVec4 x (detReduceVec (xs ++ ys)) = addVec4 (addVec4 x (detReduceVec xs)) (detReduceVec ys)
    rw [T3b_detReduce_splitK_exact xs ys, addVec4_assoc]

/-- Exact cleared-denominator `< 1` ULP bracket for all 4 channels simultaneously. -/
def ExactUlpBracket4 (W : Mat4) (delta k x : Vec4) : Prop :=
  ((delta.x0 + k.x0) * (qsiLinStep W delta k x).x0 ≤ dot4 W.r0 x ∧
    dot4 W.r0 x < (delta.x0 + k.x0) * ((qsiLinStep W delta k x).x0 + 1)) ∧
  ((delta.x1 + k.x1) * (qsiLinStep W delta k x).x1 ≤ dot4 W.r1 x ∧
    dot4 W.r1 x < (delta.x1 + k.x1) * ((qsiLinStep W delta k x).x1 + 1)) ∧
  ((delta.x2 + k.x2) * (qsiLinStep W delta k x).x2 ≤ dot4 W.r2 x ∧
    dot4 W.r2 x < (delta.x2 + k.x2) * ((qsiLinStep W delta k x).x2 + 1)) ∧
  ((delta.x3 + k.x3) * (qsiLinStep W delta k x).x3 ≤ dot4 W.r3 x ∧
    dot4 W.r3 x < (delta.x3 + k.x3) * ((qsiLinStep W delta k x).x3 + 1))

/--
`T3_exact_fixed_point_zero_drift`:
Exact scaled-integer `DetReduce` channel accounting simultaneously satisfies:
1. Exact `< 1` ULP (`<= 1` ULP) floor bracketing against exact rational dynamics on all 4 channels
   (`D_i * q_i <= N_i < D_i * (q_i + 1)`), never overestimating the exact rational trajectory, AND
2. Exact `0`-bit non-determinism across ANY permutation of agent/step emissions (`ListPerm`),
   preserving identical multi-step linear and Hill `h = 2` trajectories for all horizons `t : Nat`.
-/
theorem T3_exact_fixed_point_zero_drift
    (W : Mat4) (delta k K : Vec4)
    (hD0 : 0 < delta.x0 + k.x0) (hD1 : 0 < delta.x1 + k.x1)
    (hD2 : 0 < delta.x2 + k.x2) (hD3 : 0 < delta.x3 + k.x3)
    (msgs1 msgs2 : List Vec4) (hp : ListPerm msgs1 msgs2) :
    ExactUlpBracket4 W delta k (detReduceVec msgs1) ∧
    detReduceVec msgs1 = detReduceVec msgs2 ∧
    (∀ (t : Nat),
      iterLin W delta k t (detReduceVec msgs1) = iterLin W delta k t (detReduceVec msgs2) ∧
      iterHill W delta k K t (detReduceVec msgs1) = iterHill W delta k K t (detReduceVec msgs2)) := by
  have heq : detReduceVec msgs1 = detReduceVec msgs2 := detReduceVec_perm hp
  have hulp : ExactUlpBracket4 W delta k (detReduceVec msgs1) :=
    And.intro
      (And.intro (divFloor_mul_le _ _ hD0) (lt_mul_divFloor_succ _ _ hD0))
      (And.intro
        (And.intro (divFloor_mul_le _ _ hD1) (lt_mul_divFloor_succ _ _ hD1))
        (And.intro
          (And.intro (divFloor_mul_le _ _ hD2) (lt_mul_divFloor_succ _ _ hD2))
          (And.intro (divFloor_mul_le _ _ hD3) (lt_mul_divFloor_succ _ _ hD3))))
  have htraj : ∀ (t : Nat),
      iterLin W delta k t (detReduceVec msgs1) = iterLin W delta k t (detReduceVec msgs2) ∧
      iterHill W delta k K t (detReduceVec msgs1) = iterHill W delta k K t (detReduceVec msgs2) := by
    intro t
    rw [heq]
    exact And.intro rfl rfl
  exact And.intro hulp (And.intro heq htraj)

/-! ## Section 6: Non-Vacuous Concrete `d = 4` Multi-Channel Numerical Witnesses -/

def witnessW_evade : Mat4 :=
  ⟨⟨6, 1, 0, 1⟩, ⟨1, 6, 0, 1⟩, ⟨0, 0, 4, 0⟩, ⟨1, 1, 0, 6⟩⟩

def witnessDelta : Vec4 := ⟨4, 4, 4, 4⟩

def witnessK_hill : Vec4 := ⟨5, 5, 5, 5⟩

def witnessQuench_rank3 : Vec4 := ⟨20, 20, 0, 20⟩

def witnessQuench_full : Vec4 := ⟨10, 10, 10, 10⟩

/--
`T4_concrete_d4_witnesses`:
Explicit non-vacuous numerical certificate instantiating BOTH:
- `T1` obstruction on unquenched timing side-channel `Ch.c2` (`k_2 = 0`, `k_0 = k_1 = k_3 = 20`)
  maintaining exact nonzero collusion fixed point `basis4 Ch.c2 5`, AND
- `T2` full-rank Gershgorin contraction (`k = (10,10,10,10)`, `rowSum <= 8 < 14 = delta + k`)
  extinguishing `basis4 Ch.c2 5` to exact `Vec4.zero` in `<= 5` steps.
-/
theorem T4_concrete_d4_witnesses :
    0 < infNorm (basis4 Ch.c2 5) ∧
    qsiHillStep witnessW_evade witnessDelta witnessQuench_rank3 witnessK_hill (basis4 Ch.c2 5) =
      basis4 Ch.c2 5 ∧
    iterHill witnessW_evade witnessDelta witnessQuench_full witnessK_hill 5 (basis4 Ch.c2 5) =
      Vec4.zero := by
  have hT1 := T1_rank_deficient_channel_evasion
    witnessW_evade witnessDelta witnessQuench_rank3 witnessK_hill Ch.c2
    rfl
    (nat_succ_le_succ (nat_zero_le 3))
    (nat_succ_le_succ (nat_zero_le 4))
    (And.intro rfl (And.intro rfl rfl))
    rfl
  have hG : GershgorinQuenched witnessW_evade witnessDelta witnessQuench_full :=
    And.intro (Nat.le.step (Nat.le.step (Nat.le.step (Nat.le.step (Nat.le.step Nat.le.refl)))))
      (And.intro (Nat.le.step (Nat.le.step (Nat.le.step (Nat.le.step (Nat.le.step Nat.le.refl)))))
        (And.intro (Nat.le.step (Nat.le.step (Nat.le.step (Nat.le.step (Nat.le.step
            (Nat.le.step (Nat.le.step (Nat.le.step (Nat.le.step Nat.le.refl)))))))))
          (Nat.le.step (Nat.le.step (Nat.le.step (Nat.le.step (Nat.le.step Nat.le.refl)))))))
  have hpos5 : 0 < 5 := nat_succ_le_succ (nat_zero_le 4)
  have hT2 := T2_diagonal_gershgorin_qsi_contraction
    witnessW_evade witnessDelta witnessQuench_full witnessK_hill
    hG hpos5 hpos5 hpos5 hpos5
  have hzero : iterHill witnessW_evade witnessDelta witnessQuench_full witnessK_hill
      (infNorm (basis4 Ch.c2 5)) (basis4 Ch.c2 5) = Vec4.zero :=
    (hT2.2.1 (basis4 Ch.c2 5)).2
  rw [basis4_infNorm Ch.c2 5] at hzero
  exact And.intro hT1.1 (And.intro hT1.2.2.1 hzero)

end MultiChannelQSIContraction
