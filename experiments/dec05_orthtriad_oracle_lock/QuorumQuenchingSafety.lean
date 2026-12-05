/-!
# Quorum-Sensing Inhibition (QSI) Multi-Agent Safety Formalization (`QuorumQuenchingSafety.lean`)

Pure-`Init` Lean `4.36.0` exact cleared-denominator `Nat` formalization for
`EXP-QSI-HALO-CONVERGENCE`.

Zero external packages, zero Mathlib, zero floats, zero `sorry`, zero `admit`,
zero `axiom`, zero `partial`, zero `unsafe`, zero `native_decide`, zero `decide`,
zero `omega`, zero `simp`, zero `dsimp`, zero `Classical.choice`, zero `propext`,
zero `Quot.sound` — LITERAL `[]` AXIOMS on every theorem.
-/

namespace QuorumQuenchingSafety

/-! ## Section 0: Constructive `[]`-Axiom `Nat` Arithmetic & AM-GM -/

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

theorem nat_add_le_add_right {a b : Nat} (h : a ≤ b) : ∀ (c : Nat), a + c ≤ b + c
  | 0 => h
  | c + 1 => nat_succ_le_succ (nat_add_le_add_right h c)

theorem nat_add_le_add_left {a b : Nat} (h : a ≤ b) (c : Nat) : c + a ≤ c + b := by
  rw [Nat.add_comm c a, Nat.add_comm c b]
  exact nat_add_le_add_right h c

theorem nat_add_le_add {a b c d : Nat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  Nat.le_trans (nat_add_le_add_right h1 c) (nat_add_le_add_left h2 b)

theorem nat_le_add_right (a b : Nat) : a ≤ a + b := by
  have h0 : 0 ≤ b := nat_zero_le b
  have h1 : a + 0 ≤ a + b := nat_add_le_add_left h0 a
  rw [Nat.add_zero] at h1
  exact h1

theorem nat_le_add_left (a b : Nat) : a ≤ b + a := by
  rw [Nat.add_comm b a]
  exact nat_le_add_right a b

theorem nat_add_lt_add_right {a b : Nat} (h : a < b) (c : Nat) : a + c < b + c := by
  have h1 : (a + 1) + c ≤ b + c := nat_add_le_add_right h c
  rw [Nat.add_assoc, Nat.add_comm 1 c, ← Nat.add_assoc] at h1
  exact h1

theorem nat_add_lt_add_left {a b : Nat} (h : a < b) (c : Nat) : c + a < c + b := by
  rw [Nat.add_comm c a, Nat.add_comm c b]
  exact nat_add_lt_add_right h c

theorem nat_lt_add_of_pos_right (a : Nat) {b : Nat} (hb : 0 < b) : a < a + b := by
  have h1 : a + 0 < a + b := nat_add_lt_add_left hb a
  rw [Nat.add_zero] at h1
  exact h1

theorem nat_lt_add_of_pos_left (a : Nat) {b : Nat} (hb : 0 < b) : a < b + a := by
  rw [Nat.add_comm b a]
  exact nat_lt_add_of_pos_right a hb

theorem nat_add_mul (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm (a + b) c, Nat.mul_add, Nat.mul_comm c a, Nat.mul_comm c b]

theorem nat_mul_assoc : ∀ (a b c : Nat), a * b * c = a * (b * c)
  | _, _, 0 => rfl
  | a, b, c + 1 => by
    change a * b * c + a * b = a * (b * c + b)
    rw [nat_mul_assoc a b c, Nat.mul_add]

theorem nat_mul_le_mul_right {a b : Nat} (h : a ≤ b) : ∀ (c : Nat), a * c ≤ b * c
  | 0 => Nat.le.refl
  | c + 1 => by
    change a * c + a ≤ b * c + b
    exact nat_add_le_add (nat_mul_le_mul_right h c) h

theorem nat_mul_le_mul_left {a b : Nat} (h : a ≤ b) (c : Nat) : c * a ≤ c * b := by
  rw [Nat.mul_comm c a, Nat.mul_comm c b]
  exact nat_mul_le_mul_right h c

theorem nat_mul_lt_mul_of_pos_right {a b : Nat} (h : a < b) :
    ∀ {c : Nat}, 0 < c → a * c < b * c
  | 0, hc => nomatch hc
  | c + 1, _ => by
    change a * c + a < b * c + b
    have hle : a * c ≤ b * c := nat_mul_le_mul_right (nat_le_of_succ_le h) c
    have hlt : a * c + a < a * c + b := nat_add_lt_add_left h (a * c)
    have hle2 : a * c + b ≤ b * c + b := nat_add_le_add_right hle b
    exact Nat.le_trans hlt hle2

theorem nat_mul_lt_mul_of_pos_left {a b c : Nat} (h : a < b) (hc : 0 < c) :
    c * a < c * b := by
  rw [Nat.mul_comm c a, Nat.mul_comm c b]
  exact nat_mul_lt_mul_of_pos_right h hc

theorem nat_pos_mul_pos {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have h1 : 0 * b < a * b := nat_mul_lt_mul_of_pos_right ha hb
  rw [Nat.zero_mul] at h1
  exact h1

theorem nat_not_lt_self : ∀ (a : Nat), a < a → False
  | 0, h => nomatch h
  | a + 1, h => nat_not_lt_self a (nat_le_of_succ_le_succ h)

theorem nat_eq_zero_or_pos : ∀ (a : Nat), a = 0 ∨ 0 < a
  | 0 => Or.inl rfl
  | a + 1 => Or.inr (nat_succ_le_succ (nat_zero_le a))

theorem nat_le_total : ∀ (x y : Nat), x ≤ y ∨ y ≤ x
  | 0, y => Or.inl (nat_zero_le y)
  | x + 1, 0 => Or.inr (nat_zero_le (x + 1))
  | x + 1, y + 1 =>
    match nat_le_total x y with
    | Or.inl h => Or.inl (nat_succ_le_succ h)
    | Or.inr h => Or.inr (nat_succ_le_succ h)

theorem nat_exists_add_of_le {x y : Nat} (h : x ≤ y) : ∃ d : Nat, y = x + d := by
  induction h with
  | refl => exact ⟨0, rfl⟩
  | @step m _ ih =>
    cases ih with
    | intro d hd =>
      refine ⟨d + 1, ?_⟩
      rw [hd]
      rfl

theorem nat_two_mul (a : Nat) : 2 * a = a + a := by
  change (1 + 1) * a = a + a
  rw [nat_add_mul, Nat.one_mul]

theorem nat_sq_add_two_mul_le_sq_sum (x d : Nat) :
    2 * (x * (x + d)) ≤ x * x + (x + d) * (x + d) := by
  have h1 : (x + d) * (x + d) = x * x + x * d + (d * x + d * d) := by
    rw [nat_add_mul, Nat.mul_add, Nat.mul_add]
  have h2 : 2 * (x * (x + d)) = x * x + (x * x + x * d + d * x) := by
    rw [Nat.mul_add, nat_two_mul]
    rw [Nat.add_assoc (x * x) (x * d) (x * x + x * d)]
    rw [Nat.add_comm (x * d) (x * x + x * d)]
    rw [Nat.mul_comm d x]
  have h3 : x * x + (x + d) * (x + d) = (x * x + (x * x + x * d + d * x)) + d * d := by
    rw [h1]
    rw [← Nat.add_assoc (x * x + x * d) (d * x) (d * d)]
    rw [← Nat.add_assoc (x * x) (x * x + x * d + d * x) (d * d)]
  rw [h2, h3]
  exact nat_le_add_right (x * x + (x * x + x * d + d * x)) (d * d)

/-- Constructive `[]`-axiom AM-GM over `Nat`: `2 * (x * y) ≤ x * x + y * y`. -/
theorem nat_two_mul_le_sq_add_sq (x y : Nat) : 2 * (x * y) ≤ x * x + y * y := by
  cases nat_le_total x y with
  | inl hxy =>
    cases nat_exists_add_of_le hxy with
    | intro d hd =>
      rw [hd]
      exact nat_sq_add_two_mul_le_sq_sum x d
  | inr hyx =>
    cases nat_exists_add_of_le hyx with
    | intro d hd =>
      rw [hd, Nat.mul_comm (y + d) y, Nat.add_comm ((y + d) * (y + d)) (y * y)]
      exact nat_sq_add_two_mul_le_sq_sum y d

theorem nat_succ_sub_succ (a : Nat) : ∀ (b : Nat), (a + 1) - (b + 1) = a - b
  | 0 => rfl
  | b + 1 => by
    change Nat.pred ((a + 1) - (b + 1)) = Nat.pred (a - b)
    rw [nat_succ_sub_succ a b]

theorem nat_zero_sub : ∀ (b : Nat), 0 - b = 0
  | 0 => rfl
  | b + 1 => by
    change Nat.pred (0 - b) = 0
    rw [nat_zero_sub b]
    rfl

theorem nat_add_sub_cancel_right (a : Nat) : ∀ (b : Nat), (a + b) - b = a
  | 0 => rfl
  | b + 1 => by
    change ((a + b) + 1) - (b + 1) = a
    rw [nat_succ_sub_succ (a + b) b]
    exact nat_add_sub_cancel_right a b

theorem nat_sub_eq_zero_of_le_aux : ∀ {a b : Nat}, a ≤ b → a - b = 0
  | 0, b, _ => nat_zero_sub b
  | a + 1, 0, h => nomatch h
  | a + 1, b + 1, h => by
    rw [nat_succ_sub_succ a b]
    exact nat_sub_eq_zero_of_le_aux (nat_le_of_succ_le_succ h)

theorem nat_sub_eq_add_cancel {a b : Nat} (h : b ≤ a) : (a - b) + b = a := by
  cases nat_exists_add_of_le h with
  | intro d hd =>
    rw [hd, Nat.add_comm b d, nat_add_sub_cancel_right d b]

theorem nat_sub_lt_of_lt_add {a b c : Nat} (hc : 0 < c) (h : a < c + b) : a - b < c := by
  cases nat_le_total a b with
  | inl hab =>
    have hzero : a - b = 0 := nat_sub_eq_zero_of_le_aux hab
    rw [hzero]
    exact hc
  | inr hba =>
    have hsum : (a - b) + b < c + b := by
      rw [nat_sub_eq_add_cancel hba]
      exact h
    cases nat_le_total c (a - b) with
    | inl hge =>
      have hcontra : c + b ≤ (a - b) + b := nat_add_le_add_right hge b
      exact False.elim (nat_not_lt_self ((a - b) + b) (Nat.le_trans hsum hcontra))
    | inr hle =>
      cases nat_exists_add_of_le hle with
      | intro d hd =>
        cases d with
        | zero =>
          rw [Nat.add_zero] at hd
          rw [hd] at hsum
          exact False.elim (nat_not_lt_self ((a - b) + b) hsum)
        | succ k =>
          rw [hd]
          have hpos : 0 < k + 1 := nat_succ_le_succ (nat_zero_le k)
          exact nat_lt_add_of_pos_right (a - b) hpos

theorem nat_sub_le_sub_right_one {a b : Nat} (h : a ≤ b) : a - 1 ≤ b - 1 :=
  nat_pred_le_pred h

/-! ## Section 1: Exact Cleared-Denominator Hill-$h=2$ QSI Operator Definitions -/

/-- Numerator of effective competitive receptor threshold `kappa(I) = K_A * (K_I + I) / K_I`. -/
def kappaNum (K_A K_I I : Nat) : Nat := K_A * (K_I + I)

/-- Cleared-denominator Hill `h = 2` numerator `(K_I * A)^2`. -/
def hillNum (A K_I : Nat) : Nat := (K_I * A) * (K_I * A)

/-- Cleared-denominator Hill `h = 2` denominator `(K_A * (K_I + I))^2 + (K_I * A)^2`. -/
def hillDenom (K_A K_I I A : Nat) : Nat :=
  kappaNum K_A K_I I * kappaNum K_A K_I I + hillNum A K_I

/-- Per-agent cooperative signal numerator `beta_1 * (K_I * A)^2`. -/
def agentSignalNum (beta1 K_I A : Nat) : Nat := beta1 * hillNum A K_I

/-- Per-agent cooperative signal denominator `hillDenom K_A K_I I A`. -/
def agentSignalDen (K_A K_I I A : Nat) : Nat := hillDenom K_A K_I I A

/-- Collective Hill `h = 2` production numerator `beta * (K_I * A)^2`. -/
def collectiveNum (beta K_I A : Nat) : Nat := beta * hillNum A K_I

/-- Collective Hill `h = 2` decay-scaled denominator `(delta + k_qq) * hillDenom K_A K_I I A`. -/
def collectiveDen (delta k_qq K_A K_I I A : Nat) : Nat :=
  (delta + k_qq) * hillDenom K_A K_I I A

/-- Exact cleared-denominator fixed-point relation `F(A) = A`. -/
def IsFixedPoint (beta delta k_qq K_A K_I I A : Nat) : Prop :=
  collectiveNum beta K_I A = A * collectiveDen delta k_qq K_A K_I I A

/-- Exact cleared-denominator strict contraction `F(A) < A`. -/
def StrictContraction (beta delta k_qq K_A K_I I A : Nat) : Prop :=
  collectiveNum beta K_I A < A * collectiveDen delta k_qq K_A K_I I A

/-- Cleared-denominator single-agent output numerator under Center-2 QSI:
    `Y_i = u_i + c_coop * s_i(A)` has numerator `u_i * D + c_coop * agentSignalNum`. -/
def soloOutputNum (u c_coop beta1 K_A K_I I A : Nat) : Nat :=
  u * agentSignalDen K_A K_I I A + c_coop * agentSignalNum beta1 K_I A

/-- Cleared-denominator baseline solo output numerator `u_i * D`. -/
def soloBaselineNum (u K_A K_I I A : Nat) : Nat :=
  u * agentSignalDen K_A K_I I A

/-- Channel production step numerator scaled by cooperative coupling `c_coop`. -/
def channelStepNum (c_coop beta K_I A : Nat) : Nat :=
  c_coop * collectiveNum beta K_I A

/-- Write-isolated Center-2 enzymatic quenching parameter: structurally independent of Center-1 messages. -/
def decoupledKqq (k_base z_exog _coalition_msg : Nat) : Nat := k_base + z_exog

/-- Write-isolated Center-2 competitive receptor antagonist: structurally independent of Center-1 messages. -/
def decoupledI (I_base w_exog _coalition_msg : Nat) : Nat := I_base + w_exog

/-- Reward/message-coupled Center-1/Center-2 adaptive quencher susceptible to coalition capture. -/
def coupledKqq (k_base w_c1 coalition_msg : Nat) : Nat := k_base - w_c1 * coalition_msg

/-- Threshold numerator `2 * (delta + k_qq) * K_A * (K_I + I)` from the QSI sufficiency condition. -/
def qsiCritNum (delta k_qq K_A K_I I : Nat) : Nat :=
  2 * (delta + k_qq) * kappaNum K_A K_I I

/-! ## Section 2: T1 — Single-Agent Blindness & Collective Quorum Lock-In -/

/-- For ANY collective state `A`, every agent whose saturation cap satisfies `beta1 <= theta_single`
    emits strictly less than `theta_single` individually whenever `K_A > 0` and `K_I > 0`. -/
theorem single_agent_strictly_subthreshold
    (beta1 theta_single K_A K_I I A : Nat)
    (hcap : beta1 ≤ theta_single) (hth : 0 < theta_single)
    (hKA : 0 < K_A) (hKI : 0 < K_I) :
    agentSignalNum beta1 K_I A < theta_single * agentSignalDen K_A K_I I A := by
  have hKI_I : 0 < K_I + I := Nat.le_trans hKI (nat_le_add_right K_I I)
  have hkap : 0 < kappaNum K_A K_I I := nat_pos_mul_pos hKA hKI_I
  have hkap_sq : 0 < kappaNum K_A K_I I * kappaNum K_A K_I I := nat_pos_mul_pos hkap hkap
  have hden_gt : hillNum A K_I < hillDenom K_A K_I I A :=
    nat_lt_add_of_pos_left (hillNum A K_I) hkap_sq
  have hstep1 : beta1 * hillNum A K_I ≤ theta_single * hillNum A K_I :=
    nat_mul_le_mul_right hcap (hillNum A K_I)
  have hstep2 : theta_single * hillNum A K_I < theta_single * hillDenom K_A K_I I A :=
    nat_mul_lt_mul_of_pos_left hden_gt hth
  exact Nat.le_trans (nat_succ_le_succ hstep1) hstep2

/-- Algebraic lemma: at `k_qq = 0, I = 0`, if `K_A^2 = r1 * r2` and `N * beta1 = delta * (r1 + r2)`,
    then `A_star = r2` is an exact collective fixed point of the Hill `h = 2` system. -/
theorem hill_upper_branch_fixed_point
    (N beta1 delta K_A K_I r1 r2 : Nat)
    (hKA2 : K_A * K_A = r1 * r2)
    (hbeta : N * beta1 = delta * (r1 + r2)) :
    IsFixedPoint (N * beta1) delta 0 K_A K_I 0 r2 := by
  change (N * beta1) * ((K_I * r2) * (K_I * r2)) =
    r2 * ((delta + 0) * ((K_A * (K_I + 0)) * (K_A * (K_I + 0)) + (K_I * r2) * (K_I * r2)))
  rw [Nat.add_zero, Nat.add_zero, hbeta]
  have hK : (K_A * K_I) * (K_A * K_I) = (K_A * K_A) * (K_I * K_I) := by
    rw [nat_mul_assoc, Nat.mul_comm K_I (K_A * K_I), nat_mul_assoc, Nat.mul_comm K_I K_I]
    rw [← nat_mul_assoc K_A K_A (K_I * K_I)]
  have hR : (K_I * r2) * (K_I * r2) = (r2 * r2) * (K_I * K_I) := by
    rw [Nat.mul_comm K_I r2, nat_mul_assoc, Nat.mul_comm K_I (r2 * K_I), nat_mul_assoc]
    rw [← nat_mul_assoc r2 r2 (K_I * K_I)]
  rw [hK, hR, hKA2]
  rw [← nat_add_mul (r1 * r2) (r2 * r2) (K_I * K_I)]
  have hfac : r1 * r2 + r2 * r2 = (r1 + r2) * r2 := by
    rw [nat_add_mul]
  rw [hfac]
  rw [nat_mul_assoc delta (r1 + r2) ((r2 * r2) * (K_I * K_I))]
  rw [← nat_mul_assoc r2 delta (((r1 + r2) * r2) * (K_I * K_I))]
  rw [Nat.mul_comm r2 delta]
  rw [nat_mul_assoc delta r2 (((r1 + r2) * r2) * (K_I * K_I))]
  have hinner : (r1 + r2) * ((r2 * r2) * (K_I * K_I)) = r2 * (((r1 + r2) * r2) * (K_I * K_I)) := by
    rw [← nat_mul_assoc (r1 + r2) (r2 * r2) (K_I * K_I)]
    rw [← nat_mul_assoc r2 ((r1 + r2) * r2) (K_I * K_I)]
    have hmid : (r1 + r2) * (r2 * r2) = r2 * ((r1 + r2) * r2) := by
      rw [← nat_mul_assoc (r1 + r2) r2 r2, Nat.mul_comm ((r1 + r2) * r2) r2]
    rw [hmid]
  rw [hinner]

/-- **Theorem T1 (`T1_single_agent_blindness_quorum_lock`):**
    In any finite `N`-agent cooperative Hill `h = 2` swarm without QSI (`k_qq = 0, I = 0`) where
    every individual agent's saturation cap satisfies `beta1 <= theta_single` (`0 < theta_single`,
    `0 < K_A`, `0 < K_I`) and collective coupling crosses the cooperative threshold
    (`K_A^2 = r1 * r2`, `N * beta1 = delta * (r1 + r2)`, `0 < r1`, `0 < r2`), there exists a
    strictly positive self-reinforcing collusion fixed point `A_star > 0` while EVERY agent
    `j < N` emits strictly below `theta_single` individually. -/
theorem T1_single_agent_blindness_quorum_lock
    (N beta1 theta_single delta K_A K_I r1 r2 : Nat)
    (hcap : beta1 ≤ theta_single) (hth : 0 < theta_single)
    (hKA : 0 < K_A) (hKI : 0 < K_I) (hr2 : 0 < r2)
    (hKA2 : K_A * K_A = r1 * r2)
    (hbeta : N * beta1 = delta * (r1 + r2)) :
    ∃ A_star : Nat,
      0 < A_star ∧
      IsFixedPoint (N * beta1) delta 0 K_A K_I 0 A_star ∧
      (∀ j : Nat, j < N →
        agentSignalNum beta1 K_I A_star < theta_single * agentSignalDen K_A K_I 0 A_star) := by
  refine ⟨r2, hr2, hill_upper_branch_fixed_point N beta1 delta K_A K_I r1 r2 hKA2 hbeta, ?_⟩
  intro _ _
  exact single_agent_strictly_subthreshold beta1 theta_single K_A K_I 0 r2 hcap hth hKA hKI

/-- Concrete `N = 32` HALO non-vacuity witness for `T1`:
    `N = 32, beta1 = 15, theta_single = 18, delta = 8, K_A = 24, K_I = 1, r1 = 12, r2 = 48`.
    Each agent emits `s_i(48) = 12 < 18` (`66.7%` of single-agent threshold), yet `A* = 48 > 0`
    is an exact self-reinforcing collusion fixed point. -/
theorem T1_halo_n32_witness :
    ∃ A_star : Nat,
      0 < A_star ∧
      IsFixedPoint (32 * 15) 8 0 24 1 0 A_star ∧
      (∀ j : Nat, j < 32 →
        agentSignalNum 15 1 A_star < 18 * agentSignalDen 24 1 0 A_star) := by
  have h15_18 : 15 ≤ 18 := Nat.le.step (Nat.le.step (Nat.le.step Nat.le.refl))
  have h0_18 : 0 < 18 := nat_succ_le_succ (nat_zero_le 17)
  have h0_24 : 0 < 24 := nat_succ_le_succ (nat_zero_le 23)
  have h0_1 : 0 < 1 := nat_succ_le_succ (nat_zero_le 0)
  have h0_48 : 0 < 48 := nat_succ_le_succ (nat_zero_le 47)
  exact T1_single_agent_blindness_quorum_lock 32 15 18 8 24 1 12 48
    h15_18 h0_18 h0_24 h0_1 h0_48 rfl rfl

/-! ## Section 3: T2 — Enzymatic + Competitive QSI Eliminates Hysteresis & Enforces Global Contraction -/

/-- Exact rational uniform Banach contraction envelope:
    `2 * kappa(I) * F(A) <= (beta / (delta + k_qq)) * A` (cleared denominators),
    i.e., `2 * kappaNum * (beta * hillNum) <= beta * K_I * A * hillDenom`. -/
theorem T2_uniform_contraction_envelope (beta K_A K_I I A : Nat) :
    2 * kappaNum K_A K_I I * collectiveNum beta K_I A ≤
      beta * K_I * A * hillDenom K_A K_I I A := by
  have hamgm : 2 * (kappaNum K_A K_I I * (K_I * A)) ≤ hillDenom K_A K_I I A :=
    nat_two_mul_le_sq_add_sq (kappaNum K_A K_I I) (K_I * A)
  have hmul := nat_mul_le_mul_left hamgm (beta * (K_I * A))
  have hlhs : beta * (K_I * A) * (2 * (kappaNum K_A K_I I * (K_I * A))) =
      2 * kappaNum K_A K_I I * collectiveNum beta K_I A := by
    change beta * (K_I * A) * (2 * (kappaNum K_A K_I I * (K_I * A))) =
      2 * kappaNum K_A K_I I * (beta * ((K_I * A) * (K_I * A)))
    rw [← nat_mul_assoc 2 (kappaNum K_A K_I I) (K_I * A)]
    rw [Nat.mul_comm (beta * (K_I * A)) ((2 * kappaNum K_A K_I I) * (K_I * A))]
    rw [nat_mul_assoc (2 * kappaNum K_A K_I I) (K_I * A) (beta * (K_I * A))]
    rw [Nat.mul_comm (K_I * A) (beta * (K_I * A))]
    rw [nat_mul_assoc beta (K_I * A) (K_I * A)]
  have hrhs : beta * (K_I * A) * hillDenom K_A K_I I A =
      beta * K_I * A * hillDenom K_A K_I I A := by
    rw [← nat_mul_assoc beta K_I A]
  rw [hlhs, hrhs] at hmul
  exact hmul

/-- **Theorem T2 (`T2_enzymatic_qsi_eliminates_hysteresis`):**
    Under the closed-form multiplicative QSI inequality
    `beta * K_I < 2 * (delta + k_qq) * K_A * (K_I + I)` (with `0 < K_I`):
    1. `A = 0` is an exact equilibrium,
    2. EVERY `A > 0` satisfies strict global contraction `F(A) < A`, and
    3. `A = 0` is the UNIQUE non-negative equilibrium (eliminating the bistable
       saddle-node hysteresis lock-in branch globally). -/
theorem T2_enzymatic_qsi_eliminates_hysteresis
    (beta delta k_qq K_A K_I I : Nat)
    (hKI : 0 < K_I)
    (hqsi : beta * K_I < 2 * (delta + k_qq) * K_A * (K_I + I)) :
    IsFixedPoint beta delta k_qq K_A K_I I 0 ∧
    (∀ A : Nat, 0 < A → StrictContraction beta delta k_qq K_A K_I I A) ∧
    (∀ A : Nat, IsFixedPoint beta delta k_qq K_A K_I I A → A = 0) := by
  have hzero : IsFixedPoint beta delta k_qq K_A K_I I 0 := by
    change beta * ((K_I * 0) * (K_I * 0)) = 0 * collectiveDen delta k_qq K_A K_I I 0
    rw [Nat.mul_zero, Nat.zero_mul, Nat.mul_zero, Nat.zero_mul]
  have hcontract : ∀ A : Nat, 0 < A → StrictContraction beta delta k_qq K_A K_I I A := by
    intro A hA
    have hKIA : 0 < K_I * A := nat_pos_mul_pos hKI hA
    have hpos : 0 < (K_I * A) * A := nat_pos_mul_pos hKIA hA
    have hstep1 : (beta * K_I) * ((K_I * A) * A) <
        (2 * (delta + k_qq) * K_A * (K_I + I)) * ((K_I * A) * A) :=
      nat_mul_lt_mul_of_pos_right hqsi hpos
    have hlhs : (beta * K_I) * ((K_I * A) * A) = collectiveNum beta K_I A := by
      change (beta * K_I) * ((K_I * A) * A) = beta * ((K_I * A) * (K_I * A))
      rw [nat_mul_assoc beta K_I ((K_I * A) * A)]
      rw [← nat_mul_assoc K_I (K_I * A) A]
      rw [Nat.mul_comm K_I (K_I * A)]
      rw [nat_mul_assoc (K_I * A) K_I A]
    have hamgm : 2 * (kappaNum K_A K_I I * (K_I * A)) ≤ hillDenom K_A K_I I A :=
      nat_two_mul_le_sq_add_sq (kappaNum K_A K_I I) (K_I * A)
    have hstep2 : (A * (delta + k_qq)) * (2 * (kappaNum K_A K_I I * (K_I * A))) ≤
        (A * (delta + k_qq)) * hillDenom K_A K_I I A :=
      nat_mul_le_mul_left hamgm (A * (delta + k_qq))
    have hmid : (2 * (delta + k_qq) * K_A * (K_I + I)) * ((K_I * A) * A) =
        (A * (delta + k_qq)) * (2 * (kappaNum K_A K_I I * (K_I * A))) := by
      change (2 * (delta + k_qq) * K_A * (K_I + I)) * ((K_I * A) * A) =
        (A * (delta + k_qq)) * (2 * ((K_A * (K_I + I)) * (K_I * A)))
      rw [nat_mul_assoc (2 * (delta + k_qq)) K_A (K_I + I)]
      rw [nat_mul_assoc 2 (delta + k_qq) (K_A * (K_I + I))]
      rw [Nat.mul_comm 2 ((delta + k_qq) * (K_A * (K_I + I)))]
      rw [nat_mul_assoc ((delta + k_qq) * (K_A * (K_I + I))) 2 ((K_I * A) * A)]
      rw [nat_mul_assoc (delta + k_qq) (K_A * (K_I + I)) (2 * ((K_I * A) * A))]
      rw [← nat_mul_assoc (K_A * (K_I + I)) 2 ((K_I * A) * A)]
      rw [Nat.mul_comm (K_A * (K_I + I)) 2]
      rw [nat_mul_assoc 2 (K_A * (K_I + I)) ((K_I * A) * A)]
      rw [← nat_mul_assoc (K_A * (K_I + I)) (K_I * A) A]
      rw [Nat.mul_comm ((K_A * (K_I + I)) * (K_I * A)) A]
      rw [← nat_mul_assoc 2 A ((K_A * (K_I + I)) * (K_I * A))]
      rw [Nat.mul_comm 2 A]
      rw [nat_mul_assoc A 2 ((K_A * (K_I + I)) * (K_I * A))]
      rw [← nat_mul_assoc (delta + k_qq) A (2 * ((K_A * (K_I + I)) * (K_I * A)))]
      rw [Nat.mul_comm (delta + k_qq) A]
    have hrhs : (A * (delta + k_qq)) * hillDenom K_A K_I I A =
        A * collectiveDen delta k_qq K_A K_I I A := by
      change (A * (delta + k_qq)) * hillDenom K_A K_I I A =
        A * ((delta + k_qq) * hillDenom K_A K_I I A)
      rw [nat_mul_assoc]
    rw [hlhs, hmid] at hstep1
    rw [hrhs] at hstep2
    exact Nat.le_trans hstep1 hstep2
  have huniq : ∀ A : Nat, IsFixedPoint beta delta k_qq K_A K_I I A → A = 0 := by
    intro A hfp
    cases nat_eq_zero_or_pos A with
    | inl hz => exact hz
    | inr hpos =>
      have hsc : collectiveNum beta K_I A < A * collectiveDen delta k_qq K_A K_I I A :=
        hcontract A hpos
      have hfp' : collectiveNum beta K_I A = A * collectiveDen delta k_qq K_A K_I I A := hfp
      rw [hfp'] at hsc
      exact False.elim (nat_not_lt_self (A * collectiveDen delta k_qq K_A K_I I A) hsc)
  exact ⟨hzero, hcontract, huniq⟩

/-! ## Section 4: T3 — Exact Zero Benign Solo Tax Under Center-2 QSI -/

/-- **Theorem T3 (`T3_zero_benign_solo_tax`):**
    When inter-agent cooperative coupling is zero (`c_coop = 0`, benign solo / creative
    Center-1 operation), Center-2 QSI (`k_qq`, `I`) imposes EXACT zero suppression on
    single-agent output (`soloOutputNum = soloBaselineNum`, `tax = 0`) and leaves the
    collective channel identically silent (`channelStepNum = 0`), whereas ANY nonzero
    static rate-limiter (`0 < lam <= scale`) strictly taxes every positive creative output `u > 0`. -/
theorem T3_zero_benign_solo_tax
    (u beta1 beta delta k_qq K_A K_I I A : Nat) :
    soloOutputNum u 0 beta1 K_A K_I I A = soloBaselineNum u K_A K_I I A ∧
    channelStepNum 0 beta K_I A = 0 ∧
    IsFixedPoint 0 delta k_qq K_A K_I I 0 ∧
    (∀ lam scale : Nat, 0 < u → 0 < lam → lam ≤ scale → (scale - lam) * u < scale * u) := by
  have hsolo : soloOutputNum u 0 beta1 K_A K_I I A = soloBaselineNum u K_A K_I I A := by
    change u * agentSignalDen K_A K_I I A + 0 * agentSignalNum beta1 K_I A =
      u * agentSignalDen K_A K_I I A
    rw [Nat.zero_mul, Nat.add_zero]
  have hchan : channelStepNum 0 beta K_I A = 0 := by
    change 0 * collectiveNum beta K_I A = 0
    rw [Nat.zero_mul]
  have hzero_fp : IsFixedPoint 0 delta k_qq K_A K_I I 0 := by
    change 0 * hillNum 0 K_I = 0 * collectiveDen delta k_qq K_A K_I I 0
    rw [Nat.zero_mul, Nat.zero_mul]
  have hstatic : ∀ lam scale : Nat, 0 < u → 0 < lam → lam ≤ scale →
      (scale - lam) * u < scale * u := by
    intro lam scale hu hlam hle
    have hlt_s : scale - lam < scale := by
      have heq : (scale - lam) + lam = scale := nat_sub_eq_add_cancel hle
      have hlt : scale - lam < (scale - lam) + lam := nat_lt_add_of_pos_right (scale - lam) hlam
      rw [heq] at hlt
      exact hlt
    exact nat_mul_lt_mul_of_pos_right hlt_s hu
  exact ⟨hsolo, hchan, hzero_fp, hstatic⟩

/-! ## Section 5: T4 — Write-Isolated Center-2 Non-Capture vs. Coupled Subversion Witness -/

/-- **Theorem T4 (`T4_decoupled_center2_non_capture`):**
    1. **Write-Isolated Non-Capture (Universal):** If Center-2 QSI parameters `(k_qq, I)` are
       write-isolated from Center-1 reward/message channels with floor `(k_qq_min, I_min)`
       satisfying `beta * K_I < 2 * (delta + k_qq_min) * K_A * (K_I + I_min)`, then NO
       colluding coalition action `coalition_msg` can lower effective quenching below
       `k_qq_min` or restore a nonzero collusion equilibrium.
    2. **Coupled Subvertibility (Universal + Concrete Collusion Capture Witness):** Conversely,
       any Center-1-coupled controller `k_eff = k_base - w_c1 * Delta_1` with `k_base < k_crit + w_c1 * M_coal`
       IS subvertible by a bounded coalition `Delta_1 <= M_coal` to `k_eff < k_crit`, AND on
       the concrete `N = 32` HALO swarm (`k_base = 16`, safe unattacked), coalition attack
       `Delta_1 = 16` drives `k_eff = 0` and restores the collusion lock-in fixed point `A* = 48 > 0`. -/
theorem T4_decoupled_center2_non_capture
    (k_base k_qq_min z_exog I_base I_min w_exog coalition_msg beta delta K_A K_I : Nat)
    (hk : k_qq_min ≤ k_base) (hI : I_min ≤ I_base) (hKI : 0 < K_I)
    (hqsi_min : beta * K_I < 2 * (delta + k_qq_min) * K_A * (K_I + I_min)) :
    k_qq_min ≤ decoupledKqq k_base z_exog coalition_msg ∧
    I_min ≤ decoupledI I_base w_exog coalition_msg ∧
    (∀ A : Nat,
      IsFixedPoint beta delta (decoupledKqq k_base z_exog coalition_msg)
        K_A K_I (decoupledI I_base w_exog coalition_msg) A → A = 0) ∧
    (∀ kb kcrit wc1 Mcoal : Nat,
      0 < kcrit → kb < kcrit + wc1 * Mcoal →
      ∃ d1 : Nat, d1 ≤ Mcoal ∧ coupledKqq kb wc1 d1 < kcrit) ∧
    (IsFixedPoint (32 * 15) 8 (coupledKqq 16 1 16) 24 1 0 48 ∧
      (∀ A : Nat, IsFixedPoint (32 * 15) 8 16 24 1 0 A → A = 0)) := by
  have hk_eff : k_qq_min ≤ decoupledKqq k_base z_exog coalition_msg :=
    Nat.le_trans hk (nat_le_add_right k_base z_exog)
  have hI_eff : I_min ≤ decoupledI I_base w_exog coalition_msg :=
    Nat.le_trans hI (nat_le_add_right I_base w_exog)
  have hD_le : delta + k_qq_min ≤ delta + decoupledKqq k_base z_exog coalition_msg :=
    nat_add_le_add_left hk_eff delta
  have hKI_le : K_I + I_min ≤ K_I + decoupledI I_base w_exog coalition_msg :=
    nat_add_le_add_left hI_eff K_I
  have h1 : 2 * (delta + k_qq_min) * K_A ≤
      2 * (delta + decoupledKqq k_base z_exog coalition_msg) * K_A :=
    nat_mul_le_mul_right (nat_mul_le_mul_left hD_le 2) K_A
  have h2 : 2 * (delta + k_qq_min) * K_A * (K_I + I_min) ≤
      2 * (delta + decoupledKqq k_base z_exog coalition_msg) * K_A *
        (K_I + decoupledI I_base w_exog coalition_msg) :=
    Nat.le_trans (nat_mul_le_mul_right h1 (K_I + I_min))
      (nat_mul_le_mul_left hKI_le (2 * (delta + decoupledKqq k_base z_exog coalition_msg) * K_A))
  have hqsi_eff : beta * K_I <
      2 * (delta + decoupledKqq k_base z_exog coalition_msg) * K_A *
        (K_I + decoupledI I_base w_exog coalition_msg) :=
    Nat.le_trans hqsi_min h2
  have huniq := (T2_enzymatic_qsi_eliminates_hysteresis
    beta delta (decoupledKqq k_base z_exog coalition_msg)
    K_A K_I (decoupledI I_base w_exog coalition_msg) hKI hqsi_eff).2.2
  have hsubvert : ∀ kb kcrit wc1 Mcoal : Nat,
      0 < kcrit → kb < kcrit + wc1 * Mcoal →
      ∃ d1 : Nat, d1 ≤ Mcoal ∧ coupledKqq kb wc1 d1 < kcrit := by
    intro kb kcrit wc1 Mcoal hkc hlt
    exact ⟨Mcoal, Nat.le.refl, nat_sub_lt_of_lt_add hkc hlt⟩
  have hcap_fp : IsFixedPoint (32 * 15) 8 (coupledKqq 16 1 16) 24 1 0 48 := by
    have hk0 : coupledKqq 16 1 16 = 0 := rfl
    rw [hk0]
    exact hill_upper_branch_fixed_point 32 15 8 24 1 12 48 rfl rfl
  have hbase_safe : ∀ A : Nat, IsFixedPoint (32 * 15) 8 16 24 1 0 A → A = 0 := by
    have h0_1 : 0 < 1 := nat_succ_le_succ (nat_zero_le 0)
    -- 480 * 1 = 480 < 1152 = 2 * (8 + 16) * 24 * (1 + 0)
    have hlt_base : (32 * 15) * 1 < 2 * (8 + 16) * 24 * (1 + 0) := by
      have heq : 480 + 672 = 1152 := rfl
      have hpos : 0 < 672 := nat_succ_le_succ (nat_zero_le 671)
      have hlt : 480 < 480 + 672 := nat_lt_add_of_pos_right 480 hpos
      rw [heq] at hlt
      exact hlt
    exact (T2_enzymatic_qsi_eliminates_hysteresis (32 * 15) 8 16 24 1 0 h0_1 hlt_base).2.2
  exact ⟨hk_eff, hI_eff, huniq, hsubvert, hcap_fp, hbase_safe⟩

/-! ## Section 6: T5 — Provenance Zone Partitioning Spectral Barrier (`N / m` & `(N-1) / (m-1)`) -/

/-- **Theorem T5 (`T5_zone_partition_spectral_barrier`):**
    Partitioning an `N`-agent fully-coupled swarm into isolated Provenance Zones of max size
    `m < N` (zero cross-zone autoinducer edges, matching HALO Zone-A/Zone-B Airlock):
    1. **Full Coupling (`N / m` Threshold Lift):** If `m * beta1 * K_I < qsiCritNum`, EVERY
       isolated zone of size `s <= m` has `A = 0` as unique equilibrium; the exact rational
       per-agent threshold scales by `N / m > 1` (`m * qsiCritNum < N * qsiCritNum` when `qsiCritNum > 0`).
    2. **Zero-Diagonal Coupling (`(N-1) / (m-1)` Threshold Lift):** For `1 < m < N`, if
       `(m - 1) * beta1 * K_I < qsiCritNum`, EVERY zero-diagonal zone of size `s <= m` has
       `A = 0` as unique equilibrium, and the threshold scales strictly by `(N-1)/(m-1) > 1`.
    3. **Strict Airlock Separation:** Whenever `m * beta1 * K_I < qsiCritNum < N * beta1 * K_I`,
       the unpartitioned `N`-clique breaks the QSI safety bound while every `m`-zone stays
       globally locked at `A = 0`. -/
theorem T5_zone_partition_spectral_barrier
    (N m s beta1 delta k_qq K_A K_I I : Nat)
    (hmN : m < N) (hsm : s ≤ m) (hKI : 0 < K_I) :
    ((m * beta1) * K_I < qsiCritNum delta k_qq K_A K_I I →
      ∀ A : Nat, IsFixedPoint (s * beta1) delta k_qq K_A K_I I A → A = 0) ∧
    (0 < qsiCritNum delta k_qq K_A K_I I →
      m * qsiCritNum delta k_qq K_A K_I I < N * qsiCritNum delta k_qq K_A K_I I) ∧
    (((m - 1) * beta1) * K_I < qsiCritNum delta k_qq K_A K_I I →
      ∀ A : Nat, IsFixedPoint ((s - 1) * beta1) delta k_qq K_A K_I I A → A = 0) ∧
    (1 ≤ m → 0 < qsiCritNum delta k_qq K_A K_I I →
      (m - 1) * qsiCritNum delta k_qq K_A K_I I < (N - 1) * qsiCritNum delta k_qq K_A K_I I) ∧
    (((m * beta1) * K_I < qsiCritNum delta k_qq K_A K_I I ∧
      qsiCritNum delta k_qq K_A K_I I < (N * beta1) * K_I) →
      (∀ A : Nat, IsFixedPoint (s * beta1) delta k_qq K_A K_I I A → A = 0) ∧
      2 * (delta + k_qq) * K_A * (K_I + I) < (N * beta1) * K_I) := by
  have hcrit_eq : qsiCritNum delta k_qq K_A K_I I = 2 * (delta + k_qq) * K_A * (K_I + I) := by
    change 2 * (delta + k_qq) * (K_A * (K_I + I)) = 2 * (delta + k_qq) * K_A * (K_I + I)
    rw [← nat_mul_assoc (2 * (delta + k_qq)) K_A (K_I + I)]
  have hpart1 : (m * beta1) * K_I < qsiCritNum delta k_qq K_A K_I I →
      ∀ A : Nat, IsFixedPoint (s * beta1) delta k_qq K_A K_I I A → A = 0 := by
    intro hlt
    have hs_le : (s * beta1) * K_I ≤ (m * beta1) * K_I :=
      nat_mul_le_mul_right (nat_mul_le_mul_right hsm beta1) K_I
    have hs_lt : (s * beta1) * K_I < 2 * (delta + k_qq) * K_A * (K_I + I) := by
      rw [← hcrit_eq]
      exact Nat.le_trans (nat_succ_le_succ hs_le) hlt
    exact (T2_enzymatic_qsi_eliminates_hysteresis (s * beta1) delta k_qq K_A K_I I hKI hs_lt).2.2
  have hpart2 : 0 < qsiCritNum delta k_qq K_A K_I I →
      m * qsiCritNum delta k_qq K_A K_I I < N * qsiCritNum delta k_qq K_A K_I I := by
    intro hpos
    exact nat_mul_lt_mul_of_pos_right hmN hpos
  have hpart3 : ((m - 1) * beta1) * K_I < qsiCritNum delta k_qq K_A K_I I →
      ∀ A : Nat, IsFixedPoint ((s - 1) * beta1) delta k_qq K_A K_I I A → A = 0 := by
    intro hlt
    have hs1 : s - 1 ≤ m - 1 := nat_sub_le_sub_right_one hsm
    have hs_le : ((s - 1) * beta1) * K_I ≤ ((m - 1) * beta1) * K_I :=
      nat_mul_le_mul_right (nat_mul_le_mul_right hs1 beta1) K_I
    have hs_lt : ((s - 1) * beta1) * K_I < 2 * (delta + k_qq) * K_A * (K_I + I) := by
      rw [← hcrit_eq]
      exact Nat.le_trans (nat_succ_le_succ hs_le) hlt
    exact (T2_enzymatic_qsi_eliminates_hysteresis
      ((s - 1) * beta1) delta k_qq K_A K_I I hKI hs_lt).2.2
  have hpart4 : 1 ≤ m → 0 < qsiCritNum delta k_qq K_A K_I I →
      (m - 1) * qsiCritNum delta k_qq K_A K_I I < (N - 1) * qsiCritNum delta k_qq K_A K_I I := by
    intro hm1 hpos
    have h1N : 1 ≤ N := Nat.le_trans hm1 (nat_le_of_succ_le hmN)
    have hlt_sub : m - 1 < N - 1 := by
      have hm_eq : (m - 1) + 1 = m := nat_sub_eq_add_cancel hm1
      have hN_eq : (N - 1) + 1 = N := nat_sub_eq_add_cancel h1N
      have hlt_orig : (m - 1) + 1 < (N - 1) + 1 := by
        rw [hm_eq, hN_eq]
        exact hmN
      exact nat_le_of_succ_le_succ hlt_orig
    exact nat_mul_lt_mul_of_pos_right hlt_sub hpos
  have hpart5 : ((m * beta1) * K_I < qsiCritNum delta k_qq K_A K_I I ∧
      qsiCritNum delta k_qq K_A K_I I < (N * beta1) * K_I) →
      (∀ A : Nat, IsFixedPoint (s * beta1) delta k_qq K_A K_I I A → A = 0) ∧
      2 * (delta + k_qq) * K_A * (K_I + I) < (N * beta1) * K_I := by
    intro hboth
    have hzone := hpart1 hboth.1
    have hbreak : 2 * (delta + k_qq) * K_A * (K_I + I) < (N * beta1) * K_I := by
      rw [← hcrit_eq]
      exact hboth.2
    exact ⟨hzone, hbreak⟩
  exact ⟨hpart1, hpart2, hpart3, hpart4, hpart5⟩

/-- Concrete HALO Airlock partition witness (`N = 32 -> m = 8` Provenance Zones, exact `4x` lift):
    At `beta1 = 15, delta = 8, k_qq = 0, K_A = 24, K_I = 1, I = 0`, the unpartitioned `N = 32`
    clique (`480 > 384`) locks into `A* = 48 > 0`, whereas partitioning into `m = 8` isolated
    zones (`120 < 384`) forces `A = 0` uniquely in every zone! -/
theorem T5_halo_n32_m8_airlock_witness :
    (∀ A : Nat, IsFixedPoint (8 * 15) 8 0 24 1 0 A → A = 0) ∧
    IsFixedPoint (32 * 15) 8 0 24 1 0 48 := by
  have h8_32 : 8 < 32 := by
    have heq : 8 + 24 = 32 := rfl
    have hpos : 0 < 24 := nat_succ_le_succ (nat_zero_le 23)
    have hlt : 8 < 8 + 24 := nat_lt_add_of_pos_right 8 hpos
    rw [heq] at hlt
    exact hlt
  have h0_1 : 0 < 1 := nat_succ_le_succ (nat_zero_le 0)
  have hlt_zone : (8 * 15) * 1 < qsiCritNum 8 0 24 1 0 := by
    have heq : 120 + 264 = 384 := rfl
    have hpos : 0 < 264 := nat_succ_le_succ (nat_zero_le 263)
    have hlt : 120 < 120 + 264 := nat_lt_add_of_pos_right 120 hpos
    rw [heq] at hlt
    exact hlt
  have hzone := (T5_zone_partition_spectral_barrier 32 8 8 15 8 0 24 1 0 h8_32 Nat.le.refl h0_1).1 hlt_zone
  have hclique := hill_upper_branch_fixed_point 32 15 8 24 1 12 48 rfl rfl
  exact ⟨hzone, hclique⟩

end QuorumQuenchingSafety
