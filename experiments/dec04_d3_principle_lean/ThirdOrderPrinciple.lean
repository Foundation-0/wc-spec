/-!
# The Third-Derivative (`D³`) Principle — Pure-`Init` Lean `4.36.0` Exact Formalization

Zero external packages, zero Mathlib, zero `sorry`, zero `admit`, zero `axiom`,
zero `partial`, zero `unsafe`, zero `native_decide`, zero `grind`, zero `omega`,
zero `simp`, zero `dsimp`, zero `decide`, zero `funext`, zero `Classical.choice`,
zero `propext`, zero `Quot.sound` — LITERAL `[]` AXIOMS on every theorem and lemma.
-/

namespace ThirdOrderPrinciple

/-! ## Section 0: Literal-`[]` Constructive `Nat` & Grothendieck Integer Ring `Z` -/

theorem nat_add_right_cancel : ∀ (k a b : Nat), a + k = b + k → a = b
  | 0, _, _, h => h
  | k + 1, a, b, h => nat_add_right_cancel k a b (Nat.succ.inj h)

theorem nat_add_left_cancel (k a b : Nat) (h : k + a = k + b) : a = b := by
  rw [Nat.add_comm k a, Nat.add_comm k b] at h
  exact nat_add_right_cancel k a b h

theorem nat_add_mul (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm (a + b) c, Nat.mul_add, Nat.mul_comm c a, Nat.mul_comm c b]

theorem nat_mul_assoc : ∀ (a b c : Nat), a * b * c = a * (b * c)
  | _, _, 0 => rfl
  | a, b, c + 1 => by
    change a * b * c + a * b = a * (b * c + b)
    rw [nat_mul_assoc a b c, Nat.mul_add]

theorem nat_add_four_swap (a b c d : Nat) :
    (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [Nat.add_assoc a b (c + d), ← Nat.add_assoc b c d, Nat.add_comm b c]
  rw [Nat.add_assoc c b d, ← Nat.add_assoc a c (b + d)]

/-- Exact constructive integers as Grothendieck pairs `(pos, neg)` representing `pos - neg`. -/
structure Z where
  pos : Nat
  neg : Nat

def zOfNat (n : Nat) : Z := ⟨n, 0⟩
def zNegNat (n : Nat) : Z := ⟨0, n⟩
def zZero : Z := ⟨0, 0⟩
def zOne : Z := ⟨1, 0⟩
def zAdd (x y : Z) : Z := ⟨x.pos + y.pos, x.neg + y.neg⟩
def zNeg (x : Z) : Z := ⟨x.neg, x.pos⟩
def zSub (x y : Z) : Z := zAdd x (zNeg y)
def zMul (x y : Z) : Z := ⟨x.pos * y.pos + x.neg * y.neg, x.pos * y.neg + x.neg * y.pos⟩

/-- Exact integer equality on Grothendieck pairs: `x.pos - x.neg = y.pos - y.neg`. -/
def zEq (x y : Z) : Prop := x.pos + y.neg = y.pos + x.neg

theorem zEq_refl (x : Z) : zEq x x := rfl

theorem zEq_symm (x y : Z) (h : zEq x y) : zEq y x := Eq.symm h

theorem zEq_trans (x y z : Z) (h1 : zEq x y) (h2 : zEq y z) : zEq x z := by
  unfold zEq at h1 h2 ⊢
  have hsum : (x.pos + y.neg) + (y.pos + z.neg) = (y.pos + x.neg) + (z.pos + y.neg) := by
    rw [h1, h2]
  have hl : (x.pos + y.neg) + (y.pos + z.neg) = (x.pos + z.neg) + (y.pos + y.neg) := by
    rw [nat_add_four_swap x.pos y.neg y.pos z.neg]
    rw [Nat.add_assoc x.pos y.pos (y.neg + z.neg), Nat.add_comm y.neg z.neg]
    rw [← Nat.add_assoc x.pos y.pos (z.neg + y.neg)]
    rw [nat_add_four_swap x.pos y.pos z.neg y.neg]
  have hr : (y.pos + x.neg) + (z.pos + y.neg) = (z.pos + x.neg) + (y.pos + y.neg) := by
    rw [nat_add_four_swap y.pos x.neg z.pos y.neg]
    rw [Nat.add_comm y.pos z.pos, nat_add_four_swap z.pos y.pos x.neg y.neg]
  rw [hl, hr] at hsum
  exact nat_add_right_cancel (y.pos + y.neg) (x.pos + z.neg) (z.pos + x.neg) hsum

theorem zEq_add (x1 x2 y1 y2 : Z) (hx : zEq x1 x2) (hy : zEq y1 y2) :
    zEq (zAdd x1 y1) (zAdd x2 y2) := by
  unfold zEq at hx hy ⊢
  change (x1.pos + y1.pos) + (x2.neg + y2.neg) = (x2.pos + y2.pos) + (x1.neg + y1.neg)
  rw [nat_add_four_swap x1.pos y1.pos x2.neg y2.neg]
  rw [nat_add_four_swap x2.pos y2.pos x1.neg y1.neg]
  rw [hx, hy]

theorem zEq_neg (x y : Z) (h : zEq x y) : zEq (zNeg x) (zNeg y) := by
  unfold zEq at h ⊢
  change x.neg + y.pos = y.neg + x.pos
  rw [Nat.add_comm x.neg y.pos, Nat.add_comm y.neg x.pos]
  exact Eq.symm h

theorem zEq_sub (x1 x2 y1 y2 : Z) (hx : zEq x1 x2) (hy : zEq y1 y2) :
    zEq (zSub x1 y1) (zSub x2 y2) :=
  zEq_add x1 x2 (zNeg y1) (zNeg y2) hx (zEq_neg y1 y2 hy)

theorem zAdd_comm (x y : Z) : zEq (zAdd x y) (zAdd y x) := by
  unfold zEq zAdd
  rw [Nat.add_comm x.pos y.pos, Nat.add_comm x.neg y.neg]

theorem zAdd_assoc (x y z : Z) : zEq (zAdd (zAdd x y) z) (zAdd x (zAdd y z)) := by
  unfold zEq zAdd
  rw [Nat.add_assoc x.pos y.pos z.pos, Nat.add_assoc x.neg y.neg z.neg]

theorem zAdd_zero (x : Z) : zEq (zAdd x zZero) x := by
  unfold zEq zAdd zZero
  rw [Nat.add_zero, Nat.add_zero]

theorem zZero_add (x : Z) : zEq (zAdd zZero x) x := by
  unfold zEq zAdd zZero
  rw [Nat.zero_add, Nat.zero_add]

theorem zAdd_right_neg (x : Z) : zEq (zAdd x (zNeg x)) zZero := by
  unfold zEq zAdd zNeg zZero
  rw [Nat.add_zero, Nat.zero_add, Nat.add_comm x.pos x.neg]

theorem zSub_self (x : Z) : zEq (zSub x x) zZero := zAdd_right_neg x

theorem zNeg_add (x y : Z) : zEq (zNeg (zAdd x y)) (zAdd (zNeg x) (zNeg y)) := rfl

theorem zNeg_neg (x : Z) : zEq (zNeg (zNeg x)) x := rfl

theorem zAdd_sub_cancel (x y : Z) : zEq (zSub (zAdd x y) y) x := by
  change (x.pos + y.pos) + y.neg + x.neg = x.pos + ((x.neg + y.neg) + y.pos)
  rw [Nat.add_assoc x.pos y.pos y.neg, Nat.add_assoc x.pos (y.pos + y.neg) x.neg]
  rw [Nat.add_comm (y.pos + y.neg) x.neg, Nat.add_comm y.pos y.neg]
  rw [← Nat.add_assoc x.neg y.neg y.pos]

theorem zMul_comm (x y : Z) : zEq (zMul x y) (zMul y x) := by
  unfold zEq zMul
  rw [Nat.mul_comm x.pos y.pos, Nat.mul_comm x.neg y.neg]
  rw [Nat.mul_comm x.pos y.neg, Nat.mul_comm x.neg y.pos]
  rw [Nat.add_comm (y.neg * x.pos) (y.pos * x.neg)]

theorem zMul_one (x : Z) : zEq (zMul x zOne) x := by
  unfold zEq zMul zOne
  rw [Nat.mul_one, Nat.mul_zero, Nat.add_zero, Nat.mul_zero, Nat.mul_one, Nat.zero_add]

theorem zOne_mul (x : Z) : zEq (zMul zOne x) x :=
  zEq_trans _ _ _ (zMul_comm zOne x) (zMul_one x)

theorem zMul_zero (x : Z) : zEq (zMul x zZero) zZero := by
  unfold zEq zMul zZero
  rw [Nat.mul_zero, Nat.mul_zero]

theorem zZero_mul (x : Z) : zEq (zMul zZero x) zZero :=
  zEq_trans _ _ _ (zMul_comm zZero x) (zMul_zero x)

theorem zMul_add (x y z : Z) : zEq (zMul x (zAdd y z)) (zAdd (zMul x y) (zMul x z)) := by
  unfold zEq zMul zAdd
  rw [Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_add]
  rw [nat_add_four_swap (x.pos * y.pos) (x.pos * z.pos) (x.neg * y.neg) (x.neg * z.neg)]
  rw [nat_add_four_swap (x.pos * y.neg) (x.pos * z.neg) (x.neg * y.pos) (x.neg * z.pos)]

theorem zAdd_mul (x y z : Z) : zEq (zMul (zAdd x y) z) (zAdd (zMul x z) (zMul y z)) :=
  zEq_trans _ _ _ (zMul_comm (zAdd x y) z)
    (zEq_trans _ _ _ (zMul_add z x y) (zEq_add _ _ _ _ (zMul_comm z x) (zMul_comm z y)))

theorem zMul_neg (x y : Z) : zEq (zMul x (zNeg y)) (zNeg (zMul x y)) := rfl

theorem zNeg_mul (x y : Z) : zEq (zMul (zNeg x) y) (zNeg (zMul x y)) := by
  unfold zEq zMul zNeg
  rw [Nat.add_comm (x.neg * y.pos) (x.pos * y.neg)]
  rw [Nat.add_comm (x.neg * y.neg) (x.pos * y.pos)]

theorem zMul_sub (x y z : Z) : zEq (zMul x (zSub y z)) (zSub (zMul x y) (zMul x z)) :=
  zEq_trans _ _ _ (zMul_add x y (zNeg z))
    (zEq_add _ _ _ _ (zEq_refl (zMul x y)) (zMul_neg x z))

theorem zEq_mul_left (x y1 y2 : Z) (hy : zEq y1 y2) : zEq (zMul x y1) (zMul x y2) := by
  unfold zEq at hy ⊢
  change (x.pos * y1.pos + x.neg * y1.neg) + (x.pos * y2.neg + x.neg * y2.pos) =
         (x.pos * y2.pos + x.neg * y2.neg) + (x.pos * y1.neg + x.neg * y1.pos)
  have h1 : x.pos * (y1.pos + y2.neg) = x.pos * (y2.pos + y1.neg) := congrArg (x.pos * ·) hy
  have h2 : x.neg * (y2.pos + y1.neg) = x.neg * (y1.pos + y2.neg) := congrArg (x.neg * ·) (Eq.symm hy)
  rw [Nat.mul_add, Nat.mul_add] at h1
  rw [Nat.mul_add, Nat.mul_add] at h2
  rw [nat_add_four_swap (x.pos * y1.pos) (x.neg * y1.neg) (x.pos * y2.neg) (x.neg * y2.pos)]
  rw [nat_add_four_swap (x.pos * y2.pos) (x.neg * y2.neg) (x.pos * y1.neg) (x.neg * y1.pos)]
  rw [Nat.add_comm (x.neg * y1.neg) (x.neg * y2.pos)]
  rw [Nat.add_comm (x.neg * y2.neg) (x.neg * y1.pos)]
  rw [h1, h2]

theorem zEq_mul (x1 x2 y1 y2 : Z) (hx : zEq x1 x2) (hy : zEq y1 y2) :
    zEq (zMul x1 y1) (zMul x2 y2) :=
  zEq_trans _ (zMul x1 y2) _ (zEq_mul_left x1 y1 y2 hy)
    (zEq_trans _ (zMul y2 x1) _ (zMul_comm x1 y2)
      (zEq_trans _ (zMul y2 x2) _ (zEq_mul_left y2 x1 x2 hx) (zMul_comm y2 x2)))

theorem zMul_assoc (x y z : Z) : zEq (zMul (zMul x y) z) (zMul x (zMul y z)) := by
  unfold zEq zMul
  have hpos :
      (x.pos * y.pos + x.neg * y.neg) * z.pos + (x.pos * y.neg + x.neg * y.pos) * z.neg =
      x.pos * (y.pos * z.pos + y.neg * z.neg) + x.neg * (y.pos * z.neg + y.neg * z.pos) := by
    rw [nat_add_mul, nat_add_mul, Nat.mul_add, Nat.mul_add]
    rw [nat_mul_assoc, nat_mul_assoc, nat_mul_assoc, nat_mul_assoc]
    rw [nat_add_four_swap (x.pos * (y.pos * z.pos)) (x.neg * (y.neg * z.pos))
                          (x.pos * (y.neg * z.neg)) (x.neg * (y.pos * z.neg))]
    rw [Nat.add_comm (x.neg * (y.neg * z.pos)) (x.neg * (y.pos * z.neg))]
  have hneg :
      (x.pos * y.pos + x.neg * y.neg) * z.neg + (x.pos * y.neg + x.neg * y.pos) * z.pos =
      x.pos * (y.pos * z.neg + y.neg * z.pos) + x.neg * (y.pos * z.pos + y.neg * z.neg) := by
    rw [nat_add_mul, nat_add_mul, Nat.mul_add, Nat.mul_add]
    rw [nat_mul_assoc, nat_mul_assoc, nat_mul_assoc, nat_mul_assoc]
    rw [nat_add_four_swap (x.pos * (y.pos * z.neg)) (x.neg * (y.neg * z.neg))
                          (x.pos * (y.neg * z.pos)) (x.neg * (y.pos * z.pos))]
    rw [Nat.add_comm (x.neg * (y.neg * z.neg)) (x.neg * (y.pos * z.pos))]
  rw [hpos, hneg]

theorem zAdd_sub_distrib (x y z w : Z) :
    zEq (zSub (zAdd x y) (zAdd z w)) (zAdd (zSub x z) (zSub y w)) := by
  unfold zEq zSub zAdd zNeg
  rw [nat_add_four_swap x.pos y.pos z.neg w.neg]
  rw [nat_add_four_swap x.neg y.neg z.pos w.pos]

theorem zTwo_mul (x : Z) : zEq (zMul (zOfNat 2) x) (zAdd x x) := by
  change zEq (zMul (zAdd zOne zOne) x) (zAdd x x)
  exact zEq_trans _ _ _ (zAdd_mul zOne zOne x) (zEq_add _ _ _ _ (zOne_mul x) (zOne_mul x))

theorem zThree_mul (x : Z) : zEq (zMul (zOfNat 3) x) (zAdd (zAdd x x) x) := by
  change zEq (zMul (zAdd (zOfNat 2) zOne) x) (zAdd (zAdd x x) x)
  exact zEq_trans _ _ _ (zAdd_mul (zOfNat 2) zOne x) (zEq_add _ _ _ _ (zTwo_mul x) (zOne_mul x))

/-! ## Section 1: Exact Discrete Finite-Difference Noise Amplification (`D⁰..D⁴`) -/

def zipAddNat : List Nat → List Nat → List Nat
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: zipAddNat xs ys

def binomCoeffs : Nat → List Nat
  | 0 => [1]
  | k + 1 =>
    let prev := binomCoeffs k
    zipAddNat (prev ++ [0]) (0 :: prev)

def altSignZ : Nat → List Nat → List Z
  | _, [] => []
  | idx, x :: xs =>
    let v : Z := if idx % 2 = 0 then zOfNat x else zNegNat x
    v :: altSignZ (idx + 1) xs

def diffCoeffsZ (k : Nat) : List Z := altSignZ 0 (binomCoeffs k)

def sumSqNat : List Nat → Nat
  | [] => 0
  | x :: xs => x * x + sumSqNat xs

def sumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + sumNat xs

def varAmp (k : Nat) : Nat := sumSqNat (binomCoeffs k)

def nyquistGain (k : Nat) : Nat :=
  let s := sumNat (binomCoeffs k)
  s * s

/-- Theorem 1: Exact discrete white-noise variance amplification table for `D⁰..D⁴`
    (`1, 2, 6, 20, 70`), computed directly from recursive Pascal binomial stencils. -/
theorem discrete_diff_variance_table :
    varAmp 0 = 1 ∧ varAmp 1 = 2 ∧ varAmp 2 = 6 ∧ varAmp 3 = 20 ∧ varAmp 4 = 70 ∧
      binomCoeffs 3 = [1, 3, 3, 1] ∧ binomCoeffs 4 = [1, 4, 6, 4, 1] :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Theorem 2: Exact Snap-vs-Jerk `3.5x` (`7/2`) noise wall (`2 * 70 = 7 * 20`)
    and strict monotone noise amplification across `D⁰ < D¹ < D² < D³ < D⁴`. -/
theorem snap_vs_jerk_noise_wall :
    2 * varAmp 4 = 7 * varAmp 3 ∧
      varAmp 0 < varAmp 1 ∧
      varAmp 1 < varAmp 2 ∧
      varAmp 2 < varAmp 3 ∧
      varAmp 3 < varAmp 4 := by
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · change 1 < 2
    exact Nat.lt_succ_self 1
  · change 2 < 6
    exact Nat.le_add_right 3 3
  · change 6 < 20
    exact Nat.le_add_right 7 13
  · change 20 < 70
    exact Nat.le_add_right 21 49

/-- Theorem 3: Exact Nyquist frequency (`omega = pi`) power gain table `4^k`
    (`1, 4, 16, 64, 256`) and exact `4x` Snap-vs-Jerk Nyquist amplification. -/
theorem nyquist_power_gain_table :
    nyquistGain 0 = 1 ∧
      nyquistGain 1 = 4 ∧
      nyquistGain 2 = 16 ∧
      nyquistGain 3 = 64 ∧
      nyquistGain 4 = 256 ∧
      nyquistGain 4 = 4 * nyquistGain 3 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ## Section 2: Iterated Discrete Operators `d1..d4` & Exact Algebraic Separation -/

def d1 (u : Z → Z) (t : Z) : Z := zSub (u (zAdd t zOne)) (u t)
def d2 (u : Z → Z) (t : Z) : Z := d1 (d1 u) t
def d3 (u : Z → Z) (t : Z) : Z := d1 (d2 u) t
def d4 (u : Z → Z) (t : Z) : Z := d1 (d3 u) t

theorem d1_congr (f g : Z → Z) (h : ∀ s : Z, zEq (f s) (g s)) (t : Z) :
    zEq (d1 f t) (d1 g t) :=
  zEq_sub _ _ _ _ (h (zAdd t zOne)) (h t)

theorem d1_const (c t : Z) : zEq (d1 (fun _ => c) t) zZero :=
  zSub_self c

theorem d1_add (f g : Z → Z) (t : Z) :
    zEq (d1 (fun s => zAdd (f s) (g s)) t) (zAdd (d1 f t) (d1 g t)) :=
  zAdd_sub_distrib (f (zAdd t zOne)) (g (zAdd t zOne)) (f t) (g t)

theorem d1_scale (c : Z) (f : Z → Z) (t : Z) :
    zEq (d1 (fun s => zMul c (f s)) t) (zMul c (d1 f t)) :=
  zEq_symm _ _ (zMul_sub c (f (zAdd t zOne)) (f t))

theorem d1_id (t : Z) : zEq (d1 (fun s => s) t) zOne := by
  unfold d1
  exact zEq_trans _ (zSub (zAdd zOne t) t) _
    (zEq_sub _ _ _ _ (zAdd_comm t zOne) (zEq_refl t))
    (zAdd_sub_cancel zOne t)

theorem d1_sq (t : Z) : zEq (d1 (fun s => zMul s s) t) (zAdd (zMul (zOfNat 2) t) zOne) := by
  unfold d1
  have h1 : zEq (zMul (zAdd t zOne) (zAdd t zOne)) (zAdd (zAdd (zMul t t) (zAdd t t)) zOne) := by
    refine zEq_trans _ (zAdd (zMul t (zAdd t zOne)) (zMul zOne (zAdd t zOne))) _ (zAdd_mul t zOne (zAdd t zOne)) ?_
    have ha : zEq (zMul t (zAdd t zOne)) (zAdd (zMul t t) t) :=
      zEq_trans _ (zAdd (zMul t t) (zMul t zOne)) _ (zMul_add t t zOne)
        (zEq_add _ _ _ _ (zEq_refl _) (zMul_one t))
    have hb : zEq (zMul zOne (zAdd t zOne)) (zAdd t zOne) := zOne_mul (zAdd t zOne)
    refine zEq_trans _ (zAdd (zAdd (zMul t t) t) (zAdd t zOne)) _ (zEq_add _ _ _ _ ha hb) ?_
    refine zEq_trans _ (zAdd (zMul t t) (zAdd t (zAdd t zOne))) _ (zAdd_assoc _ _ _) ?_
    refine zEq_trans _ (zAdd (zMul t t) (zAdd (zAdd t t) zOne)) _
      (zEq_add _ _ _ _ (zEq_refl _) (zEq_symm _ _ (zAdd_assoc t t zOne))) ?_
    exact zEq_symm _ _ (zAdd_assoc (zMul t t) (zAdd t t) zOne)
  have h2 : zEq (zSub (zMul (zAdd t zOne) (zAdd t zOne)) (zMul t t)) (zAdd (zAdd t t) zOne) := by
    refine zEq_trans _ (zSub (zAdd (zMul t t) (zAdd (zAdd t t) zOne)) (zMul t t)) _ ?_ ?_
    · exact zEq_sub _ _ _ _ (zEq_trans _ _ _ h1 (zAdd_assoc (zMul t t) (zAdd t t) zOne)) (zEq_refl _)
    · exact zEq_trans _ (zSub (zAdd (zAdd (zAdd t t) zOne) (zMul t t)) (zMul t t)) _
        (zEq_sub _ _ _ _ (zAdd_comm _ _) (zEq_refl _))
        (zAdd_sub_cancel _ _)
  exact zEq_trans _ _ _ h2 (zEq_add _ _ _ _ (zEq_symm _ _ (zTwo_mul t)) (zEq_refl zOne))

theorem zCube_expand (t : Z) :
    zEq (zMul (zMul (zAdd t zOne) (zAdd t zOne)) (zAdd t zOne))
        (zAdd (zAdd (zAdd (zMul (zMul t t) t) (zMul (zOfNat 3) (zMul t t))) (zMul (zOfNat 3) t)) zOne) := by
  have hsq : zEq (zMul (zAdd t zOne) (zAdd t zOne)) (zAdd (zAdd (zMul t t) (zMul (zOfNat 2) t)) zOne) := by
    have h1 := d1_sq t
    unfold d1 at h1
    have h2 : zEq (zAdd (zSub (zMul (zAdd t zOne) (zAdd t zOne)) (zMul t t)) (zMul t t))
                  (zAdd (zAdd (zMul (zOfNat 2) t) zOne) (zMul t t)) :=
      zEq_add _ _ _ _ h1 (zEq_refl (zMul t t))
    have hl : zEq (zAdd (zSub (zMul (zAdd t zOne) (zAdd t zOne)) (zMul t t)) (zMul t t))
                  (zMul (zAdd t zOne) (zAdd t zOne)) := by
      refine zEq_trans _ (zAdd (zMul (zAdd t zOne) (zAdd t zOne)) (zAdd (zNeg (zMul t t)) (zMul t t))) _
        (zAdd_assoc _ _ _) ?_
      refine zEq_trans _ (zAdd (zMul (zAdd t zOne) (zAdd t zOne)) zZero) _
        (zEq_add _ _ _ _ (zEq_refl _) (zEq_trans _ _ _ (zAdd_comm _ _) (zAdd_right_neg _))) ?_
      exact zAdd_zero _
    have hr : zEq (zAdd (zAdd (zMul (zOfNat 2) t) zOne) (zMul t t))
                  (zAdd (zAdd (zMul t t) (zMul (zOfNat 2) t)) zOne) := by
      refine zEq_trans _ (zAdd (zMul t t) (zAdd (zMul (zOfNat 2) t) zOne)) _ (zAdd_comm _ _) ?_
      exact zEq_symm _ _ (zAdd_assoc _ _ _)
    exact zEq_trans _ _ _ (zEq_symm _ _ hl) (zEq_trans _ _ _ h2 hr)
  -- Multiply both sides by (t + 1)
  have hstep : zEq (zMul (zMul (zAdd t zOne) (zAdd t zOne)) (zAdd t zOne))
                   (zMul (zAdd (zAdd (zMul t t) (zMul (zOfNat 2) t)) zOne) (zAdd t zOne)) :=
    zEq_mul _ _ _ _ hsq (zEq_refl (zAdd t zOne))
  refine zEq_trans _ _ _ hstep ?_
  -- Expand (A + B + 1) * (t + 1) = (A + B + 1)*t + (A + B + 1)*1
  refine zEq_trans _ (zAdd (zMul (zAdd (zAdd (zMul t t) (zMul (zOfNat 2) t)) zOne) t)
                           (zMul (zAdd (zAdd (zMul t t) (zMul (zOfNat 2) t)) zOne) zOne)) _
    (zMul_add _ t zOne) ?_
  have hleft : zEq (zMul (zAdd (zAdd (zMul t t) (zMul (zOfNat 2) t)) zOne) t)
                   (zAdd (zAdd (zMul (zMul t t) t) (zMul (zOfNat 2) (zMul t t))) t) := by
    refine zEq_trans _ (zAdd (zMul (zAdd (zMul t t) (zMul (zOfNat 2) t)) t) (zMul zOne t)) _
      (zAdd_mul _ zOne t) ?_
    refine zEq_add _ _ _ _ ?_ (zOne_mul t)
    refine zEq_trans _ (zAdd (zMul (zMul t t) t) (zMul (zMul (zOfNat 2) t) t)) _
      (zAdd_mul _ _ t) ?_
    exact zEq_add _ _ _ _ (zEq_refl _) (zMul_assoc (zOfNat 2) t t)
  have hright : zEq (zMul (zAdd (zAdd (zMul t t) (zMul (zOfNat 2) t)) zOne) zOne)
                    (zAdd (zAdd (zMul t t) (zMul (zOfNat 2) t)) zOne) :=
    zMul_one _
  refine zEq_trans _ _ _ (zEq_add _ _ _ _ hleft hright) ?_
  -- Combine ((t^3 + 2t^2) + t) + ((t^2 + 2t) + 1) = (((t^3 + 3t^2) + 3t) + 1)
  have hcomb : zEq
      (zAdd (zAdd (zAdd (zMul (zMul t t) t) (zMul (zOfNat 2) (zMul t t))) t)
            (zAdd (zAdd (zMul t t) (zMul (zOfNat 2) t)) zOne))
      (zAdd (zAdd (zAdd (zMul (zMul t t) t) (zAdd (zMul (zOfNat 2) (zMul t t)) (zMul t t)))
                  (zAdd t (zMul (zOfNat 2) t))) zOne) := by
    let c3 := zMul (zMul t t) t
    let a2 := zMul (zOfNat 2) (zMul t t)
    let b2 := zMul t t
    let a1 := t
    let b1 := zMul (zOfNat 2) t
    change zEq (zAdd (zAdd (zAdd c3 a2) a1) (zAdd (zAdd b2 b1) zOne))
               (zAdd (zAdd (zAdd c3 (zAdd a2 b2)) (zAdd a1 b1)) zOne)
    refine zEq_trans _ (zAdd (zAdd (zAdd (zAdd c3 a2) a1) (zAdd b2 b1)) zOne) _
      (zEq_symm _ _ (zAdd_assoc _ _ zOne)) ?_
    refine zEq_add _ _ _ _ ?_ (zEq_refl zOne)
    refine zEq_trans _ (zAdd (zAdd c3 a2) (zAdd a1 (zAdd b2 b1))) _ (zAdd_assoc _ a1 _) ?_
    have hmid : zEq (zAdd a1 (zAdd b2 b1)) (zAdd b2 (zAdd a1 b1)) :=
      zEq_trans _ (zAdd (zAdd a1 b2) b1) _ (zEq_symm _ _ (zAdd_assoc a1 b2 b1))
        (zEq_trans _ (zAdd (zAdd b2 a1) b1) _ (zEq_add _ _ _ _ (zAdd_comm a1 b2) (zEq_refl b1))
          (zAdd_assoc b2 a1 b1))
    refine zEq_trans _ (zAdd (zAdd c3 a2) (zAdd b2 (zAdd a1 b1))) _
      (zEq_add _ _ _ _ (zEq_refl _) hmid) ?_
    refine zEq_trans _ (zAdd (zAdd (zAdd c3 a2) b2) (zAdd a1 b1)) _
      (zEq_symm _ _ (zAdd_assoc _ b2 _)) ?_
    exact zEq_add _ _ _ _ (zAdd_assoc c3 a2 b2) (zEq_refl _)
  refine zEq_trans _ _ _ hcomb ?_
  have h3a : zEq (zAdd (zMul (zOfNat 2) (zMul t t)) (zMul t t)) (zMul (zOfNat 3) (zMul t t)) :=
    zEq_trans _ (zAdd (zAdd (zMul t t) (zMul t t)) (zMul t t)) _
      (zEq_add _ _ _ _ (zTwo_mul (zMul t t)) (zEq_refl _))
      (zEq_symm _ _ (zThree_mul (zMul t t)))
  have h3b : zEq (zAdd t (zMul (zOfNat 2) t)) (zMul (zOfNat 3) t) :=
    zEq_trans _ (zAdd (zMul (zOfNat 2) t) t) _ (zAdd_comm _ _)
      (zEq_trans _ (zAdd (zAdd t t) t) _ (zEq_add _ _ _ _ (zTwo_mul t) (zEq_refl t))
        (zEq_symm _ _ (zThree_mul t)))
  exact zEq_add _ _ _ _
    (zEq_add _ _ _ _ (zEq_add _ _ _ _ (zEq_refl _) h3a) h3b)
    (zEq_refl zOne)

theorem d1_cube (t : Z) :
    zEq (d1 (fun s => zMul (zMul s s) s) t)
        (zAdd (zAdd (zMul (zOfNat 3) (zMul t t)) (zMul (zOfNat 3) t)) zOne) := by
  unfold d1
  have hexp := zCube_expand t
  have hre : zEq
      (zAdd (zAdd (zAdd (zMul (zMul t t) t) (zMul (zOfNat 3) (zMul t t))) (zMul (zOfNat 3) t)) zOne)
      (zAdd (zAdd (zAdd (zMul (zOfNat 3) (zMul t t)) (zMul (zOfNat 3) t)) zOne) (zMul (zMul t t) t)) := by
    let c3 := zMul (zMul t t) t
    let t2 := zMul (zOfNat 3) (zMul t t)
    let t1 := zMul (zOfNat 3) t
    change zEq (zAdd (zAdd (zAdd c3 t2) t1) zOne) (zAdd (zAdd (zAdd t2 t1) zOne) c3)
    refine zEq_trans _ (zAdd (zAdd c3 (zAdd t2 t1)) zOne) _
      (zEq_add _ _ _ _ (zAdd_assoc c3 t2 t1) (zEq_refl zOne)) ?_
    refine zEq_trans _ (zAdd c3 (zAdd (zAdd t2 t1) zOne)) _ (zAdd_assoc c3 _ zOne) ?_
    exact zAdd_comm c3 _
  exact zEq_trans _ _ _
    (zEq_sub _ _ _ _ (zEq_trans _ _ _ hexp hre) (zEq_refl _))
    (zAdd_sub_cancel _ _)

def quadPoly (a b c s : Z) : Z :=
  zAdd (zAdd (zMul a (zMul s s)) (zMul b s)) c

def cubicPoly (d a b c s : Z) : Z :=
  zAdd (zMul d (zMul (zMul s s) s)) (quadPoly a b c s)

theorem d2_quad (a b c t : Z) :
    zEq (d2 (quadPoly a b c) t) (zMul (zOfNat 2) a) := by
  unfold d2
  have h1 : ∀ s : Z, zEq (d1 (quadPoly a b c) s) (zAdd (zMul (zMul (zOfNat 2) a) s) (zAdd a b)) := by
    intro s
    unfold quadPoly
    refine zEq_trans _ (zAdd (d1 (fun r => zAdd (zMul a (zMul r r)) (zMul b r)) s) (d1 (fun _ => c) s)) _
      (d1_add _ _ s) ?_
    refine zEq_trans _ (d1 (fun r => zAdd (zMul a (zMul r r)) (zMul b r)) s) _
      (zEq_trans _ (zAdd _ zZero) _ (zEq_add _ _ _ _ (zEq_refl _) (d1_const c s)) (zAdd_zero _)) ?_
    refine zEq_trans _ (zAdd (d1 (fun r => zMul a (zMul r r)) s) (d1 (fun r => zMul b r) s)) _
      (d1_add _ _ s) ?_
    have ha : zEq (d1 (fun r => zMul a (zMul r r)) s) (zAdd (zMul (zMul (zOfNat 2) a) s) a) := by
      refine zEq_trans _ (zMul a (d1 (fun r => zMul r r) s)) _ (d1_scale a _ s) ?_
      refine zEq_trans _ (zMul a (zAdd (zMul (zOfNat 2) s) zOne)) _ (zEq_mul_left a _ _ (d1_sq s)) ?_
      refine zEq_trans _ (zAdd (zMul a (zMul (zOfNat 2) s)) (zMul a zOne)) _ (zMul_add a _ _) ?_
      refine zEq_add _ _ _ _ ?_ (zMul_one a)
      exact zEq_trans _ (zMul (zMul a (zOfNat 2)) s) _ (zEq_symm _ _ (zMul_assoc a (zOfNat 2) s))
        (zEq_mul _ _ _ _ (zMul_comm a (zOfNat 2)) (zEq_refl s))
    have hb : zEq (d1 (fun r => zMul b r) s) b :=
      zEq_trans _ (zMul b (d1 (fun r => r) s)) _ (d1_scale b _ s)
        (zEq_trans _ (zMul b zOne) _ (zEq_mul_left b _ _ (d1_id s)) (zMul_one b))
    exact zEq_trans _ _ _ (zEq_add _ _ _ _ ha hb) (zAdd_assoc _ a b)
  refine zEq_trans _ (d1 (fun s => zAdd (zMul (zMul (zOfNat 2) a) s) (zAdd a b)) t) _ (d1_congr _ _ h1 t) ?_
  refine zEq_trans _ (zAdd (d1 (fun s => zMul (zMul (zOfNat 2) a) s) t) (d1 (fun _ => zAdd a b) t)) _
    (d1_add _ _ t) ?_
  refine zEq_trans _ (zAdd (zMul (zMul (zOfNat 2) a) zOne) zZero) _
    (zEq_add _ _ _ _
      (zEq_trans _ (zMul _ (d1 (fun s => s) t)) _ (d1_scale _ _ t) (zEq_mul_left _ _ _ (d1_id t)))
      (d1_const _ t)) ?_
  exact zEq_trans _ (zMul (zMul (zOfNat 2) a) zOne) _ (zAdd_zero _) (zMul_one _)

/-- Theorem 4: `D³` annihilates EVERY discrete quadratic `a*t² + b*t + c` identically. -/
theorem d3_annihilates_quadratic (a b c t : Z) :
    zEq (d3 (quadPoly a b c) t) zZero := by
  unfold d3
  exact zEq_trans _ _ _ (d1_congr _ (fun _ => zMul (zOfNat 2) a) (fun s => d2_quad a b c s) t)
    (d1_const _ t)

/-- Theorem 5: `D³` recovers the exact cubic leading coefficient `6*d` independently
    of all quadratic, linear, and constant terms (algebraic `D²`-vs-`D³` separation). -/
theorem d3_recovers_cubic_leading (d a b c t : Z) :
    zEq (d3 (cubicPoly d a b c) t) (zMul (zOfNat 6) d) := by
  unfold d3 d2
  have h1 : ∀ s : Z,
      zEq (d1 (cubicPoly d a b c) s)
          (zAdd (quadPoly (zMul (zOfNat 3) d) (zMul (zOfNat 3) d) d s) (d1 (quadPoly a b c) s)) := by
    intro s
    unfold cubicPoly quadPoly
    refine zEq_trans _ (zAdd (d1 (fun r => zMul d (zMul (zMul r r) r)) s) (d1 (quadPoly a b c) s)) _
      (d1_add _ _ s) ?_
    refine zEq_add _ _ _ _ ?_ (zEq_refl _)
    refine zEq_trans _ (zMul d (d1 (fun r => zMul (zMul r r) r) s)) _ (d1_scale d _ s) ?_
    refine zEq_trans _ (zMul d (zAdd (zAdd (zMul (zOfNat 3) (zMul s s)) (zMul (zOfNat 3) s)) zOne)) _
      (zEq_mul_left d _ _ (d1_cube s)) ?_
    refine zEq_trans _ (zAdd (zMul d (zAdd (zMul (zOfNat 3) (zMul s s)) (zMul (zOfNat 3) s))) (zMul d zOne)) _
      (zMul_add d _ zOne) ?_
    refine zEq_add _ _ _ _ ?_ (zMul_one d)
    refine zEq_trans _ (zAdd (zMul d (zMul (zOfNat 3) (zMul s s))) (zMul d (zMul (zOfNat 3) s))) _
      (zMul_add d _ _) ?_
    have hc1 : zEq (zMul d (zMul (zOfNat 3) (zMul s s))) (zMul (zMul (zOfNat 3) d) (zMul s s)) :=
      zEq_trans _ (zMul (zMul d (zOfNat 3)) (zMul s s)) _ (zEq_symm _ _ (zMul_assoc d (zOfNat 3) (zMul s s)))
        (zEq_mul _ _ _ _ (zMul_comm d (zOfNat 3)) (zEq_refl _))
    have hc2 : zEq (zMul d (zMul (zOfNat 3) s)) (zMul (zMul (zOfNat 3) d) s) :=
      zEq_trans _ (zMul (zMul d (zOfNat 3)) s) _ (zEq_symm _ _ (zMul_assoc d (zOfNat 3) s))
        (zEq_mul _ _ _ _ (zMul_comm d (zOfNat 3)) (zEq_refl s))
    exact zEq_add _ _ _ _ hc1 hc2
  have h2 : ∀ s : Z,
      zEq (d1 (d1 (cubicPoly d a b c)) s)
          (zAdd (d1 (quadPoly (zMul (zOfNat 3) d) (zMul (zOfNat 3) d) d) s) (zMul (zOfNat 2) a)) := by
    intro s
    refine zEq_trans _ (d1 (fun r => zAdd (quadPoly (zMul (zOfNat 3) d) (zMul (zOfNat 3) d) d r) (d1 (quadPoly a b c) r)) s) _
      (d1_congr _ _ h1 s) ?_
    refine zEq_trans _ (zAdd (d1 (quadPoly (zMul (zOfNat 3) d) (zMul (zOfNat 3) d) d) s) (d1 (d1 (quadPoly a b c)) s)) _
      (d1_add _ _ s) ?_
    exact zEq_add _ _ _ _ (zEq_refl _) (d2_quad a b c s)
  refine zEq_trans _ (d1 (fun s => zAdd (d1 (quadPoly (zMul (zOfNat 3) d) (zMul (zOfNat 3) d) d) s) (zMul (zOfNat 2) a)) t) _
    (d1_congr _ _ h2 t) ?_
  refine zEq_trans _ (zAdd (d2 (quadPoly (zMul (zOfNat 3) d) (zMul (zOfNat 3) d) d) t) (d1 (fun _ => zMul (zOfNat 2) a) t)) _
    (d1_add _ _ t) ?_
  refine zEq_trans _ (zAdd (zMul (zOfNat 2) (zMul (zOfNat 3) d)) zZero) _
    (zEq_add _ _ _ _ (d2_quad (zMul (zOfNat 3) d) (zMul (zOfNat 3) d) d t) (d1_const _ t)) ?_
  refine zEq_trans _ (zMul (zOfNat 2) (zMul (zOfNat 3) d)) _ (zAdd_zero _) ?_
  exact zEq_symm _ _ (zMul_assoc (zOfNat 2) (zOfNat 3) d)

/-- Theorem 6: `D⁴` (Snap) annihilates all cubics `d*t³ + a*t² + b*t + c` identically,
    proving `D⁴` is blind to constant cubic skewness. -/
theorem d4_annihilates_cubic (d a b c t : Z) :
    zEq (d4 (cubicPoly d a b c) t) zZero := by
  unfold d4
  exact zEq_trans _ _ _ (d1_congr _ (fun _ => zMul (zOfNat 6) d) (fun s => d3_recovers_cubic_leading d a b c s) t)
    (d1_const _ t)

/-- Theorem 7: Exact stencil identity verifying `d3 u t = u(t+3) - 3u(t+2) + 3u(t+1) - u(t)`. -/
theorem d3_stencil_exact (u : Z → Z) (t : Z) :
    zEq (d3 u t)
        (zSub (zAdd (zSub (u (zAdd (zAdd (zAdd t zOne) zOne) zOne))
                          (zMul (zOfNat 3) (u (zAdd (zAdd t zOne) zOne))))
                    (zMul (zOfNat 3) (u (zAdd t zOne))))
              (u t)) := by
  let x3 := u (zAdd (zAdd (zAdd t zOne) zOne) zOne)
  let x2 := u (zAdd (zAdd t zOne) zOne)
  let x1 := u (zAdd t zOne)
  let x0 := u t
  change zEq
    (zSub (zSub (zSub x3 x2) (zSub x2 x1)) (zSub (zSub x2 x1) (zSub x1 x0)))
    (zSub (zAdd (zSub x3 (zMul (zOfNat 3) x2)) (zMul (zOfNat 3) x1)) x0)
  have h3x2 : zEq (zMul (zOfNat 3) x2) (zAdd (zAdd x2 x2) x2) := zThree_mul x2
  have h3x1 : zEq (zMul (zOfNat 3) x1) (zAdd (zAdd x1 x1) x1) := zThree_mul x1
  refine zEq_trans _ (zSub (zAdd (zSub x3 (zAdd (zAdd x2 x2) x2)) (zAdd (zAdd x1 x1) x1)) x0) _ ?_
    (zEq_sub _ _ _ _ (zEq_add _ _ _ _ (zEq_sub _ _ _ _ (zEq_refl x3) (zEq_symm _ _ h3x2)) (zEq_symm _ _ h3x1)) (zEq_refl x0))
  -- Direct Grothendieck Nat equality: both sides have identical pos/neg coordinate sums!
  unfold zEq zSub zAdd zNeg
  have hsum :
      (x3.pos + x2.neg + (x2.neg + x1.pos)) + (x2.neg + x1.pos + (x1.pos + x0.neg)) +
        (x3.neg + (x2.pos + x2.pos + x2.pos) + (x1.neg + x1.neg + x1.neg) + x0.pos) =
      (x3.pos + (x2.neg + x2.neg + x2.neg) + (x1.pos + x1.pos + x1.pos) + x0.neg) +
        ((x3.neg + x2.pos + (x2.pos + x1.neg)) + (x2.pos + x1.neg + (x1.neg + x0.pos))) := by
    have hnorm : ∀ (a b c d : Nat),
        (a + b + (b + c)) + (b + c + (c + d)) = a + (b + b + b) + (c + c + c) + d := by
      intro a b c d
      rw [Nat.add_assoc a b (b + c), ← Nat.add_assoc b b c]
      rw [Nat.add_assoc a (b + b + c) (b + c + (c + d))]
      rw [Nat.add_assoc (b + b) c (b + c + (c + d))]
      rw [← Nat.add_assoc c (b + c) (c + d), ← Nat.add_assoc c b c, Nat.add_comm c b]
      rw [Nat.add_assoc b c c, Nat.add_assoc b (c + c) (c + d)]
      rw [← Nat.add_assoc (b + b) b ((c + c) + (c + d))]
      rw [← Nat.add_assoc (c + c) c d]
      rw [← Nat.add_assoc a (b + b + b) ((c + c + c) + d)]
      rw [← Nat.add_assoc (a + (b + b + b)) (c + c + c) d]
    rw [hnorm x3.pos x2.neg x1.pos x0.neg]
    rw [hnorm x3.neg x2.pos x1.neg x0.pos]
  exact hsum

/-! ## Section 3: Antipodal / Spherical `3`-Design Cubic Moment Cancellation vs `INT4` Bias -/

def zCube (v : Z) : Z := zMul (zMul v v) v

def zSumCubes : List Z → Z
  | [] => zZero
  | x :: xs => zAdd (zCube x) (zSumCubes xs)

def zNegList : List Z → List Z
  | [] => []
  | x :: xs => zNeg x :: zNegList xs

def antipodalMirror (xs : List Z) : List Z := xs ++ zNegList xs

theorem zCube_neg (v : Z) : zEq (zCube (zNeg v)) (zNeg (zCube v)) := by
  unfold zCube
  have hsq : zEq (zMul (zNeg v) (zNeg v)) (zMul v v) :=
    zEq_trans _ (zNeg (zMul v (zNeg v))) _ (zNeg_mul v (zNeg v))
      (zEq_trans _ (zNeg (zNeg (zMul v v))) _ (zEq_neg _ _ (zMul_neg v v)) (zNeg_neg _))
  exact zEq_trans _ (zMul (zMul v v) (zNeg v)) _ (zEq_mul _ _ _ _ hsq (zEq_refl _)) (zMul_neg _ v)

theorem zSumCubes_append (xs ys : List Z) :
    zEq (zSumCubes (xs ++ ys)) (zAdd (zSumCubes xs) (zSumCubes ys)) := by
  induction xs with
  | nil =>
    exact zEq_symm _ _ (zZero_add (zSumCubes ys))
  | cons x xs ih =>
    change zEq (zAdd (zCube x) (zSumCubes (xs ++ ys)))
               (zAdd (zAdd (zCube x) (zSumCubes xs)) (zSumCubes ys))
    exact zEq_trans _ (zAdd (zCube x) (zAdd (zSumCubes xs) (zSumCubes ys))) _
      (zEq_add _ _ _ _ (zEq_refl _) ih)
      (zEq_symm _ _ (zAdd_assoc _ _ _))

theorem zSumCubes_negList (xs : List Z) :
    zEq (zSumCubes (zNegList xs)) (zNeg (zSumCubes xs)) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change zEq (zAdd (zCube (zNeg x)) (zSumCubes (zNegList xs)))
               (zNeg (zAdd (zCube x) (zSumCubes xs)))
    exact zEq_trans _ (zAdd (zNeg (zCube x)) (zNeg (zSumCubes xs))) _
      (zEq_add _ _ _ _ (zCube_neg x) ih)
      (zEq_symm _ _ (zNeg_add _ _))

/-- Theorem 8: General antipodal cubic-moment cancellation (`S = -S => sum v^3 = 0`),
    formalizing why spherical `3`-design / antipodal lattices (`D4`, `E8`, `BW16`) kill `D³` bias. -/
theorem antipodal_sum_cubic_zero (xs : List Z) :
    zEq (zSumCubes (antipodalMirror xs)) zZero := by
  unfold antipodalMirror
  exact zEq_trans _ (zAdd (zSumCubes xs) (zSumCubes (zNegList xs))) _
    (zSumCubes_append xs (zNegList xs))
    (zEq_trans _ (zAdd (zSumCubes xs) (zNeg (zSumCubes xs))) _
      (zEq_add _ _ _ _ (zEq_refl _) (zSumCubes_negList xs))
      (zAdd_right_neg (zSumCubes xs)))

def int4TwosCompZ : List Z :=
  [zNegNat 8, zNegNat 7, zNegNat 6, zNegNat 5, zNegNat 4, zNegNat 3, zNegNat 2, zNegNat 1,
   zZero, zOfNat 1, zOfNat 2, zOfNat 3, zOfNat 4, zOfNat 5, zOfNat 6, zOfNat 7]

def int4SymZ : List Z :=
  [zNegNat 7, zNegNat 6, zNegNat 5, zNegNat 4, zNegNat 3, zNegNat 2, zNegNat 1,
   zZero, zOfNat 1, zOfNat 2, zOfNat 3, zOfNat 4, zOfNat 5, zOfNat 6, zOfNat 7]

/-- Theorem 9: Exact non-vacuity obstruction witness for asymmetric two's-complement `INT4 [-8..7]`
    (`sum q^3 = -512 != 0`) contrasted against symmetric `[-7..7]` (`sum q^3 = 0`). -/
theorem asymmetric_int4_cubic_nonzero :
    zEq (zSumCubes int4TwosCompZ) (zNegNat 512) ∧
      ¬ zEq (zSumCubes int4TwosCompZ) zZero ∧
      zEq (zSumCubes int4SymZ) zZero := by
  refine ⟨rfl, ?_, rfl⟩
  intro h
  have hlt : (zSumCubes int4TwosCompZ).pos + zZero.neg < zZero.pos + (zSumCubes int4TwosCompZ).neg := by
    change 784 < 1296
    exact Nat.le_add_right 785 511
  rw [h] at hlt
  exact Nat.lt_irrefl _ hlt

/-! ## Section 4: Nesterov-Nemirovski Self-Concordant Step Damping Bounds -/

/-- Theorem 10: Exact self-concordant monotone damping law (`0 < d + m`,
    `eta * d <= eta * (d + m)`, strict contraction `eta * d < eta * (d + m)` for `m > 0`,
    and for ANY damped step `q` satisfying `q * (d + m) <= eta * d`, `q <= eta` and
    strict `q < eta` whenever `q > 0, m > 0`). -/
theorem self_concordant_damping_bounds
    (eta d m q : Nat) (h_eta : 0 < eta) (h_d : 0 < d)
    (h_damp : q * (d + m) ≤ eta * d) :
    0 < d + m ∧
      eta * d ≤ eta * (d + m) ∧
      (0 < m → eta * d < eta * (d + m)) ∧
      q * d ≤ eta * d ∧
      (0 < q → 0 < m → q * d < eta * d) := by
  refine ⟨Nat.lt_of_lt_of_le h_d (Nat.le_add_right d m),
          Nat.mul_le_mul_left eta (Nat.le_add_right d m),
          ?_,
          Nat.le_trans (Nat.mul_le_mul_left q (Nat.le_add_right d m)) h_damp,
          ?_⟩
  · intro hm
    exact Nat.mul_lt_mul_of_pos_left (Nat.lt_add_of_pos_right hm) h_eta
  · intro hq hm
    have hlt : q * d < q * (d + m) :=
      Nat.mul_lt_mul_of_pos_left (Nat.lt_add_of_pos_right hm) hq
    exact Nat.lt_of_lt_of_le hlt h_damp

/-! ## Section 5: Foundation-0 `D³` Exact Invariants (Schwarzian, Frenet Torsion, 3-Cycle Holonomy) -/

def mobiusDet (a b c d : Z) : Z := zSub (zMul a d) (zMul b c)
def mobiusDen (c d x : Z) : Z := zAdd (zMul c x) d

/-- Theorem 11: Cleared-denominator Schwarzian derivative of EVERY Mobius map
    `M(x) = (a*x + b)/(c*x + d)` vanishes identically: `2*M'*M''' - 3*(M'')^2 = 0`. -/
theorem schwarzian_mobius_num_zero (a b c d x : Z) :
    zEq (zSub
          (zMul (zMul (zOfNat 2) (zMul (zMul (mobiusDet a b c d) (mobiusDen c d x)) (mobiusDen c d x)))
                (zMul (zMul (zMul (zOfNat 6) c) c) (mobiusDet a b c d)))
          (zMul (zMul (zOfNat 3) (zMul (zMul (zMul (zNegNat 2) c) (mobiusDet a b c d)) (mobiusDen c d x)))
                (zMul (zMul (zMul (zNegNat 2) c) (mobiusDet a b c d)) (mobiusDen c d x))))
        zZero := by
  let det := mobiusDet a b c d
  let q := mobiusDen c d x
  change zEq
    (zSub
      (zMul (zMul (zOfNat 2) (zMul (zMul det q) q)) (zMul (zMul (zMul (zOfNat 6) c) c) det))
      (zMul (zMul (zOfNat 3) (zMul (zMul (zMul (zNegNat 2) c) det) q))
            (zMul (zMul (zMul (zNegNat 2) c) det) q)))
    zZero
  let canon := zMul (zOfNat 12) (zMul (zMul (zMul c c) (zMul det det)) (zMul q q))
  have hl : zEq (zMul (zMul (zOfNat 2) (zMul (zMul det q) q)) (zMul (zMul (zMul (zOfNat 6) c) c) det)) canon := by
    have ha : zEq (zMul (zMul det q) q) (zMul det (zMul q q)) := zMul_assoc det q q
    have hb : zEq (zMul (zMul (zMul (zOfNat 6) c) c) det) (zMul (zOfNat 6) (zMul (zMul c c) det)) :=
      zEq_trans _ (zMul (zMul (zOfNat 6) (zMul c c)) det) _
        (zEq_mul _ _ _ _ (zMul_assoc (zOfNat 6) c c) (zEq_refl det))
        (zMul_assoc (zOfNat 6) (zMul c c) det)
    refine zEq_trans _ (zMul (zMul (zOfNat 2) (zMul det (zMul q q))) (zMul (zOfNat 6) (zMul (zMul c c) det))) _
      (zEq_mul _ _ _ _ (zEq_mul_left (zOfNat 2) _ _ ha) hb) ?_
    refine zEq_trans _ (zMul (zOfNat 2) (zMul (zMul det (zMul q q)) (zMul (zOfNat 6) (zMul (zMul c c) det)))) _
      (zMul_assoc (zOfNat 2) _ _) ?_
    refine zEq_trans _ (zMul (zOfNat 2) (zMul (zMul (zOfNat 6) (zMul (zMul c c) det)) (zMul det (zMul q q)))) _
      (zEq_mul_left (zOfNat 2) _ _ (zMul_comm _ _)) ?_
    refine zEq_trans _ (zMul (zOfNat 2) (zMul (zOfNat 6) (zMul (zMul (zMul c c) det) (zMul det (zMul q q))))) _
      (zEq_mul_left (zOfNat 2) _ _ (zMul_assoc (zOfNat 6) _ _)) ?_
    refine zEq_trans _ (zMul (zMul (zOfNat 2) (zOfNat 6)) (zMul (zMul (zMul c c) det) (zMul det (zMul q q)))) _
      (zEq_symm _ _ (zMul_assoc (zOfNat 2) (zOfNat 6) _)) ?_
    change zEq (zMul (zOfNat 12) (zMul (zMul (zMul c c) det) (zMul det (zMul q q)))) canon
    refine zEq_mul_left (zOfNat 12) _ _ ?_
    exact zEq_trans _ (zMul (zMul (zMul (zMul c c) det) det) (zMul q q)) _
      (zEq_symm _ _ (zMul_assoc _ det (zMul q q)))
      (zEq_mul _ _ _ _ (zMul_assoc (zMul c c) det det) (zEq_refl _))
  have hr : zEq (zMul (zMul (zOfNat 3) (zMul (zMul (zMul (zNegNat 2) c) det) q))
                      (zMul (zMul (zMul (zNegNat 2) c) det) q)) canon := by
    have hne : zEq (zMul (zMul (zMul (zNegNat 2) c) det) q)
                   (zNeg (zMul (zMul (zMul (zOfNat 2) c) det) q)) := by
      change zEq (zMul (zMul (zMul (zNeg (zOfNat 2)) c) det) q)
                 (zNeg (zMul (zMul (zMul (zOfNat 2) c) det) q))
      have s1 : zEq (zMul (zNeg (zOfNat 2)) c) (zNeg (zMul (zOfNat 2) c)) := zNeg_mul (zOfNat 2) c
      have s2 : zEq (zMul (zMul (zNeg (zOfNat 2)) c) det) (zNeg (zMul (zMul (zOfNat 2) c) det)) :=
        zEq_trans _ (zMul (zNeg (zMul (zOfNat 2) c)) det) _ (zEq_mul _ _ _ _ s1 (zEq_refl det)) (zNeg_mul _ det)
      exact zEq_trans _ (zMul (zNeg (zMul (zMul (zOfNat 2) c) det)) q) _
        (zEq_mul _ _ _ _ s2 (zEq_refl q)) (zNeg_mul _ q)
    have hnegSq : zEq
        (zMul (zMul (zMul (zMul (zNegNat 2) c) det) q) (zMul (zMul (zMul (zNegNat 2) c) det) q))
        (zMul (zMul (zMul (zMul (zOfNat 2) c) det) q) (zMul (zMul (zMul (zOfNat 2) c) det) q)) :=
      zEq_trans _ (zMul (zNeg (zMul (zMul (zMul (zOfNat 2) c) det) q))
                        (zNeg (zMul (zMul (zMul (zOfNat 2) c) det) q))) _
        (zEq_mul _ _ _ _ hne hne)
        (zEq_trans _ (zNeg (zMul (zMul (zMul (zMul (zOfNat 2) c) det) q)
                                 (zNeg (zMul (zMul (zMul (zOfNat 2) c) det) q)))) _
          (zNeg_mul _ _)
          (zEq_trans _ (zNeg (zNeg (zMul (zMul (zMul (zMul (zOfNat 2) c) det) q)
                                        (zMul (zMul (zMul (zOfNat 2) c) det) q)))) _
            (zEq_neg _ _ (zMul_neg _ _))
            (zNeg_neg _)))
    have h2c : zEq (zMul (zMul (zOfNat 2) c) (zMul (zOfNat 2) c)) (zMul (zOfNat 4) (zMul c c)) :=
      zEq_trans _ (zMul (zOfNat 2) (zMul c (zMul (zOfNat 2) c))) _ (zMul_assoc (zOfNat 2) c _)
        (zEq_trans _ (zMul (zOfNat 2) (zMul (zMul (zOfNat 2) c) c)) _
          (zEq_mul_left (zOfNat 2) _ _ (zMul_comm c _))
          (zEq_trans _ (zMul (zOfNat 2) (zMul (zOfNat 2) (zMul c c))) _
            (zEq_mul_left (zOfNat 2) _ _ (zMul_assoc (zOfNat 2) c c))
            (zEq_symm _ _ (zMul_assoc (zOfNat 2) (zOfNat 2) (zMul c c)))))
    have hcd : zEq (zMul (zMul (zMul (zOfNat 2) c) det) (zMul (zMul (zOfNat 2) c) det))
                   (zMul (zOfNat 4) (zMul (zMul c c) (zMul det det))) :=
      zEq_trans _ (zMul (zMul (zOfNat 2) c) (zMul det (zMul (zMul (zOfNat 2) c) det))) _
        (zMul_assoc (zMul (zOfNat 2) c) det _)
        (zEq_trans _ (zMul (zMul (zOfNat 2) c) (zMul (zMul (zMul (zOfNat 2) c) det) det)) _
          (zEq_mul_left _ _ _ (zMul_comm det _))
          (zEq_trans _ (zMul (zMul (zMul (zOfNat 2) c) (zMul (zMul (zOfNat 2) c) det)) det) _
            (zEq_symm _ _ (zMul_assoc _ _ det))
            (zEq_trans _ (zMul (zMul (zMul (zMul (zOfNat 2) c) (zMul (zOfNat 2) c)) det) det) _
              (zEq_mul _ _ _ _ (zEq_symm _ _ (zMul_assoc _ _ det)) (zEq_refl det))
              (zEq_trans _ (zMul (zMul (zMul (zOfNat 2) c) (zMul (zOfNat 2) c)) (zMul det det)) _
                (zMul_assoc _ det det)
                (zEq_trans _ (zMul (zMul (zOfNat 4) (zMul c c)) (zMul det det)) _
                  (zEq_mul _ _ _ _ h2c (zEq_refl _))
                  (zMul_assoc (zOfNat 4) (zMul c c) (zMul det det)))))))
    have hsq2 : zEq (zMul (zMul (zMul (zMul (zOfNat 2) c) det) q)
                          (zMul (zMul (zMul (zOfNat 2) c) det) q))
                    (zMul (zOfNat 4) (zMul (zMul (zMul c c) (zMul det det)) (zMul q q))) :=
      zEq_trans _ (zMul (zMul (zMul (zOfNat 2) c) det) (zMul q (zMul (zMul (zMul (zOfNat 2) c) det) q))) _
        (zMul_assoc _ q _)
        (zEq_trans _ (zMul (zMul (zMul (zOfNat 2) c) det) (zMul (zMul (zMul (zMul (zOfNat 2) c) det) q) q)) _
          (zEq_mul_left _ _ _ (zMul_comm q _))
          (zEq_trans _ (zMul (zMul (zMul (zMul (zOfNat 2) c) det) (zMul (zMul (zMul (zOfNat 2) c) det) q)) q) _
            (zEq_symm _ _ (zMul_assoc _ _ q))
            (zEq_trans _ (zMul (zMul (zMul (zMul (zMul (zOfNat 2) c) det) (zMul (zMul (zOfNat 2) c) det)) q) q) _
              (zEq_mul _ _ _ _ (zEq_symm _ _ (zMul_assoc _ _ q)) (zEq_refl q))
              (zEq_trans _ (zMul (zMul (zMul (zMul (zOfNat 2) c) det) (zMul (zMul (zOfNat 2) c) det)) (zMul q q)) _
                (zMul_assoc _ q q)
                (zEq_trans _ (zMul (zMul (zOfNat 4) (zMul (zMul c c) (zMul det det))) (zMul q q)) _
                  (zEq_mul _ _ _ _ hcd (zEq_refl _))
                  (zMul_assoc (zOfNat 4) _ (zMul q q)))))))
    refine zEq_trans _ (zMul (zOfNat 3) (zMul (zMul (zMul (zMul (zNegNat 2) c) det) q)
                                              (zMul (zMul (zMul (zNegNat 2) c) det) q))) _
      (zMul_assoc (zOfNat 3) _ _) ?_
    refine zEq_trans _ (zMul (zOfNat 3) (zMul (zOfNat 4) (zMul (zMul (zMul c c) (zMul det det)) (zMul q q)))) _
      (zEq_mul_left (zOfNat 3) _ _ (zEq_trans _ _ _ hnegSq hsq2)) ?_
    exact zEq_symm _ _ (zMul_assoc (zOfNat 3) (zOfNat 4) _)
  exact zEq_trans _ (zSub canon canon) _ (zEq_sub _ _ _ _ hl hr) (zSub_self canon)

def det3Z (u v w : Z × Z × Z) : Z :=
  zAdd
    (zSub
      (zMul u.1 (zSub (zMul v.2.1 w.2.2) (zMul v.2.2 w.2.1)))
      (zMul u.2.1 (zSub (zMul v.1 w.2.2) (zMul v.2.2 w.1))))
    (zMul u.2.2 (zSub (zMul v.1 w.2.1) (zMul v.2.1 w.1)))

/-- Theorem 12: Discrete Frenet torsion determinant vanishes identically on EVERY planar
    curve `(rx(t), ry(t), z0)` regardless of curvature, while the 3D discrete helix
    `(t, t², t³)` has exact non-zero torsion determinant `12`. -/
theorem frenet_planar_zero_and_helix_nonzero (rx ry : Z → Z) (z0 t : Z) :
    zEq (det3Z
          (d1 rx t, d1 ry t, d1 (fun _ => z0) t)
          (d2 rx t, d2 ry t, d2 (fun _ => z0) t)
          (d3 rx t, d3 ry t, d3 (fun _ => z0) t))
        zZero ∧
    zEq (det3Z
          (d1 (fun s => s) zZero, d1 (fun s => zMul s s) zZero, d1 (fun s => zMul (zMul s s) s) zZero)
          (d2 (fun s => s) zZero, d2 (fun s => zMul s s) zZero, d2 (fun s => zMul (zMul s s) s) zZero)
          (d3 (fun s => s) zZero, d3 (fun s => zMul s s) zZero, d3 (fun s => zMul (zMul s s) s) zZero))
        (zOfNat 12) := by
  constructor
  · unfold det3Z
    have hz1 : zEq (d1 (fun _ => z0) t) zZero := d1_const z0 t
    have hz2 : zEq (d2 (fun _ => z0) t) zZero := by
      unfold d2
      exact zEq_trans _ _ _ (d1_congr _ (fun _ => zZero) (fun s => d1_const z0 s) t) (d1_const zZero t)
    have hz3 : zEq (d3 (fun _ => z0) t) zZero := by
      unfold d3 d2
      have h2z : ∀ s, zEq (d1 (d1 (fun _ => z0)) s) zZero := fun s =>
        zEq_trans _ _ _ (d1_congr _ (fun _ => zZero) (fun r => d1_const z0 r) s) (d1_const zZero s)
      exact zEq_trans _ _ _ (d1_congr _ (fun _ => zZero) h2z t) (d1_const zZero t)
    have ht1 : zEq (zMul (d1 rx t) (zSub (zMul (d2 ry t) (d3 (fun _ => z0) t)) (zMul (d2 (fun _ => z0) t) (d3 ry t)))) zZero := by
      have hm1 : zEq (zMul (d2 ry t) (d3 (fun _ => z0) t)) zZero :=
        zEq_trans _ (zMul (d2 ry t) zZero) _ (zEq_mul_left _ _ _ hz3) (zMul_zero _)
      have hm2 : zEq (zMul (d2 (fun _ => z0) t) (d3 ry t)) zZero :=
        zEq_trans _ (zMul zZero (d3 ry t)) _ (zEq_mul _ _ _ _ hz2 (zEq_refl _)) (zZero_mul _)
      exact zEq_trans _ (zMul (d1 rx t) zZero) _
        (zEq_mul_left _ _ _ (zEq_trans _ (zSub zZero zZero) _ (zEq_sub _ _ _ _ hm1 hm2) rfl))
        (zMul_zero _)
    have ht2 : zEq (zMul (d1 ry t) (zSub (zMul (d2 rx t) (d3 (fun _ => z0) t)) (zMul (d2 (fun _ => z0) t) (d3 rx t)))) zZero := by
      have hm1 : zEq (zMul (d2 rx t) (d3 (fun _ => z0) t)) zZero :=
        zEq_trans _ (zMul (d2 rx t) zZero) _ (zEq_mul_left _ _ _ hz3) (zMul_zero _)
      have hm2 : zEq (zMul (d2 (fun _ => z0) t) (d3 rx t)) zZero :=
        zEq_trans _ (zMul zZero (d3 rx t)) _ (zEq_mul _ _ _ _ hz2 (zEq_refl _)) (zZero_mul _)
      exact zEq_trans _ (zMul (d1 ry t) zZero) _
        (zEq_mul_left _ _ _ (zEq_trans _ (zSub zZero zZero) _ (zEq_sub _ _ _ _ hm1 hm2) rfl))
        (zMul_zero _)
    have ht3 : zEq (zMul (d1 (fun _ => z0) t) (zSub (zMul (d2 rx t) (d3 ry t)) (zMul (d2 ry t) (d3 rx t)))) zZero :=
      zEq_trans _ (zMul zZero _) _ (zEq_mul _ _ _ _ hz1 (zEq_refl _)) (zZero_mul _)
    exact zEq_trans _ (zAdd (zSub zZero zZero) zZero) _
      (zEq_add _ _ _ _ (zEq_sub _ _ _ _ ht1 ht2) ht3) rfl
  · rfl

/-- Theorem 13: Minimal 3-cycle simplicial holonomy vanishes identically for every
    gradient / potential field (`delta_1 (delta_0 phi) = 0`), grounding `P429` & `quotient-lp`. -/
theorem holonomy3_gradient_zero {V : Type} (phi : V → Z) (x y z : V) :
    zEq (zAdd (zAdd (zSub (phi y) (phi x)) (zSub (phi z) (phi y))) (zSub (phi x) (phi z))) zZero := by
  change ((phi y).pos + (phi x).neg) + ((phi z).pos + (phi y).neg) + ((phi x).pos + (phi z).neg) + 0 =
         0 + (((phi y).neg + (phi x).pos) + ((phi z).neg + (phi y).pos) + ((phi x).neg + (phi z).pos))
  rw [Nat.add_zero, Nat.zero_add]
  -- (y.pos + x.neg) + (z.pos + y.neg) + (x.pos + z.neg) = (y.neg + x.pos) + (z.neg + y.pos) + (x.neg + z.pos)
  have hl :
      (phi y).pos + (phi x).neg + ((phi z).pos + (phi y).neg) + ((phi x).pos + (phi z).neg) =
      ((phi x).pos + (phi y).pos + (phi z).pos) + ((phi x).neg + (phi y).neg + (phi z).neg) := by
    rw [nat_add_four_swap (phi y).pos (phi x).neg (phi z).pos (phi y).neg]
    rw [nat_add_four_swap ((phi y).pos + (phi z).pos) ((phi x).neg + (phi y).neg) (phi x).pos (phi z).neg]
    rw [Nat.add_comm ((phi y).pos + (phi z).pos) (phi x).pos, ← Nat.add_assoc (phi x).pos (phi y).pos (phi z).pos]
  have hr :
      (phi y).neg + (phi x).pos + ((phi z).neg + (phi y).pos) + ((phi x).neg + (phi z).pos) =
      ((phi x).pos + (phi y).pos + (phi z).pos) + ((phi x).neg + (phi y).neg + (phi z).neg) := by
    rw [nat_add_four_swap (phi y).neg (phi x).pos (phi z).neg (phi y).pos]
    rw [nat_add_four_swap ((phi y).neg + (phi z).neg) ((phi x).pos + (phi y).pos) (phi x).neg (phi z).pos]
    rw [Nat.add_comm ((phi y).neg + (phi z).neg) (phi x).neg, ← Nat.add_assoc (phi x).neg (phi y).neg (phi z).neg]
    rw [Nat.add_comm ((phi x).neg + (phi y).neg + (phi z).neg) ((phi x).pos + (phi y).pos + (phi z).pos)]
  rw [hl, hr]

end ThirdOrderPrinciple
