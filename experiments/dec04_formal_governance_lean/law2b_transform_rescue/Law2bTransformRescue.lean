/-
Aletheia Law 2b Formal Verification: Anti-Premature-Abandonment & Transformational-Rescue
State Machine (`Gate-34`).

Pure-`Init` Lean `4.36.0` formalization with:
  - Zero external packages / zero Mathlib
  - Zero `sorry`, `admit`, `axiom`, `unsafe`, `native_decide`, `grind`, `simp`, `dsimp`,
    `decide`, `set_option`, `import`
  - Zero axioms across EVERY public theorem (literal `[]` — zero `Classical.choice`,
    zero `propext`, zero `Quot.sound`)

Scope note: This specification models the discrete Law 2b pursuit/rescue/closure state
machine (`PursuitState`, `TransformKind`, `ObstructionCert`, `SystemComplexity`,
`ClosureScope`, `Step`, `Law2bCompliant`, `Law2bTrace`, `UnconstrainedTrace`). Runtime
scanning of study reports, verdicts, and `AUDIT_LOG.md` snippets for premature `FALSIFIED`
closures without transformational rescue or explicit obstruction is separately implemented
and R5-tested in `aletheia.law2b_rescue_guard` (`Gate-34`).
-/

namespace Law2bTransformRescue

/-- Strength of observed empirical/structural signal at an initial miss. -/
inductive SignalStrength where
  | NoSignal
  | PromisingOrPartial
  deriving Repr, DecidableEq

/-- Diagnosed failure mode when an initial literal probe misses its target. -/
inductive FailureMode where
  | CoordinateMismatch
  | OrderLag
  | ThresholdOrScaleShift
  | IsolatedAblationOversimplification
  | UnpreconditionedOrPrimalWall
  | HardStructuralWall
  deriving Repr, DecidableEq

/-- Canonical transformational rescue families required before closing a promising near-miss
    without a hard mathematical obstruction proof (Law 2b). -/
inductive TransformKind where
  | CoordinateOrGaugeSplit
  | HigherOrderDerivative
  | ScaleOrKrylovThreshold
  | MultiPartCoupling
  | DualOrPreconditioner
  deriving Repr, DecidableEq

/-- Formal obstruction certificate proving a hard mathematical or physical impossibility
    under verified invariance conditions. -/
structure ObstructionCert where
  certId : Nat
  invarianceChecked : Bool
  isHardImpossibility : Bool
  deriving Repr, DecidableEq

/-- Validity predicate for an obstruction certificate: both invariance checking and hard
    impossibility status must hold. -/
def ObstructionCert.isValid (cert : ObstructionCert) : Prop :=
  cert.invarianceChecked = true ∧ cert.isHardImpossibility = true

/-- Scope of an honest `FALSIFIED` closure: either full-system impossibility or scoped
    explicitly to a simplified isolated ablation model. -/
inductive ClosureScope where
  | FullSystemImpossibility
  | SimplifiedModelScope
  deriving Repr, DecidableEq

/-- Structural complexity of the target system vs degrees of freedom tested in the probe. -/
structure SystemComplexity where
  subsystemCount : Nat
  testedDof : Nat
  deriving Repr, DecidableEq

/-- Returns `true` iff the target biological/physical system has at least 2 interacting
    subsystems (`subsystemCount >= 2`). -/
def isMultiPartSystem (sys : SystemComplexity) : Bool :=
  match sys.subsystemCount with
  | 0 => false
  | 1 => false
  | _ => true

/-- Returns `true` iff the probe evaluated only a 1-DOF isolated ablation (`testedDof = 1`). -/
def isOneDofAblation (sys : SystemComplexity) : Bool :=
  match sys.testedDof with
  | 1 => true
  | _ => false

/-- Returns `true` iff a multi-part system was tested purely via a 1-DOF isolated ablation. -/
def isOversimplifiedSlice (sys : SystemComplexity) : Bool :=
  match isMultiPartSystem sys with
  | true => isOneDofAblation sys
  | false => false

/-- Anti-oversimplification closure-scope contract when no hard obstruction certificate
    has been proved: closing a multi-part system purely from a 1-DOF isolated ablation
    MUST be scoped as `SimplifiedModelScope` (cannot claim `FullSystemImpossibility`). -/
def scopeAllowedWithoutObstruction (sys : SystemComplexity) (scope : ClosureScope) : Prop :=
  isOversimplifiedSlice sys = true → scope = .SimplifiedModelScope

/-- Lifecycle states of the Law 2b Anti-Premature-Abandonment State Machine. -/
inductive PursuitState where
  | ActivePursuit
  | InitialMiss (signal : SignalStrength) (failureMode : FailureMode)
  | TransformRescueAttempted (transformKind : TransformKind)
  | ObstructionProved (obstructionCert : ObstructionCert)
  | RescuedPass (transformKind : TransformKind)
  | ClosedFalsifiedHonest (scope : ClosureScope)
  deriving Repr, DecidableEq

/-- Actions in the pursuit transition system, including the banned `Gate-34`
    `PrematureDismissal` shortcut so policy enforcement is genuinely load-bearing. -/
inductive PursuitAction where
  | ObserveInitialMiss (signal : SignalStrength) (failureMode : FailureMode)
  | AttemptTransformRescue (kind : TransformKind)
  | ProveObstruction (cert : ObstructionCert)
  | ConfirmRescuePass (kind : TransformKind)
  | CloseAfterFailedRescue (sys : SystemComplexity) (scope : ClosureScope)
  | CloseAfterObstruction (cert : ObstructionCert) (scope : ClosureScope)
  | CloseNoSignal (sys : SystemComplexity) (scope : ClosureScope)
  | PrematureDismissal (scope : ClosureScope)
  deriving Repr, DecidableEq

/-- Full unconstrained single-step transition relation `Step s act s'`.
    Includes both Law-2b-compliant rescue/obstruction/honest-closure steps AND the
    banned `Gate-34` `prematureDismissal` shortcut from `InitialMiss .PromisingOrPartial`
    directly to `ClosedFalsifiedHonest`. -/
inductive Step : PursuitState → PursuitAction → PursuitState → Prop where
  | observeMiss (sig : SignalStrength) (fm : FailureMode) :
      Step .ActivePursuit (.ObserveInitialMiss sig fm) (.InitialMiss sig fm)
  | attemptTransform (sig : SignalStrength) (fm : FailureMode) (kind : TransformKind) :
      Step (.InitialMiss sig fm) (.AttemptTransformRescue kind) (.TransformRescueAttempted kind)
  | chainTransform (k1 k2 : TransformKind) :
      Step (.TransformRescueAttempted k1) (.AttemptTransformRescue k2) (.TransformRescueAttempted k2)
  | proveObstructionFromMiss (sig : SignalStrength) (fm : FailureMode) (cert : ObstructionCert)
      (hval : cert.isValid) :
      Step (.InitialMiss sig fm) (.ProveObstruction cert) (.ObstructionProved cert)
  | proveObstructionFromTransform (kind : TransformKind) (cert : ObstructionCert)
      (hval : cert.isValid) :
      Step (.TransformRescueAttempted kind) (.ProveObstruction cert) (.ObstructionProved cert)
  | confirmRescue (kind : TransformKind) :
      Step (.TransformRescueAttempted kind) (.ConfirmRescuePass kind) (.RescuedPass kind)
  | closeAfterFailedRescue (kind : TransformKind) (sys : SystemComplexity) (scope : ClosureScope) :
      Step (.TransformRescueAttempted kind) (.CloseAfterFailedRescue sys scope)
        (.ClosedFalsifiedHonest scope)
  | closeAfterObstruction (cert : ObstructionCert) (scope : ClosureScope) (hval : cert.isValid) :
      Step (.ObstructionProved cert) (.CloseAfterObstruction cert scope)
        (.ClosedFalsifiedHonest scope)
  | closeNoSignal (fm : FailureMode) (sys : SystemComplexity) (scope : ClosureScope) :
      Step (.InitialMiss .NoSignal fm) (.CloseNoSignal sys scope) (.ClosedFalsifiedHonest scope)
  | prematureDismissal (fm : FailureMode) (scope : ClosureScope) :
      Step (.InitialMiss .PromisingOrPartial fm) (.PrematureDismissal scope)
        (.ClosedFalsifiedHonest scope)

/-- Law 2b / `Gate-34` compliance policy on actions:
    1. Strictly forbids `PrematureDismissal` (no constructor exists for it).
    2. Enforces `scopeAllowedWithoutObstruction` on non-obstruction closures so a 1-DOF
       isolated ablation of a multi-part system must flag `SimplifiedModelScope`.
    3. Requires `cert.isValid` on obstruction proofs and obstruction-backed closures. -/
inductive Law2bCompliant : PursuitAction → Prop where
  | observeMiss (sig : SignalStrength) (fm : FailureMode) :
      Law2bCompliant (.ObserveInitialMiss sig fm)
  | attemptTransform (kind : TransformKind) :
      Law2bCompliant (.AttemptTransformRescue kind)
  | proveObstruction (cert : ObstructionCert) (hval : cert.isValid) :
      Law2bCompliant (.ProveObstruction cert)
  | confirmRescue (kind : TransformKind) :
      Law2bCompliant (.ConfirmRescuePass kind)
  | closeAfterFailedRescue (sys : SystemComplexity) (scope : ClosureScope)
      (hscope : scopeAllowedWithoutObstruction sys scope) :
      Law2bCompliant (.CloseAfterFailedRescue sys scope)
  | closeAfterObstruction (cert : ObstructionCert) (scope : ClosureScope)
      (hval : cert.isValid) :
      Law2bCompliant (.CloseAfterObstruction cert scope)
  | closeNoSignal (sys : SystemComplexity) (scope : ClosureScope)
      (hscope : scopeAllowedWithoutObstruction sys scope) :
      Law2bCompliant (.CloseNoSignal sys scope)

/-- Multi-step execution trace governed by Law 2b (`Law2bCompliant` holds at every step). -/
inductive Law2bTrace : PursuitState → List PursuitAction → PursuitState → Prop where
  | refl (s : PursuitState) : Law2bTrace s [] s
  | step {s1 s2 s3 : PursuitState} {act : PursuitAction} {rest : List PursuitAction}
      (hstep : Step s1 act s2)
      (hpol : Law2bCompliant act)
      (htail : Law2bTrace s2 rest s3) :
      Law2bTrace s1 (act :: rest) s3

/-- Multi-step execution trace WITHOUT the Law 2b compliance guard (counterfactual baseline
    showing that `Law2bCompliant` is genuinely load-bearing). -/
inductive UnconstrainedTrace : PursuitState → List PursuitAction → PursuitState → Prop where
  | refl (s : PursuitState) : UnconstrainedTrace s [] s
  | step {s1 s2 s3 : PursuitState} {act : PursuitAction} {rest : List PursuitAction}
      (hstep : Step s1 act s2)
      (htail : UnconstrainedTrace s2 rest s3) :
      UnconstrainedTrace s1 (act :: rest) s3

/-- Witness predicate: an action list explicitly executes either a transformational rescue
    attempt (`AttemptTransformRescue`) or a valid obstruction proof (`ProveObstruction`). -/
inductive PassedThroughRescueOrObstruction : List PursuitAction → Prop where
  | viaTransform (kind : TransformKind) (rest : List PursuitAction) :
      PassedThroughRescueOrObstruction (.AttemptTransformRescue kind :: rest)
  | viaObstruction (cert : ObstructionCert) (hval : cert.isValid) (rest : List PursuitAction) :
      PassedThroughRescueOrObstruction (.ProveObstruction cert :: rest)
  | later (act : PursuitAction) {rest : List PursuitAction}
      (h : PassedThroughRescueOrObstruction rest) :
      PassedThroughRescueOrObstruction (act :: rest)

/-- Witness predicate: an action list contains a valid `ProveObstruction cert` step. -/
inductive HasValidObstructionProof : List PursuitAction → Prop where
  | here (cert : ObstructionCert) (hval : cert.isValid) (rest : List PursuitAction) :
      HasValidObstructionProof (.ProveObstruction cert :: rest)
  | later (act : PursuitAction) {rest : List PursuitAction}
      (h : HasValidObstructionProof rest) :
      HasValidObstructionProof (act :: rest)

/-- Predicate asserting that every non-obstruction closure in `acts` was evaluated strictly
    on system complexity `sys`. -/
inductive OnlyTestedSystem (sys : SystemComplexity) : List PursuitAction → Prop where
  | nil : OnlyTestedSystem sys []
  | consOther {act : PursuitAction} {rest : List PursuitAction}
      (hmatch : ∀ s sc, act = .CloseAfterFailedRescue s sc → s = sys)
      (hnosig : ∀ s sc, act = .CloseNoSignal s sc → s = sys)
      (htail : OnlyTestedSystem sys rest) :
      OnlyTestedSystem sys (act :: rest)

/-- State predicate excluding terminal closed states and already-proved obstruction states. -/
def NotClosedOrObstructed : PursuitState → Prop
  | .ActivePursuit => True
  | .InitialMiss _ _ => True
  | .TransformRescueAttempted _ => True
  | .ObstructionProved _ => False
  | .RescuedPass _ => True
  | .ClosedFalsifiedHonest _ => False

/- =========================================================================
   THEOREM GROUP 1: Anti-Premature-Abandonment (`no_premature_close`)
   ========================================================================= -/

/-- Theorem 1 (`no_direct_premature_close` — 1-Step Direct Abandonment Impossibility):
    No single Law-2b-compliant step can jump directly from `InitialMiss .PromisingOrPartial fm`
    to `ClosedFalsifiedHonest scope` for any failure mode or closure scope. -/
theorem no_direct_premature_close (fm : FailureMode) (act : PursuitAction) (scope : ClosureScope)
    (hstep : Step (.InitialMiss .PromisingOrPartial fm) act (.ClosedFalsifiedHonest scope))
    (hpol : Law2bCompliant act) : False := by
  cases hstep with
  | prematureDismissal =>
      cases hpol

/-- Theorem 2 (`no_premature_close` — Full Arbitrary-Length Trace Gate):
    `ClosedFalsifiedHonest` is unreachable from `InitialMiss .PromisingOrPartial fm` along
    ANY Law-2b-compliant trace of arbitrary length without passing through EITHER
    `TransformRescueAttempted kind` OR a valid `ObstructionProved cert` (proved at BOTH
    the action-trace level AND the intermediate-state decomposition level). -/
theorem no_premature_close (fm : FailureMode) (acts : List PursuitAction) (scope : ClosureScope)
    (htr : Law2bTrace (.InitialMiss .PromisingOrPartial fm) acts (.ClosedFalsifiedHonest scope)) :
    PassedThroughRescueOrObstruction acts ∧
    ∃ pre post sMid,
      acts = pre ++ post ∧
      Law2bTrace (.InitialMiss .PromisingOrPartial fm) pre sMid ∧
      Law2bTrace sMid post (.ClosedFalsifiedHonest scope) ∧
      ((∃ k, sMid = .TransformRescueAttempted k) ∨
       (∃ c, sMid = .ObstructionProved c ∧ c.isValid)) := by
  cases htr with
  | step hstep hpol htail =>
      cases hstep with
      | attemptTransform _ _ kind =>
          exact ⟨PassedThroughRescueOrObstruction.viaTransform kind _,
                 [.AttemptTransformRescue kind], _, .TransformRescueAttempted kind,
                 rfl,
                 Law2bTrace.step (Step.attemptTransform .PromisingOrPartial fm kind) hpol
                   (Law2bTrace.refl (.TransformRescueAttempted kind)),
                 htail,
                 Or.inl ⟨kind, rfl⟩⟩
      | proveObstructionFromMiss _ _ cert hval =>
          exact ⟨PassedThroughRescueOrObstruction.viaObstruction cert hval _,
                 [.ProveObstruction cert], _, .ObstructionProved cert,
                 rfl,
                 Law2bTrace.step (Step.proveObstructionFromMiss .PromisingOrPartial fm cert hval) hpol
                   (Law2bTrace.refl (.ObstructionProved cert)),
                 htail,
                 Or.inr ⟨cert, rfl, hval⟩⟩
      | prematureDismissal =>
          cases hpol

/-- Theorem 3 (`no_premature_close_from_active` — End-to-End Trace from `ActivePursuit`):
    Any Law-2b-compliant trace starting at `ActivePursuit` whose first step observes a
    `PromisingOrPartial` initial miss and eventually reaches `ClosedFalsifiedHonest` MUST
    pass through either `TransformRescueAttempted` or a valid `ObstructionProved`. -/
theorem no_premature_close_from_active (fm : FailureMode) (rest : List PursuitAction)
    (scope : ClosureScope)
    (htr : Law2bTrace .ActivePursuit (.ObserveInitialMiss .PromisingOrPartial fm :: rest)
             (.ClosedFalsifiedHonest scope)) :
    PassedThroughRescueOrObstruction (.ObserveInitialMiss .PromisingOrPartial fm :: rest) := by
  cases htr with
  | step hstep _ htail =>
      cases hstep with
      | observeMiss =>
          exact PassedThroughRescueOrObstruction.later
            (.ObserveInitialMiss .PromisingOrPartial fm)
            (no_premature_close fm rest scope htail).1

/-- Theorem 4 (`unconstrained_permits_premature_close` — Non-Tautology Separation):
    Omitting `Law2bCompliant` allows `UnconstrainedTrace` to jump directly from
    `InitialMiss .PromisingOrPartial fm` to `ClosedFalsifiedHonest scope` in 1 step
    WITHOUT attempting any transform rescue or proving any obstruction. This proves
    `Law2bCompliant` is genuinely load-bearing in Theorems 1–3. -/
theorem unconstrained_permits_premature_close (fm : FailureMode) (scope : ClosureScope) :
    UnconstrainedTrace (.InitialMiss .PromisingOrPartial fm) [.PrematureDismissal scope]
      (.ClosedFalsifiedHonest scope) ∧
    ¬ PassedThroughRescueOrObstruction [.PrematureDismissal scope] := by
  refine ⟨UnconstrainedTrace.step (Step.prematureDismissal fm scope)
            (UnconstrainedTrace.refl (.ClosedFalsifiedHonest scope)), ?_⟩
  intro hpass
  cases hpass with
  | later _ htail =>
      cases htail

/- =========================================================================
   THEOREM GROUP 2: Honesty Preservation (No Sunk-Cost Infinite Loop)
   ========================================================================= -/

/-- Theorem 5 (`transform_unlock_preserves_honesty` — Law 3/4 Honesty After Failed Rescue):
    If a `TransformRescueAttempted kind` still fails under matched controls,
    `ClosedFalsifiedHonest` IS cleanly reachable in 1 compliant step for any valid closure
    scope (and unconditionally for `SimplifiedModelScope` on every system), AND reachable
    in 2 compliant steps from `InitialMiss .PromisingOrPartial fm`. This prevents infinite
    sunk-cost rescue loops while keeping Law 3/4 honesty intact. -/
theorem transform_unlock_preserves_honesty (fm : FailureMode) (kind : TransformKind)
    (sys : SystemComplexity) (scope : ClosureScope)
    (hscope : scopeAllowedWithoutObstruction sys scope) :
    Law2bTrace (.TransformRescueAttempted kind) [.CloseAfterFailedRescue sys scope]
      (.ClosedFalsifiedHonest scope) ∧
    Law2bTrace (.InitialMiss .PromisingOrPartial fm)
      [.AttemptTransformRescue kind, .CloseAfterFailedRescue sys scope]
      (.ClosedFalsifiedHonest scope) ∧
    Law2bTrace (.TransformRescueAttempted kind) [.CloseAfterFailedRescue sys .SimplifiedModelScope]
      (.ClosedFalsifiedHonest .SimplifiedModelScope) :=
  ⟨Law2bTrace.step (Step.closeAfterFailedRescue kind sys scope)
      (Law2bCompliant.closeAfterFailedRescue sys scope hscope)
      (Law2bTrace.refl (.ClosedFalsifiedHonest scope)),
   Law2bTrace.step (Step.attemptTransform .PromisingOrPartial fm kind)
      (Law2bCompliant.attemptTransform kind)
      (Law2bTrace.step (Step.closeAfterFailedRescue kind sys scope)
        (Law2bCompliant.closeAfterFailedRescue sys scope hscope)
        (Law2bTrace.refl (.ClosedFalsifiedHonest scope))),
   Law2bTrace.step (Step.closeAfterFailedRescue kind sys .SimplifiedModelScope)
      (Law2bCompliant.closeAfterFailedRescue sys .SimplifiedModelScope (fun _ => rfl))
      (Law2bTrace.refl (.ClosedFalsifiedHonest .SimplifiedModelScope))⟩

/-- Theorem 6 (`obstruction_enables_full_honest_close` — Valid Obstruction Closure):
    A valid hard obstruction certificate (`invarianceChecked = true ∧ isHardImpossibility = true`)
    permits clean `ClosedFalsifiedHonest .FullSystemImpossibility` closure in 1 step from
    `ObstructionProved cert` and in 2 compliant steps from `InitialMiss sig fm`. -/
theorem obstruction_enables_full_honest_close (sig : SignalStrength) (fm : FailureMode)
    (cert : ObstructionCert) (hval : cert.isValid) :
    Law2bTrace (.ObstructionProved cert) [.CloseAfterObstruction cert .FullSystemImpossibility]
      (.ClosedFalsifiedHonest .FullSystemImpossibility) ∧
    Law2bTrace (.InitialMiss sig fm)
      [.ProveObstruction cert, .CloseAfterObstruction cert .FullSystemImpossibility]
      (.ClosedFalsifiedHonest .FullSystemImpossibility) :=
  ⟨Law2bTrace.step (Step.closeAfterObstruction cert .FullSystemImpossibility hval)
      (Law2bCompliant.closeAfterObstruction cert .FullSystemImpossibility hval)
      (Law2bTrace.refl (.ClosedFalsifiedHonest .FullSystemImpossibility)),
   Law2bTrace.step (Step.proveObstructionFromMiss sig fm cert hval)
      (Law2bCompliant.proveObstruction cert hval)
      (Law2bTrace.step (Step.closeAfterObstruction cert .FullSystemImpossibility hval)
        (Law2bCompliant.closeAfterObstruction cert .FullSystemImpossibility hval)
        (Law2bTrace.refl (.ClosedFalsifiedHonest .FullSystemImpossibility)))⟩

/- =========================================================================
   THEOREM GROUP 3: Anti-Oversimplification Guard (`oversimplification_guard`)
   ========================================================================= -/

/-- Internal helper: no `Step` leaves `RescuedPass` or `ClosedFalsifiedHonest`. -/
private theorem no_step_from_rescued {k : TransformKind} {act : PursuitAction} {s' : PursuitState}
    (h : Step (.RescuedPass k) act s') : False := by
  cases h

private theorem no_step_from_closed {sc : ClosureScope} {act : PursuitAction} {s' : PursuitState}
    (h : Step (.ClosedFalsifiedHonest sc) act s') : False := by
  cases h

/-- Internal helper: any `Law2bTrace` from a non-closed, non-obstructed state to
    `ClosedFalsifiedHonest .FullSystemImpossibility` where all non-obstruction closures
    test only an oversimplified 1-DOF slice of a multi-part system MUST contain a valid
    `ProveObstruction` step. -/
private theorem full_close_from_oversimplified_requires_obstruction
    {s : PursuitState} {acts : List PursuitAction} {sEnd : PursuitState}
    (htr : Law2bTrace s acts sEnd)
    (hend : sEnd = .ClosedFalsifiedHonest .FullSystemImpossibility)
    (hnot : NotClosedOrObstructed s)
    (sys : SystemComplexity)
    (hover : isOversimplifiedSlice sys = true)
    (honly : OnlyTestedSystem sys acts) :
    HasValidObstructionProof acts := by
  induction htr with
  | refl s0 =>
      cases hend
      exact False.elim hnot
  | step hstep hpol htail ih =>
      cases honly with
      | consOther hmatch hnosig htailOnly =>
          cases hstep with
          | observeMiss sig fm =>
              exact HasValidObstructionProof.later (.ObserveInitialMiss sig fm)
                (ih hend trivial htailOnly)
          | attemptTransform sig fm kind =>
              exact HasValidObstructionProof.later (.AttemptTransformRescue kind)
                (ih hend trivial htailOnly)
          | chainTransform k1 k2 =>
              exact HasValidObstructionProof.later (.AttemptTransformRescue k2)
                (ih hend trivial htailOnly)
          | proveObstructionFromMiss sig fm cert hval =>
              exact HasValidObstructionProof.here cert hval _
          | proveObstructionFromTransform kind cert hval =>
              exact HasValidObstructionProof.here cert hval _
          | confirmRescue kind =>
              cases htail with
              | refl =>
                  cases hend
              | step hnext _ _ =>
                  exact False.elim (no_step_from_rescued hnext)
          | closeAfterFailedRescue kind s' sc =>
              cases hpol with
              | closeAfterFailedRescue _ _ hscope =>
                  have heqSys : s' = sys := hmatch s' sc rfl
                  have hscSimp : sc = .SimplifiedModelScope := by
                    cases heqSys
                    exact hscope hover
                  cases htail with
                  | refl =>
                      cases hscSimp
                      cases hend
                  | step hnext _ _ =>
                      exact False.elim (no_step_from_closed hnext)
          | closeAfterObstruction cert sc hval =>
              exact False.elim hnot
          | closeNoSignal fm s' sc =>
              cases hpol with
              | closeNoSignal _ _ hscope =>
                  have heqSys : s' = sys := hnosig s' sc rfl
                  have hscSimp : sc = .SimplifiedModelScope := by
                    cases heqSys
                    exact hscope hover
                  cases htail with
                  | refl =>
                      cases hscSimp
                      cases hend
                  | step hnext _ _ =>
                      exact False.elim (no_step_from_closed hnext)
          | prematureDismissal fm sc =>
              cases hpol

/-- Theorem 7 (`oversimplification_action_requires_simplified_scope` — Step-Level Scope Guard):
    For any multi-part biological/physical system (`isMultiPartSystem sys = true`) tested
    purely via a 1-DOF isolated ablation (`isOneDofAblation sys = true`), any Law-2b-compliant
    non-obstruction closure (`CloseAfterFailedRescue` or `CloseNoSignal`) MUST flag
    `SimplifiedModelScope` and CANNOT claim `FullSystemImpossibility`. -/
theorem oversimplification_action_requires_simplified_scope (sys : SystemComplexity)
    (scope : ClosureScope)
    (hmulti : isMultiPartSystem sys = true)
    (hdof : isOneDofAblation sys = true)
    (hscope : scopeAllowedWithoutObstruction sys scope) :
    scope = .SimplifiedModelScope ∧ scope ≠ .FullSystemImpossibility := by
  have hover : isOversimplifiedSlice sys = true := by
    unfold isOversimplifiedSlice
    rw [hmulti]
    exact hdof
  have hsc : scope = .SimplifiedModelScope := hscope hover
  refine ⟨hsc, ?_⟩
  intro hfull
  have hcontra : ClosureScope.SimplifiedModelScope = ClosureScope.FullSystemImpossibility :=
    Eq.trans (Eq.symm hsc) hfull
  cases hcontra

/-- Theorem 8 (`oversimplification_guard` — Arbitrary-Length Trace Anti-Oversimplification):
    Closing a multi-part biological/physical system (`subsystemCount >= 2`) purely from a
    1-DOF isolated ablation (`testedDof = 1`) WITHOUT a hard obstruction proof CANNOT reach
    `ClosedFalsifiedHonest .FullSystemImpossibility` along ANY Law-2b-compliant trace of
    arbitrary length (from `ActivePursuit`, `InitialMiss`, or `TransformRescueAttempted`).
    Any honest closure without a hard obstruction proof MUST flag `SimplifiedModelScope`. -/
theorem oversimplification_guard (s : PursuitState) (acts : List PursuitAction)
    (sys : SystemComplexity)
    (hnot : NotClosedOrObstructed s)
    (hmulti : isMultiPartSystem sys = true)
    (hdof : isOneDofAblation sys = true)
    (honly : OnlyTestedSystem sys acts)
    (hnoObs : ¬ HasValidObstructionProof acts) :
    ¬ Law2bTrace s acts (.ClosedFalsifiedHonest .FullSystemImpossibility) := by
  intro htr
  have hover : isOversimplifiedSlice sys = true := by
    unfold isOversimplifiedSlice
    rw [hmulti]
    exact hdof
  exact hnoObs (full_close_from_oversimplified_requires_obstruction htr rfl hnot sys hover honly)

/-- Theorem 9 (`multipart_coupling_lifts_scope_restriction` — Anti-Oversimplification Unlock):
    When a probe actually tests coupled multi-part degrees of freedom (`testedDof >= 2`,
    i.e. `isOneDofAblation sys = false`), `isOversimplifiedSlice sys = false`, so after a
    failed `MultiPartCoupling` rescue attempt under matched controls, full-system closure
    `ClosedFalsifiedHonest .FullSystemImpossibility` IS cleanly reachable. -/
theorem multipart_coupling_lifts_scope_restriction (sys : SystemComplexity)
    (hnotOne : isOneDofAblation sys = false) :
    isOversimplifiedSlice sys = false ∧
    Law2bTrace (.TransformRescueAttempted .MultiPartCoupling)
      [.CloseAfterFailedRescue sys .FullSystemImpossibility]
      (.ClosedFalsifiedHonest .FullSystemImpossibility) := by
  have hoverFalse : isOversimplifiedSlice sys = false := by
    unfold isOversimplifiedSlice
    cases hmulti : isMultiPartSystem sys with
    | false => rfl
    | true => exact hnotOne
  have hscope : scopeAllowedWithoutObstruction sys .FullSystemImpossibility := by
    intro htrue
    have hcontra : false = true := Eq.trans (Eq.symm hoverFalse) htrue
    cases hcontra
  exact ⟨hoverFalse,
         Law2bTrace.step (Step.closeAfterFailedRescue .MultiPartCoupling sys .FullSystemImpossibility)
           (Law2bCompliant.closeAfterFailedRescue sys .FullSystemImpossibility hscope)
           (Law2bTrace.refl (.ClosedFalsifiedHonest .FullSystemImpossibility))⟩

/-- Theorem 10 (`all_five_transform_kinds_enable_rescue` — Complete Rescue Family Coverage):
    Every canonical Law 2b transform family (`CoordinateOrGaugeSplit`, `HigherOrderDerivative`,
    `ScaleOrKrylovThreshold`, `MultiPartCoupling`, `DualOrPreconditioner`) admits a clean
    2-step compliant rescue trace from `InitialMiss .PromisingOrPartial fm` to `RescuedPass`. -/
theorem all_five_transform_kinds_enable_rescue (fm : FailureMode) (kind : TransformKind) :
    Law2bTrace (.InitialMiss .PromisingOrPartial fm)
      [.AttemptTransformRescue kind, .ConfirmRescuePass kind]
      (.RescuedPass kind) :=
  Law2bTrace.step (Step.attemptTransform .PromisingOrPartial fm kind)
    (Law2bCompliant.attemptTransform kind)
    (Law2bTrace.step (Step.confirmRescue kind)
      (Law2bCompliant.confirmRescue kind)
      (Law2bTrace.refl (.RescuedPass kind)))

/- =========================================================================
   THEOREM GROUP 4: Law-2b Non-Vacuity Witnesses (Concrete Reachable Traces)
   ========================================================================= -/

/-- Concrete hard obstruction certificate (verified invariance + hard impossibility). -/
def witnessHardObstruction : ObstructionCert :=
  { certId := 3401, invarianceChecked := true, isHardImpossibility := true }

/-- Concrete multi-part biological/physical system tested via 1-DOF isolated ablation
    (5 coupled subsystems, 1-DOF isolated probe). -/
def witnessBioOversimplified : SystemComplexity :=
  { subsystemCount := 5, testedDof := 1 }

/-- Concrete multi-part biological/physical system tested with multi-part coupling
    (5 coupled subsystems, 3 coupled DOFs). -/
def witnessBioCoupled : SystemComplexity :=
  { subsystemCount := 5, testedDof := 3 }

/-- Theorem 11 (`law2b_non_vacuity_witness` — Concrete Reachable Execution Witnesses):
    Simultaneously exhibits concrete reachable traces on ground values proving:
      1. Successful `HigherOrderDerivative` (`vel -> accel -> jerk`) transform rescue:
         `ActivePursuit -> InitialMiss .PromisingOrPartial .OrderLag ->
          TransformRescueAttempted .HigherOrderDerivative -> RescuedPass .HigherOrderDerivative`;
      2. Successful `MultiPartCoupling` anti-oversimplification rescue:
         `InitialMiss .PromisingOrPartial .IsolatedAblationOversimplification ->
          TransformRescueAttempted .MultiPartCoupling -> RescuedPass .MultiPartCoupling`;
      3. Honest obstruction close:
         `InitialMiss .PromisingOrPartial .HardStructuralWall ->
          ObstructionProved witnessHardObstruction -> ClosedFalsifiedHonest .FullSystemImpossibility`;
      4. Honest post-failed-rescue close preserving Law 3/4 honesty and `SimplifiedModelScope`
         on `witnessBioOversimplified` (`5` subsystems, `1` DOF);
      5. Oversimplification check fires concretely (`isOversimplifiedSlice witnessBioOversimplified = true`,
         `isOversimplifiedSlice witnessBioCoupled = false`);
      6. Unconstrained counterfactual premature abandonment trace (`1`-step direct jump);
      7. Clean `NoSignal` closure with `SimplifiedModelScope`. -/
theorem law2b_non_vacuity_witness :
    Law2bTrace .ActivePursuit
      [.ObserveInitialMiss .PromisingOrPartial .OrderLag,
       .AttemptTransformRescue .HigherOrderDerivative,
       .ConfirmRescuePass .HigherOrderDerivative]
      (.RescuedPass .HigherOrderDerivative) ∧
    Law2bTrace (.InitialMiss .PromisingOrPartial .IsolatedAblationOversimplification)
      [.AttemptTransformRescue .MultiPartCoupling,
       .ConfirmRescuePass .MultiPartCoupling]
      (.RescuedPass .MultiPartCoupling) ∧
    Law2bTrace (.InitialMiss .PromisingOrPartial .HardStructuralWall)
      [.ProveObstruction witnessHardObstruction,
       .CloseAfterObstruction witnessHardObstruction .FullSystemImpossibility]
      (.ClosedFalsifiedHonest .FullSystemImpossibility) ∧
    Law2bTrace (.InitialMiss .PromisingOrPartial .IsolatedAblationOversimplification)
      [.AttemptTransformRescue .CoordinateOrGaugeSplit,
       .CloseAfterFailedRescue witnessBioOversimplified .SimplifiedModelScope]
      (.ClosedFalsifiedHonest .SimplifiedModelScope) ∧
    isOversimplifiedSlice witnessBioOversimplified = true ∧
    isOversimplifiedSlice witnessBioCoupled = false ∧
    UnconstrainedTrace (.InitialMiss .PromisingOrPartial .CoordinateMismatch)
      [.PrematureDismissal .FullSystemImpossibility]
      (.ClosedFalsifiedHonest .FullSystemImpossibility) ∧
    Law2bTrace (.InitialMiss .NoSignal .HardStructuralWall)
      [.CloseNoSignal witnessBioOversimplified .SimplifiedModelScope]
      (.ClosedFalsifiedHonest .SimplifiedModelScope) :=
  ⟨Law2bTrace.step (Step.observeMiss .PromisingOrPartial .OrderLag)
      (Law2bCompliant.observeMiss .PromisingOrPartial .OrderLag)
      (all_five_transform_kinds_enable_rescue .OrderLag .HigherOrderDerivative),
   all_five_transform_kinds_enable_rescue .IsolatedAblationOversimplification .MultiPartCoupling,
   (obstruction_enables_full_honest_close .PromisingOrPartial .HardStructuralWall
      witnessHardObstruction ⟨rfl, rfl⟩).2,
   (transform_unlock_preserves_honesty .IsolatedAblationOversimplification .CoordinateOrGaugeSplit
      witnessBioOversimplified .SimplifiedModelScope (fun _ => rfl)).2.1,
   rfl,
   rfl,
   (unconstrained_permits_premature_close .CoordinateMismatch .FullSystemImpossibility).1,
   Law2bTrace.step (Step.closeNoSignal .HardStructuralWall witnessBioOversimplified .SimplifiedModelScope)
      (Law2bCompliant.closeNoSignal witnessBioOversimplified .SimplifiedModelScope (fun _ => rfl))
      (Law2bTrace.refl (.ClosedFalsifiedHonest .SimplifiedModelScope))⟩

end Law2bTransformRescue
