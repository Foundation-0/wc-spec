/-
Aletheia Protocol-12 Formal Verification: Zero-Drop Auto-Dispatch Turn Transition System.

Pure-`Init` Lean `4.36.0` formalization with:
  - Zero external packages / zero Mathlib
  - Zero `sorry`, `admit`, `axiom`, `unsafe`, `native_decide`, `grind`, `simp`, `dsimp`
  - Zero axioms across EVERY public theorem (literal `[]` — zero `Classical.choice`,
    zero `propext`, zero `Quot.sound`)

Scope note: This specification models the discrete Protocol-12 turn transition system
(`PIInsightEvent`, `PIInsightState`, `ExpeditionRecord`, `Transition`,
`ConfirmationGateBanned`, `Sop12Trace`, multi-insight batch composition, and
research-vs-destructive action-class separation). Runtime detection of coordinator
confirmation-gating phrases is separately implemented and R5-tested in
`aletheia.sop12_guard` (`Gate-33`) and the `aletheia-research` plugin hook.
-/

namespace Sop12ZeroDrop

/-- A PI insight, hypothesis, or reframing event arriving during a coordinator turn. -/
structure PIInsightEvent where
  insightId : Nat
  steelmanSpecHash : Nat
  preregHash : Nat
  killGateCount : Nat
  hasControls : Bool
  deriving Repr, DecidableEq

/-- A complete Protocol-12 expedition record emitted in 1 coordinator step without confirmation. -/
structure ExpeditionRecord where
  insightId : Nat
  steelmanned : Bool
  queued : Bool
  preregLogged : Bool
  autoDispatched : Bool
  auditLogged : Bool
  userConfirmed : Bool
  stepCost : Nat
  deriving Repr, DecidableEq

/-- Canonical Protocol-12 auto-dispatch record produced directly from a `PIInsightEvent`
    in 1 coordinator step with `userConfirmed = false`. -/
def sop12Record (ev : PIInsightEvent) : ExpeditionRecord :=
  { insightId := ev.insightId
    steelmanned := true
    queued := true
    preregLogged := true
    autoDispatched := true
    auditLogged := true
    userConfirmed := false
    stepCost := 1 }

/-- Counterfactual legacy record produced only AFTER stalling for a user `"yes"`. -/
def legacyConfirmedRecord (ev : PIInsightEvent) : ExpeditionRecord :=
  { insightId := ev.insightId
    steelmanned := true
    queued := true
    preregLogged := true
    autoDispatched := true
    auditLogged := true
    userConfirmed := true
    stepCost := 2 }

/-- Completion predicate certifying that `rec` captures `ev` across every Protocol-12 obligation
    (steelmanned, queued in `EXPERIMENTATION_QUEUE.md`, preregistered in `AUDIT_LOG.md`,
    auto-dispatched, audit-logged) within 1 coordinator step. -/
def ExpeditionRecord.isComplete (rec : ExpeditionRecord) (ev : PIInsightEvent) : Prop :=
  rec.insightId = ev.insightId ∧
  rec.steelmanned = true ∧
  rec.queued = true ∧
  rec.preregLogged = true ∧
  rec.autoDispatched = true ∧
  rec.auditLogged = true ∧
  rec.stepCost = 1

/-- Lifecycle state of a single PI insight inside the Aletheia turn transition system. -/
inductive PIInsightState where
  | Received (ev : PIInsightEvent)
  | AwaitingUserConfirmation (ev : PIInsightEvent)
  | DispatchedAndLogged (rec : ExpeditionRecord)
  deriving Repr, DecidableEq

/-- Events/actions in the turn transition system (including the banned Gate-33 stall path
    and user confirmation/silence events so non-vacuity and separation are provable). -/
inductive CoordinatorEvent where
  | ReceivePIInsight (ev : PIInsightEvent)
  | AutoSteelmanQueueDispatch (ev : PIInsightEvent)
  | EmitConfirmationGate (ev : PIInsightEvent)
  | UserConfirmation (insightId : Nat)
  | NoUserReply
  deriving Repr, DecidableEq

/-- Full unconstrained single-step transition relation `Transition s act s'`.
    Includes both the Protocol-12 1-step auto-dispatch transition AND the legacy Gate-33
    confirmation-gating stall transition so that banning confirmation gates is
    genuinely load-bearing. -/
inductive Transition : PIInsightState → CoordinatorEvent → PIInsightState → Prop where
  | autoDispatch (ev : PIInsightEvent) :
      Transition (.Received ev) (.AutoSteelmanQueueDispatch ev) (.DispatchedAndLogged (sop12Record ev))
  | stallOnConfirm (ev : PIInsightEvent) :
      Transition (.Received ev) (.EmitConfirmationGate ev) (.AwaitingUserConfirmation ev)
  | resumeAfterConfirm (ev : PIInsightEvent) :
      Transition (.AwaitingUserConfirmation ev) (.UserConfirmation ev.insightId)
        (.DispatchedAndLogged (legacyConfirmedRecord ev))
  | idleWhileAwaiting (ev : PIInsightEvent) :
      Transition (.AwaitingUserConfirmation ev) .NoUserReply (.AwaitingUserConfirmation ev)
  | stayDispatched (rec : ExpeditionRecord) :
      Transition (.DispatchedAndLogged rec) .NoUserReply (.DispatchedAndLogged rec)

/-- Unconstrained multi-step trace relation (without Protocol-12 enforcement). -/
inductive UnconstrainedTrace : PIInsightState → List CoordinatorEvent → PIInsightState → Prop where
  | refl (s : PIInsightState) : UnconstrainedTrace s [] s
  | step {s1 s2 s3 : PIInsightState} {a : CoordinatorEvent} {rest : List CoordinatorEvent} :
      Transition s1 a s2 →
      UnconstrainedTrace s2 rest s3 →
      UnconstrainedTrace s1 (a :: rest) s3

/-- Protocol-12 invariant banning confirmation-gating actions (`EmitConfirmationGate`) and
    confirmation-dependent unblock actions (`UserConfirmation`). -/
inductive ConfirmationGateBanned : CoordinatorEvent → Prop where
  | allowReceive (ev : PIInsightEvent) : ConfirmationGateBanned (.ReceivePIInsight ev)
  | allowAutoDispatch (ev : PIInsightEvent) : ConfirmationGateBanned (.AutoSteelmanQueueDispatch ev)
  | allowNoReply : ConfirmationGateBanned .NoUserReply

/-- Predicate stating that every event in a trace satisfies `ConfirmationGateBanned`. -/
inductive AllConfirmationGateBanned : List CoordinatorEvent → Prop where
  | nil : AllConfirmationGateBanned []
  | cons {a : CoordinatorEvent} {rest : List CoordinatorEvent} :
      ConfirmationGateBanned a →
      AllConfirmationGateBanned rest →
      AllConfirmationGateBanned (a :: rest)

/-- Protocol-12 compliant multi-step trace: every transition step obeys both `Transition`
    and `ConfirmationGateBanned`. -/
inductive Sop12Trace : PIInsightState → List CoordinatorEvent → PIInsightState → Prop where
  | refl (s : PIInsightState) : Sop12Trace s [] s
  | step {s1 s2 s3 : PIInsightState} {a : CoordinatorEvent} {rest : List CoordinatorEvent} :
      Transition s1 a s2 →
      ConfirmationGateBanned a →
      Sop12Trace s2 rest s3 →
      Sop12Trace s1 (a :: rest) s3

/-- Predicate identifying states that are NOT the banned confirmation-stall state. -/
def NotAwaitingConfirmation : PIInsightState → Prop
  | .Received _ => True
  | .AwaitingUserConfirmation _ => False
  | .DispatchedAndLogged _ => True

/-- Repeating `NoUserReply` `k` times (models an arbitrarily long period where the
    user never sends a confirmation `"yes"`). -/
def repeatNoReply : Nat → List CoordinatorEvent
  | 0 => []
  | Nat.succ k => .NoUserReply :: repeatNoReply k

/- =========================================================================
   THEOREM GROUP 1: Single-Insight Zero-Drop & No-Confirmation-Deadlock
   ========================================================================= -/

/-- Theorem 1 (`sop12_zero_drop` — Zero-Drop Theorem):
    Every `PIInsightEvent` reaches `DispatchedAndLogged` (steelmanned, queued,
    preregistered, auto-dispatched, audit-logged) in a single compliant coordinator
    step (`trace.length = 1`), obeying `ConfirmationGateBanned`, with `userConfirmed = false`
    (zero dependency on any `UserConfirmation` event). -/
theorem sop12_zero_drop (ev : PIInsightEvent) :
    ∃ (rec : ExpeditionRecord) (trace : List CoordinatorEvent),
      Sop12Trace (.Received ev) trace (.DispatchedAndLogged rec) ∧
      AllConfirmationGateBanned trace ∧
      trace.length = 1 ∧
      rec.isComplete ev ∧
      rec.userConfirmed = false :=
  ⟨sop12Record ev,
   [.AutoSteelmanQueueDispatch ev],
   Sop12Trace.step (Transition.autoDispatch ev) (ConfirmationGateBanned.allowAutoDispatch ev)
     (Sop12Trace.refl (.DispatchedAndLogged (sop12Record ev))),
   AllConfirmationGateBanned.cons (ConfirmationGateBanned.allowAutoDispatch ev)
     AllConfirmationGateBanned.nil,
   rfl,
   ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩,
   rfl⟩

/-- Helper lemma: a single `ConfirmationGateBanned` transition preserves `NotAwaitingConfirmation`. -/
private theorem step_preserves_not_awaiting
    {s1 s2 : PIInsightState} {a : CoordinatorEvent}
    (hstep : Transition s1 a s2)
    (hban : ConfirmationGateBanned a)
    (hnot : NotAwaitingConfirmation s1) :
    NotAwaitingConfirmation s2 := by
  cases hstep with
  | autoDispatch ev =>
      exact True.intro
  | stallOnConfirm ev =>
      cases hban
  | resumeAfterConfirm ev =>
      cases hban
  | idleWhileAwaiting ev =>
      exact hnot
  | stayDispatched rec =>
      exact True.intro

/-- Helper lemma: any `Sop12Trace` of arbitrary length preserves `NotAwaitingConfirmation`. -/
private theorem trace_preserves_not_awaiting
    {s0 sFinal : PIInsightState} {tr : List CoordinatorEvent}
    (htrace : Sop12Trace s0 tr sFinal)
    (hnot : NotAwaitingConfirmation s0) :
    NotAwaitingConfirmation sFinal := by
  induction htrace with
  | refl s =>
      exact hnot
  | step hstep hban _rest ih =>
      exact ih (step_preserves_not_awaiting hstep hban hnot)

/-- Theorem 2 (`sop12_no_confirm_stall` — No-Confirmation-Deadlock Theorem):
    The state `AwaitingUserConfirmation` is provably UNREACHABLE from any valid
    non-stalled initial state (in particular from `Received ev`) along ANY
    `Protocol-12`-compliant transition trace of arbitrary length. -/
theorem sop12_no_confirm_stall
    {s0 sFinal : PIInsightState} {tr : List CoordinatorEvent}
    (hinit : NotAwaitingConfirmation s0)
    (htrace : Sop12Trace s0 tr sFinal)
    (ev' : PIInsightEvent) :
    sFinal ≠ .AwaitingUserConfirmation ev' := by
  intro heq
  have hfinal : NotAwaitingConfirmation sFinal := trace_preserves_not_awaiting htrace hinit
  cases heq
  exact hfinal

/-- Theorem 3 (`sop12_no_confirm_stall_from_received` — Direct Unreachability from `Received`):
    Starting from `Received ev`, no Protocol-12 compliant trace can ever end in
    `AwaitingUserConfirmation ev'`, and no event in the trace can be
    `EmitConfirmationGate` or `UserConfirmation`. -/
theorem sop12_no_confirm_stall_from_received
    (ev ev' : PIInsightEvent)
    (tr : List CoordinatorEvent)
    (sFinal : PIInsightState)
    (htrace : Sop12Trace (.Received ev) tr sFinal) :
    sFinal ≠ .AwaitingUserConfirmation ev' :=
  @sop12_no_confirm_stall (.Received ev) sFinal tr True.intro htrace ev'

/-- Theorem 4 (`sop12_trace_all_banned` — Soundness of Compliant Trace Events):
    Every event recorded in a `Sop12Trace` satisfies `ConfirmationGateBanned`,
    and `ConfirmationGateBanned` strictly excludes `EmitConfirmationGate` and
    `UserConfirmation`. -/
theorem sop12_trace_all_banned
    {s0 sFinal : PIInsightState} {tr : List CoordinatorEvent}
    (htrace : Sop12Trace s0 tr sFinal) :
    AllConfirmationGateBanned tr := by
  induction htrace with
  | refl _ =>
      exact AllConfirmationGateBanned.nil
  | step _hstep hban _rest ih =>
      exact AllConfirmationGateBanned.cons hban ih

/-- Theorem 5 (`confirmation_gate_banned_excludes_confirm` — Strict Policy Exclusion):
    No `ConfirmationGateBanned` event can ever be `EmitConfirmationGate` or
    `UserConfirmation`. -/
theorem confirmation_gate_banned_excludes_confirm
    (a : CoordinatorEvent) (hban : ConfirmationGateBanned a) :
    (∀ ev : PIInsightEvent, a ≠ .EmitConfirmationGate ev) ∧
    (∀ id : Nat, a ≠ .UserConfirmation id) := by
  cases hban with
  | allowReceive _ =>
      exact ⟨(fun _ h => by cases h), (fun _ h => by cases h)⟩
  | allowAutoDispatch _ =>
      exact ⟨(fun _ h => by cases h), (fun _ h => by cases h)⟩
  | allowNoReply =>
      exact ⟨(fun _ h => by cases h), (fun _ h => by cases h)⟩

/-- Theorem 6 (`sop12_dispatched_persists_under_silence` — Zero Drop Under Arbitrary Silence):
    For any `ev : PIInsightEvent` and ANY `k : Nat` consecutive `NoUserReply` steps
    (user never replies "yes"), the system transitions in 1 step to `DispatchedAndLogged`
    and remains permanently `DispatchedAndLogged` through all `k` silence steps. -/
theorem sop12_dispatched_persists_under_silence (ev : PIInsightEvent) (k : Nat) :
    Sop12Trace (.Received ev) (.AutoSteelmanQueueDispatch ev :: repeatNoReply k)
      (.DispatchedAndLogged (sop12Record ev)) := by
  have hstay : ∀ n : Nat,
      Sop12Trace (.DispatchedAndLogged (sop12Record ev)) (repeatNoReply n)
        (.DispatchedAndLogged (sop12Record ev)) := by
    intro n
    induction n with
    | zero =>
        exact Sop12Trace.refl (.DispatchedAndLogged (sop12Record ev))
    | succ m ih =>
        exact Sop12Trace.step (Transition.stayDispatched (sop12Record ev))
          ConfirmationGateBanned.allowNoReply ih
  exact Sop12Trace.step (Transition.autoDispatch ev)
    (ConfirmationGateBanned.allowAutoDispatch ev) (hstay k)

/-- Theorem 7 (`unconstrained_confirm_gate_deadlocks_on_silence` — Separation / Non-Tautology):
    In the UNCONSTRAINED system (without `ConfirmationGateBanned`), emitting
    `EmitConfirmationGate ev` followed by any `k : Nat` `NoUserReply` events leaves the
    insight trapped in `AwaitingUserConfirmation ev`, never reaching `DispatchedAndLogged`.
    This proves `ConfirmationGateBanned` is genuinely load-bearing. -/
theorem unconstrained_confirm_gate_deadlocks_on_silence (ev : PIInsightEvent) (k : Nat) :
    UnconstrainedTrace (.Received ev) (.EmitConfirmationGate ev :: repeatNoReply k)
      (.AwaitingUserConfirmation ev) ∧
    (∀ rec : ExpeditionRecord,
      PIInsightState.AwaitingUserConfirmation ev ≠ PIInsightState.DispatchedAndLogged rec) := by
  have htrap : ∀ n : Nat,
      UnconstrainedTrace (.AwaitingUserConfirmation ev) (repeatNoReply n)
        (.AwaitingUserConfirmation ev) := by
    intro n
    induction n with
    | zero =>
        exact UnconstrainedTrace.refl (.AwaitingUserConfirmation ev)
    | succ m ih =>
        exact UnconstrainedTrace.step (Transition.idleWhileAwaiting ev) ih
  exact ⟨UnconstrainedTrace.step (Transition.stallOnConfirm ev) (htrap k),
         fun _ h => by cases h⟩

/- =========================================================================
   THEOREM GROUP 2: Non-Blocking Multi-Insight Composition (Sequential & Parallel)
   ========================================================================= -/

/-- Execute a sequential batch of PI insights under Protocol-12 auto-dispatch
    (zero confirmation pauses between insights). -/
def runSop12Batch : List PIInsightEvent → List ExpeditionRecord
  | [] => []
  | ev :: rest => sop12Record ev :: runSop12Batch rest

/-- Extract insight IDs from input events. -/
def extractEventIds : List PIInsightEvent → List Nat
  | [] => []
  | ev :: rest => ev.insightId :: extractEventIds rest

/-- Extract insight IDs from dispatched expedition records. -/
def extractRecordIds : List ExpeditionRecord → List Nat
  | [] => []
  | rec :: rest => rec.insightId :: extractRecordIds rest

/-- Pairwise predicate certifying every insight in a batch reached a complete,
    zero-confirmation, 1-step `Sop12Trace` dispatch with matching ID. -/
inductive BatchDispatchedCleanly : List PIInsightEvent → List ExpeditionRecord → Prop where
  | nil : BatchDispatchedCleanly [] []
  | cons {ev : PIInsightEvent} {rec : ExpeditionRecord}
      {evs : List PIInsightEvent} {recs : List ExpeditionRecord} :
      Sop12Trace (.Received ev) [.AutoSteelmanQueueDispatch ev] (.DispatchedAndLogged rec) →
      rec.isComplete ev →
      rec.userConfirmed = false →
      BatchDispatchedCleanly evs recs →
      BatchDispatchedCleanly (ev :: evs) (rec :: recs)

/-- Execute a batch with `k` trailing user-silence steps per insight (models zero replies
    from the user across the entire multi-insight wave). -/
inductive BatchPersistsUnderSilence (k : Nat) : List PIInsightEvent → List ExpeditionRecord → Prop where
  | nil : BatchPersistsUnderSilence k [] []
  | cons {ev : PIInsightEvent} {rec : ExpeditionRecord}
      {evs : List PIInsightEvent} {recs : List ExpeditionRecord} :
      Sop12Trace (.Received ev) (.AutoSteelmanQueueDispatch ev :: repeatNoReply k)
        (.DispatchedAndLogged rec) →
      rec.isComplete ev →
      rec.userConfirmed = false →
      BatchPersistsUnderSilence k evs recs →
      BatchPersistsUnderSilence k (ev :: evs) (rec :: recs)

/-- Theorem 8 (`sop12_batch_preservation` — Non-Blocking Multi-Insight Composition):
    For any finite list of PI insights `insights` and any user-silence horizon `k : Nat`,
    Protocol-12 batch dispatch preserves:
      1. Exact cardinality: `(runSop12Batch insights).length = insights.length` (zero drop),
      2. Exact ID preservation: `extractRecordIds (runSop12Batch insights) = extractEventIds insights`,
      3. Per-insight 1-step `Sop12Trace` completeness with `userConfirmed = false`, AND
      4. Persistence under `k` consecutive `NoUserReply` steps per insight. -/
theorem sop12_batch_preservation (insights : List PIInsightEvent) (k : Nat) :
    (runSop12Batch insights).length = insights.length ∧
    extractRecordIds (runSop12Batch insights) = extractEventIds insights ∧
    BatchDispatchedCleanly insights (runSop12Batch insights) ∧
    BatchPersistsUnderSilence k insights (runSop12Batch insights) := by
  induction insights with
  | nil =>
      exact ⟨rfl, rfl, BatchDispatchedCleanly.nil, BatchPersistsUnderSilence.nil⟩
  | cons ev tl ih =>
      rcases ih with ⟨hlen, hids, hclean, hsil⟩
      have h1 : Sop12Trace (.Received ev) [.AutoSteelmanQueueDispatch ev]
          (.DispatchedAndLogged (sop12Record ev)) :=
        Sop12Trace.step (Transition.autoDispatch ev)
          (ConfirmationGateBanned.allowAutoDispatch ev)
          (Sop12Trace.refl (.DispatchedAndLogged (sop12Record ev)))
      have hcomp : (sop12Record ev).isComplete ev := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
      exact ⟨congrArg Nat.succ hlen,
             congrArg (List.cons ev.insightId) hids,
             BatchDispatchedCleanly.cons h1 hcomp rfl hclean,
             BatchPersistsUnderSilence.cons (sop12_dispatched_persists_under_silence ev k)
               hcomp rfl hsil⟩

/-- Theorem 9 (`sop12_parallel_batch_homomorphism` — Parallel / Compositional Batch Preservation):
    Splitting two independent insight streams `left` and `right` (parallel dispatch)
    and concatenating their dispatched records equals dispatching `left ++ right`
    sequentially, preserving total length `left.length + right.length` and every ID. -/
theorem sop12_parallel_batch_homomorphism (left right : List PIInsightEvent) :
    runSop12Batch (left ++ right) = runSop12Batch left ++ runSop12Batch right ∧
    (runSop12Batch left ++ runSop12Batch right).length = left.length + right.length ∧
    extractRecordIds (runSop12Batch left ++ runSop12Batch right) =
      extractEventIds left ++ extractEventIds right := by
  induction left with
  | nil =>
      have hright := sop12_batch_preservation right 0
      rcases hright with ⟨hlenR, hidsR, _, _⟩
      exact ⟨rfl,
             Eq.trans hlenR (Eq.symm (Nat.zero_add right.length)),
             hidsR⟩
  | cons ev tl ih =>
      rcases ih with ⟨hmap, hlen, hids⟩
      exact ⟨congrArg (List.cons (sop12Record ev)) hmap,
             Eq.trans (congrArg Nat.succ hlen) (Eq.symm (Nat.succ_add tl.length right.length)),
             congrArg (List.cons ev.insightId) hids⟩

/- =========================================================================
   THEOREM GROUP 3: Scope Separation (Research Auto-Dispatch vs Destructive Gates)
   ========================================================================= -/

/-- Destructive, irreversible, public-publishing, or cost-bearing external actions
    where explicit human sign-off remains legitimately required (Gate-33 negative control). -/
inductive ExternalSignOffKind where
  | mergePublicPR
  | pushPublicRepo
  | publishPublicHF
  | destructiveDelete
  | paidExternalSpend
  deriving Repr, DecidableEq

/-- Action classification separating Protocol-12 internal research expeditions from
    explicit external/destructive sign-off actions. -/
inductive ActionClass where
  | researchExpedition (ev : PIInsightEvent)
  | externalSignOff (kind : ExternalSignOffKind)
  deriving Repr, DecidableEq

/-- Exact policy decision function: internal research expeditions NEVER require user
    confirmation (`false`); external destructive/public/spend actions DO (`true`). -/
def requiresUserConfirmation : ActionClass → Bool
  | .researchExpedition _ => false
  | .externalSignOff _ => true

/-- Theorem 10 (`sop12_scope_separation` — Sound Research vs External-Sign-Off Boundary):
    Every research expedition action strictly forbids confirmation gating (`false`),
    while every external destructive/public/spend action explicitly preserves human
    sign-off (`true`), making the two classes disjoint. -/
theorem sop12_scope_separation (ev : PIInsightEvent) (kind : ExternalSignOffKind) :
    requiresUserConfirmation (.researchExpedition ev) = false ∧
    requiresUserConfirmation (.externalSignOff kind) = true ∧
    requiresUserConfirmation (.researchExpedition ev) ≠
      requiresUserConfirmation (.externalSignOff kind) :=
  ⟨rfl, rfl, fun h => by cases h⟩

/- =========================================================================
   THEOREM GROUP 4: Law-2b Concrete Non-Vacuity Witness
   ========================================================================= -/

/-- Concrete PI insight #1 for the Law-2b non-vacuity witness. -/
def witnessEv1 : PIInsightEvent :=
  { insightId := 101, steelmanSpecHash := 7001, preregHash := 9001, killGateCount := 3, hasControls := true }

/-- Concrete PI insight #2 for the Law-2b non-vacuity witness. -/
def witnessEv2 : PIInsightEvent :=
  { insightId := 102, steelmanSpecHash := 7002, preregHash := 9002, killGateCount := 4, hasControls := true }

/-- Concrete PI insight #3 for the Law-2b non-vacuity witness. -/
def witnessEv3 : PIInsightEvent :=
  { insightId := 103, steelmanSpecHash := 7003, preregHash := 9003, killGateCount := 2, hasControls := true }

/-- Concrete 3-insight batch used in the Law-2b non-vacuity witness. -/
def witnessBatch : List PIInsightEvent := [witnessEv1, witnessEv2, witnessEv3]

/-- Theorem 11 (`sop12_non_vacuity_witness` — Law-2b Concrete Reachable Execution Witness):
    Witnesses on concrete values (`witnessEv1`, `witnessEv2`, `witnessEv3`) that:
      1. Single insight `witnessEv1` fires a 1-step `Sop12Trace` to `DispatchedAndLogged`
         with `userConfirmed = false`, `stepCost = 1`, and stays dispatched through 3 silence steps;
      2. Unreachable check: the concrete trace endpoint is provably not `AwaitingUserConfirmation`;
      3. Multi-insight batch `[witnessEv1, witnessEv2, witnessEv3]` dispatches all 3 insights
         with length `3` and exact IDs `[101, 102, 103]`, and parallel split `[ev1] ++ [ev2, ev3]`
         matches sequential dispatch identically;
      4. Unconstrained counterfactual: omitting `ConfirmationGateBanned` allows `witnessEv1`
         to deadlock in `AwaitingUserConfirmation` across 3 `NoUserReply` steps;
      5. Scope separation fires cleanly (`researchExpedition` -> `false`, `mergePublicPR` -> `true`). -/
theorem sop12_non_vacuity_witness :
    Sop12Trace (.Received witnessEv1) [.AutoSteelmanQueueDispatch witnessEv1]
      (.DispatchedAndLogged (sop12Record witnessEv1)) ∧
    Sop12Trace (.Received witnessEv1) (.AutoSteelmanQueueDispatch witnessEv1 :: repeatNoReply 3)
      (.DispatchedAndLogged (sop12Record witnessEv1)) ∧
    (PIInsightState.DispatchedAndLogged (sop12Record witnessEv1) ≠
      PIInsightState.AwaitingUserConfirmation witnessEv1) ∧
    (runSop12Batch witnessBatch).length = 3 ∧
    extractRecordIds (runSop12Batch witnessBatch) = [101, 102, 103] ∧
    runSop12Batch ([witnessEv1] ++ [witnessEv2, witnessEv3]) =
      runSop12Batch [witnessEv1] ++ runSop12Batch [witnessEv2, witnessEv3] ∧
    UnconstrainedTrace (.Received witnessEv1) (.EmitConfirmationGate witnessEv1 :: repeatNoReply 3)
      (.AwaitingUserConfirmation witnessEv1) ∧
    requiresUserConfirmation (.researchExpedition witnessEv1) = false ∧
    requiresUserConfirmation (.externalSignOff .mergePublicPR) = true :=
  ⟨Sop12Trace.step (Transition.autoDispatch witnessEv1)
      (ConfirmationGateBanned.allowAutoDispatch witnessEv1)
      (Sop12Trace.refl (.DispatchedAndLogged (sop12Record witnessEv1))),
   sop12_dispatched_persists_under_silence witnessEv1 3,
   (fun h => by cases h),
   rfl,
   rfl,
   rfl,
   (unconstrained_confirm_gate_deadlocks_on_silence witnessEv1 3).1,
   rfl,
   rfl⟩

end Sop12ZeroDrop
