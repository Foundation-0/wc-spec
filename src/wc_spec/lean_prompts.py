"""Structured Pure-Init Lean 4.36.0 prompting (`rstation_p40`) & T3-T4 token budget guard.

Incorporates explicit reasoning + strict proof-block format discipline (`rstation` paper #40 /
PocketRL prompt-elicitation findings), a verified Pure-Init tactic/lemma cheatsheet curing
Round-02 `unknown_identifier` and `simp only` loops, and raised `T3-T4` budgets (`1536` new
tokens) with honest anti-cheat-preserving early stopping on complete proof blocks.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from wc_spec.offline_grpo import sanitize_lean_diagnostic

PURE_INIT_TACTIC_CHEATSHEET = (
    "Pure-Init Lean 4.36.0 Cheatsheet (NO Mathlib):\n"
    "- Core tactics: `omega`, `decide`, `rfl`, `intro`, `cases`, `induction ... with`, `unfold`, "
    "`simp [...]`, `dsimp only [...]`, `rw [...]`, `have`, `exact`, `refine`, `constructor`, `rcases`, `funext`, `congr`, `calc`, `split`.\n"
    "- Verified `Init` lemmas: `Nat.add_comm`, `Nat.mul_comm`, `Nat.add_assoc`, `Nat.mul_assoc`, `Nat.left_distrib`, `Nat.right_distrib`, "
    "`Nat.mod_add_mod`, `Nat.add_mod`, `Nat.mul_mod`, `Int.add_comm`, `Int.mul_comm`, `Int.mul_assoc`, `Int.mul_add`, `Int.add_mul`, "
    "`Int.sub_eq_add_neg`, `List.map_append`, `List.length_append`, `List.foldl_append`.\n"
    "- Anti-loop rule: NEVER repeat `simp only [...]` or `have h1..h8 := by rfl` if the goal does not shrink; "
    "unfold local `Context` defs (`unfold ...; simp only [...]`) then close linear `Nat`/`Int` goals with `omega`.\n"
    "- Forbidden: `ring`, `linarith`, `nlinarith`, `norm_num`, `aesop`, `positivity`, `sorry`, `admit`, `native_decide`, `Classical.choice`, `Classical.em`."
)
RSTATION_P40_SYSTEM_PROMPT = (
    "You are a Pure-Init Lean 4.36.0 constructive theorem prover.\n"
    "Protocol:\n"
    "1. Briefly plan inside `<analysis>...</analysis>` (<= 8 lines): state goal type, local defs to unfold, induction var, and exact `Init` tactics.\n"
    "2. Emit ONLY the Lean 4.36.0 proof body (starting with `by` or a proof term after `:=`) inside ONE closed ```lean ... ``` block; do NOT repeat headers/imports.\n"
    "3. Constructive axioms at most `[propext, Quot.sound]`; zero Mathlib, zero `sorry`."
)
BARE_SYSTEM_PROMPT = "Prove the Pure-Init Lean 4.36.0 theorem. Emit ONLY the proof body after `:=` inside one ```lean ... ``` block. Constructive Pure-Init only."
_ANALYSIS_CLOSED_RE = re.compile(r"<analysis>.*?</analysis>", re.DOTALL)
_LEAN_FENCE_RE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_DELIM_PAIRS = {"(": ")", "[": "]", "{": "}", "\u27e8": "\u27e9"}
_CLOSE_DELIMS = frozenset(_DELIM_PAIRS.values())

@dataclass(frozen=True)
class TierTokenBudget:
    tier: str; max_new_tokens: int; max_seq_len: int; riccati_max_length: int; stop_on_proof_block: bool = True

TIER_TOKEN_BUDGETS: dict[str, TierTokenBudget] = {
    "T1": TierTokenBudget("T1", 512, 1536, 1536), "T2": TierTokenBudget("T2", 768, 1792, 1792),
    "T3": TierTokenBudget("T3", 1536, 2560, 2560), "T4": TierTokenBudget("T4", 1536, 3072, 3072),
}

def resolve_generation_budget(tier: str) -> TierTokenBudget:
    """Return tier-calibrated generation budget (`>= 1536` new tokens for `T3` and `T4`)."""
    key = tier.strip().upper()
    if key not in TIER_TOKEN_BUDGETS:
        raise ValueError(f"unsupported tier {tier!r}; expected {sorted(TIER_TOKEN_BUDGETS)}")
    return TIER_TOKEN_BUDGETS[key]

def build_rstation_lean_messages(
    theorem_signature: str, *, context: str = "", tier: str = "T1", prompt_style: str = "rstation_p40",
    include_cheatsheet: bool = True, prior_attempt: str | None = None, diagnostic: str | None = None,
) -> list[dict[str, str]]:
    """Build Turn-1 or Turn-2 Lean 4.36.0 chat messages (`rstation_p40` or `bare` control)."""
    budget = resolve_generation_budget(tier)
    if prompt_style not in ("rstation_p40", "bare"):
        raise ValueError(f"unsupported prompt_style: {prompt_style!r}")
    sys_msg = RSTATION_P40_SYSTEM_PROMPT if prompt_style == "rstation_p40" else BARE_SYSTEM_PROMPT
    if prompt_style == "rstation_p40" and include_cheatsheet:
        sys_msg = f"{sys_msg}\n\n{PURE_INIT_TACTIC_CHEATSHEET}"
    parts = [f"Tier: {budget.tier} (budget <= {budget.max_new_tokens} tokens; stop once proof block closes)."]
    if context.strip():
        parts.append(f"Context:\n```lean\n{context.strip()}\n```")
    parts.append(f"Target:\n```lean\n{theorem_signature.strip()} :=\n```")
    if prior_attempt is not None:
        clean_diag = sanitize_lean_diagnostic(diagnostic or "") or "Lean 4.36.0 elaboration failed."
        parts.append(f"Prior failed attempt:\n```lean\n{prior_attempt.strip()}\n```\n\nLean 4.36.0 diagnostic:\n```\n{clean_diag}\n```\nFix the error in one clean ```lean``` proof block.")
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(parts)}]

def _delims_balanced(text: str) -> bool:
    stack: list[str] = []
    for ch in text:
        if ch in _DELIM_PAIRS:
            stack.append(_DELIM_PAIRS[ch])
        elif ch in _CLOSE_DELIMS:
            if not stack or stack.pop() != ch:
                return False
    return not stack

def extract_rstation_proof(generated_text: str) -> tuple[bool, str]:
    """Extract proof body from closed ```lean``` fence without stripping forbidden tokens."""
    if "<analysis>" in generated_text and "</analysis>" not in generated_text:
        return False, ""
    tail = _ANALYSIS_CLOSED_RE.sub("", generated_text)
    m = _LEAN_FENCE_RE.search(tail) or _ANY_FENCE_RE.search(tail)
    if m is None:
        return False, ""
    body = m.group(1).strip()
    return (True, body) if (body and _delims_balanced(body)) else (False, "")

class ProofBlockEarlyStopper:
    """Streaming early-stop guard halting generation once a complete proof block closes."""
    def __init__(self, tier: str = "T4") -> None:
        self.budget = resolve_generation_budget(tier)

    def check(self, generated_text: str, generated_tokens: int) -> tuple[bool, str, str]:
        complete, body = extract_rstation_proof(generated_text)
        if complete and self.budget.stop_on_proof_block:
            return True, "VALID_PROOF_BLOCK_CLOSED", body
        if generated_tokens >= self.budget.max_new_tokens:
            return True, "MAX_NEW_TOKENS_REACHED", body
        return False, "CONTINUE", ""
