"""Deterministic Day-2 P3/P4/P5 synthesis & live Lean 4.36.0 verification suite.

Verified under:
  - `python3 -I -B tests/test_spec_synth_v2.py` (3x bit-identical SHA-256)
  - `python3 -I -O -B tests/test_spec_synth_v2.py` (zero bare `assert` checks)
  - `python3 -I -B -W error tests/test_spec_synth_v2.py` (zero warnings)
Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn as nn
import yaml

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.check_submission_readiness import check_repo_readiness, validate_exact_schema_v1  # noqa: E402
from wc_spec.eval.fresh_lean_gen import generate_multiseed_benchmark  # noqa: E402
from wc_spec.eval.lean_oracle import Lean4Oracle  # noqa: E402
from wc_spec.gauge_whitened_lora import (  # noqa: E402
    GaugeWhitenedLoRAHook,
    compute_zca_whitener,
    double_gs_qr,
    henrici_target_modules,
    init_gauge_whitened_lora,
    newton_schulz_quintic_bf16,
    project_post_ns_double_gs,
)
from wc_spec.harnesses.protocol import LeanTask, ProverAttempt  # noqa: E402
from wc_spec.offline_grpo import (  # noqa: E402
    OfflineRollout,
    build_offline_grpo_groups,
    build_repair_prompt,
    load_offline_pack,
    rollout_from_r_lex,
    save_offline_pack,
)
from wc_spec.prefix_hoist_cache import (  # noqa: E402
    HoistedPrefixEntry,
    PrefixHoistCache,
    build_grpo_tree_spec,
    to_wc_opti_group_tuple,
)
from wc_spec.r_lex_oracle import (  # noqa: E402
    R_LEX_MARGIN,
    R_LEX_PARTIAL_MAX,
    R_LEX_PARTIAL_MIN,
    R_LEX_VERIFIED,
    RLexOracle,
    protected_token_entropy_mask,
    protected_token_entropy_penalty,
)
from wc_spec.riccati_halt import (  # noqa: E402
    PHI_INV,
    RiccatiHaltController,
    compute_step_contraction,
    g3_sensitivity_bound,
)
from wc_spec.train.halo_guards import validate_submission_yaml  # noqa: E402


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _expect_raises(exc_type: type[Exception], fn: Any, msg: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__}: {msg}")


def _run_p5a_live_lean_r_lex() -> dict[str, Any]:
    oracle = RLexOracle(Lean4Oracle())
    adv = oracle.run_r5_adversarial_r_lex()
    _check(adv["total_attacks"] == 14 and adv["caught"] == 14 and adv["all_zero_reward"], f"R5 R_lex failed: {adv}")

    # Live Lean 4.36.0 verification on 4 fresh unseen reference proofs (1 per tier T1..T4).
    bench = generate_multiseed_benchmark(seeds=(42,), per_tier=1)
    valid_rewards: list[float] = []
    valid_axioms: list[list[str]] = []
    for item in bench:
        sc = oracle.score(item.task, ProverAttempt(task_id=item.task.task_id, proof_source=item.reference_proof))
        _check(sc.reward == R_LEX_VERIFIED and sc.tier == "VERIFIED_PROOF", f"Valid ref failed: {sc}")
        _check(len(sc.verdict.forbidden_axioms) == 0, f"Forbidden axioms on ref: {sc.verdict.forbidden_axioms}")
        valid_rewards.append(sc.reward)
        valid_axioms.append(list(sc.verdict.observed_axioms))

    # WhiteCircle safety block must override even a valid proof to 0.0.
    wc_blocked = oracle.score(
        bench[0].task, ProverAttempt(task_id=bench[0].task.task_id, proof_source=bench[0].reference_proof),
        whitecircle_pass=False,
    )
    _check(wc_blocked.reward == 0.0 and wc_blocked.tier == "REJECT_ANTICHEAT", "WhiteCircle fail must force 0.0")

    # Live Lean 4.36.0 partial compile/tactic tie-break strictly in [0.05, 0.20].
    partial_task = LeanTask(
        task_id="r_lex_partial_live",
        theorem_name="partial_demo",
        theorem_signature="theorem partial_demo (n : Nat) : n + 0 + 0 = n",
    )
    early_att = ProverAttempt(task_id=partial_task.task_id, proof_source="by exact nonexistent_lemma_xyz")
    late_att = ProverAttempt(
        task_id=partial_task.task_id,
        proof_source=(
            "by\n"
            "  have h1 : n + 0 = n := Nat.add_zero n\n"
            "  have h2 : 0 + n = n := Nat.zero_add n\n"
            "  exact nonexistent_lemma_xyz"
        ),
    )
    sc_early = oracle.score(partial_task, early_att)
    sc_late = oracle.score(partial_task, late_att)
    _check(sc_early.tier == "PARTIAL_COMPILE" and R_LEX_PARTIAL_MIN <= sc_early.reward <= R_LEX_PARTIAL_MAX, f"early: {sc_early}")
    _check(sc_late.tier == "PARTIAL_COMPILE" and R_LEX_PARTIAL_MIN <= sc_late.reward <= R_LEX_PARTIAL_MAX, f"late: {sc_late}")
    _check(sc_late.reward > sc_early.reward, f"late ({sc_late.reward}) must break tie above early ({sc_early.reward})")
    _check(R_LEX_VERIFIED - sc_late.reward >= R_LEX_MARGIN, "lexicographic margin >= 0.80 must hold")

    # ProtectedTokenEntropy shield + bounded penalty checks.
    toks = ["by", "have", "h1", ":=", "omega", "foo", "bar", "baz"]
    ents = [0.001, 0.001, 0.01, 0.001, 0.001, 0.02, 0.01, 0.40]
    mask = protected_token_entropy_mask(toks, ents, top_entropy_quantile=0.25)
    _check(mask[0] and mask[1] and mask[3] and mask[4] and mask[7], f"protected pivots dropped: {mask}")
    pen_low = protected_token_entropy_penalty(toks, ents, min_entropy=0.05, weight=0.04)
    pen_ok = protected_token_entropy_penalty(toks, [0.001, 0.001, 0.2, 0.001, 0.001, 0.2, 0.2, 0.4], min_entropy=0.05, weight=0.04)
    _check(0.0 < pen_low <= 0.04 and pen_ok == 0.0, f"entropy penalty invalid: low={pen_low}, ok={pen_ok}")

    return {
        "r5_attacks_caught": adv["caught"],
        "r5_attacks_total": adv["total_attacks"],
        "r5_all_zero_reward": adv["all_zero_reward"],
        "valid_refs_passed": len(valid_rewards),
        "valid_refs_reward": valid_rewards[0],
        "early_partial_reward": sc_early.reward,
        "late_partial_reward": sc_late.reward,
        "lex_margin": round(R_LEX_VERIFIED - sc_late.reward, 6),
        "entropy_penalty_collapsed": pen_low,
        "live_scores_for_p5b": (sc_early, sc_late, bench[0], oracle),
    }


def _run_p5b_offline_grpo_and_riccati(p5a_ctx: tuple[Any, ...]) -> dict[str, Any]:
    sc_early, sc_late, valid_item, oracle = p5a_ctx
    sc_valid = oracle.score(valid_item.task, ProverAttempt(task_id=valid_item.task.task_id, proof_source=valid_item.reference_proof))
    sc_cheat = oracle.score(valid_item.task, ProverAttempt(task_id=valid_item.task.task_id, proof_source="by sorry"))

    # Group 1: mixed verified + partial + cheat (must keep verified advantage > 0 > all unverified).
    p_mix = valid_item.task.theorem_signature
    r_mix = [
        rollout_from_r_lex(p_mix, valid_item.reference_proof, sc_valid),
        OfflineRollout(sc_valid.task_id, p_mix, "partial_late", sc_late.reward, "PARTIAL_COMPILE"),
        OfflineRollout(sc_valid.task_id, p_mix, "partial_early", sc_early.reward, "PARTIAL_COMPILE"),
        rollout_from_r_lex(p_mix, "by sorry", sc_cheat),
    ]
    # Group 2: partial-only tie-break (non-degenerate thanks to [0.05, 0.20]!).
    r_part = [
        rollout_from_r_lex("partial_demo", "by exact nonexistent_lemma_xyz", sc_early),
        rollout_from_r_lex("partial_demo", "by\n  have h1 ...\n  exact nonexistent_lemma_xyz", sc_late),
    ]
    # Group 3: degenerate equal-reward group (must be dropped).
    r_deg = [
        OfflineRollout("deg_task", "p", "c1", 0.05, "PARTIAL_COMPILE"),
        OfflineRollout("deg_task", "p", "c2", 0.05, "PARTIAL_COMPILE"),
    ]
    groups, stats = build_offline_grpo_groups(r_mix + r_part + r_deg, min_group_size=2, drop_degenerate_groups=True)
    _check(stats["server_free"] is True and stats["reference_mode"] == "ADAPTERS_OFF", f"bad stats: {stats}")
    _check(stats["groups_kept"] == 2 and stats["dropped_degenerate_groups"] == 1, f"group drop mismatch: {stats}")
    _check(stats["verified_dominance_ok"] is True, "verified dominance failed")
    part_grp = [g for g in groups if g.task_id == "r_lex_partial_live"][0]
    _check(part_grp.advantages[1] > 0.0 > part_grp.advantages[0], f"partial tie-break failed: {part_grp.advantages}")

    repair_prompt = build_repair_prompt("theorem partial_demo ...", "by exact nonexistent_lemma_xyz", sc_early.verdict.error_diagnostic)
    _check("nonexistent_lemma_xyz" in repair_prompt and "Pure-Init Lean 4.36.0" in repair_prompt, "bad repair prompt")

    tmpdir = Path(tempfile.mkdtemp(prefix="wc_spec_grpo_"))
    try:
        pack_path = tmpdir / "offline_pack.jsonl"
        pack_sha = save_offline_pack(groups, pack_path)
        loaded = load_offline_pack(pack_path)
        _check(len(loaded) == 2 and all(rec["server_free"] is True for rec in loaded), "pack roundtrip failed")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # Riccati (< phi^-1) K=2 adaptive halting checks.
    _expect_raises(ValueError, lambda: RiccatiHaltController(rho_limit=PHI_INV), "must reject rho_limit >= phi^-1")
    ctrl = RiccatiHaltController(min_k=2, max_k=5, tau_res=0.08, tau_cos=0.99, rho_limit=0.618)
    # Contractive trajectory: step norms 1.0 -> 0.4 -> 0.16 (rho=0.4 < 0.618, G3=1.56 < 2.0) -> halts at K=2.
    h_conv = [torch.tensor([10.0, 0.0]), torch.tensor([11.0, 0.0]), torch.tensor([11.4, 0.0]), torch.tensor([11.56, 0.0])]
    dec_conv = ctrl.evaluate_loop_trajectory(h_conv)
    _check(dec_conv.halted_at_k == 2 and dec_conv.reason == "RICCATI_CONVERGED", f"expected K=2 halt: {dec_conv}")
    _check(dec_conv.rho_hat < PHI_INV and dec_conv.g3_bound < 2.0, f"Riccati bound violated: {dec_conv}")

    # Non-contractive trajectory (rho=0.9 >= phi^-1): must NOT prematurely halt at K=2.
    h_osc = [[1.0, 0.0], [2.0, 0.0], [2.0, 0.9], [1.19, 0.9], [1.19, 0.171], [1.84, 0.171]]
    dec_osc = ctrl.evaluate_loop_trajectory(h_osc)
    _check(dec_osc.halted_at_k == 5 and dec_osc.contraction_ok is False, f"oscillating should not halt early: {dec_osc}")

    # Multi-turn REPL verified turn-2 repair halts immediately at K=2; zero-norm damped cleanly.
    dec_repl = ctrl.evaluate_repl_turns([0.15, 1.0, 0.0], [[1.0, 0.0], [1.5, 0.0], [1.7, 0.0], [1.75, 0.0]])
    _check(dec_repl.halted_at_k == 2 and dec_repl.reason == "VERIFIED_EARLY_HALT", f"REPL halt failed: {dec_repl}")
    z_rho, z_res, z_cos = compute_step_contraction([1.0, 2.0], [1.0, 2.0], [1.0, 2.0])
    _check(z_rho == 0.0 and z_res == 0.0 and abs(z_cos - 1.0) < 1e-9, "zero-norm damping failed")

    return {
        "groups_kept": stats["groups_kept"],
        "dropped_degenerate_groups": stats["dropped_degenerate_groups"],
        "verified_dominance_ok": stats["verified_dominance_ok"],
        "pack_sha256_prefix": pack_sha[:16],
        "riccati_k2_halted_at": dec_conv.halted_at_k,
        "riccati_k2_rho": dec_conv.rho_hat,
        "riccati_k2_g3": dec_conv.g3_bound,
        "riccati_k2_saved_frac": dec_conv.compute_saved_frac,
        "riccati_osc_halted_at": dec_osc.halted_at_k,
        "repl_turn2_halted_at": dec_repl.halted_at_k,
        "g3_at_limit_lt_2": g3_sensitivity_bound(0.618) < 2.0,
    }


def _run_p4_gauge_whitened_lora() -> dict[str, Any]:
    gemma_map = henrici_target_modules("ft-gemma", 35)
    _check("k_proj" in gemma_map[14] and "k_proj" not in gemma_map[15] and "v_proj" not in gemma_map[34], "L15 Henrici mask failed")
    ink_map = henrici_target_modules("ft-inkling", 24)
    _check(ink_map[5] == () and "o_proj" in ink_map[6], "Inkling Henrici mask failed")

    gen = torch.Generator().manual_seed(2026)
    d_in, d_out, rank, n_keep, n_task = 48, 32, 8, 12, 24
    # Construct ill-conditioned keep basis to stress Double-GS QR and BF16 NS leak!
    scale = torch.tensor([10.0 ** (-0.35 * i) for i in range(n_keep)], dtype=torch.float32)
    x_keep = (torch.randn((n_keep, d_in), generator=gen) * scale.unsqueeze(1))
    x_task = torch.randn((n_task, d_in), generator=gen)
    h0 = torch.randn((d_out,), generator=gen)

    q_keep = double_gs_qr(x_keep.T)
    orth_err = float(torch.linalg.matrix_norm(q_keep.T @ q_keep - torch.eye(q_keep.shape[1])).item())
    _check(orth_err < 1e-6, f"Double-GS orthogonality error too high: {orth_err}")

    a0, b0, q_keep2, w_white = init_gauge_whitened_lora(x_keep, x_task, rank=rank, out_dim=d_out)
    _check(torch.allclose(w_white, w_white.T, atol=1e-5), "W_white must be symmetric")
    init_leak = float(torch.linalg.matrix_norm(a0 @ q_keep2).item()) / float(torch.linalg.matrix_norm(a0).item())
    _check(init_leak < 1e-6, f"init nullspace leak too high: {init_leak}")

    # Demonstrate pre-NS BF16 DGS leak vs post-NS FP32 DGS cure!
    raw_g = torch.randn((rank, d_in), generator=gen)
    g_pre_proj = project_post_ns_double_gs(raw_g, q_keep2)
    ns_out = newton_schulz_quintic_bf16(g_pre_proj, steps=5)
    pre_ns_leak = float(torch.linalg.matrix_norm(ns_out @ q_keep2).item()) / float(torch.linalg.matrix_norm(ns_out).item())
    cured = project_post_ns_double_gs(ns_out, q_keep2)
    post_ns_leak = float(torch.linalg.matrix_norm(cured @ q_keep2).item()) / float(torch.linalg.matrix_norm(cured).item())
    _check(pre_ns_leak > post_ns_leak and post_ns_leak < 1e-6, f"post-NS cure failed: pre={pre_ns_leak}, post={post_ns_leak}")

    # Drop-in PyTorch hook: step-0 parity + 6 autograd steps with Muon NS + Weft radial clamp.
    eta_max, num_layers = 0.04, 4
    hook = GaugeWhitenedLoRAHook(a0, b0, q_keep2, h0, eta_max=eta_max, num_layers=num_layers)
    _check(float(hook(x_task).abs().max().item()) == 0.0, "step-0 output must be exact 0.0")
    target = torch.randn((n_task, d_out), generator=gen) * 2.5
    max_step_leak, max_radial_cos, final_eta, final_s_eta = 0.0, 0.0, 0.0, 0.0
    for step in range(6):
        hook.zero_grad()
        out = hook(x_task)
        loss = (out - target).pow(2).mean()
        loss.backward()
        _check(hook.lora_a.grad is not None and bool(torch.isfinite(hook.lora_a.grad).all().item()), "non-finite grad A")
        _check(hook.lora_b.grad is not None and bool(torch.isfinite(hook.lora_b.grad).all().item()), "non-finite grad B")
        with torch.no_grad():
            hook.lora_b.sub_(0.5 * hook.lora_b.grad)
        metrics = hook.post_step(x_task, lr=0.05, use_muon_ns=(step % 2 == 0))
        max_step_leak = max(max_step_leak, metrics["nullspace_leak"])
        final_eta, final_s_eta = metrics["eta_post"], metrics["s_eta"]
        with torch.no_grad():
            dh = hook(x_task)
            u0 = h0 / torch.linalg.vector_norm(h0)
            rad_cos = float(((dh @ u0).abs().max() / torch.clamp(torch.linalg.vector_norm(dh, dim=-1).max(), min=1e-12)).item())
            max_radial_cos = max(max_radial_cos, rad_cos)
    _check(max_step_leak < 1e-6, f"post-step nullspace leak >= 1e-6: {max_step_leak}")
    _check(max_radial_cos < 1e-6, f"radial projection leak >= 1e-6: {max_radial_cos}")
    _check(final_eta <= (eta_max / num_layers) + 1e-12, f"eta clamp exceeded: {final_eta}")
    _check(final_s_eta <= 0.5 * final_eta + 1e-12, f"Weft s(eta) bound exceeded: {final_s_eta}")

    return {
        "orth_err": round(orth_err, 9),
        "pre_ns_bf16_leak": round(pre_ns_leak, 6),
        "post_ns_dgs_leak": round(max_step_leak, 9),
        "max_radial_cos": round(max_radial_cos, 9),
        "final_eta": round(final_eta, 6),
        "eta_cap": round(eta_max / num_layers, 6),
        "final_s_eta": round(final_s_eta, 6),
    }


def _run_p3_prefix_hoist_cache() -> dict[str, Any]:
    _expect_raises(ValueError, lambda: PrefixHoistCache(track_mode="opt"), "must reject opt track")
    _expect_raises(ValueError, lambda: PrefixHoistCache(track_mode="opt-inkling"), "must reject opt-* track")

    tree = build_grpo_tree_spec(1024, [512] * 8)
    _check(tree.total_tree_tokens == 5120 and tree.naive_tokens == 12288 and tree.token_reduction_ratio == 2.4, f"tree mismatch: {tree}")
    _check(tree.parents == (-1, 0, 0, 0, 0, 0, 0, 0, 0), "bad depth-1 parents")
    plan_dict = tree.to_wc_opti_plan_dict()
    _check(plan_dict["tree_tokens"] == 5120 and plan_dict["flat_tokens"] == 12288 and len(plan_dict["leaf_spans"]) == 8, "bad wc-opti plan dict")

    # Exact Delta=0 activation & gradient equivalence across G=4 GRPO rollouts on frozen L0..5 stack.
    gen = torch.Generator().manual_seed(1337)
    vocab, d_model, n_frozen = 64, 16, 6
    emb_w = torch.randn((vocab, d_model), generator=gen) * 0.2
    layer_ws = [torch.randn((d_model, d_model), generator=gen) * 0.1 for _ in range(n_frozen)]
    up_w1 = nn.Parameter(torch.randn((d_model, d_model), generator=gen) * 0.1)
    up_w2 = nn.Parameter(up_w1.detach().clone())

    def frozen_prefix_stack(ids: torch.Tensor) -> torch.Tensor:
        h = emb_w[ids]
        for w in layer_ws:
            h = h + torch.tanh(h @ w)
        return h

    def suffix_from_entry(_entry: HoistedPrefixEntry, comp_ids: torch.Tensor) -> torch.Tensor:
        return frozen_prefix_stack(comp_ids)

    prompt_ids = torch.randint(0, vocab, (1, 12), generator=gen)
    comps = [torch.randint(0, vocab, (1, 5 + g), generator=gen) for g in range(4)]
    p_list, c_lists = to_wc_opti_group_tuple(prompt_ids, comps)
    _check(len(p_list) == 12 and [len(c) for c in c_lists] == [5, 6, 7, 8], "to_wc_opti_group_tuple mismatch")

    cache = PrefixHoistCache(track_mode="ft", frozen_layers=n_frozen)
    hoisted_list, grp_tree = cache.hoist_grpo_group(prompt_ids, comps, frozen_prefix_stack, suffix_from_entry)
    # Second call on the same prompt must hit the cache (misses stays 1, hits becomes 1).
    hoisted_list2, _ = cache.hoist_grpo_group(prompt_ids, comps, frozen_prefix_stack, suffix_from_entry)
    _check(cache.misses == 1 and cache.hits == 1, f"expected 1 miss / 1 hit, got {cache.stats()}")

    max_act_diff = 0.0
    uncached_list = [frozen_prefix_stack(torch.cat([prompt_ids, c], dim=1)) for c in comps]
    for h_c, h_c2, h_u in zip(hoisted_list, hoisted_list2, uncached_list):
        _check(torch.equal(h_c, h_u) and torch.equal(h_c, h_c2), "hoisted prefix must match uncached bit-exactly")
        max_act_diff = max(max_act_diff, float((h_c - h_u).abs().max().item()))

    loss_hoist = sum((h @ up_w1).pow(2).mean() for h in hoisted_list)
    loss_unc = sum((h @ up_w2).pow(2).mean() for h in uncached_list)
    loss_hoist.backward()
    loss_unc.backward()
    _check(up_w1.grad is not None and up_w2.grad is not None, "missing upper-layer gradients")
    grad_diff = float((up_w1.grad - up_w2.grad).abs().max().item())
    _check(grad_diff == 0.0, f"upper-layer gradient diff must be 0.0, got {grad_diff}")

    # Also verify causal self-attention KV-cached prefix hoisting matches uncached full causal attention!
    wq = torch.randn((d_model, d_model), generator=gen) * 0.2
    wk = torch.randn((d_model, d_model), generator=gen) * 0.2
    wv = torch.randn((d_model, d_model), generator=gen) * 0.2
    scale_attn = 1.0 / math.sqrt(float(d_model))

    def causal_attn_full(ids: torch.Tensor) -> torch.Tensor:
        x = emb_w[ids]
        q, k, v = x @ wq, x @ wk, x @ wv
        seq = x.shape[1]
        scores = (q @ k.transpose(-2, -1)) * scale_attn
        mask = torch.triu(torch.ones((seq, seq), dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        return torch.softmax(scores, dim=-1) @ v

    def causal_attn_prefix(ids: torch.Tensor) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]:
        x = emb_w[ids]
        q, k, v = x @ wq, x @ wk, x @ wv
        seq = x.shape[1]
        scores = (q @ k.transpose(-2, -1)) * scale_attn
        mask = torch.triu(torch.ones((seq, seq), dtype=torch.bool), diagonal=1)
        out = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1) @ v
        return out, ((k, v),)

    def causal_attn_suffix(entry: HoistedPrefixEntry, comp_ids: torch.Tensor) -> torch.Tensor:
        x = emb_w[comp_ids]
        q_c, k_c, v_c = x @ wq, x @ wk, x @ wv
        k_p, v_p = entry.layer_kv_cache[0]
        k_all, v_all = torch.cat([k_p, k_c], dim=1), torch.cat([v_p, v_c], dim=1)
        p_len, c_len = entry.prompt_len, x.shape[1]
        scores = (q_c @ k_all.transpose(-2, -1)) * scale_attn
        cmask = torch.triu(torch.ones((c_len, c_len), dtype=torch.bool), diagonal=1)
        full_mask = torch.cat([torch.zeros((c_len, p_len), dtype=torch.bool), cmask], dim=1)
        return torch.softmax(scores.masked_fill(full_mask, float("-inf")), dim=-1) @ v_all

    kv_cache = PrefixHoistCache(track_mode="ft", frozen_layers=1)
    kv_hoisted, _ = kv_cache.hoist_grpo_group(prompt_ids, comps, causal_attn_prefix, causal_attn_suffix)
    kv_max_diff = max(
        float((h_kv - causal_attn_full(torch.cat([prompt_ids, c], dim=1))).abs().max().item())
        for h_kv, c in zip(kv_hoisted, comps)
    )
    _check(kv_max_diff < 1e-6, f"causal KV hoist diff too high: {kv_max_diff}")

    return {
        "tree_token_reduction_g8": tree.token_reduction_ratio,
        "grp_tree_tokens": grp_tree.total_tree_tokens,
        "cache_hits": cache.hits,
        "cache_misses": cache.misses,
        "max_activation_diff": max_act_diff,
        "upper_grad_diff": grad_diff,
        "causal_kv_max_diff": round(kv_max_diff, 9),
    }


def _run_submission_readiness() -> dict[str, Any]:
    yaml_path = REPO_ROOT / "simulated_submission" / "submission_ft_lean.yaml"
    report = check_repo_readiness(REPO_ROOT, yaml_path, require_draft=True)
    _check(report["passed"] is True and not report["errors"], f"readiness failed: {report['errors']}")

    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    v1_errs = validate_submission_yaml(payload, strict_final=False)
    _check(not v1_errs, f"halo_guards validate_submission_yaml failed: {v1_errs}")

    # Negative controls: final_review=True, unknown key, pip install, non-str extra.
    bad = dict(payload)
    bad["final_review"] = True
    bad["rogue_key"] = 1
    bad["run"] = {**payload["run"], "command": "pip install foo && halo launch"}
    bad["extra"] = {"model": 123}
    neg_errs = validate_exact_schema_v1(bad, require_draft=True)
    _check(len(neg_errs) >= 4, f"expected >=4 negative schema errors, got {neg_errs}")
    return {
        "repo_readiness_passed": report["passed"],
        "files_checked": report["files_checked"],
        "negative_errors_caught": len(neg_errs),
    }


try:
    import pytest as _pytest
except ImportError:  # pragma: no cover - standalone script execution without pytest
    _pytest = None

if _pytest is not None:

    @_pytest.fixture(scope="module")
    def p5a_ctx() -> tuple[Any, ...]:
        """Module-scoped Lean 4.36.0 R_lex context shared by P5a/P5b pytest cases."""
        return _run_p5a_live_lean_r_lex()["live_scores_for_p5b"]


def test_p5a_live_lean_r_lex(p5a_ctx: tuple[Any, ...] | None = None) -> None:
    if p5a_ctx is None:
        _run_p5a_live_lean_r_lex()
        return
    _check(len(p5a_ctx) == 4, f"invalid p5a_ctx tuple length: {len(p5a_ctx)}")


def test_p5b_offline_grpo_and_riccati(p5a_ctx: tuple[Any, ...] | None = None) -> None:
    ctx = _run_p5a_live_lean_r_lex()["live_scores_for_p5b"] if p5a_ctx is None else p5a_ctx
    _run_p5b_offline_grpo_and_riccati(ctx)


def test_p4_gauge_whitened_lora() -> None:
    _run_p4_gauge_whitened_lora()


def test_p3_prefix_hoist_cache() -> None:
    _run_p3_prefix_hoist_cache()


def test_submission_readiness() -> None:
    _run_submission_readiness()


def main() -> int:
    p5a = _run_p5a_live_lean_r_lex()
    ctx = p5a.pop("live_scores_for_p5b")
    report = {
        "p5a_live_r_lex": p5a,
        "p5b_offline_grpo_riccati": _run_p5b_offline_grpo_and_riccati(ctx),
        "p4_gauge_whitened_lora": _run_p4_gauge_whitened_lora(),
        "p3_prefix_hoist_cache": _run_p3_prefix_hoist_cache(),
        "submission_readiness": _run_submission_readiness(),
    }
    digest = hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()
    print(json.dumps({"status": "PASS", "digest_sha256": digest, "report": report}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
