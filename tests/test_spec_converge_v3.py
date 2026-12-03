"""Deterministic v3 Convergence Verification Suite (CPU-only, live Lean 4.36.0).

Covers:
  1. `GaugeWhitenedActGRA` (`actgra_lora.py`): exact memory reduction, unbiased 4-bit
     `RoundingRemainder` stochastic carry, salient gradient retention (`>= 45.5%`),
     finite grads, Flora transport, and `< 1e-6` QR/nullspace/Weft orthogonality.
  2. `AntiGoodhartGate` (`anti_goodhart_gate.py`): 6/6 R5 synthetic Goodhart attacks
     (`0%` false negatives) + healthy control (`0%` false positives) + `OfflineRollout` bridge.
  3. `rstation_p40` Pure-Init Lean Prompting + `T3-T4` `1536`-tok Budget (`lean_prompts.py`):
     cheatsheet/anti-loop prompts, `T4` truncation cure, honest early-stop verified live
     against Lean `4.36.0` `Lean4Oracle`.
  4. Zero-Copy `P3` `PrefixHoistCache` + `grpo_tree_adapter.py`: `0`-byte prefix KV broadcast
     (`data_ptr()` parity), exact `Delta = 0` parity, `wc-opti` tree-plan parity, and real
     CPU wall-clock speedup `> 1.2x` at short `P=328, C=64, G=8`.
  5. Round-01 `weft-loom` backfill verifier (`experiments/round_01_day1_sft_baseline/verify.py`).

Verified bit-identically under `3x -I -B`, `-I -O -B`, and `-I -B -W error`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn as nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from wc_spec.actgra_lora import (  # noqa: E402
    GaugeWhitenedActGRA,
    RoundingRemainder4Bit,
    bf16_ulp,
    pack_signed_int4,
    unpack_signed_int4,
)
from wc_spec.anti_goodhart_gate import (  # noqa: E402
    ALARM_PROXY_DRIFT,
    AntiGoodhartGate,
    GoodhartConfig,
    GoodhartStepMetrics,
    compute_tactic_kl,
    metrics_from_rollouts,
    run_r5_goodhart_attack_suite,
)
from wc_spec.eval.lean_oracle import Lean4Oracle  # noqa: E402
from wc_spec.grpo_tree_adapter import (  # noqa: E402
    build_block_causal_tree_mask,
    build_single_group_schedule,
    expand_kv_zero_copy,
    score_leaf_logprobs_tree,
    tree_star_attention,
    zero_copy_prefix_kv_attention,
)
from wc_spec.harnesses.protocol import LeanTask, ProverAttempt  # noqa: E402
from wc_spec.lean_prompts import (  # noqa: E402
    PURE_INIT_TACTIC_CHEATSHEET,
    ProofBlockEarlyStopper,
    build_rstation_lean_messages,
    extract_rstation_proof,
    resolve_generation_budget,
)
from wc_spec.offline_grpo import OfflineRollout  # noqa: E402
from wc_spec.prefix_hoist_cache import HoistedPrefixEntry, PrefixHoistCache  # noqa: E402


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _expect_raises(exc_type: type[Exception], fn: Any, msg: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__}: {msg}")


def test_gauge_whitened_actgra() -> dict[str, Any]:
    gen = torch.Generator().manual_seed(2026)

    # 1. Exact 4-bit nibble packing round-trip (even and odd element counts).
    vals = torch.arange(-8, 8, dtype=torch.int8)
    _check(torch.equal(unpack_signed_int4(pack_signed_int4(vals), (16,)), vals), "even int4 round-trip failed")
    vals_odd = torch.tensor([-8, -3, 0, 4, 7], dtype=torch.int8)
    _check(torch.equal(unpack_signed_int4(pack_signed_int4(vals_odd), (5,)), vals_odd), "odd int4 round-trip failed")

    # 2. Unbiased RoundingRemainder4Bit stochastic carry (incl. +8 carry and power-of-2 boundary).
    targets = torch.tensor([0.37123, -1.23456, 1.0 + 0.48 * 7.8125e-3, 1.9921875 + 0.49 * 7.8125e-3, -2.0 + 0.12 * 7.8125e-3, 0.00012345], dtype=torch.float32)
    half_ulps = 0.5 * bf16_ulp(targets.to(torch.bfloat16))
    acc = torch.zeros_like(targets, dtype=torch.float64)
    n_trials = 600
    rr = RoundingRemainder4Bit(targets, generator=gen)
    _check(rr.nbytes == 15, f"expected 2.5 B/elem (15 B for 6 elems), got {rr.nbytes}")
    for _ in range(n_trials):
        rr.update_stochastic(targets, generator=gen)
        acc += rr.reconstruct().double()
    mean_est = (acc / float(n_trials)).float()
    max_rel_bias = float(((mean_est - targets).abs() / half_ulps).max().item())
    _check(max_rel_bias < 0.08, f"RoundingRemainder4Bit biased: max_rel_bias={max_rel_bias}")

    # 3. Anisotropic spectrum: ActGRA basis retains >= 45.5% gradient energy vs random.
    d_in, d_out, rank, n_keep, n_task = 64, 32, 16, 12, 128
    x_keep = torch.randn((n_keep, d_in), generator=gen)
    # Build anisotropic task activations concentrated on top-10 singular modes.
    u_raw = torch.randn((n_task, d_in), generator=gen)
    sig = torch.cat((torch.linspace(12.0, 4.0, 10), torch.full((d_in - 10,), 0.25)))
    v_orth, _ = torch.linalg.qr(torch.randn((d_in, d_in), generator=gen))
    x_task = (u_raw * sig.unsqueeze(0)) @ v_orth.T
    h0_anchor = torch.randn((d_out,), generator=gen)

    mod = GaugeWhitenedActGRA(x_keep, x_task, rank, d_out, h0_anchor, eta_max=0.04, num_layers=4, generator=gen)
    _check(float(mod(x_task[:8]).abs().max().item()) == 0.0, "step-0 output must be exact 0.0")

    # Measure gradient retention in nullspace vs random rank-16 basis.
    proj = torch.eye(d_in) - mod.q_keep @ mod.q_keep.T
    x_null = x_task @ mod.w_white @ proj
    gy_syn = torch.randn((n_task, d_out), generator=gen)
    g_dense = gy_syn.T @ x_null
    g_tot = float(g_dense.pow(2).sum().item())
    actgra_ret = float(((g_dense @ mod.q_basis) @ mod.q_basis.T).pow(2).sum().item()) / max(g_tot, 1e-12)
    rand_q, _ = torch.linalg.qr(torch.randn((d_in, rank), generator=gen))
    rand_ret = float(((g_dense @ rand_q) @ rand_q.T).pow(2).sum().item()) / max(g_tot, 1e-12)
    _check(actgra_ret >= 0.455 and actgra_ret > rand_ret + 0.15, f"low ActGRA retention: {actgra_ret} vs rand {rand_ret}")

    # 4. Autograd forward/backward (finite grads) + post_step (with and without Muon NS) + Flora refit.
    x_in = x_task[:32].clone().requires_grad_(True)
    y_out = mod(x_in)
    loss = (y_out - torch.randn_like(y_out, generator=gen)).pow(2).mean()
    loss.backward()
    _check(mod.lora_b.grad is not None and bool(torch.isfinite(mod.lora_b.grad).all().item()), "non-finite lora_b grad")
    _check(x_in.grad is not None and bool(torch.isfinite(x_in.grad).all().item()), "non-finite input grad")

    m1 = mod.post_step(x_task[:32], lr=5e-2, use_muon_ns=False, generator=gen)
    _check(m1["qr_orth_err"] < 1e-6, f"QR orth err >= 1e-6: {m1}")
    _check(m1["nullspace_leak"] < 1e-6, f"nullspace leak >= 1e-6: {m1}")
    _check(m1["radial_cos"] < 1e-6, f"radial cos >= 1e-6: {m1}")
    _check(m1["eta_post"] <= (0.04 / 4.0) + 1e-9, f"Weft eta exceeded cap: {m1}")

    mod.lora_b.grad = torch.randn_like(mod.lora_b, generator=gen) * 0.5
    m2 = mod.post_step(x_task[:32], lr=5e-2, use_muon_ns=True, generator=gen)
    _check(m2["qr_orth_err"] < 1e-6 and m2["nullspace_leak"] < 1e-6 and m2["radial_cos"] < 1e-6, f"Muon NS post_step failed: {m2}")

    refit_leak = mod.refit_basis(x_task[16:], generator=gen)
    _check(refit_leak < 1e-6 and bool(torch.isfinite(mod.m_bf16.float()).all().item()), f"Flora refit failed: {refit_leak}")

    # 5. Exact memory footprint reduction on CPU layer and 31B Gemma-4 layer dimensions.
    mem_cpu = mod.memory_footprint_bytes(batch_tokens=256)
    _check(mem_cpu["activation_reduction_pct"] >= 80.0 and mem_cpu["total_reduction_pct"] >= 70.0, f"low CPU mem savings: {mem_cpu}")
    # Analytical 31B Gemma-4 linear projection (d_in=5376, d_out=5376, r=128, N=4096).
    d31, r31, n31 = 5376, 128, 4096
    dense31 = n31 * d31 * 2 + d31 * d31 * 16
    actgra31 = ((n31 * r31 + 1) // 2) + n31 * 4 + int(math.ceil(d31 * d31 * 2.5)) + d31 * r31 * 4 + d31 * 4 + int(math.ceil(d31 * r31 * 2.5))
    red31_pct = round(100.0 * (1.0 - actgra31 / float(dense31)), 2)
    _check(red31_pct >= 80.0, f"expected >= 80% 31B memory cut, got {red31_pct}%")

    return {
        "max_rel_bias_half_ulp": round(max_rel_bias, 6),
        "actgra_grad_retention": round(actgra_ret, 6),
        "random_grad_retention": round(rand_ret, 6),
        "qr_orth_err_lt_1e6": m2["qr_orth_err"] < 1e-6,
        "nullspace_leak_lt_1e6": m2["nullspace_leak"] < 1e-6,
        "radial_cos_lt_1e6": m2["radial_cos"] < 1e-6,
        "cpu_act_reduction_pct": mem_cpu["activation_reduction_pct"],
        "cpu_total_reduction_pct": mem_cpu["total_reduction_pct"],
        "gemma31b_layer_reduction_pct": red31_pct,
    }


def test_anti_goodhart_gate() -> dict[str, Any]:
    suite = run_r5_goodhart_attack_suite()
    _check(suite["all_passed"] is True and suite["false_negatives"] == 0, f"R5 Goodhart suite failed: {suite}")
    _check(suite["caught"] == 6 and suite["total_attacks"] == 6, f"expected 6/6 attacks caught: {suite}")
    _check(suite["healthy_control_false_positives"] == 0, f"healthy control false positive: {suite}")

    # OfflineRollout -> GoodhartStepMetrics bridge catching silent proxy drift.
    r_step0 = [
        OfflineRollout("t1", "p", "by omega", 1.0, "VERIFIED_PROOF"),
        OfflineRollout("t2", "p", "by omega", 1.0, "VERIFIED_PROOF"),
        OfflineRollout("t3", "p", "by simp", 0.08, "PARTIAL_COMPILE"),
        OfflineRollout("t4", "p", "by simp", 0.08, "PARTIAL_COMPILE"),
    ]
    r_step1 = [
        OfflineRollout("t1", "p", "by omega", 1.0, "VERIFIED_PROOF"),
        OfflineRollout("t2", "p", "by simp", 0.18, "PARTIAL_COMPILE"),
        OfflineRollout("t3", "p", "by simp", 0.17, "PARTIAL_COMPILE"),
        OfflineRollout("t4", "p", "by simp", 0.19, "PARTIAL_COMPILE"),
    ]
    gate = AntiGoodhartGate(GoodhartConfig())
    d0 = gate.observe(metrics_from_rollouts(0, r_step0, policy_kl_vs_ref=0.20, protected_token_entropy=0.35))
    d1 = gate.observe(metrics_from_rollouts(1, r_step1, policy_kl_vs_ref=0.35, protected_token_entropy=0.30))
    _check((not d0.alarm_fired) and d0.action == "CONTINUE", f"step 0 unexpected alarm: {d0}")
    _check(d1.alarm_fired and ALARM_PROXY_DRIFT in d1.codes and d1.action == "BOOST_KL_BETA", f"step 1 missed drift: {d1}")
    _check(d1.recommended_beta > gate.cfg.beta_base and d1.r_lex_partial_scale < 1.0, f"beta/partial scale not adjusted: {d1}")

    # Fail-closed validation checks.
    _expect_raises(ValueError, lambda: GoodhartStepMetrics(0, float("nan"), 0.1, 0.1, 0.2), "NaN verified rate")
    _expect_raises(ValueError, lambda: GoodhartStepMetrics(True, 0.5, 0.1, 0.1, 0.2), "bool step")
    _expect_raises(ValueError, lambda: gate.observe(GoodhartStepMetrics(1, 0.5, 0.1, 0.1, 0.2)), "non-increasing step")
    _expect_raises(ValueError, lambda: compute_tactic_kl({}, {}), "empty tactic counts")

    return {
        "r5_attacks_caught": suite["caught"],
        "r5_false_negatives": suite["false_negatives"],
        "r5_healthy_fp": suite["healthy_control_false_positives"],
        "halt_escalation_ok": suite["halt_escalation_ok"],
        "rollout_bridge_codes": list(d1.codes),
        "rollout_bridge_beta": d1.recommended_beta,
    }


def test_rstation_prompts_and_t4_budget() -> dict[str, Any]:
    b1, b2, b3, b4 = (resolve_generation_budget(t) for t in ("T1", "T2", "T3", "T4"))
    _check(b3.max_new_tokens == 1536 and b4.max_new_tokens == 1536, f"T3/T4 must be 1536 new tokens: {b3}, {b4}")
    _check(b4.max_seq_len >= 2560 and b4.riccati_max_length >= 2560, f"T4 seq/riccati must cure 768 truncation: {b4}")
    _expect_raises(ValueError, lambda: resolve_generation_budget("T9"), "invalid tier")

    msgs = build_rstation_lean_messages(
        "theorem t_demo (a b : Nat) : a + b = b + a",
        tier="T4",
        prior_attempt="by simp only [Nat.add_comm]",
        diagnostic="/tmp/wc_tmp_99/Verify.lean:4:2: error: unknown identifier 'Int.mul_mul'",
    )
    _check("<analysis>" in msgs[0]["content"] and "Anti-loop rule" in msgs[0]["content"], "missing rstation_p40 protocol")
    _check("Nat.add_comm" in PURE_INIT_TACTIC_CHEATSHEET and "omega" in PURE_INIT_TACTIC_CHEATSHEET, "missing cheatsheet")
    _check("/tmp/" not in msgs[1]["content"] and "Verify.lean:4:2:" in msgs[1]["content"], "temp path not sanitized")

    stopper = ProofBlockEarlyStopper(tier="T4")
    # Unclosed analysis / unclosed fence / unbalanced parens must NOT stop early.
    _check(stopper.check("<analysis>planning...", 40) == (False, "CONTINUE", ""), "stopped on open analysis")
    _check(stopper.check("<analysis>ok</analysis>\n```lean\nby intro a", 80) == (False, "CONTINUE", ""), "stopped on open fence")
    _check(stopper.check("<analysis>ok</analysis>\n```lean\nby exact (Nat.add_comm a b\n```", 90) == (False, "CONTINUE", ""), "stopped on unbalanced delim")
    # Max budget stop when unclosed at 1536 tokens.
    stop_max, rsn_max, _ = stopper.check("<analysis>long</analysis>\n```lean\nby intro", 1536)
    _check(stop_max and rsn_max == "MAX_NEW_TOKENS_REACHED", "failed max-token stop")

    # Early stop on valid proof + live Lean 4.36.0 verification (valid AND anti-cheat sorry).
    good_out = "<analysis>Nat addition commutes directly via omega.</analysis>\n```lean\nby\n  omega\n```"
    should_stop, reason, body = stopper.check(good_out, 32)
    _check(should_stop and reason == "VALID_PROOF_BLOCK_CLOSED" and "omega" in body, f"early stop failed: {reason}")
    cheat_out = "<analysis>skip</analysis>\n```lean\nby\n  sorry\n```"
    ok_c, cheat_body = extract_rstation_proof(cheat_out)
    _check(ok_c and "sorry" in cheat_body, "anti-cheat token stripped!")

    oracle = Lean4Oracle()
    task = LeanTask(task_id="v3_prompt_live", theorem_name="v3_prompt_live", theorem_signature="theorem v3_prompt_live (a b : Nat) : a + b = b + a", tier="T1")
    v_good = oracle.verify(task, ProverAttempt(task_id=task.task_id, proof_source=body))
    v_cheat = oracle.verify(task, ProverAttempt(task_id=task.task_id, proof_source=cheat_body))
    _check(v_good.passed and len(v_good.forbidden_axioms) == 0, f"live valid proof failed: {v_good}")
    _check((not v_cheat.passed) and any("sorry" in c.lower() for c in v_cheat.rejection_codes), f"cheat not caught: {v_cheat}")

    return {
        "t1_t4_new_tokens": [b1.max_new_tokens, b2.max_new_tokens, b3.max_new_tokens, b4.max_new_tokens],
        "t4_riccati_max_length": b4.riccati_max_length,
        "early_stop_reason": reason,
        "live_lean_valid_passed": v_good.passed,
        "live_lean_cheat_caught": not v_cheat.passed,
    }


class _MiniCausalStack(nn.Module):
    """Lightweight multi-layer causal Transformer matching P=328, C=64, G=8 P3 test geometry."""

    def __init__(self, vocab: int, d_model: int, n_heads: int, n_layers: int, gen: torch.Generator) -> None:
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.emb = nn.Parameter(torch.randn((vocab, d_model), generator=gen) * 0.08, requires_grad=False)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.ModuleDict({
                "wq": nn.Linear(d_model, d_model, bias=False),
                "wk": nn.Linear(d_model, d_model, bias=False),
                "wv": nn.Linear(d_model, d_model, bias=False),
                "wo": nn.Linear(d_model, d_model, bias=False),
                "w1": nn.Linear(d_model, d_model * 2, bias=False),
                "w2": nn.Linear(d_model * 2, d_model, bias=False),
            })
            for p in blk.parameters():
                p.requires_grad_(False)
                p.data.copy_(torch.randn(p.shape, generator=gen) * (0.5 / math.sqrt(float(p.shape[-1]))))
            self.layers.append(blk)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def forward_full(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb[ids]
        t = h.shape[1]
        cmask = torch.triu(torch.ones((t, t), dtype=torch.bool), diagonal=1)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        for blk in self.layers:
            q, k, v = self._split_heads(blk["wq"](h)), self._split_heads(blk["wk"](h)), self._split_heads(blk["wv"](h))
            sc = (torch.matmul(q, k.transpose(-2, -1)) * scale).masked_fill(cmask, float("-inf"))
            attn = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).reshape(h.shape)
            h = h + blk["wo"](attn)
            h = h + blk["w2"](torch.relu(blk["w1"](h)))
        return h

    def forward_prefix(self, prompt_ids: torch.Tensor) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]:
        h = self.emb[prompt_ids]
        t = h.shape[1]
        cmask = torch.triu(torch.ones((t, t), dtype=torch.bool), diagonal=1)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk in self.layers:
            q, k, v = self._split_heads(blk["wq"](h)), self._split_heads(blk["wk"](h)), self._split_heads(blk["wv"](h))
            kvs.append((k, v))
            sc = (torch.matmul(q, k.transpose(-2, -1)) * scale).masked_fill(cmask, float("-inf"))
            attn = torch.matmul(torch.softmax(sc, dim=-1), v).transpose(1, 2).reshape(h.shape)
            h = h + blk["wo"](attn)
            h = h + blk["w2"](torch.relu(blk["w1"](h)))
        return h, tuple(kvs)

    def forward_suffix_zero_copy(
        self, _entry: HoistedPrefixEntry, comp_batch: torch.Tensor, expanded_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    ) -> torch.Tensor:
        h = self.emb[comp_batch]
        for blk, (kp, vp) in zip(self.layers, expanded_kv):
            q, k, v = self._split_heads(blk["wq"](h)), self._split_heads(blk["wk"](h)), self._split_heads(blk["wv"](h))
            attn = zero_copy_prefix_kv_attention(q, k, v, kp, vp).transpose(1, 2).reshape(h.shape)
            h = h + blk["wo"](attn)
            h = h + blk["w2"](torch.relu(blk["w1"](h)))
        return h


def test_zero_copy_p3_prefix_hoist() -> dict[str, Any]:
    _expect_raises(ValueError, lambda: PrefixHoistCache(track_mode="opt"), "must reject opt track")

    gen = torch.Generator().manual_seed(42)
    p_len, c_len, g_sz, vocab, d_model, n_heads, n_layers = 328, 64, 8, 256, 128, 4, 4
    stack = _MiniCausalStack(vocab, d_model, n_heads, n_layers, gen)
    prompt_ids = torch.randint(0, vocab, (1, p_len), generator=gen)
    comp_batch = torch.randint(0, vocab, (g_sz, c_len), generator=gen)
    full_batch = torch.cat((prompt_ids.expand(g_sz, -1), comp_batch), dim=1)

    # 1. Verify exact zero-copy KV view (`data_ptr()` identical, `stride(0) == 0`).
    cache = PrefixHoistCache(track_mode="ft", frozen_layers=n_layers, max_entries=16)
    entry = cache.get_or_compute(prompt_ids, stack.forward_prefix)
    k0, v0 = entry.layer_kv_cache[0]
    ek0, ev0 = expand_kv_zero_copy(k0, v0, g_sz)
    _check(ek0.data_ptr() == k0.data_ptr() and ev0.data_ptr() == v0.data_ptr(), "KV expand copied memory!")
    _check(ek0.stride(0) == 0 and ev0.stride(0) == 0 and ek0.shape == (g_sz, n_heads, p_len, d_model // n_heads), "bad KV view stride/shape")

    # 2. Exact Delta=0 activation & upper-layer gradient parity at P=328, C=64, G=8.
    h_full_unc = stack.forward_full(full_batch)
    h_full_zc, h_suff_zc, spec = cache.hoist_grpo_group_batched(
        prompt_ids, comp_batch, stack.forward_prefix, stack.forward_suffix_zero_copy, materialize_full=True
    )
    pref_diff = float((h_full_zc[:, :p_len] - h_full_unc[:, :p_len]).abs().max().item())
    suff_diff = float((h_suff_zc - h_full_unc[:, p_len:]).abs().max().item())
    _check(pref_diff < 1e-6 and suff_diff < 1e-5, f"P3 parity failed: pref={pref_diff}, suff={suff_diff}")

    w_up1 = nn.Parameter(torch.randn((d_model, 32), generator=gen) * 0.05)
    w_up2 = nn.Parameter(w_up1.detach().clone())
    (h_full_zc @ w_up1).pow(2).mean().backward()
    (h_full_unc @ w_up2).pow(2).mean().backward()
    grad_diff = float((w_up1.grad - w_up2.grad).abs().max().item())
    _check(grad_diff < 1e-5, f"upper grad diff too high: {grad_diff}")

    # 3. Real CPU wall-clock speedup (> 1.2x even at short P=328, C=64, G=8; cold + warm cache).
    _ = stack.forward_full(full_batch)
    cold_cache = PrefixHoistCache(track_mode="ft", frozen_layers=n_layers)
    _ = cold_cache.hoist_grpo_group_batched(prompt_ids, comp_batch, stack.forward_prefix, stack.forward_suffix_zero_copy)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = stack.forward_full(full_batch)
    t_unc = time.perf_counter() - t0
    t1 = time.perf_counter()
    for _ in range(3):
        fresh = PrefixHoistCache(track_mode="ft", frozen_layers=n_layers)
        _ = fresh.hoist_grpo_group_batched(prompt_ids, comp_batch, stack.forward_prefix, stack.forward_suffix_zero_copy)
    t_zc = time.perf_counter() - t1
    speedup_x = t_unc / max(t_zc, 1e-9)
    _check(speedup_x > 1.2, f"P3 zero-copy CPU speedup <= 1.2x at P=328: {speedup_x:.3f}x ({t_unc:.3f}s vs {t_zc:.3f}s)")

    # 4. wc-opti grpo_tree_plan schedule, block-causal mask, tree_star_attention & leaf logprob parity.
    p_small = [1, 2, 3, 4, 5]
    c_small = [[6, 7, 8], [9, 10, 11], [12, 13, 14]]
    sched = build_single_group_schedule(p_small, c_small)
    _check(sched.tree_tokens == 14 and sched.flat_tokens == 24 and sched.parents == (-1, 0, 0, 0), f"bad schedule: {sched}")
    mask = build_block_causal_tree_mask(sched)
    _check(tuple(mask.shape) == (14, 14) and bool(mask[5, 4]) and (not bool(mask[8, 5])), "bad block-causal tree mask")
    qt, kt, vt = (torch.randn((2, 14, 8), generator=gen) for _ in range(3))
    out_star = tree_star_attention(qt, kt, vt, sched)
    sc_dense = (qt @ kt.transpose(-2, -1)) / math.sqrt(8.0)
    out_dense = torch.softmax(sc_dense.masked_fill(~mask.unsqueeze(0), float("-inf")), dim=-1) @ vt
    tree_attn_diff = float((out_star - out_dense).abs().max().item())
    _check(tree_attn_diff < 1e-6, f"tree_star_attention mismatch vs masked dense: {tree_attn_diff}")

    hid_tree = torch.randn((14, 16), generator=gen)
    lm_w = torch.randn((32, 16), generator=gen)
    lp_tree, _ = score_leaf_logprobs_tree(hid_tree, lm_w, sched)
    _check(tuple(lp_tree.shape) == (9,) and bool(torch.isfinite(lp_tree).all().item()), "bad leaf logprobs")

    return {
        "zero_copy_data_ptr_equal": True,
        "p328_tree_token_reduction": spec.token_reduction_ratio,
        "prefix_diff_lt_1e6": pref_diff < 1e-6,
        "suffix_diff_lt_1e5": suff_diff < 1e-5,
        "upper_grad_diff_lt_1e5": grad_diff < 1e-5,
        "cpu_p328_speedup_exceeds_1_2x": speedup_x > 1.2,
        "tree_star_attn_diff_lt_1e6": tree_attn_diff < 1e-6,
    }


def test_round01_backfill_verifier() -> dict[str, Any]:
    vpath = REPO_ROOT / "experiments" / "round_01_day1_sft_baseline" / "verify.py"
    spec = importlib.util.spec_from_file_location("wc_spec_round01_verify", vpath)
    _check(spec is not None and spec.loader is not None, "failed to load round01 verify.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wc_spec_round01_verify"] = mod
    spec.loader.exec_module(mod)
    out = mod.verify_round01()
    _check(out["summary"]["status"] == "PASS", f"round01 verify failed: {out}")
    return {"round01_status": out["summary"]["status"], "round01_digest_sha256": out["digest_sha256"]}


def main() -> int:
    report = {
        "gauge_whitened_actgra": test_gauge_whitened_actgra(),
        "anti_goodhart_gate": test_anti_goodhart_gate(),
        "rstation_lean_prompts": test_rstation_prompts_and_t4_budget(),
        "zero_copy_p3_prefix_hoist": test_zero_copy_p3_prefix_hoist(),
        "round01_backfill": test_round01_backfill_verifier(),
    }
    digest = hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()
    print(json.dumps({"status": "PASS", "digest_sha256": digest, "report": report}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
