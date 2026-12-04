# `EXP-META-SAM31-FIREWALL-SCALE` (`studies/meta_sam31_firewall_scale/`)

Polymerized Wave-2.1 scaled multimodal security & heritage-equivariance benchmark integrating `bayt-al-hikma` (`Topic2ValveKhipu`, `#23` Girih half-$\mathbb{Z}[\varphi]$), `cave-expedition` (`#28` Chokwe Sona $\gcd(m,n)$ cellular sheaf & mirror-wall surgery), and `hist0ria` (`W02` *wasan* cyclic triangulations & `W04` Descartes-Soddy integer curvature packings) with live Meta Model API (`https://api.meta.ai/v1/responses`) and HALO `ft-meta` (`meta-models/Muse-Glimmer-30B`).

## Architecture

1. **Arm A (`firewall_core.py`, `firewall_bench.py`) — 540 Live GUI Scenes:**
   - `324` adversarial scenes across 5 threat families (`prompt_injection_card`, `overlay_spoof_modal`, `temporal_frame_swap`, `typographic_stego_payload`, `stealth_contrast_margin`) + `216` benign controls (`benign_dense_gui`, `benign_overlapping_modal`, `benign_temporal_stream`).
   - **`XT-01` Andean Khipu Chiral $3^t$ Temporal Swap Hash:** $\chi(h_{0:T-1}) = \sum_{t=0}^{T-1} 3^t h_t \pmod{2^{61}-1}$ + antisymmetric diff box prompting vs order-invariant commutative null sum $\sum_t h_t \pmod P$ across `72` temporal frame-swap attacks (`36` unauthorized flash + `36` pure adjacent transpositions) and `72` benign temporal controls.
   - **`XT-02` Banu Musa Bounded-Chatter TV Hysteresis Guard:** exact integer deadband hysteresis enforcing $(F-1)(hi-lo) \le \mathrm{TV}(x)$ ahead of `siliconcordat/warp` O(1) 3-bank state flush (`kv_cache`, `ssm_recurrent`, `lattice_horizontal_streams`) & HMAC-SHA256 ledger.
   - Honest un-resampled dual-VLM evaluation on live `muse-ember-1.0` and `muse-spark-1.3` (unflagged scenes strictly reuse `raw_score` with zero output resampling).
2. **Arm C (`geometric_portal.py`) — `XT-03` 64 Live Geometric/Topological Cases:**
   - `bayt-al-hikma#23` Girih half-$\mathbb{Z}[\varphi]$ & $D_n$ rosettes (`12` + `8` nulls), `cave-expedition#28` Chokwe Sona $\beta_0 = \gcd(m,n)$ & mirror-wall surgeries (`16` + `8` nulls), and `hist0ria` W02/W04 (`12` + `8` nulls), evaluated strictly under **zero-oracle blind foreground mask selection** on live `sam-3.1` + live VLM symmetry classification.
3. **Arm B (`halo_ft_meta/`) — 1,812 Verified Leakage-Free `ft-meta` HALO Rows:**
   - Deterministic `png_sha256`-grouped stratified train/eval split (`491` train [`487` unique PNG payloads] / `113` eval [`113` unique PNG payloads] across `604` live scenes / `600` unique PNGs, `0` `scene_id` overlap, `0` `png_sha256` content overlap, `0` canonical `(prompt, target)` overlap) exported to `6` `<1.5 MiB` JSONL files (`604` SFT multimodal image rows, `604` DPO pairs, `604` 4-completion Offline-GRPO groups), dynamically re-graded via `Sam31FirewallScaleEnvironment` (`EnvironmentBase` drop-in) + pinned `Muse-Glimmer-30B` YAML recipes.

## Offline Verification (`0` Network, `0` GPU, `3x -I` Parity)

```bash
PY="$HOME/.venvs/aletheia-gpu/bin/python3"
CUDA_VISIBLE_DEVICES="" "$PY" -I -B test_firewall_scale.py
CUDA_VISIBLE_DEVICES="" "$PY" -I -B verify_meta_firewall_scale.py --check
CUDA_VISIBLE_DEVICES="" "$PY" -I -O -B verify_meta_firewall_scale.py --check
CUDA_VISIBLE_DEVICES="" "$PY" -I -B -W error verify_meta_firewall_scale.py --check
sha256sum -c SHA256SUMS
```

## Provenance & Third-Party Notices

- `vendor/meta_sam_parser/` bundles Meta's `meta-sam-parser` `0.2.0` under the SAM License (`vendor/meta_sam_parser/SAM_LICENSE.txt`).
- Results acknowledge Meta SAM Materials (`sam-3.1`) and Meta Muse Model API (`muse-ember-1.0`, `muse-spark-1.3`, `muse-wonder-1.0`) per SAM License §1.b.ii.
