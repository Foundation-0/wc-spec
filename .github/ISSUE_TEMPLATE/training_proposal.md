---
name: Training Proposal
about: Propose a HALO ft-* model choice, SFT/RLVR recipe, dataset pipeline, or geometry ablation
title: "[Proposal] "
labels: enhancement
assignees: ""
---

## Summary
<!-- One-paragraph summary of the post-training recipe, target HALO ft-* track, and hypothesis. -->

## Target Track & Base Model
- **HALO Track ID:** <!-- e.g., ft-gemma, ft-inkling, ft-hf, ft-gpt-oss, ft-mistral, ft-meta, ft-nemotron -->
- **Hugging Face Model ID:** <!-- exact base model ID -->
- **Partner Tracks Exercised:** <!-- white-circle, modal, nebius, baseten, firecrawl, openrouter, lovable -->

## Training & Data Pipeline
- **Stages:** <!-- e.g., SFT -> GRPO / MaxRL / DPO -->
- **Training Dataset & License:** <!-- provenance, synthetic generation method, contamination audit -->
- **Expected AWS 3-Seed Retrain Budget:** <!-- estimated runtime & GPU count per seed -->

## Evaluation & Negative Controls
- **Primary Unseen Eval Metric:** <!-- deterministic oracle / Lean kernel / benchmark -->
- **General-Capability Retention Check:** <!-- what held-out general eval guards against catastrophic forgetting -->
- **Known Footguns / Risks:** <!-- e.g., BOS=2, loop-depth sampling, WhiteCircleScorer 5 req/s pacing -->
