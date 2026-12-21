# AUREGRIM-0.5B (in progress, not complete)

AURE (gold, from Grimelia Aure) + GRIM (QGRIM/DGRIM/AIGRIM family).
Formal lineage: AIGRIM Sergeant derivative of Qwen2.5-0.5B-Instruct
(Alibaba, Apache-2.0, 494,032,768 parameters). Base weights are not
redistributed here; download from HuggingFace. New identity, honest
ancestry: name/behavior ours, weight lineage credited forever.

## Method
Sergeant grafts + WeightSpace dials + LoRA body training (last block
MLP down_proj, rank 16) + early stopping + general replay, CPU-only
approach in SPEED.md. Every claim held-out proven or labelled estimate.

## Measured status (2026-12-21)
- Base Qwen: held-out detention PPL 1173.78, general 42.28;
  published MMLU 46.8 / GSM8K 49.6; our hard exam 5/12.
- LoRA round 2 alpha 0.5: held-out 779.35 (34% better), general
  43.10 (2% worse). Beats round 1 on both axes.
- Not yet: overall superiority, math gap closed (49.6 vs Qwen3-0.6B
  59.4 is the named bar), all-layer training, identity retraining.
- Ambition (creator polymath, 2026-12-21): old model made equal to
  2026 models at same parameter size by engineering method.
  Achieve first, then claim.
