# Qwen Detention — Sergeant model package

Base: Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0, 494,032,768 params).
Weights are NOT redistributed here (943MB); download from HuggingFace.
This package contains AIGRIM Sergeant tooling around it:
- KV-cache runner (22.04 -> 2.32 s/token, identical greedy ids)
- detention task vector + intel vector (sparse rows)
- hard exam 5/12 = 41.7%, published MMLU 46.8 / GSM8K 49.6
- artificial hand-guided donor tests (vocabulary donor rejected as leaky;
  concept donor audited below)
Honest limits: dial memorisation audit, embedding retrain no intelligence gain.

Concept donor: frozen/exact/stable minus changing/random/lost direction.
Corrected multi-paraphrase audit (2026-12-18; supersedes the earlier
single-paraphrase 893.9 -> 878.5 / general 10.1 -> 10.3 report):
10 clean detention paraphrases (100 tokens, zero hand-picked words) and
6 general sentences (55 tokens), token-weighted perplexity.

| set | alpha 0 | alpha 4 | change |
|---|---|---|---|
| detention PPL | 431.07 | 425.88 | 1.20% better, 9/10 improve |
| general PPL | 33.66 | 34.08 | 1.25% worse, 0/6 improve |

Controls: reverse direction flips both sets; a random direction gains
only 0.25% on detention. Verdict: directionally real, but a trade, not
a free gain — general text pays about the same percentage detention
gains. Magnitude is a nudge (~1%), not intelligence. Implementation
note: it steers final hidden states, mathematically equal to adding an
output-bias parameter b = alpha * (emb @ d) to the logits.
Vocabulary-boost donor was leaky and rejected (keep host verdict).

LoRA body-training proof (2026-12-21, `lora_qwen.py` + `lora_dial.py`,
CPU NumPy, no GPU): AIGRIM `loraInit(896, 4864, rank=16)` adapter on the
last block's MLP down_proj only, everything else frozen, gradients
finite-difference checked exact, 24 varied detention training sentences,
12 held-out paraphrases (disjoint templates), 12 general sentences,
exact full-vocabulary PPL. Training used sampled softmax (2048
candidates) for CPU feasibility; evaluation is exact.

| alpha | LoRA held-out | LoRA general | random-adapter held-out | random general |
|---|---|---|---|---|
| 0 | 1173.78 | 42.28 | 1173.78 | 42.28 |
| 0.05 | 1093.32 | 42.08 | 1178.19 | 42.51 |
| 0.1 | 1026.15 | 42.23 | 1183.41 | 42.78 |
| 0.2 | 925.38 | 43.62 | 1196.29 | 43.44 |
| 0.35 | 842.55 | 48.62 | 1221.97 | 44.78 |
| 0.5 | 827.85 | 57.78 | 1255.65 | 46.55 |
| 1.0 | 1274.99 | 148.40 | 1433.68 | 56.10 |

Verdict: body LoRA direction is real (beats random control at every
alpha, held-out improves up to alpha 0.5) but 30 epochs overtrained it —
full strength damages general text badly. Sweet spot alpha ~0.1-0.2:
held-out ~13-21% better, general ~flat to 3% worse. A trade dialed
small, not free intelligence; more layers/data/compute still needed.

LoRA round 2 — early stopping + more varied data (`lora_early.py`,
2026-12-21): 48 detention + 12 general-replay training sentences,
8 validation paraphrases select the epoch (best epoch 14, early stop
18), untouched held-out/general evaluated exact. Alpha 0.5: held-out
779.35 (base 1173.78, previous adapter best 925.38), general 43.10
(base 42.28, previous 43.62). Alpha 1.0: 873.36 / 63.41. Verdict:
early stopping + replay beats round 1 on both axes at alpha 0.5 —
held-out 34% better than base, general 2% worse. Still a trade,
smaller than before; all-layer training remains open.

CPU speed approach (no GPU): see `SPEED.md` in this folder — cache frozen activations, sampled softmax, batched positions (measured 1.9x), early stopping, KV cache; int8-in-NumPy measured as memory-only win.
