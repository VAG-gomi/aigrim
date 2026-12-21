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
