# Qwen Detention — Sergeant model package

Base: Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0, 494,032,768 params).
Weights are NOT redistributed here (943MB); download from HuggingFace.
This package contains AIGRIM Sergeant tooling around it:
- KV-cache runner (22.04 -> 2.32 s/token, identical greedy ids)
- detention task vector + intel vector (sparse rows)
- hard exam 5/12 = 41.7%, published MMLU 46.8 / GSM8K 49.6
- artificial hand-guided donor test (held-out, general untouched)
Honest limits: dial memorisation audit, embedding retrain no intelligence gain.

Concept donor: frozen/exact/stable minus changing/random/lost direction.
Clean paraphrase (zero hand-picked words) PPL 893.9 -> 878.5 at alpha 4;
general 10.1 -> 10.3. Small real nudge, not intelligence.
Vocabulary-boost donor was leaky and rejected (keep host verdict).
