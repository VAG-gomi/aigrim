# Experiments ledger (measured, held-out where claimed)

| Date | Experiment | Result | Verdict |
|---|---|---|---|
| 2026-12-17 | tiny-gpt2 retrain | PPL 50274->10.1 best | ~4976x, loops; 20000x NOT achieved |
| 2026-12-17 | DistilGPT-2 task vector | alpha .5 detention 93.2/general 60.4 | sweet spot ~0.35 generation |
| 2026-12-17 | Qwen KV cache | 22.04->2.32 s/token | 9.5x, identical tokens |
| 2026-12-17/18 | Qwen detention dial audit | held-out worse | memorisation, claim corrected |
| 2026-12-18 | Concept donor audit | +1.20% detention, -1.25% general | real trade, not free |
| 2026-12-18 | Sergeant defect hunt | forced grafts etc. | fixed v0.6.1 |
| 2026-12-21 | Cross-arch graft | direct NOT proven; +distill proven | knowledge crosses via stabilization |
| 2026-12-21 | LoRA round 1 | alpha .2: 925.38/43.62 | body learning real, trade |
| 2026-12-21 | LoRA round 2 early-stop | alpha .5: 779.35/43.10 | beats round 1 both axes |
| 2026-12-21 | Batched epoch | 3.74->1.98 s/epoch | 1.9x, gradcheck exact |
| 2026-12-21 | Int8 head NumPy | mem 7.3->1.8MB, no speed | dead end without kernel |
