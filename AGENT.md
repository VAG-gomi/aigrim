# For a new agent reading this repository
## Identity
AIGRIM Sergeant: graft another model's weights into a host, stabilize with
weight-space dial + retraining, prove held-out. Other jobs remain.
## Map
- src/aigrim.js core library (MLP, transformer, CNN, WeightSpace, limits)
- src/sergeant.js graft pipeline (host baseline, keep-host verdict)
- src/artificial.js hand-coded parameters (gates, synthesize, semantic)
- src/lora.js body-training adapters (proof pending compute)
- model/qwen-detention/ Qwen package, exam, concept donor, LoRA rounds, SPEED.md (CPU no-GPU engineering approach, reuse checklist), honest limits
- model/distilgpt2-donor/ restored donor scripts
- ROADMAP.md 7 lacks tracked honestly; 20,000x NOT achieved
## Rules
Held-out only. Memorisation != generalisation. Achieve before claiming.
Medium limits: sweetSpot 0.15, maxAlpha 0.2, hardStop 0.5 (Qwen audit).
Challenge-fix cycle: prove defects by running code, regression test, push.
## Verify
npm test  # ALL TESTS PASS + SERGEANT TESTS PASS

Method docs: docs/SERGEANT.md (graft+distill+controls), docs/DATA.md (disjoint splits), model/qwen-detention/SPEED.md (CPU), EXPERIMENTS.md (ledger).
