# Sergeant method — graft, stabilize, prove held-out

Established 2026-12-18/21. Reusable engineering, like SPEED.md.

## Pipeline
1. **Graft plan** (`graftPlan`): match donor tensors to host tensors;
   actions direct / align (crop-pad, donor missing cells stay host) /
   keep / ignore. Transposed 2D donor warns.
2. **Transplant with dial**: alpha in [0,1], gradual steps
   [0, .1, .25, .5, .75, 1]. Host alpha=0 ALWAYS evaluated — a graft
   that loses to host is rejected ("keep host" verdict). Defect hunt
   2026-12-18 proved forced grafts were the original bug; fixed v0.6.1.
3. **Stabilize**: retrain between dial steps, retraining accumulates.
   Distillation (teacher soft targets on unlabeled inputs) is the
   proven stabilizer cross-architecture.
4. **Held-out verdict**: alpha/epoch chosen on validation, test opened
   once. Controls required: random donor, shuffled donor entries,
   random teacher. Beat host AND controls or it is not proven.

## Measured lessons
- Cross-architecture (DeepMLP32 -> MLP16, 5 seeds): direct weight
  graft alone NOT proven (controls match/beat it); graft+distillation
  proven (circles .935->.999, spiral .555->.807 vs random-teacher
  .961/.565). Knowledge crosses through stabilization, not raw weights.
- Artificial donors encode concept, not vocabulary: vocabulary boost
  was leaky and rejected; concept donor +1.20% at -1.25% general.
- WeightSpace safety: medium models sweetSpot 0.15/maxAlpha 0.2/
  hardStop 0.5, model-dependent, measure per model.
- Limits: align is 1D/2D; vocab/tokenizer/semantic permutation and
  real LM donor variety remain open (ROADMAP).
