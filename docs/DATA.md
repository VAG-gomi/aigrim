# Data recipe — disjoint splits, no memorisation illusions

Established from audits 2026-12-17/18/21. The detention dial 779x
claim died because train/test phrases overlapped. Rules since:

1. **Three disjoint sets**: training (learn), validation (choose
   epoch/alpha, early stopping), held-out test (opened once, final
   verdict). Disjoint templates AND paraphrases, not just strings.
2. **General replay**: mix general-domain sentences into training so
   domain gains do not tax general text; general set also held-out.
3. **Controls**: random adapter/donor/teacher with matched norm.
   Improvement must beat controls, not only base.
4. **Leak check**: if test contains hand-picked training words/rows,
   it is memorisation. Judge concept donors on paraphrases with none
   of the hand-picked words.
5. **Pass bar written before scoring**; never re-pick a cleaner exam
   after seeing scores. Burned test sets stay burned.
6. **Varied data**: many templates, varied vocabulary; narrow data
   overfits and loops (tiny-gpt2 "Boone", LoRA round 1 alpha 1.0).
7. Record every result incl. failures in EXPERIMENTS.md.
