# AIGRIM lacks — tracked honestly
1. Body training (LoRA attention/MLP) — Qwen proof done 2026-12-21 CPU: last-block down_proj rank16, held-out 1173.78->925.38 at alpha 0.2 (general 42.28->43.62), beats random control; full strength overtrained/damaging. Round 2 early stopping+replay: alpha 0.5 held-out 779.35/general 43.10, beats round 1 both axes. All-layer still open
2. Real donor variety — cross-architecture proof done 2026-12-21 (examples/cross-arch-graft.mjs): direct weight graft alone NOT proven (controls match), graft + distillation stabilization proven (circles 0.935->0.999, spiral 0.555->0.807, beats random-teacher). Real LM donor variety (different tokenizer/architecture families) still open
3. Tensor generality — N-d align in src/sergeant.js roadmap; vocab/tokenizer mismatch unsolved
4. Compute — GPU/WebGPU path unmeasured on real GPU
5. Distribution — npm unpublished (needs creator account), WASM binary not in repo; TS types fixed 2026-12-21
6. 20,000x — best measured ~4,976x tiny model; NOT achieved, do not claim
7. Data scale — varied reasoning datasets needed for held-out gains
