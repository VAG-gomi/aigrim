# AIGRIM lacks — tracked honestly
1. Body training (LoRA attention/MLP) — src/lora.js added, Qwen proof pending compute
2. Real donor variety — cross-architecture proof done 2026-12-21 (examples/cross-arch-graft.mjs): direct weight graft alone NOT proven (controls match), graft + distillation stabilization proven (circles 0.935->0.999, spiral 0.555->0.807, beats random-teacher). Real LM donor variety (different tokenizer/architecture families) still open
3. Tensor generality — N-d align in src/sergeant.js roadmap; vocab/tokenizer mismatch unsolved
4. Compute — GPU/WebGPU path unmeasured on real GPU
5. Distribution — npm unpublished (needs creator account), WASM binary not in repo; TS types fixed 2026-12-21
6. 20,000x — best measured ~4,976x tiny model; NOT achieved, do not claim
7. Data scale — varied reasoning datasets needed for held-out gains
