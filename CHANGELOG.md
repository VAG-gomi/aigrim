# Changelog
## 0.6.2 — 2026-12-21 (reproducibility pack)
- Cross-architecture graft proof: direct graft NOT proven vs controls,
  graft+distillation proven (examples/cross-arch-graft.mjs)
- LoRA body training on Qwen, CPU only: round 1 alpha 0.2 held-out
  925.38/general 43.62; round 2 early stopping alpha 0.5 779.35/43.10
- SPEED.md: reusable no-GPU engineering approach, batched epoch 1.9x
- Reproducibility: make_lora_init.mjs, QWEN_DIR/LORA_INIT env paths,
  requirements.txt, MODEL_CARD.md (AUREGRIM-0.5B), EXPERIMENTS.md
- TypeScript types + docs/API.md completed; CI missing-test fix
- Corrected concept-donor numbers (1.20% gain, 1.25% cost)
## 0.6.1 — 2026-12-18 (Sergeant defect hunt)
- Sergeant now evaluates the host at alpha=0 first; if every graft loses on
  held-out, verdict is "keep host" instead of forcing a graft
- Retraining accumulates across dial steps (was discarded each step)
- 1D tensors (biases/norms) graft; padded cells stay exactly at host values;
  norm-matching scales only the donor overlap region
- One Sergeant implementation (src/sergeant.js, re-exported by src/aigrim.js);
  duplicate copy removed. Regression tests: test/sergeant.test.mjs
## 0.6.0 — 2026-12-18
- AIGRIM customized as the Sergeant: graft plan -> gradual dial -> retrain ->
  held-out verdict (src/sergeant.js, examples/sergeant.mjs)
## 0.5.0 — 2026-12-18
- Sergeant weight transplant: graftPlan/transplant/stabilize
## 0.4.0 — 2026-12-17
- WeightSpace safety limits by model size (limits/safeApply)
- Medium-model task-vector dial measured on DistilGPT-2 (181x both-better at alpha 0.5, sweet spot 0.35)
## 0.3.0
- WeightSpace weight editing without retraining (interpolate/taskVector/applyVector/merge/prune/quantize)
- Documented 2000x-20000x retrain method with measured results — 2026-12-17
- Adam transformer training (trainAdam)
- Full AIGRIM retrain of downloaded sshleifer/tiny-gpt2: test perplexity 50274 -> 20.8 (2414x better, 30 epochs)
- examples/gpt2-aigrim-retrain.mjs, examples/slm-retrain.mjs
## 0.2.0 — 2026-12-17
- Transformer attention + TinyTransformer training (head/embeddings and full-parameter)
- CNN layer: conv2d, maxPool, shape dataset (100% shapes)
- Python bindings (python/aigrim.py, xor/moons 100%)
## 0.1.0 — 2026-12-17
- MLP, DeepMLP, SoftmaxMLP, Regressor, BigramLM
- Datasets: xor, moons, circles, spiral, blobs (seeded, replayable)
- Adam optimizer + epochs-to-accuracy measurement
- WASM training core (Rust): ~2.2-2.9x vs JS, identical accuracy
- Parallel experiment sweep (workers, deterministic merge)
- WebGPU matmul with CPU fallback
