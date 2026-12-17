# Changelog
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
