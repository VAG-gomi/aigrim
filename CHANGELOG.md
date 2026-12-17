# Changelog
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
