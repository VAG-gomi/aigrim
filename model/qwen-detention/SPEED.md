# CPU speed approach (no GPU) — reusable engineering

Established 2026-12-21 at the creator polymath's direction so the method
is not forgotten. Machine: 4 shared CPU cores, 8GB RAM, NumPy only.
Goal: train/evaluate a 494M model on CPU in minutes, not days.

## The approach, step by step

1. **Freeze almost everything.** Train only a small adapter (LoRA
   rank 16 on last block MLP down_proj). Fewer trainable parameters =
   less gradient work, and the host model cannot be destroyed.
2. **Cache frozen activations once.** Because only down_proj changes,
   its input `s = silu(gate)*up` and residual `x2` never change during
   training. Forward the frozen model once per sentence, save
   `(x2, s, ids)` to `.npz`, reuse every epoch and every later round.
   Cost paid once: ~4s/sentence. Epochs after that touch only the
   adapter + final norm + head.
3. **Sampled softmax for training.** Full vocabulary head gradient
   measured ~4s/call. Train against 2048 fixed negative candidates +
   targets instead of 151,936 words. Evaluation stays exact
   full-vocabulary perplexity — speed trick never touches the verdict.
4. **Train on last positions only.** Loss on last 6 next-token
   positions per sentence, not every position.
5. **Batch positions into one matmul** (`speed_bench.py`): stack all
   sentences' training positions (360 rows) into single matrices.
   Measured 2026-12-21: loop epoch 3.74s -> batched 1.98s (**1.9x**),
   gradients finite-difference checked exact. Note: batched uses one
   shared candidate set, so its loss value is not comparable to the
   per-sentence loop loss; it is the same sampled-softmax objective
   family, verified by gradcheck, judged by held-out PPL.
6. **Early stopping on validation.** Validation paraphrases pick the
   best epoch (round 2: best 14, stopped 18). No wasted epochs, no
   overtraining damage.
7. **KV cache for inference.** Each token computed once:
   22.04s/token -> 2.32s/token (**9.5x**), greedy token ids identical
   to reference.
8. **General replay data.** Mix general sentences into training so
   domain gains do not tax general text (round 2 general 43.10 vs
   round 1 43.62, held-out much better).

## Measured dead end (honest)

- **Int8 in NumPy: memory win, no speed win.** Head candidate matrix
  7.3MB -> 1.8MB, max logit error 0.03, but dequantize+matmul
  733ms vs float32 814ms — noise-level. Real int8 speed needs a
  compiled kernel (Rust), not NumPy.

## Next speed layers (not yet built)

- Rust core for adapter training loop (GRIM method: reference first,
  identical results verified, benchmark measured).
- More adapter layers with cached inputs per layer.
- Free GPU (Colab/Kaggle) when scale demands: estimated 50-100x,
  labelled estimate, not measured here.

## Reuse checklist for any new model/domain

Freeze host -> pick one body tensor -> cache its inputs once ->
sampled softmax train -> batch positions -> validation early stop ->
exact held-out evaluation -> random-adapter control -> dial alpha.
Scripts: `lora_qwen.py`, `lora_early.py`, `lora_dial.py`,
`speed_bench.py` in this folder.
