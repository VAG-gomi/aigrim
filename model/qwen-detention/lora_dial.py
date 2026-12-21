"""Dial the trained LoRA delta (WeightSpace style) and random control.
Caches last-block inputs for held-out/general once, then exact full-vocab
PPL per alpha from cache."""
import math, os, time
import numpy as np
from qwen_kv import load_weights, encode, rms, LAYERS
from lora_qwen import HELDOUT, GENERAL, cache_last_block_inputs

t0 = time.time()
W, _ = load_weights()
z = np.load('qwen_lora_down23.npz')
A, B, scale = z['A'], z['B'], float(z['scale'])
delta = (B @ A) * scale
rng = np.random.default_rng(1)
Br = rng.normal(0, 1, B.shape).astype(np.float32)
Br *= np.linalg.norm(B) / np.linalg.norm(Br)
delta_r = (Br @ A) * scale
p = f'model.layers.{LAYERS-1}.mlp.down_proj.weight'
Wd, norm_w, emb = W[p], W['model.norm.weight'], W['model.embed_tokens.weight']

def get_cache(name, sentences):
    fn = f'lora_eval_cache_{name}.npz'
    if os.path.exists(fn):
        z = np.load(fn, allow_pickle=True)
        return [(z[f'x2_{i}'], z[f's_{i}'], list(z[f'ids_{i}'])) for i in range(len(sentences))]
    cache = []
    for text in sentences:
        ids = encode(text)
        x2, s = cache_last_block_inputs(W, ids)
        cache.append((x2, s, ids))
    np.savez(fn, **{f'x2_{i}': c[0] for i, c in enumerate(cache)},
             **{f's_{i}': c[1] for i, c in enumerate(cache)},
             **{f'ids_{i}': np.array(c[2]) for i, c in enumerate(cache)})
    return cache

def ppl_cached(cache, delta, alpha):
    total, count = 0.0, 0
    for x2, s, ids in cache:
        x3 = x2 + s @ Wd.T + alpha * (s @ delta.T)
        xn = rms(x3, norm_w)
        logits = xn[:-1] @ emb.T
        logits -= logits.max(-1, keepdims=True)
        e = np.exp(logits); probs = e / e.sum(-1, keepdims=True)
        targets = np.array(ids[1:])
        total += -np.log(probs[np.arange(len(targets)), targets] + 1e-12).sum()
        count += len(targets)
    return math.exp(total / count)

held = get_cache('heldout', HELDOUT)
gen = get_cache('general', GENERAL)
print(f'cached eval {time.time()-t0:.0f}s', flush=True)
for alpha in [0, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0]:
    print(f'alpha {alpha}: LoRA heldout {ppl_cached(held, delta, alpha):.2f} '
          f'general {ppl_cached(gen, delta, alpha):.2f} | '
          f'random heldout {ppl_cached(held, delta_r, alpha):.2f} '
          f'general {ppl_cached(gen, delta_r, alpha):.2f} {time.time()-t0:.0f}s', flush=True)
