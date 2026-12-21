"""LoRA round 2: early stopping + more varied data + general replay.

Train: original 24 detention + 24 new varied detention + 12 general
replay (disjoint from general eval). Validation: 8 new paraphrases,
sampled-softmax loss each epoch, snapshot best, patience 4.
Final: exact full-vocab PPL on untouched HELDOUT + GENERAL at alpha
1.0 and 0.5 from cached last-block inputs. Bar: beat previous adapter
alpha 0.2 (held-out 925.38, general 43.62) on held-out without worse
general, at full alpha 1.0 if early stopping works.
"""
import math, os, time
import numpy as np
from qwen_kv import load_weights, encode, rms, LAYERS
from lora_qwen import TRAIN, HELDOUT, GENERAL, LoRA, cache_last_block_inputs

EXTRA = [
    "when the guard holds a cell, its twin answers with the same value",
    "the archive of steps can be checked by anyone with the hash",
    "she locked the golden gate and the machine remembered everything",
    "a copied register is identical because reading changes nothing",
    "the engineer froze the memory before testing the new program",
    "paired switches rise and fall together by the linking rule",
    "the seed written in the file decides every random choice later",
    "restoring the saved moment brought back the exact same machine",
    "the proof signature covers the whole history of the run",
    "held information waits patiently until the program asks again",
    "the opposite partner flips whenever the first cell flips",
    "deterministic steps leave a trail that cannot be faked quietly",
    "the vault keeps each value detained under the golden seal",
    "no observation destroys the state inside a detention machine",
    "the snapshot and the original agree on every single dit",
    "fate was sealed by the seed before the first instruction ran",
    "the linked pair never disagrees during the entire computation",
    "writing to a frozen cell is refused until release arrives",
    "the trace can be replayed by a stranger and match perfectly",
    "memory that is detained cannot drift or decay over time",
    "the elf counted the locked cells and found none missing",
    "each release frees exactly the cell that was held before",
    "the program proves its path with hashes chained step by step",
    "identical inputs and seed guarantee identical outputs always",
]
REPLAY = [
    "the dog ran across the field chasing a red ball",
    "we cooked soup with onions carrots and fresh herbs",
    "the library opens at nine and closes late in the evening",
    "rain fell softly on the roof during the night",
    "he fixed the bicycle with a wrench and some oil",
    "the teacher explained the lesson using simple examples",
    "fresh oranges and apples filled the basket on the table",
    "the boat sailed slowly across the calm blue lake",
    "she practiced piano every morning before school",
    "the garden needs sunlight water and good soil",
    "workers built the bridge over the wide river",
    "the story ended with the hero returning home safely",
]
VAL = [
    "the twin register echoes its partner through every change",
    "a sealed record lets anyone verify what the machine did",
    "frozen values wait untouched until the guard releases them",
    "the same beginning always leads to the same ending here",
    "copied memory matches the source in every detail",
    "chance is governed only by the seed the author chose",
    "the held state survives inspection again and again",
    "linked cells maintain their bond for the whole run",
]

def get_cache(W, name, sentences):
    fn = f'lora_cache_{name}.npz'
    if os.path.exists(fn):
        z = np.load(fn, allow_pickle=True)
        if len([k for k in z.files if k.startswith('x2_')]) == len(sentences):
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

def ppl_cached(W, cache, delta, alpha):
    p = f'model.layers.{LAYERS-1}.mlp.down_proj.weight'
    Wd, norm_w, emb = W[p], W['model.norm.weight'], W['model.embed_tokens.weight']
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

def main():
    t0 = time.time()
    W, _ = load_weights()
    train_cache = (get_cache(W, 'train24', TRAIN) + get_cache(W, 'extra24', EXTRA)
                   + get_cache(W, 'replay12', REPLAY))
    val_cache = get_cache(W, 'val8', VAL)
    print(f'cached train {len(train_cache)} val {len(val_cache)} {time.time()-t0:.0f}s', flush=True)
    lora = LoRA(W)  # AIGRIM init, B zero
    def val_loss():
        return float(np.mean([lora.loss_and_grads(x2, s, ids)[0] for x2, s, ids in val_cache]))
    print(f'val sampled loss epoch0 {val_loss():.4f}', flush=True)
    mA = np.zeros_like(lora.A); vA = np.zeros_like(lora.A)
    mB = np.zeros_like(lora.B); vB = np.zeros_like(lora.B)
    lr, best_val, best_epoch, best_AB, patience = 1e-3, 1e9, -1, None, 0
    for epoch in range(1, 31):
        gA = np.zeros_like(lora.A); gB = np.zeros_like(lora.B); tot = 0.0
        for x2, s, ids in train_cache:
            loss, a, b = lora.loss_and_grads(x2, s, ids)
            gA += a / len(train_cache); gB += b / len(train_cache); tot += loss / len(train_cache)
        for mat, g, m, v in [(lora.A, gA, mA, vA), (lora.B, gB, mB, vB)]:
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            mh = m / (1 - 0.9 ** epoch); vh = v / (1 - 0.999 ** epoch)
            mat[:] -= lr * mh / (np.sqrt(vh) + 1e-8)
        vl = val_loss()
        print(f'epoch {epoch} train {tot:.4f} val {vl:.4f} |B| {np.linalg.norm(lora.B):.3f} '
              f'{time.time()-t0:.0f}s', flush=True)
        if vl < best_val - 1e-4:
            best_val, best_epoch, patience = vl, epoch, 0
            best_AB = (lora.A.copy(), lora.B.copy())
        else:
            patience += 1
            if patience >= 4:
                print(f'early stop epoch {epoch}, best {best_epoch} val {best_val:.4f}', flush=True)
                break
    lora.A, lora.B = best_AB
    np.savez('qwen_lora_early.npz', A=lora.A, B=lora.B, scale=lora.scale, best_epoch=best_epoch)
    delta = lora.delta()
    held = get_cache(W, 'eval_heldout', HELDOUT)
    gen = get_cache(W, 'eval_general', GENERAL)
    for alpha in [0.5, 1.0]:
        print(f'FINAL alpha {alpha}: heldout {ppl_cached(W, held, delta, alpha):.2f} '
              f'general {ppl_cached(W, gen, delta, alpha):.2f} {time.time()-t0:.0f}s', flush=True)
    print('previous adapter alpha0.2: heldout 925.38 general 43.62; base 1173.78 / 42.28', flush=True)

if __name__ == '__main__':
    main()
