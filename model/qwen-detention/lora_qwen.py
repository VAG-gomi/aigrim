"""LoRA body-training proof on Qwen2.5-0.5B-Instruct.

Adapter: AIGRIM loraInit(896, 4864, rank=16) from src/lora.js (exported to
/tmp/lora_init.json), trained on the LAST transformer block's MLP
down_proj (body, not embedding/head). Everything else frozen.
Because only down_proj changes, its input s=silu(gate)*up and the residual
x2 are frozen and cached once per training sentence; training backprops
through final RMSNorm + tied head into A/B only. Gradient-checked by
finite differences before training.

Data: varied detention-concept training sentences; held-out paraphrases
with disjoint templates; general English sentences. Bar written first:
held-out PPL must improve by more than general PPL worsens, and beat a
random-adapter control (same init, B random instead of trained).
"""
import json, math, os, time
import numpy as np
from qwen_kv import load_weights, encode, rms, qkv, attend, linear, LAYERS, HIDDEN

TRAIN = [
    "the detention computer holds every state exact and never loses it",
    "a detained dit keeps its value until the program releases it",
    "linked dits mirror each other deterministically at every step",
    "fate is locked in this machine and no reroll can change it",
    "the same seed always replays the same trace in a detention system",
    "holding a state frozen means reading it never destroys it",
    "our deterministic machine clones its memory without collapse",
    "the golden elf guards the locked fate of the detention computer",
    "every step of the program is recorded in a hash chained trace",
    "a held dit refuses writes until it is released by the program",
    "correlation without collapse is the heart of the detention idea",
    "the machine rewinds to a snapshot and replays identically",
    "exact reading and exact cloning make the state permanent",
    "the detention architecture detains information instead of measuring it",
    "signed proofs let anyone verify the replay of a detained program",
    "the program counter moves deterministically through locked states",
    "two linked cells stay equal or opposite forever by construction",
    "nothing is random unless the seed says so in this computer",
    "the trace hash proves the whole run happened exactly as recorded",
    "frozen memory and mirrored cells give the machine its power",
    "a snapshot can be restored and the future unfolds the same way",
    "the elf princess Aure watches over the golden locked machine",
    "detention means the state is held safe rather than observed away",
    "each instruction transforms the detained state in a provable way",
]
HELDOUT = [
    "a bit remains unchanged while its partner reflects it exactly",
    "the stored value survives every inspection without being disturbed",
    "replaying the identical seed reproduces the identical outcome",
    "the frozen register rejects new values until freed again",
    "copies of the memory are perfect because nothing ever collapses",
    "the recorded chain lets a stranger check the entire execution",
    "paired cells keep their relationship through the whole computation",
    "the outcome was sealed beforehand and cannot be rolled again",
    "restoring an earlier snapshot leads down the same path again",
    "the machine keeps information detained instead of letting it vanish",
    "every transformation of the held state can be proven afterwards",
    "chance enters only through an explicit seed chosen by the author",
]
GENERAL = [
    "the cat sat on the mat and looked at the sun",
    "she walked to the market to buy bread and milk",
    "the river flows through the valley toward the sea",
    "he opened the book and began reading the first chapter",
    "children played in the park while their parents watched",
    "the train arrived at the station early in the morning",
    "cooking rice requires water heat and a little patience",
    "the old house stood at the end of a quiet street",
    "birds sing at dawn when the light returns to the sky",
    "she wrote a letter to her friend in another country",
    "the farmer planted seeds in the field before the rain",
    "music filled the room as the band started to play",
]

def cache_last_block_inputs(W, ids):
    """Forward frozen layers; return x2 (residual before last MLP) and
    s = silu(gate)*up (input to last down_proj)."""
    T = len(ids); x = W['model.embed_tokens.weight'][ids].copy()
    pos = np.arange(T)
    for L in range(LAYERS):
        p = f'model.layers.{L}.'
        h = rms(x, W[p + 'input_layernorm.weight'])
        q, k, v = qkv(W, p, h, pos)
        x = x + linear(W[p + 'self_attn.o_proj.weight'], attend(q, k, v))
        h2 = rms(x, W[p + 'post_attention_layernorm.weight'])
        if L == LAYERS - 1:
            gate = linear(W[p + 'mlp.gate_proj.weight'], h2)
            up = linear(W[p + 'mlp.up_proj.weight'], h2)
            s = (gate / (1 + np.exp(-gate))) * up
            return x, s
        gate = linear(W[p + 'mlp.gate_proj.weight'], h2)
        up = linear(W[p + 'mlp.up_proj.weight'], h2)
        x = x + linear(W[p + 'mlp.down_proj.weight'], (gate / (1 + np.exp(-gate))) * up)

def rms_backward(x, w, g_out):
    """x (T,H), w (H,), g_out (T,H) -> grad wrt x for rms(x,w)."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ms + 1e-6)
    xhat = x * inv
    g_xhat = g_out * w
    g_x = inv * (g_xhat - xhat * np.mean(g_xhat * xhat, axis=-1, keepdims=True))
    return g_x

class LoRA:
    def __init__(self, W):
        init = json.load(open(os.environ.get('LORA_INIT', '/tmp/lora_init.json')))
        # regenerate: node model/qwen-detention/make_lora_init.mjs
        self.A = np.array(init['A'], dtype=np.float32)   # rank x 4864
        self.B = np.array(init['B'], dtype=np.float32)   # 896 x rank, zero
        self.scale = init['alpha'] / init['rank']
        p = f'model.layers.{LAYERS-1}.'
        self.Wd = W[p + 'mlp.down_proj.weight']
        self.norm_w = W['model.norm.weight']
        self.emb = W['model.embed_tokens.weight']
    def delta(self):
        return (self.B @ self.A) * self.scale
    def loss_and_grads(self, x2, s, ids, max_pos=6):
        """CE on last max_pos next-token positions. Returns loss, gA, gB."""
        d0 = s @ self.Wd.T
        u = s @ self.A.T                       # T x rank
        x3 = x2 + d0 + (u @ self.B.T) * self.scale
        xn = rms(x3, self.norm_w)
        pos = list(range(max(0, len(ids) - 1 - max_pos), len(ids) - 1))
        # sampled softmax: fixed 2048 negatives + targets (full-vocab head
        # grad measured ~4s/call on shared CPU; eval still full PPL)
        if not hasattr(self, 'neg'):
            rng = np.random.default_rng(7)
            self.neg = rng.choice(self.emb.shape[0], 2048, replace=False)
        cand = np.unique(np.concatenate([self.neg, [ids[i+1] for i in pos]]))
        emb_c = self.emb[cand]
        logits = xn[pos] @ emb_c.T             # P x cand
        logits = logits - logits.max(-1, keepdims=True)
        e = np.exp(logits); probs = e / e.sum(-1, keepdims=True)
        tpos = np.array([int(np.where(cand == ids[i + 1])[0][0]) for i in pos])
        loss = -np.log(probs[np.arange(len(pos)), tpos] + 1e-12).mean()
        glogits = probs.copy()
        glogits[np.arange(len(pos)), tpos] -= 1.0
        glogits /= len(pos)
        gxn = glogits @ emb_c                  # P x H
        gx3 = np.zeros_like(x3)
        gx3[pos] = rms_backward(x3[pos], self.norm_w, gxn)
        gd = gx3                                # grad wrt MLP output
        gB = (gd.T @ u) * self.scale            # H x rank
        gu = (gd @ self.B) * self.scale         # T x rank
        gA = gu.T @ s                           # rank x 4864
        return float(loss), gA.astype(np.float32), gB.astype(np.float32)

def ppl(W, sentences):
    """Full-forward perplexity, all positions."""
    total, count = 0.0, 0
    for text in sentences:
        ids = encode(text)
        T = len(ids); x = W['model.embed_tokens.weight'][ids].copy()
        pos = np.arange(T)
        for L in range(LAYERS):
            p = f'model.layers.{L}.'
            h = rms(x, W[p + 'input_layernorm.weight'])
            q, k, v = qkv(W, p, h, pos)
            x = x + linear(W[p + 'self_attn.o_proj.weight'], attend(q, k, v))
            h2 = rms(x, W[p + 'post_attention_layernorm.weight'])
            gate = linear(W[p + 'mlp.gate_proj.weight'], h2)
            up = linear(W[p + 'mlp.up_proj.weight'], h2)
            x = x + linear(W[p + 'mlp.down_proj.weight'], (gate / (1 + np.exp(-gate))) * up)
        xn = rms(x, W['model.norm.weight'])
        logits = xn[:-1] @ W['model.embed_tokens.weight'].T
        logits -= logits.max(-1, keepdims=True)
        e = np.exp(logits); probs = e / e.sum(-1, keepdims=True)
        targets = np.array(ids[1:])
        total += -np.log(probs[np.arange(len(targets)), targets] + 1e-12).sum()
        count += len(targets)
    return math.exp(total / count)

def main():
    t0 = time.time()
    W, load_t = load_weights()
    print(f'loaded in {load_t:.1f}s', flush=True)
    lora = LoRA(W)
    print('adapter A', lora.A.shape, 'B', lora.B.shape, 'scale', lora.scale, flush=True)

    # cache training inputs
    import os
    if os.path.exists('lora_cache.npz'):
        z = np.load('lora_cache.npz', allow_pickle=True)
        cache = [(z[f'x2_{i}'], z[f's_{i}'], list(z[f'ids_{i}'])) for i in range(len(TRAIN))]
    else:
        cache = []
        for text in TRAIN:
            ids = encode(text)
            x2, s = cache_last_block_inputs(W, ids)
            cache.append((x2, s, ids))
        np.savez('lora_cache.npz', **{f'x2_{i}': c[0] for i, c in enumerate(cache)},
                 **{f's_{i}': c[1] for i, c in enumerate(cache)},
                 **{f'ids_{i}': np.array(c[2]) for i, c in enumerate(cache)})
    print(f'cached {len(cache)} train sentences {time.time()-t0:.0f}s', flush=True)

    # gradient check (finite differences, few entries; B nonzero first)
    rng = np.random.default_rng(0)
    lora.B[:] = rng.normal(0, 0.01, lora.B.shape).astype(np.float32)
    x2, s, ids = cache[0]
    loss, gA, gB = lora.loss_and_grads(x2, s, ids)
    for name, mat, grad, idx in [('A', lora.A, gA, (0, 10)), ('A', lora.A, gA, (3, 100)),
                                  ('B', lora.B, gB, (5, 0)), ('B', lora.B, gB, (100, 7))]:
        eps = 1e-3; orig = mat[idx]
        mat[idx] = orig + eps; lp, _, _ = lora.loss_and_grads(x2, s, ids)
        mat[idx] = orig - eps; lm, _, _ = lora.loss_and_grads(x2, s, ids)
        mat[idx] = orig
        fd = (lp - lm) / (2 * eps)
        print(f'gradcheck {name}{idx} analytic {grad[idx]:.6f} finite-diff {fd:.6f}', flush=True)
    lora.B[:] = 0  # back to AIGRIM zero-init

    print('base heldout PPL', round(ppl(W, HELDOUT), 2), 'general', round(ppl(W, GENERAL), 2),
          f'{time.time()-t0:.0f}s', flush=True)

    # Adam training, full-batch over cached sentences
    mA = np.zeros_like(lora.A); vA = np.zeros_like(lora.A)
    mB = np.zeros_like(lora.B); vB = np.zeros_like(lora.B)
    lr, epochs = 2e-3, 30
    for epoch in range(1, epochs + 1):
        gA = np.zeros_like(lora.A); gB = np.zeros_like(lora.B); tot = 0.0
        for x2, s, ids in cache:
            loss, a, b = lora.loss_and_grads(x2, s, ids)
            gA += a / len(cache); gB += b / len(cache); tot += loss / len(cache)
        for mat, g, m, v in [(lora.A, gA, mA, vA), (lora.B, gB, mB, vB)]:
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g * g
            mh = m / (1 - 0.9 ** epoch); vh = v / (1 - 0.999 ** epoch)
            mat[:] -= lr * mh / (np.sqrt(vh) + 1e-8)
        if epoch % 5 == 0 or epoch == 1:
            print(f'epoch {epoch} train loss {tot:.4f} |B| {np.linalg.norm(lora.B):.3f} '
                  f'{time.time()-t0:.0f}s', flush=True)

    # merge into down_proj, evaluate, unmerge
    p = f'model.layers.{LAYERS-1}.mlp.down_proj.weight'
    delta = lora.delta()
    print('delta norm', float(np.linalg.norm(delta)), 'host norm', float(np.linalg.norm(W[p])), flush=True)
    W[p] = W[p] + delta
    print('LoRA heldout PPL', round(ppl(W, HELDOUT), 2), 'general', round(ppl(W, GENERAL), 2),
          'train', round(ppl(W, TRAIN), 2), f'{time.time()-t0:.0f}s', flush=True)
    W[p] = W[p] - delta

    # random-adapter control: same A, B random with matched norm
    rng = np.random.default_rng(1)
    Br = rng.normal(0, 1, lora.B.shape).astype(np.float32)
    Br *= np.linalg.norm(lora.B) / np.linalg.norm(Br)
    delta_r = (Br @ lora.A) * lora.scale
    W[p] = W[p] + delta_r
    print('random-adapter heldout PPL', round(ppl(W, HELDOUT), 2),
          'general', round(ppl(W, GENERAL), 2), f'{time.time()-t0:.0f}s', flush=True)
    W[p] = W[p] - delta_r
    np.savez('qwen_lora_down23.npz', A=lora.A, B=lora.B, scale=lora.scale)
    print('saved qwen_lora_down23.npz', flush=True)

if __name__ == '__main__':
    main()
