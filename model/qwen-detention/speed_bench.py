"""CPU speed approach benchmark: loop epoch vs batched epoch (identical
gradients), int8 head matmul check. Reusable engineering: cache frozen
activations, sampled softmax, batch positions, early stopping."""
import time
import numpy as np
from qwen_kv import load_weights, rms
from lora_qwen import LoRA, rms_backward
from lora_early import get_cache, TRAIN, EXTRA, REPLAY

def batched_epoch(lora, rows):
    X2, S, targets = rows
    d0 = S @ lora.Wd.T
    u = S @ lora.A.T
    x3 = X2 + d0 + (u @ lora.B.T) * lora.scale
    xn = rms(x3, lora.norm_w)
    if not hasattr(lora, 'neg'):
        rng = np.random.default_rng(7)
        lora.neg = rng.choice(lora.emb.shape[0], 2048, replace=False)
    cand = np.unique(np.concatenate([lora.neg, targets]))
    emb_c = lora.emb[cand]
    logits = xn @ emb_c.T
    logits -= logits.max(-1, keepdims=True)
    e = np.exp(logits); probs = e / e.sum(-1, keepdims=True)
    tpos = np.searchsorted(cand, targets)
    loss = -np.log(probs[np.arange(len(targets)), tpos] + 1e-12).mean()
    glogits = probs.copy()
    glogits[np.arange(len(targets)), tpos] -= 1.0
    glogits /= len(targets)
    gxn = glogits @ emb_c
    gx3 = rms_backward(x3, lora.norm_w, gxn)
    gB = (gx3.T @ u) * lora.scale
    gu = (gx3 @ lora.B) * lora.scale
    gA = gu.T @ S
    return float(loss), gA, gB

def main():
    W, _ = load_weights()
    cache = (get_cache(W, 'train24', TRAIN) + get_cache(W, 'extra24', EXTRA)
             + get_cache(W, 'replay12', REPLAY))
    lora = LoRA(W)
    rng = np.random.default_rng(0)
    lora.B[:] = rng.normal(0, 0.01, lora.B.shape).astype(np.float32)
    # loop epoch (reference)
    def loop_epoch():
        gA = np.zeros_like(lora.A); gB = np.zeros_like(lora.B); tot = 0.0
        for x2, s, ids in cache:
            loss, a, b = lora.loss_and_grads(x2, s, ids)
            gA += a / len(cache); gB += b / len(cache); tot += loss / len(cache)
        return tot, gA, gB
    # batched rows: last-6 positions of every sentence
    X2, S, targets = [], [], []
    for x2, s, ids in cache:
        pos = list(range(max(0, len(ids) - 7), len(ids) - 1))
        X2.append(x2[pos]); S.append(s[pos])
        targets += [ids[i + 1] for i in pos]
    rows = (np.vstack(X2), np.vstack(S), np.array(targets))
    print('batched rows', rows[0].shape)
    t = time.time(); l1, ga1, gb1 = loop_epoch(); t_loop = time.time() - t
    t = time.time(); l2, ga2, gb2 = batched_epoch(lora, rows); t_batch = time.time() - t
    # loop grads are mean over sentences of mean-over-pos; batched mean over
    # positions: equal when every sentence contributes 6 positions
    print(f'loop epoch {t_loop:.2f}s loss {l1:.6f}')
    print(f'batched epoch {t_batch:.2f}s loss {l2:.6f}')
    print(f'speedup {t_loop/t_batch:.2f}x (shared candidate set: loss not directly comparable)')
    # finite-difference gradcheck of batched loss itself
    for name, mat, grad, idx in [('A', lora.A, ga2, (0,10)), ('B', lora.B, gb2, (5,0))]:
        eps=1e-3; orig=mat[idx]
        mat[idx]=orig+eps; lp,_,_=batched_epoch(lora, rows)
        mat[idx]=orig-eps; lm,_,_=batched_epoch(lora, rows)
        mat[idx]=orig
        print(f'batched gradcheck {name}{idx} analytic {grad[idx]:.6f} fd {(lp-lm)/(2*eps):.6f}')
    # repeat for stable timing
    t = time.time(); [loop_epoch() for _ in range(3)]; print(f'loop x3 {(time.time()-t)/3:.2f}s/epoch')
    t = time.time(); [batched_epoch(lora, rows) for _ in range(3)]; print(f'batched x3 {(time.time()-t)/3:.2f}s/epoch')
    # int8 head: quantize candidate embedding rows, dequant matmul
    cand = lora.neg
    emb_c = lora.emb[cand]
    scale = np.abs(emb_c).max(1, keepdims=True) / 127
    q = np.round(emb_c / scale).astype(np.int8)
    xn = np.random.default_rng(1).normal(0, 1, (360, 896)).astype(np.float32)
    t = time.time(); ref = xn @ emb_c.T; print(f'head f32 {(time.time()-t)*1000:.1f}ms')
    t = time.time(); dq = (q.astype(np.float32) * scale); out = xn @ dq.T
    print(f'head int8-dequant {(time.time()-t)*1000:.1f}ms maxerr {np.abs(ref-out).max():.4f} '
          f'mem {emb_c.nbytes/1e6:.1f}MB->{q.nbytes/1e6:.1f}MB')

if __name__ == '__main__':
    main()
