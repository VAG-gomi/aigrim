"""Qwen2.5-0.5B-Instruct in numpy: full-forward reference + KV-cache fast path.

Grimelia style: the reference recomputes the whole sequence for every token.
The KV path prefills once, then decodes one token at a time reusing cached
keys/values. Both use identical math (incl. correct half-split RoPE, as in
HF Qwen2: rotate_half pairs dimension i with i+hd/2), so greedy token ids
must match exactly. Only the last position's logits are computed through
the 151936x896 tied head (the old try_qwen.py computed logits for every
position, which was most of its 23 s/token).
"""
import json, struct, math, re, time, os
import numpy as np

HERE = os.environ.get('QWEN_DIR') or os.path.dirname(os.path.abspath(__file__))
# Set QWEN_DIR to the folder holding model.safetensors/vocab.json/merges.txt
# (download Qwen/Qwen2.5-0.5B-Instruct from HuggingFace, Apache-2.0).
LAYERS, HEADS, KV_HEADS, HD, HIDDEN = 24, 14, 2, 64, 896
GROUP = HEADS // KV_HEADS

def load_weights():
    t0 = time.time()
    raw = open(os.path.join(HERE, 'model.safetensors'), 'rb').read()
    hlen = struct.unpack('<Q', raw[:8])[0]
    header = json.loads(raw[8:8 + hlen]); base = 8 + hlen
    W = {}
    for name, info in header.items():
        if name == '__metadata__':
            continue
        s, e = info['data_offsets']; buf = raw[base + s:base + e]
        if info['dtype'] == 'BF16':
            a = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
            W[name] = a.view(np.float32).reshape(info['shape']).copy()
        else:
            W[name] = np.frombuffer(buf, dtype=np.float32).reshape(info['shape']).copy()
    del raw
    return W, time.time() - t0

# --- tokenizer (same BPE as try_qwen.py) ---
vocab = json.load(open(os.path.join(HERE, 'vocab.json')))
merges = [tuple(l.split()) for l in open(os.path.join(HERE, 'merges.txt')).read().splitlines()[1:] if l.strip()]
ranks = {m: i for i, m in enumerate(merges)}
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs = bs[:]; _n = 0
for _b in range(256):
    if _b not in bs:
        bs.append(_b); cs.append(256 + _n); _n += 1
byte_enc = dict(zip(bs, [chr(c) for c in cs])); byte_dec = {v: k for k, v in byte_enc.items()}
pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""", re.UNICODE)

def bpe(token):
    word = list(token)
    if len(word) == 1:
        return word
    while True:
        pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
        r, p = min((ranks.get(pr, 10 ** 9), pr) for pr in pairs)
        if r == 10 ** 9:
            break
        new = []; i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == p:
                new.append(word[i] + word[i + 1]); i += 2
            else:
                new.append(word[i]); i += 1
        word = new
        if len(word) == 1:
            break
    return word

special = {'<|im_start|>': 151644, '<|im_end|>': 151645, '<|endoftext|>': 151643}
def encode(text):
    ids = []
    for part in re.split(r'(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>)', text):
        if part in special:
            ids.append(special[part]); continue
        for tok in pat.findall(part):
            enc = ''.join(byte_enc[b] for b in tok.encode('utf-8'))
            for piece in bpe(enc):
                ids.append(vocab[piece])
    return ids

inv = {v: k for k, v in vocab.items()}
def decode(ids):
    s = ''.join(inv.get(i, '') for i in ids)
    return bytes(byte_dec.get(c, ord(c)) for c in s).decode('utf-8', errors='replace')

# --- model math ---
def rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w

FREQS = 1.0 / (1000000.0 ** (np.arange(0, HD, 2) / HD))  # 32 values

def rope(v, positions):
    """v: (T, heads, HD). Half-split RoPE exactly as HF Qwen2."""
    ang = np.outer(positions, FREQS)              # T,32
    cos = np.concatenate([np.cos(ang)] * 2, axis=-1)[:, None, :]  # T,1,64
    sin = np.concatenate([np.sin(ang)] * 2, axis=-1)[:, None, :]
    half = HD // 2
    rot = np.concatenate([-v[..., half:], v[..., :half]], axis=-1)
    return v * cos + rot * sin

def linear(mat, x):
    # x (T,in) @ mat.T, mat (out,in). For T==1 use mat @ x[0]: the
    # transposed-gemv form (x @ mat.T) measured ~10x slower on this BLAS
    # (strided column access), identical math.
    if x.shape[0] == 1:
        return (mat @ x[0])[None, :]
    return x @ mat.T

def mlp(W, p, h):
    gate = linear(W[p + 'mlp.gate_proj.weight'], h)
    up = linear(W[p + 'mlp.up_proj.weight'], h)
    return linear(W[p + 'mlp.down_proj.weight'], (gate / (1 + np.exp(-gate))) * up)

def qkv(W, p, h, positions):
    T = h.shape[0]
    q = (linear(W[p + 'self_attn.q_proj.weight'], h) + W[p + 'self_attn.q_proj.bias']).reshape(T, HEADS, HD)
    k = (linear(W[p + 'self_attn.k_proj.weight'], h) + W[p + 'self_attn.k_proj.bias']).reshape(T, KV_HEADS, HD)
    v = (linear(W[p + 'self_attn.v_proj.weight'], h) + W[p + 'self_attn.v_proj.bias']).reshape(T, KV_HEADS, HD)
    return rope(q, positions), rope(k, positions), v

def attend(q, k, v, causal=True):
    """q (T,14,64), k/v (S,2,64) -> (T,896). Grouped-query attention."""
    T, S = q.shape[0], k.shape[0]
    qg = q.reshape(T, KV_HEADS, GROUP, HD)
    att = np.einsum('tghd,sgd->tghs', qg, k) / math.sqrt(HD)
    if causal and T > 1 and T == S:
        mask = np.triu(np.ones((T, S), bool), 1)
        att = att + np.where(mask, -1e9, 0.0)[:, None, None, :]
    att = np.exp(att - att.max(-1, keepdims=True)); att /= att.sum(-1, keepdims=True)
    o = np.einsum('tghs,sgd->tghd', att, v)
    return o.reshape(T, HIDDEN)

def head(W, x_last):
    return W['model.embed_tokens.weight'] @ rms(x_last, W['model.norm.weight'])

def forward_full(W, ids):
    """Reference: whole sequence, returns last-position logits only."""
    T = len(ids); x = W['model.embed_tokens.weight'][ids].copy()
    pos = np.arange(T)
    for L in range(LAYERS):
        p = f'model.layers.{L}.'
        h = rms(x, W[p + 'input_layernorm.weight'])
        q, k, v = qkv(W, p, h, pos)
        x = x + linear(W[p + 'self_attn.o_proj.weight'], attend(q, k, v))
        x = x + mlp(W, p, rms(x, W[p + 'post_attention_layernorm.weight']))
    return head(W, x[-1])

class KVModel:
    """Prefill once, then one token per step reusing cached K/V per layer."""
    def __init__(self, W):
        self.W = W; self.kcache = [None] * LAYERS; self.vcache = [None] * LAYERS; self.pos = 0

    def _run(self, ids):
        W = self.W; T = len(ids)
        x = W['model.embed_tokens.weight'][ids].copy()
        pos = np.arange(self.pos, self.pos + T)
        for L in range(LAYERS):
            p = f'model.layers.{L}.'
            h = rms(x, W[p + 'input_layernorm.weight'])
            q, k, v = qkv(W, p, h, pos)
            if self.kcache[L] is None:
                self.kcache[L], self.vcache[L] = k, v
            else:
                self.kcache[L] = np.concatenate([self.kcache[L], k], axis=0)
                self.vcache[L] = np.concatenate([self.vcache[L], v], axis=0)
            x = x + linear(W[p + 'self_attn.o_proj.weight'], attend(q, self.kcache[L], self.vcache[L], causal=(T > 1)))
            x = x + mlp(W, p, rms(x, W[p + 'post_attention_layernorm.weight']))
        self.pos += T
        return head(W, x[-1])

    def prefill(self, ids):
        return self._run(ids)

    def step(self, token):
        return self._run([token])

def greedy_full(W, ids, n):
    ids = list(ids); out = []; times = []
    for _ in range(n):
        t0 = time.time(); logits = forward_full(W, ids); times.append(time.time() - t0)
        nxt = int(np.argmax(logits))
        if nxt == 151645:
            break
        out.append(nxt); ids.append(nxt)
    return out, times

def greedy_kv(W, ids, n):
    m = KVModel(W); out = []
    t0 = time.time(); logits = m.prefill(ids); prefill_t = time.time() - t0
    times = []
    for i in range(n):
        nxt = int(np.argmax(logits))
        if nxt == 151645:
            break
        out.append(nxt)
        if i == n - 1:
            break
        t0 = time.time(); logits = m.step(nxt); times.append(time.time() - t0)
    return out, prefill_t, times

if __name__ == '__main__':
    W, load_t = load_weights()
    print(f'loaded {sum(v.size for v in W.values()):,} params in {load_t:.1f}s', flush=True)
    prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\nHey there, who are you?<|im_end|>\n<|im_start|>assistant\n")
    ids = encode(prompt)
    print('prompt tokens', len(ids), flush=True)

    N = 12
    ref, ref_times = greedy_full(W, ids, N)
    print('REF ids', ref)
    print('REF text', repr(decode(ref)))
    print('REF s/token', [round(t, 2) for t in ref_times], 'mean', round(float(np.mean(ref_times)), 2), flush=True)

    kv, prefill_t, kv_times = greedy_kv(W, ids, N)
    print('KV  ids', kv)
    print('KV  text', repr(decode(kv)))
    print(f'KV  prefill {prefill_t:.2f}s, decode s/token', [round(t, 2) for t in kv_times],
          'mean', round(float(np.mean(kv_times)), 2) if kv_times else None, flush=True)
    print('IDENTICAL' if ref == kv else 'MISMATCH!', flush=True)

    # Longer KV-only generation: let it actually answer.
    out, prefill_t, times = greedy_kv(W, ids, 60)
    print('LONG KV text', repr(decode(out)))
    print(f'LONG KV {len(out)} tokens, prefill {prefill_t:.2f}s, '
          f'decode mean {float(np.mean(times)):.2f}s/token' if times else '', flush=True)
