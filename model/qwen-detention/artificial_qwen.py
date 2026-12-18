import numpy as np, math
from qwen_kv import load_weights, encode, rms, qkv, attend, linear, mlp, LAYERS
W,_=load_weights()
def hidden(ids,emb):
    T=len(ids); x=emb[ids].copy(); pos=np.arange(T)
    for L in range(LAYERS):
        p=f'model.layers.{L}.'
        h=rms(x,W[p+'input_layernorm.weight']); q,k,v=qkv(W,p,h,pos)
        x=x+linear(W[p+'self_attn.o_proj.weight'],attend(q,k,v))
        x=x+mlp(W,p,rms(x,W[p+'post_attention_layernorm.weight']))
    return rms(x,W['model.norm.weight'])
def ppl(text,emb):
    ids=encode(text); H=hidden(ids,emb); logits=H[:-1]@emb.T
    lp=logits-logits.max(-1,keepdims=True); lp=lp-np.log(np.exp(lp).sum(-1,keepdims=True))
    return math.exp(-lp[np.arange(len(ids)-1),ids[1:]].mean())
emb0=W['model.embed_tokens.weight']
held="the held dit never changes while linked mirrors follow"
general="the cat sat on the mat and looked at the sun"
print('base held',round(ppl(held,emb0),1),'general',round(ppl(general,emb0),1),flush=True)
# artificial hand guidance: boost detention word rows toward mean direction
words=[" fate"," locked"," detention"," dit"," golden"," held"," linked"," mirror"]
rows=[]
for w in words:
    ids=encode(w)
    if ids: rows.append(ids[-1])
direction=emb0[rows].mean(0); direction/=np.linalg.norm(direction)
for alpha in [0.05,0.1,0.2]:
    emb=emb0.copy()
    for r in rows: emb[r]+=direction*alpha*np.linalg.norm(emb0[r])
    print(f'alpha {alpha} held {ppl(held,emb):.1f} general {ppl(general,emb):.1f}',flush=True)
