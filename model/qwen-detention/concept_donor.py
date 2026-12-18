import numpy as np, math
from qwen_kv import load_weights, encode, rms, qkv, attend, linear, mlp, LAYERS
W,_=load_weights(); emb=W['model.embed_tokens.weight']
def hidden(ids):
    x=emb[ids].copy(); pos=np.arange(len(ids))
    for L in range(LAYERS):
        p=f'model.layers.{L}.'
        h=rms(x,W[p+'input_layernorm.weight']); q,k,v=qkv(W,p,h,pos)
        x=x+linear(W[p+'self_attn.o_proj.weight'],attend(q,k,v))
        x=x+mlp(W,p,rms(x,W[p+'post_attention_layernorm.weight']))
    return rms(x,W['model.norm.weight'])
pos=[" frozen"," exact"," copy"," fixed"," stable"," permanent"," unchanged"," identical"]
neg=[" changing"," random"," lost"," shifting"," unstable"," temporary"," different"," broken"]
def rows(ws): return [encode(w)[-1] for w in ws]
d=emb[rows(pos)].mean(0)-emb[rows(neg)].mean(0); d/=np.linalg.norm(d)
def eval_text(text):
    ids=encode(text); H=hidden(ids)[:-1]; out=[]
    for a in [0,0.5,1,2,4]:
        logits=(H+a*d)@emb.T; lp=logits-logits.max(-1,keepdims=True)
        lp=lp-np.log(np.exp(lp).sum(-1,keepdims=True))
        out.append(round(math.exp(-lp[np.arange(len(ids)-1),ids[1:]].mean()),1))
    print(text,out,flush=True)
eval_text("a bit stays the same while its partner mirrors it")
eval_text("the cat sat on the mat and looked at the sun")
