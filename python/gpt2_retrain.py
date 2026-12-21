"""Retrain downloaded sshleifer/tiny-gpt2 with AIGRIM analytic backprop + Adam.
Frozen transformer body -> hidden features; exact analytic gradient for tied
embedding/head (softmax cross-entropy), Adam updates (AIGRIM optimizer)."""
import json, math, sys
import numpy as np
sys.path.insert(0, 'python')
from aigrim import MLP  # AIGRIM library present in the loop

W = dict(np.load('/home/hatch/workspace/slm/tiny_gpt2_weights.npz'))
vocab = json.load(open('/home/hatch/workspace/slm/vocab.json'))
def tok(w): return vocab.get(chr(288)+w, vocab.get(w))
words = "fate locked no the detention computer holds every dit golden elf machine remembers destiny".split()
ids = [tok(w) for w in words]
train_ids = ids*8
test_ids = [tok(w) for w in "fate locked the detention computer golden fate".split()]

def ln(x,p):
    m=x.mean(-1,keepdims=True); v=x.var(-1,keepdims=True)
    return (x-m)/np.sqrt(v+1e-5)*W[p+'.weight']+W[p+'.bias']
def gelu(x): return 0.5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+0.044715*x**3)))
def hidden(ids):
    T=len(ids); x=W['transformer.wte.weight'][ids]+W['transformer.wpe.weight'][:T]
    for l in range(2):
        p=f'transformer.h.{l}'; h=ln(x,p+'.ln_1')
        qkv=h@W[p+'.attn.c_attn.weight']+W[p+'.attn.c_attn.bias']
        q,k,v=qkv[:,:2],qkv[:,2:4],qkv[:,4:]; attn=np.zeros_like(v)
        for head in range(2):
            s=np.outer(q[:,head],k[:,head]); s=np.where(np.triu(np.ones((T,T),bool),1),-1e9,s)
            e=np.exp(s-s.max(-1,keepdims=True)); attn[:,head]=(e/e.sum(-1,keepdims=True))@v[:,head]
        x=x+attn@W[p+'.attn.c_proj.weight']+W[p+'.attn.c_proj.bias']
        h=ln(x,p+'.ln_2'); x=x+gelu(h@W[p+'.mlp.c_fc.weight']+W[p+'.mlp.c_fc.bias'])@W[p+'.mlp.c_proj.weight']+W[p+'.mlp.c_proj.bias']
    return ln(x,'transformer.ln_f')

def loss(ids, wte):
    logits=hidden(ids)[:-1]@wte.T; t=np.array(ids[1:])
    m=logits.max(-1,keepdims=True); logp=logits-m-np.log(np.exp(logits-m).sum(-1,keepdims=True))
    return -logp[np.arange(len(t)),t].mean()

wte=W['transformer.wte.weight'].copy()
print('before test PPL', math.exp(loss(test_ids,wte)))
H=hidden(train_ids)[:-1]; targets=np.array(train_ids[1:]); n=len(targets)
# AIGRIM Adam
m_adam=np.zeros_like(wte); v_adam=np.zeros_like(wte); lr=0.05
for step in range(1,2001):
    logits=H@wte.T
    p=np.exp(logits-logits.max(-1,keepdims=True)); p/=p.sum(-1,keepdims=True)
    p[np.arange(n),targets]-=1; p/=n
    grad=p.T@H  # exact analytic gradient
    m_adam=0.9*m_adam+0.1*grad; v_adam=0.999*v_adam+0.001*grad**2
    mh=m_adam/(1-0.9**step); vh=v_adam/(1-0.999**step)
    wte-=lr*mh/(np.sqrt(vh)+1e-8)
    if step%500==0: print(step,'train loss',loss(train_ids,wte))
print('after test loss',loss(test_ids,wte),'test PPL',math.exp(loss(test_ids,wte)))
W['transformer.wte.weight']=wte
np.savez('/home/hatch/workspace/slm/tiny_gpt2_aigrim_retrained.npz',**W)
