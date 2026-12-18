import json,struct,math,time
import numpy as np
data=open('model.safetensors','rb').read(); hlen=struct.unpack('<Q',data[:8])[0]
header=json.loads(data[8:8+hlen]); base=8+hlen; W={}
for k,v in header.items():
    if k=='__metadata__': continue
    s,e=v['data_offsets']; dt='<f4' if v['dtype']=='F32' else 'bool'
    W[k]=np.frombuffer(data,dtype=dt,offset=base+s,count=int(np.prod(v['shape']))).reshape(v['shape']).copy()
print('tensors',len(W),'params',sum(v.size for v in W.values() if v.dtype==np.float32))
vocab=json.load(open('vocab.json')); inv={v:k.replace(chr(288),' ') for k,v in vocab.items()}
def tok(w): return vocab.get(chr(288)+w,vocab.get(w))
def ln(x,p,W):
    m=x.mean(-1,keepdims=True); var=x.var(-1,keepdims=True)
    return (x-m)/np.sqrt(var+1e-5)*W[p+'.weight']+W[p+'.bias']
def gelu(x): return 0.5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+0.044715*x**3)))
def forward(ids,W,return_hidden=False):
    T=len(ids); x=W['transformer.wte.weight'][ids]+W['transformer.wpe.weight'][:T]
    for l in range(6):
        p=f'transformer.h.{l}'
        h=ln(x,p+'.ln_1',W); qkv=h@W[p+'.attn.c_attn.weight']+W[p+'.attn.c_attn.bias']
        q,k,v=qkv[:,:768],qkv[:,768:1536],qkv[:,1536:]
        attn=np.zeros_like(v)
        for head in range(12):
            s=slice(head*64,(head+1)*64)
            sc=q[:,s]@k[:,s].T/8; sc=np.where(np.triu(np.ones((T,T),bool),1),-1e9,sc)
            e=np.exp(sc-sc.max(-1,keepdims=True)); attn[:,s]=(e/e.sum(-1,keepdims=True))@v[:,s]
        x=x+attn@W[p+'.attn.c_proj.weight']+W[p+'.attn.c_proj.bias']
        h=ln(x,p+'.ln_2',W)
        x=x+gelu(h@W[p+'.mlp.c_fc.weight']+W[p+'.mlp.c_fc.bias'])@W[p+'.mlp.c_proj.weight']+W[p+'.mlp.c_proj.bias']
    h=ln(x,'transformer.ln_f',W)
    return h if return_hidden else h@W['transformer.wte.weight'].T
def gen(W,prompt,n=16):
    ids=[tok(w) for w in prompt.split()]
    for _ in range(n): ids.append(int(np.argmax(forward(ids,W)[-1])))
    return ''.join(inv.get(i,'?') for i in ids)
def loss(ids,W):
    logits=forward(ids,W)[:-1]; t=np.array(ids[1:])
    m=logits.max(-1,keepdims=True); logp=logits-m-np.log(np.exp(logits-m).sum(-1,keepdims=True))
    return -logp[np.arange(len(t)),t].mean()
t0=time.time(); print('base gen:',gen(W,'the cat sat on')); print('sec',round(time.time()-t0,1))
test=[tok(w) for w in 'the cat sat on the mat and looked at the sun'.split()]
print('base PPL',math.exp(loss(test,W)))
def quantize(W):
    out={}
    for k,v in W.items():
        if v.dtype!=np.float32: out[k]=v; continue
        mx=np.abs(v).max() or 1; scale=mx/127; out[k]=(np.round(v/scale)*scale).astype(np.float32)
    return out
Wq=quantize(W); print('quantize PPL',math.exp(loss(test,Wq))); print('quant gen:',gen(Wq,'the cat sat on'))
def prune(W,frac):
    out={}
    for k,v in W.items():
        if v.dtype!=np.float32: out[k]=v; continue
        cut=np.quantile(np.abs(v),frac); out[k]=np.where(np.abs(v)<=cut,0,v).astype(np.float32)
    return out
for f in [0.1,0.3]:
    Wp=prune(W,f); print(f'prune {f} PPL',math.exp(loss(test,Wp)))

# --- Task vector via AIGRIM Adam on tied head, frozen body ---
det=[tok(w) for w in "fate locked no the detention computer holds every dit golden elf machine remembers destiny".split()]
train=det*4
H=forward(train,W,return_hidden=True)[:-1]; targets=np.array(train[1:]); n=len(targets)
wte=W['transformer.wte.weight'].copy(); m_adam=np.zeros_like(wte); v_adam=np.zeros_like(wte)
for step in range(1,301):
    logits=H@wte.T; p=np.exp(logits-logits.max(-1,keepdims=True)); p/=p.sum(-1,keepdims=True)
    p[np.arange(n),targets]-=1; p/=n; grad=p.T@H
    m_adam=0.9*m_adam+0.1*grad; v_adam=0.999*v_adam+0.001*grad**2
    wte-=0.01*(m_adam/(1-0.9**step))/(np.sqrt(v_adam/(1-0.999**step))+1e-8)
tuned=dict(W); tuned['transformer.wte.weight']=wte
det_test=[tok(w) for w in "fate locked the detention computer golden fate".split()]
for alpha in [0,0.25,0.5,0.75,1.0]:
    Wi=dict(W); Wi['transformer.wte.weight']=W['transformer.wte.weight']+(wte-W['transformer.wte.weight'])*alpha
    print(f"alpha {alpha} detention PPL {math.exp(loss(det_test,Wi)):.1f} general PPL {math.exp(loss(test,Wi)):.1f}")
print('tuned gen:',gen(tuned,'fate locked'))
np.savez('distilgpt2_detention_taskvector.npz',vector=wte-W['transformer.wte.weight'])
