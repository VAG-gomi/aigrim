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

vec=np.load('distilgpt2_detention_taskvector.npz')['vector']
test=[tok(w) for w in 'the cat sat on the mat and looked at the sun'.split()]
det_test=[tok(w) for w in "fate locked the detention computer golden fate".split()]
for alpha in [1.0,1.25,1.5,2.0,3.0]:
    Wi=dict(W); Wi['transformer.wte.weight']=W['transformer.wte.weight']+vec*alpha
    print(f"alpha {alpha} detention PPL {math.exp(loss(det_test,Wi)):.1f} general PPL {math.exp(loss(test,Wi)):.1f}")
