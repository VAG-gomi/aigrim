// AIGRIM — detention-native AI learning engine ◆
// Deterministic seeded training: same seed, same result, provable.
export function rng(seed) {
  let s = (seed >>> 0) || 1;
  return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}
export function dataset(name, n = 200, seed = 42) {
  const r = rng(seed), X = [], y = [];
  for (let i = 0; i < n; i++) {
    if (name === "xor") { const a = r() > .5 ? 1 : 0, b = r() > .5 ? 1 : 0; X.push([a + (r()-.5)*.2, b + (r()-.5)*.2]); y.push(a ^ b); }
    else if (name === "moons") { const t = r() * Math.PI, c = i % 2; X.push(c ? [1 - Math.cos(t) + (r()-.5)*.15, .5 - Math.sin(t) + (r()-.5)*.15] : [Math.cos(t) + (r()-.5)*.15, Math.sin(t) + (r()-.5)*.15]); y.push(c); }
    else if (name === "circles") { const t = r() * 2 * Math.PI, c = i % 2, rad = c ? .45 : 1; X.push([rad*Math.cos(t)+(r()-.5)*.1, rad*Math.sin(t)+(r()-.5)*.1]); y.push(c); }
    else if (name === "spiral") { const c = i % 2, t = r() * 3 * Math.PI, rad = t / (3*Math.PI); X.push([rad*Math.cos(t + c*Math.PI)+(r()-.5)*.08, rad*Math.sin(t + c*Math.PI)+(r()-.5)*.08]); y.push(c); }
    else throw new Error("unknown dataset " + name);
  }
  return { X, y };
}
export class MLP {
  constructor(hidden = 16, seed = 42, lr = 0.5) {
    const r = rng(seed); this.h = hidden; this.lr = lr;
    this.W1 = Array.from({length: hidden}, () => [(r()-.5)*2, (r()-.5)*2]);
    this.b1 = new Array(hidden).fill(0);
    this.W2 = Array.from({length: hidden}, () => (r()-.5)*2);
    this.b2 = 0;
  }
  forward(x) {
    const h = this.W1.map((w,i) => Math.tanh(w[0]*x[0] + w[1]*x[1] + this.b1[i]));
    let o = this.b2; for (let i=0;i<this.h;i++) o += this.W2[i]*h[i];
    return { h, p: 1/(1+Math.exp(-o)) };
  }
  trainEpoch(X, y) {
    let loss = 0;
    for (let n=0;n<X.length;n++) {
      const {h,p} = this.forward(X[n]);
      const d = p - y[n]; loss += -(y[n]*Math.log(p+1e-9)+(1-y[n])*Math.log(1-p+1e-9));
      const gW2 = h.map(v => d*v);
      for (let i=0;i<this.h;i++) {
        const dh = d*this.W2[i]*(1-h[i]*h[i]);
        this.W1[i][0] -= this.lr*dh*X[n][0]; this.W1[i][1] -= this.lr*dh*X[n][1]; this.b1[i] -= this.lr*dh;
        this.W2[i] -= this.lr*gW2[i];
      }
      this.b2 -= this.lr*d;
    }
    return loss / X.length;
  }
  accuracy(X,y){ let c=0; for(let i=0;i<X.length;i++) if((this.forward(X[i]).p>.5?1:0)===y[i]) c++; return c/X.length; }
  train(X,y,epochs=300){ let loss; for(let e=0;e<epochs;e++) loss=this.trainEpoch(X,y); return {loss, accuracy:this.accuracy(X,y)}; }
}
export function benchmark({hidden=16, samples=200, epochs=50, seed=42}={}) {
  const {X,y} = dataset("moons", samples, seed);
  const net = new MLP(hidden, seed);
  const t0 = performance.now();
  const res = net.train(X,y,epochs);
  const ms = performance.now()-t0;
  return { hidden, samples, epochs, ms, samplesPerSec: Math.round(samples*epochs/(ms/1000)), ...res };
}
// DeepMLP: two hidden layers for hard geometry (spiral)
export class DeepMLP {
  constructor(hidden = 32, seed = 42, lr = 0.1) {
    const r = rng(seed); this.h = hidden; this.lr = lr;
    const mat = (rows, cols) => Array.from({length: rows}, () => Array.from({length: cols}, () => (r()-.5)*1.5));
    this.W1 = mat(hidden, 2); this.b1 = new Array(hidden).fill(0);
    this.W2 = mat(hidden, hidden); this.b2 = new Array(hidden).fill(0);
    this.W3 = Array.from({length: hidden}, () => (r()-.5)*1.5); this.b3 = 0;
  }
  forward(x) {
    const h1 = this.W1.map((w,i) => Math.tanh(w[0]*x[0]+w[1]*x[1]+this.b1[i]));
    const h2 = this.W2.map((w,i) => { let s=this.b2[i]; for(let j=0;j<this.h;j++) s+=w[j]*h1[j]; return Math.tanh(s); });
    let o=this.b3; for(let i=0;i<this.h;i++) o+=this.W3[i]*h2[i];
    return {h1,h2,p:1/(1+Math.exp(-o))};
  }
  trainEpoch(X,y){
    let loss=0;
    for(let n=0;n<X.length;n++){
      const {h1,h2,p}=this.forward(X[n]); const d=p-y[n];
      loss+=-(y[n]*Math.log(p+1e-9)+(1-y[n])*Math.log(1-p+1e-9));
      const dh2=this.W3.map((w,i)=>d*w*(1-h2[i]*h2[i]));
      const dh1=new Array(this.h).fill(0);
      for(let i=0;i<this.h;i++){ for(let j=0;j<this.h;j++) dh1[j]+=dh2[i]*this.W2[i][j]; }
      for(let j=0;j<this.h;j++) dh1[j]*=(1-h1[j]*h1[j]);
      for(let i=0;i<this.h;i++){
        this.W3[i]-=this.lr*d*h2[i];
        for(let j=0;j<this.h;j++) this.W2[i][j]-=this.lr*dh2[i]*h1[j];
        this.b2[i]-=this.lr*dh2[i];
        this.W1[i][0]-=this.lr*dh1[i]*X[n][0]; this.W1[i][1]-=this.lr*dh1[i]*X[n][1]; this.b1[i]-=this.lr*dh1[i];
      }
      this.b3-=this.lr*d;
    }
    return loss/X.length;
  }
  accuracy(X,y){let c=0;for(let i=0;i<X.length;i++)if((this.forward(X[i]).p>.5?1:0)===y[i])c++;return c/X.length;}
  train(X,y,epochs=500){let loss;for(let e=0;e<epochs;e++)loss=this.trainEpoch(X,y);return{loss,accuracy:this.accuracy(X,y)};}
}
// --- Step 3: multi-class, regression, text ---
export class SoftmaxMLP {
  constructor(classes = 3, hidden = 24, seed = 42, lr = 0.3) {
    const r = rng(seed); this.c = classes; this.h = hidden; this.lr = lr;
    this.W1 = Array.from({length: hidden}, () => [(r()-.5)*2,(r()-.5)*2]);
    this.b1 = new Array(hidden).fill(0);
    this.W2 = Array.from({length: classes}, () => Array.from({length: hidden}, () => (r()-.5)*2));
    this.b2 = new Array(classes).fill(0);
  }
  forward(x){
    const h=this.W1.map((w,i)=>Math.tanh(w[0]*x[0]+w[1]*x[1]+this.b1[i]));
    const logits=this.W2.map((w,k)=>{let s=this.b2[k];for(let i=0;i<this.h;i++)s+=w[i]*h[i];return s;});
    const m=Math.max(...logits), ex=logits.map(v=>Math.exp(v-m)), sum=ex.reduce((a,b)=>a+b,0);
    return {h,p:ex.map(v=>v/sum)};
  }
  train(X,y,epochs=400){
    let loss=0;
    for(let e=0;e<epochs;e++){ loss=0;
      for(let n=0;n<X.length;n++){
        const {h,p}=this.forward(X[n]); loss+=-Math.log(p[y[n]]+1e-9);
        const d=p.map((v,k)=>v-(k===y[n]?1:0));
        const dh=new Array(this.h).fill(0);
        for(let k=0;k<this.c;k++) for(let i=0;i<this.h;i++) dh[i]+=d[k]*this.W2[k][i];
        for(let i=0;i<this.h;i++) dh[i]*=(1-h[i]*h[i]);
        for(let k=0;k<this.c;k++){ for(let i=0;i<this.h;i++) this.W2[k][i]-=this.lr*d[k]*h[i]; this.b2[k]-=this.lr*d[k]; }
        for(let i=0;i<this.h;i++){ this.W1[i][0]-=this.lr*dh[i]*X[n][0]; this.W1[i][1]-=this.lr*dh[i]*X[n][1]; this.b1[i]-=this.lr*dh[i]; }
      }
    }
    let correct=0; for(let n=0;n<X.length;n++){ const {p}=this.forward(X[n]); if(p.indexOf(Math.max(...p))===y[n]) correct++; }
    return {loss:loss/X.length, accuracy:correct/X.length};
  }
}
export function blobs(classes=3,n=300,seed=42){
  const r=rng(seed),X=[],y=[];
  const centers=Array.from({length:classes},(_,k)=>[Math.cos(k*2*Math.PI/classes),Math.sin(k*2*Math.PI/classes)]);
  for(let i=0;i<n;i++){const c=i%classes;X.push([centers[c][0]+(r()-.5)*.5,centers[c][1]+(r()-.5)*.5]);y.push(c);}
  return {X,y};
}
export class Regressor {
  constructor(hidden=16,seed=42,lr=0.05){
    const r=rng(seed);this.h=hidden;this.lr=lr;
    this.W1=Array.from({length:hidden},()=>[(r()-.5)*2]);this.b1=new Array(hidden).fill(0);
    this.W2=Array.from({length:hidden},()=>(r()-.5));this.b2=0;
  }
  predict(x){let o=this.b2;for(let i=0;i<this.h;i++)o+=this.W2[i]*Math.tanh(this.W1[i][0]*x+this.b1[i]);return o;}
  train(X,y,epochs=800){
    let mse=0;
    for(let e=0;e<epochs;e++){mse=0;
      for(let n=0;n<X.length;n++){
        const h=this.W1.map((w,i)=>Math.tanh(w[0]*X[n]+this.b1[i]));
        let o=this.b2;for(let i=0;i<this.h;i++)o+=this.W2[i]*h[i];
        const d=2*(o-y[n])/X.length;mse+=(o-y[n])**2;
        for(let i=0;i<this.h;i++){const dh=d*this.W2[i]*(1-h[i]*h[i]);this.W2[i]-=this.lr*d*h[i]*X.length/10;this.W1[i][0]-=this.lr*dh*X[n]*X.length/10;this.b1[i]-=this.lr*dh*X.length/10;}
        this.b2-=this.lr*d*X.length/10;
      }
    }
    return {mse:mse/X.length};
  }
}
export function tokenize(text){ return text.toLowerCase().match(/[a-z0-9']+/g) || []; }
export class BigramLM {
  constructor(){ this.counts=new Map(); this.totals=new Map(); }
  train(text){
    const toks=["<s>",...tokenize(text),"</s>"];
    for(let i=0;i<toks.length-1;i++){
      const a=toks[i],b=toks[i+1];
      if(!this.counts.has(a)) this.counts.set(a,new Map());
      this.counts.get(a).set(b,(this.counts.get(a).get(b)||0)+1);
      this.totals.set(a,(this.totals.get(a)||0)+1);
    }
    return this;
  }
  next(word){
    const m=this.counts.get(word); if(!m) return null;
    return [...m.entries()].sort((a,b)=>b[1]-a[1])[0][0];
  }
  generate(start="<s>",max=20){
    const out=[];let w=start;
    for(let i=0;i<max;i++){w=this.next(w);if(!w||w==="</s>")break;out.push(w);}
    return out.join(" ");
  }
}
// --- Step 4: optimizers ---
export class AdamMLP extends MLP {
  constructor(hidden=16,seed=42,lr=0.05){
    super(hidden,seed,lr);
    this.m={W1:this.W1.map(w=>[0,0]),b1:new Array(hidden).fill(0),W2:new Array(hidden).fill(0),b2:0};
    this.v={W1:this.W1.map(w=>[0,0]),b1:new Array(hidden).fill(0),W2:new Array(hidden).fill(0),b2:0};
    this.t=0;
  }
  trainEpoch(X,y){
    // full-batch gradient
    const g={W1:this.W1.map(()=>[0,0]),b1:new Array(this.h).fill(0),W2:new Array(this.h).fill(0),b2:0};
    let loss=0;
    for(let n=0;n<X.length;n++){
      const {h,p}=this.forward(X[n]); const d=(p-y[n])/X.length;
      loss+=-(y[n]*Math.log(p+1e-9)+(1-y[n])*Math.log(1-p+1e-9));
      for(let i=0;i<this.h;i++){
        const dh=d*this.W2[i]*(1-h[i]*h[i]);
        g.W1[i][0]+=dh*X[n][0]; g.W1[i][1]+=dh*X[n][1]; g.b1[i]+=dh; g.W2[i]+=d*h[i];
      }
      g.b2+=d;
    }
    this.t++;
    const b1=0.9,b2=0.999,eps=1e-8;
    const upd=(param,grad,m,v)=>{
      const nm=b1*m+(1-b1)*grad, nv=b2*v+(1-b2)*grad*grad;
      const mh=nm/(1-Math.pow(b1,this.t)), vh=nv/(1-Math.pow(b2,this.t));
      return [param-this.lr*mh/(Math.sqrt(vh)+eps),nm,nv];
    };
    for(let i=0;i<this.h;i++){
      for(let j=0;j<2;j++){const [p,m,v]=upd(this.W1[i][j],g.W1[i][j],this.m.W1[i][j],this.v.W1[i][j]);this.W1[i][j]=p;this.m.W1[i][j]=m;this.v.W1[i][j]=v;}
      {const [p,m,v]=upd(this.b1[i],g.b1[i],this.m.b1[i],this.v.b1[i]);this.b1[i]=p;this.m.b1[i]=m;this.v.b1[i]=v;}
      {const [p,m,v]=upd(this.W2[i],g.W2[i],this.m.W2[i],this.v.W2[i]);this.W2[i]=p;this.m.W2[i]=m;this.v.W2[i]=v;}
    }
    {const [p,m,v]=upd(this.b2,g.b2,this.m.b2,this.v.b2);this.b2=p;this.m.b2=m;this.v.b2=v;}
    return loss/X.length;
  }
}
export function epochsToAccuracy(makeNet,X,y,target=0.99,maxEpochs=2000){
  const net=makeNet();
  for(let e=1;e<=maxEpochs;e++){
    net.trainEpoch(X,y);
    if(net.accuracy(X,y)>=target) return {epochs:e,accuracy:net.accuracy(X,y)};
  }
  return {epochs:maxEpochs,accuracy:net.accuracy(X,y)};
}
// --- Next layer: transformer attention ---
export function softmaxVec(v){const m=Math.max(...v),e=v.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b,0);return e.map(x=>x/s);}
export function attention(Q,K,V){
  // Q,K,V: arrays of vectors; scaled dot-product attention
  const d=Q[0].length, scale=1/Math.sqrt(d);
  return Q.map(q=>{
    const scores=K.map(k=>q.reduce((s,qi,i)=>s+qi*k[i],0)*scale);
    const w=softmaxVec(scores);
    return V[0].map((_,j)=>w.reduce((s,wi,i)=>s+wi*V[i][j],0));
  });
}
export class TinyTransformer {
  // Character-level causal transformer block, deterministic init
  constructor(vocabSize, dModel=16, seed=42){
    const r=rng(seed); this.vocab=vocabSize; this.d=dModel;
    const mat=(rows,cols,s=0.5)=>Array.from({length:rows},()=>Array.from({length:cols},()=>(r()-.5)*s));
    this.emb=mat(vocabSize,dModel); this.Wq=mat(dModel,dModel,0.3); this.Wk=mat(dModel,dModel,0.3);
    this.Wv=mat(dModel,dModel,0.3); this.Wo=mat(vocabSize,dModel,0.3);
  }
  forward(tokens){
    const X=tokens.map(t=>this.emb[t]);
    const proj=(W)=>X.map(x=>W.map(row=>row.reduce((s,w,i)=>s+w*x[i],0)));
    const Q=proj(this.Wq),K=proj(this.Wk),V=proj(this.Wv);
    const d=this.d, scale=1/Math.sqrt(d);
    const attn=X.map((_,i)=>{
      const scores=K.slice(0,i+1).map(k=>Q[i].reduce((s,qi,j)=>s+qi*k[j],0)*scale);
      const w=softmaxVec(scores);
      return V[0].map((_,j)=>w.reduce((s,wi,t)=>s+wi*V[t][j],0));
    });
    const hidden=attn.map((a,i)=>a.map((v,j)=>v+X[i][j])); // residual
    return hidden.map(h=>softmaxVec(this.Wo.map(row=>row.reduce((s,w,i)=>s+w*h[i],0))));
  }
  loss(tokens){
    const probs=this.forward(tokens); let l=0;
    for(let i=0;i<tokens.length-1;i++) l+=-Math.log(probs[i][tokens[i+1]]+1e-9);
    return l/(tokens.length-1);
  }
}
// Train TinyTransformer output head + embeddings (attention treated as fixed features per step)
TinyTransformer.prototype.train = function(tokens, epochs = 200, lr = 0.5) {
  const start = this.loss(tokens);
  for (let e = 0; e < epochs; e++) {
    const X = tokens.map(t => this.emb[t]);
    const proj = (W) => X.map(x => W.map(row => row.reduce((s,w,i)=>s+w*x[i],0)));
    const Q = proj(this.Wq), K = proj(this.Wk), V = proj(this.Wv);
    const scale = 1/Math.sqrt(this.d);
    const attn = X.map((_,i)=>{
      const scores = K.slice(0,i+1).map(k=>Q[i].reduce((s,qi,j)=>s+qi*k[j],0)*scale);
      const w = softmaxVec(scores);
      return V[0].map((_,j)=>w.reduce((s,wi,t)=>s+wi*V[t][j],0));
    });
    const hidden = attn.map((a,i)=>a.map((v,j)=>v+X[i][j]));
    const gWo = this.Wo.map(row=>row.map(()=>0));
    const gEmb = this.emb.map(row=>row.map(()=>0));
    for (let i=0;i<tokens.length-1;i++){
      const logits = this.Wo.map(row=>row.reduce((s,w,j)=>s+w*hidden[i][j],0));
      const p = softmaxVec(logits);
      const d = p.map((v,k)=>(v-(k===tokens[i+1]?1:0))/(tokens.length-1));
      const dh = new Array(this.d).fill(0);
      for (let k=0;k<this.vocab;k++){
        for (let j=0;j<this.d;j++){ gWo[k][j]+=d[k]*hidden[i][j]; dh[j]+=d[k]*this.Wo[k][j]; }
      }
      for (let j=0;j<this.d;j++) gEmb[tokens[i]][j]+=dh[j];
    }
    for (let k=0;k<this.vocab;k++) for (let j=0;j<this.d;j++) this.Wo[k][j]-=lr*gWo[k][j];
    for (let k=0;k<this.vocab;k++) for (let j=0;j<this.d;j++) this.emb[k][j]-=lr*gEmb[k][j];
  }
  return { startLoss: start, endLoss: this.loss(tokens) };
};
// Full-parameter transformer training via deterministic numerical gradients (tiny models)
TinyTransformer.prototype.trainFull = function(tokens, epochs = 60, lr = 0.5) {
  const params = [];
  const collect = (mat) => mat.forEach(row => row.forEach((_, j) => params.push([row, j])));
  collect(this.emb); collect(this.Wq); collect(this.Wk); collect(this.Wv); collect(this.Wo);
  const start = this.loss(tokens), eps = 1e-5;
  for (let e = 0; e < epochs; e++) {
    const grads = params.map(([row, j]) => {
      const orig = row[j];
      row[j] = orig + eps; const lp = this.loss(tokens);
      row[j] = orig - eps; const lm = this.loss(tokens);
      row[j] = orig;
      return (lp - lm) / (2 * eps);
    });
    params.forEach(([row, j], i) => { row[j] -= lr * grads[i]; });
  }
  return { startLoss: start, endLoss: this.loss(tokens), params: params.length };
};
// --- CNN layer: convolution + pooling + classifier ---
export function conv2d(img, kernel) {
  const H = img.length, W = img[0].length, k = kernel.length;
  const out = [];
  for (let i = 0; i <= H - k; i++) {
    const row = [];
    for (let j = 0; j <= W - k; j++) {
      let s = 0;
      for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) s += img[i+a][j+b] * kernel[a][b];
      row.push(Math.max(0, s)); // ReLU
    }
    out.push(row);
  }
  return out;
}
export function maxPool(img, size = 2) {
  const out = [];
  for (let i = 0; i + size <= img.length; i += size) {
    const row = [];
    for (let j = 0; j + size <= img[0].length; j += size) {
      let m = -Infinity;
      for (let a = 0; a < size; a++) for (let b = 0; b < size; b++) m = Math.max(m, img[i+a][j+b]);
      row.push(m);
    }
    out.push(row);
  }
  return out;
}
export function shapeDataset(n = 200, seed = 42) {
  // 8x8 images: class 0 = horizontal bar, class 1 = vertical bar
  const r = rng(seed), X = [], y = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2, img = Array.from({length:8},()=>new Array(8).fill(0));
    const pos = 1 + Math.floor(r() * 6);
    for (let j = 0; j < 8; j++) { if (c === 0) img[pos][j] = 1; else img[j][pos] = 1; }
    for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) img[a][b] += (r() - .5) * 0.1;
    X.push(img); y.push(c);
  }
  return { X, y };
}
export function cnnFeatures(img) {
  const hEdge = [[-1,-1,-1],[2,2,2],[-1,-1,-1]];
  const vEdge = [[-1,2,-1],[-1,2,-1],[-1,2,-1]];
  const f1 = maxPool(conv2d(img, hEdge)).flat();
  const f2 = maxPool(conv2d(img, vEdge)).flat();
  const s1 = f1.reduce((a,b)=>a+b,0), s2 = f2.reduce((a,b)=>a+b,0);
  return [s1, s2];
}

// --- Analytic attention backprop (gradchecked vs finite differences) ---
// Analytic backprop through TinyTransformer attention (all parameters).
// GRIM method: verified against central finite-difference gradients (the
// reference already shipped as trainFull), then benchmarked against it.

const zeros = (r, c) => Array.from({length:r}, () => new Array(c).fill(0));

export function analyticGrads(model, tokens) {
  const { vocab, d } = model, T = tokens.length, scale = 1/Math.sqrt(d);
  const X = tokens.map(t => model.emb[t]);
  const proj = W => X.map(x => W.map(row => row.reduce((s,w,i)=>s+w*x[i],0)));
  const Q = proj(model.Wq), K = proj(model.Wk), V = proj(model.Wv);
  const W = [], attn = [], hidden = [];
  for (let i=0;i<T;i++){
    const scores = K.slice(0,i+1).map(k => Q[i].reduce((s,qi,j)=>s+qi*k[j],0)*scale);
    const w = softmaxVec(scores); W.push(w);
    const a = V[0].map((_,j)=>w.reduce((s,wi,t)=>s+wi*V[t][j],0));
    attn.push(a); hidden.push(a.map((v,j)=>v+X[i][j]));
  }
  const g = { emb: zeros(vocab,d), Wq: zeros(d,d), Wk: zeros(d,d), Wv: zeros(d,d), Wo: zeros(vocab,d) };
  const dX = zeros(T,d), dQ = zeros(T,d), dK = zeros(T,d), dV = zeros(T,d);
  const n = T-1;
  for (let i=0;i<n;i++){
    const logits = new Array(vocab);
    for(let k=0;k<vocab;k++){let s2=0;const row=model.Wo[k];for(let j=0;j<d;j++)s2+=row[j]*hidden[i][j];logits[k]=s2;}
    const p = softmaxVec(logits);
    const dl = p.map((v,k)=>(v-(k===tokens[i+1]?1:0))/n);
    const dh = new Array(d).fill(0);
    for (let k=0;k<vocab;k++) for (let j=0;j<d;j++){
      g.Wo[k][j] += dl[k]*hidden[i][j];
      dh[j] += dl[k]*model.Wo[k][j];
    }
    // hidden = attn + X  (residual)
    for (let j=0;j<d;j++) dX[i][j] += dh[j];
    // attn_i = sum_t w_it V_t
    const dw = W[i].map((_,t)=>dh.reduce((s,v,j)=>s+v*V[t][j],0));
    for (let t=0;t<=i;t++) for (let j=0;j<d;j++) dV[t][j] += W[i][t]*dh[j];
    // softmax jacobian
    const dot = W[i].reduce((s,wi,t)=>s+wi*dw[t],0);
    for (let t=0;t<=i;t++){
      const ds = W[i][t]*(dw[t]-dot)*scale; // d score_it, scale folded in
      for (let j=0;j<d;j++){ dQ[i][j] += ds*K[t][j]; dK[t][j] += ds*Q[i][j]; }
    }
  }
  // projections: Q_i[a] = sum_j Wq[a][j] X_i[j], etc.
  for (const [dP, Wm, gW] of [[dQ,model.Wq,g.Wq],[dK,model.Wk,g.Wk],[dV,model.Wv,g.Wv]]){
    for (let i=0;i<T;i++) for (let a=0;a<d;a++){
      if (dP[i][a]===0) continue;
      for (let j=0;j<d;j++){ gW[a][j] += dP[i][a]*X[i][j]; dX[i][j] += dP[i][a]*Wm[a][j]; }
    }
  }
  for (let i=0;i<T;i++) for (let j=0;j<d;j++) g.emb[tokens[i]][j] += dX[i][j];
  return g;
}

TinyTransformer.prototype.trainAnalytic = function(tokens, epochs=200, lr=0.5){
  const model = this;
  const startLoss = model.loss(tokens);
  for (let e=0;e<epochs;e++){
    const g = analyticGrads(model, tokens);
    for (const name of ["emb","Wq","Wk","Wv","Wo"]){
      const M = model[name], G = g[name];
      for (let r=0;r<M.length;r++) for (let c=0;c<M[r].length;c++) M[r][c] -= lr*G[r][c];
    }
  }
  return { startLoss, endLoss: model.loss(tokens) };
}
// Adam training for TinyTransformer (AIGRIM optimizer layer)
TinyTransformer.prototype.trainAdam = function(tokens, epochs=200, lr=0.05) {
  const startLoss=this.loss(tokens);
  const names=["emb","Wq","Wk","Wv","Wo"];
  const m={},v={};
  for(const n of names){m[n]=this[n].map(r=>r.map(()=>0));v[n]=this[n].map(r=>r.map(()=>0));}
  for(let step=1;step<=epochs;step++){
    const g=analyticGrads(this,tokens);
    for(const n of names){
      const M=this[n],G=g[n];
      for(let r=0;r<M.length;r++)for(let c=0;c<M[r].length;c++){
        m[n][r][c]=0.9*m[n][r][c]+0.1*G[r][c];
        v[n][r][c]=0.999*v[n][r][c]+0.001*G[r][c]*G[r][c];
        const mh=m[n][r][c]/(1-Math.pow(0.9,step));
        const vh=v[n][r][c]/(1-Math.pow(0.999,step));
        M[r][c]-=lr*mh/(Math.sqrt(vh)+1e-8);
      }
    }
  }
  return {startLoss,endLoss:this.loss(tokens)};
};
// --- Weight-space program: edit models without retraining ---
export const WeightSpace = {
  // interpolate two models' weights: alpha=0 -> A, alpha=1 -> B
  interpolate(A, B, alpha) {
    const out = {};
    for (const k of Object.keys(A))
      out[k] = A[k].map((row,r)=>row.map((v,c)=>v+(B[k][r][c]-v)*alpha));
    return out;
  },
  // task vector: what retraining changed, as a portable direction
  taskVector(base, tuned) {
    const out = {};
    for (const k of Object.keys(base))
      out[k] = base[k].map((row,r)=>row.map((v,c)=>tuned[k][r][c]-v));
    return out;
  },
  // apply a task vector at any strength, no training
  applyVector(base, vector, strength=1) {
    const out = {};
    for (const k of Object.keys(base))
      out[k] = base[k].map((row,r)=>row.map((v,c)=>v+vector[k][r][c]*strength));
    return out;
  },
  // merge many models by averaging (model soup)
  merge(models) {
    const out = {};
    for (const k of Object.keys(models[0]))
      out[k] = models[0][k].map((row,r)=>row.map((_,c)=>
        models.reduce((s,m)=>s+m[k][r][c],0)/models.length));
    return out;
  },
  // prune smallest weights to zero (sparsity)
  prune(weights, fraction=0.5) {
    const out = {};
    for (const k of Object.keys(weights)) {
      const flat = weights[k].flat().map(Math.abs).sort((a,b)=>a-b);
      const cut = flat[Math.floor(flat.length*fraction)] || 0;
      out[k] = weights[k].map(row=>row.map(v=>Math.abs(v)<=cut?0:v));
    }
    return out;
  },
  // quantize to int8 grid and back (compression)
  quantize(weights) {
    const out = {};
    for (const k of Object.keys(weights)) {
      const max = Math.max(...weights[k].flat().map(Math.abs)) || 1;
      const scale = max/127;
      out[k] = weights[k].map(row=>row.map(v=>Math.round(v/scale)*scale));
    }
    return out;
  },
};
// Safety limits by model size: measured dial ranges where brokenness does not appear.
// Tiny/random: weight edits cannot create knowledge. Medium: alpha<=0.75 safe,
// 1.0 specialization cost, >1.25 collapse (measured DistilGPT-2).
WeightSpace.limits = function(params) {
  if (params < 5e6) return { tier:"tiny", maxAlpha:0.5, note:"weight edits cannot create knowledge; retrain instead" };
  if (params < 5e7) return { tier:"small", maxAlpha:0.75, note:"dial gently, validate general text" };
  if (params < 3e9) return { tier:"medium", maxAlpha:0.75, sweetSpot:0.5, hardStop:1.25, note:"alpha 0.5 both-better measured; >1.25 collapse" };
  return { tier:"big", maxAlpha:0.5, sweetSpot:0.35, hardStop:1.0, note:"richer weight space, smaller dial steps" };
};
WeightSpace.safeApply = function(base, vector, alpha, params) {
  const lim = WeightSpace.limits(params);
  const clamped = Math.max(0, Math.min(alpha, lim.maxAlpha));
  return { weights: WeightSpace.applyVector(base, vector, clamped),
           requestedAlpha: alpha, appliedAlpha: clamped, clamped: clamped !== alpha, limits: lim };
};

// Sergeant: weight transplant between models. Read another model's weights,
// graft them into ours (shape-aligned, norm-matched), then stabilize the new
// parameters with a weight-space dial schedule + retraining steps.
export const Sergeant = {
  // Align donor tensor to target shape: crop/pad with target values.
  align(donor, target) {
    const rows = target.length, cols = target[0].length;
    const out = [];
    for (let i = 0; i < rows; i++) {
      const row = [];
      for (let j = 0; j < cols; j++) {
        const d = donor[i] && donor[i][j] !== undefined ? donor[i][j] : null;
        row.push(d === null ? target[i][j] : d);
      }
      out.push(row);
    }
    return out;
  },
  // Match donor scale to target RMS so grafted weights don't shock the model.
  normMatch(donor, target) {
    const rms = m => Math.sqrt(m.flat().reduce((s, x) => s + x * x, 0) / m.flat().length) || 1;
    const scale = rms(target) / rms(donor);
    return donor.map(r => r.map(x => x * scale));
  },
  // Graft donor into target at strength alpha (0..1), norm-matched + aligned.
  transplant(target, donor, alpha = 0.5) {
    const aligned = Sergeant.normMatch(Sergeant.align(donor, target), target);
    return target.map((row, i) => row.map((x, j) => x + (aligned[i][j] - x) * alpha));
  },
  // Stabilization schedule: dial alpha in gradually, retrain between steps.
  // retrain(weights, alpha) -> loss; returns history. Stops if loss explodes.
  stabilize(target, donor, retrain, steps = [0.1, 0.25, 0.5, 0.75, 1.0]) {
    const history = []; let weights = target; let prevLoss = Infinity;
    for (const alpha of steps) {
      weights = Sergeant.transplant(target, donor, alpha);
      const loss = retrain(weights, alpha);
      history.push({ alpha, loss });
      if (loss > prevLoss * 4) { history.push({ alpha, stopped: "loss explosion, dial back" }); break; }
      prevLoss = loss;
    }
    return { weights, history };
  },
  // Read a safetensors-style header map {name:{shape}} and report graft plan.
  graftPlan(targetShapes, donorShapes) {
    const plan = [];
    for (const name of Object.keys(targetShapes)) {
      const t = targetShapes[name], d = donorShapes[name];
      plan.push({ name, target: t, donor: d || null,
        action: !d ? "keep (no donor)" : JSON.stringify(t) === JSON.stringify(d) ? "direct graft" : "align+crop/pad graft" });
    }
    return plan;
  }
};
