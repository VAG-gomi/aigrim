# AIGRIM API

All entry points ship TypeScript declarations. Import from `aigrim` for the
core engine, or the subpaths `aigrim/sergeant`, `aigrim/artificial`,
`aigrim/lora`, `aigrim/webgpu`, `aigrim/sweep`.

## Core (`aigrim`, src/aigrim.js)
- `rng(seed)` deterministic seeded RNG
- `dataset(name,n,seed)` xor|moons|circles|spiral; `blobs(classes,n,seed)`
- `new MLP(hidden,seed,lr)` / `DeepMLP` / `AdamMLP`:
  forward(x), trainEpoch(X,y), accuracy(X,y), train(X,y,epochs) -> {loss,accuracy}
- `new SoftmaxMLP(classes,hidden,seed,lr)` multi-class, forward -> {h,p[]}
- `new Regressor(hidden,seed,lr)` predict(x), train(X,y,epochs) -> {mse}
- `tokenize(text)`; `new BigramLM().train(text).generate(start,max)`
- `benchmark({hidden,samples,epochs,seed})` -> {ms,samplesPerSec,loss,accuracy,...}
- `epochsToAccuracy(makeNet,X,y,target,maxEpochs)` -> {epochs,accuracy}

## Transformer + CNN (src/aigrim.js)
- `softmaxVec(v)`, `attention(Q,K,V)` scaled dot-product
- `new TinyTransformer(vocabSize,dModel,seed)`:
  forward(tokens) -> probs, loss(tokens),
  train / trainFull (numerical grads) / trainAnalytic / trainAdam
  -> {startLoss,endLoss} (trainFull also {params})
- `analyticGrads(model,tokens)` -> {emb,Wq,Wk,Wv,Wo} gradient-checked
- `conv2d(img,kernel)` ReLU, `maxPool(img,size)`,
  `shapeDataset(n,seed)`, `cnnFeatures(img)` -> [hEdge,vEdge]

## WeightSpace (src/aigrim.js)
Edit models without retraining; weights are `{name: number[][]}`.
- `WeightSpace.interpolate(A,B,alpha)`, `taskVector(base,tuned)`,
  `applyVector(base,vector,strength)`, `merge(models)` (model soup),
  `prune(weights,fraction)`, `quantize(weights)` int8 grid
- `WeightSpace.limits(params)` -> {tier,maxAlpha,sweetSpot?,hardStop?,note}
  tiny (<5M) maxAlpha 0.5, small (<50M) 0.75,
  medium (50M-3B) sweetSpot 0.15 maxAlpha 0.2 hardStop 0.5
  (model-dependent, conservative; measure per model),
  big (>3B) sweetSpot 0.35 maxAlpha 0.5 hardStop 1.0
- `WeightSpace.safeApply(base,vector,alpha,params)` clamps alpha to limits
  -> {weights,requestedAlpha,appliedAlpha,clamped,limits}

## Sergeant (`aigrim/sergeant`, src/sergeant.js)
Graft another model's weights into a host, stabilize, prove held-out.
Host at alpha=0 is always evaluated; if every graft loses, verdict is
"keep host" — Sergeant never forces a graft. Tensors are 1D or 2D arrays.
- `align(donor,target)` crop/pad, padded cells stay host
- `rms(m)`, `normMatch(donor,target)`, `graftTarget(target,donor)`
- `transplant(target,donor,alpha)` alpha in [0,1]
- `graftPlan(targetShapes,donorShapes)` -> direct|align|keep|ignore entries,
  transposed-shape warning included
- `stabilize(target,donor,retrain,steps)` gradual dial, retraining accumulates
- `sergeant({target,donor,retrain,evaluate,steps})`
  -> {best:{alpha,weights,heldOut},history,verdict}
- `Sergeant` object bundles the above; also re-exported from `aigrim`
- `artificialDonor(kind,spec)` kind identity|addition|semantic|synthesize
- `sergeantArtificial({target,kind,spec,retrain,evaluate,steps})`

## ArtificialParameters (`aigrim/artificial`, src/artificial.js)
Hand-coded parameters, not learned. Judge on paraphrases containing none
of the hand-picked words; vocabulary donors leak.
- `Artificial.identity(n,perm)`, `additionTable(max)`,
  `logicGate(name)` / `runGate(name,a,b)` AND|OR|NAND|NOR|NOT exact,
  `semanticEmbedding(words,axes)`, `synthesize(samples)` exact least squares

## LoRA (`aigrim/lora`, src/lora.js)
Low-rank adapters for attention/MLP matrices; B starts zero, host unchanged.
- `loraInit(rows,cols,rank,seed)` -> {A,B,rank,alpha}
- `loraDelta(adapter)` -> (alpha/rank) * B @ A
- `loraMerge(W,adapter)` -> W + delta

## Parallel + GPU
- `sweep(configs,workers)` from `aigrim/sweep` (src/sweep.mjs) — parallel
  experiments, deterministic merge by index -> [{index,config,loss,accuracy,ms}]
- `matmul(a,b,M,K,N)` from `aigrim/webgpu` (src/webgpu.js) — WebGPU with
  identical CPU fallback -> {result,device}; also `matmulCPU`, `matmulGPU`,
  `WGSL_MATMUL`
