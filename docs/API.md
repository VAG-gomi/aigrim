# AIGRIM API
- `dataset(name,n,seed)` xor|moons|circles|spiral; `blobs(classes,n,seed)`
- `new MLP(hidden,seed,lr)` / `DeepMLP` / `AdamMLP`: train(X,y,epochs) -> {loss,accuracy}
- `new SoftmaxMLP(classes,hidden,seed,lr)` multi-class
- `new Regressor(hidden,seed,lr)` predict(x)
- `new BigramLM().train(text).generate()`
- `benchmark({hidden,samples,epochs})` measured samples/sec
- `sweep(configs,workers)` from src/sweep.mjs — parallel experiments, deterministic merge
- `matmul(a,b,M,K,N)` from src/webgpu.js — WebGPU with CPU fallback
