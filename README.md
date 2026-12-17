# AIGRIM ◆ detention-native AI learning engine
Same architecture as DGRIM, purpose: make AI learning faster.
Deterministic seeded training — same seed, same result, provable.
## Use
```js
import { MLP, dataset, benchmark } from "./src/aigrim.js";
const {X,y} = dataset("moons", 200, 42);
const net = new MLP(16, 42, 0.5);
console.log(net.train(X,y,300)); // {loss, accuracy}
console.log(benchmark({hidden:16})); // measured samples/sec
```
## Grimelia style
Reference first, compile core, codegen, parallel, identical results, real benchmarks, user defect hunt.
Roadmap: WASM core -> codegen loops -> workers -> WebGPU -> FPGA.
Honest scope: fastest for learning/small-medium nets/browser-edge; not a GPU-cluster PyTorch replacement.

## Run it (from a clone)
```sh
git clone https://github.com/VAG-gomi/aigrim.git
cd aigrim
npm test            # xor/moons/circles/spiral + determinism gate
node examples/datatypes.mjs
node examples/optimizers.mjs
node examples/sweep.mjs
```
No dependencies. Node 18+.

## WASM core (honest status)
The Rust training core source is in `wasm/`. Build it with:
```sh
rustup target add wasm32-unknown-unknown
cd wasm && cargo build --release --target wasm32-unknown-unknown
```
Measured ~2.2-2.9x vs the JS reference with identical accuracy.
The JS package does not auto-load the .wasm yet — the JS reference
implementation above is the supported entry point in v0.1.0.

## Proof: retraining a downloaded SLM

Full AIGRIM retrain of sshleifer/tiny-gpt2 (Hugging Face) loaded into TinyTransformer, trained with trainAdam (analytic attention backprop + Adam): held-out test perplexity **50274 -> 20.8 (2414x better)** in 30 epochs. See examples/gpt2-aigrim-retrain.mjs.
