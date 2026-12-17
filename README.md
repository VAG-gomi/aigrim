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
