import { MLP, dataset, benchmark } from "../src/aigrim.js";
import assert from "assert";
for (const name of ["xor","moons","circles","spiral"]) {
  const {X,y} = dataset(name, 200, 42);
  const net = new MLP(name==="spiral"?32:16, 42, 0.5);
  const r = net.train(X,y,name==="spiral"?800:300);
  console.log(name, "acc", r.accuracy.toFixed(3), "loss", r.loss.toFixed(4));
  assert(r.accuracy > (name==="spiral"?0.65:0.9), name+" accuracy");
}
// Determinism: same seed identical
const a = new MLP(8,7).train(dataset("xor",100,7).X, dataset("xor",100,7).y, 50);
const b = new MLP(8,7).train(dataset("xor",100,7).X, dataset("xor",100,7).y, 50);
assert.strictEqual(a.loss, b.loss); console.log("determinism OK", a.loss);
console.log("benchmark", benchmark({hidden:16}));
console.log("ALL TESTS PASS");
