import assert from "assert";
import { sergeant, transplant, graftPlan, Sergeant } from "../src/sergeant.js";
import { Sergeant as SergeantFromMain } from "../src/aigrim.js";
assert.strictEqual(Sergeant, SergeantFromMain, "one Sergeant implementation, no drift");

// 1. Harmful donor: host is perfect, Sergeant must keep host, not force graft.
let r = sergeant({ target: [[0]], donor: [[10]], retrain: () => 0,
  evaluate: w => Math.abs(w[0][0]) });
assert.strictEqual(r.verdict, "keep host");
assert.strictEqual(r.best.alpha, 0);
assert.strictEqual(r.history[0].alpha, 0, "host baseline evaluated");

// 2. Retraining accumulates: retrain repairs weights to 0; next dial step
//    must start from repaired weights, not a fresh graft of the host.
const seen = [];
r = sergeant({ target: [[0]], donor: [[10]], steps: [0.5, 1.0],
  retrain: w => { seen.push(w[0][0]); w[0][0] = 0; return 0; },
  evaluate: w => Math.abs(w[0][0]) });
// graftTarget norm-matches donor 10 to host RMS 0 -> destination 0... use
// non-zero host for a meaningful dial check instead:
assert.strictEqual(seen.length, 2);
const seen2 = [];
r = sergeant({ target: [[2]], donor: [[4]], steps: [0.5, 1.0],
  retrain: w => { seen2.push(w[0][0]); w[0][0] = 2; return 0; },
  evaluate: () => 1 });
// destination = 4 scaled by host/donor RMS = 2, dial stays 2; retrain sees 2,2
assert.deepStrictEqual(seen2, [2, 2]);
const seen3 = [];
r = sergeant({ target: [[1, 0]], donor: [[0, 1]], steps: [0.5, 1.0],
  retrain: w => { seen3.push([...w[0]]); w[0] = [1, 0]; return 0; },
  evaluate: () => 1 });
// step1 dial to alpha .5: [0.5,0.5]; retrain repairs to [1,0];
// step2 dials repaired weights toward destination [0,1] fully: [0,1]
assert.deepStrictEqual(seen3, [[0.5, 0.5], [0, 1]]);

// 3. 1D bias/norm tensors graft without crashing.
assert.deepStrictEqual(transplant([1, 3], [3, 1], 0.5), [2, 2]);

// 4. Padded cells (no donor) stay exactly at host, even at alpha=1.
const out = transplant([[1, 1], [1, 5]], [[2]], 1);
assert.strictEqual(out[1][1], 5);
assert.strictEqual(out[0][1], 1);
assert.strictEqual(out[1][0], 1);

// 5. Alpha is exact without retraining; invalid alpha rejected.
assert.deepStrictEqual(transplant([[1, 0]], [[0, 1]], 0.25), [[0.75, 0.25]]);
assert.throws(() => transplant([[1]], [[1]], 1.5), RangeError);

// 6. Best snapshot is a copy: later retrain mutation cannot corrupt it.
r = sergeant({ target: [[1, 0]], donor: [[0, 1]], steps: [0.5, 1.0],
  retrain: w => 0, evaluate: w => Math.abs(w[0][0] - 0.5) });
assert.strictEqual(r.best.alpha, 0.5);
assert.deepStrictEqual(r.best.weights, [[0.5, 0.5]]);

// 7. graftPlan reports donor-only tensors and transposed shapes honestly.
const plan = graftPlan({ w: [2, 3] }, { w: [3, 2], extra: [4] });
assert.match(plan[0].note, /transposed/);
assert.strictEqual(plan[1].action, "ignore (no host tensor)");

console.log("SERGEANT TESTS PASS");
