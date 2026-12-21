// Cross-architecture donor graft proof, held-out verdict ◆
// Donor: DeepMLP(32) two hidden layers. Host: MLP(16) one hidden layer.
// Different depth + width = cross-architecture. Host gets only 40 labeled
// examples; alpha is chosen on validation, test is opened once at the end.
// Arms: host-only, naive graft, aligned graft (diverse donor rows,
// host-scale norms), random donor, shuffled donor entries (controls),
// distillation stabilize (teacher soft targets on unlabeled inputs),
// random-teacher control.
// Pass bar written before scoring: an arm must beat host-only AND both
// controls on mean test accuracy to count as proven transfer.
import { MLP, DeepMLP, dataset, rng } from "../src/aigrim.js";
import { transplant, graftPlan } from "../src/sergeant.js";

function loss(net, D) {
  let l = 0;
  for (let i = 0; i < D.X.length; i++) {
    const p = net.forward(D.X[i]).p;
    l += -(D.y[i] * Math.log(p + 1e-9) + (1 - D.y[i]) * Math.log(1 - p + 1e-9));
  }
  return l / D.X.length;
}
function trainSoft(host, X, targets, epochs) {
  for (let e = 0; e < epochs; e++)
    for (let n = 0; n < X.length; n++) {
      const { h, p } = host.forward(X[n]);
      const d = p - targets[n];
      const gW2 = h.map(v => d * v);
      for (let i = 0; i < host.h; i++) {
        const dh = d * host.W2[i] * (1 - h[i] * h[i]);
        host.W1[i][0] -= host.lr * dh * X[n][0];
        host.W1[i][1] -= host.lr * dh * X[n][1];
        host.b1[i] -= host.lr * dh;
        host.W2[i] -= host.lr * gW2[i];
      }
      host.b2 -= host.lr * d;
    }
}
function aligned(dW1, dB1, rows, targetNorm = 1.0) {
  const norm = r => Math.hypot(r[0], r[1]) || 1e-9;
  const unit = dW1.map(r => [r[0] / norm(r), r[1] / norm(r)]);
  const picked = [dW1.map((r, i) => i).sort((a, b) => norm(dW1[b]) - norm(dW1[a]))[0]];
  while (picked.length < rows) {
    let best = -1, bestScore = -1;
    for (let i = 0; i < dW1.length; i++) {
      if (picked.includes(i)) continue;
      const minDist = Math.min(...picked.map(j =>
        1 - Math.abs(unit[i][0] * unit[j][0] + unit[i][1] * unit[j][1])));
      if (minDist > bestScore) { bestScore = minDist; best = i; }
    }
    picked.push(best);
  }
  return {
    W1: picked.map(i => [unit[i][0] * targetNorm, unit[i][1] * targetNorm]),
    b1: picked.map(i => dB1[i] * targetNorm / norm(dW1[i])),
  };
}

console.log("graft plan:", JSON.stringify(graftPlan({ W1: [16, 2] }, { W1: [32, 2] })));
for (const task of ["circles", "spiral"]) {
  const rows = [];
  for (const s of [1, 2, 3, 4, 5]) {
    const donorData = dataset(task, 600, 1000 + s);
    const donor = new DeepMLP(32, s, 0.1);
    donor.train(donorData.X, donorData.y, task === "spiral" ? 500 : 200);
    const hostAll = dataset(task, 540, 2000 + s);
    const train = { X: hostAll.X.slice(0, 40), y: hostAll.y.slice(0, 40) };
    const val = { X: hostAll.X.slice(40, 240), y: hostAll.y.slice(40, 240) };
    const test = { X: hostAll.X.slice(240), y: hostAll.y.slice(240) };
    const transferX = dataset(task, 400, 3000 + s).X; // labels never used
    function arm(dW1, dB1, teacher = null) {
      let best = null;
      for (const alpha of [0, 0.25, 0.5, 0.75, 1.0]) {
        const host = new MLP(16, s + 100, 0.5);
        if (dW1) {
          host.W1 = transplant(host.W1, dW1, alpha);
          host.b1 = transplant(host.b1, dB1, alpha);
        }
        if (teacher) trainSoft(host, transferX, transferX.map(x => teacher.forward(x).p), 200);
        host.train(train.X, train.y, 200);
        const vl = loss(host, val);
        if (!best || vl < best.vl) best = { alpha, vl, host };
        if (!dW1 && !teacher) break; // host-only: alpha 0 only
      }
      return { alpha: best.alpha, testAcc: best.host.accuracy(test.X, test.y), testLoss: loss(best.host, test) };
    }
    const al = aligned(donor.W1, donor.b1, 16);
    const rnd = new DeepMLP(32, s + 500, 0.1);
    const flat = donor.W1.flat(); const rr = rng(s + 900);
    for (let i = flat.length - 1; i > 0; i--) { const j = Math.floor(rr() * (i + 1)); [flat[i], flat[j]] = [flat[j], flat[i]]; }
    const shuf = Array.from({ length: 32 }, (_, i) => [flat[2 * i], flat[2 * i + 1]]);
    rows.push({
      donorAcc: donor.accuracy(test.X, test.y),
      hostOnly: arm(null, null),
      graft: arm(donor.W1, donor.b1),
      aligned: arm(al.W1, al.b1),
      random: arm(rnd.W1, rnd.b1),
      shuffled: arm(shuf, donor.b1),
      distill: arm(donor.W1, donor.b1, donor),
      randomTeacher: arm(rnd.W1, rnd.b1, rnd),
    });
  }
  const mean = (k, f) => rows.reduce((a, x) => a + f(x[k]), 0) / rows.length;
  console.log(`\n${task} (5 seeds, donor test acc ${(rows.reduce((a, x) => a + x.donorAcc, 0) / 5).toFixed(3)})`);
  for (const k of ["hostOnly", "graft", "aligned", "random", "shuffled", "distill", "randomTeacher"])
    console.log(`  ${k.padEnd(14)} testAcc ${mean(k, x => x.testAcc).toFixed(3)}  testLoss ${mean(k, x => x.testLoss).toFixed(3)}  alphas ${rows.map(x => x[k].alpha).join(",")}`);
}
console.log("\nVerdict rule: beat host-only AND controls on mean test accuracy, or not proven.");
