// Sergeant — AIGRIM's one job: read another model's weights, graft them
// into a host model, stabilize the new parameters with weight-space dial
// + retraining, and prove the result on held-out evaluation.
export function align(donor, target) {
  return target.map((row, i) => row.map((x, j) =>
    donor[i] && donor[i][j] !== undefined ? donor[i][j] : x));
}
export function rms(m) {
  const flat = m.flat();
  return Math.sqrt(flat.reduce((s, x) => s + x * x, 0) / flat.length) || 1;
}
export function normMatch(donor, target) {
  const scale = rms(target) / rms(donor);
  return donor.map(r => r.map(x => x * scale));
}
export function transplant(target, donor, alpha = 0.5) {
  const aligned = normMatch(align(donor, target), target);
  return target.map((row, i) => row.map((x, j) => x + (aligned[i][j] - x) * alpha));
}
export function graftPlan(targetShapes, donorShapes) {
  return Object.keys(targetShapes).map(name => {
    const t = targetShapes[name], d = donorShapes[name] || null;
    return { name, target: t, donor: d,
      action: !d ? "keep" : JSON.stringify(t) === JSON.stringify(d) ? "direct" : "align" };
  });
}
// Full Sergeant pipeline: plan -> gradual dial -> retrain -> held-out verdict.
export function sergeant({ target, donor, retrain, evaluate, steps = [0.1, 0.25, 0.5, 0.75, 1.0] }) {
  const history = []; let weights = target; let prev = Infinity; let best = null;
  for (const alpha of steps) {
    weights = transplant(target, donor, alpha);
    const trainLoss = retrain(weights, alpha);
    const heldOut = evaluate(weights, alpha);
    history.push({ alpha, trainLoss, heldOut });
    if (!best || heldOut < best.heldOut) best = { alpha, weights, heldOut };
    if (heldOut > prev * 4) { history.push({ alpha, stopped: "held-out explosion" }); break; }
    prev = heldOut;
  }
  return { best, history, verdict: best.alpha === 0 ? "keep host" : `graft at alpha ${best.alpha}` };
}
export default { align, rms, normMatch, transplant, graftPlan, sergeant };
