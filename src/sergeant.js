// Sergeant — AIGRIM's one job: read another model's weights, graft them
// into a host model, stabilize the new parameters with weight-space dial
// + retraining, and prove the result on held-out evaluation.
//
// Rules learned the hard way (defect hunt, 2026-12-18):
// 1. The host at alpha=0 is always evaluated. If every graft is worse on
//    held-out, the verdict is "keep host" — Sergeant never forces a graft.
// 2. Retraining accumulates: each dial step starts from the previous
//    stabilized weights, not from a fresh transplant of the original host.
// 3. Cells with no donor counterpart (crop/pad region) stay exactly at
//    host values; norm-matching only scales the donor overlap region.
// 4. 1D tensors (biases, norm gains) graft the same as 2D matrices.
const clone = m => m.map(r => Array.isArray(r) ? [...r] : r);
const is1D = m => m.length === 0 || typeof m[0] === "number";
function checkAlpha(alpha) {
  if (!Number.isFinite(alpha) || alpha < 0 || alpha > 1)
    throw new RangeError(`alpha must be in [0,1], got ${alpha}`);
}
// Donor value at target position, or undefined when donor has no such cell.
function donorAt(donor, i, j) {
  if (j === undefined) return donor[i];
  return donor[i] && donor[i][j] !== undefined ? donor[i][j] : undefined;
}
export function align(donor, target) {
  if (is1D(target)) return target.map((x, i) => donor[i] !== undefined ? donor[i] : x);
  return target.map((row, i) => row.map((x, j) => {
    const d = donorAt(donor, i, j);
    return d !== undefined ? d : x;
  }));
}
export function rms(m) {
  const flat = m.flat();
  return Math.sqrt(flat.reduce((s, x) => s + x * x, 0) / flat.length) || 1;
}
export function normMatch(donor, target) {
  const rt=rms(target); const scale = rt===0 ? 1 : rt / rms(donor);
  return is1D(donor) ? donor.map(x => x * scale)
                     : donor.map(r => r.map(x => x * scale));
}
// The fixed graft destination: donor overlap norm-matched to the host's
// overlap RMS, padded cells exactly host. Dialling toward this fixed
// target means alpha is exact: no retraining => (1-alpha)*host + alpha*donor.
export function graftTarget(target, donor) {
  let dSq = 0, tSq = 0, n = 0;
  const each = (fn) => is1D(target)
    ? target.forEach((x, i) => fn(x, donor[i], i))
    : target.forEach((row, i) => row.forEach((x, j) => fn(x, donorAt(donor, i, j), i, j)));
  each((x, d) => { if (d !== undefined) { dSq += d * d; tSq += x * x; n++; } });
  const scale = n && dSq > 0 && tSq > 0 ? Math.sqrt(tSq / n) / Math.sqrt(dSq / n) : 1;
  if (is1D(target))
    return target.map((x, i) => donor[i] !== undefined ? donor[i] * scale : x);
  return target.map((row, i) => row.map((x, j) => {
    const d = donorAt(donor, i, j);
    return d !== undefined ? d * scale : x;
  }));
}
export function transplant(target, donor, alpha = 0.5) {
  checkAlpha(alpha);
  const dest = graftTarget(target, donor);
  if (is1D(target)) return target.map((x, i) => x + (dest[i] - x) * alpha);
  return target.map((row, i) => row.map((x, j) => x + (dest[i][j] - x) * alpha));
}
export function graftPlan(targetShapes, donorShapes) {
  const plan = Object.keys(targetShapes).map(name => {
    const t = targetShapes[name], d = donorShapes[name] || null;
    const entry = { name, target: t, donor: d,
      action: !d ? "keep" : JSON.stringify(t) === JSON.stringify(d) ? "direct" : "align" };
    if (d && t.length === 2 && d.length === 2 && t[0] === d[1] && t[1] === d[0] && t[0] !== t[1])
      entry.note = "donor shape is transposed vs host; align crops/pads, it does not transpose — verify layout before grafting";
    return entry;
  });
  for (const name of Object.keys(donorShapes))
    if (!(name in targetShapes))
      plan.push({ name, target: null, donor: donorShapes[name], action: "ignore (no host tensor)" });
  return plan;
}
// retrain(weights, alpha) may: return a loss number (weights mutated in
// place), return {weights, loss}, or return new weights. All accumulate.
function applyRetrain(retrain, weights, alpha) {
  const out = retrain(weights, alpha);
  if (typeof out === "number") return { weights, trainLoss: out };
  if (Array.isArray(out)) return { weights: out, trainLoss: null };
  if (out && Array.isArray(out.weights))
    return { weights: out.weights, trainLoss: out.loss ?? out.trainLoss ?? null };
  return { weights, trainLoss: null };
}
function dialSteps(steps) {
  const s = [...new Set(steps)].sort((a, b) => a - b);
  s.forEach(checkAlpha);
  return s.filter(a => a > 0);
}
// Move from prevAlpha to alpha toward the fixed graft destination, so the
// cumulative donor fraction is exactly alpha before retraining.
function dial(weights, dest, prevAlpha, alpha) {
  const f = (alpha - prevAlpha) / (1 - prevAlpha);
  if (is1D(weights)) return weights.map((x, i) => x + (dest[i] - x) * f);
  return weights.map((row, i) => row.map((x, j) => x + (dest[i][j] - x) * f));
}
// Stabilization schedule without held-out selection (legacy API):
// dial gradually, retrain between steps, retraining accumulates.
export function stabilize(target, donor, retrain, steps = [0.1, 0.25, 0.5, 0.75, 1.0]) {
  const dest = graftTarget(target, donor);
  const history = []; let weights = clone(target); let prevAlpha = 0; let prevLoss = Infinity;
  for (const alpha of dialSteps(steps)) {
    weights = dial(weights, dest, prevAlpha, alpha);
    const r = applyRetrain(retrain, weights, alpha);
    weights = r.weights;
    history.push({ alpha, loss: r.trainLoss });
    if (r.trainLoss !== null && r.trainLoss > prevLoss * 4) {
      history.push({ alpha, stopped: "loss explosion, dial back" }); break;
    }
    if (r.trainLoss !== null) prevLoss = r.trainLoss;
    prevAlpha = alpha;
  }
  return { weights, history };
}
// Full Sergeant pipeline: plan -> host baseline -> gradual dial ->
// accumulated retraining -> held-out verdict (keep host if graft loses).
export function sergeant({ target, donor, retrain, evaluate, steps = [0.1, 0.25, 0.5, 0.75, 1.0] }) {
  const dest = graftTarget(target, donor);
  const history = [];
  let weights = clone(target);
  const hostHeldOut = evaluate(clone(target), 0);
  history.push({ alpha: 0, trainLoss: null, heldOut: hostHeldOut });
  let best = { alpha: 0, weights: clone(target), heldOut: hostHeldOut };
  let prevAlpha = 0, prev = hostHeldOut;
  for (const alpha of dialSteps(steps)) {
    weights = dial(weights, dest, prevAlpha, alpha);
    const r = applyRetrain(retrain, weights, alpha);
    weights = r.weights;
    const heldOut = evaluate(weights, alpha);
    history.push({ alpha, trainLoss: r.trainLoss, heldOut });
    if (heldOut < best.heldOut) best = { alpha, weights: clone(weights), heldOut };
    if (heldOut > prev * 4 && heldOut > best.heldOut) {
      history.push({ alpha, stopped: "held-out explosion" }); break;
    }
    prev = heldOut; prevAlpha = alpha;
  }
  return { best, history, verdict: best.alpha === 0 ? "keep host" : `graft at alpha ${best.alpha}` };
}
export const Sergeant = { align, rms, normMatch, graftTarget, transplant, graftPlan, stabilize, sergeant };
export default Sergeant;

// Combined: artificial hand-coded parameters as the donor.
// Human guidance creates the donor weights; Sergeant grafts + stabilizes.
import { Artificial } from "./artificial.js";
export function artificialDonor(kind, spec) {
  if (kind === "identity") return Artificial.identity(spec.n, spec.perm);
  if (kind === "addition") return Artificial.additionTable(spec.max);
  if (kind === "semantic") return Artificial.semanticEmbedding(spec.words, spec.axes);
  if (kind === "synthesize") return [Artificial.synthesize(spec.samples)];
  throw new Error("unknown artificial donor kind: " + kind);
}
export function sergeantArtificial({ target, kind, spec, retrain, evaluate, steps }) {
  const donor = artificialDonor(kind, spec);
  return sergeant({ target, donor, retrain, evaluate, steps });
}
