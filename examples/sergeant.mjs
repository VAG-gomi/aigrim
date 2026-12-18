import { sergeant, graftPlan } from "../src/sergeant.js";
const host = [[1,0],[0,1]], donor = [[2,2,2],[2,2,2],[2,2,2]];
console.log(graftPlan({w:[2,2]},{w:[3,3]}));
const r = sergeant({ target: host, donor,
  retrain: w => Math.abs(w[0][0]-1.4),
  evaluate: w => Math.abs(w[0][0]-1.4) + Math.abs(w[0][1]-0.4) });
console.log(r.history); console.log(r.verdict);
