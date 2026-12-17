import { shapeDataset, cnnFeatures, MLP } from "../src/aigrim.js";
const {X,y} = shapeDataset(200,42);
const F = X.map(cnnFeatures);
const scale = Math.max(...F.flat());
const Fn = F.map(f=>f.map(v=>v/scale));
console.log("cnn shapes", new MLP(8,42,0.5).train(Fn,y,200));
console.log("feature sample h-bar", F[0].map(v=>v.toFixed(1)), "v-bar", F[1].map(v=>v.toFixed(1)));
