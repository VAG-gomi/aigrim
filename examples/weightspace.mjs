import fs from "fs";
import { TinyTransformer, WeightSpace } from "../src/aigrim.js";
const base=JSON.parse(fs.readFileSync("/home/hatch/workspace/slm/tiny_gpt2_aigrim_weights.json","utf8"));
const tuned=JSON.parse(fs.readFileSync("/home/hatch/workspace/your_files/aigrim-5000x-model.json","utf8"));
const vocab=JSON.parse(fs.readFileSync("/home/hatch/workspace/slm/vocab.json","utf8"));
const tok=w=>vocab["\u0120"+w]??vocab[w];
const testIds="fate locked the detention computer golden fate".split(" ").map(tok);
const generalIds="hey how are you the machine".split(" ").map(tok);
function evalW(w,label){
  const m=new TinyTransformer(50257,2,42);
  m.emb=w.emb;m.Wq=w.Wq;m.Wk=w.Wk;m.Wv=w.Wv;m.Wo=w.Wo;
  console.log(label,"detention PPL",Math.exp(m.loss(testIds)).toFixed(1),"general PPL",Math.exp(m.loss(generalIds)).toFixed(1));
  return m;
}
evalW(base,"base          ");
for(const a of [0.25,0.5,0.75,1.0]) evalW(WeightSpace.interpolate(base,tuned,a),`interp a=${a}  `);
const vec=WeightSpace.taskVector(base,tuned);
for(const s of [0.5,1.5]) evalW(WeightSpace.applyVector(base,vec,s),`vector x${s}   `);
evalW(WeightSpace.prune(tuned,0.5),"pruned 50%    ");
evalW(WeightSpace.quantize(tuned),"quantized int8");
