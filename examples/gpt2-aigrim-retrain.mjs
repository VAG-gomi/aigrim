import fs from "fs";
import { TinyTransformer } from "../src/aigrim.js";
// Full AIGRIM: downloaded sshleifer/tiny-gpt2 weights loaded into AIGRIM TinyTransformer
const w = JSON.parse(fs.readFileSync("/home/hatch/workspace/slm/tiny_gpt2_aigrim_weights.json","utf8"));
const vocab = JSON.parse(fs.readFileSync("/home/hatch/workspace/slm/vocab.json","utf8"));
const tok = (word)=> vocab["\u0120"+word] ?? vocab[word];
const words="fate locked no the detention computer holds every dit golden elf machine remembers destiny".split(" ");
const ids=words.map(tok);
const trainIds=[...ids,...ids];
const testIds="fate locked the detention computer golden fate".split(" ").map(tok);
const model=new TinyTransformer(50257,2,42);
model.emb=w.emb; model.Wq=w.Wq; model.Wk=w.Wk; model.Wv=w.Wv; model.Wo=w.Wo;
console.log("AIGRIM SLM before: test loss",model.loss(testIds),"test PPL",Math.exp(model.loss(testIds)));
const t0=performance.now();
const r=model.trainAnalytic(trainIds,30,2.0);
console.log("AIGRIM trainAnalytic:",r,"ms",(performance.now()-t0).toFixed(0));
console.log("AIGRIM SLM after: test loss",model.loss(testIds),"test PPL",Math.exp(model.loss(testIds)));
