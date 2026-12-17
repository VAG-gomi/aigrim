import { attention, TinyTransformer } from "../src/aigrim.js";
// Attention: query matching first key attends to first value
const out = attention([[1,0]], [[1,0],[0,1]], [[10,0],[0,20]]);
console.log("attention out", out[0].map(v=>v.toFixed(2)));
const vocab = "fate locked".split("");
const chars=[...new Set(vocab)], id=new Map(chars.map((c,i)=>[c,i]));
const tokens=vocab.map(c=>id.get(c));
const model=new TinyTransformer(chars.length,16,42);
const model2=new TinyTransformer(chars.length,16,42);
console.log("tiny transformer loss", model.loss(tokens).toFixed(4), "deterministic:", model.loss(tokens)===model2.loss(tokens));
const probs=model.forward(tokens);
console.log("next-char probs sum", probs[0].reduce((a,b)=>a+b,0).toFixed(6));
const trained = new TinyTransformer(chars.length,16,42);
console.log("transformer train", trained.train(tokens, 300, 0.5));
const full = new TinyTransformer(chars.length, 8, 42);
console.log("transformer full train", full.trainFull(tokens, 40, 0.5));
const analytic = new TinyTransformer(chars.length, 8, 42);
console.log("transformer analytic train", analytic.trainAnalytic(tokens, 200, 0.5));
