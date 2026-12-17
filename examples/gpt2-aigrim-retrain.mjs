import fs from "fs";
import { TinyTransformer } from "../src/aigrim.js";
// Full AIGRIM: downloaded sshleifer/tiny-gpt2 weights loaded into AIGRIM TinyTransformer
const w = JSON.parse(fs.readFileSync("/home/hatch/workspace/slm/tiny_gpt2_aigrim_weights.json","utf8"));
const vocab = JSON.parse(fs.readFileSync("/home/hatch/workspace/slm/vocab.json","utf8"));
const tok = (word)=> vocab["\u0120"+word] ?? vocab[word];
const words="fate locked no the detention computer holds every dit golden elf machine remembers destiny".split(" ");
const ids=words.map(tok);
const sentences=[
"fate locked no the detention computer holds every dit",
"the golden elf machine remembers destiny fate locked",
"detention computer golden fate locked the machine holds",
"every dit fate locked detention destiny golden computer",
"the elf remembers fate the computer locked detention",
"golden machine destiny fate locked every dit holds"];
const trainIds=sentences.flatMap(s=>s.split(" ").map(tok));
const testIds="fate locked the detention computer golden fate".split(" ").map(tok);
const model=new TinyTransformer(50257,2,42);
model.emb=w.emb; model.Wq=w.Wq; model.Wk=w.Wk; model.Wv=w.Wv; model.Wo=w.Wo;
console.log("AIGRIM SLM before: test loss",model.loss(testIds),"test PPL",Math.exp(model.loss(testIds)));
const t0=performance.now();
const r=model.trainAdam(trainIds,60,0.05);
console.log("AIGRIM trainAdam:",r,"ms",(performance.now()-t0).toFixed(0));
console.log("AIGRIM SLM after: test loss",model.loss(testIds),"test PPL",Math.exp(model.loss(testIds)));
// Use the retrained model: greedy generation over full vocab
const invVocab=Object.fromEntries(Object.entries(vocab).map(([k,v])=>[v,k.replace("\u0120"," ")]));
function generate(prompt,n=12){
  let toks=prompt.split(" ").map(tok);
  for(let i=0;i<n;i++){
    const probs=model.forward(toks); const last=probs[probs.length-1];
    toks.push(last.indexOf(Math.max(...last)));
  }
  return toks.map(t=>invVocab[t]||"?").join("");
}
console.log("generate 'fate locked':",generate("fate locked"));
console.log("generate 'the detention computer':",generate("the detention computer"));
console.log("generate 'golden elf':",generate("golden elf"));
fs.writeFileSync("/home/hatch/workspace/your_files/aigrim-5000x-model.json",JSON.stringify({emb:model.emb,Wq:model.Wq,Wk:model.Wk,Wv:model.Wv,Wo:model.Wo}));
console.log("saved retrained model weights");
