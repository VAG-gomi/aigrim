import { TinyTransformer, BigramLM } from "../src/aigrim.js";
// Small LM corpus: detention world text, split train/test
const corpus = "fate locked no rerolls the detention computer holds every dit fate locked grimelia aure golden elf deterministic fate no rerolls the machine remembers fate locked detention is destiny grimelia locks fate golden computer deterministic detention fate locked no rerolls ";
const trainText = corpus.repeat(3);
const testText = "fate locked no rerolls the detention computer grimelia golden fate";
const chars=[...new Set(trainText+testText)];
const id=new Map(chars.map((c,i)=>[c,i]));
const trainTokens=[...trainText].map(c=>id.get(c));
const testTokens=[...testText].map(c=>id.get(c));
// Score = perplexity on held-out test text (lower better)
function perplexity(model,tokens){ return Math.exp(model.loss(tokens)); }
// Bigram baseline
const bigram=new BigramLM().train(trainText);
console.log("bigram generates:", bigram.generate("fate",12));
// TinyTransformer SLM before/after retraining with AIGRIM analytic backprop
const slm=new TinyTransformer(chars.length,16,42);
const before={trainLoss:slm.loss(trainTokens),testLoss:slm.loss(testTokens),testPPL:perplexity(slm,testTokens)};
console.log("SLM before retrain:",before);
const t0=performance.now();
// train in chunks over windows
for(let epoch=0;epoch<120;epoch++){
  for(let i=0;i+32<trainTokens.length;i+=16){
    slm.trainAnalytic(trainTokens.slice(i,i+32),1,0.3);
  }
}
const ms=performance.now()-t0;
const after={trainLoss:slm.loss(trainTokens),testLoss:slm.loss(testTokens),testPPL:perplexity(slm,testTokens)};
console.log("SLM after AIGRIM retrain:",after,"time ms",ms.toFixed(0));
console.log(`Test perplexity ${before.testPPL.toFixed(2)} -> ${after.testPPL.toFixed(2)} (${(before.testPPL/after.testPPL).toFixed(1)}x better)`);
// Generate from SLM greedily
function generate(model,prompt,n=30){
  let toks=[...prompt].map(c=>id.get(c));
  for(let i=0;i<n;i++){
    const probs=model.forward(toks);
    const last=probs[probs.length-1];
    toks.push(last.indexOf(Math.max(...last)));
  }
  return toks.map(t=>chars[t]).join("");
}
console.log("SLM generates:",generate(slm,"fate "));
