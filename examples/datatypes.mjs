import { SoftmaxMLP, blobs, Regressor, BigramLM, rng } from "../src/aigrim.js";
const b = blobs(3,300,42);
console.log("3-class blobs", new SoftmaxMLP(3,24,42,0.3).train(b.X,b.y,400));
const r = rng(1), X=[], y=[];
for(let i=0;i<100;i++){const x=-3+6*i/99;X.push(x);y.push(Math.sin(x));}
const reg = new Regressor(16,42,0.05);
console.log("regression sin(x)", reg.train(X,y,800), "pred(0)=", reg.predict(0).toFixed(3), "pred(1.57)=", reg.predict(1.57).toFixed(3));
const lm = new BigramLM().train("fate locked no rerolls fate locked detention computer fate locked golden fate");
console.log("bigram generate:", lm.generate());
