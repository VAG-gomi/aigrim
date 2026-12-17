import { sweep } from "../src/sweep.mjs";
const configs = [];
for (const lr of [0.05,0.1,0.3,0.5,1.0]) for (const hidden of [4,8,16,32]) configs.push({dataset:"moons",lr,hidden,epochs:300,samples:200});
for (const w of [1,2,4]) {
  const t0=performance.now();
  const r = await sweep(configs, w);
  const ms=performance.now()-t0;
  const best=r.reduce((a,b)=>b.accuracy>a.accuracy||(b.accuracy===a.accuracy&&b.loss<a.loss)?b:a);
  console.log("workers",w,"ms",ms.toFixed(0),"best lr",best.config.lr,"hidden",best.config.hidden,"acc",best.accuracy,"loss",best.loss.toFixed(5));
}
