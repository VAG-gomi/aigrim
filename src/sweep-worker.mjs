import { parentPort } from "worker_threads";
import { MLP, dataset } from "./aigrim.js";
parentPort.on("message", ({index, config}) => {
  const {X,y} = dataset(config.dataset || "moons", config.samples || 200, config.seed ?? 42);
  const t0 = performance.now();
  const r = new MLP(config.hidden || 16, config.seed ?? 42, config.lr || 0.5).train(X,y,config.epochs || 300);
  parentPort.postMessage({ index, config, ...r, ms: performance.now()-t0 });
});
