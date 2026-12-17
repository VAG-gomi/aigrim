// AIGRIM parallel sweep ◆ many experiments, deterministic merge by index
import { Worker } from "worker_threads";
import os from "os";
export async function sweep(configs, workerCount = Math.min(4, os.cpus().length)) {
  const results = new Array(configs.length);
  let next = 0;
  const workers = Array.from({length: workerCount}, () => new Worker(new URL("./sweep-worker.mjs", import.meta.url)));
  await Promise.all(workers.map(w => new Promise((resolve, reject) => {
    const dispatch = () => {
      if (next >= configs.length) { w.terminate(); resolve(); return; }
      const i = next++;
      w.once("message", r => { results[i] = r; dispatch(); });
      w.postMessage({ index: i, config: configs[i] });
    };
    w.on("error", reject);
    dispatch();
  })));
  return results;
}
