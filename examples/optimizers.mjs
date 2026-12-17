import { MLP, AdamMLP, dataset, epochsToAccuracy } from "../src/aigrim.js";
for (const name of ["moons","xor","circles"]) {
  const {X,y}=dataset(name,200,42);
  const sgd=epochsToAccuracy(()=>new MLP(16,42,0.5),X,y,0.99);
  const adam=epochsToAccuracy(()=>new AdamMLP(16,42,0.05),X,y,0.99);
  console.log(name,"SGD epochs-to-99%:",sgd.epochs," Adam:",adam.epochs);
}
