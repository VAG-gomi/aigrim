export declare function rng(seed: number): () => number;
export declare function dataset(name: string, n?: number, seed?: number): { X: number[][]; y: number[] };
export declare function blobs(classes?: number, n?: number, seed?: number): { X: number[][]; y: number[] };
export declare class MLP {
  constructor(hidden?: number, seed?: number, lr?: number);
  forward(x: number[]): { h: number[]; p: number };
  trainEpoch(X: number[][], y: number[]): number;
  accuracy(X: number[][], y: number[]): number;
  train(X: number[][], y: number[], epochs?: number): { loss: number; accuracy: number };
}
export declare class DeepMLP extends MLP {}
export declare class AdamMLP extends MLP {}
export declare class SoftmaxMLP {
  constructor(classes?: number, hidden?: number, seed?: number, lr?: number);
  train(X: number[][], y: number[], epochs?: number): { loss: number; accuracy: number };
}
export declare class Regressor {
  constructor(hidden?: number, seed?: number, lr?: number);
  predict(x: number): number;
  train(X: number[], y: number[], epochs?: number): { mse: number };
}
export declare function tokenize(text: string): string[];
export declare class BigramLM {
  train(text: string): this;
  next(word: string): string | null;
  generate(start?: string, max?: number): string;
}
export declare function benchmark(opts?: {hidden?:number;samples?:number;epochs?:number;seed?:number}): object;
export declare function epochsToAccuracy(makeNet: () => MLP, X: number[][], y: number[], target?: number, maxEpochs?: number): {epochs:number;accuracy:number};
