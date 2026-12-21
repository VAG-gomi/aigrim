// AIGRIM — detention-native AI learning engine.
// Deterministic seeded training: same seed, same result, provable.
import { Sergeant } from "./sergeant.js";
export { Sergeant };

export type Matrix = number[][];
export type Weights = Record<string, Matrix>;

export declare function rng(seed: number): () => number;
export declare function dataset(
  name: "xor" | "moons" | "circles" | "spiral", n?: number, seed?: number
): { X: number[][]; y: number[] };
export declare function blobs(classes?: number, n?: number, seed?: number): { X: number[][]; y: number[] };

export declare class MLP {
  constructor(hidden?: number, seed?: number, lr?: number);
  forward(x: number[]): { h: number[]; p: number };
  trainEpoch(X: number[][], y: number[]): number;
  accuracy(X: number[][], y: number[]): number;
  train(X: number[][], y: number[], epochs?: number): { loss: number; accuracy: number };
}
export declare class DeepMLP {
  constructor(hidden?: number, seed?: number, lr?: number);
  forward(x: number[]): { h1: number[]; h2: number[]; p: number };
  trainEpoch(X: number[][], y: number[]): number;
  accuracy(X: number[][], y: number[]): number;
  train(X: number[][], y: number[], epochs?: number): { loss: number; accuracy: number };
}
export declare class AdamMLP extends MLP {
  constructor(hidden?: number, seed?: number, lr?: number);
  trainEpoch(X: number[][], y: number[]): number;
}
export declare class SoftmaxMLP {
  constructor(classes?: number, hidden?: number, seed?: number, lr?: number);
  forward(x: number[]): { h: number[]; p: number[] };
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
export declare function benchmark(opts?: { hidden?: number; samples?: number; epochs?: number; seed?: number }): {
  hidden: number; samples: number; epochs: number; ms: number;
  samplesPerSec: number; loss: number; accuracy: number;
};
export declare function epochsToAccuracy(
  makeNet: () => MLP, X: number[][], y: number[], target?: number, maxEpochs?: number
): { epochs: number; accuracy: number };

export declare function softmaxVec(v: number[]): number[];
export declare function attention(Q: Matrix, K: Matrix, V: Matrix): Matrix;
export declare class TinyTransformer {
  vocab: number; d: number;
  emb: Matrix; Wq: Matrix; Wk: Matrix; Wv: Matrix; Wo: Matrix;
  constructor(vocabSize: number, dModel?: number, seed?: number);
  forward(tokens: number[]): Matrix;
  loss(tokens: number[]): number;
  train(tokens: number[], epochs?: number, lr?: number): { startLoss: number; endLoss: number };
  trainFull(tokens: number[], epochs?: number, lr?: number): { startLoss: number; endLoss: number; params: number };
  trainAnalytic(tokens: number[], epochs?: number, lr?: number): { startLoss: number; endLoss: number };
  trainAdam(tokens: number[], epochs?: number, lr?: number): { startLoss: number; endLoss: number };
}
export declare function analyticGrads(
  model: TinyTransformer, tokens: number[]
): { emb: Matrix; Wq: Matrix; Wk: Matrix; Wv: Matrix; Wo: Matrix };

export declare function conv2d(img: Matrix, kernel: Matrix): Matrix;
export declare function maxPool(img: Matrix, size?: number): Matrix;
export declare function shapeDataset(n?: number, seed?: number): { X: Matrix[]; y: number[] };
export declare function cnnFeatures(img: Matrix): number[];

export interface WeightLimits {
  tier: "tiny" | "small" | "medium" | "big";
  maxAlpha: number;
  sweetSpot?: number;
  hardStop?: number;
  note: string;
}
export declare const WeightSpace: {
  interpolate(A: Weights, B: Weights, alpha: number): Weights;
  taskVector(base: Weights, tuned: Weights): Weights;
  applyVector(base: Weights, vector: Weights, strength?: number): Weights;
  merge(models: Weights[]): Weights;
  prune(weights: Weights, fraction?: number): Weights;
  quantize(weights: Weights): Weights;
  limits(params: number): WeightLimits;
  safeApply(base: Weights, vector: Weights, alpha: number, params: number): {
    weights: Weights; requestedAlpha: number; appliedAlpha: number;
    clamped: boolean; limits: WeightLimits;
  };
};
