// Sergeant: graft another model's weights into a host, stabilize with
// weight-space dial + retraining, prove on held-out evaluation.
// Host at alpha=0 is always evaluated; if every graft loses, keep host.
export type Tensor = number[] | number[][];
export type Shape = number[];
export interface GraftPlanEntry {
  name: string;
  target: Shape | null;
  donor: Shape | null;
  action: "direct" | "align" | "keep" | "ignore (no host tensor)";
  note?: string;
}
export type RetrainResult =
  | number
  | Tensor
  | { weights: Tensor; loss?: number; trainLoss?: number }
  | void;
export type RetrainFn = (weights: Tensor, alpha: number) => RetrainResult;
export type EvaluateFn = (weights: Tensor, alpha: number) => number;
export interface SergeantOptions {
  target: Tensor;
  donor: Tensor;
  retrain: RetrainFn;
  evaluate: EvaluateFn;
  steps?: number[];
}
export interface SergeantHistoryEntry {
  alpha: number;
  trainLoss?: number | null;
  heldOut?: number;
  loss?: number | null;
  stopped?: string;
}
export interface SergeantResult {
  best: { alpha: number; weights: Tensor; heldOut: number };
  history: SergeantHistoryEntry[];
  verdict: string;
}
export declare function align(donor: Tensor, target: Tensor): Tensor;
export declare function rms(m: Tensor): number;
export declare function normMatch(donor: Tensor, target: Tensor): Tensor;
export declare function graftTarget(target: Tensor, donor: Tensor): Tensor;
export declare function transplant(target: Tensor, donor: Tensor, alpha?: number): Tensor;
export declare function graftPlan(
  targetShapes: Record<string, Shape>,
  donorShapes: Record<string, Shape>
): GraftPlanEntry[];
export declare function stabilize(
  target: Tensor,
  donor: Tensor,
  retrain: RetrainFn,
  steps?: number[]
): { weights: Tensor; history: SergeantHistoryEntry[] };
export declare function sergeant(opts: SergeantOptions): SergeantResult;
export declare const Sergeant: {
  align: typeof align;
  rms: typeof rms;
  normMatch: typeof normMatch;
  graftTarget: typeof graftTarget;
  transplant: typeof transplant;
  graftPlan: typeof graftPlan;
  stabilize: typeof stabilize;
  sergeant: typeof sergeant;
};
export type ArtificialDonorKind = "identity" | "addition" | "semantic" | "synthesize";
export type ArtificialDonorSpec =
  | { n: number; perm?: number[] | null }
  | { max: number }
  | { words: string[]; axes: Record<string, Record<string, number>> }
  | { samples: { x: number[]; y: number }[] };
export declare function artificialDonor(kind: ArtificialDonorKind, spec: ArtificialDonorSpec): number[][];
export declare function sergeantArtificial(opts: {
  target: Tensor;
  kind: ArtificialDonorKind;
  spec: ArtificialDonorSpec;
  retrain: RetrainFn;
  evaluate: EvaluateFn;
  steps?: number[];
}): SergeantResult;
export default Sergeant;
