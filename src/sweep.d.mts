// Parallel experiment sweep (Node worker_threads), deterministic merge by index.
export interface SweepConfig {
  lr?: number;
  hidden?: number;
  epochs?: number;
  seed?: number;
  samples?: number;
  dataset?: string;
  [key: string]: unknown;
}
export interface SweepResult {
  index: number;
  config: SweepConfig;
  loss: number;
  accuracy: number;
  ms: number;
  [key: string]: unknown;
}
export declare function sweep(configs: SweepConfig[], workerCount?: number): Promise<SweepResult[]>;
