// LoRA low-rank adapters: delta = (alpha/rank) * B @ A. B starts at zero,
// so a fresh adapter leaves the host unchanged.
export interface LoRAAdapter {
  A: number[][];
  B: number[][];
  rank: number;
  alpha: number;
}
export declare function loraInit(rows: number, cols: number, rank: number, seed?: number): LoRAAdapter;
export declare function loraDelta(adapter: LoRAAdapter): number[][];
export declare function loraMerge(W: number[][], adapter: LoRAAdapter): number[][];
