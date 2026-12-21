// ArtificialParameters: hand-coded parameters, not learned.
export declare const Artificial: {
  identity(n: number, perm?: number[] | null): number[][];
  additionTable(max: number): number[][];
  logicGate(name: "AND" | "OR" | "NAND" | "NOR" | "NOT"): number[];
  runGate(name: "AND" | "OR" | "NAND" | "NOR" | "NOT", a: number, b?: number): number;
  semanticEmbedding(words: string[], axes: Record<string, Record<string, number>>): number[][];
  synthesize(samples: { x: number[]; y: number }[]): number[];
};
export default Artificial;
