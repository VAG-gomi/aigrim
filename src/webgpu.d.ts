// WebGPU matmul with identical CPU fallback. a is M x K, b is K x N,
// row-major Float32Array.
export declare const WGSL_MATMUL: string;
export declare function matmulCPU(a: Float32Array, b: Float32Array, M: number, K: number, N: number): Float32Array;
export declare function matmulGPU(a: Float32Array, b: Float32Array, M: number, K: number, N: number): Promise<Float32Array>;
export declare function matmul(
  a: Float32Array, b: Float32Array, M: number, K: number, N: number
): Promise<{ result: Float32Array; device: "webgpu" | "cpu-fallback" }>;
