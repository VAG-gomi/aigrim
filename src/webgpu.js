// AIGRIM WebGPU matmul ◆ GPU when available, CPU fallback identical
export const WGSL_MATMUL = `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> dims: vec3<u32>; // M K N
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.y; let col = gid.x;
  if (row >= dims.x || col >= dims.z) { return; }
  var sum = 0.0;
  for (var k = 0u; k < dims.y; k++) {
    sum += a[row * dims.y + k] * b[k * dims.z + col];
  }
  out[row * dims.z + col] = sum;
}`;
export function matmulCPU(a, b, M, K, N) {
  const out = new Float32Array(M * N);
  for (let i = 0; i < M; i++)
    for (let k = 0; k < K; k++) {
      const aik = a[i * K + k];
      for (let j = 0; j < N; j++) out[i * N + j] += aik * b[k * N + j];
    }
  return out;
}
export async function matmulGPU(a, b, M, K, N) {
  if (!navigator.gpu) throw new Error("WebGPU not available in this browser");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter");
  const device = await adapter.requestDevice();
  const mk = (data, usage) => {
    const buf = device.createBuffer({ size: data.byteLength, usage, mappedAtCreation: true });
    new data.constructor(buf.getMappedRange()).set(data); buf.unmap(); return buf;
  };
  const aBuf = mk(a, GPUBufferUsage.STORAGE);
  const bBuf = mk(b, GPUBufferUsage.STORAGE);
  const outBuf = device.createBuffer({ size: M * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const dimsBuf = mk(new Uint32Array([M, K, N]), GPUBufferUsage.UNIFORM);
  const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: WGSL_MATMUL }), entryPoint: "main" },
  });
  const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: aBuf } }, { binding: 1, resource: { buffer: bBuf } },
    { binding: 2, resource: { buffer: outBuf } }, { binding: 3, resource: { buffer: dimsBuf } },
  ]});
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline); pass.setBindGroup(0, bind);
  pass.dispatchWorkgroups(Math.ceil(N / 8), Math.ceil(M / 8));
  pass.end();
  const readBuf = device.createBuffer({ size: M * N * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, M * N * 4);
  device.queue.submit([enc.finish()]);
  await readBuf.mapAsync(GPUMapMode.READ);
  const result = new Float32Array(readBuf.getMappedRange().slice(0));
  readBuf.unmap();
  return result;
}
export async function matmul(a, b, M, K, N) {
  try { return { result: await matmulGPU(a, b, M, K, N), device: "webgpu" }; }
  catch { return { result: matmulCPU(a, b, M, K, N), device: "cpu-fallback" }; }
}
