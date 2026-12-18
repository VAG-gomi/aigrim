// LoRA body training: low-rank adapters for attention/MLP matrices.
// delta = B @ A, rank r << dims. Train A,B; merge into host when proven held-out.
export function loraInit(rows, cols, rank, seed = 42) {
  let s = seed;
  const rnd = () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648 - 0.5;
  const A = Array.from({length: rank}, () => Array.from({length: cols}, () => rnd() * 0.01));
  const B = Array.from({length: rows}, () => new Array(rank).fill(0));
  return { A, B, rank, alpha: rank };
}
export function loraDelta({ A, B, alpha, rank }) {
  const scale = alpha / rank;
  return B.map(row => A[0].map((_, j) =>
    row.reduce((s, b, k) => s + b * A[k][j], 0) * scale));
}
export function loraMerge(W, adapter) {
  const d = loraDelta(adapter);
  return W.map((row, i) => row.map((x, j) => x + d[i][j]));
}
