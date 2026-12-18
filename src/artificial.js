// ArtificialParameters: parameters created by coding / human hand, not learning.
// A learned model fails many times finding the path; a guided hand writes the
// path directly, so the constructed weights achieve the task at first try.
export const Artificial = {
  // Hand-coded identity / permutation matrix.
  identity(n, perm = null) {
    if (perm && (perm.length !== n || perm.some(p => p < 0 || p >= n)))
      throw new RangeError("permutation out of range");
    return Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>
      j === (perm ? perm[i] : i) ? 1 : 0));
  },
  // Hand-coded arithmetic: addition table weights (one-hot a+b).
  additionTable(max) {
    const rows = [];
    for (let a = 0; a <= max; a++) for (let b = 0; b <= max; b++) {
      const row = new Array(2*max+1).fill(0); row[a+b] = 1; rows.push(row);
    }
    return rows;
  },
  // Hand-coded logic gates as weight rows [w1,w2,bias] with step activation.
  logicGate(name) {
    const g = { AND:[1,1,-1.5], OR:[1,1,-0.5], NAND:[-1,-1,1.5],
             NOR:[-1,-1,0.5], NOT:[-1,0,0.5] }[name];
    if (!g) throw new RangeError("unknown logic gate: " + name);
    return g;
  },
  runGate(name, a, b = 0) {
    const [w1,w2,bias] = Artificial.logicGate(name);
    return (w1*a + w2*b + bias) > 0 ? 1 : 0;
  },
  // Hand-guided embedding: place words on human-chosen semantic axes.
  semanticEmbedding(words, axes) {
    // axes: {axisName: {word: score}} written by human hand
    const names = Object.keys(axes);
    return words.map(w => names.map(a => axes[a][w] ?? 0));
  },
  // Guided construction: human writes the target function, we synthesize
  // exact parameters from samples via least squares (deterministic, first try).
  synthesize(samples) {
    // samples: [{x:[...], y:number}] -> weights w with w.x ~= y exactly if consistent
    const n = samples[0].x.length;
    const A = samples.map(s => s.x), y = samples.map(s => s.y);
    // normal equations (A^T A) w = A^T y, Gaussian elimination
    const M = Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>
      A.reduce((s,row)=>s+row[i]*row[j],0)));
    const v = Array.from({length:n},(_,i)=>A.reduce((s,row,k)=>s+row[i]*y[k],0));
    for (let i = 0; i < n; i++) {
      let piv = i;
      for (let r = i+1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
      [M[i],M[piv]] = [M[piv],M[i]]; [v[i],v[piv]] = [v[piv],v[i]];
      if (Math.abs(M[i][i]) < 1e-12) throw new Error("singular samples: hand guidance inconsistent or redundant");
      for (let r = i+1; r < n; r++) {
        const f = M[r][i] / M[i][i];
        for (let c = i; c < n; c++) M[r][c] -= f * M[i][c];
        v[r] -= f * v[i];
      }
    }
    const w = new Array(n).fill(0);
    for (let i = n-1; i >= 0; i--) {
      w[i] = (v[i] - M[i].reduce((s,m,j)=>s+(j>i?m*w[j]:0),0)) / M[i][i];
    }
    return w;
  }
};
export default Artificial;
