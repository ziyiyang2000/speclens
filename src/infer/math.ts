export function zeros(n: number): Float32Array {
  return new Float32Array(n);
}

export function matmul(
  a: Float32Array,
  b: Float32Array,
  out: Float32Array,
  M: number,
  K: number,
  N: number,
): void {
  out.fill(0);
  for (let i = 0; i < M; i++) {
    for (let k = 0; k < K; k++) {
      const aik = a[i * K + k]!;
      if (aik === 0) continue;
      const row = i * N;
      const brow = k * N;
      for (let j = 0; j < N; j++) out[row + j]! += aik * b[brow + j]!;
    }
  }
}

export function gelu(x: number): number {
  return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
}

export function layerNorm(
  x: Float32Array,
  g: Float32Array,
  b: Float32Array,
  out: Float32Array,
  T: number,
  C: number,
): void {
  for (let t = 0; t < T; t++) {
    const o = t * C;
    let mean = 0;
    for (let c = 0; c < C; c++) mean += x[o + c]!;
    mean /= C;
    let v = 0;
    for (let c = 0; c < C; c++) {
      const d = x[o + c]! - mean;
      v += d * d;
    }
    const rstd = 1 / Math.sqrt(v / C + 1e-5);
    for (let c = 0; c < C; c++) out[o + c] = (x[o + c]! - mean) * rstd * g[c]! + b[c]!;
  }
}

export function softmax(logits: Float32Array): Float32Array {
  const out = new Float32Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) max = Math.max(max, logits[i]!);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i]! - max);
    out[i] = e;
    sum += e;
  }
  const inv = 1 / sum;
  for (let i = 0; i < logits.length; i++) out[i]! *= inv;
  return out;
}

export function sampleFrom(probs: Float32Array, u: number): number {
  let r = u;
  for (let i = 0; i < probs.length; i++) {
    r -= probs[i]!;
    if (r <= 0) return i;
  }
  return probs.length - 1;
}
