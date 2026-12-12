/**
 * Compact GPT decoder with optional KV-cache incremental decoding.
 * Forward-only; weights are randomly initialised (or loaded) for demos.
 */
import { gelu, layerNorm, matmul, zeros } from "../infer/math";
import { Random } from "../infer/rng";
import type { KVCache } from "../infer/kvcache";
import { appendKV } from "../infer/kvcache";

export interface GPTConfig {
  vocabSize: number;
  blockSize: number;
  nLayer: number;
  nHead: number;
  nEmbd: number;
  name: string;
}

export interface GPT {
  cfg: GPTConfig;
  wte: Float32Array;
  wpe: Float32Array;
  ln1g: Float32Array[];
  ln1b: Float32Array[];
  ln2g: Float32Array[];
  ln2b: Float32Array[];
  wQkv: Float32Array[];
  wProj: Float32Array[];
  w1: Float32Array[];
  b1: Float32Array[];
  w2: Float32Array[];
  b2: Float32Array[];
  lnfG: Float32Array;
  lnfB: Float32Array;
  lmHead: Float32Array;
}

function fill(rng: Random, n: number, std: number): Float32Array {
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = rng.normal(0, std);
  return a;
}
function ones(n: number): Float32Array {
  const a = new Float32Array(n);
  a.fill(1);
  return a;
}

export function createGPT(cfg: GPTConfig, seed: number): GPT {
  const rng = new Random(seed);
  const C = cfg.nEmbd;
  const H = 4 * C;
  const ln1g: Float32Array[] = [];
  const ln1b: Float32Array[] = [];
  const ln2g: Float32Array[] = [];
  const ln2b: Float32Array[] = [];
  const wQkv: Float32Array[] = [];
  const wProj: Float32Array[] = [];
  const w1: Float32Array[] = [];
  const b1: Float32Array[] = [];
  const w2: Float32Array[] = [];
  const b2: Float32Array[] = [];
  for (let L = 0; L < cfg.nLayer; L++) {
    ln1g.push(ones(C));
    ln1b.push(zeros(C));
    ln2g.push(ones(C));
    ln2b.push(zeros(C));
    wQkv.push(fill(rng, C * 3 * C, 0.02));
    wProj.push(fill(rng, C * C, 0.02));
    w1.push(fill(rng, C * H, 0.02));
    b1.push(zeros(H));
    w2.push(fill(rng, H * C, 0.02));
    b2.push(zeros(C));
  }
  return {
    cfg,
    wte: fill(rng, cfg.vocabSize * C, 0.02),
    wpe: fill(rng, cfg.blockSize * C, 0.02),
    ln1g,
    ln1b,
    ln2g,
    ln2b,
    wQkv,
    wProj,
    w1,
    b1,
    w2,
    b2,
    lnfG: ones(C),
    lnfB: zeros(C),
    lmHead: fill(rng, C * cfg.vocabSize, 0.02),
  };
}

export function parameterCount(m: GPT): number {
  let n = m.wte.length + m.wpe.length + m.lnfG.length + m.lnfB.length + m.lmHead.length;
  for (let L = 0; L < m.cfg.nLayer; L++) {
    n += m.ln1g[L]!.length + m.ln1b[L]!.length + m.ln2g[L]!.length + m.ln2b[L]!.length;
    n += m.wQkv[L]!.length + m.wProj[L]!.length;
    n += m.w1[L]!.length + m.b1[L]!.length + m.w2[L]!.length + m.b2[L]!.length;
  }
  return n;
}

/**
 * Forward over `tokens`.
 * If `cache` is provided and `startPos` equals cache.length, only the new
 * suffix is computed and K/V are appended — classic incremental decoding.
 * If verifying a speculative draft, pass the full draft suffix with cache
 * truncated to the prompt length first, then run once over all draft tokens.
 */
export function forwardGPT(
  model: GPT,
  tokens: number[],
  cache?: KVCache,
  opts?: { startPos?: number },
): { logits: Float32Array; flops: number } {
  const { cfg } = model;
  const C = cfg.nEmbd;
  const nHead = cfg.nHead;
  const headDim = C / nHead;
  const T = tokens.length;
  const startPos = opts?.startPos ?? 0;
  if (T === 0) throw new Error("empty tokens");
  if (startPos + T > cfg.blockSize) throw new Error("exceeds block size");

  let flops = 0;
  const x = zeros(T * C);
  for (let t = 0; t < T; t++) {
    const tok = tokens[t]!;
    const pos = startPos + t;
    for (let c = 0; c < C; c++) x[t * C + c] = model.wte[tok * C + c]! + model.wpe[pos * C + c]!;
  }

  for (let L = 0; L < cfg.nLayer; L++) {
    const nx = zeros(T * C);
    layerNorm(x, model.ln1g[L]!, model.ln1b[L]!, nx, T, C);

    const qkv = zeros(T * 3 * C);
    matmul(nx, model.wQkv[L]!, qkv, T, C, 3 * C);
    flops += 2 * T * C * 3 * C;

    // Split K/V for cache
    const newK = zeros(T * C);
    const newV = zeros(T * C);
    for (let t = 0; t < T; t++) {
      for (let c = 0; c < C; c++) {
        newK[t * C + c] = qkv[t * 3 * C + C + c]!;
        newV[t * C + c] = qkv[t * 3 * C + 2 * C + c]!;
      }
    }

    const pastLen = cache ? cache.length : startPos;
    // Attention over past (from cache) + current
    const totalKV = pastLen + T;
    const y = zeros(T * C);
    const scale = 1 / Math.sqrt(headDim);

    for (let h = 0; h < nHead; h++) {
      for (let t = 0; t < T; t++) {
        const absT = startPos + t;
        const scores = new Float32Array(totalKV);
        let max = -Infinity;
        for (let s = 0; s < totalKV; s++) {
          const absS = cache ? s : startPos - pastLen + s; // when no cache, pastLen=startPos and absS in [0,startPos+T)
          // Map s → key vector
          let kOff: number;
          let kBuf: Float32Array;
          if (cache && s < pastLen) {
            kBuf = cache.keys[L]!;
            kOff = s * C + h * headDim;
          } else {
            const local = s - pastLen;
            kBuf = newK;
            kOff = local * C + h * headDim;
          }
          // Only causal positions
          const keyPos = cache ? s : absS;
          if (keyPos > absT) {
            scores[s] = -1e9;
            continue;
          }
          let dot = 0;
          const qOff = t * 3 * C + h * headDim;
          for (let d = 0; d < headDim; d++) dot += qkv[qOff + d]! * kBuf[kOff + d]!;
          scores[s] = dot * scale;
          if (scores[s]! > max) max = scores[s]!;
        }
        let sum = 0;
        for (let s = 0; s < totalKV; s++) {
          const e = Math.exp(scores[s]! - max);
          scores[s] = e;
          sum += e;
        }
        const inv = 1 / sum;
        for (let d = 0; d < headDim; d++) {
          let acc = 0;
          for (let s = 0; s < totalKV; s++) {
            const p = scores[s]! * inv;
            let vBuf: Float32Array;
            let vOff: number;
            if (cache && s < pastLen) {
              vBuf = cache.values[L]!;
              vOff = s * C + h * headDim;
            } else {
              const local = s - pastLen;
              vBuf = newV;
              vOff = local * C + h * headDim;
            }
            acc += p * vBuf[vOff + d]!;
          }
          y[t * C + h * headDim + d] = acc;
        }
        flops += 2 * totalKV * headDim * 2;
      }
    }

    const attnOut = zeros(T * C);
    matmul(y, model.wProj[L]!, attnOut, T, C, C);
    flops += 2 * T * C * C;
    for (let i = 0; i < x.length; i++) x[i]! += attnOut[i]!;

    if (cache) appendKV(cache, L, newK, newV, T);

    // MLP
    const nx2 = zeros(T * C);
    layerNorm(x, model.ln2g[L]!, model.ln2b[L]!, nx2, T, C);
    const H = 4 * C;
    const hid = zeros(T * H);
    for (let t = 0; t < T; t++) {
      for (let j = 0; j < H; j++) {
        let s = model.b1[L]![j]!;
        for (let i = 0; i < C; i++) s += nx2[t * C + i]! * model.w1[L]![i * H + j]!;
        hid[t * H + j] = gelu(s);
      }
    }
    flops += 2 * T * C * H;
    for (let t = 0; t < T; t++) {
      for (let j = 0; j < C; j++) {
        let s = model.b2[L]![j]!;
        for (let i = 0; i < H; i++) s += hid[t * H + i]! * model.w2[L]![i * C + j]!;
        x[t * C + j]! += s;
      }
    }
    flops += 2 * T * H * C;
  }

  // After all layers, commit cache length once
  if (cache) cache.length += T;

  const normed = zeros(T * C);
  layerNorm(x, model.lnfG, model.lnfB, normed, T, C);
  const logits = zeros(T * cfg.vocabSize);
  matmul(normed, model.lmHead, logits, T, C, cfg.vocabSize);
  flops += 2 * T * C * cfg.vocabSize;

  return { logits, flops };
}

export function logitsAt(logits: Float32Array, t: number, V: number): Float32Array {
  return logits.subarray(t * V, (t + 1) * V);
}

export function sampleToken(logits: Float32Array, temperature: number, rng: Random): number {
  const scaled = new Float32Array(logits.length);
  let max = -Infinity;
  const temp = Math.max(temperature, 1e-6);
  for (let i = 0; i < logits.length; i++) {
    scaled[i] = logits[i]! / temp;
    max = Math.max(max, scaled[i]!);
  }
  for (let i = 0; i < scaled.length; i++) scaled[i] = Math.exp(scaled[i]! - max);
  let sum = 0;
  for (let i = 0; i < scaled.length; i++) sum += scaled[i]!;
  let r = rng.next() * sum;
  for (let i = 0; i < scaled.length; i++) {
    r -= scaled[i]!;
    if (r <= 0) return i;
  }
  return scaled.length - 1;
}

// silence unused import warning for softmax if tree-shaken differently
