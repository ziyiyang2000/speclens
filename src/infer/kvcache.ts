/**
 * Per-layer key/value cache for autoregressive transformer decoding.
 *
 * Layout per layer: K and V are [maxSeq, nHead, headDim] stored flat as
 * [maxSeq * C] where C = nHead * headDim (same as the model embedding size
 * when using fused QKV projections that already split by head).
 */
import { zeros } from "./math";

export interface KVCache {
  maxSeq: number;
  nLayer: number;
  nEmbd: number;
  length: number;
  /** keys[layer][pos * C + c] */
  keys: Float32Array[];
  values: Float32Array[];
}

export function createKVCache(nLayer: number, nEmbd: number, maxSeq: number): KVCache {
  const keys: Float32Array[] = [];
  const values: Float32Array[] = [];
  for (let L = 0; L < nLayer; L++) {
    keys.push(zeros(maxSeq * nEmbd));
    values.push(zeros(maxSeq * nEmbd));
  }
  return { maxSeq, nLayer, nEmbd, length: 0, keys, values };
}

export function resetKVCache(cache: KVCache): void {
  cache.length = 0;
  for (const k of cache.keys) k.fill(0);
  for (const v of cache.values) v.fill(0);
}

/** Append `count` new key/value rows (already projected) starting at cache.length. */
export function appendKV(
  cache: KVCache,
  layer: number,
  newK: Float32Array,
  newV: Float32Array,
  count: number,
): void {
  const C = cache.nEmbd;
  const start = cache.length;
  if (start + count > cache.maxSeq) throw new Error("KV cache overflow");
  cache.keys[layer]!.set(newK.subarray(0, count * C), start * C);
  cache.values[layer]!.set(newV.subarray(0, count * C), start * C);
}

/** Occupancy stats for the UI. */
export function cacheStats(cache: KVCache): {
  used: number;
  capacity: number;
  bytes: number;
  utilisation: number;
} {
  const used = cache.length;
  const capacity = cache.maxSeq;
  const bytes = cache.nLayer * 2 * capacity * cache.nEmbd * 4;
  return { used, capacity, bytes, utilisation: capacity ? used / capacity : 0 };
}

/** Truncate cache to `newLen` (used when speculative tokens are rejected). */
export function truncateKV(cache: KVCache, newLen: number): void {
  if (newLen < 0 || newLen > cache.length) throw new Error("bad truncate length");
  cache.length = newLen;
}
