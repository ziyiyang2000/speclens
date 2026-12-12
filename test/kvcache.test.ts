import { describe, expect, it } from "vitest";
import { createKVCache, appendKV, truncateKV, resetKVCache, cacheStats } from "../src/infer/kvcache";
import { zeros } from "../src/infer/math";

describe("KV cache", () => {
  it("appends and truncates without corrupting earlier rows", () => {
    const cache = createKVCache(2, 4, 8);
    const k = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const v = new Float32Array([8, 7, 6, 5, 4, 3, 2, 1]);
    appendKV(cache, 0, k, v, 2);
    cache.length = 2;
    expect(cache.keys[0]![0]).toBe(1);
    expect(cache.keys[0]![4]).toBe(5);
    truncateKV(cache, 1);
    expect(cache.length).toBe(1);
    const k2 = new Float32Array([9, 9, 9, 9]);
    const v2 = zeros(4);
    appendKV(cache, 0, k2, v2, 1);
    cache.length = 2;
    expect(cache.keys[0]![0]).toBe(1);
    expect(cache.keys[0]![4]).toBe(9);
  });

  it("reports occupancy stats", () => {
    const cache = createKVCache(2, 8, 16);
    cache.length = 4;
    const s = cacheStats(cache);
    expect(s.used).toBe(4);
    expect(s.capacity).toBe(16);
    expect(s.utilisation).toBeCloseTo(0.25);
    expect(s.bytes).toBe(2 * 2 * 16 * 8 * 4);
    resetKVCache(cache);
    expect(cache.length).toBe(0);
  });
});
