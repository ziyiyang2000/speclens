import { describe, expect, it } from "vitest";
import {
  createSpecState,
  defaultSpecConfig,
  prefill,
  speculativeRound,
  metrics,
  modelInfo,
} from "../src/infer/speculative";
import { createGPT, forwardGPT, parameterCount } from "../src/nn/gpt";
import { createKVCache } from "../src/infer/kvcache";
import { softmax } from "../src/infer/math";

describe("GPT forward + KV cache", () => {
  it("incremental decoding matches full forward logits at the tip", () => {
    const cfg = { vocabSize: 12, blockSize: 32, nLayer: 2, nHead: 2, nEmbd: 16, name: "t" };
    const model = createGPT(cfg, 5);
    const tokens = [0, 1, 2, 3, 4, 5];
    const full = forwardGPT(model, tokens);
    const cache = createKVCache(cfg.nLayer, cfg.nEmbd, cfg.blockSize);
    forwardGPT(model, tokens.slice(0, 4), cache, { startPos: 0 });
    const inc = forwardGPT(model, tokens.slice(4), cache, { startPos: 4 });
    const V = cfg.vocabSize;
    const fullTip = full.logits.subarray(5 * V, 6 * V);
    const incTip = inc.logits.subarray(1 * V, 2 * V);
    for (let i = 0; i < V; i++) {
      expect(incTip[i]!).toBeCloseTo(fullTip[i]!, 3);
    }
    expect(cache.length).toBe(6);
  });

  it("parameterCount is positive and scales with width", () => {
    const a = createGPT({ vocabSize: 10, blockSize: 16, nLayer: 1, nHead: 2, nEmbd: 16, name: "a" }, 1);
    const b = createGPT({ vocabSize: 10, blockSize: 16, nLayer: 1, nHead: 2, nEmbd: 32, name: "b" }, 1);
    expect(parameterCount(b)).toBeGreaterThan(parameterCount(a));
  });
});

describe("speculative decoding", () => {
  it("commits at least one token per round and stays within vocab", () => {
    const vocabSize = 20;
    const state = createSpecState(defaultSpecConfig(vocabSize), 21);
    prefill(state, [0, 1, 2, 3]);
    const round = speculativeRound(state, 4, 1);
    expect(round.draftTokens.length).toBe(4);
    expect(round.committed.length).toBeGreaterThanOrEqual(1);
    expect(round.committed.length).toBeLessThanOrEqual(5);
    for (const t of state.tokens) {
      expect(t).toBeGreaterThanOrEqual(0);
      expect(t).toBeLessThan(vocabSize);
    }
    const m = metrics(state);
    expect(m.rounds).toBe(1);
    expect(m.acceptanceRate).toBeGreaterThanOrEqual(0);
    expect(m.acceptanceRate).toBeLessThanOrEqual(1);
  });

  it("multiple rounds grow the sequence", () => {
    const state = createSpecState(defaultSpecConfig(16), 3);
    prefill(state, [1, 2, 3]);
    const n0 = state.tokens.length;
    speculativeRound(state, 3, 0.9);
    speculativeRound(state, 3, 0.9);
    expect(state.tokens.length).toBeGreaterThan(n0 + 1);
    const info = modelInfo(state);
    expect(info.targetParams).toBeGreaterThan(info.draftParams);
  });

  it("softmax distributions sum to 1", () => {
    const p = softmax(new Float32Array([1, 2, 3, 0]));
    let s = 0;
    for (let i = 0; i < p.length; i++) s += p[i]!;
    expect(s).toBeCloseTo(1, 6);
  });
});
