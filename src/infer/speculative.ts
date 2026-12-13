/**
 * Speculative decoding (Leviathan et al., 2023 / Chen et al., 2023).
 *
 * A cheap draft model proposes γ tokens autoregressively. The larger target
 * model then verifies all γ+1 positions in a single parallel forward pass
 * over the draft prefix. Tokens are accepted with probability
 *   min(1, q(x)/p(x))
 * where p is the draft distribution and q is the target distribution; on the
 * first rejection we sample from the residual norm(max(0, q − p)) and stop.
 *
 * With a KV-cache the target forward only pays for the new draft suffix, which
 * is what produces the wall-clock speedup in real LLM serving.
 */
import { softmax, sampleFrom } from "./math";
import { Random } from "./rng";
import { createKVCache, resetKVCache, truncateKV, cacheStats, type KVCache } from "./kvcache";
import {
  createGPT,
  forwardGPT,
  logitsAt,
  parameterCount,
  sampleToken,
  type GPT,
  type GPTConfig,
} from "../nn/gpt";
import { loadPretrained } from "../nn/weights";

export interface SpecConfig {
  vocabSize: number;
  blockSize: number;
  draft: Omit<GPTConfig, "vocabSize" | "blockSize" | "name">;
  target: Omit<GPTConfig, "vocabSize" | "blockSize" | "name">;
}

export interface DraftStep {
  token: number;
  draftProb: number;
  targetProb: number;
  accepted: boolean;
  acceptProb: number;
}

export interface SpecRound {
  draftTokens: number[];
  steps: DraftStep[];
  committed: number[];
  rejectedFrom: number;
  targetFlops: number;
  draftFlops: number;
  targetPositions: number;
}

export interface SpecState {
  draft: GPT;
  target: GPT;
  draftCache: KVCache;
  targetCache: KVCache;
  tokens: number[];
  rounds: SpecRound[];
  rng: Random;
  totalDraftFlops: number;
  totalTargetFlops: number;
  totalAccepted: number;
  totalDrafted: number;
  promptLen: number;
}

export function defaultSpecConfig(vocabSize: number): SpecConfig {
  return {
    vocabSize,
    blockSize: 64,
    draft: { nLayer: 1, nHead: 2, nEmbd: 32 },
    target: { nLayer: 2, nHead: 4, nEmbd: 64 },
  };
}

export function createSpecState(cfg: SpecConfig, seed = 7, itos?: string[]): SpecState {
  const draft = createGPT(
    { ...cfg.draft, vocabSize: cfg.vocabSize, blockSize: cfg.blockSize, name: "draft" },
    seed,
  );
  const target = createGPT(
    { ...cfg.target, vocabSize: cfg.vocabSize, blockSize: cfg.blockSize, name: "target" },
    seed + 1,
  );
  if (itos) loadPretrained(draft, target, itos);
  return {
    draft,
    target,
    draftCache: createKVCache(draft.cfg.nLayer, draft.cfg.nEmbd, cfg.blockSize),
    targetCache: createKVCache(target.cfg.nLayer, target.cfg.nEmbd, cfg.blockSize),
    tokens: [],
    rounds: [],
    rng: new Random(seed + 2),
    totalDraftFlops: 0,
    totalTargetFlops: 0,
    totalAccepted: 0,
    totalDrafted: 0,
    promptLen: 0,
  };
}

export function modelInfo(state: SpecState): {
  draftParams: number;
  targetParams: number;
  draftCfg: GPTConfig;
  targetCfg: GPTConfig;
} {
  return {
    draftParams: parameterCount(state.draft),
    targetParams: parameterCount(state.target),
    draftCfg: state.draft.cfg,
    targetCfg: state.target.cfg,
  };
}

export function prefill(state: SpecState, prompt: number[]): void {
  resetKVCache(state.draftCache);
  resetKVCache(state.targetCache);
  state.tokens = prompt.slice();
  state.promptLen = prompt.length;
  state.rounds = [];
  state.totalDraftFlops = 0;
  state.totalTargetFlops = 0;
  state.totalAccepted = 0;
  state.totalDrafted = 0;
  if (prompt.length === 0) return;
  const d = forwardGPT(state.draft, prompt, state.draftCache, { startPos: 0 });
  const t = forwardGPT(state.target, prompt, state.targetCache, { startPos: 0 });
  state.totalDraftFlops += d.flops;
  state.totalTargetFlops += t.flops;
}

function scaleLogits(logits: Float32Array, temperature: number): Float32Array {
  const t = Math.max(temperature, 1e-6);
  const out = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) out[i] = logits[i]! / t;
  return out;
}

function draftDistributionAt(
  state: SpecState,
  committed: number[],
  draftPrefix: number[],
  temperature: number,
): Float32Array {
  const seq = committed.concat(draftPrefix);
  const cache = createKVCache(state.draft.cfg.nLayer, state.draft.cfg.nEmbd, state.draft.cfg.blockSize);
  const fwd = forwardGPT(state.draft, seq, cache, { startPos: 0 });
  const V = state.draft.cfg.vocabSize;
  return softmax(scaleLogits(logitsAt(fwd.logits, seq.length - 1, V), temperature));
}

/**
 * Run one speculative round: draft `gamma` tokens, verify with target, commit.
 */
export function speculativeRound(state: SpecState, gamma: number, temperature = 1): SpecRound {
  if (state.tokens.length === 0) throw new Error("call prefill first");
  const room = state.target.cfg.blockSize - state.tokens.length - 1;
  if (room <= 0) throw new Error("context full");
  gamma = Math.max(1, Math.min(gamma, room));

  const V = state.draft.cfg.vocabSize;
  const committed = state.tokens.slice();

  // Sync caches to the committed sequence.
  resetKVCache(state.draftCache);
  resetKVCache(state.targetCache);
  forwardGPT(state.draft, committed, state.draftCache, { startPos: 0 });
  forwardGPT(state.target, committed, state.targetCache, { startPos: 0 });

  // Tip logits for drafting: truncate to n-1 and re-forward the last token.
  const tip = committed[committed.length - 1]!;
  truncateKV(state.draftCache, committed.length - 1);
  let draftFwd = forwardGPT(state.draft, [tip], state.draftCache, {
    startPos: committed.length - 1,
  });
  let draftFlops = draftFwd.flops;
  let draftLogits = logitsAt(draftFwd.logits, 0, V);

  const draftTokens: number[] = [];
  const draftProbOfToken: number[] = [];

  for (let i = 0; i < gamma; i++) {
    const probs = softmax(scaleLogits(draftLogits, temperature));
    const tok = sampleFrom(probs, state.rng.next());
    draftTokens.push(tok);
    draftProbOfToken.push(probs[tok]!);
    draftFwd = forwardGPT(state.draft, [tok], state.draftCache, {
      startPos: committed.length + i,
    });
    draftFlops += draftFwd.flops;
    draftLogits = logitsAt(draftFwd.logits, 0, V);
  }

  // Target verifies: forward [tip, ...draftTokens] from position n-1.
  truncateKV(state.targetCache, committed.length - 1);
  const verifyInputs = [tip, ...draftTokens];
  const targetFwd = forwardGPT(state.target, verifyInputs, state.targetCache, {
    startPos: committed.length - 1,
  });
  const targetFlops = targetFwd.flops;

  const steps: DraftStep[] = [];
  const acceptedTokens: number[] = [];
  let rejectedFrom = -1;

  for (let i = 0; i < gamma; i++) {
    const q = softmax(scaleLogits(logitsAt(targetFwd.logits, i, V), temperature));
    const p_i = draftProbOfToken[i]!;
    const tok = draftTokens[i]!;
    const q_i = q[tok]!;
    const acceptProb = p_i <= 0 ? 0 : Math.min(1, q_i / p_i);
    const accepted = state.rng.next() < acceptProb;
    steps.push({ token: tok, draftProb: p_i, targetProb: q_i, accepted, acceptProb });
    if (accepted) {
      acceptedTokens.push(tok);
      continue;
    }
    rejectedFrom = i;
    const pFull = draftDistributionAt(state, committed, draftTokens.slice(0, i), temperature);
    const residual = new Float32Array(V);
    let rsum = 0;
    for (let v = 0; v < V; v++) {
      residual[v] = Math.max(0, q[v]! - pFull[v]!);
      rsum += residual[v]!;
    }
    let bonus: number;
    if (rsum < 1e-12) bonus = sampleFrom(q, state.rng.next());
    else {
      for (let v = 0; v < V; v++) residual[v]! /= rsum;
      bonus = sampleFrom(residual, state.rng.next());
    }
    acceptedTokens.push(bonus);
    break;
  }

  if (rejectedFrom < 0) {
    const qBonus = softmax(scaleLogits(logitsAt(targetFwd.logits, gamma, V), temperature));
    acceptedTokens.push(sampleFrom(qBonus, state.rng.next()));
  }

  const newCommitted = committed.concat(acceptedTokens);
  resetKVCache(state.draftCache);
  resetKVCache(state.targetCache);
  forwardGPT(state.draft, newCommitted, state.draftCache, { startPos: 0 });
  forwardGPT(state.target, newCommitted, state.targetCache, { startPos: 0 });
  state.tokens = newCommitted;

  const round: SpecRound = {
    draftTokens,
    steps,
    committed: acceptedTokens,
    rejectedFrom,
    targetFlops,
    draftFlops,
    targetPositions: gamma + 1,
  };
  state.rounds.push(round);
  state.totalDraftFlops += draftFlops;
  state.totalTargetFlops += targetFlops;
  state.totalDrafted += gamma;
  state.totalAccepted += steps.filter((s) => s.accepted).length;
  return round;
}

export function metrics(state: SpecState): {
  acceptanceRate: number;
  committedTokens: number;
  draftedTokens: number;
  flopsSpeedup: number;
  draftFlops: number;
  targetFlops: number;
  cache: ReturnType<typeof cacheStats>;
  rounds: number;
} {
  const acceptanceRate = state.totalDrafted ? state.totalAccepted / state.totalDrafted : 0;
  let verifyPositions = 0;
  let verifyFlops = 0;
  let draftFlops = 0;
  for (const r of state.rounds) {
    verifyPositions += r.targetPositions;
    verifyFlops += r.targetFlops;
    draftFlops += r.draftFlops;
  }
  const flopsPerPos = verifyPositions ? verifyFlops / verifyPositions : 0;
  const generated = Math.max(0, state.tokens.length - state.promptLen);
  const arFlops = flopsPerPos * generated;
  const specFlops = verifyFlops + draftFlops;
  const speedup = specFlops > 0 ? arFlops / specFlops : 1;

  return {
    acceptanceRate,
    committedTokens: generated,
    draftedTokens: state.totalDrafted,
    flopsSpeedup: speedup,
    draftFlops: state.totalDraftFlops,
    targetFlops: state.totalTargetFlops,
    cache: cacheStats(state.targetCache),
    rounds: state.rounds.length,
  };
}

export { sampleToken, createGPT, parameterCount, type GPTConfig };
