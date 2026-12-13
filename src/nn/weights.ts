/** Pretrained character-level weights for the draft and target models. */
import bundle from "./weights.json";
import type { GPT } from "./gpt";

interface Packed {
  chars: string[];
  weights: Record<string, number[] | number[][]>;
}

function load(model: GPT, packed: Packed, itos: string[]): void {
  if (packed.chars.join("\u0000") !== itos.join("\u0000")) throw new Error("weight vocabulary mismatch");
  const w = packed.weights;
  const set = (dst: Float32Array, src: number[] | undefined, name: string) => {
    if (!src || src.length !== dst.length) throw new Error(`weight shape mismatch: ${name}`);
    dst.set(src);
  };
  set(model.wte, w.wte as number[], "wte");
  set(model.wpe, w.wpe as number[], "wpe");
  set(model.lnfG, w.lnfG as number[], "lnfG");
  set(model.lnfB, w.lnfB as number[], "lnfB");
  set(model.lmHead, w.lmHead as number[], "lmHead");
  const layers = ["ln1g", "ln1b", "ln2g", "ln2b", "wQkv", "wProj", "w1", "b1", "w2", "b2"] as const;
  for (const key of layers) {
    const src = w[key] as number[][];
    const dst = model[key];
    if (src.length !== dst.length) throw new Error(`layer count mismatch: ${key}`);
    for (let l = 0; l < dst.length; l++) set(dst[l]!, src[l], `${key}[${l}]`);
  }
}

export function loadPretrained(draft: GPT, target: GPT, itos: string[]): void {
  load(draft, bundle.draft as Packed, itos);
  load(target, bundle.target as Packed, itos);
}
