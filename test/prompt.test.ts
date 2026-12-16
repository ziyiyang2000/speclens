import { describe, expect, it } from "vitest";
import { encodePromptSkipping } from "../src/infer/prompt";

describe("prompt encoding", () => {
  const stoi = new Map([
    ["a", 0],
    ["b", 1],
    [" ", 2],
  ]);

  it("skips characters outside the vocabulary and counts them", () => {
    expect(encodePromptSkipping("aXb!", stoi, 40)).toEqual({ ids: [0, 1], skipped: 2, truncated: false });
  });

  it("reports when the prompt is cut to the length limit", () => {
    const r = encodePromptSkipping("ababab", stoi, 4);
    expect(r.ids).toEqual([0, 1, 0, 1]);
    expect(r.truncated).toBe(true);
    expect(encodePromptSkipping("abab", stoi, 4).truncated).toBe(false);
  });
});
