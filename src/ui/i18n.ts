export type Lang = "en" | "zh";

const dict = {
  en: {
    tagline: "Speculative Decoding & KV-Cache Microscope",
    tabSpec: "Speculative",
    tabCache: "KV-cache",
    tabCompare: "Compare",
    ready: "ready",
    prompt: "Prompt",
    gamma: "Draft length γ",
    temperature: "Temperature",
    prefill: "Prefill",
    round: "Run one round",
    runN: "Run N rounds",
    rounds: "Rounds",
    draftTree: "Draft acceptance tree",
    draftHint:
      "The draft model proposes γ tokens. Green = accepted by the target; red = rejected (a residual token is sampled instead). A bonus token is always committed at the end of a fully-accepted draft.",
    metrics: "Inference metrics",
    acceptRate: "Acceptance rate",
    speedup: "Estimated FLOPs speedup",
    drafted: "Drafted tokens",
    committed: "Committed tokens",
    draftParams: "Draft parameters",
    targetParams: "Target parameters",
    cacheTitle: "Target KV-cache occupancy",
    cacheHint:
      "Autoregressive decoding stores key/value activations for every past token so each new step only attends to the new query. Speculative verification appends a whole draft suffix in one target forward, then truncates on rejection.",
    used: "Used slots",
    capacity: "Capacity",
    bytes: "Approx. bytes",
    sequence: "Committed sequence",
    history: "Round history",
    skippedChars: "Skipped {n} character(s) that are not in the vocabulary.",
    truncatedPrompt: "Only the first {n} in-vocabulary characters are used.",
    promptTooShort: "Fewer than 2 vocabulary characters remain, so the previous sequence was kept.",
    footer:
      "Speclens is a teaching-scale speculative decoding demo: a tiny draft GPT and a slightly larger target GPT, character tokens, short context. Same algorithm family used to accelerate frontier LLM inference — not a production serving stack.",
  },
  zh: {
    tagline: "推测解码与 KV 缓存显微镜",
    tabSpec: "推测解码",
    tabCache: "KV 缓存",
    tabCompare: "对比",
    ready: "就绪",
    prompt: "提示",
    gamma: "草稿长度 γ",
    temperature: "温度",
    prefill: "预填充",
    round: "跑一轮",
    runN: "跑 N 轮",
    rounds: "轮数",
    draftTree: "草稿接受树",
    draftHint:
      "草稿模型提出 γ 个 token。绿色 = 目标模型接受；红色 = 拒绝（改从残差分布采样）。若草稿全部接受，还会额外提交一个 bonus token。",
    metrics: "推理指标",
    acceptRate: "接受率",
    speedup: "估计 FLOPs 加速比",
    drafted: "草稿 token 数",
    committed: "已提交 token 数",
    draftParams: "草稿模型参数量",
    targetParams: "目标模型参数量",
    cacheTitle: "目标模型 KV 缓存占用",
    cacheHint:
      "自回归解码会缓存每个历史 token 的 K/V，使每一步只需计算新的 query。推测验证用一次目标前向追加整段草稿，拒绝时再截断。",
    used: "已用槽位",
    capacity: "容量",
    bytes: "大约字节数",
    sequence: "已提交序列",
    history: "轮次历史",
    skippedChars: "已跳过 {n} 个不在词表中的字符。",
    truncatedPrompt: "只使用前 {n} 个词表内字符。",
    promptTooShort: "词表内剩余字符少于 2 个，因此保留了原来的序列。",
    footer:
      "Speclens 是教学规模的推测解码演示：一个很小的草稿 GPT 和一个稍大的目标 GPT，字符级词表、短上下文。算法族与加速前沿 LLM 推理相同，但不是生产级推理服务。",
  },
} as const;

export type I18nKey = keyof typeof dict.en;
export function t(lang: Lang, key: I18nKey): string {
  return dict[lang][key];
}
export function applyLang(lang: Lang): void {
  document.querySelectorAll<HTMLElement>("[data-i18n]").forEach((el) => {
    const key = el.dataset.i18n as I18nKey;
    if (key && key in dict.en) el.textContent = t(lang, key);
  });
}
