import "./style.css";
import {
  createSpecState,
  defaultSpecConfig,
  prefill,
  speculativeRound,
  metrics,
  modelInfo,
  type SpecState,
  type SpecRound,
} from "./infer/speculative";
import { applyLang, t, type Lang } from "./ui/i18n";
import { drawDraftTree, drawCache, drawSpeedup } from "./ui/draw";
import { encodePromptSkipping } from "./infer/prompt";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const CORPUS = `the cat sat on the mat and the dog ran to the hen
once upon a time a tiny cat sat on a mat
the sun was hot and the cat sat in the shade
`;

function buildVocab(text: string) {
  const chars = [...new Set(text)].sort();
  const stoi = new Map<string, number>();
  chars.forEach((c, i) => stoi.set(c, i));
  return { stoi, itos: chars };
}

const { stoi, itos } = buildVocab(CORPUS + "abcdefghijklmnopqrstuvwxyz \n");

const ui = {
  lang: "en" as Lang,
  state: null as SpecState | null,
  lastRound: null as SpecRound | null,
  speedupHist: [] as number[],
  promptNote: null as null | { skipped: number; truncated: boolean; tooShort: boolean },
};

const PROMPT_LIMIT = 40;

function renderPromptNote() {
  const note = $("prompt-note");
  const n = ui.promptNote;
  if (!n) {
    note.textContent = "";
    note.hidden = true;
    return;
  }
  const parts: string[] = [];
  if (n.skipped > 0) parts.push(t(ui.lang, "skippedChars").replace("{n}", String(n.skipped)));
  if (n.truncated) parts.push(t(ui.lang, "truncatedPrompt").replace("{n}", String(PROMPT_LIMIT)));
  if (n.tooShort) parts.push(t(ui.lang, "promptTooShort"));
  note.textContent = parts.join(" ");
  note.hidden = parts.length === 0;
}

function showTab(name: string) {
  document
    .querySelectorAll<HTMLElement>(".tab")
    .forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  for (const v of ["spec", "cache", "compare"]) $(`view-${v}`).classList.toggle("hidden", v !== name);
}
document.querySelectorAll<HTMLElement>(".tab").forEach((b) => (b.onclick = () => showTab(b.dataset.tab!)));

function bindSlider(id: string, outId: string, fmt: (n: number) => string) {
  const el = $<HTMLInputElement>(id);
  const out = $<HTMLOutputElement>(outId);
  const sync = () => (out.textContent = fmt(Number(el.value)));
  el.addEventListener("input", sync);
  sync();
  return el;
}
const gammaEl = bindSlider("gamma", "gamma-val", String);
const tempEl = bindSlider("temp", "temp-val", (n) => n.toFixed(2));
const nRoundsEl = bindSlider("nrounds", "nrounds-val", String);

function encodePrompt(text: string) {
  return encodePromptSkipping(text, stoi, PROMPT_LIMIT);
}

function boot() {
  const cfg = defaultSpecConfig(itos.length);
  ui.state = createSpecState(cfg, 11, itos);
  const info = modelInfo(ui.state);
  $("status").textContent =
    `draft ${info.draftParams.toLocaleString()} · target ${info.targetParams.toLocaleString()}`;
  doPrefill();
}

function doPrefill() {
  if (!ui.state) return;
  const encoded = encodePrompt(($("prompt") as HTMLTextAreaElement).value || "the cat sat");
  const ids = encoded.ids;
  if (ids.length < 2) {
    ui.promptNote = { skipped: encoded.skipped, truncated: encoded.truncated, tooShort: true };
    renderPromptNote();
    return;
  }
  ui.promptNote =
    encoded.skipped > 0 || encoded.truncated
      ? { skipped: encoded.skipped, truncated: encoded.truncated, tooShort: false }
      : null;
  renderPromptNote();
  prefill(ui.state, ids);
  ui.lastRound = null;
  ui.speedupHist = [];
  render();
}

function runRound() {
  if (!ui.state || ui.state.tokens.length === 0) doPrefill();
  if (!ui.state) return;
  try {
    ui.lastRound = speculativeRound(ui.state, Number(gammaEl.value), Number(tempEl.value));
    ui.speedupHist.push(metrics(ui.state).flopsSpeedup);
    render();
  } catch (e) {
    $("status").textContent = e instanceof Error ? e.message : String(e);
  }
}

function render() {
  if (!ui.state) return;
  const m = metrics(ui.state);
  const info = modelInfo(ui.state);
  drawDraftTree($("tree") as HTMLCanvasElement, ui.lastRound, itos);
  drawCache($("cache") as HTMLCanvasElement, m.cache.used, m.cache.capacity, ui.state.promptLen);
  drawSpeedup($("speedup") as HTMLCanvasElement, ui.speedupHist);

  const seq = $("seq");
  seq.innerHTML = "";
  ui.state.tokens.forEach((id, i) => {
    const span = document.createElement("span");
    span.className = "tok" + (i >= ui.state!.promptLen ? " new" : "");
    span.textContent = (itos[id] ?? "?").replace(/ /g, "·").replace(/\n/g, "↵");
    seq.appendChild(span);
  });

  const metricHtml = `
    <dt data-i18n="acceptRate">${t(ui.lang, "acceptRate")}</dt><dd>${(m.acceptanceRate * 100).toFixed(1)}%</dd>
    <dt data-i18n="speedup">${t(ui.lang, "speedup")}</dt><dd>${m.flopsSpeedup.toFixed(2)}×</dd>
    <dt data-i18n="drafted">${t(ui.lang, "drafted")}</dt><dd>${m.draftedTokens}</dd>
    <dt data-i18n="committed">${t(ui.lang, "committed")}</dt><dd>${m.committedTokens}</dd>
    <dt data-i18n="draftParams">${t(ui.lang, "draftParams")}</dt><dd>${info.draftParams.toLocaleString()}</dd>
    <dt data-i18n="targetParams">${t(ui.lang, "targetParams")}</dt><dd>${info.targetParams.toLocaleString()}</dd>
  `;
  $("metrics").innerHTML = metricHtml;
  $("compare-metrics").innerHTML = metricHtml;
  $("cache-metrics").innerHTML = `
    <dt data-i18n="used">${t(ui.lang, "used")}</dt><dd>${m.cache.used}</dd>
    <dt data-i18n="capacity">${t(ui.lang, "capacity")}</dt><dd>${m.cache.capacity}</dd>
    <dt data-i18n="bytes">${t(ui.lang, "bytes")}</dt><dd>${m.cache.bytes.toLocaleString()}</dd>
  `;

  $("history").innerHTML = ui.state.rounds
    .map((r, i) => {
      const acc = r.steps.filter((s) => s.accepted).length;
      return `#${i + 1}: drafted ${r.draftTokens.length}, accepted ${acc}/${r.steps.length}, committed ${r.committed.length}, reject@${r.rejectedFrom}`;
    })
    .join("<br/>");
}

$("prefill").onclick = () => doPrefill();
$("round").onclick = () => runRound();
$("runN").onclick = () => {
  const n = Number(nRoundsEl.value);
  for (let i = 0; i < n; i++) runRound();
};
$("lang").onclick = () => {
  ui.lang = ui.lang === "en" ? "zh" : "en";
  $("lang").textContent = ui.lang === "en" ? "中文" : "EN";
  applyLang(ui.lang);
  render();
  renderPromptNote();
};

applyLang(ui.lang);
boot();
