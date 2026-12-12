import type { SpecRound } from "../infer/speculative";

export function drawDraftTree(canvas: HTMLCanvasElement, round: SpecRound | null, itos: string[]): void {
  const ctx = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!round) {
    ctx.fillStyle = "#8a95b5";
    ctx.font = "13px Inter, sans-serif";
    ctx.fillText("Run a speculative round to see the draft tree.", 20, 40);
    return;
  }
  const n = round.draftTokens.length;
  const boxW = Math.min(70, (W - 40) / Math.max(n, 1) - 10);
  const y = H / 2;
  for (let i = 0; i < n; i++) {
    const step = round.steps[i];
    const x = 30 + i * ((W - 60) / n);
    // Draft tokens after the first rejection are proposed but never verified.
    const verified = step !== undefined;
    const accepted = verified && step.accepted;
    ctx.fillStyle = !verified
      ? "rgba(148, 163, 184, 0.16)"
      : accepted
        ? "rgba(52, 211, 153, 0.25)"
        : "rgba(248, 113, 113, 0.25)";
    ctx.strokeStyle = !verified ? "#64748b" : accepted ? "#34d399" : "#f87171";
    ctx.lineWidth = 2;
    roundRect(ctx, x, y - 28, boxW, 56, 10);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e7ecf8";
    ctx.font = "bold 16px ui-monospace, monospace";
    ctx.textAlign = "center";
    const token = step?.token ?? round.draftTokens[i]!;
    const ch = (itos[token] ?? "?").replace(/\n/g, "↵");
    ctx.fillText(ch, x + boxW / 2, y + 5);
    ctx.font = "10px Inter, sans-serif";
    ctx.fillStyle = "#8a95b5";
    const label = verified
      ? `p=${step.draftProb.toFixed(2)} q=${step.targetProb.toFixed(2)}`
      : "not verified";
    ctx.fillText(label, x + boxW / 2, y + 40);
    if (i < n - 1) {
      ctx.strokeStyle = "#475569";
      ctx.beginPath();
      ctx.moveTo(x + boxW + 2, y);
      ctx.lineTo(x + (W - 60) / n - 2, y);
      ctx.stroke();
    }
  }
  // committed strip
  ctx.textAlign = "left";
  ctx.fillStyle = "#8a95b5";
  ctx.font = "12px Inter, sans-serif";
  ctx.fillText("committed: " + round.committed.map((t) => JSON.stringify(itos[t] ?? "?")).join(" "), 20, 24);
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

export function drawCache(
  canvas: HTMLCanvasElement,
  used: number,
  capacity: number,
  promptLen: number,
): void {
  const ctx = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const pad = 24;
  const slotW = (W - pad * 2) / capacity;
  for (let i = 0; i < capacity; i++) {
    const x = pad + i * slotW;
    if (i < used) {
      ctx.fillStyle = i < promptLen ? "rgba(56, 189, 248, 0.7)" : "rgba(52, 211, 153, 0.75)";
    } else {
      ctx.fillStyle = "rgba(148, 163, 184, 0.12)";
    }
    ctx.fillRect(x + 1, H / 2 - 24, Math.max(slotW - 2, 1), 48);
  }
  ctx.fillStyle = "#8a95b5";
  ctx.font = "12px Inter, sans-serif";
  ctx.fillText(`prompt`, pad, H / 2 + 44);
  ctx.fillStyle = "#38bdf8";
  ctx.fillRect(pad + 48, H / 2 + 34, 12, 12);
  ctx.fillStyle = "#8a95b5";
  ctx.fillText(`generated`, pad + 80, H / 2 + 44);
  ctx.fillStyle = "#34d399";
  ctx.fillRect(pad + 148, H / 2 + 34, 12, 12);
}

export function drawSpeedup(canvas: HTMLCanvasElement, history: number[]): void {
  const ctx = canvas.getContext("2d")!;
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (history.length < 1) return;
  const pad = 28;
  const max = Math.max(2, ...history);
  ctx.strokeStyle = "rgba(148,163,184,0.35)";
  ctx.setLineDash([4, 4]);
  const y1 = H - pad - (1 / max) * (H - pad * 2);
  ctx.beginPath();
  ctx.moveTo(pad, y1);
  ctx.lineTo(W - pad, y1);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = "#34d399";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < history.length; i++) {
    const x = pad + (i / Math.max(history.length - 1, 1)) * (W - pad * 2);
    const y = H - pad - (history[i]! / max) * (H - pad * 2);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.fillStyle = "#8a95b5";
  ctx.font = "11px Inter, sans-serif";
  ctx.fillText("1×", 4, y1 + 4);
  ctx.fillText(max.toFixed(1) + "×", 4, pad);
}
