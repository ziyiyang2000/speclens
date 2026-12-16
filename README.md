<div align="center">

# ⚡ SPECLENS

### Speculative Decoding & KV-Cache Microscope

[![CI](https://github.com/ziyiyang2000/speclens/actions/workflows/ci.yml/badge.svg)](https://github.com/ziyiyang2000/speclens/actions/workflows/ci.yml)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178c6)
![Dependencies](https://img.shields.io/badge/runtime%20dependencies-0-success)
![License](https://img.shields.io/badge/license-MIT-green)

[中文说明](README_zh.md) · **[Open the microscope →](https://ziyiyang2000.github.io/speclens/)**

**See how speculative decoding accelerates LLM inference — draft, verify, accept/reject — with a live KV-cache.**
Speclens pairs a tiny draft GPT with a larger target GPT, runs Leviathan/Chen-style speculative sampling,
and visualises the acceptance tree, cache occupancy and estimated FLOPs speedup. Everything runs locally
in your browser.

</div>

![Speclens speculative decoding](docs/speculative.png)

> Speclens is a teaching-scale inference demo: character tokens, short context, and small draft and target
> models trained on a synthetic story corpus. It implements the real speculative-decoding acceptance rule and KV-cache mechanics, but it is
> not a production serving stack and does not claim wall-clock speedups of frontier systems.

## Highlights

- **Speculative decoding** — draft γ tokens with a small model; verify all γ+1 positions in one target forward; accept with `min(1, q/p)`; on rejection sample from `norm(max(0, q−p))`.
- **KV-cache** — incremental key/value storage per layer; truncate on rejection; occupancy visualisation (prompt vs generated slots).
- **Prompt feedback** — characters outside the character vocabulary are skipped, and a prompt longer than 40 in-vocabulary characters is cut; the page reports both instead of doing it silently.
- **Acceptance tree** — per-token draft/target probabilities, accept probability and accept/reject colouring.
- **FLOPs accounting** — compare estimated autoregressive target cost vs draft+verify cost.
- **Two GPT sizes** — draft ≈ 1 layer / d=32; target ≈ 2 layers / d=64 (configurable in code).
- **Bilingual UI** — English and 中文.
- **Zero runtime dependencies** — TypeScript + Canvas 2D, GitHub Pages via CI.

## Algorithm (one round)

```
1. Draft model proposes x₁…xγ autoregressively (with its KV-cache).
2. Target model scores the prompt tip + draft in one forward (γ+1 positions).
3. For i = 1…γ:
     accept xᵢ with probability min(1, qᵢ(xᵢ)/pᵢ(xᵢ))
     on first reject: sample from norm(max(0, qᵢ − pᵢ)) and stop.
4. If all accepted, sample one bonus token from the target's next distribution.
5. Commit accepted (+ bonus/residual) tokens; rebuild caches to the new length.
```

## Develop

```bash
npm ci
npm test
npm run dev
```

## License

MIT © Ziyi Yang
