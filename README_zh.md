<div align="center">

# ⚡ SPECLENS

### 推测解码与 KV 缓存显微镜

[![CI](https://github.com/ziyiyang2000/speclens/actions/workflows/ci.yml/badge.svg)](https://github.com/ziyiyang2000/speclens/actions/workflows/ci.yml)

**[打开显微镜 →](https://ziyiyang2000.github.io/speclens/)** · [English](README.md)

在浏览器里观察大语言模型推测解码：小草稿模型提案、大目标模型一次验证、按 `min(1, q/p)` 接受或从残差分布采样，并可视化 KV 缓存占用与 FLOPs 加速估计。

</div>

> Speclens 是教学规模的推理演示：字符级词表、短上下文，草稿模型和目标模型都在合成故事语料上训练过。实现了真实的推测解码接受规则与 KV 缓存机制，但不是生产推理服务，也不宣称前沿系统的墙钟加速。

## 特性

- Leviathan/Chen 风格推测采样
- 分层 KV 缓存，拒绝时截断
- 草稿接受树与概率标注
- FLOPs 加速估计
- 中英双语，零运行时依赖
- 提示反馈：会跳过词表外的字符；超过 40 个词表内字符的提示会被截断。页面会说明这两种情况，而不是静默处理。

## 开发

```bash
npm ci
npm test
npm run dev
```

## 许可证

MIT © Ziyi Yang
