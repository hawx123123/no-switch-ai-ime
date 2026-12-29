# 流韵输入法 · FluxIME (`v0.12.0` / `no-switch-ai-ime`)

> **Zero `Shift` toggling. Zero GPU VRAM (`0 MB`). ONE Single `87.2 MB` Unified Chinese-English Causal LM (`0` legacy Seq2Seq, `0` `366 MB .gram`!).**
>
> **流韵输入法（FluxIME）** 是一款专为 Windows 打造的 **100% 本地离线、纯 CPU（`0 MB` 显存）免切换中英混输输入法**。`v0.12.0` 正式演进为**单脑统一双模态架构**：以全新自训的 **`87.2 MB` 61M 中英联合词表（`12,288`）单脑 Causal LM**，彻底取代旧版 `117.2 MB` Seq2Seq + `66.6 MB` 纯中文双模型，原生同权重支持 **中英双轨 Pinyin-DAG 束搜索 + Prefix-LM 纠错降噪**、逐键增量 KV-Cache（`23 ms` P50）、即插即用 `dicts/` 专业/个人词库、零冲突微信/谷歌效率扩展与原生 Windows C++20 TSF 壳。

---

## What's New in `v0.12.0` (Single-Brain Unified Architecture) / 本版核心突破

- **ONE Single `87.2 MB` Unified 61M Brain (Retiring Both `117 MB` v9 + `66 MB` v11!)**:
  - **Architecture**: `12L × 640d` GQA (`10Q/2KV`) + SwiGLU (`1792`) + RoPE + RMSNorm + Weight-Tied Embedding (100% standard `LlamaForCausalLM` compatible).
  - **Unified 12,288 Vocabulary**: Exact `0..8191` atomic single-character Hanzi slots + `<CTX>/<RAW>/<OUT>/<SEP>` dual-mode control tokens + `4,092` case-preserving pure-ASCII subwords.
  - **Zero-Leakage Joint Pretraining (`1.74B` tokens + `450k` Prefix-LM denoising pairs)**: Converged to `val_lm_ppl = 11.741`, `val_zh_ppl = 12.935` (`-1.05` below `v11.0`), `denoise_ppl = 1.592`.
  - **High-Precision Hybrid Quantization**: Per-Channel `QInt8` MatMul + `FP16` packing on Embedding & 12 SwiGLU `down_proj` layers (`87.20 MB`, `100%` top-1 parity with FP32).
  - **Massive Footprint Reduction**: Model disk size **`-56.8%`** (`202 MB → 87.2 MB`), steady RSS RAM **`-118.7 MB`** (`485 MB → 366.3 MB`), portable ZIP **`-73.8 MB`** (`265.1 MB → 191.3 MB`), idle keystroke P50 **`23.2 ms`** (`xiufubug → 修复bug` in **`9.8 ms`**).
- **Same-Weights Dual-Mode Inference**:
  - **Mode 1 (Dual-Lane ZH Pinyin + EN BPE DAG + Incremental KV-Cache)**: Handles glued/spaced pure Chinese (`womingtianzaoshangfeixianchuchai → 我明天早上飞西安出差`), glued/spaced mixed ZH+EN (`xiufubug → 修复bug`, `woyongpythonxiedaima → 我用Python写代码`, `wanshang 9pm shang Discord kai hei`), partial jianpin, and pluggable `dicts/` Lattice Shortcut Edges.
  - **Mode 2 (Prefix-LM Denoiser)**: Same single ONNX session repairs physical typos and noisy streams when DAG coverage degrades.
  - **L0 Pure-English & Code Guard (`100.0%` zero over-sinicization)** + **`SpanShield`** structural preservation for Markdown, code comments, URLs, paths, and CLI commands.
- **Pluggable `dicts/` Personal & Domain Lexicons**:
  - Drop any `.txt` / `.tsv` / `.dict.yaml` / `.sqlite` word list into `dicts/` for automatic hot-reload multi-character Lattice Shortcut injection (zero retraining required), or add entries directly via the desktop Home tab.
- **Zero-Collision Ergonomics (Strictly Bypassed in CAD / 3D / Games)**:
  - Strict `v`-mode calculator / RMB uppercase / date (`^v[0-9(]` only — zero collision with `v`, `vscode`, `view`);
  - `rq` / `sj` / `xq` quick date/time, trailing lightweight Emoji suggestions, `[` / `]` first/last-char word picking, `Ctrl+1..7` forget mislearned phrase, optional double-pinyin & southern fuzzy pinyin toggles;
  - Graceful Win32 named-mutex takeover between headless TSF bridge and portable assistant UI.

---

## Unified Benchmarks / 统一口径盲测成绩单

> Measured identically on **Windows Intel Core i5-12450H pure CPU (`0 MB` GPU VRAM)** on a 6,000-case neutral multi-track suite (**84.7% pure Chinese across 23 domains + hard homophone reranking + 15.3% mixed ZH-EN / CLI / typo / structural boundary**).

| Model Configuration (`i5-12450H` Pure CPU) | Model Footprint | Peak RAM | Pure-ZH 23-Domain (2,000 glued) | Hard Homophone Rerank (2,000) | End-to-End Mixed/Typo (1,400) | Mixed / CLI / Boundary (600) | **6,000-Case Micro Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FluxIME v9.0-4L` (Lite, no `.gram`) | `136 MB` | `~340 MB` | `51.40%` | `49.90%` | `49.21%` | `65.17%` | `51.67%` |
| `FluxIME v9.0-4L` (Full + `366MB .gram`) | `502 MB` | `~700 MB` | `59.10%` | `49.90%` | `52.50%` | `65.33%` | `55.12%` |
| `FluxIME v11.0` Dual-Track (ZERO `.gram`) | `202 MB` | `485 MB` | **`71.70%`** | `75.35%` | `45.36%` | `61.33%` | **`65.73%`** |
| **`FluxIME v12.0` Single-Brain (ONE Model!)** | **`87.2 MB`** | **`366 MB`** | **`71.70%`** | **`76.90%`** *(+1.55%)* | `43.36%` | `55.67%` *(L0 EN `100%`)* | **`65.22%`** |

---

## Quick Start / 快速上手

### Option 1A: 绿色免安装体验助手版（尝鲜零门槛 — 双击即用，退出无痕！）
1. Download **`FluxIME_v0.12.0_Windows_Portable_Assistant.zip`** (`~191 MB`) from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) and unzip to any folder.
2. Keep Windows on its built-in **English (`ENG`)** layout and double-click **`FluxIME_绿色体验版.exe`** — start typing Chinese, English, or mixed sentences with **zero `Shift` toggling**!
3. **100% Zero-Footprint**: Writes zero registry keys and installs zero system DLLs; right-click tray → **退出 (Quit)** and delete the folder to remove cleanly.

### Option 1B: 含原生 TSF 壳单脑旗舰版（主力推荐 — 零 `.bat` 图形配置）
1. Download **`FluxIME_v0.12.0_Windows_SingleBrain_Flagship_TSF.zip`** (`~203 MB`) from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) and unzip to a local folder.
2. Double-click **`FluxIME_一键安装配置.exe`** → click **「一键安装原生 TSF 输入法 + 开启静默开机自启」** → press `Win + Space` to switch to **流韵输入法**.

### Option 2: Run from Source (Python 3.10+)
```bash
git clone https://github.com/hawx123123/no-switch-ai-ime.git
cd no-switch-ai-ime
pip install -r requirements.txt

# Place `v12_unified_int8.onnx`, `v12_unified_config.json`, `v12_unified_vocab_12288.json` in ./onnx_v12_unified/
python -m infer.tray_converter_v6
# Or headless TSF bridge daemon:
python -m infer.tray_converter_v6 --bridge-only
```

---

## License & Third-Party Attributions
- **FluxIME Code, Single-Brain v12 Architecture & Training Pipeline**: **Apache License 2.0** (see [`LICENSE`](./LICENSE)).
- **Optional Rime Runtime & Base Dictionary** (not stored in Git history):
  - `librime` — **BSD-3-Clause** ([rime/librime](https://github.com/rime/librime))
  - `rime-wanxiang` base dictionary — **CC-BY-4.0** by [amzxyz](https://github.com/amzxyz/RIME-LMDG)
