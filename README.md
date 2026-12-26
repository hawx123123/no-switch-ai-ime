# No-Switch AI IME (`v6_neural`) — 无切换中英混输本地小模型输入法

> **Zero `Shift` toggling. Zero GPU VRAM (`0 MB`). 15 ms pure-CPU neural Chinese-English mixed input that never jams AutoCAD (`e`/`tr`), Photoshop (`v`/`b`), Excel (`12345`), or Steam games (`WASD`).**
>
> **从此告别 `Shift` / `Win+空格` 来回切换！纯 CPU 本地运行（`0 MB` 显存、`~180 MB` 内存、短词 `15 ms`），彻底解决 AutoCAD 单键命令卡汉字、游戏 `WASD` 卡输入法、以及中英混输频繁切换的痛点。**

---

## Why This Project? / 为什么做这个项目？

Traditional Chinese IMEs (Sogou / WeChat / Rime) force a binary **Chinese mode vs. English mode** toggle (`Shift`). In daily work:
- Pressing `e` (ERASE) or `tr` (TRIM) in **AutoCAD** accidentally outputs Chinese;
- Holding `WASD` or `Shift` in **Steam / FPS games** gets hijacked by the IME;
- Typing mixed sentences like `wanshang 9pm shang Discord kai hei da liang ba Valorant` or `GPT nihao wo shi gemini` requires constant mode switching.

Meanwhile, existing LLM-based IMEs either rely on slow cloud APIs or eat **2–4 GB GPU VRAM**, making them unusable alongside games, Blender, or laptops.

**No-Switch AI IME** takes a different engineering path:
- **Keep Windows on English keyboard (`ENG`) permanently** — `Shift` is 100% liberated for uppercase, CAD/PS modifiers, and game sprint/crouch!
- **45M Deep-Encoder Shallow-Decoder (`8+2L × 512d`) ONNX INT8 model (`83 MiB`)** trained from scratch on 3.62M clean public mixed sentences for **< $5 USD** on cloud GPUs.
- **Dual-Mode Windows Assistant (`v6.5`)**:
  - **WeChat / Notepad / Office / Excel / Browsers**: *Zero-Backspace Pre-Edit Mode* — letters stay inside the sleek Windows 11 rounded dark floating card until confirmed (`Tab` / Double-Space / `1~7` / click), while standalone numbers (`12345`) pass straight through natively.
  - **Steam / PC Games**: *Game Combat Silence Gate* — 100% silent while gaming (`WASD`, `1234`, `QWER`, `E/F/R` NEVER pop up a card!); automatically activates only when you press **`Enter`** (or `Y`/`T` in Settings) to open in-game chat, and returns to silence after sending (`Enter` / `Esc`).
  - **AutoCAD / Photoshop / Blender**: *Zero-Intercept Passthrough* — single/2-letter commands (`e`, `l`, `tr`, `co`, `v`, `b`) and coordinate digits (`100,200`) pass through in `0.00 ms` with zero popup; typing 3+ letters inside CAD `MTEXT` floats a topmost non-activating (`WS_EX_NOACTIVATE`) candidate card!
- **Local Self-Learning Word Frequency** (`user_freq.json`) + **Editable Hotword Dictionary** (`user_dict.json`) + **< 0.04 ms English Whole-Word Completion** (`Starb → Starbucks`).
- **Auto-Yield to Chinese IMEs**: Detects active Chinese IME composition via Win32 `WM_IME_CONTROL` and sleeps automatically if you switch to Sogou / WeChat / Microsoft Pinyin.

---

## Architecture & Performance / 架构与实测指标

Tested on a standard Windows laptop CPU (**Intel Core i5-12450H, pure CPU, `0 MB VRAM`**) against strictly blind benchmarks (`benchmark_corpus_150.json` & `benchmark_corpus_500_v2.json`, zero-leakage filtered):

| Metric | Value | Notes |
|---|---|---|
| Architecture | `8 Enc + 2 Dec × 512d` Transformer | 45.09M params, KV-cached incremental decoder |
| INT8 Model Footprint | **83.0 MiB** | `enc 41.8 MiB + dec 41.1 MiB` (ONNX Dynamic INT8) |
| GPU VRAM Usage | **0 MB** | 100% pure CPU (`onnxruntime`) |
| Process RAM | **165 – 229 MB** | Under 1,300-case stress test |
| Short-Phrase Latency (`beam=6`) | **13 – 18 ms** | `bupian → 不偏 / 不骗 / 补片 / 布片 / 补篇 / 不片` |
| Full-Sentence Latency (`beam=4`) | **75.4 ms P50** / 164.7 ms P95 | 500-case mixed benchmark |
| 500-Case Blind Exact Match | **64.40%** Top-1 / **81.80%** Top-5 | **68.60%** case-insensitive · **94.40%** char accuracy |
| Pure EN / Code Accuracy | **100.0%** (`OverSin = 0 / 65`) | Zero accidental Chinese on English/CLI/commands |
| Hallucination Rate | **0.0%** | Strictly verified across 500 blind cases |

See [`MODEL_CARD.md`](./MODEL_CARD.md) for full category breakdowns, ablation history (`v1 → v6`), and why BERT rerankers and raw-pinyin LLMs underperformed our compact Cased Seq2Seq design.

---

## Quick Start / 快速上手

### Option 1: Portable Windows Release (No Python Needed)
1. Download **`no-switch-ai-ime-v0.6.7-win64-portable.zip`** from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) (includes standalone `AI混输v6.exe` + 83 MiB INT8 ONNX model).
2. Unzip anywhere (Unicode/Chinese folder paths supported) and double-click `AI混输v6.exe`.
3. Keep Windows on English keyboard (`ENG`), minimize the control window, and start typing!

### Option 2: Run from Source (Python 3.10+)
```bash
git clone https://github.com/hawx123123/no-switch-ai-ime.git
cd no-switch-ai-ime
pip install -r requirements.txt

# Download `onnx_v6_prod_int8.zip` from GitHub Releases and unzip into ./onnx_v6_prod/
python infer/tray_converter_v6.py
```

### Controls Cheat Sheet / 快捷键速查（可在「快捷键与设置」页自由修改）
| Action | Default Shortcut |
|---|---|
| Commit `#1 [AI]` candidate | **Single `Space`** (WeChat/Sogou muscle memory; pure English auto-keeps trailing space!) · `Tab` · `1` · Mouse click |
| Pick candidate `#2 ~ #7` on current page | Top-row `2`–`7` · Arrow keys + `Space`/`Tab`/`Enter` · Mouse click |
| Page Up / Page Down candidates (2–3 pages) | Main keyboard **`-` / `+` (`=`)** · `PgUp` / `PgDn` · Click `‹ / ›` |
| Commit raw English verbatim (Pre-Edit) | `Enter` |
| Cancel & clear floating card | `Esc` |
| Force convert pre-existing text | `Alt + Q` (customizable in Settings tab) |

---

## Reproducing Training / 复现训练流水线

The complete zero-leakage data factory (`data_factory/`), Flash-SDPA PyTorch trainer with dynamic token bucketing (`train/train_v4_model_a.py`), ONNX + INT8 exporter (`train/export_onnx_int8.py`), and dual-blind evaluator (`train/eval_benchmark.py`) are included in this repo. Training `v6` (`8+2L × 512d`, 3.62M samples) takes ~2.5 hours on a single A100-40GB (~$1–2 cloud GPU cost).

---

## Roadmap / 路线图
- [x] `v6` 45M `8+2L×512d` pure-CPU INT8 engine (`0 MB VRAM`, `15 ms` short phrases)
- [x] `v6.5` Windows 11 rounded dark floating UI, zero-backspace desktop pre-edit, AutoCAD/PS/Steam zero-intercept passthrough, local self-learning word frequency
- [ ] Native system tray icon & customizable hotkeys
- [ ] Rust / C++ native shell + ONNX Runtime C API (target `< 95 MB` bundle, `< 110 MB` RAM)
- [ ] Optional Windows TSF (Text Services Framework) native IME plugin
- [ ] Community domain hotword packs (CAD / Architecture / Software Dev / Gaming)

## License
Code is licensed under the **Apache License 2.0** (see [`LICENSE`](./LICENSE)). Model weights and benchmark suites are documented in [`MODEL_CARD.md`](./MODEL_CARD.md).
