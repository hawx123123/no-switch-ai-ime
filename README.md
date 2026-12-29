# 流韵输入法 · FluxIME (`v0.12.1` / `no-switch-ai-ime`)

> **Zero `Shift` toggling. Zero GPU VRAM (`0 MB`). Tri-Engine Pure-CPU Fusion (`v11 CharLM 66.6 MB` + Apache-2.0 `UER-102M` Stage-2 Reranker + `v9.0-Qwen4L 117.2 MB`), beating 630M LLMs at `19.9 ms` live keystroke P50 with zero clipboard clobbering!**
>
> **流韵输入法（FluxIME）** 是一款专为 Windows 打造的 **100% 本地离线、纯 CPU（`0 MB` 显存）免切换中英混输输入法**。`v0.12.1` 正式推出**三强融合架构 + 经典谷歌拼音克制极简手感深度重构**：第 1 阶段由 `v11` 字符级中文引擎以 **`19.9 ms` P50** 极速出词，停顿 `130 ms` 后由开源 **Apache-2.0 102M 中文 GPT-2（`uer/gpt2-chinese-cluecorpussmall`）** 经 LCP 共享前缀 KV-Cache 在后台异步精修长句与硬同音；中英混输/粘连混输（`xiufubug → 修复 bug`、`woyongpythonxiedaima → 我用 Python 写代码`）与代码/CLI 路由 `v9.0-Qwen4L` + `L0` 零误转护栏；全面升级为 Win32 原生 **`SendInput(KEYEVENTF_UNICODE)`** 无感上屏，绝不破坏用户剪贴板！

---

## What's New in `v0.12.1` (Tri-Engine + Google Pinyin UX Overhaul) / 本版核心突破

- **Tri-Engine Two-Stage Async Inference (Beats 630M `Qwen2.5-0.5B` on Pure CPU!)**:
  - **Stage 1 (`~19.9 ms` P50 live incremental KV-Cache)**: `v11` 66.6 MB single-char Chinese Causal LM runs constrained Pinyin-DAG beam search with exact keystroke-incremental KV reuse.
  - **Stage 2 (`~36.3 ms` P50 background refine after `130 ms` pause)**: Apache-2.0 `uer/gpt2-chinese-cluecorpussmall` (102M Per-Channel INT8 + FP16 ONNX, `130.1 MB`) performs LCP shared-prefix KV-Cache semantic reranking (`womingtianzaoshangfeixianchuchai` → `我明天早上飞西安出差`), cooperatively preemptible on the next keystroke.
  - **Mixed ZH+EN / Code / Typo Specialist**: `v9.0-Qwen4L` (`117.2 MB`) + `L0` Pure-English Guard + `SpanShield` structural preservation handles glued mixed input (`xiufubug → 修复 bug`), CLI commands, Markdown, and URLs with zero over-sinicization.
  - **Memory-Optimized ORT Runtime**: `ORT_ENABLE_BASIC` + arena-free loading + bounded 2-slot context KV cache keeps **all 3 resident neural models + Rime Lite + SQLite** at **`495.6 MB` idle / `522.8 MB` under 30-sentence stress** — virtually identical to old 2-model `v11.0` (`485 MB`).
- **Zero-Clipboard Native Commit & Win32 Hook Hardening**:
  - **Atomic `SendInput(KEYEVENTF_UNICODE)` (`~1 ms`)**: Normal commits never touch or wipe your Windows clipboard (screenshots, files, rich text stay 100% intact!). Safe clipboard fallback activates only for >120-char / multi-line strings with `GetClipboardSequenceNumber` deferred restore.
  - **Zero Focus Steal / Fullscreen Game Minimize**: Applies `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | SWP_FRAMECHANGED` before the first `deiconify()`.
  - **Rock-Solid Concurrency**: Single persistent latest-slot worker thread, `RLock`-protected `EngineV3` and atomic LRU `UserFreqStore` (with `%APPDATA%\FluxIME` read-only fallback), per-event fault-isolated Tk loop, cached HWND foreground tracking, and clean orphan `WM_KEYUP` suppression.
- **Classic Google Pinyin Restraint & Ergonomics**:
  - **Compact Single-Row 5-Candidate Bar**: DPI-scaled via `font.metrics("linespace")` (never clipped at 125%–200% scaling), `1~5` pick, `- / =` paging, `Ctrl+1~5` forget mislearned word.
  - **Smart Chinese Punctuation**: `, . ? ! ; :` after Chinese preedit auto-commits fullwidth `，。？！；：`, while automatically preserving ASCII punctuation in `http://`, `www.baidu.com`, `main.py`, and numbers.
  - **Zero-Surprise Defaults**: `Enter` always commits raw English, `CapsLock` bypasses preedit for uppercase English, `[` / `]` first/last-char word pick commits cleanly without polluting frequency memory, strict `v`-mode handles math (`v128*64`, `v(15+25)/2`), RMB uppercase (`v1234`), and dates (`vrq`/`vsj`/`vxq`) without hijacking bare `sj`/`rq`/`xq`, and custom CAD vs Game process whitelists are cleanly separated.
  - **Core Decoding Fixes**: Fixed `lue`/`nue` (`lvyougonglue → 旅游攻略`, `nuedai → 虐待`, zero `<UNK>`), apostrophe pinyin (`xi'an fang'an → 西安方案`), spaced jianpin/typos (`jt wsm bzd`), and long-context RoPE clamping.

---

## Benchmarks / 统一口径盲测成绩单

> Measured identically on **Windows Intel Core i5-12450H pure CPU (`0 MB` GPU VRAM)** on the **500-case stratified multi-track benchmark** (`167` Pure-ZH 23-Domain + `167` Hard Homophone Rerank + `116` End-to-End Mixed/Typo + `50` Mixed/CLI/Boundary):

| Model Configuration (`i5-12450H` Pure CPU) | Resident RAM | Live Keystroke P50 | Track A Pure-ZH (167) | Track B Hard Rerank (167) | Track C End-to-End (116) | Track D Mixed / CLI (50) | **500-Case Stratified Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FluxIME v11.0` Dual-Track (No UER) | `485 MB` | `~21 ms` | `73.65%` | `77.84%` | `52.59%` | `56.00%` | `68.40%` |
| `Qwen2.5-0.5B Q4_K_M` (630M, `llama.cpp`) | `530–720 MB` | `~900 ms` *(full)* | `74.85%` | `82.04%` | `50.86%` | `62.00%` | `70.40%` |
| **`FluxIME v12.1` Tri-Engine (`v11 + UER-102M + v9.0`)** | **`495.6 MB`** | **`19.9 ms`** *(S2 `36.3 ms`)* | **`74.25%`** | **`82.04%`** | **`54.31%`** | **`58.00%`** | **`70.60%` (#1)** |

---

## Quick Start / 快速上手

### Option 1A: 绿色免安装体验版（零注册表 · 双击即用 · 退出无痕）
1. Download **`FluxIME_v0.12.1_Windows_Portable_Assistant.zip`** (`~384 MB`) from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) and unzip to any folder.
2. Keep Windows on its built-in **English (`ENG`)** layout and double-click **`FluxIME_绿色体验版.exe`** — start typing Chinese, English, or mixed sentences with **zero `Shift` toggling**!
3. Right-click tray → **彻底退出** and delete the folder to remove with zero system trace.

### Option 1B: 含原生 TSF 壳一键安装旗舰版（系统级输入法体验）
1. Download **`FluxIME_v0.12.1_Windows_TriEngine_Flagship_TSF.zip`** (`~397 MB`) from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) and unzip to a local folder.
2. Double-click **`FluxIME_一键安装配置.exe`** → click **「一键安装原生 TSF 输入法 + 开启静默开机自启」** → press `Win + Space` to switch to **流韵输入法**.

### Option 2: Run from Source (Python 3.10+)
```bash
git clone https://github.com/hawx123123/no-switch-ai-ime.git
cd no-switch-ai-ime
pip install -r requirements.txt

# Place Tri-Engine ONNX models in ./onnx_v9_full_4L/, ./onnx_v11_charlm/, ./onnx_uer_gpt2/
python -m infer.tray_converter_v6
# Or headless TSF bridge daemon:
python -m infer.tray_converter_v6 --bridge-only
```

---

## License & Third-Party Attributions
- **FluxIME Code, Multi-Engine Inference & Training Pipeline**: **Apache License 2.0** (see [`LICENSE`](./LICENSE)).
- **Stage-2 Chinese Semantic Reranker Base**: `uer/gpt2-chinese-cluecorpussmall` — **Apache License 2.0** ([UER-py](https://github.com/dbiir/UER-py)).
- **Optional Rime Runtime & Base Dictionary** (not stored in Git history):
  - `librime` — **BSD-3-Clause** ([rime/librime](https://github.com/rime/librime))
  - `rime-wanxiang` base dictionary — **CC-BY-4.0** by [amzxyz](https://github.com/amzxyz/RIME-LMDG)
