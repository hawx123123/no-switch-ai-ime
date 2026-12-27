# No-Switch AI IME (`v8.0-Synergy`) — 无切换中英混输本地小模型输入法

> **Zero `Shift` toggling. Zero GPU VRAM (`0 MB`). 42 ms pure-CPU Lattice-Guided 45M + Rime Billion-Char Octagram IME that never jams AutoCAD (`e`/`tr`), Photoshop (`v`/`b`), Excel (`12345`), or Steam games (`WASD`).**
>
> **从此告别 `Shift` / `Win+空格` 来回切换！纯 CPU 本地运行（`0 MB` 显存、全量盲测 P50 **`42.0 ms`**），采用「45M 词图引导神经网络 + Rime 万象百亿字 `.gram` 语法模型」双向协同架构，彻底解决 AutoCAD 单键命令卡汉字、游戏 `WASD` 卡输入法以及中英混输频繁切换痛点。**

---

## What's New in `v0.8.0` (`v8.0-Synergy`) / 最新突破

- **Lattice-Guided 45M + Rime Wanxiang Octagram Synergy (`1 + 1 > 2`)**:
  - Integrates permissive open-source **`librime` + `librime-octagram`** (`BSD-3-Clause`) with **`amzxyz/rime-wanxiang`** 1.57M dictionary (`CC-BY-4.0`) and **`wanxiang-lts-zh-hans.gram`** billion-char LM (`CC-BY-4.0`, mmap-backed, ~26.5 MB private RAM).
  - Trains `v8` (`8+2L × 512d`, 45.1M, `max_src_len=384`) on 1.665M 3-benchmark zero-leakage rows tagged with span-aware Rime drafts (`25%` dynamic draft dropout), then co-scores clean pure-Chinese Rime drafts by reusing encoder cross-attention memory (`~6 ms`).
  - **Modular & Optional**: Automatically enables full `v8.0-Synergy` when `rime_pack/` is present alongside the executable, and seamlessly falls back to lightweight pure-45M mode (`83 MiB` INT8) if `rime_pack/` is omitted.
- **Record Scores Across All 3 Independent Blind Benchmarks** (`i5-12450H` pure CPU, `0 MB VRAM`):
  - `compose-test-3871.jsonl` (full 3,871 rows): **`51.30%`** Top-1 / **`62.34%`** Top-5 (**P50 `42.0 ms`**), with clean Chinese **`zh_t0_h0 = 67.8%`** (T5 `82.8%`) and **`zh_t0_h1 = 63.7%`** (T5 `82.0%`), beating both standalone `v7 (45M)` and standalone `Rime Wanxiang`.
  - Official **UnimeType `dev_zh_en_100.jsonl`**: **`55/100`** Relaxed (`54/100` Exact), **`9/10`** unspaced Chinese, **`6/10`** reconvert cycling (surpassing 4B's `4/10`), **`6/6`** English/CLI/anti-injection controls.
  - **`benchmark_corpus_500_v2.json`**: Pure Chinese **`85.0%`** Top-1 / **`100.0% (40/40)`** Top-5, **`79.8%`** overall Top-5, **`100%`** pure-English/code (`OverSin = 0`, `Halluc = 0`).

---

## Benchmarks / 公开盲测对比

### 1. vs. UnimeType Official Baselines (`dev_zh_en_100.jsonl` · `eval_zh_en.py`)

| Model / Engine | Params & Hardware | Exact | **Relaxed** | Convert (90) | Reconvert (10) | Controls (6) | Protected Spans (85) | Latency P50 / P90 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **no-switch `v8.0-Synergy`** | **45M + Rime** · Win CPU (`0 VRAM`) | **54/100** | **55/100** | **49/90** *(unspaced 9/10)* | **6/10 🏆** | **6/6** | 66/85 (77.6%) | **110.5 / 237.2 ms** |
| UnimeType 3.1 · 4B *(no-lattice)* | 4,000M (89×) · M5 Pro MLX GPU | 57/100 | 62/100 | 58/90 | 4/10 | 6/6 | 84/85 (98.8%) | 247.6 / 491.8 ms |
| UnimeType 3.1 · 4B *(+client lattice)* | 4,000M (89×) · M5 Pro MLX GPU | 78/100 | 78/100 | 74/90 | 4/10 | 6/6 | 84/85 (98.8%) | 264.3 / 503.5 ms |
| DeepSeek *(Cloud Eco)* | Cloud API + Full System Prompt | 81/100 | 88/100 | 82/90 | 6/10 | 6/6 | 85/85 (100%) | 484.1 / 940.8 ms |
| GPT-6.1-Terra *(Cloud Flagship)* | Cloud API + Full System Prompt | 92/100 | 94/100 | 88/90 | 6/10 | 6/6 | 85/85 (100%) | 1601.3 / 2330.7 ms |

### 2. vs. Zhiyi Models (`compose-test-3871.jsonl` + `benchmark_corpus_500_v2.json`)

| Bucket | Cases | **no-switch `v8.0-Synergy`** *(Top-1 / Top-5)* | **Zhiyi `0.5B Old`** *(11× params)* | **Zhiyi `0.5B New`** *(11× params)* | **Zhiyi `Feather 1225`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Our 500-Set Mixed Corpus** | 500 | 62.4% / **79.8%** *(Pure ZH 85% / T5 100%)* | 63.2% | **64.8%** | — |
| **Clean ZH · Normal (`zh_t0_h0`)** | 746 *(Fig2: 633)* | **67.8%** / **82.8%** | 69.5% ~ 72.5% | 70.3% ~ 72.9% | **71.2%** |
| **Clean ZH · Hard (`zh_t0_h1`)** | 600 *(Fig2: 562)* | **63.7%** / **82.0%** | 68.9% | 68.3% | **74.9%** |
| **Typo ZH · Normal (`zh_t1_h0`)** | 501 *(Fig2: 449)* | **71.3%** / **79.0%** | **85.3%** | 84.9% | 74.8% |
| **Typo ZH · Hard (`zh_t1_h1`)** | 961 *(Fig2: 851)* | 29.1% / 40.1% | 52.5% | **52.9%** | 46.3% |
| **Mixed ZH-EN · Normal (`mixed_t0_h0`)** | 140 | 71.4% / **86.4%** | 92.9% | **93.6%** | — |
| **Mixed ZH-EN · Hard (`mixed_t0_h1`)** | 180 | 77.2% / **86.1%** | 65.6% | **88.9%** | — |
| **Local Hardware & Pure-CPU P50** | — | **45M+Rime · 42.0 ms · 0 VRAM** | 0.5B Q4 · 200~1159 ms | 0.5B Q4 · 200~1159 ms | Sparse Small Model |

*(Zhiyi figures are cited from the author's published screenshots; `no-switch v8.0-Synergy` was measured strictly end-to-end on Windows Intel Core i5-12450H pure CPU, `0 MB VRAM`.)*

---

## Key Desktop Features / 桌面体验特性

- **Keep Windows on English keyboard (`ENG`) permanently** — `Shift` is 100% liberated for uppercase, CAD/PS modifiers, and game sprint/crouch!
- **WeChat / Notepad / Office / Excel / Browsers**: *Zero-Backspace Pre-Edit Mode* — letters stay inside the sleek Windows 11 rounded dark floating card until confirmed (`Space` / `Tab` / `1~7` / click), while standalone numbers (`12345`) pass straight through natively.
- **Steam / PC Games**: *Game Combat Silence Gate* — 100% silent while gaming (`WASD`, `1234`, `QWER`, `E/F/R` NEVER pop up a card!); automatically activates only when you press **`Enter`** to open in-game chat, and returns to silence after sending (`Enter` / `Esc`).
- **AutoCAD / Photoshop / Blender**: *Zero-Intercept Passthrough* — single/2-letter commands (`e`, `l`, `tr`, `co`, `v`, `b`) and coordinate digits (`100,200`) pass through in `0.00 ms` with zero popup.
- **Local Self-Learning Word Frequency** (`user_freq.json`) + **Editable Hotword Dictionary** (`user_dict.json`) + **< 0.04 ms English Whole-Word Completion** (`Starb → Starbucks`).
- **Auto-Yield to Chinese IMEs**: Detects active Chinese IME composition via Win32 `WM_IME_CONTROL` and sleeps automatically if you switch to Sogou / WeChat / Microsoft Pinyin.

---

## Quick Start / 快速上手

### Option 1: Portable Windows Release (No Python Needed)
1. Download the portable package from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) (or unzip `AI混输v8.0_Windows便携版_2026-12-27.zip`).
2. Unzip anywhere (Unicode/Chinese folder paths supported) and double-click `AI混输v8.0.exe`.
3. Keep Windows on English keyboard (`ENG`), minimize the control window, and start typing! *(Optional: delete `rime_pack/` to run in lightweight 83 MiB pure-45M mode.)*

### Option 2: Run from Source (Python 3.10+)
```bash
git clone https://github.com/hawx123123/no-switch-ai-ime.git
cd no-switch-ai-ime
pip install -r requirements.txt

# 1. Download `onnx_v8_prod_int8.zip` from GitHub Releases and unzip into ./onnx_v8_prod/
# 2. (Optional, recommended for full v8.0-Synergy): place librime `rime.dll` + amzxyz `rime-wanxiang` + `wanxiang-lts-zh-hans.gram` into ./rime_pack/
python infer/tray_converter_v6.py
```

### Controls Cheat Sheet / 快捷键速查（可在「快捷键与设置」页自由修改）
| Action | Default Shortcut |
|---|---|
| Commit `#1 [AI]` candidate | **Single `Space`** (pure English auto-keeps trailing space!) · `Tab` · `1` · Mouse click |
| Pick candidate `#2 ~ #7` on current page | Top-row `2`–`7` · Arrow keys + `Space`/`Tab`/`Enter` · Mouse click |
| Page Up / Page Down candidates (2–3 pages) | Main keyboard **`-` / `+` (`=`)** · `PgUp` / `PgDn` · Click `‹ / ›` |
| Commit raw English verbatim (Pre-Edit) | `Enter` |
| Cancel & clear floating card | `Esc` |
| Force convert pre-existing text | `Alt + Q` (customizable in Settings tab) |

---

## Roadmap / 路线图
- [x] `v6` 45M `8+2L×512d` pure-CPU INT8 engine (`0 MB VRAM`, `15 ms` short phrases)
- [x] `v6.8` Windows 11 rounded dark floating UI, zero-backspace pre-edit, AutoCAD/PS/Steam combat silence gate, local self-learning word frequency
- [x] `v7.0` 3-benchmark zero-leakage warm-start (`82.5%` pure ZH, jianpin & cross-syllable typo fix)
- [x] `v8.0-Synergy` Lattice-Guided 45M + Rime Wanxiang billion-char `.gram` synergy (`42 ms` CPU, `51.3%` on 3,871, `55/100` on UnimeType, `100%` pure-EN guard)
- [ ] `v9` Asymmetric 120M–150M Pretrained Encoder + 2–3L Shallow Decoder + Rime Lattice (closing remaining heavy-typo & mixed-EN gap at `< 80 ms` pure CPU)
- [ ] Native Weasel/Rime plugin or lightweight Windows TSF bridge

## License & Third-Party Attributions
- **Code**: Licensed under the **Apache License 2.0** (see [`LICENSE`](./LICENSE)).
- **Optional Rime Runtime & Language Model** (not bundled in Git history; packaged separately in portable builds):
  - `librime` & `librime-octagram` — **BSD-3-Clause** ([rime/librime](https://github.com/rime/librime), [lotem/librime-octagram](https://github.com/lotem/librime-octagram))
  - `rime-wanxiang` dictionary & `RIME-LMDG` (`wanxiang-lts-zh-hans.gram`) — **CC-BY-4.0** by [amzxyz](https://github.com/amzxyz/RIME-LMDG)
