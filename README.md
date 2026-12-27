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
- **Blind Evaluation Highlights** (`i5-12450H` pure CPU, `0 MB VRAM`):
  - **Open 3,871-case ZH / Mixed / Typo Suite** (`compose-test-3871.jsonl`): **`51.30%`** Top-1 / **`62.34%`** Top-5 (**P50 `42.0 ms`**); clean Chinese **`zh_t0_h0 = 67.8%`** (T5 `82.8%`) and **`zh_t0_h1 = 63.7%`** (T5 `82.0%`), surpassing both standalone 45M and standalone Rime.
  - **100-Case ZH-EN Edge-Case Suite**: **`55/100`** Relaxed (`54/100` Exact), **`9/10`** unspaced Chinese, **`6/10`** reconvert cycling, **`6/6`** English/CLI/anti-injection controls.
  - **Our 500-Case Mixed Benchmark** (`benchmark_corpus_500_v2.json`): Pure Chinese **`85.0%`** Top-1 / **`100.0% (40/40)`** Top-5, **`79.8%`** overall Top-5, **`100%`** pure-English/code (`OverSin = 0`, `Halluc = 0`).
- **Honest Capability Positioning / 客观能力定位**：
  - **vs. 0.5B / 4B-class On-Device LLMs（对比端侧大模型）**：在标准中文与日常中英混输核心指标上已**逼近同测 0.5B 级端侧模型**（纯中文两档 `67.8% / 63.7%`、Top-5 均超 `82%`，纯 CPU 速度快 **5~20 倍**且 `0 MB` 显存）；100 题中英边缘协议自测集拿到 `55/100`，整体逼近无词图 4B 级多语种模型（`62/100`），其中**无空格长拼音（`9/10`）**、**英文/代码零误转（`6/6`）**与**候选改选（`6/10`）**等细分项已达到甚至反超 4B 级表现。短板在于重度跨音节错拼与超复杂长混输语义仍不及 0.5B+ 预训练大模型。
  - **vs. Rime / Sogou / WeChat IME（对比传统纯中文输入法）**：在同样接入万象 157 万词库 + 百亿字 `.gram` 的前提下，**纯中文首选率全面超越原生 Rime 单兵**（`67.8% / 63.7%` vs 原生 Rime `60.6% / 60.3%`，净增 `+3.3%~+7.2%`），并补齐了原生 Rime 缺失的免切换中英混输、错拼修复与简拼能力；对比搜狗/微信输入法，纯离线 500 集纯中文首选 **`85.0%`** / Top-5 **`100%`**（虽然云端海量热词与联网纠错仍不及商用云输入法），但在**免 `Shift` 中英混输、AutoCAD/PS 单键命令零误转、Steam 游戏零卡键、100% 纯本地离线隐私安全**方面直击传统输入法痛点。

---

## Benchmarks / 自测成绩单（Intel Core i5-12450H 纯 CPU，`0 MB` 显存）

### 1. Open 3,871-Case Chinese / Mixed / Typo Suite & 500-Case Mixed Benchmark

| Benchmark / Bucket | Cases | **no-switch `v8.0-Synergy`** Top-1 | Top-5 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **500-Case Mixed Corpus (Overall)** | 500 | **62.4%** | **79.8%** | Pure EN/Code **100%**, OverSin **0**, Halluc **0** |
| └─ `05_纯中文` (Pure Chinese) | 40 | **85.0%** | **100.0%** | 40/40 Top-5 recall |
| └─ `09_错拼/简拼` (Typo / Jianpin) | 30 | **56.7%** | **70.0%** | +6.7% over `v7` |
| **3,871-Case Suite (Full Overall)** | 3,871 | **51.30%** | **62.34%** | Pure CPU P50 **`42.0 ms`** / P95 `115.1 ms` |
| └─ Clean ZH · Normal (`zh_t0_h0`) | 746 | **67.8%** | **82.8%** | +11.0% over `v7` (`56.8%`) |
| └─ Clean ZH · Hard (`zh_t0_h1`) | 600 | **63.7%** | **82.0%** | +12.3% over `v7` (`51.3%`) |
| └─ Typo ZH · Normal (`zh_t1_h0`) | 501 | **71.3%** | **79.0%** | Single/light pinyin typos |
| └─ Typo ZH · Hard (`zh_t1_h1`) | 961 | **29.1%** | **40.1%** | Heavy cross-syllable typos |
| └─ Mixed ZH-EN · Normal (`mixed_t0_h0`) | 140 | **71.4%** | **86.4%** | Everyday bilingual input |
| └─ Mixed ZH-EN · Hard (`mixed_t0_h1`) | 180 | **77.2%** | **86.1%** | Long/hard bilingual sentences |

### 2. 100-Case ZH-EN Edge-Case Protocol Suite (Pure CPU, `0 MB VRAM`)

| Engine | Exact | **Relaxed** | Convert (90) | Unspaced ZH (10) | Reconvert (10) | Controls (6) | Protected Spans (85) | Latency P50 / P90 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **no-switch `v8.0-Synergy`** | **54/100** | **55/100** | **49/90** | **9/10 (90%)** | **6/10 (60%)** | **6/6 (100%)** | 66/85 (77.6%) | **110.5 / 237.2 ms** |

*(All figures measured locally on Windows Intel Core i5-12450H pure CPU with `0 MB` GPU VRAM and ~224–299 MB process USS RAM.)*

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
- [x] `v8.0-Synergy` Lattice-Guided 45M + Rime Wanxiang billion-char `.gram` synergy (`42 ms` CPU, `51.3%` on 3,871, `55/100` on 100-case ZH-EN edge suite, `100%` pure-EN guard)
- [ ] `v9` Asymmetric 120M–150M Pretrained Encoder + 2–3L Shallow Decoder + Rime Lattice (closing remaining heavy-typo & mixed-EN gap at `< 80 ms` pure CPU)
- [ ] Native Weasel/Rime plugin or lightweight Windows TSF bridge

## License & Third-Party Attributions
- **Code**: Licensed under the **Apache License 2.0** (see [`LICENSE`](./LICENSE)).
- **Optional Rime Runtime & Language Model** (not bundled in Git history; packaged separately in portable builds):
  - `librime` & `librime-octagram` — **BSD-3-Clause** ([rime/librime](https://github.com/rime/librime), [lotem/librime-octagram](https://github.com/lotem/librime-octagram))
  - `rime-wanxiang` dictionary & `RIME-LMDG` (`wanxiang-lts-zh-hans.gram`) — **CC-BY-4.0** by [amzxyz](https://github.com/amzxyz/RIME-LMDG)
