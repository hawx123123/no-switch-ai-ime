# 流韵输入法 · FluxIME (`v0.11.0` / `no-switch-ai-ime`)

> **Zero `Shift` toggling. Zero GPU VRAM (`0 MB`). Zero `366 MB .gram` required. Dual-Track Local Pure-CPU AI IME for Windows (`66.6 MB` Character-Level Chinese Causal LM + `117.2 MB` Asymmetric Mixed-Language Seq2Seq + Native C++20 TSF Shell).**
>
> **流韵输入法（FluxIME）** 是一款专为 Windows 打造的 **100% 本地离线、纯 CPU（`0 MB` 显存）免切换中英混输输入法**。`v0.11.0` 正式升级为**双轨本地 AI 架构**：以全新从零预训练的 **`66.6 MB` 字符级中文 Causal LM + 真字符位置 Pinyin-DAG 受控束搜索**全面接管纯中文长句、硬同音重排与任意位置不完全简拼，彻底告别 `366 MB` 巨型 `.gram` 词图；同时保留 **`117.2 MB` `v9.0-Qwen4L` 非对称混输模型**与 `L0` 护栏/`SpanShield`，兼顾免切换中英混输、开发者命令行/代码、单字 15 页完整召回、前缀自造词记忆、原生 Windows TSF 壳以及零黑框图形一键安装配置器。

---

## What's New in `v0.11.0` (Dual-Track Flagship) / 本版核心突破

- **Track 1 — Brand-New `V11CharLM` (`58.34M`, `66.60 MB` Per-Channel `QInt8` + `FP16` Gather, ZERO `.gram`!)**:
  - **Atomic Single-Char Architecture**: `12L × 640d` GQA (`10Q/2KV`) + SwiGLU (`1792`) + RoPE + RMSNorm with an **`8,192`-token atomic single-character vocabulary** (100% coverage of all 6,763 GB2312 Hanzi + 1,300+ classical poetry & name characters — zero BPE UTF-8 byte-splitting overhead).
  - **Strict Zero-Leakage Chinese Pretraining**: Trained on **`801.3M` unique pure-Chinese characters** (`1.57B` char-steps, `val_loss = 2.6377`, **`val_ppl = 13.981`**) after purging overlapping benchmark sentences across all 6 evaluation suites.
  - **4× Lower Quantization Error**: Per-Channel `QInt8` MatMul + `FP16` Gather packing keeps disk size at **`66.60 MB`** while cutting max log-prob quantization error from `1.260 → 0.315` (exact FP32 top-1 parity).
  - **True Character-Position Pinyin-DAG + Wide Initial Beam (`beam0 = 20`)**:
    - Simultaneously explores all glued pinyin segmentation ambiguities (`fangan → 方案 / 反感`, `changandajie → 长安大街`) using an exact modern Mandarin reading intersection (`413` syllables);
    - Natively decodes **arbitrary-position partial jianpin** (`wojtqchifan → 我今天去吃饭`) without separate jianpin training;
    - Includes a **`0.02 ms` 4–7 char Idiom & Classical Poetry Jianpin Index** (`445,601` keys, e.g. `cqmyg → 床前明月光`, `lxygwqf → 落霞与孤鹜齐飞`) with zero hijacking of real English words or full pinyin.
- **Track 2 — Hardened Mixed-Language / CLI / Typo Backbone (`v9.0-Qwen4L`, `117.18 MB`)**:
  - Retains our asymmetric `Qwen2.5-4L` Encoder + `2L` Cased Decoder + `L0` Pure-EN Guard (`100%` pure-English/code zero-over-sinicization) + `SpanShield` structural protection + `19 MB` pruned dictionary (zero `366 MB .gram`!).
- **6 Major Windows Desktop & Native TSF Shell Polish Upgrades**:
  1. **Zero `.bat` / Zero Black Console Window**: New native GUI **`FluxIME_一键安装配置.exe`** installs the Windows C++20 TSF shell, registers silent login auto-start (no UAC prompt block), starts the headless AI daemon, and verifies health in one click.
  2. **Single-Icon Hygiene**: Win32 named mutex (`Local\FluxIME_SingleInstance_v11`) prevents duplicate instances; TSF bridge mode (`--bridge-only`) runs silently with zero duplicate tray icon.
  3. **Full 15-Page Single-Char Recall (`100–105` chars)**: Fixed Lite dictionary auto-mount without `.gram`, eliminating 2-page single-character truncation (`zu` → 100 exact homophone chars, Page 1 includes `租`).
  4. **Prefix-Lock Custom Word Composition + Auto-Learn**: Selecting the first char of an out-of-vocabulary word (`zuka → 租 | ka → 租卡`) preserves full multi-page candidates for the remaining syllables and records the composed word into local `user_freq.json`.
  5. **Eliminated Typing Latency Spikes**: Upgraded process priority from `BELOW_NORMAL` to interactive `ABOVE_NORMAL`, switched live preview to snappy `beam=5`, added immediate keystroke preemption (`BeamCancel`), and trimmed paste waits.
  6. **Zero-Jump Caret Anchor Lock**: Added per-window caret anchor caching and pre-`deiconify` Win32 `SetWindowPos` positioning so transient Chromium/Electron `(0,0)` caret reads never flash the candidate box to the screen corner.

---

## Unified Benchmarks / 统一口径盲测成绩单

> All numbers below are measured identically on **Windows Intel Core i5-12450H pure CPU (`0 MB` GPU VRAM)** on a 6,000-case neutral multi-track suite (**84.7% pure Chinese across 23 domains + hard homophone reranking + 15.3% mixed ZH-EN / CLI / typo / structural boundary**).

### 1. Architecture Evolution (`v9.0` → `v10-8L` → `v11.0` Dual-Track Flagship)

| Model Configuration (`i5-12450H` Pure CPU) | Local Footprint | Pure-ZH 23-Domain Sentence (2,000 glued) | Hard Homophone Rerank (2,000) | End-to-End Mixed/Typo Suite (1,400) | Mixed / CLI / Edge Boundary (600) | **6,000-Case Micro Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FluxIME v9.0-4L` (Lite 19MB, no `.gram`) | `136 MB` | `51.40%` | `49.90%` | `49.21%` | `65.17%` | **`51.67%`** |
| `FluxIME v9.0-4L` (Full + `366MB .gram`) | `502 MB` | `59.10%` | `49.90%` | **`52.50%`** | **`65.33%`** | **`55.12%`** |
| `FluxIME v10-8L` (Full + `366MB .gram`) | `559 MB` | `59.85%` | `49.75%` | `50.21%` | `62.33%` | **`54.48%`** |
| **`FluxIME v11.0` Dual-Track (ZERO `.gram`!)** | **`203 MB`** | **`71.70%`** *(+20.3%)* | **`75.35%`** *(+25.5%)* | `45.36%` | `61.33%` *(spans 87.1%)* | **`65.73%`** *(+14.1%)* |

### 2. `v11.0` Pure-Chinese 23-Domain Highlights (Raw Glued Pinyin, Zero `.gram`)
- **Daily Dialogue (`chat-kdconv`)**: **`88.5%`**
- **Tech Q&A (`tech-segmentfault`)**: **`88.5%`**
- **Medical Q&A (`medical-cmedqa`)**: **`87.4%`**
- **General Web Chinese (`web-cwt2`)**: **`85.1%`**
- **Academic Abstracts (`academic-csl`)**: **`83.9%`**
- **Mechanical Engineering**: **`83.9%`**
- **Pure-Chinese Baseline (`05`)**: **`80.0%`** | **Pure English & Code Guard (`04`)**: **`100.0%`** (`0` over-sinicization)
- **vs. Traditional Billion-Char `.gram` Baseline (`59.45%`)**: `FluxIME v11.0` beats the `483 MB` traditional n-gram lattice by **`+12.25%`** on 23-domain pure-Chinese sentences while using **zero `.gram`** (`66.6 MB` neural model).
- **Honest Remaining Gaps**: Legacy 2005–2011 news proper names (`43.7%`), fictional novel/game entity names (`47–48%`), and brand-new internet slang still trail cloud-backed commercial IMEs (mitigated offline via user self-learning frequency and custom hotwords); wiring `v11` as the inline Chinese-span draft generator inside `v9.0-4L` for mixed sentences will further lift Track C/D without adding any `.gram`.

---

## Quick Start / 快速上手

### Option 1A: 绿色免安装「流韵输入助手」体验版（尝鲜零门槛推荐 — 双击即用，退出无痕！）
1. Download **`FluxIME_v0.11.0_Windows_Portable_Assistant.zip`** from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) and unzip to any folder.
2. Keep Windows on its built-in **English (`ENG`)** keyboard layout and double-click **`流韵输入助手_FluxIME.exe`** — type Chinese, English, or mixed sentences immediately with **zero `Shift` toggling**!
3. **100% Zero-Footprint**: Writes zero registry keys, installs zero system DLLs, and adds no startup entries. If it's not for you, simply right-click the tray icon → **退出 (Quit)** and delete the folder!

### Option 1B: Windows 含原生 TSF 壳旗舰版（长期主力推荐 — 零 `.bat` 图形配置）
1. Download **`FluxIME_v0.11.0_Windows_DualTrack_Flagship_TSF.zip`** from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) and unzip to a local folder (e.g. `D:\FluxIME\`).
2. Double-click **`FluxIME_一键安装配置.exe`** → click **「一键安装原生 TSF 输入法 + 开启静默开机自启」** → press `Win + Space` to switch to **流韵输入法** and start typing immediately (zero black console window, zero duplicate tray icon).

### Option 2: Run from Source (Python 3.10+)
```bash
git clone https://github.com/hawx123123/no-switch-ai-ime.git
cd no-switch-ai-ime
pip install -r requirements.txt

# 1. Download `onnx_v11_charlm_pc_int8_fp16.zip` (~60.6 MB) and `onnx_v9_full_4L_int8_fp16.zip` (~88 MB) from GitHub Releases
#    and unzip into ./onnx_v11_charlm/ and ./onnx_v9_full_4L/
# 2. (Optional) Place librime `rime.dll` + pruned 19 MB dictionary into ./rime_pack/wanxiang_ws/ for 105-char single-char recall
# 3. Launch FluxIME (portable tray mode or silent TSF backend mode):
python -m infer.tray_converter_v6
# Or headless TSF bridge daemon:
python -m infer.tray_converter_v6 --bridge-only
```

### Controls Cheat Sheet / 快捷键速查
| Action | Default Shortcut |
|---|---|
| Commit candidate / Page candidates | `Space` / `Tab` / `1–7` commit, `-` / `=` / Numpad `+/-` / `PgUp` / `PgDn` page |
| **Toggle Game Mode** | **`Ctrl + Alt + G`** (or right-click tray icon) |
| Wake game chat inside combat silence | `Enter` (or `Enter / T / Y / U` in Settings; trigger key never leaks into pinyin) |
| Native TSF IME switcher | `Win + Space` → **流韵输入法 FluxIME** |
| Force convert pre-existing text | `Alt + Q` |

---

## Roadmap & Call for Community Training / 演进路线与社区共建

- [x] `v6`–`v8` 45M pure-CPU cased Seq2Seq + `.gram` synergy (`0 MB VRAM`, `100%` pure-EN guard)
- [x] `v9.0-Qwen4L` `91.8M` Asymmetric Qwen2.5-4L Encoder + 2L Decoder (`117 MB`, `66.8%` on 500-case mixed)
- [x] **`v11.0` Dual-Track Flagship** (**Current Release**): `58.3M` (`66.6 MB` Per-Channel `QInt8`) Atomic Character-Level Chinese Causal LM + True Character-Position Pinyin-DAG (`71.70%` Track A / `75.35%` Track B / `65.73%` 6,000-case overall, **ZERO `366 MB .gram`**) + Native C++20 TSF Shell + Zero-`.bat` GUI Installer
- [ ] **`v11.5 / v12` Next Steps**:
  1. **Unified Mixed-Span `v11 → v9` Draft Fusion (`¥0` code upgrade)**: Use `V11CharLM` to decode pure-Chinese spans inside mixed ZH-EN sentences (lifting Track C/D back above `52% / 70%` with zero `.gram`).
  2. **100M-Scale CharLM + Entity Lexicon Prior**: Scale `V11CharLM` from `58M → ~100M` (`~110 MB` INT8) with news/encyclopedia/entity corpora + lightweight unigram lexicon priors to push 23-domain pure-Chinese sentence accuracy past `80%+`.
  3. **C++20 TSF Shell v1.1 Native Prefix-Lock**: See [`docs/TSF_SHELL_v1.1_UPGRADE_SPEC.md`](./docs/TSF_SHELL_v1.1_UPGRADE_SPEC.md) for adding native prefix-lock partial composition directly inside `FluxIME_TSF64.dll`.

> **🤝 Welcome Community Training & Collaboration / 欢迎社区接力训练与共建！**  
> The entire `v11` Character-Level Causal LM training & quantization pipeline (`train/model_v11_charlm.py`, `train/train_v11_charlm.py`, `train/export_v11_charlm_onnx.py`, `infer/charlm_pinyin_decoder.py`) is 100% open-source under **Apache-2.0** — reproducing the full `801M`-char run took under **`¥10` (~`$1.4`)** of cloud GPU compute! PRs, new domain weights, and TSF shell enhancements are very welcome.

## License & Third-Party Attributions
- **FluxIME Code & Training Pipeline**: **Apache License 2.0** (see [`LICENSE`](./LICENSE)).
- **Qwen2.5-0.5B Pretrained Encoder Layers (4L slice for Track 2)**: **Apache-2.0** ([Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)).
- **Optional Rime Runtime & Dictionary** (not stored in Git history):
  - `librime` — **BSD-3-Clause** ([rime/librime](https://github.com/rime/librime))
  - `rime-wanxiang` base dictionary — **CC-BY-4.0** by [amzxyz](https://github.com/amzxyz/RIME-LMDG)
