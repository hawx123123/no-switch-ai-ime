# 流韵输入法 · FluxIME (`v0.9.0` / `no-switch-ai-ime`)

> **Zero `Shift` toggling. Zero GPU VRAM (`0 MB`). Asymmetric `91.8M` Pretrained Qwen2.5-4L + Rime Billion-Char `.gram` Pure-CPU IME — now with an Official Weasel Native Windows TSF Shell Bridge (`< 0.4 ms` Named Pipe) and 1-Click Game Zero-Injection Mode (`Ctrl + Alt + G`).**
>
> **流韵输入法（FluxIME）** 是一款专为 Windows 打造的 **100% 本地离线、纯 CPU（`0 MB` 显存）免切换中英混输输入法**。采用「**Qwen2.5-0.5B 前 4 层预训练编码器 + 2 层浅解码器（`91.8M` / `117 MB` INT8+FP16）** + **Rime 万象 157 万词库 & 百亿字 `.gram`**」双向协同架构，同时支持 **小狼毫原生系统输入法壳**（完美光标跟随、免剪贴板）与 **游戏一键无注入浮窗模式**（`100%` 防游戏误弹、AutoCAD/PS 单键命令零卡汉字）。

---

## What's New in `v0.9.0` (`v9.0-Qwen4L`) / 最新核心突破

- **Asymmetric Pretrained Architecture (`v9.0-Qwen4L`, `91.8M`, `117.18 MB` INT8+FP16)**:
  - **Encoder**: First **4 native GQA layers (`14Q/2KV`)** sliced from `Qwen2.5-0.5B` (bidirectional PrefixLM unmasking) paired with a zero-dependency **Span-Aware 18k Native Qwen Tokenizer** — `[CTX]` and `[DRAFT]` use native Qwen BPE compression, while raw user keystrokes are encoded strictly character-by-character in Qwen's native embedding space (zero BPE boundary distortion on glued mixed strings or typos).
  - **Decoder**: Lightweight **2-layer × 512d** cased hybrid decoder (`13,772` vocab with atomic Hanzi + cased English BPE), warm-started from `v8`.
  - **Compact ONNX Export**: Dynamic `INT8` MatMul quantization + `FP16` Gather embedding packing shrinks disk footprint to **`117.18 MB`** (PyTorch↔ORT FP32 parity `7.77e-5`, `0 MB` GPU VRAM).
  - **4-Benchmark Zero-Leakage Training**: Trained on `876,656` strictly leak-filtered rows (incl. `50,000` 5-class physical QWERTY motor-typo samples) with 2-stage differential LR (`val_loss = 0.1628`).
- **Stage-A Zero-Cost Structural & Mixed-Span Protection (`SpanShield`)**:
  - Preserves multi-line `\n`, Markdown list/link/comment prefixes (`// TODO: `), pre-existing CJK spans, CLI short flags (`-I`, `--force`), and cleans stray CJK-CJK whitespace — lifting protected-span preservation to **`97.6% (83/85)`** (`9/10` categories with zero damaged spans).
  - Added cooperative per-step beam preemption (`BeamCancel`) so rapid burst typing immediately cancels superseded background decodes.
- **Native Windows TSF Shell + 1-Click Game Mode (Dual Frontend, Single Shared Engine)**:
  - **Native Daily Mode**: Built-in Win32 Named Pipe (`\\.\pipe\noswitch_ai_ime`, **`0.33 ms` RTT**) & HTTP (`127.0.0.1:18765`) bridge connects directly to **official unmodified Weasel (`小狼毫 0.17.4+`)** via pure `librime-lua` (`weasel_bridge/lua/noswitch_ai.lua`) with **zero extra DLLs** (`luasocket` not required) and instant `< 4 ms` offline fallback.
  - **1-Click Game Zero-Injection Mode (`Ctrl + Alt + G`)**: Automatically switches the foreground game to native `ENG` layout (letting the native IME sleep with zero DLL injection risk) and activates our zero-injection game overlay with a hardened `Enter / T / Y / U` chat gate (fixed `t` trigger key leaking into pinyin!).
  - **Native Windows System Tray Icon (`任务栏右下角系统托盘`)**: Clicking Minimize or `×` hides the control window cleanly into the Windows bottom-right system tray (with custom 3-state icons for Normal / Game Mode / Paused, left-click restore, and native right-click menu) just like standard IMEs.

---

## Unified Benchmarks / 统一口径盲测成绩单

> All numbers below are measured identically on **Windows Intel Core i5-12450H pure CPU (`0 MB` GPU VRAM)** with strict exact match (`strict_em`) and punctuation/space-normalized match (`soft_em`) reported side-by-side.

### 1. Evolution Across All Three Suites (`v8.0` → `v8.1` → `v9.0-Qwen4L`)

| Benchmark & Metric (`i5-12450H` Pure CPU) | `v8.0-Synergy` (45M) | `v8.1` +SpanShield (45M) | **`v9.0-Qwen4L` (91.8M)** | Gain vs `v8.0` |
| :--- | :---: | :---: | :---: | :---: |
| **ONNX Model Size (`INT8` / `INT8+FP16`)** | `83.2 MB` | `83.2 MB` | **`117.18 MB`** | Compact `< 120 MB` |
| **500-Case Mixed (`beam=4`) `strict_em`** | `58.40%` (292) | `60.20%` (301) | **`63.80%` (319/500)** | **`+5.40% (+27 cases)`** |
| **500-Case Mixed (`beam=4`) `soft_em`** | `62.40%` (312) | `62.60%` (313) | **`66.80%` (334/500)** | **`+4.40% (+22 cases)`** |
| **500-Case Mixed `non_l0` `strict` / `soft`** | `51.96%` / `56.58%` | `54.04%` / `56.81%` | **`58.20%` / `61.66%`** | **`+6.24%` / `+5.08%`** |
| **500-Case Mixed `Top-5 (no fallback)`** | `79.20%` | `79.20%` | **`81.20%`** | **`+2.00%`** (`OverSin=0`, `Halluc=0`) |
| **500-Case Fast Mode (`beam=1`) `strict` / `P50`** | `58.0%` / `59.1ms` | `59.8%` / `59.2ms` | **`63.4%` (`soft 66.8%`) / `71.0ms`** | **P95 `124.7ms`**, `soft` ties `beam=4` |
| **100-Case Edge Protocol `Exact` / `Relaxed`** | `54` / `55` | `59` / `62` | **`62` / `65`** | **`+8` / `+10`** (`P50 120.7ms`) |
| **100-Case Protected Spans Preserved** | `66/85` (`77.6%`) | `80/85` (`94.1%`) | **`83/85` (`97.6%`)** | **`+20.0%`** (`9/10` cats 0 damage) |
| **3,871-Case Open Suite `Top-5` / `P50`** | `62.00%` / `39.0ms` | `62.03%` / `38.3ms` | **`62.26%` / `45.8ms`** | `strict 46.06%`, `soft 50.37%` |

### 2. `v9.0-Qwen4L` Category Highlights on 500-Case Mixed Corpus (`strict_em`)
- **Daily Mixed ZH-EN (`01`)**: **`74.0%`** (`+12.0%` over `v8.1`)
- **Sliding-Window Context Disambiguation (`07`)**: **`63.33%`** (`+16.66%` over `v8.1`)
- **Developer CLI & Code Mixed (`03`)**: **`55.0%`** (`+12.5%` over `v8.1`)
- **Long-Tail Proper Nouns (`14`)**: **`80.0%`** (`+10.0%` over `v8.1`)
- **Pure Chinese Baseline (`05`)**: **`82.5%`** (Top-5 `97.5%`)
- **Pure English & Code Guard (`04`)**: **`100.0%`** (`0` over-sinicization, `0` hallucinations)

### 3. Honest Capability Positioning / 客观能力定位
- **vs. On-Device `0.5B` / `4B` LLMs**: On our 500-case mixed benchmark (`66.8%` soft / `81.2%` Top-5) and 100-case ZH-EN edge protocol (`62/100` Exact, `65/100` Relaxed, `97.6%` span protection), `v9.0-Qwen4L` (`91.8M`, pure CPU `0 MB` VRAM) matches or surpasses typical `0.5B` on-device models and no-lattice `4B` models at **2×–10× lower CPU latency** and **1/43 the parameters**. Remaining gap: severe multi-character cross-syllable typos (`zh_t1_h1`) and very long multi-paragraph reasoning still favor larger models or lattice-constrained 4-bit distillation (`v10` roadmap).
- **vs. Mainstream Chinese IMEs (Rime / Sogou / WeChat)**: Clean everyday pure Chinese reaches `82.5%–85%` sentence Top-1 / `97.5%–100%` Top-5 offline (trailing commercial cloud IMEs on brand-new internet slang & heavy typo logs), while delivering decisive advantages in **zero-`Shift` mixed Chinese-English, AutoCAD/PS single-key command immunity, Steam/PC game combat silence, and 100% offline privacy**.

---

## Quick Start / 快速上手

### Option 1: All-in-One Windows Installer (Recommended — Native Shell + Game Mode)
1. Download **`流韵输入法_FluxIME_v9.0_Windows一键安装版_2026-12-28.zip`** from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) and unzip to a permanent folder (e.g. `D:\FluxIME\`).
2. Double-click **`Install_FluxIME.bat`**:
   - Installs bundled official stable Weasel (`小狼毫 0.17.4`),
   - Deploys the `流韵混输 (FluxIME)` Lua bridge, dark-teal rounded skin, and Rime Wanxiang 1.57M dict + `.gram`,
   - Creates a Desktop shortcut and launches **`FluxIME.exe`** (minimize / click `×` to hide cleanly into the Windows bottom-right system tray).
3. Press **`Win + Space`** to switch to **小狼毫 · 流韵混输 (FluxIME)** for native daily typing; press **`Ctrl + Alt + G`** whenever entering a borderless game to toggle **Game Zero-Injection Mode**!

### Option 2: Run from Source (Python 3.10+)
```bash
git clone https://github.com/hawx123123/no-switch-ai-ime.git
cd no-switch-ai-ime
pip install -r requirements.txt

# 1. Download `onnx_v9_full_4L_int8_fp16.zip` from GitHub Releases and unzip into ./onnx_v9_full_4L/
# 2. (Optional, recommended) Place librime `rime.dll` + amzxyz `rime-wanxiang` + `wanxiang-lts-zh-hans.gram` into ./rime_pack/
# 3. (Optional) Deploy Weasel native shell bridge:
powershell -ExecutionPolicy Bypass -File weasel_bridge\install_weasel_bridge.ps1
# 4. Launch shared engine & game overlay:
python -m infer.tray_converter_v6
```

### Controls Cheat Sheet / 快捷键速查
| Action | Default Shortcut |
|---|---|
| Daily native typing (Weasel shell) | `Win + Space` → **小狼毫 · 流韵混输**, `Space` / `Tab` / `1–7` commit, `-` / `=` page |
| **1-Click Game Zero-Injection Mode** | **`Ctrl + Alt + G`** (or right-click bottom-right **FluxIME tray icon**) |
| Wake game chat inside combat silence | `Enter` (or `Enter / T / Y / U` in Settings; trigger letter never enters pinyin) |
| Hide main window safely (no accidental quit) | Click Minimize or `×` → hides into Windows bottom-right system tray |
| Force convert pre-existing text | `Alt + Q` (customizable in Settings tab) |

---

## `v10` Roadmap & Call for Community Training / `v10` 技术路线与社区共创招募

- [x] `v6`–`v7` 45M pure-CPU cased Seq2Seq (`0 MB VRAM`, `100%` pure-EN guard, zero-backspace pre-edit, game silence gate)
- [x] `v8.0-Synergy` Lattice-Guided 45M + Rime Wanxiang billion-char `.gram` (`42 ms` CPU, `51.3%` on 3,871)
- [x] `v9.0-Qwen4L` (**流韵输入法 · FluxIME**): `91.8M` Asymmetric Qwen2.5-4L Encoder + 2L Decoder (`117 MB` INT8+FP16, `66.8%` on 500-set, `62/65` & `97.6%` span protection on 100-case) + Official Weasel `<0.4ms` Named Pipe Native Shell + `Ctrl+Alt+G` 1-Click Game Mode
- [ ] **`v10` Architecture Roadmap** (targeting **`75–82%`** on 500-case mixed, **`75–82/100`** on 100-case edge protocol, **`91–95%`** clean pure Chinese, still **`< 100 ms` pure CPU & `0 MB` VRAM**):
  1. **14B+ Teacher Hard-Case Distillation (`14B 大模型定向蒸馏`)**: Distill `200k–500k` hard mixed-language, multi-turn context, long-tail proper noun, and physical QWERTY motor-typo cases using `Qwen2.5-14B/32B` (total cloud GPU cost ~`$2–$5` / `¥10–¥35`).
  2. **4-Bit (`INT4` / `MatMulNBits`) Quantization (`4-bit 量化提速扩容`)**: Fit a stronger **`120M–180M`** asymmetric pretrained backbone into **`~90–110 MB`** disk while speeding up CPU memory-bandwidth decoding.
  3. **Bounded Candidate Lattice & Typo-Aware Decoding (`受控词图协同`)**: Train the model to jointly reason over top-K Rime `.gram` lattice candidates and bounded QWERTY adjacency noise.
  4. **100% Local Personal Confusion Flywheel (`本地个人习惯飞轮`)**: Offline adaptation from each user's own accepted/corrected commits with zero cloud upload.

> **🤝 Welcome Community Training & Collaboration / 欢迎社区接力训练新模型！**  
> All training (`train/model_v9_asym.py`, `train/train_v9_asym.py`), span-aware tokenizer (`common/v9_tokenizer.py`), and ONNX export scripts (`train/export_v9_onnx.py`) are 100% open-source under **Apache-2.0** (training `v9.0-Qwen4L` from `876k` samples took just **25 minutes on a single RTX 4090**!).  
> 如果你有闲置 GPU 算力、更丰富的中英混输/中文语料，或对 `14B` 蒸馏、`INT4` CPU 加速、更强的新一代混输模型感兴趣，**非常欢迎直接基于本仓库训练新权重、提 Issue / PR，或把你的模型作为模块一起共建**！

## License & Third-Party Attributions
- **FluxIME Code & Training Pipeline**: **Apache License 2.0** (see [`LICENSE`](./LICENSE)).
- **Qwen2.5-0.5B Pretrained Encoder Layers (4L slice)**: **Apache-2.0** ([Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)).
- **Rime Runtime & Language Model** (optional runtime pack, not stored in Git history):
  - `librime` & `librime-octagram` — **BSD-3-Clause** ([rime/librime](https://github.com/rime/librime), [lotem/librime-octagram](https://github.com/lotem/librime-octagram))
  - `rime-wanxiang` dictionary & `RIME-LMDG` (`wanxiang-lts-zh-hans.gram`) — **CC-BY-4.0** by [amzxyz](https://github.com/amzxyz/RIME-LMDG)
- **Official Unmodified Weasel Installer (`weasel-0.17.4.0-installer.exe`)** (bundled separately in the All-in-One release package as an independent native frontend communicating over Named Pipe IPC): **GPL-3.0** ([rime/weasel](https://github.com/rime/weasel)).
