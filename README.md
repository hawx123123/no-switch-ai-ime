# 流韵输入法 · FluxIME (`v0.12.2` / `no-switch-ai-ime`)

> **Zero `Shift` toggling. Zero GPU VRAM (`0 MB`). Bilingual Tri-Engine Pure-CPU Fusion (`v12.0` Unified 12,288 ZH+EN Decoder `87.2 MB` + Apache-2.0 `UER-102M` Pure-ZH Reranker `130.1 MB` + `v9.0-Qwen4L` Fallback `117.2 MB`), reaching `71.60%` on 500-case stratified OmniBench (`+1.20 pp` over 630M `Qwen2.5-0.5B`) with native glued mixed ZH+EN, single-letter `A–Z` decoding, and rock-solid English word prediction!**
>
> **流韵输入法（FluxIME）** 是一款专为 Windows 打造的 **100% 本地离线、纯 CPU（`0 MB` 显存）免切换中英混输输入法**。`v0.12.2` 彻底退役纯中文 `v11` + 正则打补丁架构，将前端全面升级为 **`v12.0` 12,288 词表中英统一双通道神经 DAG**：无需任何硬编码，原生在一个神经束内统一联合打分纯中文、粘连单字母混输（`woyaoquditieekou → 我要去地铁E口`、`wozaibzhanxuedongxi → 我在B站学东西`、`zheshicpan → 这是C盘`、`woqupaigexguang → 我去拍个X光`）、中英高频碰撞词（`wo hen ai yong ai xie daima → 我很爱用AI写代码`、`qingshuruvipmima → 请输入VIP密码`、`xiegepythondaima → 写个Python代码`）以及中英粘连/独立英文单词前缀预测（`woxianghestarb → 我想喝Starbucks`、`woyongpyth → 我用Python`、`pyth → Python`、`hel → hello/help`）；纯中文长句由开源 **Apache-2.0 `UER-102M` 中文 GPT-2** 后台精修（带严格中英隔离护栏，绝不破坏混输词），双空格重度噪声/CLI/代码由 `v9.0-Qwen4L` + `L0` 零误转护栏 + `SpanShield` 兜底！

---

## What's New in `v0.12.2` (Bilingual Tri-Engine Architecture Upgrade) / 本版核心突破

- **Systemic Bilingual Front-Door (`v12.0` 12,288 ZH+EN Unified Dual-Lane DAG)**:
  - **Native Single-Letter `A–Z` Boundary Lane (Zero Whack-a-Mole)**: Automatically scores single uppercase letters at clean Chinese syllable boundaries (`woyaoquditieekou` → `我要去地铁E口`, `ditieakou/bkou/ckou/dkou` → `地铁A/B/C/D口`, `wozaibzhanxuedongxi` → `我在B站学东西`, `wozaiazuo` → `我在A座`, `woqupaigexguang` → `我去拍个X光`, `zheshicpan` → `这是C盘`, `geiwonayigeupan` → `给我拿一个U盘`) with zero slowdown or interference on pure Chinese (`zoubaoxiandehuaruguoshiduifangquanze` → `走保险的话如果是对方全责`, `woele` → `我饿了`) or 1-edit Chinese typos (`jintain` → `今天`, `zhogguo` → `中国`).
  - **Joint ZH+EN Collision & Glued Decoding**: Scores `wo hen ai yong ai xie daima` / `woyongaixiedaima` → `我很爱用AI写代码` / `我用AI写代码`, `qingshuruvipmima` → `请输入VIP密码`, `xiegepythondaima` → `写个Python代码`, and `xiufubug` → `修复bug` inside one unified neural beam.
  - **Rock-Solid English Word Prediction (Standalone + Glued + Spaced)**:
    - `< 1 ms` standalone English prefix autocomplete: `pyth → Python`, `starb → Starbucks`, `star → Starbucks/start`, `hel → hello/help`, `wor → Word/work/world`, `engl → english`.
    - Native glued & spaced trailing English prefix lane: `woxianghestarb` / `woxianghe starb` / `woxiangheStarb` → `我想喝Starbucks`, `woyongpyth` → `我用Python`, `woyongcurs` → `我用Cursor`, `dakaifigm` → `打开Figma`.
  - **Strict Mixed-Guard on `UER-102M` Stage-2 Reranker**: Apache-2.0 `uer/gpt2-chinese-cluecorpussmall` (`130.1 MB`) refines pure-Chinese 3+ char beams (`womingtianzaoshangfeixianchuchai` → `我明天早上飞西安出差`, `xi'an fang'an` → `西安方案`), while strictly skipping any mixed beam containing ASCII letters/digits so English tokens are never corrupted.
  - **Bounded `fp16` Incremental KV-Cache**: Compresses cached incremental KV states to `fp16` (`< 6 MB` cap), holding resident memory rock-steady (`545.9 MB` idle → `549.9 MB` after 101 live keystrokes, `+4.1 MB` delta, live P50 `44.1 ms`).
- **Full `v0.12.1` Classic Google Pinyin Ergonomics & Win32 Hardening Retained**:
  - Atomic **`SendInput(KEYEVENTF_UNICODE)` (`~1 ms`)** commits (zero clipboard clobbering!), `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` zero focus steal, DPI-scaled compact 5-candidate single-row bar, smart Chinese punctuation, `Enter` raw English, `CapsLock` bypass, strict `v`-mode (`v128*64`, `vrq`/`vsj`/`vxq`), and separated CAD vs Game whitelists.

---

## Benchmarks / 统一口径盲测成绩单

> Measured identically on **Windows Intel Core i5-12450H pure CPU (`0 MB` GPU VRAM)** on the **500-case stratified multi-track benchmark** (`167` Pure-ZH 23-Domain + `167` Hard Homophone Rerank + `116` End-to-End Mixed/Typo + `50` Mixed/CLI/Boundary):

| Model Configuration (`i5-12450H` Pure CPU) | Resident RAM | Live Keystroke P50 | Track A Pure-ZH (167) | Track B Hard Rerank (167) | Track C End-to-End (116) | Track D Mixed / CLI (50) | **500-Case Stratified Overall** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FluxIME v11.0` Dual-Track (No UER) | `485 MB` | `~21 ms` | `73.65%` | `77.84%` | `52.59%` | `56.00%` | `68.40%` |
| `Qwen2.5-0.5B Q4_K_M` (630M, `llama.cpp`) | `530–720 MB` | `~900 ms` *(full)* | `74.85%` | `82.04%` | `50.86%` | `62.00%` | `70.40%` |
| `FluxIME v12.1` Tri-Engine (`v11 + UER-102M + v9.0`) | `495.6 MB` | `19.9 ms` *(S2 `36.3 ms`)* | `74.25%` | `82.04%` | `54.31%` | `58.00%` | `70.60%` |
| **`FluxIME v12.2` Bilingual Tri-Engine (`v12.0 + UER-102M + v9.0`)** | **`545.9 MB`** | **`44.1 ms`** *(S2 `35.8 ms`)* | **`73.05%`** | **`83.23%`** | **`53.45%`** | **`70.00%`** | **`71.60%` (#1)** |

---

## Quick Start / 快速上手

### Option 1A: 绿色免安装体验版（零注册表 · 双击即用 · 退出无痕）
1. Download **`FluxIME_v0.12.2_Windows_Portable_Assistant.zip`** (`~397 MB`) from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) and unzip to any folder.
2. Keep Windows on its built-in **English (`ENG`)** layout and double-click **`FluxIME_绿色体验版.exe`** — start typing Chinese, English, or mixed sentences with **zero `Shift` toggling**!
3. Right-click tray → **彻底退出** and delete the folder to remove with zero system trace.

### Option 1B: 含原生 TSF 壳一键安装旗舰版（系统级输入法体验）
1. Download **`FluxIME_v0.12.2_Windows_BilingualTriEngine_Flagship_TSF.zip`** (`~409 MB`) from [**GitHub Releases**](https://github.com/hawx123123/no-switch-ai-ime/releases/latest) and unzip to a local folder.
2. Double-click **`FluxIME_一键安装配置.exe`** → click **「一键安装原生 TSF 输入法 + 开启静默开机自启」** → press `Win + Space` to switch to **流韵输入法**.

### Option 2: Run from Source (Python 3.10+)
```bash
git clone https://github.com/hawx123123/no-switch-ai-ime.git
cd no-switch-ai-ime
pip install -r requirements.txt

# Place Bilingual Tri-Engine ONNX models in ./onnx_v9_full_4L/, ./onnx_v12_unified/, ./onnx_uer_gpt2/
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
