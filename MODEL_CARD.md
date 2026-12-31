# Model Card — FluxIME `UER-102M-Bi` (`v0.13.1` Single-Brain GGUF)

## Model Summary
**`UER-102M-Bi`** is a `105.21M`-parameter unified bilingual Causal LM purpose-built for **pure-CPU (`0 MB` VRAM) Zero-Shift Chinese-English Mixed Input**, replacing the earlier 3-ONNX Tri-Engine (`334.5 MB` disk / `546 MB` RAM) with **ONE `108.1 MB` `Q8_0` GGUF** executed directly on native C++ `llama.cpp` (AVX2 + VNNI).

- **Architecture**: GPT-2 Decoder-only Causal LM (`12` layers, `d_model=768`, `12` heads, `d_ff=3072`, `n_positions=1024`, tied embeddings, `105.21M` total params).
- **Base Checkpoint**: Apache-2.0 [`uer/gpt2-chinese-cluecorpussmall`](https://huggingface.co/uer/gpt2-chinese-cluecorpussmall) (`21,128` base vocab).
- **Unified Bilingual Vocabulary (`25,216` tokens)**:
  - `0 .. 21,127`: Exact original atomic 1-character Hanzi + BERT-Chinese WordPiece tokens (100% preserved, zero destruction of Chinese fluency).
  - `21,128 .. 25,215`: **`4,088` newly added cased English, Tech, Brand, Acronym & Single-Letter `A–Z` whole-word tokens** (`Starbucks`, `Cursor`, `Excel`, `Python`, `PyTorch`, `Docker`, `VSCode`, `ChatGPT`, `GitHub`, `AI`, `API`, `E`, `B`, `C`, …), initialized via exact lowercase copy (`614`) or BERT WordPiece subword mean (`3,474`) before continued pretraining.
- **Released Artifacts (`v0.13.1`)**:
  - `uer102m_bi_q8_0.gguf` (**`108.1 MB`**): Recommended default (`Q8_0` beats `Q5_K_M` on both accuracy and AlderLake AVX2+VNNI throughput).
  - `vocab.txt` (`25,216` exact lines) + `py_table.json` (purged archaic-heteronym pinyin → single-Hanzi table) + `config.json` + `eval_summary.json`.

---

## Training Protocol & Zero-Leakage Audit
- **Training Corpus (`460.0M` tokens, `898,436` blocks × `512`)**:
  - `62%` (`285M`) Modern Chinese web/social/spoken text (2020–2026)
  - `28%` (`130M`) Organic Chinese-English mixed tech/office/daily text
  - `10%` (`45M`) English/Code/CLI/Brand text
  - **Strict Leak Filtering**: All `737` documents overlapping with `OmniBench-6000` were removed prior to tokenization.
- **2-Stage Continued Pretraining (`1× Quadro RTX 5000 16GB`, native FP16, `eff_bs=256`, `3,509` steps, `305.4 min`, total cloud spend `¥8.28` incl. 50M pilot)**:
  - **Stage 1 (`steps 1–150`)**: Freeze transformer backbone; warm up the `4,088` newly added bilingual token embeddings (`lr=3e-4`).
  - **Stage 2 (`steps 151–3,509`)**: Unfreeze all `105.21M` parameters with cosine decay (`lr 5e-5 → 5e-6`).

### Validation Progression (`step 0 → step 3,509`)

| Step | Standalone Track B (167) | `val_zh_ppl` | `val_mix_ppl` | `Excel` margin | `Metro E` margin | `AI短剧 vs 爱短剧` | `Starbucks` margin | `Cursor` margin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` (Base) | `78.44%` | `10.16` | `28.01` | `+4.14` | `+9.61` | `-3.97` | `-0.34` | `+23.07` |
| `800` | `80.84%` | `8.73` | `16.49` | `+7.03` | `+10.71` | `-1.04` | `+0.49` | `+29.33` |
| `1,600` | `82.63%` | `8.56` | `15.44` | `+7.41` | `+10.32` | `-0.31` | `+1.44` | `+30.79` |
| **`3,509` (Final)** | **`82.63%`** | **`8.45` (-16.8%)** | **`14.84` (-47.0%)** | **`+7.57`** | **`+10.77`** | **`+0.09` (Flipped +!)** | **`+1.83`** | **`+31.30`** |

---

## End-to-End Benchmarks (Windows Intel Core i5-12450H Pure CPU, `0 MB` VRAM)

- **OmniBench-500 (stratified 4-track blind)**: **`74.20%` (`371/500`)**
  - Track A Pure-ZH (167): **`79.04%`** (`+4.79%` vs v12.3 Tri-Engine)
  - Track B Context Rerank (167): **`82.04%`**
  - Track C End-to-End (116): **`55.17%`**
  - Track D Mixed/CLI/Edge (50): **`76.00%`** (`+6.00%` vs v12.3 Tri-Engine)
- **200-Case Real-Typing Audit**: **`197/200 (98.5%)`** on Stage-1 directly (zero Stage-2 candidate flicker).
- **1,135-Case Blind Audit (Batch 1)**: **`79.82%` (`906/1,135`)** (`Bench-500-v2`: `67.40%`, `L0 Pure EN/Code`: `98.0%`, `300 unseen 2–4 char words`: `100%`).
- **900-Case Fresh Disjoint Blind Audit (Batch 2)**: **`84.33%` (`759/900`)** (`300 fresh 2–4 char words`: `100%`, `100 fresh stress cases`: `91.0%`).
- **Footprint & Latency**: `108.1 MB` disk, `287 MB` pure Single-Brain RSS (`331 MB` with Rime Lite + SQLite dictionaries), `15–69 ms` incremental keystroke latency with persistent KV-cache reuse.

---

## Known Limitations (Honest Boundaries)
1. **Zero-Space Unseen English + Pinyin Gluing**: When an out-of-lexicon lowercase English word is glued with no spaces to lowercase pinyin (e.g. `costcotunhuoba`), segmentation accuracy is still limited (~`37%` on extreme zero-space stress category) until English subword BPE edges are integrated directly into the WFST lattice.
2. **Zero-Context High-Frequency Bilingual Collisions**: Without spaces, casing, or prior context, `ai` (`AI`/`爱`), `run` (`run`/`润`), `die` (`die`/`跌`), `ban` (`ban`/`办`) are information-theoretically ambiguous (~`51%` zero-context exact match). FluxIME mitigates this via Guaranteed Bilingual Slot #2, double-space (`wohenaikan  ai  duanju`), inline backtick (``wohenaikan`ai`duanju``), 24-char per-HWND context, and 1-shot span-level learning.
3. **Not Drop-In for Nova Zero-Shift**: Converting `UER-102M-Bi` into a `.novaplugin` only swaps Nova's pure-Chinese scoring weights; Nova's frontend does not run FluxIME's L0 guard or bilingual WFST lattice, so zero-Shift mixed input is NOT preserved inside Nova.

## Privacy & License
- **100% Offline Local Execution**: Zero cloud calls, zero keystroke telemetry.
- **License**: Apache License 2.0.
