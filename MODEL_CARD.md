# Model Card — 流韵输入法 · FluxIME `v0.12.2` Bilingual Zero-Shift Models

## Model Family Overview
FluxIME `v0.12.2` releases clean, pure-CPU (`0 MB` GPU VRAM) neural weights purpose-built for **Zero-Shift Chinese-English Mixed Input**, cleanly decoupled from any OS wrapper or installer:

### 1. `FluxIME v12.0 Unified Bilingual Decoder` (`onnx_v12_unified/` & `FluxIME_v12_Unified_Q8_0.gguf`)
- **Role**: Primary Zero-Shift Bilingual Front-Door (Pure-ZH + Glued/Spaced ZH+EN + Single-Letter `A–Z` + Trailing English Prefix Prediction + Partial Jianpin + 1-Edit Fuzzy Repair).
- **Architecture**: Decoder-only Causal LM (`12` layers, `d_model=640`, GQA `10` Q heads / `2` KV heads, SwiGLU `d_ff=1792`, RoPE, RMSNorm, tied embeddings, `~61M` params).
- **Vocabulary (`12,288` unified tokens)**:
  - Atomic Chinese character table (`8,192` chars covering 100% GB2312 + classical/name Hanzi + punctuation)
  - Control tokens (`<CTX>`, `<RAW>`, `<OUT>`, `<SEP>`)
  - English/Tech/Brand BPE subword table (`4,092` tokens) — enables joint Chinese + English scoring in ONE neural beam with zero byte-splitting on Hanzi.
- **Formats & Footprints**:
  - **ONNX INT8+FP16** (`v12_unified_int8.onnx` + vocab + config): **`87.2 MB`** (Per-Channel `QInt8` MatMul + `FP16` Gather embeddings; `fp16` bounded incremental KV-cache).
  - **Standard `GGUF Q8_0`** (`FluxIME_v12_Unified_Q8_0.gguf`): **`62.06 MB`** (`llama.cpp` compatible `llama` architecture with NeoX→Llama RoPE permutation and Unigram tokenizer; `Pearson r = 0.99936` logit parity vs ONNX).

### 2. `FluxIME v9.0-Qwen4L` (`onnx_v9_full_4L/`)
- **Role**: Specialized Fallback for Heavy Double-Space Noise, Complex Multi-Typo Streams, Developer CLI & Code-Comment Mixed Spans.
- **Architecture**: `91.8M` Asymmetric Bidirectional `Qwen2.5-4L` Encoder + `2L` Cased Hybrid Decoder (`117.2 MB` INT8+FP16 ONNX).

### 3. Optional Pluggable Pure-Chinese Stage-2 Reranker (`onnx_uer_gpt2/`)
- **Base Model**: Open-source Apache-2.0 `uer/gpt2-chinese-cluecorpussmall` (`102M` params), exported to Per-Channel INT8+FP16 ONNX (`130.1 MB`) with Longest-Common-Prefix (LCP) KV-cache splitting (`~35.8 ms` P50 background refine).
- **Mixed Isolation**: Strictly skipped whenever top candidates contain any ASCII `[A-Za-z0-9]` so English/mixed spans are never corrupted.
- **Swappable by Design**: Users or integrators can omit this pack or swap in any stronger open-source pure-Chinese LM (see [`docs/ARCHITECTURE_AND_FUSION_GUIDE.md`](./docs/ARCHITECTURE_AND_FUSION_GUIDE.md)).

## Benchmarks (Windows Intel Core i5-12450H Pure CPU, `0 MB` VRAM)

500-case stratified multi-track blind benchmark (`167` Pure-ZH 23-Domain + `167` Context Homophone Rerank + `116` End-to-End Mixed/Typo + `50` Mixed/CLI/Boundary):

| Configuration | Resident RAM | Live Keystroke P50 | Track A Pure-ZH | Track B Rerank | Track C End-to-End | Track D Mixed / CLI | **Overall (500)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B Q4_K_M` (630M, `llama.cpp`) | `530–720 MB` | `~900 ms` *(full)* | `74.85%` | `82.04%` | `50.86%` | `62.00%` | `70.40%` |
| `FluxIME v12.1` (`v11` + `UER-102M` + `v9.0`) | `495.6 MB` | `19.9 ms` | `74.25%` | `82.04%` | `54.31%` | `58.00%` | `70.60%` |
| **`FluxIME v12.2` (`v12.0` + `UER-102M` + `v9.0`)** | **`545.9 MB`** | **`44.1 ms`** | **`75.45%`** | **`83.23%`** | **`54.31%`** | **`68.00%`** | **`72.40%` (#1)** |

## Privacy & License
- **100% Local Offline, Zero Telemetry**: All keystrokes and inference stay strictly on-device.
- **License**: Apache License 2.0 (`FluxIME` weights & code; `uer/gpt2-chinese-cluecorpussmall` base).
