# Model Card — 流韵输入法 · FluxIME `v11.0` Dual-Track Flagship (`V11CharLM 58.3M` + `v9.0-Qwen4L 91.8M`)

## Architecture Overview
FluxIME `v11.0` pairs two compact pure-CPU ONNX models (`0 MB` GPU VRAM, **zero `366 MB .gram` required**):

### Track 1: `V11CharLM` (Pure-Chinese Sentences, Hard Homophone Reranking & Partial Jianpin)
- **Architecture**: Decoder-only Character-Level Chinese Causal LM (`12` layers, `d_model=640`, GQA `10` Q heads / `2` KV heads, SwiGLU `d_ff=1792`, RoPE, RMSNorm, tied embeddings)
- **Vocabulary**: **`8,192`** atomic single-character tokens (100% GB2312 `6,763/6,763` + `1,300+` classical poetry/name Hanzi + punctuation) — eliminates BPE UTF-8 byte-splitting on rare Hanzi
- **Parameters**: **`58.34M`**
- **Quantization & Footprint**: ONNX Runtime **Per-Channel `QInt8`** (`MatMul`) + **`FP16`** (`Gather` embeddings):
  - `v11_charlm_int8.onnx`: **`66.60 MB`** (`60.60 MB` zipped with vocab & config)
  - FP32 PyTorch ↔ ONNX KV-cache parity: `1.81e-05` (`100%` Top-1 agreement)
  - Per-Channel `QInt8` max log-prob diff vs FP32: `0.315` (4× tighter than Per-Tensor `QUInt8` `1.260`)
- **Decoding Engine (`infer/charlm_pinyin_decoder.py`)**:
  - True Character-Position Pinyin-DAG Constrained Beam Search with wide initial beam (`beam0 = 20`)
  - Exact modern Mandarin pronunciation intersection (`413` syllables, purging archaic dialect readings and prefix leaks)
  - Native support for glued pinyin, spaced pinyin, and arbitrary-position partial jianpin (`wojtqchifan → 我今天去吃饭`)
- **Training Data & Zero-Leakage Protocol**:
  - `801.3M` unique pure-Chinese characters (`1,279,246` documents from public Chinese Wikipedia, FineWeb-Edu CN v2, Zhihu-KOL, Firefly, COIG-CQIA, and daily dialogue corpora)
  - Filtered against all 6 blind evaluation suites (`550,363` overlapping sentences removed via exact match, `>=5`-char substring, and 4-gram overlap `>= 0.6`)
  - Trained for `12,000` steps (`1.57B` char-steps, BF16 + `torch.compile`, cosine LR `6e-4 → 3e-5`), converging smoothly from `val_ppl = 27.35` (step 1k) to **`val_ppl = 13.981`** (`val_loss = 2.6377` at step 12k)

### Track 2: `v9.0-Qwen4L` (Mixed ZH-EN, Developer CLI, Code & Physical Typos)
- **Architecture**: `91.80M` Asymmetric Pretrained `Qwen2.5-4L` Bidirectional Encoder + `2L` Cased Hybrid Decoder (`117.18 MB` INT8+FP16 ONNX)
- **Protection Stack**: `L0` Pure-EN/Code Guard (`100.0%` zero-over-sinicization) + `SpanShield` structural wrapper + `4–7` char Idiom/Poetry Jianpin Index (`8.4 MB`) + `19 MB` pruned single-char dictionary (`105`-char / 15-page recall)

## Blind Multi-Track Evaluation (Windows Intel Core i5-12450H Pure CPU, `0 MB VRAM`)

| Track (`6,000`-case neutral suite, 84.7% pure-ZH) | `v9.0-4L` Lite (no `.gram`) | `v9.0-4L` Full (`+366MB .gram`) | **`v11.0` Dual-Track (ZERO `.gram`!)** |
| :--- | :---: | :---: | :---: |
| Pure-ZH 23-Domain Sentences (`2,000`, raw glued) | `51.40%` | `59.10%` | **`71.70%`** (`+20.30%` vs Lite) |
| Hard Homophone Reranking (`2,000`) | `49.90%` | `49.90%` | **`75.35%`** (`+25.45%`) |
| End-to-End Mixed / Typo Suite (`1,400`) | `49.21%` | `52.50%` | `45.36%` |
| Zero-Switch Mixed / CLI / Boundary (`600`) | `65.17%` | `65.33%` | `61.33%` (protected spans `87.1%`) |
| **Micro-6000 Overall** | **`51.67%`** | **`55.12%`** | **`65.73%`** (`+14.06%` vs Lite) |

## Known Limitations & Privacy
- Legacy 2005–2011 news named entities, fictional novel/game proper nouns, and newly coined internet slang remain weaker than cloud-backed commercial IMEs; mitigated in daily use via local self-learning word frequency (`user_freq.json`) and custom hotwords (`user_dict.json`).
- **100% Offline & Zero Telemetry**: All keystrokes and inference stay strictly on-device with zero network transmission.
