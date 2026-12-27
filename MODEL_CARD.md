# Model Card — 流韵输入法 · FluxIME `v9.0-Qwen4L` (`91.8M` Asymmetric Pretrained IME)

## Model Summary
- **Architecture**: Asymmetric Pretrained-Encoder + Shallow-Decoder Seq2Seq (`V9AsymIME`)
  - **Encoder**: First `4` native GQA layers (`d_model=896`, `14` Q heads / `2` KV heads, SwiGLU `d_ff=4864`, RoPE, RMSNorm) sliced from `Qwen2.5-0.5B` with causal mask removed (Bidirectional PrefixLM) + `Linear(896 → 512) + LayerNorm(512)` bridge.
  - **Decoder**: `2` Transformer decoder layers (`d_model=512`, `8` heads, `d_ff=2048`), warm-started from `v8` (`56` tensors) with tied output embedding (`13,772` cased hybrid vocab).
- **Parameters**: **`91.80M`** (`76.24M` encoder + `15.56M` decoder)
- **Quantization & Disk Footprint**: ONNX Runtime Dynamic `INT8` (`MatMul`) + `FP16` (`Gather` embeddings):
  - `v9_encoder_int8.onnx`: **`89.50 MB`**
  - `v9_decoder_step_int8.onnx`: **`27.67 MB`**
  - **Total**: **`117.18 MB`** (`88.10 MB` zipped)
- **FP32 PyTorch ↔ ORT KV-Cache Parity**: Max logit diff **`7.77e-05`** (`< 1e-4`, Top-1 agreement `100%`)
- **Tokenizers (Zero External Rust Dependency)**:
  - **Encoder (`v9_enc_vocab.json`, `18,000` tokens)**: Pure-Python Span-Aware Native Qwen2.5 tokenizer — encodes `[CTX]` and `[DRAFT]` with pruned native Qwen BPE (~1.7× compression) and `<raw_input>` strictly character-by-character using Qwen's native single-char / byte IDs (zero BPE boundary distortion on glued mixed strings or typos).
  - **Decoder (`decoder_vocab.json` + `dec_en_bpe.model`, `13,772` tokens)**: Atomic Hanzi + Cased English SentencePiece BPE + 256 UTF-8 byte fallback.

## Training Data & Strict 4-Benchmark Zero-Leakage Protocol
- **Dataset Size**: `876,656` training rows + `13,823` validation rows (`inner_val.jsonl`), combining:
  - `349,990` clean Chinese / digits / proper nouns
  - `302,663` organic & boundary-spaced bilingual mixed sentences
  - `91,913` pure English & Latin prose
  - `79,262` developer CLI / code / command-line mixed rows
  - `50,000` synthetic 5-class physical QWERTY motor-typo rows (adjacent swap, Euclidean neighbor key, extra repeat, initial `l↔r`, dropped trailing vowel/nasal)
  - `2,828` targeted spaced code-call / split-acronym / English collision guard rows
- **Rime Wanxiang Draft Tagging**: `71.5%` of training rows carry span-aware Rime Wanxiang + `.gram` drafts, trained with `25%` dynamic `draft_dropout` + `50%` extra masking on low-overlap bad drafts.
- **4-Benchmark Zero-Leakage Guarantee**: Every training and validation row was filtered against all 4 blind benchmarks (`benchmark_corpus_150.json`, `benchmark_corpus_500_v2.json`, `compose-test-3871.jsonl`, and the 100-case ZH-EN edge protocol suite) using exact compact match, `>=5`-char substring containment, and `4`-gram overlap `>= 0.6` (`76,093` overlapping training rows and `1,177` validation rows purged).
- **Training Schedule**: 2-stage BF16 differential LR (`250` frozen-encoder bridge-alignment steps, then `lr_enc=6e-5` / `lr_dec=2.5e-4` cosine decay, 2 epochs = `13,906` steps, final `val_loss=0.1628`, `inner_val strict_em=60.00%`).

## Unified Blind Benchmark Results (Windows Intel Core i5-12450H Pure CPU, `0 MB VRAM`)

| Suite & Mode | `strict_em` | `soft_em` | `Top-5 (no fb)` | OverSin / Halluc | Latency P50 / P95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `500-case v2` (`beam=4`) | **63.80%** (319/500) | **66.80%** (334/500) | **81.20%** | `0` / `0` | `120.3 / 596.3 ms` |
| `500-case v2` (`beam=1` Fast) | **63.40%** (317/500) | **66.80%** (334/500) | `69.00%` | `0` / `0` | **`71.0 / 124.7 ms`** |
| `100-case ZH-EN Edge Protocol` | **62/100** (Exact) | **65/100** (Relaxed) | `83/85` spans (`97.6%`) | `0` proto err | **`120.7 / 313.0 ms`** |
| `3,871-case Open Suite` (`beam=4`) | `46.06%` (1,783) | `50.37%` (1,950) | **62.26%** | `0` / `0` | **`45.8 / 102.4 ms`** |

*(Process memory with Rime Wanxiang `.gram` loaded: `392.4 MB` Private USS, `0 MB` VRAM.)*

## Known Limitations & Privacy
- Heavy multi-character cross-syllable typos (`zh_t1_h1`) and newly coined internet slang remain weaker than cloud-backed commercial IMEs; mitigated in daily use by local self-learning word frequency (`user_freq.json`) and custom hotwords (`user_dict.json`).
- **100% Offline & Zero Telemetry**: All keystrokes and inference stay strictly on-device with zero network transmission.
