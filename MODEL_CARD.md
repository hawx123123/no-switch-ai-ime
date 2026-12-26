# Model Card — `v6_neural` (`8+2L × 512d` Cased Mixed-Language IME Seq2Seq)

## Model Summary
- **Model Type**: Encoder-Decoder Transformer (`8` Encoder layers, `2` Decoder layers, `d_model=512`, `n_heads=8`, `d_ff=2048`)
- **Parameters**: `45.09M`
- **Quantization**: ONNX Runtime Dynamic INT8 (`model_a_encoder_int8.onnx` 41.84 MiB + `model_a_decoder_step_int8.onnx` 41.12 MiB = **83.0 MiB** total)
- **FP32 vs INT8 / PyTorch Parity**: Max logit diff `4.58e-05` (`< 1e-4`)
- **Tokenizer**:
  - Encoder: Cased character + pinyin-friendly vocabulary (`encoder_vocab.json`) preserving exact ASCII case (`GPT`, `AutoCAD`, `iOS`)
  - Decoder: Hybrid atomic Hanzi + Cased English SentencePiece BPE (`dec_en_bpe.model`) + byte fallback (100% lossless)

## Training Data & Leakage Prevention
- **Total Training Rows**: `3,616,292` mixed Chinese-English / pure-Chinese / developer-CLI / context-paired sentences built via streaming public open corpora (ModelScope / HuggingFace) + synthetic pinyin conversion (`pypinyin`) + boundary-spaced English augmentation + paired homophone collision data.
- **Zero-Leakage Guarantee**: Every training row is normalized and strictly filtered against all 650 blind benchmark entries (`benchmark_corpus_150.json` + `benchmark_corpus_500_v2.json`) prior to training.

## Blind Benchmark Results (Local Windows CPU — Intel Core i5-12450H, `0 MB VRAM`)

| Benchmark | Beam | Full Top-1 EM | Pure-Neural EM | Top-5 Hit | NoCase EM | Char Acc | OverSin | P50 Latency | P95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `150-case` | 1 | 63.33% | 59.17% | 63.33% | 66.00% | 95.88% | 0 / 20 | **64.4 ms** | 142.9 ms |
| `150-case` | 4 | 64.67% | 60.83% | 83.33% | 68.00% | 95.94% | 0 / 20 | 76.2 ms | 168.0 ms |
| `500-case v2` | 4 | **64.40%** | 58.89% | **81.80%** | **68.60%** | **94.40%** | **0 / 65** | **75.4 ms** | 164.7 ms |
| `500-case v2` | 6 | 64.00% | 58.62% | 82.60% | 68.40% | 94.37% | **0 / 65** | 87.3 ms | 176.3 ms |

### Category Breakdown (`500-case v2`, `beam=4`)
- `01 Daily Mixed (日常混输)`: **70.0%**
- `04 Pure EN / Code (纯英文与代码)`: **100.0%** (`OverSin = 0/65`)
- `06 Collision Words (中英撞词)`: **46.7%** (150-case: **60.0%**)
- `08 Proper Nouns (专名大小写)`: **72.0%**
- `11 Numbers & Units (数字单位)`: **90.0%**

## Known Limitations
- Pure long Chinese formal prose trails mature dictionary-based Chinese IMEs (Sogou / WeChat); mitigated in daily use by local self-learning word frequency (`user_freq.json`) and custom hotwords (`user_dict.json`).
- Very rare brand-new slang/acronyms not present in training data should be added to `user_dict.json`.

## Intended Use & Ethical Notes
- Designed strictly as a local, offline assistive input method. All inference runs locally with zero telemetry and zero network transmission of keystrokes.
