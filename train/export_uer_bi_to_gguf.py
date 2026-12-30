# -*- coding: utf-8 -*-
"""Convert trained `UER-102M-Bi` (`best_uer102m_bi_fp16.pt` + `config.json` + `vocab.txt`)
to native `llama.cpp` GGUF (`F16` -> `Q8_0` + `Q5_K_M`) with exact GPT-2 Conv1D transpose!"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

V3 = Path(r"E:\04_其他会话与工具项目归档\2026-12-24_AI无切换中英混输输入法架构方案\v3_neural")
sys.path.append(str(V3 / ".venv" / "Lib" / "site-packages"))

import gguf
import numpy as np
import torch

LLAMA_BIN = Path(r"C:\Users\xiawan\.gemini\antigravity\brain\d6e9436d-7672-4813-967c-7e69df596a8c\scratch\llama_bin")


def convert_ckpt_to_gguf(ckpt_dir: Path, pt_name: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    vocab = [ln.rstrip("\r\n") for ln in (ckpt_dir / "vocab.txt").open("r", encoding="utf-8")]
    vocab_size = len(vocab)
    assert vocab_size == int(cfg["vocab_size"]), f"vocab len {vocab_size} != config {cfg['vocab_size']}"

    sd = torch.load(ckpt_dir / pt_name, map_location="cpu", weights_only=False)
    d_model = int(cfg["n_embd"])
    n_layer = int(cfg["n_layer"])
    n_head = int(cfg["n_head"])
    n_ctx = int(cfg["n_positions"])
    eps = float(cfg.get("layer_norm_epsilon", 1e-5))
    d_ff = 4 * d_model

    f16_path = out_dir / "uer102m_bi_f16.gguf"
    writer = gguf.GGUFWriter(str(f16_path), arch="gpt2")
    writer.add_name("FluxIME-UER-102M-Bi-Unified")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    writer.add_context_length(n_ctx)
    writer.add_embedding_length(d_model)
    writer.add_block_count(n_layer)
    writer.add_feed_forward_length(d_ff)
    writer.add_head_count(n_head)
    writer.add_layer_norm_eps(eps)

    writer.add_tokenizer_model("bert")
    tok_types = [
        gguf.TokenType.CONTROL.value if (t.startswith("[") and t.endswith("]")) else gguf.TokenType.NORMAL.value
        for t in vocab
    ]
    writer.add_token_list(vocab)
    writer.add_token_types(tok_types)
    writer.add_bos_token_id(101)
    writer.add_eos_token_id(102)
    writer.add_unk_token_id(100)
    writer.add_pad_token_id(0)

    def _get(k: str) -> np.ndarray:
        if k in sd:
            return sd[k].detach().float().numpy()
        alt = "transformer." + k
        if alt in sd:
            return sd[alt].detach().float().numpy()
        raise KeyError(f"Missing key {k}")

    wte = _get("wte.weight")
    wpe = _get("wpe.weight")
    writer.add_tensor("token_embd.weight", wte.astype(np.float16))
    writer.add_tensor("position_embd.weight", wpe.astype(np.float16))
    writer.add_tensor("output_norm.weight", _get("ln_f.weight").astype(np.float32))
    writer.add_tensor("output_norm.bias", _get("ln_f.bias").astype(np.float32))

    for i in range(n_layer):
        p = f"h.{i}."
        b = f"blk.{i}."
        writer.add_tensor(b + "attn_norm.weight", _get(p + "ln_1.weight").astype(np.float32))
        writer.add_tensor(b + "attn_norm.bias", _get(p + "ln_1.bias").astype(np.float32))
        writer.add_tensor(b + "attn_qkv.weight", _get(p + "attn.c_attn.weight").T.copy().astype(np.float16))
        writer.add_tensor(b + "attn_qkv.bias", _get(p + "attn.c_attn.bias").astype(np.float32))
        writer.add_tensor(b + "attn_output.weight", _get(p + "attn.c_proj.weight").T.copy().astype(np.float16))
        writer.add_tensor(b + "attn_output.bias", _get(p + "attn.c_proj.bias").astype(np.float32))
        writer.add_tensor(b + "ffn_norm.weight", _get(p + "ln_2.weight").astype(np.float32))
        writer.add_tensor(b + "ffn_norm.bias", _get(p + "ln_2.bias").astype(np.float32))
        writer.add_tensor(b + "ffn_up.weight", _get(p + "mlp.c_fc.weight").T.copy().astype(np.float16))
        writer.add_tensor(b + "ffn_up.bias", _get(p + "mlp.c_fc.bias").astype(np.float32))
        writer.add_tensor(b + "ffn_down.weight", _get(p + "mlp.c_proj.weight").T.copy().astype(np.float16))
        writer.add_tensor(b + "ffn_down.bias", _get(p + "mlp.c_proj.bias").astype(np.float32))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote F16: {f16_path} ({f16_path.stat().st_size/1024/1024:.1f} MB)")

    for qtype, fname in [("Q8_0", "uer102m_bi_q8_0.gguf"), ("Q5_K_M", "uer102m_bi_q5_k_m.gguf")]:
        dst = out_dir / fname
        r = subprocess.run([str(LLAMA_BIN / "llama-quantize.exe"), str(f16_path), str(dst), qtype], capture_output=True, text=True)
        print(f"Quantize {qtype}: rc={r.returncode} -> {dst} ({dst.stat().st_size/1024/1024:.1f} MB)")
        if r.returncode != 0:
            print(r.stderr[-600:])
            raise RuntimeError(f"Quantize {qtype} failed")

    # Copy vocab.txt alongside GGUFs for fast direct lookup
    (out_dir / "vocab.txt").write_text((ckpt_dir / "vocab.txt").read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--pt_name", default="best_uer102m_bi_fp16.pt")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    convert_ckpt_to_gguf(Path(args.ckpt_dir), args.pt_name, Path(args.out_dir))
