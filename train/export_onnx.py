# -*- coding: utf-8 -*-
"""Export trained Model A (Seq2SeqIME) to two FP32 ONNX models:
  1. model_a_encoder.onnx      (runs ONCE per sentence, precomputes cross_k / cross_v)
  2. model_a_decoder_step.onnx (1-step incremental decoder with KV cache)
And performs strict PyTorch vs ONNXRuntime numerical parity verification (max abs diff < 1e-4)!
"""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from train.model_seq2seq import DecoderStepExportWrapper, EncoderExportWrapper, Seq2SeqConfig, Seq2SeqIME


def export_and_verify(ckpt_path: Path, tok_dir: Path, out_dir: Path, quantize_int8: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = Seq2SeqConfig(**ck["config"])
    model = Seq2SeqIME(cfg).eval()
    model.load_state_dict(ck["model_state"])

    enc_wrap = EncoderExportWrapper(model).eval()
    dec_wrap = DecoderStepExportWrapper(model).eval()

    # Copy tokenizer assets + config into ONNX bundle directory
    for fn in ("encoder_vocab.json", "decoder_vocab.json", "dec_en_bpe.model"):
        src = tok_dir / fn
        if src.exists():
            shutil.copy2(src, out_dir / fn)
    (out_dir / "model_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    enc_onnx = out_dir / "model_a_encoder.onnx"
    dec_onnx = out_dir / "model_a_decoder_step.onnx"

    # Dummy tensors for tracing
    B, S, P = 2, 16, 3
    H = cfg.n_heads
    Dh = cfg.d_model // cfg.n_heads
    L = cfg.dec_layers

    dummy_src = torch.randint(1, min(100, cfg.enc_vocab_size), (B, S), dtype=torch.long)
    dummy_mask = torch.ones((B, S), dtype=torch.float32)
    dummy_mask[1, -3:] = 0.0

    with torch.no_grad():
        torch.onnx.export(
            enc_wrap,
            (dummy_src, dummy_mask),
            str(enc_onnx),
            input_names=["src_ids", "src_mask"],
            output_names=["cross_k", "cross_v"],
            dynamic_axes={
                "src_ids": {0: "batch", 1: "src_len"},
                "src_mask": {0: "batch", 1: "src_len"},
                "cross_k": {1: "batch", 3: "src_len"},
                "cross_v": {1: "batch", 3: "src_len"},
            },
            opset_version=17,
            do_constant_folding=True,
        )

        cross_k, cross_v = enc_wrap(dummy_src, dummy_mask)
        dummy_tgt = torch.tensor([[cfg.bos_id], [cfg.bos_id]], dtype=torch.long)
        dummy_pos = torch.tensor([P], dtype=torch.long)
        dummy_pk = torch.randn((L, B, H, P, Dh), dtype=torch.float32)
        dummy_pv = torch.randn((L, B, H, P, Dh), dtype=torch.float32)

        torch.onnx.export(
            dec_wrap,
            (dummy_tgt, dummy_pos, dummy_mask, cross_k, cross_v, dummy_pk, dummy_pv),
            str(dec_onnx),
            input_names=["tgt_id", "step_pos", "src_mask", "cross_k", "cross_v", "past_k", "past_v"],
            output_names=["logits", "present_k", "present_v"],
            dynamic_axes={
                "tgt_id": {0: "batch"},
                "src_mask": {0: "batch", 1: "src_len"},
                "cross_k": {1: "batch", 3: "src_len"},
                "cross_v": {1: "batch", 3: "src_len"},
                "past_k": {1: "batch", 3: "past_len"},
                "past_v": {1: "batch", 3: "past_len"},
                "logits": {0: "batch"},
                "present_k": {1: "batch", 3: "new_len"},
                "present_v": {1: "batch", 3: "new_len"},
            },
            opset_version=17,
            do_constant_folding=True,
        )

    # Strict Numerical Parity Check: PyTorch full forward vs step-by-step ONNX KV-cache (including P=0!)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    enc_sess = ort.InferenceSession(str(enc_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    test_src = torch.randint(1, min(100, cfg.enc_vocab_size), (1, 14), dtype=torch.long)
    test_mask = torch.ones((1, 14), dtype=torch.float32)
    test_tgt = torch.tensor([[cfg.bos_id, 12, 34, 56, 78]], dtype=torch.long)

    with torch.no_grad():
        pt_logits = model(test_src, test_mask, test_tgt).numpy()  # [1, 5, V]

    ck_np, cv_np = enc_sess.run(None, {"src_ids": test_src.numpy(), "src_mask": test_mask.numpy()})
    pk_np = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)
    pv_np = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)

    max_diff = 0.0
    for step in range(test_tgt.shape[1]):
        tid = test_tgt[:, step : step + 1].numpy()
        pos = np.array([step], dtype=np.int64)
        logits_np, pk_np, pv_np = dec_sess.run(
            None,
            {
                "tgt_id": tid,
                "step_pos": pos,
                "src_mask": test_mask.numpy(),
                "cross_k": ck_np,
                "cross_v": cv_np,
                "past_k": pk_np,
                "past_v": pv_np,
            },
        )
        diff = float(np.max(np.abs(logits_np - pt_logits[:, step, :])))
        max_diff = max(max_diff, diff)

    enc_mb = enc_onnx.stat().st_size / (1024 * 1024)
    dec_mb = dec_onnx.stat().st_size / (1024 * 1024)
    print(f"[ONNX Export] enc={enc_mb:.2f}MB, dec={dec_mb:.2f}MB, total={enc_mb+dec_mb:.2f}MB")
    print(f"[ONNX Parity] max_abs_diff (PyTorch vs ORT KV-cache, steps 0..4) = {max_diff:.6e}")
    assert max_diff < 1e-4, f"Parity check failed: {max_diff}"
    print("[ONNX Parity] PASS (< 1e-4)!")

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        enc_q = out_dir / "model_a_encoder_int8.onnx"
        dec_q = out_dir / "model_a_decoder_step_int8.onnx"
        quantize_dynamic(str(enc_onnx), str(enc_q), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"])
        quantize_dynamic(str(dec_onnx), str(dec_q), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"])
        q_enc_mb = enc_q.stat().st_size / (1024 * 1024)
        q_dec_mb = dec_q.stat().st_size / (1024 * 1024)
        print(f"[ONNX INT8] enc={q_enc_mb:.2f}MB, dec={q_dec_mb:.2f}MB, total={q_enc_mb+q_dec_mb:.2f}MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tok-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--quantize-int8", action="store_true")
    args = ap.parse_args()
    export_and_verify(Path(args.ckpt), Path(args.tok_dir), Path(args.out_dir), quantize_int8=args.quantize_int8)


if __name__ == "__main__":
    main()
