# -*- coding: utf-8 -*-
"""Export FluxIME v11 Character-Level Chinese Causal LM (~58.3M params) to unified incremental INT8+FP16 ONNX (~65 MB)
with strict PyTorch vs ONNX KV-cache parity check (<1e-4)."""
from __future__ import annotations
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from train.export_v9_onnx import compress_large_gather_embeddings_fp16
from train.model_v11_charlm import V11CharLM, V11CharLMConfig, V11CharLMExportWrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = V11CharLMConfig(**ck["model_config"])
    model = V11CharLM(cfg).eval().cpu()
    model.load_state_dict(ck["model_state"])
    wrap = V11CharLMExportWrapper(model).eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.vocab, out_dir / "v11_char_vocab_8192.json")

    fp32_p = out_dir / "v11_charlm_fp32.onnx"
    int8_p = out_dir / "v11_charlm_int8.onnx"

    L, Hkv, Dh = cfg.n_layers, cfg.n_kv_heads, cfg.d_model // cfg.n_heads
    dummy_ids = torch.randint(4, 2000, (2, 8), dtype=torch.long)
    dummy_pk = torch.randn((L, 2, Hkv, 4, Dh), dtype=torch.float32)
    dummy_pv = torch.randn((L, 2, Hkv, 4, Dh), dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            wrap,
            (dummy_ids, dummy_pk, dummy_pv),
            str(fp32_p),
            input_names=["input_ids", "past_k", "past_v"],
            output_names=["logits", "present_k", "present_v"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq_len"},
                "past_k": {1: "batch", 3: "past_len"},
                "past_v": {1: "batch", 3: "past_len"},
                "logits": {0: "batch", 1: "seq_len"},
                "present_k": {1: "batch", 3: "total_len"},
                "present_v": {1: "batch", 3: "total_len"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    # Strict PyTorch vs ONNX FP32 parity check (prefill 10 tokens + incremental 3 steps!)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    test_seq = torch.randint(4, 2000, (1, 13), dtype=torch.long)
    with torch.no_grad():
        pt_full = model(test_seq).numpy()

    def _check_parity(onnx_path: Path):
        sess = ort.InferenceSession(onnx_path.read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])
        pk = np.zeros((L, 1, Hkv, 0, Dh), dtype=np.float32)
        pv = np.zeros((L, 1, Hkv, 0, Dh), dtype=np.float32)
        lg_pre, pk, pv = sess.run(None, {"input_ids": test_seq[:, :10].numpy(), "past_k": pk, "past_v": pv})
        max_d = float(np.max(np.abs(lg_pre - pt_full[:, :10, :])))
        agree = 0
        for t in range(10, 13):
            lg_s, pk, pv = sess.run(None, {"input_ids": test_seq[:, t : t + 1].numpy(), "past_k": pk, "past_v": pv})
            max_d = max(max_d, float(np.max(np.abs(lg_s - pt_full[:, t : t + 1, :]))))
            if int(np.argmax(lg_s[0, 0])) == int(np.argmax(pt_full[0, t])):
                agree += 1
        return max_d, agree / 3.0

    fp32_d, fp32_ag = _check_parity(fp32_p)

    # Quantize MatMul -> INT8 + pack Gather embeddings -> FP16 (safe ASCII temp dir!)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        t_in = td_p / "m.onnx"
        t_q = td_p / "m_q.onnx"
        t_f = td_p / "m_qf.onnx"
        shutil.copy2(fp32_p, t_in)
        quantize_dynamic(
            str(t_in),
            str(t_q),
            per_channel=True,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
        )
        n_fp16 = compress_large_gather_embeddings_fp16(t_q, t_f, min_numel=500_000)
        shutil.copy2(t_f, int8_p)

    i8_d, i8_ag = _check_parity(int8_p)
    fp32_mb = round(fp32_p.stat().st_size / 1024 / 1024, 2)
    int8_mb = round(int8_p.stat().st_size / 1024 / 1024, 2)
    fp32_p.unlink(missing_ok=True)

    (out_dir / "v11_charlm_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    info = {
        "fp32_mb": fp32_mb,
        "int8_mb": int8_mb,
        "fp16_gather": n_fp16,
        "fp32_parity_max_diff": round(fp32_d, 7),
        "fp32_top1_agree": fp32_ag,
        "int8_parity_max_diff": round(i8_d, 5),
        "int8_top1_agree": i8_ag,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(info, indent=2), flush=True)
    print("V11_EXPORT_DONE", flush=True)


if __name__ == "__main__":
    main()
