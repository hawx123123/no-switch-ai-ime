# -*- coding: utf-8 -*-
"""Stage 2 v4: 768d Pretrained Chinese MLM + Residual Cased Reranker (hfl/rbt6 6L×768d or chinese-macbert-base).
Workflow:
  1. Download `dienstag/rbt6` (or `dienstag/chinese-macbert-base`) from ModelScope (~10s on domestic cloud!).
  2. Evaluate Epoch 0 (ZERO-SHOT Pretrained MLM fluency!) directly on `inner_val.jsonl` to measure pure 5.4B-token gain!
  3. Mine authentic Beam-6 hard negatives from Model A v4 on `reranker_mine.jsonl` (80k held-out rows).
  4. Fine-tune with ListNet Cross-Entropy (gentle backbone LR 1.5e-5, head+case LR 2e-4), evaluating `inner_val` fusion EVERY epoch!
  5. Pick the STRICTLY BEST checkpoint on `inner_val` (Epoch 0 zero-shot vs Epoch 1..2 fine-tuned), NEVER touching 150/500 benchmarks!
  6. Export FP32 ONNX + Dynamic INT8 ONNX (`model_b_reranker.onnx`, ~60MB for rbt6!) with strict parity verification.
"""
from __future__ import annotations
import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort
import requests
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader

from common.cased_wp import CasedWordPieceTokenizer
from common.norm_eval import is_soft_match
from common.tokenizers import DecoderTokenizer, EncoderTokenizer
from train.mine_and_train_reranker import ListNetDataset, collate_listnet, gpu_beam_decode_batch, mine_groups
from train.model_reranker_v4 import CasedMLMReranker
from train.model_seq2seq import Seq2SeqConfig, Seq2SeqIME


def download_ms_backbone(repo: str, cache_dir: Path) -> Path:
    mdir = cache_dir / repo.replace("/", "__")
    mdir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "vocab.txt", "pytorch_model.bin"):
        dst = mdir / fn
        if dst.exists() and dst.stat().st_size > 100:
            continue
        url = f"https://modelscope.cn/models/{repo}/resolve/master/{fn}"
        print(f"[ModelB-v4] Downloading {url} ...", flush=True)
        with requests.get(url, stream=True, timeout=(20, 180)) as r:
            r.raise_for_status()
            tmp = dst.with_suffix(".part")
            with tmp.open("wb") as f:
                for ch in r.iter_content(chunk_size=1 << 20):
                    if ch:
                        f.write(ch)
            tmp.replace(dst)
    return mdir


@torch.no_grad()
def precompute_val_beams(
    model_a: Seq2SeqIME,
    enc_tok: EncoderTokenizer,
    dec_tok: DecoderTokenizer,
    inner_val_jsonl: Path,
    device: torch.device,
    n_eval: int = 1500,
):
    rows = []
    with inner_val_jsonl.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_eval:
                break
            rows.append(json.loads(line))
    model_a.eval()
    cached = []
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        beam_out = gpu_beam_decode_batch(model_a, enc_tok, dec_tok, batch, device, beam_size=6, max_steps=72)
        for item, cands in zip(batch, beam_out):
            if cands:
                cached.append((item.get("context", ""), item["input"], item["target"], cands))
    a_ok = sum(1 for _, _, g, cs in cached if is_soft_match(cs[0][0], g))
    o_ok = sum(1 for _, _, g, cs in cached if any(is_soft_match(c[0], g) for c in cs))
    print(f"[ModelB-v4] Cached {len(cached)} inner_val beams | ModelA-only={a_ok/len(cached)*100:.2f}%, Top6-Oracle={o_ok/len(cached)*100:.2f}%", flush=True)
    return cached


@torch.no_grad()
def eval_fusion_on_cached(
    model_b: CasedMLMReranker,
    b_tok: CasedWordPieceTokenizer,
    cached_val,
    device: torch.device,
) -> Dict[str, float]:
    model_b.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    scored_items = []
    for ctx, raw, gold, cands in cached_val:
        enc_list = [b_tok.encode_triple(ctx, raw, txt, 96) for txt, _ in cands]
        max_l = max(len(x[0]) for x in enc_list)
        K = len(enc_list)
        ids = torch.zeros((K, max_l), dtype=torch.long, device=device)
        mask = torch.zeros((K, max_l), dtype=torch.float32, device=device)
        seg = torch.zeros((K, max_l), dtype=torch.long, device=device)
        cids = torch.zeros((K, max_l), dtype=torch.long, device=device)
        for j, (ii, ss, cc) in enumerate(enc_list):
            ids[j, : len(ii)] = torch.tensor(ii, dtype=torch.long, device=device)
            mask[j, : len(ii)] = 1.0
            seg[j, : len(ii)] = torch.tensor(ss, dtype=torch.long, device=device)
            cids[j, : len(ii)] = torch.tensor(cc, dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            b_scores = model_b(ids, mask, seg, cids).float().cpu().tolist()
        scored_items.append((gold, [(txt, lp, bs) for (txt, lp), bs in zip(cands, b_scores)]))

    a_only_ok = sum(1 for g, cs in scored_items if is_soft_match(cs[0][0], g))
    oracle_ok = sum(1 for g, cs in scored_items if any(is_soft_match(c[0], g) for c in cs))

    best_beta = 0.0
    best_em = -1.0
    grid = [0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0]
    for beta in grid:
        ok = sum(1 for g, cs in scored_items if is_soft_match(max(cs, key=lambda c: c[1] + beta * c[2])[0], g))
        em = ok / max(1, len(scored_items))
        if em > best_em:
            best_em = em
            best_beta = beta

    return {
        "alpha_model_a": 1.0,
        "beta_model_b": best_beta,
        "inner_val_a_only_em": round(a_only_ok / max(1, len(scored_items)), 4),
        "inner_val_fused_em": round(best_em, 4),
        "inner_val_top6_oracle": round(oracle_ok / max(1, len(scored_items)), 4),
    }


def export_reranker_v4_onnx(model: CasedMLMReranker, vocab_src: Path, out_dir: Path, quantize_int8: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vocab_src, out_dir / "reranker_vocab.txt")
    (out_dir / "reranker_config.json").write_text(json.dumps(model.cfg, indent=2), encoding="utf-8")

    model_cpu = model.eval().cpu()
    fp32_path = out_dir / "model_b_reranker_fp32.onnx"
    final_path = out_dir / "model_b_reranker.onnx"
    B, L = 4, 40
    dummy_ids = torch.randint(1, 500, (B, L), dtype=torch.long)
    dummy_mask = torch.ones((B, L), dtype=torch.float32)
    dummy_seg = torch.ones((B, L), dtype=torch.long)
    dummy_seg[:, :4] = 0
    dummy_case = torch.randint(0, 5, (B, L), dtype=torch.long)

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            (dummy_ids, dummy_mask, dummy_seg, dummy_case),
            str(fp32_path),
            input_names=["input_ids", "attention_mask", "token_type_ids", "case_ids"],
            output_names=["scores"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq_len"},
                "attention_mask": {0: "batch", 1: "seq_len"},
                "token_type_ids": {0: "batch", 1: "seq_len"},
                "case_ids": {0: "batch", 1: "seq_len"},
                "scores": {0: "batch"},
            },
            opset_version=17,
            do_constant_folding=True,
        )
        pt_out = model_cpu(dummy_ids, dummy_mask, dummy_seg, dummy_case).numpy()

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(fp32_path), sess_options=so, providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        None,
        {
            "input_ids": dummy_ids.numpy(),
            "attention_mask": dummy_mask.numpy(),
            "token_type_ids": dummy_seg.numpy(),
            "case_ids": dummy_case.numpy(),
        },
    )[0]
    diff = float(np.max(np.abs(pt_out - ort_out)))
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"[ModelB-v4 FP32 ONNX] size={fp32_mb:.2f}MB, parity max_abs_diff={diff:.6e}", flush=True)
    assert diff < 1e-4, f"Model B v4 parity failed: {diff}"

    if quantize_int8:
        quantize_dynamic(
            str(fp32_path),
            str(final_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul"],
        )
        int8_mb = final_path.stat().st_size / (1024 * 1024)
        print(f"[ModelB-v4 INT8 ONNX] size={int8_mb:.2f}MB (compressed {fp32_mb/int8_mb:.2f}x!)", flush=True)
        fp32_path.unlink(missing_ok=True)
    else:
        fp32_path.replace(final_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a-ckpt", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--onnx-dir", type=str, required=True)
    ap.add_argument("--backbone", type=str, default="dienstag/rbt6", help="dienstag/rbt6 (6L×768d) or dienstag/chinese-macbert-base (12L×768d)")
    ap.add_argument("--cache-dir", type=str, default="raw_cache")
    ap.add_argument("--max-mine", type=int, default=80000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-groups", type=int, default=24)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    data_dir = Path(args.data_dir)
    onnx_dir = Path(args.onnx_dir)
    tok_dir = data_dir / "tokenizer"

    enc_tok = EncoderTokenizer.load(tok_dir / "encoder_vocab.json")
    dec_tok = DecoderTokenizer.load(tok_dir)

    ck = torch.load(args.model_a_ckpt, map_location=device)
    cfg_a = Seq2SeqConfig(**ck["config"])
    model_a = Seq2SeqIME(cfg_a).to(device).eval()
    model_a.load_state_dict(ck["model_state"])

    print(f"[ModelB-v4] Step 1: Loading pretrained {args.backbone} ...", flush=True)
    mdir = download_ms_backbone(args.backbone, Path(args.cache_dir))
    mcfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    b_tok = CasedWordPieceTokenizer(mdir / "vocab.txt")

    model_b = CasedMLMReranker(
        vocab_size=mcfg["vocab_size"],
        hidden_size=mcfg["hidden_size"],
        num_layers=mcfg["num_hidden_layers"],
        num_heads=mcfg["num_attention_heads"],
        intermediate_size=mcfg["intermediate_size"],
        max_pos=mcfg.get("max_position_embeddings", 512),
        dropout=0.1,
        sep_id=b_tok.sep_id,
    ).to(device)
    pt_sd = torch.load(mdir / "pytorch_model.bin", map_location="cpu")
    loaded, mlm_ok = model_b.load_hf_pretrained(pt_sd)
    print(f"[ModelB-v4] Loaded {loaded} tensors (pretrained MLM head={mlm_ok})!", flush=True)

    # Precompute inner_val beams once so we can compare Epoch 0 (Zero-Shot MLM) vs Fine-Tuned epochs apples-to-apples!
    cached_val = precompute_val_beams(model_a, enc_tok, dec_tok, data_dir / "inner_val.jsonl", device, n_eval=1500)
    f0 = eval_fusion_on_cached(model_b, b_tok, cached_val, device)
    print(f"[ModelB-v4 ZERO-SHOT MLM ep=0] {json.dumps(f0)}", flush=True)

    best_em = f0["inner_val_fused_em"]
    best_fusion = f0
    best_state = {k: v.cpu().clone() for k, v in model_b.state_dict().items()}
    best_tag = "ep0_zero_shot_mlm"

    print(f"[ModelB-v4] Step 2: Mining Beam-6 hard negatives from Model A v4 ({args.max_mine:,} rows) ...", flush=True)
    groups = mine_groups(model_a, enc_tok, dec_tok, data_dir / "reranker_mine.jsonl", device, max_items=args.max_mine)
    rng = random.Random(42)
    rng.shuffle(groups)
    n_val = max(1000, int(len(groups) * 0.04))
    val_groups = groups[:n_val]
    train_groups = groups[n_val:]
    print(f"[ModelB-v4] Mined groups: train={len(train_groups):,}, val={len(val_groups):,}", flush=True)

    train_loader = DataLoader(
        ListNetDataset(train_groups, b_tok, max_len=96),
        batch_size=args.batch_groups,
        shuffle=True,
        num_workers=4 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_listnet,
    )
    val_loader = DataLoader(
        ListNetDataset(val_groups, b_tok, max_len=96),
        batch_size=args.batch_groups,
        shuffle=False,
        num_workers=2 if device.type == "cuda" else 0,
        collate_fn=collate_listnet,
    )

    head_params = list(model_b.case_embeddings.parameters()) + list(model_b.score_head.parameters()) + [model_b.mlm_scale]
    head_ids = {id(p) for p in head_params}
    base_params = [p for p in model_b.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": 1.5e-5}, {"params": head_params, "lr": 2e-4}],
        weight_decay=0.01,
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup = max(50, total_steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / warmup if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))),
    )

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model_b.train()
        tot_loss = 0.0
        for step, (ids, mask, seg, cids, B, K) in enumerate(train_loader, 1):
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            seg = seg.to(device, non_blocking=True)
            cids = cids.to(device, non_blocking=True)
            labels = torch.zeros(B, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                scores = model_b(ids, mask, seg, cids).view(B, K)
                loss = F.cross_entropy(scores, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot_loss += float(loss.item())

            if step % 400 == 0 or step == len(train_loader):
                print(f"  [ModelB-v4] ep={ep}/{args.epochs} step={step}/{len(train_loader)} loss={tot_loss/step:.4f} elapsed={(time.perf_counter()-t0)/60:.1f}m", flush=True)

        # Eval ListNet val accuracy AND actual Model A+B fusion on inner_val!
        model_b.eval()
        ok = tot = 0
        with torch.no_grad():
            for ids, mask, seg, cids, B, K in val_loader:
                ids, mask, seg, cids = ids.to(device), mask.to(device), seg.to(device), cids.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                    scores = model_b(ids, mask, seg, cids).view(B, K)
                ok += int((scores.argmax(dim=-1) == 0).sum().item())
                tot += B
        f_ep = eval_fusion_on_cached(model_b, b_tok, cached_val, device)
        print(f"  [ModelB-v4 VAL] ep={ep} listnet_top1={ok/max(1,tot)*100:.2f}% | inner_val_fusion={json.dumps(f_ep)}", flush=True)
        if f_ep["inner_val_fused_em"] > best_em:
            best_em = f_ep["inner_val_fused_em"]
            best_fusion = f_ep
            best_state = {k: v.cpu().clone() for k, v in model_b.state_dict().items()}
            best_tag = f"ep{ep}_finetuned"

    print(f"[ModelB-v4] Selected BEST model: {best_tag} | fusion={json.dumps(best_fusion)}", flush=True)
    best_fusion["selected_stage"] = best_tag
    best_fusion["backbone"] = args.backbone
    (onnx_dir / "fusion_config.json").write_text(json.dumps(best_fusion, indent=2), encoding="utf-8")

    if best_fusion["beta_model_b"] > 0.0:
        model_b.load_state_dict(best_state)
        export_reranker_v4_onnx(model_b, mdir / "vocab.txt", onnx_dir, quantize_int8=True)
    else:
        print("[ModelB-v4] WARNING: beta_model_b == 0.0 -> skipping ONNX export so Model A stays lean.", flush=True)
    print("[ModelB-v4] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
