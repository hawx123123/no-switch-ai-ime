# -*- coding: utf-8 -*-
"""Stage 2: Hard-Negative Mining from Model A v3 + ListNet Training + ONNX Export for Model B (Cased MiniRBT-h256).
Steps:
  1. Download pretrained `hfl/minirbt-h256` from hf-mirror.com (config.json, vocab.txt, pytorch_model.bin).
  2. Run GPU-batched Beam-6 decoding with Model A v3 on `reranker_mine.jsonl` to collect authentic Hard Negatives.
  3. Augment with synthetic English-casing & spacing hard negatives so Model B excels at BOTH Chinese homophones AND English casing.
  4. Train `CasedMiniRBTReranker` with ListNet Cross-Entropy over groups of 6 candidates [gold, neg_1..neg_5].
  5. Export `model_b_reranker.onnx` + strict PyTorch vs ORT numerical parity check (< 1e-4).
  6. Tune (alpha, beta) fusion weights strictly on `inner_val.jsonl` (NEVER touches 150/500 benchmarks!).
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common.cased_wp import CasedWordPieceTokenizer
from common.norm_eval import is_soft_match, soft_norm
from common.tokenizers import BOS_ID, EOS_ID, PAD_ID, DecoderTokenizer, EncoderTokenizer
from train.model_reranker import CasedMiniRBTReranker
from train.model_seq2seq import Seq2SeqConfig, Seq2SeqIME

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")


def download_minirbt(cache_dir: Path, data_dir: Path | None = None) -> Path:
    # Prefer bundled offline minirbt inside data_dir if present (zero external internet needed!)
    if data_dir is not None and (data_dir / "hfl_minirbt_h256" / "pytorch_model.bin").exists():
        print(f"[ModelB] Using bundled offline minirbt at {data_dir / 'hfl_minirbt_h256'}", flush=True)
        return data_dir / "hfl_minirbt_h256"
    mdir = cache_dir / "hfl_minirbt_h256"
    mdir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "vocab.txt", "pytorch_model.bin"):
        dst = mdir / fn
        if not dst.exists():
            url = f"https://modelscope.cn/models/dienstag/minirbt-h256/resolve/master/{fn}"
            print(f"[ModelB] Downloading {url} ...", flush=True)
            with requests.get(url, stream=True, timeout=(20, 90)) as r:
                r.raise_for_status()
                tmp = dst.with_suffix(".part")
                with tmp.open("wb") as f:
                    for ch in r.iter_content(chunk_size=1 << 19):
                        if ch:
                            f.write(ch)
                tmp.replace(dst)
    return mdir


def _make_casing_negatives(target: str, raw_input: str) -> List[str]:
    """Generate realistic casing/spacing negatives for mixed English-Chinese targets."""
    negs: List[str] = []
    # 1. All-lowercase English letters
    low = re.sub(r"[A-Z]+", lambda m: m.group(0).lower(), target)
    if soft_norm(low) != soft_norm(target):
        negs.append(low)
    # 2. Title-case mixed acronyms/camelCase (e.g., GitHub -> Github, PDF -> Pdf, WeChat -> Wechat)
    titled = re.sub(r"\b[A-Za-z]{2,}\b", lambda m: m.group(0)[0].upper() + m.group(0)[1:].lower(), target)
    if soft_norm(titled) != soft_norm(target) and titled not in negs:
        negs.append(titled)
    # 3. Raw input itself as a fallback negative (if different)
    if raw_input and soft_norm(raw_input) != soft_norm(target) and raw_input not in negs:
        negs.append(raw_input)
    # 4. Glue adjacent English words (e.g., Flat White -> FlatWhite, Exit 3 -> Exit3)
    glued = re.sub(r"([A-Za-z]) ([A-Za-z0-9])", r"\1\2", target)
    if soft_norm(glued) != soft_norm(target) and glued not in negs:
        negs.append(glued)
    return negs


@torch.no_grad()
def gpu_beam_decode_batch(
    model: Seq2SeqIME,
    enc_tok: EncoderTokenizer,
    dec_tok: DecoderTokenizer,
    items: List[Dict[str, str]],
    device: torch.device,
    beam_size: int = 6,
    max_steps: int = 72,
) -> List[List[Tuple[str, float]]]:
    """Fast GPU batched KV-cache Beam Search for mining authentic hard negatives from Model A."""
    B = len(items)
    src_seqs = [enc_tok.encode_pair(x.get("context", ""), x["input"], max_ctx=40, max_in=168)[:250] for x in items]
    max_s = max(len(s) for s in src_seqs)
    src_ids = torch.full((B, max_s), PAD_ID, dtype=torch.long, device=device)
    src_mask = torch.zeros((B, max_s), dtype=torch.float32, device=device)
    for i, s in enumerate(src_seqs):
        src_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        src_mask[i, : len(s)] = 1.0

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    L = model.cfg.dec_layers
    H = model.cfg.n_heads
    Dh = model.cfg.d_model // H
    V = model.cfg.dec_vocab_size
    scale_emb = math.sqrt(model.cfg.d_model)

    with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
        mem = model.encode(src_ids, src_mask)
        cross_ks, cross_vs = [], []
        for layer in model.dec_layers:
            ck, cv = layer.cross_attn.project_kv(mem)
            cross_ks.append(ck)
            cross_vs.append(cv)
        # Expand to [B*K, ...]
        K = beam_size
        src_bias_1 = (1.0 - src_mask.to(mem.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)

        # Step 0 (B sequences)
        tgt0 = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        pos0 = torch.zeros((1,), dtype=torch.long, device=device)
        x = model.dec_emb(tgt0) * scale_emb + model.dec_pos(pos0).unsqueeze(0)
        pk_list, pv_list = [], []
        empty_k = torch.zeros((B, H, 0, Dh), dtype=x.dtype, device=device)
        for li, layer in enumerate(model.dec_layers):
            x, nk, nv = layer.forward_step(x, empty_k, empty_k, cross_ks[li], cross_vs[li], src_bias_1)
            pk_list.append(nk)
            pv_list.append(nv)
        logits0 = model.lm_head(model.dec_norm(x)).squeeze(1).float()  # [B, V]
        lp0 = F.log_softmax(logits0, dim=-1)
        top_lp, top_id = torch.topk(lp0, K, dim=-1)  # [B, K]

        # Track sequences [B, K, step]
        seqs = top_id.unsqueeze(-1)  # [B, K, 1]
        scores = top_lp  # [B, K]
        finished = top_id == EOS_ID  # [B, K]
        lengths = torch.ones((B, K), dtype=torch.float32, device=device)

        # Tile KV caches to [B*K, H, 1, Dh] and cross K/V to [B*K, H, S, Dh]
        pk_bk = [t.unsqueeze(1).expand(B, K, H, 1, Dh).reshape(B * K, H, 1, Dh).contiguous() for t in pk_list]
        pv_bk = [t.unsqueeze(1).expand(B, K, H, 1, Dh).reshape(B * K, H, 1, Dh).contiguous() for t in pv_list]
        ck_bk = [t.unsqueeze(1).expand(B, K, H, max_s, Dh).reshape(B * K, H, max_s, Dh).contiguous() for t in cross_ks]
        cv_bk = [t.unsqueeze(1).expand(B, K, H, max_s, Dh).reshape(B * K, H, max_s, Dh).contiguous() for t in cross_vs]
        src_bias_bk = src_bias_1.unsqueeze(1).expand(B, K, 1, 1, max_s).reshape(B * K, 1, 1, max_s).contiguous()

        for step in range(1, max_steps):
            if finished.all():
                break
            cur_tok = seqs[:, :, -1].reshape(B * K, 1)
            pos_t = torch.tensor([step], dtype=torch.long, device=device)
            x = model.dec_emb(cur_tok) * scale_emb + model.dec_pos(pos_t).unsqueeze(0)
            new_pk, new_pv = [], []
            for li, layer in enumerate(model.dec_layers):
                x, nk, nv = layer.forward_step(x, pk_bk[li], pv_bk[li], ck_bk[li], cv_bk[li], src_bias_bk)
                new_pk.append(nk)
                new_pv.append(nv)
            logits = model.lm_head(model.dec_norm(x)).squeeze(1).float().view(B, K, V)
            lp = F.log_softmax(logits, dim=-1)

            # Force finished beams to only emit PAD with 0 delta score
            if finished.any():
                fin_mask = finished.unsqueeze(-1)
                pad_lp = torch.full_like(lp, -1e9)
                pad_lp[:, :, PAD_ID] = 0.0
                lp = torch.where(fin_mask, pad_lp, lp)

            # Per-beam top-K -> [B, K*K]
            sub_lp, sub_id = torch.topk(lp, K, dim=-1)  # [B, K, K]
            cand_scores = scores.unsqueeze(-1) + sub_lp  # [B, K, K]
            cand_scores_flat = cand_scores.view(B, K * K)
            best_sc, best_idx = torch.topk(cand_scores_flat, K, dim=-1)  # [B, K]

            parent_beam = best_idx // K  # [B, K]
            tok_choice = torch.gather(sub_id.view(B, K * K), 1, best_idx)  # [B, K]

            # Gather parent sequences & KV caches
            gather_idx = parent_beam.unsqueeze(-1).expand(B, K, seqs.size(-1))
            prev_seqs = torch.gather(seqs, 1, gather_idx)
            seqs = torch.cat([prev_seqs, tok_choice.unsqueeze(-1)], dim=-1)

            prev_fin = torch.gather(finished, 1, parent_beam)
            prev_len = torch.gather(lengths, 1, parent_beam)
            lengths = prev_len + (~prev_fin).float()
            finished = prev_fin | (tok_choice == EOS_ID)
            scores = best_sc

            # Reorder KV caches [B*K, ...]
            batch_off = (torch.arange(B, device=device) * K).unsqueeze(1)
            flat_parent = (batch_off + parent_beam).reshape(B * K)
            pk_bk = [t.index_select(0, flat_parent) for t in new_pk]
            pv_bk = [t.index_select(0, flat_parent) for t in new_pv]

    norm_scores = scores / (((5.0 + lengths) / 6.0) ** 0.6)
    seqs_cpu = seqs.cpu().tolist()
    norm_cpu = norm_scores.cpu().tolist()

    results: List[List[Tuple[str, float]]] = []
    for i in range(B):
        order = sorted(range(K), key=lambda k: norm_cpu[i][k], reverse=True)
        cands: List[Tuple[str, float]] = []
        seen = set()
        for k in order:
            txt = dec_tok.decode(seqs_cpu[i][k]).strip()
            if txt and txt not in seen:
                seen.add(txt)
                cands.append((txt, float(norm_cpu[i][k])))
        results.append(cands)
    return results


def mine_groups(
    model_a: Seq2SeqIME,
    enc_tok: EncoderTokenizer,
    dec_tok: DecoderTokenizer,
    mine_jsonl: Path,
    device: torch.device,
    max_items: int = 80000,
    batch_size: int = 64,
    group_size: int = 6,
    seed: int = 42,
) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    rows: List[Dict[str, str]] = []
    with mine_jsonl.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_items:
                break
            rows.append(json.loads(line))

    groups: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    top1_ok = 0
    top6_ok = 0

    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        beam_out = gpu_beam_decode_batch(model_a, enc_tok, dec_tok, batch, device, beam_size=group_size, max_steps=72)
        for item, cands in zip(batch, beam_out):
            gold = item["target"]
            raw_in = item["input"]
            ctx = item.get("context", "")
            cand_texts = [c[0] for c in cands]
            if cand_texts and is_soft_match(cand_texts[0], gold):
                top1_ok += 1
            if any(is_soft_match(x, gold) for x in cand_texts):
                top6_ok += 1

            # Collect ONLY authentic Model A Beam-6 hard negatives first!
            negs: List[str] = []
            seen_norm = {soft_norm(gold)}
            for txt in cand_texts:
                sn = soft_norm(txt)
                if sn and sn not in seen_norm:
                    seen_norm.add(sn)
                    negs.append(txt)
            # Only add at most 1 casing/spacing negative if gold contains uppercase English, so casing shortcuts don't drown out Chinese homophones!
            if any("A" <= ch <= "Z" for ch in gold):
                for cn in _make_casing_negatives(gold, raw_in)[:1]:
                    sn = soft_norm(cn)
                    if sn and sn not in seen_norm:
                        seen_norm.add(sn)
                        negs.append(cn)

            if len(negs) < 2:
                continue
            while len(negs) < group_size - 1:
                negs.append(rng.choice(negs))
            groups.append({
                "context": ctx,
                "input": raw_in,
                "cands": [gold] + negs[: group_size - 1],
            })

        done = min(len(rows), start + batch_size)
        if done % 10240 == 0 or done == len(rows):
            print(
                f"  [Mine] {done:,}/{len(rows):,} ({time.perf_counter()-t0:.1f}s) | "
                f"ModelA held-out Top1={top1_ok/done*100:.2f}%, Top6={top6_ok/done*100:.2f}%, groups={len(groups):,}",
                flush=True,
            )
    return groups


class ListNetDataset(Dataset):
    def __init__(self, groups: List[Dict[str, object]], tok: CasedWordPieceTokenizer, max_len: int = 128):
        self.groups = groups
        self.tok = tok
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int):
        g = self.groups[idx]
        ctx = str(g["context"])
        raw = str(g["input"])
        encoded = [self.tok.encode_triple(ctx, raw, c, self.max_len) for c in g["cands"]]
        return encoded


def collate_listnet(batch):
    # batch: list of B groups, each has K (ids, seg, case)
    B = len(batch)
    K = len(batch[0])
    flat = [x for grp in batch for x in grp]
    max_l = max(len(x[0]) for x in flat)
    ids = torch.zeros((B * K, max_l), dtype=torch.long)
    mask = torch.zeros((B * K, max_l), dtype=torch.float32)
    seg = torch.zeros((B * K, max_l), dtype=torch.long)
    cids = torch.zeros((B * K, max_l), dtype=torch.long)
    for i, (ii, ss, cc) in enumerate(flat):
        n = len(ii)
        ids[i, :n] = torch.tensor(ii, dtype=torch.long)
        mask[i, :n] = 1.0
        seg[i, :n] = torch.tensor(ss, dtype=torch.long)
        cids[i, :n] = torch.tensor(cc, dtype=torch.long)
    return ids, mask, seg, cids, B, K


def export_reranker_onnx(model: CasedMiniRBTReranker, vocab_src: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vocab_src, out_dir / "reranker_vocab.txt")
    (out_dir / "reranker_config.json").write_text(json.dumps(model.cfg, indent=2), encoding="utf-8")

    model_cpu = model.eval().cpu()
    onnx_path = out_dir / "model_b_reranker.onnx"
    B, L = 6, 48
    dummy_ids = torch.randint(1, 500, (B, L), dtype=torch.long)
    dummy_mask = torch.ones((B, L), dtype=torch.float32)
    dummy_seg = torch.zeros((B, L), dtype=torch.long)
    dummy_case = torch.randint(0, 5, (B, L), dtype=torch.long)

    with torch.no_grad():
        torch.onnx.export(
            model_cpu,
            (dummy_ids, dummy_mask, dummy_seg, dummy_case),
            str(onnx_path),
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
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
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
    mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[ModelB ONNX] size={mb:.2f}MB, parity max_abs_diff={diff:.6e}", flush=True)
    assert diff < 1e-4, f"Model B ONNX parity failed: {diff}"


@torch.no_grad()
def tune_fusion_on_inner_val(
    model_a: Seq2SeqIME,
    model_b: CasedMiniRBTReranker,
    enc_tok: EncoderTokenizer,
    dec_tok: DecoderTokenizer,
    b_tok: CasedWordPieceTokenizer,
    inner_val_jsonl: Path,
    device: torch.device,
    out_dir: Path,
    n_eval: int = 1200,
) -> Dict[str, float]:
    """Tune linear fusion (alpha * model_a_lp + beta * model_b_score) strictly on inner_val."""
    rows = []
    with inner_val_jsonl.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_eval:
                break
            rows.append(json.loads(line))

    model_a.eval()
    model_b.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    scored_items = []
    for start in range(0, len(rows), 64):
        batch = rows[start : start + 64]
        beam_out = gpu_beam_decode_batch(model_a, enc_tok, dec_tok, batch, device, beam_size=6, max_steps=72)
        for item, cands in zip(batch, beam_out):
            if not cands:
                continue
            ctx = item.get("context", "")
            raw = item["input"]
            gold = item["target"]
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

    best_beta = 0.25
    best_em = -1.0
    a_only_ok = sum(1 for g, cs in scored_items if is_soft_match(cs[0][0], g))
    oracle_ok = sum(1 for g, cs in scored_items if any(is_soft_match(c[0], g) for c in cs))

    for beta in [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0]:
        ok = 0
        for g, cs in scored_items:
            best_c = max(cs, key=lambda c: c[1] + beta * c[2])[0]
            if is_soft_match(best_c, g):
                ok += 1
        em = ok / max(1, len(scored_items))
        if em > best_em:
            best_em = em
            best_beta = beta

    fusion = {
        "alpha_model_a": 1.0,
        "beta_model_b": best_beta,
        "inner_val_a_only_em": round(a_only_ok / max(1, len(scored_items)), 4),
        "inner_val_fused_em": round(best_em, 4),
        "inner_val_top6_oracle": round(oracle_ok / max(1, len(scored_items)), 4),
    }
    (out_dir / "fusion_config.json").write_text(json.dumps(fusion, indent=2), encoding="utf-8")
    print("[Fusion Tuning on inner_val]", json.dumps(fusion, indent=2), flush=True)
    return fusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a-ckpt", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--onnx-dir", type=str, required=True)
    ap.add_argument("--cache-dir", type=str, default="raw_cache")
    ap.add_argument("--max-mine", type=int, default=80000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-groups", type=int, default=32)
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

    print(f"[ModelB] Step 1: Loading pretrained hfl/minirbt-h256 ...", flush=True)
    mdir = download_minirbt(Path(args.cache_dir), data_dir=data_dir)
    mcfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    b_tok = CasedWordPieceTokenizer(mdir / "vocab.txt")

    print(f"[ModelB] Step 2: Mining hard negatives from Model A on {args.max_mine:,} held-out sentences ...", flush=True)
    groups = mine_groups(model_a, enc_tok, dec_tok, data_dir / "reranker_mine.jsonl", device, max_items=args.max_mine)
    rng = random.Random(42)
    rng.shuffle(groups)
    n_val = max(1000, int(len(groups) * 0.05))
    val_groups = groups[:n_val]
    train_groups = groups[n_val:]
    print(f"[ModelB] Mined groups: train={len(train_groups):,}, val={len(val_groups):,}", flush=True)

    model_b = CasedMiniRBTReranker(
        vocab_size=mcfg["vocab_size"],
        hidden_size=mcfg["hidden_size"],
        num_layers=mcfg["num_hidden_layers"],
        num_heads=mcfg["num_attention_heads"],
        intermediate_size=mcfg["intermediate_size"],
        max_pos=mcfg.get("max_position_embeddings", 512),
        dropout=0.1,
    ).to(device)
    pt_sd = torch.load(mdir / "pytorch_model.bin", map_location="cpu")
    loaded = model_b.load_hf_pretrained(pt_sd)
    print(f"[ModelB] Loaded {loaded} pretrained tensors from hfl/minirbt-h256!", flush=True)

    train_loader = DataLoader(
        ListNetDataset(train_groups, b_tok),
        batch_size=args.batch_groups,
        shuffle=True,
        num_workers=4 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_listnet,
    )
    val_loader = DataLoader(
        ListNetDataset(val_groups, b_tok),
        batch_size=args.batch_groups,
        shuffle=False,
        num_workers=2 if device.type == "cuda" else 0,
        collate_fn=collate_listnet,
    )

    # Gentler LR for pretrained Chinese MiniRBT backbone (3e-5) + faster LR for new case_emb & MLP head (3e-4)
    head_params = list(model_b.case_embeddings.parameters()) + list(model_b.score_head.parameters())
    head_ids = {id(p) for p in head_params}
    base_params = [p for p in model_b.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": 3e-5}, {"params": head_params, "lr": 3e-4}],
        weight_decay=0.01,
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup = max(50, total_steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: float(s + 1) / warmup if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))),
    )

    best_acc = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model_b.train()
        tot_loss = 0.0
        for step, (ids, mask, seg, cids, B, K) in enumerate(train_loader, 1):
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            seg = seg.to(device, non_blocking=True)
            cids = cids.to(device, non_blocking=True)
            labels = torch.zeros(B, dtype=torch.long, device=device)  # index 0 is gold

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
                print(f"  [ModelB] ep={ep}/{args.epochs} step={step}/{len(train_loader)} loss={tot_loss/step:.4f} elapsed={(time.perf_counter()-t0)/60:.1f}m", flush=True)

        # Eval ListNet Top-1 ranking accuracy on mined val groups
        model_b.eval()
        ok = 0
        tot = 0
        with torch.no_grad():
            for ids, mask, seg, cids, B, K in val_loader:
                ids = ids.to(device)
                mask = mask.to(device)
                seg = seg.to(device)
                cids = cids.to(device)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                    scores = model_b(ids, mask, seg, cids).view(B, K)
                ok += int((scores.argmax(dim=-1) == 0).sum().item())
                tot += B
        acc = ok / max(1, tot)
        print(f"  [ModelB VAL] ep={ep} listnet_top1_acc={acc*100:.2f}% ({ok}/{tot})", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model_b.state_dict().items()}

    if best_state is not None:
        model_b.load_state_dict(best_state)
        model_b.to(device)

    print("[ModelB] Step 4: Tuning fusion weights on inner_val ...", flush=True)
    tune_fusion_on_inner_val(model_a, model_b, enc_tok, dec_tok, b_tok, data_dir / "inner_val.jsonl", device, onnx_dir)

    print("[ModelB] Step 5: Exporting model_b_reranker.onnx & parity check ...", flush=True)
    export_reranker_onnx(model_b, mdir / "vocab.txt", onnx_dir)
    print("[ModelB] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
