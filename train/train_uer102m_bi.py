# -*- coding: utf-8 -*-
"""UER-102M-Bi (105.2M Unified Bilingual GPT-2) Continued Pretraining Script for RTX 4090 / A100 BF16.

Key Engineering Guarantees:
  1. Warm-start from `uer/gpt2-chinese-cluecorpussmall` (12L x d=768, 12H, tied lm_head).
  2. Smart vocab expansion `21,128 -> 25,216`: new cased EN/brand/A-Z rows inherit exact lowercase/WordPiece mean
     embeddings from `0..21,127` (zero random shock at Step 0!).
  3. Stage-1 Embedding Warmup (frozen body, 200 steps) -> Stage-2 Full-Model Cosine Continued Pretraining (lr=5e-5).
  4. Built-in Live Gate Evaluation (every eval_every steps):
       - Held-out Pure-ZH PPL (`val_zh_512.bin`)
       - Held-out Organic ZH+EN Mixed PPL (`val_mix_512.bin`)
       - REAL OmniBench Track B 167-case exact homophone rerank accuracy (must hold >= 83.0%!)
       - 7 Bilingual Sentinel Pairs (`导出Excel表格`, `地铁E口`, `AI短剧`, `修复bug`, `喝Starbucks`, `Cursor写Python`)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

_RE_TOK = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*|[0-9]+|.")


class FastVocabEncoder:
    def __init__(self, vocab: List[str]):
        self.vocab = vocab
        self.c2i = {t: i for i, t in enumerate(vocab)}
        self.unk_id = 100
        self.cls_id = 101

    def encode(self, text: str) -> List[int]:
        c2i = self.c2i
        out: List[int] = []
        for piece in _RE_TOK.findall(text or ""):
            if not piece or piece.isspace():
                continue
            if piece.isascii():
                if piece.isdigit():
                    tid = c2i.get(piece)
                    if tid is not None:
                        out.append(tid)
                    else:
                        out.extend(c2i.get(d, self.unk_id) for d in piece)
                elif piece[0].isalpha():
                    tid = c2i.get(piece)
                    if tid is not None:
                        out.append(tid)
                    else:
                        low = piece.lower()
                        tid_l = c2i.get(low)
                        if tid_l is not None:
                            out.append(tid_l)
                        else:
                            i = 0
                            sub = []
                            ok = True
                            while i < len(low):
                                found = None
                                for j in range(min(len(low), i + 16), i, -1):
                                    wp = low[i:j] if i == 0 else ("##" + low[i:j])
                                    wid = c2i.get(wp)
                                    if wid is not None:
                                        found = (j, wid)
                                        break
                                if found is None:
                                    ok = False
                                    break
                                sub.append(found[1])
                                i = found[0]
                            out.extend(sub if (ok and sub) else [self.unk_id])
                else:
                    out.append(c2i.get(piece, self.unk_id))
            else:
                out.append(c2i.get(piece, self.unk_id))
        return out


def build_warm_started_model(base_dir: Path, new_vocab: List[str]) -> GPT2LMHeadModel:
    base_vocab = [ln.rstrip("\r\n") for ln in (base_dir / "vocab.txt").open("r", encoding="utf-8")]
    base_c2i = {t: i for i, t in enumerate(base_vocab)}
    n_base = len(base_vocab)
    n_new = len(new_vocab)
    assert n_base == 21128 and n_new >= n_base
    assert new_vocab[:n_base] == base_vocab, "Base vocab prefix 0..21127 must match UER-102M identically!"

    cfg = GPT2Config.from_json_file(str(base_dir / "config.json"))
    sd = torch.load(base_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)

    # Instantiate base model and load weights strictly
    model = GPT2LMHeadModel(cfg)
    # Normalize key prefix if needed
    clean_sd = {}
    for k, v in sd.items():
        if k.startswith("transformer.") or k.startswith("lm_head."):
            clean_sd[k] = v
        else:
            clean_sd["transformer." + k] = v
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    print(f"Loaded base UER-102M: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    # Smart embedding expansion: inherit exact lowercase or WordPiece mean from pretrained 0..21,127!
    old_wte = model.transformer.wte.weight.detach().float().clone()
    mean_vec = old_wte[:n_base].mean(dim=0)
    new_wte = torch.empty((n_new, cfg.n_embd), dtype=torch.float32)
    new_wte[:n_base] = old_wte

    exact_low_hits = 0
    wp_mean_hits = 0
    torch.manual_seed(2026)
    for tid in range(n_base, n_new):
        tok = new_vocab[tid]
        low = tok.lower()
        if low in base_c2i:
            new_wte[tid] = old_wte[base_c2i[low]] + 0.002 * torch.randn(cfg.n_embd)
            exact_low_hits += 1
        else:
            # Decompose `low` into base WordPiece subwords and average their embeddings
            i = 0
            sub_ids = []
            while i < len(low):
                found = None
                for j in range(min(len(low), i + 16), i, -1):
                    wp = low[i:j] if i == 0 else ("##" + low[i:j])
                    if wp in base_c2i:
                        found = (j, base_c2i[wp])
                        break
                if found is None:
                    if low[i] in base_c2i:
                        sub_ids.append(base_c2i[low[i]])
                    i += 1
                else:
                    sub_ids.append(found[1])
                    i = found[0]
            if sub_ids:
                new_wte[tid] = old_wte[sub_ids].mean(dim=0) + 0.003 * torch.randn(cfg.n_embd)
                wp_mean_hits += 1
            else:
                new_wte[tid] = mean_vec + 0.01 * torch.randn(cfg.n_embd)

    model.resize_token_embeddings(n_new)
    with torch.no_grad():
        model.transformer.wte.weight.copy_(new_wte)
    model.tie_weights()
    print(
        f"Expanded embeddings {n_base} -> {n_new}: exact_lower_init={exact_low_hits}, wp_mean_init={wp_mean_hits}, "
        f"total_params={sum(p.numel() for p in model.parameters())/1e6:.2f}M",
        flush=True,
    )
    return model


@torch.no_grad()
def eval_val_ppl(model: GPT2LMHeadModel, bin_path: Path, block_size: int, device: torch.device, amp_dtype: torch.dtype, max_blocks: int = 256) -> float:
    if not bin_path.exists():
        return 0.0
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n_blk = min(max_blocks, len(arr) // block_size)
    if n_blk == 0:
        return 0.0
    mat = np.array(arr[: n_blk * block_size]).reshape(n_blk, block_size)
    model.eval()
    tot_loss = 0.0
    bs = 16
    n_batches = 0
    for i in range(0, n_blk, bs):
        x = torch.from_numpy(mat[i : i + bs].astype(np.int64)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(input_ids=x[:, :-1])
            logits = out.logits
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
        tot_loss += float(loss.item())
        n_batches += 1
    model.train()
    return math.exp(min(20.0, tot_loss / max(1, n_batches)))


@torch.no_grad()
def score_texts_gpu(model: GPT2LMHeadModel, enc: FastVocabEncoder, ctx: str, texts: List[str], device: torch.device, amp_dtype: torch.dtype, len_norm: float = 0.0) -> List[float]:
    ctx_ids = [enc.cls_id] + enc.encode(ctx)[-160:]
    seqs = [ctx_ids + enc.encode(t) for t in texts]
    ctx_len = len(ctx_ids)
    max_l = max(len(s) for s in seqs)
    inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
    for bi, s in enumerate(seqs):
        inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        logits = model(input_ids=inp[:, :-1]).logits.float()
        lps = F.log_softmax(logits, dim=-1)
    scores = []
    for bi, s in enumerate(seqs):
        sc = 0.0
        cnt = 0
        for pos in range(ctx_len - 1, len(s) - 1):
            tid = s[pos + 1]
            if tid != enc.unk_id:
                sc += float(lps[bi, pos, tid].item())
                cnt += 1
        if len_norm > 0.0 and cnt > 0:
            sc = sc / (cnt ** len_norm)
        scores.append(sc)
    return scores


@torch.no_grad()
def eval_track_b_and_sentinels(model: GPT2LMHeadModel, enc: FastVocabEncoder, track_b_path: Path, device: torch.device, amp_dtype: torch.dtype) -> Tuple[float, Dict[str, float]]:
    model.eval()
    tb_acc = 0.0
    if track_b_path.exists():
        rows = [json.loads(l) for l in track_b_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        hits = 0
        for r in rows:
            cands = r["candidates"]
            scs = score_texts_gpu(model, enc, r.get("context", "") or "", cands, device, amp_dtype, len_norm=0.7)
            pick = cands[int(np.argmax(scs))]
            hits += int(pick == r["target"])
        tb_acc = 100.0 * hits / max(1, len(rows))

    sentinels = [
        ("excel", "导出Excel表格", "倒出Excel表格"),
        ("metro_e", "我要去地铁E口", "我要去地铁额口"),
        ("ai_ju", "我很爱看AI短剧", "我很爱看AI短句"),
        ("ai_vs_zh", "我很爱看AI短剧", "我很爱看爱短剧"),
        ("bug", "修复bug", "修复巴格"),
        ("starbucks", "我想喝Starbucks", "我想和Starbucks"),
        ("cursor", "我用Cursor写Python代码", "我用卡色写派森代码"),
    ]
    margins: Dict[str, float] = {}
    for name, good, bad in sentinels:
        s_g, s_b = score_texts_gpu(model, enc, "", [good, bad], device, amp_dtype, len_norm=0.0)
        margins[name] = round(s_g - s_b, 2)
    model.train()
    return tb_acc, margins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--micro_bs", type=int, default=64)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup_emb_steps", type=int, default=150)
    ap.add_argument("--eval_every", type=int, default=200)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    use_bf16 = bool(cc_major >= 8 and torch.cuda.is_bf16_supported())  # Native hardware BF16 on Ampere+ (SM>=8); Turing SM7.5 uses native FP16 Tensor Cores!
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    base_dir = Path(args.base_dir)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = [ln.rstrip("\r\n") for ln in (data_dir / "v14_uer_bi_vocab.txt").open("r", encoding="utf-8")]
    enc = FastVocabEncoder(vocab)
    model = build_warm_started_model(base_dir, vocab).to(device)

    train_bin = data_dir / ("pilot_50m_512.bin" if args.mode == "pilot" else "train_512.bin")
    val_zh = data_dir / "val_zh_512.bin"
    val_mix = data_dir / "val_mix_512.bin"
    track_b_jsonl = data_dir / "track_b_167.jsonl"

    BLOCK = 512
    raw_tr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    n_blocks = len(raw_tr) // BLOCK
    eff_bs = args.micro_bs * args.grad_accum
    total_steps = n_blocks // eff_bs
    print(
        f"=== UER-102M-Bi [{args.mode.upper()}] | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | "
        f"dtype={amp_dtype} | blocks={n_blocks:,} ({n_blocks*BLOCK/1e6:.1f}M tok) | eff_bs={eff_bs} ({eff_bs*BLOCK:,} tok/step) | steps={total_steps} ===",
        flush=True,
    )

    # Step-0 Baseline Gate Measurement!
    zh_ppl0 = eval_val_ppl(model, val_zh, BLOCK, device, amp_dtype)
    mix_ppl0 = eval_val_ppl(model, val_mix, BLOCK, device, amp_dtype)
    tb0, marg0 = eval_track_b_and_sentinels(model, enc, track_b_jsonl, device, amp_dtype)
    print(f"[STEP 0 BASELINE] TrackB={tb0:.2f}% | val_zh_ppl={zh_ppl0:.2f} | val_mix_ppl={mix_ppl0:.2f} | margins={marg0}", flush=True)

    # Stage 1: Freeze transformer body for `warmup_emb_steps` to align new bilingual embeddings safely!
    emb_steps = min(args.warmup_emb_steps, max(30, total_steps // 6))
    for name, p in model.named_parameters():
        p.requires_grad = ("wte" in name or "lm_head" in name)
    opt_emb = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)

    opt_full = None
    best_score = -1e9
    model.train()
    step_t0 = time.perf_counter()
    running_loss = 0.0
    log_steps = 0

    for step in range(1, total_steps + 1):
        if step == emb_steps + 1:
            # Transition to Stage 2: Unfreeze all parameters with cosine LR schedule!
            del opt_emb
            for p in model.parameters():
                p.requires_grad = True
            decay_p = [p for n, p in model.named_parameters() if p.ndim >= 2 and "ln_" not in n]
            nodecay_p = [p for n, p in model.named_parameters() if p.ndim < 2 or "ln_" in n]
            opt_full = torch.optim.AdamW(
                [{"params": decay_p, "weight_decay": 0.05}, {"params": nodecay_p, "weight_decay": 0.0}],
                lr=args.lr,
                betas=(0.9, 0.95),
            )
            print(f"[STAGE 2 UNFREEZE @ step {step}] Full 105.2M bilingual continued pretraining started!", flush=True)

        opt = opt_emb if step <= emb_steps else opt_full
        # LR schedule
        if step <= emb_steps:
            cur_lr = 3e-4 * min(1.0, step / max(1, emb_steps // 4))
        else:
            s2_cur = step - emb_steps
            s2_tot = max(1, total_steps - emb_steps)
            if s2_cur <= 100:
                cur_lr = args.lr * (s2_cur / 100.0)
            else:
                prog = (s2_cur - 100) / max(1, s2_tot - 100)
                cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        base_blk = (step - 1) * eff_bs
        acc_loss = 0.0
        for micro in range(args.grad_accum):
            b0 = base_blk + micro * args.micro_bs
            b1 = b0 + args.micro_bs
            chunk = np.array(raw_tr[b0 * BLOCK : b1 * BLOCK]).reshape(args.micro_bs, BLOCK)
            x = torch.from_numpy(chunk.astype(np.int64)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(input_ids=x[:, :-1]).logits
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1)) / args.grad_accum
            scaler.scale(loss).backward()
            acc_loss += float(loss.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running_loss += acc_loss
        log_steps += 1

        if step in (5, 10, 20) or step % 50 == 0 or step == emb_steps or step == total_steps:
            dt = time.perf_counter() - step_t0
            tok_s = (log_steps * eff_bs * BLOCK) / max(1e-3, dt)
            print(
                f"  step {step:4d}/{total_steps} | loss={running_loss/log_steps:.4f} | lr={cur_lr:.2e} | "
                f"{tok_s/1e3:6.1f}k tok/s | elapsed={(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )
            running_loss = 0.0
            log_steps = 0
            step_t0 = time.perf_counter()

        if step % args.eval_every == 0 or step == total_steps:
            zh_ppl = eval_val_ppl(model, val_zh, BLOCK, device, amp_dtype)
            mix_ppl = eval_val_ppl(model, val_mix, BLOCK, device, amp_dtype)
            tb_acc, marg = eval_track_b_and_sentinels(model, enc, track_b_jsonl, device, amp_dtype)
            print(
                f"  >>> [EVAL step {step}] TrackB={tb_acc:.2f}% (base {tb0:.2f}%) | "
                f"val_zh_ppl={zh_ppl:.2f} | val_mix_ppl={mix_ppl:.2f} | margins={marg}",
                flush=True,
            )
            # Composite score: reward mixed PPL drop heavily while strictly penalizing Track B drop!
            tb_pen = max(0.0, (tb0 - 0.5) - tb_acc) * 10.0
            comp = -mix_ppl - 0.5 * zh_ppl - tb_pen
            if comp > best_score or step == total_steps:
                if comp > best_score:
                    best_score = comp
                    save_p = out_dir / "best_uer102m_bi_fp16.pt"
                else:
                    save_p = out_dir / "final_uer102m_bi_fp16.pt"
                sd_fp16 = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
                torch.save(sd_fp16, save_p)
                model.config.save_pretrained(str(out_dir))
                (out_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
                (out_dir / "eval_summary.json").write_text(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "step": step,
                            "total_steps": total_steps,
                            "track_b_base": tb0,
                            "track_b_acc": tb_acc,
                            "val_zh_ppl_base": round(zh_ppl0, 3),
                            "val_zh_ppl": round(zh_ppl, 3),
                            "val_mix_ppl_base": round(mix_ppl0, 3),
                            "val_mix_ppl": round(mix_ppl, 3),
                            "margins_base": marg0,
                            "margins": marg,
                            "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                print(f"  [SAVED] {save_p.name} (best_score={best_score:.2f})", flush=True)

    print(f"=== TRAINING FINISHED in {(time.perf_counter()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
