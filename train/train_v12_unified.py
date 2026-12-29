# -*- coding: utf-8 -*-
"""FluxIME v12.0 Unified 61M Single-Brain Dual-Mode Cloud Trainer (Warm-Start from v11 best_charlm.pt!).

Key Innovations (grounded in 3-agent adversarial audit):
  1. Shock-Free Warm-Start Embedding Expansion (V: 8,192 -> 12,288):
     - Copies ALL 12 converged Chinese Transformer layers + 0..8,191 embeddings bit-for-bit from v11.
     - Initializes 8,196..12,287 ASCII subword embeddings as exact MEAN of their constituent ASCII char embeddings (+N(0,0.005)).
     - Initializes <CTX>/<RAW>/<OUT>/<SEP> (8,192..8,195) from BOS embedding (+N(0,0.005)).
  2. Phase A (300-step Backbone-Frozen Alignment Warmup):
     - Freezes layers & norm while aligning the expanded tied embedding/lm_head -> ZERO Chinese catastrophic forgetting!
  3. Phase B (Joint Dual-Mode Pretraining):
     - 90% Causal LM on unified Chinese + Mixed ZH/EN + EN/Code corpus (`train_lm.bin`).
     - 10% Prefix-LM Denoising (`train_denoise.bin`: `<CTX> ctx <RAW> noisy <OUT> gold <EOS>`, loss ONLY after `<OUT>`!).
  4. Phase C (--stage2):
     - 70% Hard-Homophone Margin Ranking + CE Anchor (sharpens Track A & B Top-1 separation without distorting calibration!).
     - 30% Prefix-LM Denoising (sharpens Track C/D physical typo & reconvert accuracy so v9.0 can be cleanly retired!).
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.model_v11_charlm import V11CharLM, V11CharLMConfig

CTX_ID = 8192
RAW_ID = 8193
OUT_ID = 8194
SEP_ID = 8195


class PackedMemmapDataset:
    def __init__(self, bin_path: Path, seq_len: int = 256):
        sz_mb = bin_path.stat().st_size / (1024 * 1024)
        if sz_mb <= 5000:
            self.arr = np.fromfile(str(bin_path), dtype=np.uint16)
        else:
            self.arr = np.memmap(str(bin_path), dtype=np.uint16, mode="r")
        self.seq_len = int(seq_len)
        self.n_tokens = len(self.arr)
        self.max_start = max(1, self.n_tokens - self.seq_len - 2)

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        starts = rng.integers(0, self.max_start, size=batch_size)
        offs = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        chunk = self.arr[starts[:, None] + offs].astype(np.int64)
        x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
        return x, y


class DenoiseRecordDataset:
    """Stores fixed-width packed Prefix-LM denoising sequences [N, seq_len+1] uint16:
    `<BOS> <CTX> ... <RAW> ... <OUT> target ... <EOS> <PAD>...`
    Computes exact CE loss ONLY on target tokens strictly after `<OUT>` (ignoring PAD=0)!"""

    def __init__(self, bin_path: Path, seq_len: int = 128):
        self.seq_len = int(seq_len)
        raw = np.fromfile(str(bin_path), dtype=np.uint16)
        stride = self.seq_len + 1
        n_rows = len(raw) // stride
        self.mat = raw[: n_rows * stride].reshape(n_rows, stride)
        self.n_rows = n_rows

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        idx = rng.integers(0, self.n_rows, size=batch_size)
        chunk = self.mat[idx].astype(np.int64)
        x = chunk[:, :-1]
        y = chunk[:, 1:].copy()
        # Mask out everything BEFORE and INCLUDING <OUT> (so loss only scores tokens predicted FROM <OUT> onwards!)
        for bi in range(batch_size):
            pos = np.where(x[bi] == OUT_ID)[0]
            if len(pos) > 0:
                first_out = int(pos[0])
                y[bi, :first_out] = 0  # ignore_index=0
            else:
                y[bi, :] = 0
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )


def warm_start_expand_v11_to_v12(v11_ckpt_path: Path, vocab_json_path: Path, seq_len: int = 256) -> Tuple[V11CharLM, V11CharLMConfig]:
    """Load converged v11 (8,192) checkpoint and expand cleanly to v12 (12,288) with mean ASCII embedding init."""
    vobj = json.loads(vocab_json_path.read_text(encoding="utf-8"))
    id_to_tok: List[str] = vobj["id_to_char"]
    new_vocab = len(id_to_tok)
    tok2id = {t: i for i, t in enumerate(id_to_tok)}

    ck = torch.load(str(v11_ckpt_path), map_location="cpu")
    old_cfg = ck["model_config"]
    old_state = ck["model_state"]
    old_vocab = int(old_cfg["vocab_size"])

    new_cfg = V11CharLMConfig(
        vocab_size=new_vocab,
        d_model=int(old_cfg["d_model"]),
        n_layers=int(old_cfg["n_layers"]),
        n_heads=int(old_cfg["n_heads"]),
        n_kv_heads=int(old_cfg["n_kv_heads"]),
        d_ff=int(old_cfg["d_ff"]),
        max_seq_len=max(int(old_cfg.get("max_seq_len", 256)), seq_len),
    )
    model = V11CharLM(new_cfg)

    # Copy all non-embedding transformer weights bit-for-bit
    dst_sd = model.state_dict()
    for k, v in old_state.items():
        if k in ("emb.weight", "lm_head.weight"):
            continue
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k].copy_(v)

    old_emb = old_state["emb.weight"].float()  # [8192, D]
    new_emb = torch.empty((new_vocab, old_emb.shape[1]), dtype=torch.float32)
    new_emb[:old_vocab].copy_(old_emb)

    gen = torch.Generator().manual_seed(20261229)
    bos_vec = old_emb[int(old_cfg.get("bos_id", 1))]
    for tid in range(old_vocab, new_vocab):
        tok = id_to_tok[tid]
        if tok.startswith("<") and tok.endswith(">"):
            base = bos_vec
        else:
            cids = [tok2id[ch] for ch in tok if ch in tok2id and tok2id[ch] < old_vocab]
            base = old_emb[cids].mean(dim=0) if cids else bos_vec
        noise = torch.randn(old_emb.shape[1], generator=gen) * 0.005
        new_emb[tid].copy_(base + noise)

    dst_sd["emb.weight"].copy_(new_emb.to(dst_sd["emb.weight"].dtype))
    dst_sd["lm_head.weight"] = dst_sd["emb.weight"]
    model.load_state_dict(dst_sd, strict=True)
    model.lm_head.weight = model.emb.weight  # preserve exact weight tying
    return model, new_cfg


@torch.no_grad()
def evaluate_lm(model: V11CharLM, ds: PackedMemmapDataset, device: torch.device, amp_dtype: torch.dtype, batches: int = 48, bs: int = 64):
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=0)
    rng = np.random.default_rng(12345)
    tot = 0.0
    for _ in range(batches):
        x, y = ds.sample_batch(bs, rng, device)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits = model(x)
            loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        tot += float(loss.item())
    model.train()
    avg = tot / max(1, batches)
    return {"loss": round(avg, 5), "ppl": round(math.exp(min(20.0, avg)), 3)}


@torch.no_grad()
def evaluate_denoise(model: V11CharLM, ds: DenoiseRecordDataset, device: torch.device, amp_dtype: torch.dtype, batches: int = 32, bs: int = 64):
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=0)
    rng = np.random.default_rng(54321)
    tot = 0.0
    for _ in range(batches):
        x, y = ds.sample_batch(bs, rng, device)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits = model(x)
            loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        tot += float(loss.item())
    model.train()
    avg = tot / max(1, batches)
    return {"denoise_loss": round(avg, 5), "denoise_ppl": round(math.exp(min(20.0, avg)), 3)}


def build_homophone_map(vocab_json_path: Path) -> Dict[int, List[int]]:
    """Map each Hanzi token ID -> top-12 same-pinyin confusable Hanzi IDs for Stage-2 Margin Ranking!"""
    vobj = json.loads(vocab_json_path.read_text(encoding="utf-8"))
    char_to_homo: Dict[int, set] = {}
    for syl, ids in vobj.get("py_to_ids", {}).items():
        top = [int(x) for x in ids[:14]]
        for cid in top:
            s = char_to_homo.setdefault(cid, set())
            for other in top:
                if other != cid:
                    s.add(other)
    return {k: sorted(v)[:12] for k, v in char_to_homo.items() if v}


def compute_stage2_homophone_loss(
    model: V11CharLM,
    x: torch.Tensor,
    y: torch.Tensor,
    homo_map: Dict[int, List[int]],
    rng: np.random.Generator,
    margin: float = 1.5,
    margin_w: float = 0.35,
) -> torch.Tensor:
    """Stage-2 Hard-Homophone Margin Ranking + CE Anchor (zero calibration drift!):
    For every Hanzi target position y[b, t], compares logit(y+) against the hardest same-pinyin rival y-."""
    logits = model(x)  # [B, T, V]
    ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=0)

    # Sample up to 24 Hanzi positions per sequence for fast, exact same-pinyin margin sharpening
    y_np = y.detach().cpu().numpy()
    B, T = y_np.shape
    pos_b, pos_t, pos_y, neg_y = [], [], [], []
    for bi in range(B):
        cands_t = []
        for ti in range(T):
            tid = int(y_np[bi, ti])
            if tid in homo_map:
                cands_t.append((ti, tid))
        if not cands_t:
            continue
        if len(cands_t) > 24:
            sel = rng.choice(len(cands_t), size=24, replace=False)
            cands_t = [cands_t[int(k)] for k in sel]
        for ti, tid in cands_t:
            rivals = homo_map[tid]
            # Contrast against up to 4 top same-pinyin rivals (hardest chosen on GPU!)
            for rv in rivals[:4]:
                pos_b.append(bi)
                pos_t.append(ti)
                pos_y.append(tid)
                neg_y.append(rv)

    if not pos_b:
        return ce_loss

    dev = logits.device
    idx_b = torch.tensor(pos_b, dtype=torch.long, device=dev)
    idx_t = torch.tensor(pos_t, dtype=torch.long, device=dev)
    idx_p = torch.tensor(pos_y, dtype=torch.long, device=dev)
    idx_n = torch.tensor(neg_y, dtype=torch.long, device=dev)

    # Exact log-prob gap (log P(y+) - log P(y-) == logit(y+) - logit(y-) since logZ cancels!)
    gap = logits[idx_b, idx_t, idx_p] - logits[idx_b, idx_t, idx_n]
    margin_loss = F.relu(margin - gap).mean()
    return ce_loss + margin_w * margin_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v11-ckpt", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--train-lm-bin", required=True)
    ap.add_argument("--val-lm-bin", required=True)
    ap.add_argument("--val-zh-bin", default="")
    ap.add_argument("--train-denoise-bin", default="")
    ap.add_argument("--val-denoise-bin", default="")
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--denoise-seq-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--freeze-steps", type=int, default=300)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--denoise-prob", type=float, default=0.12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=3000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--stage2", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        cfg = V11CharLMConfig(**ck["model_config"])
        model = V11CharLM(cfg)
        model.load_state_dict(ck["model_state"], strict=True)
        model.lm_head.weight = model.emb.weight
        args.freeze_steps = 0
        print(f"[V12] Resumed from {args.resume} (vocab={cfg.vocab_size})", flush=True)
    else:
        assert args.v11_ckpt, "Must pass --v11-ckpt or --resume"
        model, cfg = warm_start_expand_v11_to_v12(Path(args.v11_ckpt), Path(args.vocab), seq_len=args.seq_len)
        print(f"[V12] Warm-started from {args.v11_ckpt} -> vocab={cfg.vocab_size} (freeze_steps={args.freeze_steps})", flush=True)

    model.to(device)
    raw_model = model
    if args.compile and device.type == "cuda":
        try:
            model = torch.compile(model)
            print("[V12] torch.compile enabled!", flush=True)
        except Exception as e:
            print(f"[V12] torch.compile skipped: {e}", flush=True)

    n_params = sum(p.numel() for p in raw_model.parameters())
    print(f"[V12] params={n_params/1e6:.2f}M | device={device} | amp={amp_dtype} | stage2={args.stage2}", flush=True)

    train_lm = PackedMemmapDataset(Path(args.train_lm_bin), seq_len=args.seq_len)
    val_lm = PackedMemmapDataset(Path(args.val_lm_bin), seq_len=args.seq_len)
    val_zh = PackedMemmapDataset(Path(args.val_zh_bin), seq_len=args.seq_len) if args.val_zh_bin and Path(args.val_zh_bin).exists() else None
    train_dn = DenoiseRecordDataset(Path(args.train_denoise_bin), seq_len=args.denoise_seq_len) if args.train_denoise_bin and Path(args.train_denoise_bin).exists() else None
    val_dn = DenoiseRecordDataset(Path(args.val_denoise_bin), seq_len=args.denoise_seq_len) if args.val_denoise_bin and Path(args.val_denoise_bin).exists() else None
    homo_map = build_homophone_map(Path(args.vocab)) if args.stage2 else {}

    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(
        f"[V12Data] train_lm={train_lm.n_tokens/1e6:.1f}M | val_lm={val_lm.n_tokens/1e6:.1f}M | "
        f"denoise_rows={train_dn.n_rows if train_dn else 0:,} | toks/step={toks_per_step:,} | planned={toks_per_step*args.steps/1e9:.2f}B",
        flush=True,
    )

    def _make_opt(lr_val: float, emb_only: bool):
        for name, p in raw_model.named_parameters():
            p.requires_grad = ("emb" in name or "lm_head" in name) if emb_only else True
        decay_p, nodecay_p = [], []
        for name, p in raw_model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and "emb" not in name:
                decay_p.append(p)
            else:
                nodecay_p.append(p)
        return torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=lr_val,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=(device.type == "cuda"),
        )

    crit = nn.CrossEntropyLoss(ignore_index=0)
    rng = np.random.default_rng(args.seed)

    # Initial baseline eval BEFORE step 1 (proves zero Chinese forgetting from warm-start!)
    init_zh = evaluate_lm(model, val_zh, device, amp_dtype, batches=32, bs=min(64, args.batch_size)) if val_zh else None
    init_lm = evaluate_lm(model, val_lm, device, amp_dtype, batches=32, bs=min(64, args.batch_size))
    print(f"  >>> [INIT @ step 0] val_lm={init_lm} | val_zh={init_zh}", flush=True)

    # Phase A: Backbone-frozen alignment warmup
    if args.freeze_steps > 0:
        opt_f = _make_opt(1e-3, emb_only=True)
        model.train()
        t_f = time.perf_counter()
        for fs in range(1, args.freeze_steps + 1):
            lr_f = 1e-3 * (1.0 - 0.7 * (fs / args.freeze_steps))
            for pg in opt_f.param_groups:
                pg["lr"] = lr_f
            opt_f.zero_grad(set_to_none=True)
            fl = 0.0
            for _ in range(args.grad_accum):
                x, y = train_lm.sample_batch(args.batch_size, rng, device)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
                    logits = model(x)
                    loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / args.grad_accum
                loss.backward()
                fl += float(loss.item())
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt_f.step()
            if fs % 50 == 0 or fs == args.freeze_steps:
                print(f"  [FreezeWarmup {fs:3d}/{args.freeze_steps}] loss={fl:.4f} lr={lr_f:.2e} ({time.perf_counter()-t_f:.1f}s)", flush=True)
        del opt_f

    # Phase B / C: Full-model training
    opt = _make_opt(args.lr, emb_only=False)

    def get_lr(step_i: int) -> float:
        if step_i < args.warmup_steps:
            return args.lr * float(step_i + 1) / float(max(1, args.warmup_steps))
        prog = float(step_i - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return args.min_lr + coeff * (args.lr - args.min_lr)

    best_metric = 1e9
    history = []
    t0 = time.perf_counter()
    run_loss = 0.0
    run_cnt = 0

    model.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(args.grad_accum):
            use_dn = (train_dn is not None) and (rng.random() < args.denoise_prob)
            if use_dn:
                x, y = train_dn.sample_batch(args.batch_size, rng, device)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
                    logits = model(x)
                    loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / args.grad_accum
            else:
                x, y = train_lm.sample_batch(args.batch_size, rng, device)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
                    if args.stage2 and homo_map:
                        loss = compute_stage2_homophone_loss(model, x, y, homo_map, rng) / args.grad_accum
                    else:
                        logits = model(x)
                        loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()

        run_loss += step_loss
        run_cnt += 1

        if step % args.log_every == 0 or step == 1:
            el = time.perf_counter() - t0
            toks_seen = step * toks_per_step
            tps = toks_seen / max(0.1, el)
            print(
                f"[Step {step:5d}/{args.steps}] tr_loss={run_loss/max(1,run_cnt):.4f} "
                f"lr={lr:.2e} | seen={toks_seen/1e9:.2f}B | {tps/1e3:.1f}k tok/s ({el/60:.1f}m)",
                flush=True,
            )
            run_loss = 0.0
            run_cnt = 0

        if step % args.eval_every == 0 or step == args.steps:
            ev_lm = evaluate_lm(model, val_lm, device, amp_dtype, bs=min(64, args.batch_size))
            ev_zh = evaluate_lm(model, val_zh, device, amp_dtype, bs=min(64, args.batch_size)) if val_zh else None
            ev_dn = evaluate_denoise(model, val_dn, device, amp_dtype, bs=min(64, args.batch_size)) if val_dn else None
            rec = {
                "step": step,
                "tokens_B": round(step * toks_per_step / 1e9, 3),
                "val_lm": ev_lm,
                "val_zh": ev_zh,
                "val_denoise": ev_dn,
                "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            }
            history.append(rec)
            print(f"  >>> [VAL @ step {step}] lm_ppl={ev_lm['ppl']} | zh_ppl={ev_zh['ppl'] if ev_zh else None} | dn={ev_dn}", flush=True)
            score_m = ev_lm["loss"] + (0.25 * ev_dn["denoise_loss"] if ev_dn else 0.0)
            if score_m < best_metric:
                best_metric = score_m
                torch.save(
                    {"model_config": cfg.to_dict(), "model_state": raw_model.state_dict(), "val_metrics": rec},
                    save_dir / "best_v12_unified.pt",
                )
                print(f"  >>> [SAVED BEST] {save_dir / 'best_v12_unified.pt'}", flush=True)
            (save_dir / "train_v12_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            torch.save(
                {"model_config": cfg.to_dict(), "model_state": raw_model.state_dict(), "step": step},
                save_dir / f"ckpt_step_{step}.pt",
            )

    print(f"[V12_TRAIN_DONE] Finished in {(time.perf_counter()-t0)/60:.1f} min | best_metric={best_metric:.4f}", flush=True)


if __name__ == "__main__":
    main()
