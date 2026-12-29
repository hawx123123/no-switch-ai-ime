# -*- coding: utf-8 -*-
"""Cloud GPU Trainer for FluxIME v11 Character-Level Chinese Causal LM (~58.3M params -> ~65 MB INT8+FP16 ONNX).
Streams pre-tokenized uint16 binary corpora via np.memmap (zero RAM bloat, Flash-Attention-2 BF16, cosine LR)."""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from train.model_v11_charlm import V11CharLM, V11CharLMConfig


class PackedMemmapDataset:
    def __init__(self, bin_path: Path, seq_len: int = 256):
        sz_mb = bin_path.stat().st_size / (1024 * 1024)
        if sz_mb <= 3500:
            self.arr = np.fromfile(str(bin_path), dtype=np.uint16)
        else:
            self.arr = np.memmap(str(bin_path), dtype=np.uint16, mode="r")
        self.seq_len = int(seq_len)
        self.n_tokens = len(self.arr)
        self.max_start = max(1, self.n_tokens - self.seq_len - 2)

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        starts = rng.integers(0, self.max_start, size=batch_size)
        # Vectorized gather of [B, seq_len + 1]
        offs = np.arange(self.seq_len + 1, dtype=np.int64)[None, :]
        idx = starts[:, None] + offs
        chunk = self.arr[idx].astype(np.int64)
        x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
        return x, y


@torch.no_grad()
def evaluate_val(model: V11CharLM, val_ds: PackedMemmapDataset, device: torch.device, amp_dtype: torch.dtype, batches: int = 64, bs: int = 64):
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=0)
    rng = np.random.default_rng(12345)
    tot_loss = 0.0
    for _ in range(batches):
        x, y = val_ds.sample_batch(bs, rng, device)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits = model(x)
            loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        tot_loss += float(loss.item())
    model.train()
    avg = tot_loss / max(1, batches)
    return {"val_loss": round(avg, 5), "val_ppl": round(math.exp(min(20.0, avg)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-bin", required=True)
    ap.add_argument("--val-bin", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--d-model", type=int, default=640)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=10)
    ap.add_argument("--n-kv-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=1792)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=18000)  # 18k * 131k chars = ~2.36 Billion chars!
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    cfg = V11CharLMConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        max_seq_len=args.seq_len,
    )
    model = V11CharLM(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model.to(device)
    raw_model = model
    if args.compile and device.type == "cuda":
        try:
            model = torch.compile(model)
            print("[V11CharLM] torch.compile enabled!", flush=True)
        except Exception as e:
            print(f"[V11CharLM] torch.compile skipped: {e}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[V11CharLM] params={n_params/1e6:.2f}M | device={device} | amp={amp_dtype}", flush=True)

    train_ds = PackedMemmapDataset(Path(args.train_bin), seq_len=args.seq_len)
    val_ds = PackedMemmapDataset(Path(args.val_bin), seq_len=args.seq_len)
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    print(
        f"[V11Data] train={train_ds.n_tokens/1e6:.1f}M chars | val={val_ds.n_tokens/1e6:.1f}M chars | "
        f"toks/step={toks_per_step:,} | total_planned={toks_per_step*args.steps/1e9:.2f}B chars",
        flush=True,
    )

    # Separate decay vs no-decay (RMSNorm / embeddings)
    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name:
            decay_p.append(p)
        else:
            nodecay_p.append(p)

    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )
    crit = nn.CrossEntropyLoss(ignore_index=0)
    rng = np.random.default_rng(args.seed)

    def get_lr(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return args.min_lr + coeff * (args.lr - args.min_lr)

    best_loss = 1e9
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
        for _ in range(args.grad_accum):
            x, y = train_ds.sample_batch(args.batch_size, rng, device)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"), dtype=amp_dtype):
                logits = model(x)
                loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1)) / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        run_loss += step_loss
        run_cnt += 1

        if step % args.log_every == 0 or step == 1:
            el = time.perf_counter() - t0
            chars_seen = step * toks_per_step
            cps = chars_seen / max(0.1, el)
            print(
                f"[Step {step:5d}/{args.steps}] tr_loss={run_loss/max(1,run_cnt):.4f} "
                f"lr={lr:.2e} | seen={chars_seen/1e9:.2f}B | {cps/1e3:.1f}k chars/s ({el/60:.1f}m)",
                flush=True,
            )
            run_loss = 0.0
            run_cnt = 0

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_val(model, val_ds, device, amp_dtype)
            rec = {"step": step, "chars_B": round(step * toks_per_step / 1e9, 3), **ev, "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2)}
            history.append(rec)
            print(f"  >>> [VAL @ step {step}] val_loss={ev['val_loss']:.4f} val_ppl={ev['val_ppl']:.3f}", flush=True)
            if ev["val_loss"] < best_loss:
                best_loss = ev["val_loss"]
                torch.save(
                    {"model_config": cfg.to_dict(), "model_state": raw_model.state_dict(), "val_metrics": rec},
                    save_dir / "best_charlm.pt",
                )
                print(f"  >>> [SAVED BEST] {save_dir / 'best_charlm.pt'} (ppl={ev['val_ppl']:.3f})", flush=True)
            (save_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"[V11_TRAIN_DONE] Finished in {(time.perf_counter()-t0)/60:.1f} min | best_val_loss={best_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
