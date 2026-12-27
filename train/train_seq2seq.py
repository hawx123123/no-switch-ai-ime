# -*- coding: utf-8 -*-
"""Cloud GPU Training Script for Model A (Cased 6+4L x 256d Seq2Seq IME).
Features:
- Memory-efficient pre-tokenized binary/mmap-style packing or streamed sharded dataset
- BF16/FP16 automatic mixed precision, cosine LR with warmup, label smoothing=0.05
- Evaluates inner_val loss & greedy Soft-EM periodically, saves best_model.pt
- Zero test-set leakage: NEVER touches benchmark_150 or benchmark_500 during training/selection!

Usage:
  Smoke run (~20-30 min on RTX 3090, ~¥2-3):
    python -m train.train_seq2seq --data-dir data_600k --save-dir ckpt_smoke --epochs 2 --batch-size 192
  Full run (~1.5-2h on RTX 3090, ~¥10-15):
    python -m train.train_seq2seq --data-dir data_2m --save-dir ckpt_full --epochs 3 --batch-size 256
"""
from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

from common.norm_eval import is_soft_match
from common.tokenizers import BOS_ID, CTX_ID, EOS_ID, PAD_ID, SEP_ID, DecoderTokenizer, EncoderTokenizer
from train.model_seq2seq import Seq2SeqConfig, Seq2SeqIME


class PreEncodedDataset(Dataset):
    """Stores pre-encoded variable-length int32 arrays in flat numpy buffers.
    Supports optional Rime lattice `draft` field with dynamic per-epoch `draft_dropout`!"""

    def __init__(
        self,
        jsonl_path: Path,
        enc_tok: EncoderTokenizer,
        dec_tok: DecoderTokenizer,
        max_samples: int = 0,
        max_src_len: int = 256,
        draft_dropout: float = 0.0,
    ):
        from array import array
        src_flat = array("I")
        dr_flat = array("I")
        tgt_flat = array("I")
        src_off = array("Q", [0])
        dr_off = array("Q", [0])
        tgt_off = array("Q", [0])
        lengths = array("H")

        max_in = 200 if max_src_len >= 384 else 168
        max_dr = 120 if max_src_len >= 384 else 0
        src_limit = max_src_len - 4
        has_draft_cnt = 0

        t0 = time.perf_counter()
        with jsonl_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if max_samples > 0 and idx >= max_samples:
                    break
                obj = json.loads(line)
                # Base prefix WITHOUT trailing EOS: [CTX] ctx [SEP] inp
                base_ids = enc_tok.encode_pair(obj.get("context", ""), obj["input"], max_ctx=40, max_in=max_in)[:-1]
                draft_str = (obj.get("draft") or "") if max_dr > 0 else ""
                d_ids = enc_tok._encode_str(draft_str[:max_dr]) if draft_str else []
                # Total src len if draft included: base + [SEP] + d_ids + [EOS]
                tot_s = len(base_ids) + (1 + len(d_ids) if d_ids else 0) + 1
                if tot_s > src_limit and d_ids:
                    keep_d = max(0, src_limit - len(base_ids) - 2)
                    d_ids = d_ids[:keep_d]
                    tot_s = len(base_ids) + (1 + len(d_ids) if d_ids else 0) + 1
                t_ids = dec_tok.encode(obj["target"], add_bos=True, add_eos=True)
                if tot_s > src_limit or len(t_ids) > 188 or len(t_ids) < 3:
                    continue
                if d_ids:
                    has_draft_cnt += 1
                src_flat.extend(base_ids)
                dr_flat.extend(d_ids)
                tgt_flat.extend(t_ids)
                src_off.append(len(src_flat))
                dr_off.append(len(dr_flat))
                tgt_off.append(len(tgt_flat))
                lengths.append(tot_s + len(t_ids))
        self.src_flat = np.frombuffer(src_flat, dtype=np.uint32).astype(np.int32, copy=False)
        self.dr_flat = np.frombuffer(dr_flat, dtype=np.uint32).astype(np.int32, copy=False)
        self.tgt_flat = np.frombuffer(tgt_flat, dtype=np.uint32).astype(np.int32, copy=False)
        self.src_off = np.frombuffer(src_off, dtype=np.uint64)
        self.dr_off = np.frombuffer(dr_off, dtype=np.uint64)
        self.tgt_off = np.frombuffer(tgt_off, dtype=np.uint64)
        self.lengths = np.frombuffer(lengths, dtype=np.uint16)
        self.draft_dropout = float(draft_dropout)
        self.n = len(self.lengths)
        print(
            f"[Data] Loaded {self.n:,} pairs (with_draft={has_draft_cnt:,}, dr_drop={self.draft_dropout:.2f}, max_src={max_src_len}) "
            f"from {jsonl_path.name} in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        s = self.src_flat[self.src_off[idx] : self.src_off[idx + 1]].tolist()
        d0, d1 = int(self.dr_off[idx]), int(self.dr_off[idx + 1])
        if d1 > d0 and (self.draft_dropout <= 0.0 or float(np.random.random()) >= self.draft_dropout):
            s.append(SEP_ID)
            s.extend(self.dr_flat[d0:d1].tolist())
        s.append(EOS_ID)
        t = self.tgt_flat[self.tgt_off[idx] : self.tgt_off[idx + 1]].tolist()
        return s, t


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Groups similar-length sequences with a hard token budget (`max_tokens`) so short batches run full `batch_size`
    while long-sequence batches automatically shrink to guarantee ZERO OOM!"""

    def __init__(self, lengths: np.ndarray, batch_size: int, max_tokens: int = 26000, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.seed = seed
        self.epoch = 0
        self._batches = self._build_batches(0)

    def _build_batches(self, ep: int) -> List[List[int]]:
        rng = np.random.default_rng(self.seed + ep)
        n = len(self.lengths)
        noisy = self.lengths.astype(np.float32) + rng.uniform(-8.0, 8.0, size=n)
        order = np.argsort(noisy, kind="mergesort")
        batches: List[List[int]] = []
        cur: List[int] = []
        cur_max_l = 0
        for idx in order.tolist():
            l = int(self.lengths[idx])
            new_max = l if l > cur_max_l else cur_max_l
            if cur and (len(cur) >= self.batch_size or (len(cur) + 1) * new_max > self.max_tokens):
                batches.append(cur)
                cur = [idx]
                cur_max_l = l
            else:
                cur.append(idx)
                cur_max_l = new_max
        if cur:
            batches.append(cur)
        rng.shuffle(batches)
        return batches

    def __iter__(self):
        batches = self._build_batches(self.epoch)
        self.epoch += 1
        for b in batches:
            yield b

    def __len__(self) -> int:
        return len(self._batches)


def collate_fn(batch: List[Tuple[List[int], List[int]]]):
    max_s = max(len(x[0]) for x in batch)
    max_t = max(len(x[1]) for x in batch)
    B = len(batch)
    src_ids = torch.full((B, max_s), PAD_ID, dtype=torch.long)
    src_mask = torch.zeros((B, max_s), dtype=torch.float32)
    tgt_ids = torch.full((B, max_t), PAD_ID, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        src_mask[i, : len(s)] = 1.0
        tgt_ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return src_ids, src_mask, tgt_ids[:, :-1], tgt_ids[:, 1:]


@torch.no_grad()
def evaluate_val(
    model: Seq2SeqIME,
    val_loader: DataLoader,
    val_ds: PreEncodedDataset,
    dec_tok: DecoderTokenizer,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    greedy_samples: int = 300,
) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    total_loss = 0.0
    total_tokens = 0

    for src_ids, src_mask, tgt_in, tgt_out in val_loader:
        src_ids = src_ids.to(device, non_blocking=True)
        src_mask = src_mask.to(device, non_blocking=True)
        tgt_in = tgt_in.to(device, non_blocking=True)
        tgt_out = tgt_out.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            logits = model(src_ids, src_mask, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        ntok = int((tgt_out != PAD_ID).sum().item())
        total_loss += float(loss.item()) * ntok
        total_tokens += ntok

    avg_loss = total_loss / max(1, total_tokens)

    # Fast batched greedy Soft-EM on subset of inner_val
    n_eval = min(greedy_samples, len(val_ds))
    soft_ok = 0
    bs = 64
    for start in range(0, n_eval, bs):
        sub = [val_ds[i] for i in range(start, min(n_eval, start + bs))]
        src_ids, src_mask, _, _ = collate_fn(sub)
        src_ids = src_ids.to(device)
        src_mask = src_mask.to(device)
        B = src_ids.size(0)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            mem = model.encode(src_ids, src_mask)
            ys = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            src_bias = (1.0 - src_mask.to(mem.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)
            max_steps = min(96, src_ids.size(1) + 20)
            for _ in range(max_steps):
                T = ys.size(1)
                pos = torch.arange(T, device=device).unsqueeze(0)
                x = model.dec_emb(ys) * math.sqrt(model.cfg.d_model) + model.dec_pos(pos)
                causal = torch.triu(torch.ones((T, T), device=device, dtype=x.dtype), diagonal=1)
                causal_bias = causal.unsqueeze(0).unsqueeze(0) * (-1e4)
                for layer in model.dec_layers:
                    x = layer(x, mem, causal_bias, src_bias)
                x = model.dec_norm(x[:, -1:, :])
                next_tok = model.lm_head(x).squeeze(1).argmax(dim=-1)
                next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
                ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
                finished = finished | (next_tok == EOS_ID)
                if finished.all():
                    break
        for i in range(B):
            pred = dec_tok.decode(ys[i].tolist())
            gold = dec_tok.decode(sub[i][1])
            if is_soft_match(pred, gold):
                soft_ok += 1

    model.train()
    return avg_loss, soft_ok / max(1, n_eval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--save-dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--max-tokens", type=int, default=26000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--enc-layers", type=int, default=6)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--max-src-len", type=int, default=256)
    ap.add_argument("--draft-dropout", type=float, default=0.0, help="Prob to drop Rime draft per-sample during training")
    ap.add_argument("--max-train", type=int, default=0, help="0 = use all rows in train.jsonl")
    ap.add_argument("--max-val", type=int, default=10000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tok_dir = data_dir / "tokenizer"

    enc_tok = EncoderTokenizer.load(tok_dir / "encoder_vocab.json")
    dec_tok = DecoderTokenizer.load(tok_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Train] Device={device}, AMP={use_amp} ({amp_dtype}), enc_vocab={enc_tok.vocab_size}, dec_vocab={dec_tok.vocab_size}")

    train_ds = PreEncodedDataset(
        data_dir / "train.jsonl", enc_tok, dec_tok,
        max_samples=args.max_train, max_src_len=args.max_src_len, draft_dropout=args.draft_dropout,
    )
    val_ds = PreEncodedDataset(
        data_dir / "inner_val.jsonl", enc_tok, dec_tok,
        max_samples=args.max_val, max_src_len=args.max_src_len, draft_dropout=0.0,
    )

    train_sampler = LengthBucketBatchSampler(train_ds.lengths, batch_size=args.batch_size, max_tokens=args.max_tokens, seed=42)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2 if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    cfg = Seq2SeqConfig(
        enc_vocab_size=enc_tok.vocab_size,
        dec_vocab_size=dec_tok.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_model * 4,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dropout=args.dropout,
        max_src_len=args.max_src_len,
    )
    model = Seq2SeqIME(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] Model A params = {n_params:,} ({n_params/1e6:.2f}M), max_src_len={cfg.max_src_len}")

    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device)
        st = dict(ck["model_state"])
        old_pos = st.get("enc_pos.weight")
        if old_pos is not None and old_pos.shape[0] < cfg.max_src_len:
            new_pos = model.enc_pos.weight.detach().clone()
            old_n = old_pos.shape[0]
            new_pos[:old_n] = old_pos.to(new_pos.device, dtype=new_pos.dtype)
            # Smooth tail extension from last learned position + tiny noise
            new_pos[old_n:] = old_pos[-1:].to(new_pos.device, dtype=new_pos.dtype) + torch.randn_like(new_pos[old_n:]) * 0.01
            st["enc_pos.weight"] = new_pos
            print(f"[Train] Expanded enc_pos.weight cleanly: {old_n} -> {cfg.max_src_len}", flush=True)
        model.load_state_dict(st)
        print(f"[Train] Resumed weights from {args.resume}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup = min(args.warmup_steps, max(10, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_val_loss = 1e9
    global_step = 0
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        log_steps = 0
        t_ep = time.perf_counter()

        for src_ids, src_mask, tgt_in, tgt_out in train_loader:
            src_ids = src_ids.to(device, non_blocking=True)
            src_mask = src_mask.to(device, non_blocking=True)
            tgt_in = tgt_in.to(device, non_blocking=True)
            tgt_out = tgt_out.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                logits = model(src_ids, src_mask, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            running_loss += float(loss.item())
            log_steps += 1

            if global_step % 200 == 0 or global_step == total_steps:
                cur_lr = scheduler.get_last_lr()[0]
                elapsed = time.perf_counter() - t_start
                print(
                    f"  ep={epoch}/{args.epochs} step={global_step}/{total_steps} "
                    f"loss={running_loss/log_steps:.4f} lr={cur_lr:.2e} elapsed={elapsed/60:.1f}m",
                    flush=True,
                )
                running_loss = 0.0
                log_steps = 0

            if global_step % args.eval_every == 0 or global_step == total_steps:
                val_loss, val_em = evaluate_val(model, val_loader, val_ds, dec_tok, device, use_amp, amp_dtype)
                rec = {"epoch": epoch, "step": global_step, "val_loss": round(val_loss, 4), "val_greedy_soft_em": round(val_em, 4)}
                history.append(rec)
                print(f"  [VAL] step={global_step} val_loss={val_loss:.4f} inner_val_soft_em={val_em*100:.2f}%", flush=True)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(
                        {"config": cfg.to_dict(), "model_state": model.state_dict(), "step": global_step, "val_loss": val_loss, "val_soft_em": val_em},
                        save_dir / "best_model.pt",
                    )
                    print(f"  [SAVE] New best_model.pt (val_loss={val_loss:.4f})", flush=True)

        print(f"[Epoch {epoch}] finished in {(time.perf_counter()-t_ep)/60:.1f}m", flush=True)

    (save_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[DONE] Best val_loss={best_val_loss:.4f}, total time={(time.perf_counter()-t_start)/60:.1f}m")


if __name__ == "__main__":
    main()
