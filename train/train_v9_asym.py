# -*- coding: utf-8 -*-
"""Stage B Cloud GPU Training Script for v9 Slim Asymmetric IME:
  - Encoder: Qwen2.5-0.5B first 6 layers (native GQA 14Q/2KV, 896d, Bidirectional PrefixLM, 18k span-aware vocab)
  - Bridge:  Linear(896 -> 512) + LayerNorm(512)
  - Decoder: Warm-started v8 2L x 512d + 13,772 Cased Hybrid DecoderTokenizer

Key Training Mechanics (Audit-Validated):
  1. Two-Stage Differential LR (NO wasteful separate 40m MLM!):
     - Stage 1 (first `--freeze-enc-steps`): freeze `enc_emb` & `enc_layers`, warm up `bridge + enc_norm + decoder`
       so random bridge gradients never corrupt Qwen2.5 pretrained representations.
     - Stage 2 (unfrozen): differential LR (`--lr-enc 5e-5` on Qwen encoder, `--lr-dec 2.5e-4` on bridge + decoder)
       with cosine decay & BF16 AMP.
  2. Smart Draft Dropout (`--draft-dropout 0.25`) + extra 50% masking on severe bad-draft mismatches.
  3. Strict `inner_val` `strict_em` + `soft_em` + `val_loss` tracking (zero leakage into 150/500/3871/100 benchmarks).
"""
from __future__ import annotations
import argparse
import json
import math
import time
from array import array
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

from common.norm_eval import is_soft_match
from common.tokenizers import BOS_ID, EOS_ID, PAD_ID, DecoderTokenizer
from common.v9_tokenizer import (
    V9_CTX_ID,
    V9_DRAFT_ID,
    V9_EOS_ID,
    V9_PAD_ID,
    V9_RAW_ID,
    V9SpanAwareEncoderTokenizer,
)
from train.model_v9_asym import V9AsymConfig, V9AsymIME


def _char_overlap(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    sa = set(a)
    sb = set(b)
    return len(sa & sb) / max(1, min(len(sa), len(sb)))


class V9PreEncodedDataset(Dataset):
    """Stores pre-encoded [CTX], [RAW], [DRAFT] separately so dynamic draft_dropout & bad-draft masking run per epoch!"""

    def __init__(
        self,
        jsonl_path: Path,
        enc_tok: V9SpanAwareEncoderTokenizer,
        dec_tok: DecoderTokenizer,
        max_samples: int = 0,
        max_src_len: int = 320,
        draft_dropout: float = 0.25,
        bad_draft_extra_drop: float = 0.50,
    ):
        ctx_flat = array("I")
        raw_flat = array("I")
        dr_flat = array("I")
        tgt_flat = array("I")

        ctx_off = array("Q", [0])
        raw_off = array("Q", [0])
        dr_off = array("Q", [0])
        tgt_off = array("Q", [0])
        bad_dr = array("B")
        lengths = array("H")

        has_draft_cnt = 0
        bad_draft_cnt = 0
        t0 = time.perf_counter()

        with jsonl_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if max_samples > 0 and idx >= max_samples:
                    break
                obj = json.loads(line)
                ctx = obj.get("context", "") or ""
                inp = obj.get("input", "") or ""
                dr = obj.get("draft", "") or ""
                tgt = obj.get("target", "") or ""

                raw_ids = enc_tok.encode_raw(inp)
                if not raw_ids or len(raw_ids) > max_src_len - 4:
                    continue
                t_ids = dec_tok.encode(tgt, add_bos=True, add_eos=True)
                if len(t_ids) < 3 or len(t_ids) > 188:
                    continue

                rem = max_src_len - (len(raw_ids) + 2)
                dr_ids: List[int] = []
                if dr and rem >= 2:
                    d_all = enc_tok.encode_bpe_text(dr)
                    d_cap = min(80, rem - 1)
                    if d_all and d_cap > 0:
                        dr_ids = d_all[:d_cap]
                        rem -= len(dr_ids) + 1

                ctx_ids: List[int] = []
                if ctx and rem >= 2:
                    c_all = enc_tok.encode_bpe_text(ctx[-160:])
                    c_cap = min(40, rem - 1)
                    if c_all and c_cap > 0:
                        ctx_ids = c_all[-c_cap:]
                        rem -= len(ctx_ids) + 1

                is_bad = 0
                if dr_ids:
                    has_draft_cnt += 1
                    if _char_overlap(dr, tgt) < 0.35:
                        is_bad = 1
                        bad_draft_cnt += 1

                ctx_flat.extend(ctx_ids)
                raw_flat.extend(raw_ids)
                dr_flat.extend(dr_ids)
                tgt_flat.extend(t_ids)
                ctx_off.append(len(ctx_flat))
                raw_off.append(len(raw_flat))
                dr_off.append(len(dr_flat))
                tgt_off.append(len(tgt_flat))
                bad_dr.append(is_bad)

                tot_s = (
                    (1 + len(ctx_ids) if ctx_ids else 0)
                    + (1 + len(raw_ids))
                    + (1 + len(dr_ids) if dr_ids else 0)
                    + 1
                )
                lengths.append(tot_s + len(t_ids))

        self.ctx_flat = np.frombuffer(ctx_flat, dtype=np.uint32).astype(np.int32, copy=False)
        self.raw_flat = np.frombuffer(raw_flat, dtype=np.uint32).astype(np.int32, copy=False)
        self.dr_flat = np.frombuffer(dr_flat, dtype=np.uint32).astype(np.int32, copy=False)
        self.tgt_flat = np.frombuffer(tgt_flat, dtype=np.uint32).astype(np.int32, copy=False)
        self.ctx_off = np.frombuffer(ctx_off, dtype=np.uint64)
        self.raw_off = np.frombuffer(raw_off, dtype=np.uint64)
        self.dr_off = np.frombuffer(dr_off, dtype=np.uint64)
        self.tgt_off = np.frombuffer(tgt_off, dtype=np.uint64)
        self.bad_dr = np.frombuffer(bad_dr, dtype=np.uint8)
        self.lengths = np.frombuffer(lengths, dtype=np.uint16)
        self.draft_dropout = float(draft_dropout)
        self.bad_draft_extra_drop = float(bad_draft_extra_drop)
        self.n = len(self.lengths)
        print(
            f"[V9Data] Loaded {self.n:,} rows (with_draft={has_draft_cnt:,}, bad_draft={bad_draft_cnt:,}, "
            f"dr_drop={self.draft_dropout:.2f}, max_src={max_src_len}) from {jsonl_path.name} in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        s: List[int] = []
        c0, c1 = int(self.ctx_off[idx]), int(self.ctx_off[idx + 1])
        if c1 > c0:
            s.append(V9_CTX_ID)
            s.extend(self.ctx_flat[c0:c1].tolist())
        r0, r1 = int(self.raw_off[idx]), int(self.raw_off[idx + 1])
        s.append(V9_RAW_ID)
        s.extend(self.raw_flat[r0:r1].tolist())

        d0, d1 = int(self.dr_off[idx]), int(self.dr_off[idx + 1])
        if d1 > d0:
            drop_p = self.draft_dropout
            if self.bad_dr[idx] and self.bad_draft_extra_drop > drop_p:
                drop_p = self.bad_draft_extra_drop
            if drop_p <= 0.0 or float(np.random.random()) >= drop_p:
                s.append(V9_DRAFT_ID)
                s.extend(self.dr_flat[d0:d1].tolist())
        s.append(V9_EOS_ID)
        t = self.tgt_flat[self.tgt_off[idx] : self.tgt_off[idx + 1]].tolist()
        return s, t


class LengthBucketBatchSampler(Sampler[List[int]]):
    def __init__(self, lengths: np.ndarray, batch_size: int, max_tokens: int = 24000, seed: int = 42):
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
        cur_max = 0
        for idx in order.tolist():
            l = int(self.lengths[idx])
            nm = l if l > cur_max else cur_max
            if cur and (len(cur) >= self.batch_size or (len(cur) + 1) * nm > self.max_tokens):
                batches.append(cur)
                cur = [idx]
                cur_max = l
            else:
                cur.append(idx)
                cur_max = nm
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
    src_ids = torch.full((B, max_s), V9_PAD_ID, dtype=torch.long)
    src_mask = torch.zeros((B, max_s), dtype=torch.float32)
    tgt_ids = torch.full((B, max_t), PAD_ID, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        src_mask[i, : len(s)] = 1.0
        tgt_ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return src_ids, src_mask, tgt_ids[:, :-1], tgt_ids[:, 1:]


@torch.no_grad()
def evaluate_val(
    model: V9AsymIME,
    val_loader: DataLoader,
    val_ds: V9PreEncodedDataset,
    dec_tok: DecoderTokenizer,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    greedy_samples: int = 400,
) -> Dict[str, float]:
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

    n_eval = min(greedy_samples, len(val_ds))
    strict_ok = 0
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
                x = model.dec_emb(ys) * math.sqrt(model.cfg.dec_d_model) + model.dec_pos(pos)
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
            if pred == gold:
                strict_ok += 1
            if is_soft_match(pred, gold):
                soft_ok += 1

    model.train()
    return {
        "val_loss": round(avg_loss, 5),
        "strict_em": round(strict_ok / max(1, n_eval), 4),
        "soft_em": round(soft_ok / max(1, n_eval), 4),
    }


def _set_encoder_trainable(model: V9AsymIME, trainable: bool) -> None:
    for p in model.enc_emb.parameters():
        p.requires_grad = trainable
    for p in model.enc_layers.parameters():
        p.requires_grad = trainable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--enc-vocab", type=str, required=True)
    ap.add_argument("--dec-tok-dir", type=str, required=True)
    ap.add_argument("--qwen-safetensors", type=str, default="")
    ap.add_argument("--v8-ckpt", type=str, default="")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--save-dir", type=str, required=True)

    ap.add_argument("--enc-layers", type=int, default=6)
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--max-src-len", type=int, default=320)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--draft-dropout", type=float, default=0.25)
    ap.add_argument("--bad-draft-extra-drop", type=float, default=0.50)

    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=22000)
    ap.add_argument("--lr-enc", type=float, default=5e-5)
    ap.add_argument("--lr-dec", type=float, default=2.5e-4)
    ap.add_argument("--freeze-enc-steps", type=int, default=200)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--max-val-samples", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    enc_tok = V9SpanAwareEncoderTokenizer.load(args.enc_vocab)
    dec_tok = DecoderTokenizer.load(args.dec_tok_dir)

    cfg = V9AsymConfig(
        enc_vocab_size=enc_tok.vocab_size,
        enc_layers=args.enc_layers,
        dec_vocab_size=dec_tok.vocab_size,
        dec_layers=args.dec_layers,
        max_src_len=args.max_src_len,
        dropout=args.dropout,
    )
    model = V9AsymIME(cfg)

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model_state"])
        print(f"[Init] Resumed v9 checkpoint from {args.resume}", flush=True)
    else:
        if args.qwen_safetensors:
            qi = model.load_qwen25_encoder_weights(Path(args.qwen_safetensors), enc_tok.kept_qwen_ids)
            print(f"[Init] Loaded Qwen2.5-0.5B encoder weights: {qi}", flush=True)
        if args.v8_ckpt:
            vc = model.load_v8_decoder_warmstart(Path(args.v8_ckpt))
            print(f"[Init] Warm-started {vc} v8 decoder tensors from {args.v8_ckpt}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    model.to(device)
    print(
        f"[Model] v9_asym params={sum(p.numel() for p in model.parameters())/1e6:.2f}M | "
        f"device={device} | amp={use_amp} ({amp_dtype})",
        flush=True,
    )

    train_ds = V9PreEncodedDataset(
        data_dir / "train.jsonl",
        enc_tok,
        dec_tok,
        max_samples=args.max_train_samples,
        max_src_len=args.max_src_len,
        draft_dropout=args.draft_dropout,
        bad_draft_extra_drop=args.bad_draft_extra_drop,
    )
    val_cap = args.max_val_samples
    if val_cap == 0 and device.type == "cpu" and args.max_train_samples > 0:
        val_cap = min(32, args.max_train_samples)
    val_ds = V9PreEncodedDataset(
        data_dir / "inner_val.jsonl",
        enc_tok,
        dec_tok,
        max_samples=val_cap,
        max_src_len=args.max_src_len,
        draft_dropout=0.0,
        bad_draft_extra_drop=0.0,
    )

    train_sampler = LengthBucketBatchSampler(train_ds.lengths, batch_size=args.batch_size, max_tokens=args.max_tokens, seed=args.seed)
    val_sampler = LengthBucketBatchSampler(val_ds.lengths, batch_size=args.batch_size, max_tokens=args.max_tokens, seed=args.seed)

    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_fn, num_workers=args.num_workers, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_fn, num_workers=min(2, args.num_workers), pin_memory=use_amp)

    # Differential LR parameter groups: enc_emb + enc_layers at lr_enc; enc_norm + bridge + decoder at lr_dec
    enc_params, dec_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("enc_emb.") or name.startswith("enc_layers."):
            enc_params.append(p)
        else:
            dec_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.lr_enc, "weight_decay": 0.01},
            {"params": dec_params, "lr": args.lr_dec, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.98),
        eps=1e-8,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    total_steps = len(train_loader) * args.epochs
    print(
        f"[Train] steps/epoch~{len(train_loader):,}, total~{total_steps:,}, "
        f"freeze_enc_steps={args.freeze_enc_steps}, lr_enc={args.lr_enc}, lr_dec={args.lr_dec}",
        flush=True,
    )

    def lr_scale(step: int, is_enc: bool) -> float:
        if is_enc and step < args.freeze_enc_steps:
            return 0.0
        eff_step = (step - args.freeze_enc_steps) if is_enc else step
        eff_tot = max(1, total_steps - (args.freeze_enc_steps if is_enc else 0))
        if eff_step < args.warmup_steps:
            return float(eff_step + 1) / float(max(1, args.warmup_steps))
        prog = float(eff_step - args.warmup_steps) / float(max(1, eff_tot - args.warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    best_score = -1.0
    best_loss = 1e9
    history = []
    global_step = 0
    t_start = time.perf_counter()

    if args.freeze_enc_steps > 0:
        _set_encoder_trainable(model, False)
        print(f"[Stage1] Encoder frozen for first {args.freeze_enc_steps} steps (bridge+decoder alignment)...", flush=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_steps = 0
        for src_ids, src_mask, tgt_in, tgt_out in train_loader:
            if args.freeze_enc_steps > 0 and global_step == args.freeze_enc_steps:
                _set_encoder_trainable(model, True)
                print(f"[Stage2] Unfroze Qwen2.5 6L encoder at step {global_step} (lr_enc={args.lr_enc})!", flush=True)

            optimizer.param_groups[0]["lr"] = args.lr_enc * lr_scale(global_step, is_enc=True)
            optimizer.param_groups[1]["lr"] = args.lr_dec * lr_scale(global_step, is_enc=False)

            src_ids = src_ids.to(device, non_blocking=True)
            src_mask = src_mask.to(device, non_blocking=True)
            tgt_in = tgt_in.to(device, non_blocking=True)
            tgt_out = tgt_out.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                logits = model(src_ids, src_mask, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            running_loss += float(loss.item())
            running_steps += 1
            global_step += 1

            if global_step % 100 == 0:
                avg_tr = running_loss / max(1, running_steps)
                el_m = (time.perf_counter() - t_start) / 60.0
                print(
                    f"[Ep {ep}/{args.epochs} | Step {global_step}/{total_steps}] "
                    f"tr_loss={avg_tr:.4f} lr_e={optimizer.param_groups[0]['lr']:.2e} "
                    f"lr_d={optimizer.param_groups[1]['lr']:.2e} ({el_m:.1f}m)",
                    flush=True,
                )
                running_loss = 0.0
                running_steps = 0

            if global_step % args.eval_every == 0:
                ev = evaluate_val(model, val_loader, val_ds, dec_tok, device, use_amp, amp_dtype)
                rec = {"epoch": ep, "step": global_step, **ev, "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2)}
                history.append(rec)
                print(
                    f"  >>> [VAL @ step {global_step}] loss={ev['val_loss']:.4f} "
                    f"strict_em={ev['strict_em']*100:.2f}% soft_em={ev['soft_em']*100:.2f}%",
                    flush=True,
                )
                # Primary selection by strict_em (tie-break by val_loss)
                score = ev["strict_em"] - 0.05 * ev["val_loss"]
                if score > best_score or (ev["val_loss"] < best_loss and ev["strict_em"] >= best_score):
                    best_score = max(best_score, score)
                    best_loss = min(best_loss, ev["val_loss"])
                    torch.save(
                        {
                            "model_config": cfg.to_dict(),
                            "model_state": model.state_dict(),
                            "val_metrics": rec,
                            "args": vars(args),
                        },
                        save_dir / "best_model.pt",
                    )
                    print(f"  >>> [SAVED BEST] {save_dir / 'best_model.pt'}", flush=True)
                (save_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # End-of-epoch eval
        ev = evaluate_val(model, val_loader, val_ds, dec_tok, device, use_amp, amp_dtype)
        rec = {"epoch": ep, "step": global_step, **ev, "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2)}
        history.append(rec)
        print(
            f"=== [EPOCH {ep} DONE] loss={ev['val_loss']:.4f} strict_em={ev['strict_em']*100:.2f}% soft_em={ev['soft_em']*100:.2f}% ===",
            flush=True,
        )
        score = ev["strict_em"] - 0.05 * ev["val_loss"]
        if score > best_score or ev["val_loss"] < best_loss:
            best_score = max(best_score, score)
            best_loss = min(best_loss, ev["val_loss"])
            torch.save(
                {
                    "model_config": cfg.to_dict(),
                    "model_state": model.state_dict(),
                    "val_metrics": rec,
                    "args": vars(args),
                },
                save_dir / "best_model.pt",
            )
            print(f"=== [SAVED EPOCH BEST] {save_dir / 'best_model.pt'} ===", flush=True)
        (save_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"[DONE] Finished in {(time.perf_counter()-t_start)/60.0:.1f} min. Best val_loss={best_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
