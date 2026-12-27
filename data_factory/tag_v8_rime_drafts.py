# -*- coding: utf-8 -*-
"""Stage 0 for v8 (Lattice-Guided 45M):
Parallel multi-process local CPU tagger that attaches `draft` from official matched
  librime (BSD-3-Clause) + rime-wanxiang (1.57M, CC-BY-4.0) + wanxiang-lts-zh-hans.gram (384MB mmap, CC-BY-4.0)
to every row in data_v7_ready/{train,inner_val}.jsonl -> data_v8_ready/{train,inner_val}.jsonl.

Guarantees:
  - 100% 3-benchmark zero-leakage (inherited directly from data_v7_ready).
  - 100% train/inference parity: calls `rime.generate_draft(normalize_neural_input(raw_input))`.
  - Uses OS-shared mmap across worker processes (~26 MB Private USS per worker, 0 MB VRAM, ¥0).
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import List, Tuple

from common.rime_octagram import RimeOctagramEngine
from infer.engine_v3 import normalize_neural_input

_WORKER_RIME: RimeOctagramEngine | None = None


def _init_worker(dll_path_str: str, ws_dir_str: str, schema_id: str):
    global _WORKER_RIME
    _WORKER_RIME = RimeOctagramEngine(Path(dll_path_str), Path(ws_dir_str), schema_id=schema_id, min_log_level=2)


def _tag_chunk(lines: List[str]) -> Tuple[List[str], int, int]:
    assert _WORKER_RIME is not None
    out_lines: List[str] = []
    n_tot = 0
    n_draft = 0
    for line in lines:
        if not line.strip():
            continue
        obj = json.loads(line)
        norm_in = normalize_neural_input(obj["input"])
        draft = _WORKER_RIME.generate_draft(norm_in)
        if draft:
            obj["draft"] = draft
            n_draft += 1
        else:
            obj["draft"] = ""
        out_lines.append(json.dumps(obj, ensure_ascii=False) + "\n")
        n_tot += 1
    return out_lines, n_tot, n_draft


def _chunk_reader(path: Path, chunk_size: int = 1000):
    buf: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            if len(buf) >= chunk_size:
                yield buf
                buf = []
    if buf:
        yield buf


def tag_file(src_path: Path, dst_path: Path, dll_path: Path, ws_dir: Path, schema_id: str, workers: int, chunk_size: int):
    t0 = time.perf_counter()
    tot = 0
    with_draft = 0
    with mp.Pool(
        processes=workers,
        initializer=_init_worker,
        initargs=(str(dll_path.resolve()), str(ws_dir.resolve()), schema_id),
    ) as pool:
        with dst_path.open("w", encoding="utf-8", buffering=4 * 1024 * 1024) as fout:
            for out_lines, n_t, n_d in pool.imap(_tag_chunk, _chunk_reader(src_path, chunk_size), chunksize=2):
                fout.writelines(out_lines)
                tot += n_t
                with_draft += n_d
                if tot % 100000 < chunk_size:
                    dt = time.perf_counter() - t0
                    rate = tot / max(0.1, dt)
                    print(
                        f"  [{src_path.name}] {tot:,} rows | draft={with_draft:,} ({with_draft/max(1,tot)*100:.1f}%) | "
                        f"{rate:,.0f} rows/s | elapsed={dt/60:.1f}m",
                        flush=True,
                    )
    dt = time.perf_counter() - t0
    print(
        f"[DONE] {src_path.name} -> {dst_path.name}: {tot:,} rows, with_draft={with_draft:,} ({with_draft/max(1,tot)*100:.1f}%), "
        f"elapsed={dt/60:.2f}m ({tot/max(0.1,dt):,.0f} rows/s)",
        flush=True,
    )
    return tot, with_draft, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=str, default="data_v7_ready")
    ap.add_argument("--dst-dir", type=str, default="data_v8_ready")
    ap.add_argument("--dll-path", type=str, default="raw_cache/rime_lmdg/librime_bin/dist/lib/rime.dll")
    ap.add_argument("--ws-dir", type=str, default="raw_cache/rime_lmdg/wanxiang_ws")
    ap.add_argument("--schema", type=str, default="wx_clean")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk-size", type=int, default=1000)
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dll_path = Path(args.dll_path).resolve()
    ws_dir = Path(args.ws_dir).resolve()

    # Copy tokenizer verbatim so ckpt_v7_prod warm-starts with 100% exact vocab IDs!
    tok_src = src_dir / "tokenizer"
    tok_dst = dst_dir / "tokenizer"
    if tok_dst.exists():
        shutil.rmtree(tok_dst)
    shutil.copytree(tok_src, tok_dst)
    print(f"[Setup] Copied tokenizer verbatim -> {tok_dst}", flush=True)

    # 1. Tag inner_val.jsonl first (fast ~5s sanity check!)
    v_tot, v_dr, v_dt = tag_file(
        src_dir / "inner_val.jsonl", dst_dir / "inner_val.jsonl",
        dll_path, ws_dir, args.schema, workers=args.workers, chunk_size=500,
    )
    # 2. Tag train.jsonl (1.665M rows, ~6-8m across 6 workers!)
    t_tot, t_dr, t_dt = tag_file(
        src_dir / "train.jsonl", dst_dir / "train.jsonl",
        dll_path, ws_dir, args.schema, workers=args.workers, chunk_size=args.chunk_size,
    )

    rep = {
        "source_dir": str(src_dir),
        "rime_schema": args.schema,
        "inner_val_rows": v_tot,
        "inner_val_with_draft": v_dr,
        "train_rows": t_tot,
        "train_with_draft": t_dr,
        "train_draft_ratio": round(t_dr / max(1, t_tot), 4),
        "elapsed_min": round((v_dt + t_dt) / 60.0, 2),
    }
    (dst_dir / "stage0_v8_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Report]", json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
