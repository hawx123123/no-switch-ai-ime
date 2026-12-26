# -*- coding: utf-8 -*-
"""Stage 0 Data Factory v3 (3.5M-4.0M UNIQUE, ZERO-TEMPLATE, ZHIHU + FINEWEB-EDU + COIG + BELLE + FIREFLY + WIKI).
Key upgrades over v2:
1. Adds modern colloquial & tech Chinese corpora: wangrui6/Zhihu-KOL, opencsg/chinese-fineweb-edu, m-a-p/COIG-CQIA, BelleGroup/train_2M_CN.
2. Mines REAL organic Chinese-English collision sentences (containing AI/GUI/BI/PR/CI/UI/ban/pin/run/fan/can/die/he/she/man/go/sun/me/bin/no)
   directly from the 3.5M+ natural pool -> massive 06/07 collision coverage with ZERO repeated templates!
3. Uses v3 fixed keystroke synthesizer (never falsely uppercases lowercase words like boss/bug/llama-server; glues multi-word EN phrases cleanly).
4. Dual anti-leakage filter shields BOTH benchmark_corpus_150.json and benchmark_corpus_500_v2.json (100% strict).
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
import requests

from common.leak_filter import DualLeakFilter
from common.norm_eval import format_target_spacing, soft_compact
from common.tokenizers import DecoderTokenizer, EncoderTokenizer
from data_factory.sources import (
    _extract_pairs_from_paragraph,
    _resolve_url,
    stream_hf_parquet_code,
    stream_hf_parquet_en,
)
from data_factory.synthesize import (
    generate_cli_and_anti_hallucination_samples,
    generate_contextual_collision_samples,
    synthesize_keystroke_input,
)

_RE_LATIN = re.compile(r"[A-Za-z]{2,}")
_RE_COLLISION_EN = re.compile(
    r"\b(?:AI|GUI|BI|PR|CI|CD|UI|UX|ban|pin|run|fan|can|CAN|die|go|Go|he|she|man|sun|me|bin|no|No\.1|OKR|KPI|DDL|WFH|FYI|LGTM|PDF|PPT|API|SQL|iOS|Android|GitHub|WeChat|Figma|Zoom|Teams|Discord|Python|PyTorch|Docker|MacBook|iPhone|iPad|Type-C|USB-C)\b"
)

_WORKER_LEAK: DualLeakFilter | None = None


def _download_cached(repo: str, filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_file = cache_dir / f"{repo.replace('/', '__')}__{Path(filename).name}"
    if not local_file.exists():
        url = _resolve_url(repo, filename)
        with requests.get(url, stream=True, timeout=(20, 90)) as r:
            r.raise_for_status()
            tmp = local_file.with_suffix(".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
            tmp.replace(local_file)
    return local_file


def _stream_parquet_zh_mixed(
    repo: str,
    filename: str,
    max_zh: int,
    max_mixed: int,
    cache_dir: Path,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    local_file = _download_cached(repo, filename, cache_dir)
    pf = pq.ParquetFile(local_file)
    # Pick string columns automatically (works for Zhihu-KOL, chinese-fineweb-edu, etc.)
    str_cols = [
        f.name
        for f in pf.schema_arrow
        if str(f.type) in ("string", "large_string", "utf8", "large_utf8")
        and f.name.lower() not in ("id", "url", "source", "metadata", "domain", "language", "lang")
    ]
    zh_out: List[Tuple[str, str]] = []
    mix_out: List[Tuple[str, str]] = []
    for rg in range(pf.num_row_groups):
        if len(zh_out) >= max_zh and len(mix_out) >= max_mixed:
            break
        tbl = pf.read_row_group(rg, columns=str_cols)
        for col_name in str_cols:
            col = tbl[col_name]
            for item in col:
                val = item.as_py()
                if not isinstance(val, str) or len(val) < 10:
                    continue
                for ctx, sent in _extract_pairs_from_paragraph(val, require_mixed=False):
                    if _RE_LATIN.search(sent):
                        if len(mix_out) < max_mixed:
                            mix_out.append((ctx, sent))
                    else:
                        if len(zh_out) < max_zh:
                            zh_out.append((ctx, sent))
                    if len(zh_out) >= max_zh and len(mix_out) >= max_mixed:
                        return zh_out, mix_out
    return zh_out, mix_out


def _stream_jsonl_zh_mixed(
    repo: str,
    filename: str,
    fields: Tuple[str, ...],
    max_zh: int,
    max_mixed: int,
    cache_dir: Path,
    is_json_array: bool = False,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    zh_out: List[Tuple[str, str]] = []
    mix_out: List[Tuple[str, str]] = []
    local_file = cache_dir / f"{repo.replace('/', '__')}__{Path(filename).name}"

    def iter_objs():
        if is_json_array:
            lf = _download_cached(repo, filename, cache_dir)
            for obj in json.loads(lf.read_text(encoding="utf-8", errors="ignore")):
                yield obj
        elif local_file.exists():
            with local_file.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue
        else:
            url = _resolve_url(repo, filename)
            with requests.get(url, stream=True, timeout=(20, 60)) as r:
                r.raise_for_status()
                for raw_line in r.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    try:
                        yield json.loads(raw_line)
                    except Exception:
                        continue

    for obj in iter_objs():
        if len(zh_out) >= max_zh and len(mix_out) >= max_mixed:
            break
        for field in fields:
            val = obj.get(field)
            if field == "conversations" and isinstance(val, list):
                texts = [m.get("value", "") for m in val if isinstance(m, dict) and isinstance(m.get("value"), str)]
            elif isinstance(val, str) and len(val) >= 8:
                texts = [val]
            else:
                continue
            for txt in texts:
                for ctx, sent in _extract_pairs_from_paragraph(txt, require_mixed=False):
                    if _RE_LATIN.search(sent):
                        if len(mix_out) < max_mixed:
                            mix_out.append((ctx, sent))
                    else:
                        if len(zh_out) < max_zh:
                            zh_out.append((ctx, sent))
                    if len(zh_out) >= max_zh and len(mix_out) >= max_mixed:
                        return zh_out, mix_out
    return zh_out, mix_out


def _synth_worker(args_tuple):
    chunk_id, items, seed = args_tuple
    rng = random.Random(seed + chunk_id * 10007)
    out = []
    dropped = 0
    for pool_name, ctx, raw_target in items:
        is_verbatim = pool_name in ("pure_en", "code_cli")
        target = raw_target.strip() if is_verbatim else format_target_spacing(raw_target)
        if not target or len(target) > 125 or len(target) < 2:
            continue
        if _WORKER_LEAK is not None and _WORKER_LEAK.is_leak(target):
            dropped += 1
            continue
        if pool_name != "contextual_collision" and rng.random() > 0.45:
            ctx = ""
        raw_input, mode = synthesize_keystroke_input(
            target,
            rng,
            pure_verbatim=is_verbatim,
            keep_en_exact_case=(pool_name == "organic_mixed" and rng.random() < 0.30),
        )
        if not raw_input or len(raw_input) > 180:
            continue
        if _WORKER_LEAK is not None and _WORKER_LEAK.is_leak(raw_input):
            dropped += 1
            continue
        out.append((pool_name, mode, ctx[-40:] if ctx else "", raw_input, target))
    return out, dropped


def build_v3(
    total: int,
    out_dir: Path,
    cache_dir: Path,
    benchmark_paths: List[Path],
    workers: int = 10,
    seed: int = 202612,
) -> None:
    global _WORKER_LEAK
    t0_all = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    leak_filter = DualLeakFilter(benchmark_paths)
    self_audit = leak_filter.audit_self(benchmark_paths)
    print("[Stage0-v3] Dual anti-leakage self-audit:", json.dumps(self_audit, ensure_ascii=False), flush=True)

    raw_items: List[Tuple[str, str, str]] = []
    seen_target_cnt: Counter = Counter()
    organic_mixed_all: List[Tuple[str, str]] = []
    collision_mined: List[Tuple[str, str]] = []

    def add_unique(pool: str, pairs: List[Tuple[str, str]], max_dup: int = 1) -> int:
        added = 0
        for ctx, tgt in pairs:
            key = soft_compact(tgt)
            if not key or seen_target_cnt[key] >= max_dup:
                continue
            seen_target_cnt[key] += 1
            raw_items.append((pool, ctx, tgt))
            added += 1
        return added

    # Fast non-Xet JSONL/JSON sources (bypass slow cas-bridge.xethub.hf.co CDN!)
    # Combines COIG-CQIA (Zhihu/Douban/Xiaohongshu colloquial!), Belle 2M + 3.5M, Firefly 1.1M, Wiki-CN, Mxode!
    zh_q = int(total * 0.56)
    mix_q = int(total * 0.14)  # 2 keystroke views -> ~28% of total!
    en_q = int(total * 0.10)
    code_q = int(total * 0.05)

    jsonl_plan = [
        ("coig_cqia", "m-a-p/COIG-CQIA", "COIG-CQIA-full.jsonl", ("instruction", "input", "output"), int(zh_q * 0.10), int(mix_q * 0.10), False),
        ("firefly_zh", "YeungNLP/firefly-train-1.1M", "firefly-train-1.1M.jsonl", ("input", "target"), int(zh_q * 0.20), int(mix_q * 0.14), False),
        ("belle_2m", "BelleGroup/train_2M_CN", "train_2M_CN.json", ("instruction", "input", "output"), int(zh_q * 0.26), int(mix_q * 0.28), False),
        ("belle_35m", "BelleGroup/train_3.5M_CN", "train_3.5M_CN.json", ("conversations", "instruction", "input", "output"), int(zh_q * 0.20), int(mix_q * 0.22), False),
        ("wiki_cn", "pleisto/wikipedia-cn-20230720-filtered", "wikipedia-cn-20230720-filtered.json", ("completion",), int(zh_q * 0.14), int(mix_q * 0.08), True),
        ("mxode_qa", "Mxode/Chinese-Instruct", "Chinese-QA-AFAF/Chinese-QA-AFAF.jsonl", ("prompt", "response"), int(zh_q * 0.05), int(mix_q * 0.08), False),
        ("mxode_r2", "Mxode/Chinese-Instruct", "chinese-reasoning-distil/train-2.jsonl", ("prompt", "response"), int(zh_q * 0.05), int(mix_q * 0.10), False),
    ]

    for name, repo, fn, fields, qz, qm, is_arr in jsonl_plan:
        t0 = time.perf_counter()
        try:
            zh_p, mix_p = _stream_jsonl_zh_mixed(repo, fn, fields, qz, qm, cache_dir, is_json_array=is_arr)
            n1 = add_unique("pure_zh", zh_p, max_dup=1)
            n2 = add_unique("organic_mixed", mix_p, max_dup=1)
            organic_mixed_all.extend(mix_p)
            for c, s in mix_p:
                if _RE_COLLISION_EN.search(s):
                    collision_mined.append((c, s))
            print(f"  - {name:12s}: pure_zh={n1:>8,}, organic_mixed={n2:>7,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  ! WARN {name}: {e}", flush=True)

    # Give organic mixed sentences a 2nd distinct keystroke view (glued vs spaced, lowercase vs cased)
    n_mix2 = add_unique("organic_mixed", organic_mixed_all, max_dup=2)
    # Give organically mined collision sentences (100% unique real sentences!) up to 3rd view with different spacing/casing!
    n_coll_mined = add_unique("organic_collision", collision_mined, max_dup=3)
    print(f"  - organic_mixed 2nd view: +{n_mix2:,} | mined organic collisions: +{n_coll_mined:,}", flush=True)

    # Pure English
    t0 = time.perf_counter()
    en_got = 0
    for repo, fn, fields, q in [
        ("tatsu-lab/alpaca", "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet", ("instruction", "output"), int(en_q * 0.65)),
        ("wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", ("text",), int(en_q * 0.35)),
    ]:
        try:
            en_p = list(stream_hf_parquet_en(repo, fn, fields, q, cache_dir=cache_dir))
            en_got += add_unique("pure_en", en_p, max_dup=1)
        except Exception as e:
            print(f"  ! WARN en {repo}: {e}", flush=True)
    print(f"  - pure_en total: {en_got:>8,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Real Python code + diverse CLI + tiny non-repeating collision/guard
    t0 = time.perf_counter()
    py_code = list(stream_hf_parquet_code("iamtarun/python_code_instructions_18k_alpaca", "data/train-00000-of-00001-8b6e212f3e1ece96.parquet", "output", int(code_q * 0.65), cache_dir=cache_dir))
    n_py = add_unique("code_cli", py_code, max_dup=1)
    syn_cli, syn_guard = generate_cli_and_anti_hallucination_samples(int(code_q * 0.35), 300, rng)
    n_cli = add_unique("code_cli", syn_cli, max_dup=1)
    n_guard = add_unique("anti_hallucination", syn_guard, max_dup=2)
    coll_seed = generate_contextual_collision_samples(500, rng)
    n_coll = add_unique("contextual_collision", coll_seed, max_dup=2)
    print(f"  - code={n_py:,}, cli={n_cli:,}, guard={n_guard:,}, seed_coll={n_coll:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"[Stage0-v3] Total pre-synth items = {len(raw_items):,}. Synthesizing with {workers} workers...", flush=True)
    t_syn = time.perf_counter()
    _WORKER_LEAK = leak_filter
    chunk_size = max(2000, len(raw_items) // (workers * 6))
    chunks = [(i, raw_items[pos : pos + chunk_size], seed) for i, pos in enumerate(range(0, len(raw_items), chunk_size))]

    if workers > 1 and os.name != "nt":
        ctx_mp = mp.get_context("fork")
        with ctx_mp.Pool(workers) as pool:
            results = pool.map(_synth_worker, chunks)
    else:
        results = [_synth_worker(c) for c in chunks]

    records = []
    total_leak_dropped = 0
    src_counts = Counter()
    mode_counts = Counter()
    for out_chunk, dropped in results:
        total_leak_dropped += dropped
        for pool_name, mode, ctx, raw_input, target in out_chunk:
            records.append({"source": pool_name, "mode": mode, "context": ctx, "input": raw_input, "target": target})
            src_counts[pool_name] += 1
            mode_counts[mode] += 1

    print(f"[Stage0-v3] Synthesis done in {time.perf_counter()-t_syn:.1f}s -> {len(records):,} clean records (leak dropped={total_leak_dropped:,})", flush=True)

    rng.shuffle(records)
    # Reserve: 20,000 inner_val (early stopping + fusion weight tuning) + 120,000 reranker_mine split (for Model B hard-negative mining!)
    n_val = 20000
    n_mine = min(120000, max(20000, int(len(records) * 0.04)))
    val_records = records[:n_val]
    mine_records = records[n_val : n_val + n_mine]
    train_records = records[n_val + n_mine :]

    for path, subset in (
        (out_dir / "train.jsonl", train_records),
        (out_dir / "inner_val.jsonl", val_records),
        (out_dir / "reranker_mine.jsonl", mine_records),
    ):
        with path.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build Cased Encoder + Cased Hybrid Decoder tokenizers on TRAIN split (sample 1.5M for SP speed)
    tok_dir = out_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    enc_tok = EncoderTokenizer.build((r["context"] + r["input"] + r["target"] for r in train_records), max_cjk=7500)
    enc_tok.save(tok_dir / "encoder_vocab.json")
    dec_tok = DecoderTokenizer.build((r["target"] for r in train_records[:1500000]), tok_dir, max_cjk=7500, en_bpe_size=5500)

    az_enc = all(c in enc_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    az_dec = all(c in dec_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert az_enc and az_dec
    rt_ok = sum(1 for r in val_records[:200] if dec_tok.decode(dec_tok.encode(r["target"])) == r["target"])

    report = {
        "total_generated": len(records),
        "train_count": len(train_records),
        "inner_val_count": len(val_records),
        "reranker_mine_count": len(mine_records),
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "source_distribution": dict(src_counts),
        "typing_mode_distribution": dict(mode_counts),
        "total_leak_dropped": total_leak_dropped,
        "leak_filter_self_audit": self_audit,
        "tokenizer": {
            "encoder_vocab_size": enc_tok.vocab_size,
            "decoder_vocab_size": dec_tok.vocab_size,
            "encoder_has_all_A_Z": az_enc,
            "decoder_has_all_A_Z": az_dec,
            "decoder_roundtrip_exact": f"{rt_ok}/200",
        },
    }
    (out_dir / "stage0_v3_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== STAGE 0 v3 COMPLETE ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=3600000)
    ap.add_argument("--out-dir", type=str, default="data_v3")
    ap.add_argument("--cache-dir", type=str, default="raw_cache")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--b150", type=str, default="benchmarks/benchmark_corpus_150.json")
    ap.add_argument("--b500", type=str, default="benchmarks/benchmark_corpus_500_v2.json")
    args = ap.parse_args()
    build_v3(args.total, Path(args.out_dir), Path(args.cache_dir), [Path(args.b150), Path(args.b500)], workers=args.workers)


if __name__ == "__main__":
    main()
