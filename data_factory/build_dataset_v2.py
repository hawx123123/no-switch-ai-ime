# -*- coding: utf-8 -*-
"""Stage 0 Data Factory v2 (ZERO-TEMPLATE, STRICTLY DEDUPLICATED, 8-CORE PARALLEL).
Fixes the template-overfitting bug found in smoke v1:
- ZERO repeated enriched_mixed templates!
- Global deduplication: NO target sentence can appear more than 2 times (each with different keystroke spacing/casing).
- 100% authentic human Chinese, organic mixed Chinese-English, pure English, and real Python/CLI code from open HF mirrors.
- Uses multiprocessing (fork on Linux) for 8x faster jieba+pypinyin keystroke synthesis (~1.5M sentences in ~2 min).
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

from common.leak_filter import DualLeakFilter
from common.norm_eval import format_target_spacing, has_cjk, soft_compact
from common.tokenizers import DecoderTokenizer, EncoderTokenizer
from data_factory.sources import (
    _clean_zh_or_mixed_sent,
    _extract_pairs_from_paragraph,
    _resolve_url,
    stream_hf_json_array_zh,
    stream_hf_jsonl,
    stream_hf_parquet_code,
    stream_hf_parquet_en,
)
from data_factory.synthesize import (
    generate_cli_and_anti_hallucination_samples,
    generate_contextual_collision_samples,
    synthesize_keystroke_input,
)

# Worker globals for fast Linux fork
_WORKER_LEAK: DualLeakFilter | None = None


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
            keep_en_exact_case=(pool_name == "organic_mixed" and rng.random() < 0.35),
        )
        if not raw_input or len(raw_input) > 180:
            continue
        if _WORKER_LEAK is not None and _WORKER_LEAK.is_leak(raw_input):
            dropped += 1
            continue
        out.append((pool_name, mode, ctx[-40:] if ctx else "", raw_input, target))
    return out, dropped


def _stream_single_pass_zh_and_mixed(
    repo: str,
    filename: str,
    fields: Tuple[str, ...],
    max_zh: int,
    max_mixed: int,
    cache_dir: Path,
    is_json_array: bool = False,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Single-pass streaming: collects BOTH pure Chinese and organic mixed sentences in ONE pass!"""
    import requests

    re_latin = re.compile(r"[A-Za-z]{2,}")
    zh_out: List[Tuple[str, str]] = []
    mix_out: List[Tuple[str, str]] = []

    cache_dir.mkdir(parents=True, exist_ok=True)
    local_file = cache_dir / f"{repo.replace('/', '__')}__{Path(filename).name}"

    def iter_objs():
        if is_json_array:
            if not local_file.exists():
                url = _resolve_url(repo, filename)
                with requests.get(url, stream=True, timeout=(15, 60)) as r:
                    r.raise_for_status()
                    tmp = local_file.with_suffix(".part")
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 19):
                            if chunk:
                                f.write(chunk)
                    tmp.replace(local_file)
            for obj in json.loads(local_file.read_text(encoding="utf-8", errors="ignore")):
                yield obj
        else:
            url = _resolve_url(repo, filename)
            if local_file.exists():
                with local_file.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        try:
                            yield json.loads(line)
                        except Exception:
                            continue
            else:
                with requests.get(url, stream=True, timeout=(15, 45)) as r:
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
            if not isinstance(val, str) or len(val) < 8:
                continue
            for ctx, sent in _extract_pairs_from_paragraph(val, require_mixed=False):
                if re_latin.search(sent):
                    if len(mix_out) < max_mixed:
                        mix_out.append((ctx, sent))
                else:
                    if len(zh_out) < max_zh:
                        zh_out.append((ctx, sent))
                if len(zh_out) >= max_zh and len(mix_out) >= max_mixed:
                    return zh_out, mix_out
    return zh_out, mix_out


def build_v2(
    total: int,
    out_dir: Path,
    cache_dir: Path,
    benchmark_paths: List[Path],
    workers: int = 8,
    seed: int = 2026,
) -> None:
    global _WORKER_LEAK
    t0_all = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    leak_filter = DualLeakFilter(benchmark_paths)
    self_audit = leak_filter.audit_self(benchmark_paths)
    print("[Stage0-v2] Dual anti-leakage self-audit:", json.dumps(self_audit, ensure_ascii=False), flush=True)

    # Target unique sentence quotas (ZERO repeated templates!)
    # Pure ZH ~52%, Organic Mixed (2 views each!) ~26%, Pure EN ~12%, Real Code/CLI ~8%, Tiny targeted collision/guard ~2%
    raw_items: List[Tuple[str, str, str]] = []  # (pool_name, ctx, target)
    seen_target_cnt: Counter = Counter()

    def add_unique(pool: str, pairs: List[Tuple[str, str]], max_dup: int = 1):
        added = 0
        for ctx, tgt in pairs:
            key = soft_compact(tgt)
            if not key or seen_target_cnt[key] >= max_dup:
                continue
            seen_target_cnt[key] += 1
            raw_items.append((pool, ctx, tgt))
            added += 1
        return added

    zh_quota = int(total * 0.50)
    mix_quota_unique = int(total * 0.14)  # each organic mixed sentence gets 2 distinct keystroke views -> ~28% of train!
    en_quota = int(total * 0.12)
    code_quota = int(total * 0.08)

    sources_plan = [
        ("wiki_cn", "pleisto/wikipedia-cn-20230720-filtered", "wikipedia-cn-20230720-filtered.json", ("completion",), int(zh_quota * 0.25), int(mix_quota_unique * 0.15), True),
        ("firefly_zh", "YeungNLP/firefly-train-1.1M", "firefly-train-1.1M.jsonl", ("input", "target"), int(zh_quota * 0.30), int(mix_quota_unique * 0.20), False),
        ("belle_05m", "BelleGroup/train_0.5M_CN", "Belle_open_source_0.5M.json", ("instruction", "output"), int(zh_quota * 0.20), int(mix_quota_unique * 0.25), False),
        ("belle_1m", "BelleGroup/train_1M_CN", "Belle_open_source_1M.json", ("instruction", "output"), int(zh_quota * 0.15), int(mix_quota_unique * 0.25), False),
        ("mxode_qa", "Mxode/Chinese-Instruct", "Chinese-QA-AFAF/Chinese-QA-AFAF.jsonl", ("prompt", "response"), int(zh_quota * 0.06), int(mix_quota_unique * 0.08), False),
        ("mxode_r1", "Mxode/Chinese-Instruct", "chinese-reasoning-distil/train-1.jsonl", ("prompt", "response"), int(zh_quota * 0.04), int(mix_quota_unique * 0.07), False),
    ]

    organic_mixed_buffer: List[Tuple[str, str]] = []
    for name, repo, fn, fields, q_zh, q_mix, is_arr in sources_plan:
        t0 = time.perf_counter()
        try:
            zh_p, mix_p = _stream_single_pass_zh_and_mixed(repo, fn, fields, q_zh, q_mix, cache_dir, is_json_array=is_arr)
            n1 = add_unique("pure_zh", zh_p, max_dup=1)
            n2 = add_unique("organic_mixed", mix_p, max_dup=1)
            organic_mixed_buffer.extend(mix_p)
            print(f"  - {name:12s}: pure_zh={n1:>8,}, organic_mixed={n2:>7,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  ! WARN {name}: {e}", flush=True)

    # Give organic mixed sentences a SECOND distinct keystroke view (e.g., glued + lowercase vs spaced + cased) — still <= 2 occurrences!
    n2_extra = add_unique("organic_mixed", organic_mixed_buffer, max_dup=2)
    print(f"  - organic_mixed 2nd keystroke view: +{n2_extra:,}", flush=True)

    # Pure English (Alpaca + WikiText)
    t0 = time.perf_counter()
    en_got = 0
    for repo, fn, fields, q in [
        ("tatsu-lab/alpaca", "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet", ("instruction", "output"), int(en_quota * 0.65)),
        ("wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", ("text",), int(en_quota * 0.35)),
    ]:
        try:
            en_p = list(stream_hf_parquet_en(repo, fn, fields, q, cache_dir=cache_dir))
            en_got += add_unique("pure_en", en_p, max_dup=1)
        except Exception as e:
            print(f"  ! WARN en {repo}: {e}", flush=True)
    print(f"  - pure_en total: {en_got:>8,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Real Python code + diverse synthetic CLI/paths
    t0 = time.perf_counter()
    py_code = list(stream_hf_parquet_code("iamtarun/python_code_instructions_18k_alpaca", "data/train-00000-of-00001-8b6e212f3e1ece96.parquet", "output", int(code_quota * 0.70), cache_dir=cache_dir))
    n_py = add_unique("code_cli", py_code, max_dup=1)
    syn_cli, syn_guard = generate_cli_and_anti_hallucination_samples(int(code_quota * 0.30), 200, rng)
    n_cli = add_unique("code_cli", syn_cli, max_dup=1)
    n_guard = add_unique("anti_hallucination", syn_guard, max_dup=2)
    # Tiny, non-overfitting contextual collision slice (max 2x per unique sentence!)
    coll = generate_contextual_collision_samples(400, rng)
    n_coll = add_unique("contextual_collision", coll, max_dup=2)
    print(f"  - code={n_py:,}, cli={n_cli:,}, guard={n_guard:,}, collision={n_coll:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"[Stage0-v2] Total unique pre-synth items = {len(raw_items):,}. Synthesizing with {workers} workers...", flush=True)
    t_syn = time.perf_counter()
    _WORKER_LEAK = leak_filter
    chunk_size = max(1000, len(raw_items) // (workers * 4))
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

    print(f"[Stage0-v2] Synthesis done in {time.perf_counter()-t_syn:.1f}s -> {len(records):,} clean records (leak dropped={total_leak_dropped:,})", flush=True)

    rng.shuffle(records)
    n_val = min(20000, max(2000, int(len(records) * 0.02)))
    val_records = records[:n_val]
    train_records = records[n_val:]

    for path, subset in ((out_dir / "train.jsonl", train_records), (out_dir / "inner_val.jsonl", val_records)):
        with path.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build Cased Encoder + Cased Hybrid Decoder tokenizers on TRAIN split
    tok_dir = out_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    enc_tok = EncoderTokenizer.build((r["context"] + r["input"] + r["target"] for r in train_records), max_cjk=7000)
    enc_tok.save(tok_dir / "encoder_vocab.json")
    dec_tok = DecoderTokenizer.build((r["target"] for r in train_records), tok_dir, max_cjk=7000, en_bpe_size=5000)

    az_enc = all(c in enc_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    az_dec = all(c in dec_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert az_enc and az_dec
    rt_ok = sum(1 for r in val_records[:200] if dec_tok.decode(dec_tok.encode(r["target"])) == r["target"])

    report = {
        "total_generated": len(records),
        "train_count": len(train_records),
        "inner_val_count": len(val_records),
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
    (out_dir / "stage0_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== STAGE 0 v2 COMPLETE ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=1600000)
    ap.add_argument("--out-dir", type=str, default="data_v2_clean")
    ap.add_argument("--cache-dir", type=str, default="raw_cache")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--b150", type=str, default="benchmarks/benchmark_corpus_150.json")
    ap.add_argument("--b500", type=str, default="benchmarks/benchmark_corpus_500_v2.json")
    args = ap.parse_args()
    build_v2(args.total, Path(args.out_dir), Path(args.cache_dir), [Path(args.b150), Path(args.b500)], workers=args.workers)


if __name__ == "__main__":
    main()
