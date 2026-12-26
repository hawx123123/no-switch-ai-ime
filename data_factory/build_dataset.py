# -*- coding: utf-8 -*-
"""Stage 0 Data Factory Builder (CPU-friendly, streaming, dual-benchmark leak-shielded).
Usage:
  Local smoke test (e.g. 20,000 samples, ~30-60s):
    python -m data_factory.build_dataset --total 20000 --out-dir data_smoke
  Cloud full build (e.g. 2,000,000 samples, ~2-4 min):
    python -m data_factory.build_dataset --total 2000000 --out-dir data_2m
"""
from __future__ import annotations
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from common.leak_filter import DualLeakFilter
from common.norm_eval import format_target_spacing, has_cjk, soft_norm
from common.tokenizers import DecoderTokenizer, EncoderTokenizer
from data_factory.sources import (
    PUBLIC_SOURCES,
    stream_hf_json_array_zh,
    stream_hf_jsonl,
    stream_hf_parquet_code,
    stream_hf_parquet_en,
)
from data_factory.synthesize import (
    generate_cli_and_anti_hallucination_samples,
    generate_contextual_collision_samples,
    generate_mixed_enrichment_from_zh,
    generate_novel_brand_copy_samples,
    synthesize_keystroke_input,
)


def _collect_public_pool(target_total: int, cache_dir: Path, rng: random.Random) -> Dict[str, List[Tuple[str, str]]]:
    """Stream balanced public source sentences scaled proportionally to target_total."""
    # Ratios (sum = 1.0):
    #   pure_zh (42%), organic_mixed (18%), enriched_mixed (12%),
    #   pure_en (9%), real_code_and_cli (7%), novel_brand (4%),
    #   contextual_collision (6%), anti_hallucination_guard (2%)
    n_zh = int(target_total * 0.42)
    n_org_mix = int(target_total * 0.18)
    n_enr_mix = int(target_total * 0.12)
    n_en = int(target_total * 0.09)
    n_code = int(target_total * 0.07)
    n_brand = int(target_total * 0.04)
    n_coll = int(target_total * 0.06)
    n_guard = max(200, target_total - (n_zh + n_org_mix + n_enr_mix + n_en + n_code + n_brand + n_coll))

    pools: Dict[str, List[Tuple[str, str]]] = {
        "pure_zh": [],
        "organic_mixed": [],
        "pure_en": [],
        "code_cli": [],
    }

    print(f"[Stage0] Streaming public sources for total={target_total:,} ...")

    # 1. Chinese natural + dialogue + tech QA (Firefly + Belle + Mxode + Wiki-CN)
    zh_sources = [
        ("firefly_zh", int(n_zh * 0.40)),
        ("belle_zh", int(n_zh * 0.30)),
        ("mxode_qa_zh", int(n_zh * 0.20)),
        ("mxode_reason_zh", int(n_zh * 0.10)),
    ]
    # Add Wikipedia-CN when building larger datasets (>= 100k) so smoke stays fast without downloading 500MB JSON
    if target_total >= 100000:
        zh_sources = [
            ("firefly_zh", int(n_zh * 0.30)),
            ("belle_zh", int(n_zh * 0.25)),
            ("mxode_qa_zh", int(n_zh * 0.15)),
            ("mxode_reason_zh", int(n_zh * 0.10)),
            ("wiki_cn", int(n_zh * 0.20)),
        ]

    for key, quota in zh_sources:
        cfg = PUBLIC_SOURCES[key]
        t0 = time.perf_counter()
        try:
            if cfg["kind"] == "jsonl_zh":
                it = stream_hf_jsonl(cfg["repo"], cfg["file"], cfg["fields"], quota, require_mixed=False, cache_dir=cache_dir)
            else:
                it = stream_hf_json_array_zh(cfg["repo"], cfg["file"], cfg["fields"], quota, require_mixed=False, cache_dir=cache_dir)
            got = list(it)
            pools["pure_zh"].extend(got)
            print(f"  - {key:18s}: {len(got):>8,} pairs ({time.perf_counter()-t0:.1f}s)")
        except Exception as e:
            print(f"  ! WARN {key} failed: {e}")

    # 2. Organic mixed Chinese-English sentences (require_mixed=True from Belle + Mxode + Firefly)
    mix_sources = [
        ("belle_zh", int(n_org_mix * 0.45)),
        ("mxode_reason_zh", int(n_org_mix * 0.35)),
        ("firefly_zh", int(n_org_mix * 0.20)),
    ]
    for key, quota in mix_sources:
        cfg = PUBLIC_SOURCES[key]
        t0 = time.perf_counter()
        try:
            got = list(stream_hf_jsonl(cfg["repo"], cfg["file"], cfg["fields"], quota, require_mixed=True, cache_dir=cache_dir))
            pools["organic_mixed"].extend(got)
            print(f"  - {key:18s} [mixed]: {len(got):>8,} pairs ({time.perf_counter()-t0:.1f}s)")
        except Exception as e:
            print(f"  ! WARN {key}[mixed] failed: {e}")

    # 3. Pure English sentences (Alpaca-EN + WikiText-103)
    en_sources = [("alpaca_en", int(n_en * 0.60)), ("wikitext_en", int(n_en * 0.40))]
    for key, quota in en_sources:
        cfg = PUBLIC_SOURCES[key]
        t0 = time.perf_counter()
        try:
            got = list(stream_hf_parquet_en(cfg["repo"], cfg["file"], cfg["fields"], quota, cache_dir=cache_dir))
            pools["pure_en"].extend(got)
            print(f"  - {key:18s} [en]:    {len(got):>8,} pairs ({time.perf_counter()-t0:.1f}s)")
        except Exception as e:
            print(f"  ! WARN {key} failed: {e}")

    # 4. Real open Python code lines (no auth!) + synthetic CLI/path/URL
    n_real_code = int(n_code * 0.55)
    n_syn_cli = n_code - n_real_code
    cfg = PUBLIC_SOURCES["py_code_open"]
    t0 = time.perf_counter()
    try:
        got = list(stream_hf_parquet_code(cfg["repo"], cfg["file"], cfg["field"], n_real_code, cache_dir=cache_dir))
        pools["code_cli"].extend(got)
        print(f"  - {'py_code_open':18s} [code]:  {len(got):>8,} lines ({time.perf_counter()-t0:.1f}s)")
    except Exception as e:
        print(f"  ! WARN py_code_open failed: {e}")

    syn_cli, guard_pairs = generate_cli_and_anti_hallucination_samples(n_syn_cli, n_guard, rng)
    pools["code_cli"].extend(syn_cli)

    # 5. Enriched mixed, novel brand copy, contextual collision, guard
    pools["enriched_mixed"] = generate_mixed_enrichment_from_zh(pools["pure_zh"], n_enr_mix, rng)
    pools["novel_brand"] = generate_novel_brand_copy_samples(n_brand, rng)
    pools["contextual_collision"] = generate_contextual_collision_samples(n_coll, rng)
    pools["anti_hallucination"] = guard_pairs

    return pools


def build_all(
    total: int,
    out_dir: Path,
    cache_dir: Path,
    benchmark_paths: List[Path],
    seed: int = 42,
    val_ratio: float = 0.05,
    max_cjk_vocab: int = 6800,
    en_bpe_size: int = 4500,
) -> None:
    t_start = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Init dual anti-leakage filter
    leak_filter = DualLeakFilter(benchmark_paths)
    self_audit = leak_filter.audit_self(benchmark_paths)
    print("[Stage0] Dual anti-leakage self-audit:", json.dumps(self_audit, ensure_ascii=False))

    # 2. Collect raw source pools
    pools = _collect_public_pool(total, cache_dir, rng)

    # 3. Synthesize keystrokes + apply dual leak filter + collect records
    records: List[Dict[str, str]] = []
    leak_dropped = Counter()
    source_kept = Counter()
    mode_counts = Counter()

    for pool_name, items in pools.items():
        is_verbatim_pool = pool_name in ("pure_en", "code_cli")
        for ctx, raw_target in items:
            target = raw_target.strip() if is_verbatim_pool else format_target_spacing(raw_target)
            if not target or len(target) > 120:
                continue
            # Check leak on target BEFORE synthesis
            if leak_filter.is_leak(target):
                leak_dropped[pool_name] += 1
                continue

            # For organic sentences, we can keep original context ~45% of the time (55% empty so model handles both!)
            if pool_name not in ("contextual_collision",):
                if rng.random() > 0.45:
                    ctx = ""

            raw_input, mode = synthesize_keystroke_input(
                target,
                rng,
                pure_verbatim=is_verbatim_pool,
                keep_en_exact_case=(pool_name == "novel_brand"),
            )
            if not raw_input or len(raw_input) > 180:
                continue
            # Double-check leak on raw_input as well!
            if leak_filter.is_leak(raw_input):
                leak_dropped[pool_name] += 1
                continue

            records.append({
                "source": pool_name,
                "mode": mode,
                "context": ctx[-40:] if ctx else "",
                "input": raw_input,
                "target": target,
            })
            source_kept[pool_name] += 1
            mode_counts[mode] += 1

    rng.shuffle(records)
    n_val = max(500, min(100000, int(len(records) * val_ratio)))
    val_records = records[:n_val]
    train_records = records[n_val:]

    # 4. Write JSONL files
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "inner_val.jsonl"
    for path, subset in ((train_path, train_records), (val_path, val_records)):
        with path.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Build Cased Encoder + Cased Hybrid Decoder tokenizers on TRAIN split only!
    tok_dir = out_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    enc_texts = (r["context"] + r["input"] + r["target"] for r in train_records)
    enc_tok = EncoderTokenizer.build(enc_texts, max_cjk=max_cjk_vocab)
    enc_tok.save(tok_dir / "encoder_vocab.json")

    dec_targets = (r["target"] for r in train_records)
    dec_tok = DecoderTokenizer.build(dec_targets, tok_dir, max_cjk=max_cjk_vocab, en_bpe_size=en_bpe_size)

    # Verify A-Z presence and lossless round-trip on 200 random val samples!
    az_enc = all(c in enc_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    az_dec = all(c in dec_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert az_enc and az_dec, "FATAL: A-Z missing from Cased tokenizer!"

    rt_checked = min(200, len(val_records))
    rt_ok = 0
    for r in val_records[:rt_checked]:
        rec = dec_tok.decode(dec_tok.encode(r["target"]))
        if rec == r["target"]:
            rt_ok += 1

    # 6. Write report + 50-sample human inspection file
    report = {
        "total_generated": len(records),
        "train_count": len(train_records),
        "inner_val_count": len(val_records),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "source_distribution": dict(source_kept),
        "typing_mode_distribution": dict(mode_counts),
        "leak_dropped_by_source": dict(leak_dropped),
        "leak_filter_self_audit": self_audit,
        "tokenizer": {
            "encoder_vocab_size": enc_tok.vocab_size,
            "decoder_vocab_size": dec_tok.vocab_size,
            "encoder_has_all_A_Z": az_enc,
            "decoder_has_all_A_Z": az_dec,
            "decoder_roundtrip_exact": f"{rt_ok}/{rt_checked}",
        },
    }
    (out_dir / "stage0_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sample 50 diverse records across pools for human inspection
    sample_md = [
        f"# 阶段 0 数据工厂抽样验收报告（总计 {len(records):,} 条）\n",
        f"- 训练集：`{len(train_records):,}` 条 | 内部验证集：`{len(val_records):,}` 条 | 耗时：`{report['elapsed_sec']}s`",
        f"- **Cased 词表核验**：Encoder `{enc_tok.vocab_size}`（全 `A-Z`={az_enc}），Decoder `{dec_tok.vocab_size}`（全 `A-Z`={az_dec}，无损回环 `{rt_ok}/{rt_checked}`）",
        f"- **双测试集防泄漏核验**：150 条拦截 `{self_audit.get('benchmark_corpus_150.json', {}).get('exact_caught', 'N/A')}/150`；500 条拦截 `{self_audit.get('benchmark_corpus_500_v2.json', {}).get('exact_caught', 'N/A')}/500`；生成过程中实时拦截丢弃 `{sum(leak_dropped.values())}` 条\n",
        "## 随机 50 条样本人工验收表\n",
        "| # | 来源 | 形态 | 上文 (Context) | 模拟键盘输入 (Input) | 目标输出 (Target) |",
        "|---:|---|---|---|---|---|",
    ]
    inspect_rows: List[Dict[str, str]] = []
    by_src: Dict[str, List[Dict[str, str]]] = {}
    for r in val_records:
        by_src.setdefault(r["source"], []).append(r)
    for src in sorted(by_src.keys()):
        inspect_rows.extend(by_src[src][:7])
    inspect_rows = inspect_rows[:50]
    for i, r in enumerate(inspect_rows, 1):
        esc = lambda s: s.replace("|", r"\|").replace("\n", " ")
        sample_md.append(f"| {i} | `{r['source']}` | `{r['mode']}` | {esc(r['context'])} | `{esc(r['input'])}` | {esc(r['target'])} |")
    (out_dir / "stage0_50_samples.md").write_text("\n".join(sample_md), encoding="utf-8")

    print("\n=== STAGE 0 COMPLETE ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=20000)
    ap.add_argument("--out-dir", type=str, default="data_smoke")
    ap.add_argument("--cache-dir", type=str, default="raw_cache")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--b150", type=str, default="../benchmark_corpus_150.json")
    ap.add_argument("--b500", type=str, default="../benchmark_corpus_500_v2.json")
    args = ap.parse_args()

    build_all(
        total=args.total,
        out_dir=Path(args.out_dir),
        cache_dir=Path(args.cache_dir),
        benchmark_paths=[Path(args.b150), Path(args.b500)],
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
