# -*- coding: utf-8 -*-
"""Stage 0 v3 Local Low-RAM Streaming Data Factory (100% Domestic ModelScope + Local Cached EN/Code).
Designed for 8GB RAM Windows laptops (Peak RAM < 1.2 GB, ¥0 GPU cost!):
- Downloads ONLY from ModelScope (Alibaba Cloud domestic CDN — zero hf.co/xethub timeouts!)
  + reuses already-cached Alpaca-EN, WikiText-103, and Python code parquets in raw_cache/.
- Combines rich modern colloquial Chinese & real Chinese-English mixed corpora:
    1. OmniData/Zhihu-KOL (Zhihu real colloquial + tech/life/gaming prose!)
    2. AI-ModelScope/COIG-CQIA (curated Zhihu/Douban/Xiaohongshu/Wiki QA!)
    3. AI-ModelScope/Slim-LCCC-zh (everyday Chinese dialogue!)
    4. AI-ModelScope/generated_chat_0.4M (multi-turn casual Chinese chat!)
    5. AI-ModelScope/train_1M_CN (BELLE 1M Chinese + tech mixed!)
    6. wyj123456/firefly (Firefly 1.1M diverse Chinese!)
    7. Local cached Alpaca-EN + WikiText-103 + Python Code + diverse CLI/guard!
- Organically mines REAL sentences containing high-collision tokens (AI/GUI/BI/PR/CI/ban/pin/run/fan/can/die/he/she/man/go/sun/me/bin/no)
  and gives them up to 3 distinct keystroke views — ZERO repeated hardcoded templates!
- Uses 8-byte blake2b hashes for O(1) low-RAM dedup and bucketed disk shuffle (zero RAM spikes).
- Strict DualLeakFilter against BOTH benchmark_corpus_150.json and benchmark_corpus_500_v2.json!
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import pyarrow.parquet as pq
from modelscope.hub.file_download import dataset_file_download

from common.leak_filter import DualLeakFilter
from common.norm_eval import format_target_spacing, soft_compact
from common.tokenizers import DecoderTokenizer, EncoderTokenizer
from data_factory.sources import _clean_en_sent, _extract_pairs_from_paragraph
from data_factory.synthesize import (
    generate_cli_and_anti_hallucination_samples,
    generate_contextual_collision_samples,
    synthesize_keystroke_input,
)

_RE_LATIN = re.compile(r"[A-Za-z]{2,}")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\uFFFD]|```|http[s]?://\S{60,}")
_RE_COLLISION_EN = re.compile(
    r"\b(?:AI|GUI|BI|PR|CI|CD|UI|UX|ban|pin|run|fan|can|CAN|die|go|Go|he|she|man|sun|me|bin|no|No\.1|OKR|KPI|DDL|WFH|FYI|LGTM|PDF|PPT|API|SQL|iOS|Android|GitHub|WeChat|Figma|Zoom|Teams|Discord|Python|PyTorch|Docker|MacBook|iPhone|iPad|Type-C|USB-C)\b"
)

_W_LEAK: DualLeakFilter | None = None


def _init_worker(bench_paths: List[str]):
    global _W_LEAK
    import jieba
    jieba.setLogLevel(20)
    _W_LEAK = DualLeakFilter(bench_paths)


def _synth_batch_worker(args_tuple):
    batch_id, items, seed = args_tuple
    rng = random.Random(seed + batch_id * 10007)
    lines: List[str] = []
    src_cnt: Counter = Counter()
    mode_cnt: Counter = Counter()
    dropped = 0

    for pool_name, ctx, raw_target in items:
        is_verbatim = pool_name in ("pure_en", "code_cli")
        target = raw_target.strip() if is_verbatim else format_target_spacing(raw_target)
        if not target or len(target) > 125 or len(target) < 2:
            continue
        if _W_LEAK is not None and _W_LEAK.is_leak(target):
            dropped += 1
            continue
        if pool_name != "contextual_collision" and rng.random() > 0.45:
            ctx = ""
        raw_input, mode = synthesize_keystroke_input(
            target,
            rng,
            pure_verbatim=is_verbatim,
            keep_en_exact_case=(pool_name in ("organic_mixed", "organic_collision") and rng.random() < 0.30),
        )
        if not raw_input or len(raw_input) > 180:
            continue
        if _W_LEAK is not None and _W_LEAK.is_leak(raw_input):
            dropped += 1
            continue
        rec = {
            "source": pool_name,
            "mode": mode,
            "context": ctx[-40:] if ctx else "",
            "input": raw_input,
            "target": target,
        }
        lines.append(json.dumps(rec, ensure_ascii=False))
        src_cnt[pool_name] += 1
        mode_cnt[mode] += 1

    return lines, dict(src_cnt), dict(mode_cnt), dropped


def _hash8(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()


def _ms_get(repo: str, file_path: str, cache_dir: Path) -> Path:
    local_dir = cache_dir / "ms_downloads" / repo.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)
    p = dataset_file_download(dataset_id=repo, file_path=file_path, local_dir=str(local_dir))
    return Path(p)


def _iter_parquet_zh_mixed(parquet_path: Path, max_zh: int, max_mix: int) -> Iterator[Tuple[str, str, str]]:
    pf = pq.ParquetFile(parquet_path)
    str_cols = [
        f.name
        for f in pf.schema_arrow
        if str(f.type) in ("string", "large_string", "utf8", "large_utf8")
        and f.name.lower() not in ("id", "url", "source", "metadata", "domain", "language", "lang")
    ]
    n_zh = n_mix = 0
    for rg in range(pf.num_row_groups):
        if n_zh >= max_zh and n_mix >= max_mix:
            break
        tbl = pf.read_row_group(rg, columns=str_cols)
        for cname in str_cols:
            for item in tbl[cname]:
                val = item.as_py()
                if not isinstance(val, str) or len(val) < 10:
                    continue
                for ctx, sent in _extract_pairs_from_paragraph(val, require_mixed=False):
                    if _RE_LATIN.search(sent):
                        if n_mix < max_mix:
                            n_mix += 1
                            yield ("organic_mixed", ctx, sent)
                    else:
                        if n_zh < max_zh:
                            n_zh += 1
                            yield ("pure_zh", ctx, sent)
                    if n_zh >= max_zh and n_mix >= max_mix:
                        return


def _iter_jsonl_or_json_zh_mixed(file_path: Path, fields: Tuple[str, ...], max_zh: int, max_mix: int) -> Iterator[Tuple[str, str, str]]:
    n_zh = n_mix = 0

    def iter_objs():
        with file_path.open("r", encoding="utf-8", errors="ignore") as f:
            first = f.read(1)
            f.seek(0)
            if first == "[":
                # JSON array (only used for reasonably sized files like Slim-LCCC or small JSON)
                data = json.load(f)
                for o in data:
                    yield o
            else:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue

    for obj in iter_objs():
        if n_zh >= max_zh and n_mix >= max_mix:
            break
        if isinstance(obj, list):
            # Dialogue list of strings
            prev = ""
            for utt in obj:
                if not isinstance(utt, str):
                    continue
                for _, sent in _extract_pairs_from_paragraph(utt, require_mixed=False):
                    if _RE_LATIN.search(sent):
                        if n_mix < max_mix:
                            n_mix += 1
                            yield ("organic_mixed", prev[-40:], sent)
                    else:
                        if n_zh < max_zh:
                            n_zh += 1
                            yield ("pure_zh", prev[-40:], sent)
                    prev = sent[-40:]
            continue
        if not isinstance(obj, dict):
            continue
        for field in fields:
            val = obj.get(field)
            texts: List[str] = []
            if field == "conversations" and isinstance(val, list):
                for m in val:
                    if isinstance(m, dict):
                        t = m.get("value") or m.get("content") or ""
                        if isinstance(t, str) and len(t) >= 6:
                            texts.append(t)
            elif isinstance(val, str) and len(val) >= 8:
                texts.append(val)
            prev_turn = ""
            for txt in texts:
                for ctx, sent in _extract_pairs_from_paragraph(txt, require_mixed=False):
                    use_ctx = ctx if ctx else prev_turn
                    if _RE_LATIN.search(sent):
                        if n_mix < max_mix:
                            n_mix += 1
                            yield ("organic_mixed", use_ctx[-40:], sent)
                    else:
                        if n_zh < max_zh:
                            n_zh += 1
                            yield ("pure_zh", use_ctx[-40:], sent)
                    prev_turn = sent[-40:]
                    if n_zh >= max_zh and n_mix >= max_mix:
                        return


def _iter_local_en_and_code(cache_dir: Path, max_en: int, max_code: int, rng: random.Random) -> Iterator[Tuple[str, str, str]]:
    re_sent_en = re.compile(r"(?<=[.!?])\s+|\n+")
    got_en = 0
    for fn, cols, quota in [
        ("tatsu-lab__alpaca__train-00000-of-00001-a09b74b3ef9c3b56.parquet", ("instruction", "output"), int(max_en * 0.50)),
        ("wikitext__train-00000-of-00002.parquet", ("text",), int(max_en * 0.50)),
    ]:
        p = cache_dir / fn
        if not p.exists():
            continue
        tbl = pq.read_table(p, columns=list(cols))
        c_got = 0
        for col in cols:
            for item in tbl[col]:
                if c_got >= quota:
                    break
                val = item.as_py()
                if not isinstance(val, str) or len(val) < 12:
                    continue
                prev = ""
                for raw in re_sent_en.split(val):
                    s = _clean_en_sent(raw)
                    if not s:
                        prev = ""
                        continue
                    yield ("pure_en", prev[-40:], s)
                    prev = s[-40:]
                    c_got += 1
                    got_en += 1
                    if c_got >= quota:
                        break

    # Local cached Python code
    p_code = cache_dir / "iamtarun__python_code_instructions_18k_alpaca__train-00000-of-00001-8b6e212f3e1ece96.parquet"
    n_py = int(max_code * 0.65)
    got_code = 0
    if p_code.exists():
        tbl = pq.read_table(p_code, columns=["output"])
        for item in tbl["output"]:
            if got_code >= n_py:
                break
            content = item.as_py()
            if not isinstance(content, str):
                continue
            for raw in content.splitlines():
                s = raw.strip()
                if len(s) < 12 or len(s) > 100 or _RE_CJK.search(s) or _RE_BAD.search(s):
                    continue
                if s.startswith(("#", "//", "/*", "*", "'''", '"""')):
                    continue
                if sum(1 for c in s if 0x20 <= ord(c) < 0x7F) / len(s) < 0.99:
                    continue
                if any(k in s for k in ("(", "=", ";", "import ", "def ", "return ", "class ", "if ", "for ")):
                    yield ("code_cli", "", s)
                    got_code += 1
                    if got_code >= n_py:
                        break

    syn_cli, syn_guard = generate_cli_and_anti_hallucination_samples(max(1000, max_code - got_code), 300, rng)
    for c, s in syn_cli:
        yield ("code_cli", c, s)
    for c, s in syn_guard:
        yield ("anti_hallucination", c, s)
    for c, s in generate_contextual_collision_samples(500, rng):
        yield ("contextual_collision", c, s)


def build_local_v3(
    total: int,
    out_dir: Path,
    cache_dir: Path,
    benchmark_paths: List[Path],
    workers: int = 6,
    seed: int = 202612,
) -> None:
    t0_all = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Verify dual anti-leakage filter
    lf = DualLeakFilter(benchmark_paths)
    self_audit = lf.audit_self(benchmark_paths)
    print("[Local-v3] Dual anti-leakage self-audit:", json.dumps(self_audit, ensure_ascii=False), flush=True)
    del lf

    # Compact 8-byte hash dedup map (low RAM!)
    seen_cnt: Dict[bytes, int] = {}
    bucket_dir = out_dir / "_tmp_buckets"
    if bucket_dir.exists():
        shutil.rmtree(bucket_dir)
    bucket_dir.mkdir(parents=True, exist_ok=True)
    num_buckets = 16
    bucket_files = [(bucket_dir / f"b_{i:02d}.jsonl").open("w", encoding="utf-8") for i in range(num_buckets)]

    total_written = 0
    total_dropped = 0
    src_totals: Counter = Counter()
    mode_totals: Counter = Counter()
    batch_buf: List[Tuple[str, str, str]] = []
    batch_seq = 0
    BATCH_FLUSH = 18000

    # Stream source-by-source directly into worker pool -> 16 shuffled buckets on disk!
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=([str(p) for p in benchmark_paths],))
    futures = []

    def drain_futures(block_all: bool = False):
        nonlocal total_written, total_dropped
        keep = []
        for fut in futures:
            if block_all or fut.done():
                lines, sc, mc, dr = fut.result()
                total_dropped += dr
                src_totals.update(sc)
                mode_totals.update(mc)
                for ln in lines:
                    bi = rng.randrange(num_buckets)
                    bucket_files[bi].write(ln + "\n")
                    total_written += 1
            else:
                keep.append(fut)
        futures[:] = keep

    def submit_buf():
        nonlocal batch_seq
        if not batch_buf:
            return
        chunk = list(batch_buf)
        batch_buf.clear()
        futures.append(pool.submit(_synth_batch_worker, (batch_seq, chunk, seed)))
        batch_seq += 1
        if len(futures) >= workers * 2:
            drain_futures(block_all=False)
            while len(futures) >= workers * 2:
                time.sleep(0.1)
                drain_futures(block_all=False)

    def feed(pool_name: str, ctx: str, tgt: str, max_dup: int = 1):
        key = _hash8(soft_compact(tgt))
        cur = seen_cnt.get(key, 0)
        if cur >= max_dup:
            return False
        seen_cnt[key] = cur + 1
        batch_buf.append((pool_name, ctx, tgt))
        if len(batch_buf) >= BATCH_FLUSH:
            submit_buf()
        return True

    zh_q = int(total * 0.56)
    mix_q = int(total * 0.14)  # 2 views -> ~28%!
    en_q = int(total * 0.10)
    code_q = int(total * 0.05)

    # 1. ModelScope Zhihu-KOL (3 parquet shards -> modern colloquial + tech/gaming/life!)
    zhihu_shards = [
        ("zhihu_0", "OmniData/Zhihu-KOL", "data/train-00000-of-00005-a1278ede4e8c5cdb.parquet", int(zh_q * 0.16), int(mix_q * 0.16)),
        ("zhihu_1", "OmniData/Zhihu-KOL", "data/train-00001-of-00005-1fc2da944397e9c2.parquet", int(zh_q * 0.16), int(mix_q * 0.16)),
        ("zhihu_2", "OmniData/Zhihu-KOL", "data/train-00002-of-00005-68ced004a1458143.parquet", int(zh_q * 0.14), int(mix_q * 0.14)),
    ]
    for name, repo, fp, qz, qm in zhihu_shards:
        t0 = time.perf_counter()
        try:
            p = _ms_get(repo, fp, cache_dir)
            c_zh = c_mx = 0
            for pname, ctx, sent in _iter_parquet_zh_mixed(p, qz, qm):
                if pname == "pure_zh":
                    if feed("pure_zh", ctx, sent, max_dup=1):
                        c_zh += 1
                else:
                    if feed("organic_mixed", ctx, sent, max_dup=1):
                        c_mx += 1
                        # 2nd distinct keystroke view for organic mixed
                        feed("organic_mixed", ctx, sent, max_dup=2)
                        if _RE_COLLISION_EN.search(sent):
                            feed("organic_collision", ctx, sent, max_dup=3)
            print(f"  - {name:12s}: pure_zh={c_zh:>8,}, organic_mixed={c_mx:>7,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  ! WARN {name}: {e}", flush=True)

    # 2. ModelScope JSONL/JSON Chinese corpora (COIG-CQIA + Slim-LCCC + generated_chat_0.4M + Belle 1M + Firefly 1.1M)
    ms_jsonl_plan = [
        ("coig_cqia", "AI-ModelScope/COIG-CQIA", "COIG-CQIA-full.jsonl", ("instruction", "input", "output"), int(zh_q * 0.10), int(mix_q * 0.10)),
        ("chat_04m", "AI-ModelScope/generated_chat_0.4M", "generated_chat_0.4M.jsonl", ("instruction", "input", "output", "conversations"), int(zh_q * 0.10), int(mix_q * 0.08)),
        ("belle_1m", "AI-ModelScope/train_1M_CN", "train_1M_CN.jsonl", ("instruction", "input", "output"), int(zh_q * 0.16), int(mix_q * 0.20)),
        ("firefly", "wyj123456/firefly", "firefly-train-1.1M.jsonl", ("input", "target"), int(zh_q * 0.18), int(mix_q * 0.16)),
    ]
    for name, repo, fp, fields, qz, qm in ms_jsonl_plan:
        t0 = time.perf_counter()
        try:
            p = _ms_get(repo, fp, cache_dir)
            c_zh = c_mx = 0
            for pname, ctx, sent in _iter_jsonl_or_json_zh_mixed(p, fields, qz, qm):
                if pname == "pure_zh":
                    if feed("pure_zh", ctx, sent, max_dup=1):
                        c_zh += 1
                else:
                    if feed("organic_mixed", ctx, sent, max_dup=1):
                        c_mx += 1
                        feed("organic_mixed", ctx, sent, max_dup=2)
                        if _RE_COLLISION_EN.search(sent):
                            feed("organic_collision", ctx, sent, max_dup=3)
            print(f"  - {name:12s}: pure_zh={c_zh:>8,}, organic_mixed={c_mx:>7,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"  ! WARN {name}: {e}", flush=True)

    # 3. Local cached pure English + real Python code + diverse CLI/collision/guard
    t0 = time.perf_counter()
    c_en_code = 0
    for pname, ctx, sent in _iter_local_en_and_code(cache_dir, en_q, code_q, rng):
        md = 2 if pname in ("anti_hallucination", "contextual_collision") else 1
        if feed(pname, ctx, sent, max_dup=md):
            c_en_code += 1
    print(f"  - local_en+code: {c_en_code:>8,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    submit_buf()
    drain_futures(block_all=True)
    pool.shutdown(wait=True)
    for bf in bucket_files:
        bf.close()
    seen_cnt.clear()

    print(f"[Local-v3] Synthesized {total_written:,} clean records (leak_dropped={total_dropped:,}) in {time.perf_counter()-t0_all:.1f}s. Shuffling buckets...", flush=True)

    # 4. Low-RAM bucketed shuffle -> train.jsonl / inner_val.jsonl / reranker_mine.jsonl + Cased tokenizers!
    n_val_target = 20000
    n_mine_target = min(100000, max(20000, int(total_written * 0.035)))
    val_per_b = n_val_target // num_buckets
    mine_per_b = n_mine_target // num_buckets

    train_f = (out_dir / "train.jsonl").open("w", encoding="utf-8")
    val_f = (out_dir / "inner_val.jsonl").open("w", encoding="utf-8")
    mine_f = (out_dir / "reranker_mine.jsonl").open("w", encoding="utf-8")

    # Sample up to 600k train targets in RAM for tokenizer building (uses ~60MB RAM!)
    enc_tok_sample: List[str] = []
    dec_tok_sample: List[str] = []
    val_rt_sample: List[str] = []
    n_train = n_val = n_mine = 0

    for bi in range(num_buckets):
        bp = bucket_dir / f"b_{bi:02d}.jsonl"
        lines = bp.read_text(encoding="utf-8").splitlines()
        rng.shuffle(lines)
        v_slice = lines[:val_per_b]
        m_slice = lines[val_per_b : val_per_b + mine_per_b]
        t_slice = lines[val_per_b + mine_per_b :]

        for ln in v_slice:
            val_f.write(ln + "\n")
            n_val += 1
            if len(val_rt_sample) < 200:
                val_rt_sample.append(json.loads(ln)["target"])
        for ln in m_slice:
            mine_f.write(ln + "\n")
            n_mine += 1
        for idx, ln in enumerate(t_slice):
            train_f.write(ln + "\n")
            n_train += 1
            if len(dec_tok_sample) < 600000 and (idx % 4 == 0):
                obj = json.loads(ln)
                enc_tok_sample.append(obj["context"] + obj["input"] + obj["target"])
                dec_tok_sample.append(obj["target"])
        bp.unlink(missing_ok=True)

    train_f.close()
    val_f.close()
    mine_f.close()
    shutil.rmtree(bucket_dir, ignore_errors=True)

    # 5. Build Cased Encoder + Cased Hybrid Decoder Tokenizers
    tok_dir = out_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    enc_tok = EncoderTokenizer.build(enc_tok_sample, max_cjk=7500)
    enc_tok.save(tok_dir / "encoder_vocab.json")
    dec_tok = DecoderTokenizer.build(dec_tok_sample, tok_dir, max_cjk=7500, en_bpe_size=5500)

    az_enc = all(c in enc_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    az_dec = all(c in dec_tok.tok2id for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert az_enc and az_dec
    rt_ok = sum(1 for t in val_rt_sample if dec_tok.decode(dec_tok.encode(t)) == t)

    # Copy already-downloaded minirbt-h256 into out_dir so cloud bundle is 100% self-contained!
    mr_src = cache_dir / "hfl_minirbt_h256"
    if mr_src.exists():
        shutil.copytree(mr_src, out_dir / "hfl_minirbt_h256", dirs_exist_ok=True)

    report = {
        "total_generated": total_written,
        "train_count": n_train,
        "inner_val_count": n_val,
        "reranker_mine_count": n_mine,
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "source_distribution": dict(src_totals),
        "typing_mode_distribution": dict(mode_totals),
        "total_leak_dropped": total_dropped,
        "leak_filter_self_audit": self_audit,
        "tokenizer": {
            "encoder_vocab_size": enc_tok.vocab_size,
            "decoder_vocab_size": dec_tok.vocab_size,
            "encoder_has_all_A_Z": az_enc,
            "decoder_has_all_A_Z": az_dec,
            "decoder_roundtrip_exact": f"{rt_ok}/{len(val_rt_sample)}",
        },
    }
    (out_dir / "stage0_v3_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOCAL STAGE 0 v3 COMPLETE ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=3000000)
    ap.add_argument("--out-dir", type=str, default="data_v3_ready")
    ap.add_argument("--cache-dir", type=str, default="raw_cache")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--b150", type=str, default="../benchmark_corpus_150.json")
    ap.add_argument("--b500", type=str, default="../benchmark_corpus_500_v2.json")
    args = ap.parse_args()
    build_local_v3(args.total, Path(args.out_dir), Path(args.cache_dir), [Path(args.b150), Path(args.b500)], workers=args.workers)


if __name__ == "__main__":
    main()
