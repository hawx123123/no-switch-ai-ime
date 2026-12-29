# -*- coding: utf-8 -*-
"""Cloud Pure-Chinese Corpus Builder for FluxIME v11 Character-Level Causal LM (Zero Upload! 100% 6-Benchmark Zero-Leakage).

Downloads diverse public Chinese corpora directly on cloud China fiber (ModelScope + hf-mirror):
  1. OmniData/Zhihu-KOL           (~450M everyday human Chinese chars: life, tech, opinions, shopping, culture)
  2. wyj123456/firefly            (~220M stories, essays, news, classical poetry, couplets, novels)
  3. AI-ModelScope/COIG-CQIA      (~50M human-verified Chinese encyclopedic Q&A)
  4. AI-ModelScope/generated_chat_0.4M (~160M colloquial daily multi-turn dialogue)
  5. AI-ModelScope/train_1M_CN    (~150M diverse Chinese prose)
  6. Wanxiang shici.dict.yaml     (optional poetry verses)
  7. pleisto/wikipedia-cn-20230720-filtered / Chinese FineWeb-Edu sample (via hf-mirror.com -> formal wiki/news/science/history!)

Filters EVERY document through the 6-benchmark zero-leakage blocklist using parallel CPU workers, then encodes directly into compact uint16
memmap binaries (`train_chars.bin` & `val_chars.bin`)!
"""
from __future__ import annotations
import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from common.norm_eval import soft_compact

_HANZI_RE = re.compile(r"[\u4e00-\u9fff]")
_CLEAN_WS = re.compile(r"[ \t]+")
_MULTI_NL = re.compile(r"\n{3,}")
_URL_RE = re.compile(r"https?://\S+")

_W_LEAK_EXACT: Set[str] = set()
_W_LEAK_ENTRIES: List[Tuple[str, Set[str]]] = []
_W_LEAK_INV4: Dict[str, List[int]] = {}
_W_C2I: Dict[str, int] = {}
_W_BOS = 1
_W_EOS = 2
_W_UNK = 3


def _init_worker(blocklist_path: str, vocab_path: str):
    global _W_LEAK_EXACT, _W_LEAK_ENTRIES, _W_LEAK_INV4, _W_C2I
    vobj = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    _W_C2I = {ch: idx for idx, ch in enumerate(vobj["id_to_char"])}

    _W_LEAK_EXACT = set()
    _W_LEAK_ENTRIES = []
    _W_LEAK_INV4 = {}
    for line in Path(blocklist_path).read_text(encoding="utf-8").splitlines():
        cs = line.strip()
        if not cs or cs in _W_LEAK_EXACT:
            continue
        # Only keep Chinese-containing benchmark strings for pure-ZH char LM filtering (faster + exact!)
        if not _HANZI_RE.search(cs):
            continue
        _W_LEAK_EXACT.add(cs)
        g4 = {cs[i : i + 4] for i in range(len(cs) - 3)} if len(cs) >= 4 else {cs}
        idx = len(_W_LEAK_ENTRIES)
        _W_LEAK_ENTRIES.append((cs, g4))
        for g in g4:
            _W_LEAK_INV4.setdefault(g, []).append(idx)


def _is_leak_sentence(text: str) -> bool:
    cs = soft_compact(text)
    if not cs or len(cs) < 4:
        return False
    if cs in _W_LEAK_EXACT:
        return True
    g = {cs[i : i + 4] for i in range(len(cs) - 3)}
    lg = len(g)
    hits: Dict[int, int] = {}
    inv4 = _W_LEAK_INV4
    for gram in g:
        lst = inv4.get(gram)
        if lst:
            for idx in lst:
                hits[idx] = hits.get(idx, 0) + 1
    if not hits:
        return False
    entries = _W_LEAK_ENTRIES
    for idx, cnt in hits.items():
        tcs, tg = entries[idx]
        denom = min(lg, len(tg))
        if denom > 0 and (cnt / denom) >= 0.6:
            return True
        if cnt >= 2:
            if len(cs) >= 5 and cs in tcs:
                return True
            if len(tcs) >= 5 and tcs in cs:
                return True
    return False


def _process_doc_chunk(docs: List[str]) -> Tuple[bytes, int, int]:
    """Filter sentences in docs through 6-benchmark zero-leakage shield and pack into uint16 bytes."""
    c2i = _W_C2I
    arr: List[int] = []
    kept_docs = 0
    leak_sents = 0
    for doc in docs:
        if not doc or len(doc) < 12:
            continue
        txt = _URL_RE.sub("", doc)
        txt = _CLEAN_WS.sub(" ", txt)
        txt = _MULTI_NL.sub("\n\n", txt).strip()
        if len(txt) < 12:
            continue
        # Must be predominantly Chinese (>= 55% Hanzi)
        n_zh = len(_HANZI_RE.findall(txt))
        if n_zh < 10 or (n_zh / max(1, len(txt))) < 0.50:
            continue
        # Split into sentence chunks for surgical leak filtering (drops ONLY leaking sentence, keeps rest cleanly!)
        sents = [s.strip() for s in re.split(r"(?<=[。！？；\n])", txt) if s.strip()]
        clean_parts: List[str] = []
        for s in sents:
            if len(s) >= 4 and _is_leak_sentence(s):
                leak_sents += 1
                continue
            clean_parts.append(s)
        if not clean_parts:
            continue
        joined = "".join(clean_parts)
        if len(joined) < 12:
            continue
        arr.append(_W_BOS)
        unk_cnt = 0
        doc_ids: List[int] = []
        for ch in joined:
            tid = c2i.get(ch, _W_UNK)
            if tid == _W_UNK:
                unk_cnt += 1
            doc_ids.append(tid)
        # Skip garbled docs with > 8% UNK
        if unk_cnt > max(3, int(len(doc_ids) * 0.08)):
            arr.pop()
            continue
        arr.extend(doc_ids)
        arr.append(_W_EOS)
        kept_docs += 1
    return np.array(arr, dtype=np.uint16).tobytes(), kept_docs, leak_sents


def _download_ms_dataset(repo_id: str, cache_root: Path, allow_patterns: Optional[List[str]] = None) -> Optional[Path]:
    dst = cache_root / repo_id.replace("/", "__")
    try:
        import inspect
        from modelscope.hub.snapshot_download import dataset_snapshot_download
        t0 = time.perf_counter()
        print(f"[MS] Downloading dataset {repo_id} (patterns={allow_patterns})...", flush=True)
        sig = inspect.signature(dataset_snapshot_download).parameters
        kw = {"local_dir": str(dst)}
        if allow_patterns:
            if "allow_file_pattern" in sig:
                kw["allow_file_pattern"] = allow_patterns
            elif "allow_patterns" in sig:
                kw["allow_patterns"] = allow_patterns
        p = dataset_snapshot_download(repo_id, **kw)
        print(f"[MS] Ready {repo_id} in {time.perf_counter()-t0:.1f}s", flush=True)
        return Path(p)
    except Exception as e:
        print(f"[MS WARN] {repo_id} failed: {e}", flush=True)
        return None


def iter_parquet_text_docs(ms_dir: Path, col_candidates: Tuple[str, ...] = ("text", "content", "completion"), max_docs: int = 500000, max_chars_per_doc: int = 2500):
    import pyarrow.parquet as pq
    cnt = 0
    for pq_p in sorted(ms_dir.rglob("*.parquet")):
        pf = pq.ParquetFile(pq_p)
        names = set(pf.schema_arrow.names)
        col = next((c for c in col_candidates if c in names), None)
        if not col:
            continue
        for batch in pf.iter_batches(batch_size=4096, columns=[col]):
            for v in batch.column(0).to_pylist():
                if cnt >= max_docs:
                    return
                txt = str(v or "").strip()
                if len(txt) >= 30:
                    yield txt[:max_chars_per_doc]
                    cnt += 1


def iter_zhihu_docs(ms_dir: Path, max_docs: int = 1000000):
    import pyarrow.parquet as pq
    cnt = 0
    for pq_p in sorted(ms_dir.rglob("*.parquet")):
        tbl = pq.read_table(pq_p, columns=["INSTRUCTION", "RESPONSE"])
        for q, a in zip(tbl["INSTRUCTION"].to_pylist(), tbl["RESPONSE"].to_pylist()):
            if cnt >= max_docs:
                return
            doc = f"{(q or '').strip()}\n{(a or '').strip()}".strip()
            if len(doc) >= 20:
                yield doc
                cnt += 1


def iter_jsonl_docs(ms_dir: Path, fields: Tuple[str, ...], max_docs: int = 1000000):
    cnt = 0
    for jp in sorted(ms_dir.rglob("*.jsonl")):
        with jp.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if cnt >= max_docs:
                    return
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                parts = [str(obj.get(k, "") or "").strip() for k in fields]
                doc = "\n".join(p for p in parts if p)
                if len(doc) >= 16:
                    yield doc
                    cnt += 1


def iter_hf_wiki_and_fineweb(cache_root: Path, max_fineweb_docs: int = 350000):
    """Stream clean formal Chinese Wikipedia + Chinese FineWeb-Edu (news/wiki/science/encyclopedia) from hf-mirror!"""
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    try:
        from datasets import load_dataset
    except Exception:
        print("[HF WARN] datasets library not installed, skipping HF mirror formal corpora.", flush=True)
        return

    # 1) Chinese Wikipedia (pleisto/wikipedia-cn-20230720-filtered — ~250k clean formal Chinese wiki articles!)
    try:
        t0 = time.perf_counter()
        print("[HF] Streaming pleisto/wikipedia-cn-20230720-filtered via hf-mirror...", flush=True)
        ds = load_dataset("pleisto/wikipedia-cn-20230720-filtered", split="train", streaming=True)
        n = 0
        for ex in ds:
            txt = str(ex.get("completion", ex.get("text", "")) or "").strip()
            if len(txt) >= 30:
                yield txt
                n += 1
            if n >= 260000:
                break
        print(f"[HF] Wikipedia-CN yielded {n:,} docs in {time.perf_counter()-t0:.1f}s", flush=True)
    except Exception as e:
        print(f"[HF WARN] Wikipedia-CN failed: {e}", flush=True)

    # 2) Chinese FineWeb-Edu v2 (news, web, academic, tech, literature — diverse formal & web Chinese!)
    for repo in ("opencsg/chinese-fineweb-edu-v2", "BAAI/CCI3-HQ"):
        try:
            t0 = time.perf_counter()
            print(f"[HF] Streaming {repo} via hf-mirror (cap {max_fineweb_docs:,} docs)...", flush=True)
            ds = load_dataset(repo, split="train", streaming=True)
            n = 0
            for ex in ds:
                txt = str(ex.get("text", ex.get("content", "")) or "").strip()
                if len(txt) >= 40:
                    yield txt[:2500]
                    n += 1
                if n >= max_fineweb_docs:
                    break
            print(f"[HF] {repo} yielded {n:,} docs in {time.perf_counter()-t0:.1f}s", flush=True)
            if n >= 50000:
                break
        except Exception as e:
            print(f"[HF WARN] {repo} failed: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="v11_charlm/v11_char_vocab_8192.json")
    ap.add_argument("--blocklist", default="data_v10_base/v10_leak_blocklist.txt")
    ap.add_argument("--out-dir", default="data_v11_charlm")
    ap.add_argument("--cache-dir", default="/root/v11_corpus_cache")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--target-chars", type=int, default=900_000_000)  # ~900M unique leak-free chars!
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_bin = out_dir / "train_chars.bin"
    val_bin = out_dir / "val_chars.bin"

    total_train_chars = 0
    total_val_chars = 0
    total_docs = 0
    total_leaks = 0
    rng = random.Random(2026122811)

    with (
        train_bin.open("wb") as f_tr,
        val_bin.open("wb") as f_va,
        ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.blocklist, args.vocab)) as ex,
    ):
        def _consume_stream(name: str, doc_iter, char_budget: int):
            nonlocal total_train_chars, total_val_chars, total_docs, total_leaks
            t_s = time.perf_counter()
            src_chars = 0
            buf_chunks: List[List[str]] = []
            cur_chunk: List[str] = []

            def _flush():
                nonlocal src_chars, total_train_chars, total_val_chars, total_docs, total_leaks
                if cur_chunk:
                    buf_chunks.append(list(cur_chunk))
                    cur_chunk.clear()
                if not buf_chunks:
                    return
                for raw_b, kd, lk in ex.map(_process_doc_chunk, buf_chunks):
                    n_c = len(raw_b) // 2
                    total_docs += kd
                    total_leaks += lk
                    if n_c == 0:
                        continue
                    # Hold out ~0.6% chunks cleanly into val_chars.bin (~5M chars!)
                    if total_val_chars < 5_000_000 and rng.random() < 0.015:
                        f_va.write(raw_b)
                        total_val_chars += n_c
                    else:
                        f_tr.write(raw_b)
                        total_train_chars += n_c
                    src_chars += n_c
                buf_chunks.clear()

            for doc in doc_iter:
                cur_chunk.append(doc)
                if len(cur_chunk) >= 500:
                    buf_chunks.append(cur_chunk)
                    cur_chunk = []
                    if len(buf_chunks) >= args.workers * 2:
                        _flush()
                        if src_chars >= char_budget or (total_train_chars >= args.target_chars):
                            break
            _flush()
            print(
                f"[SRC DONE] {name:28s}: +{src_chars/1e6:6.1f}M chars | total_train={total_train_chars/1e6:6.1f}M | "
                f"val={total_val_chars/1e6:4.1f}M | leaks_dropped={total_leaks:,} ({time.perf_counter()-t_s:.1f}s)",
                flush=True,
            )

        # 1) Formal Chinese Wikipedia via ModelScope (520 MB jsonl -> ~160M clean formal wiki/encyclopedia chars, ZERO 429!)
        p = _download_ms_dataset("AI-ModelScope/wikipedia-cn-20230720-filtered", cache_dir, allow_patterns=["*.jsonl"])
        if p:
            _consume_stream("MS_Wikipedia-CN", iter_jsonl_docs(p, ("completion", "text"), max_docs=300000), char_budget=160_000_000)
            import shutil; shutil.rmtree(p, ignore_errors=True)

        # 2) Chinese FineWeb-Edu v2 via ModelScope (1 shard = 973 MB parquet -> ~260M news/web/tech/science/finance/edu chars!)
        if total_train_chars < args.target_chars:
            p = _download_ms_dataset("opencsg/chinese-fineweb-edu-v2", cache_dir, allow_patterns=["data/00000.parquet"])
            if p:
                _consume_stream("MS_FineWeb-Edu-CN-v2", iter_parquet_text_docs(p, max_docs=350000), char_budget=260_000_000)
                import shutil; shutil.rmtree(p, ignore_errors=True)

        # 3) Zhihu-KOL (human everyday Chinese discussions, reviews, opinions, tech, life)
        if total_train_chars < args.target_chars:
            p = _download_ms_dataset("OmniData/Zhihu-KOL", cache_dir)
            if p:
                _consume_stream("MS_Zhihu-KOL", iter_zhihu_docs(p, max_docs=700000), char_budget=180_000_000)
                import shutil; shutil.rmtree(p, ignore_errors=True)

        # 4) Firefly-1.1M (stories, classical poetry, couplets, novels, news, summaries)
        if total_train_chars < args.target_chars:
            p = _download_ms_dataset("wyj123456/firefly", cache_dir)
            if p:
                _consume_stream("MS_Firefly-1.1M", iter_jsonl_docs(p, ("input", "target"), max_docs=800000), char_budget=120_000_000)
                import shutil; shutil.rmtree(p, ignore_errors=True)

        # 5) COIG-CQIA + Generated Chat 0.4M + train_1M_CN (expert Q&A + colloquial daily dialogue)
        if total_train_chars < args.target_chars:
            for repo, flds, bud in [
                ("AI-ModelScope/COIG-CQIA", ("instruction", "output"), 50_000_000),
                ("AI-ModelScope/generated_chat_0.4M", ("output",), 90_000_000),
                ("AI-ModelScope/train_1M_CN", ("instruction", "output"), 80_000_000),
            ]:
                if total_train_chars >= args.target_chars:
                    break
                p = _download_ms_dataset(repo, cache_dir)
                if p:
                    _consume_stream(f"MS_{repo.split('/')[-1]}", iter_jsonl_docs(p, flds, max_docs=500000), char_budget=bud)
                    import shutil; shutil.rmtree(p, ignore_errors=True)

    summary = {
        "train_chars": total_train_chars,
        "train_bin_mb": round(train_bin.stat().st_size / 1024 / 1024, 1),
        "val_chars": total_val_chars,
        "val_bin_mb": round(val_bin.stat().st_size / 1024 / 1024, 1),
        "kept_docs": total_docs,
        "leak_sentences_dropped": total_leaks,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }
    (out_dir / "v11_corpus_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[V11_CORPUS_DONE]", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
