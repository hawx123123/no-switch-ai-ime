# -*- coding: utf-8 -*-
"""Comprehensive Local Pure-CPU Blind Evaluation of v8 (Lattice-Guided 45M + Rime Wanxiang + Octagram):
  1. benchmark_corpus_500_v2.json (ALL 500 cases, exact category breakdown + OverSin + Halluc + P50/P95 + RAM)
  2. unimetype_eval/kit/dev_zh_en_100.jsonl (ALL 100 cases, official strict & relaxed scoring + category breakdown)
  3. compose-test-3871.jsonl (ALL 3,871 cases, exact 8-bucket breakdown: zh/mixed x typo0/1 x hard0/1, Top-1 & Top-5)
Also tests v8 WITHOUT Rime draft (fallback mode) on 500-set to verify standalone resilience!
"""
from __future__ import annotations
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import psutil

from common.case_postproc import normalize_mixed_proper_nouns as postprocess_proper_case
from common.norm_eval import is_hallucination, is_soft_match, is_soft_match_no_case
from common.rime_octagram import RimeOctagramEngine
from infer.engine_v3 import EngineV3

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT.parent


def eval_500(eng: EngineV3, tag: str, use_case_post: bool = True) -> Dict:
    c500_raw = json.loads((BASE_DIR / "benchmark_corpus_500_v2.json").read_text(encoding="utf-8"))
    cases = c500_raw["cases"] if isinstance(c500_raw, dict) and "cases" in c500_raw else c500_raw
    ok1 = ok_nc = ok5 = oversin = halluc = 0
    by_cat = defaultdict(lambda: [0, 0, 0])  # [top1, top5, n]
    lats = []
    t0 = time.perf_counter()

    for x in cases:
        inp = x["input"]
        ctx = x.get("context", "")
        cat = str(x.get("category", "unk"))
        exps = x["expected"] if isinstance(x["expected"], list) else [x["expected"]]

        res = eng.predict(inp, context=ctx, beam_size=4, use_cache=False)
        lats.append(float(res["latency_ms"]))
        cands = list(res["candidates"])
        if use_case_post:
            cands = [postprocess_proper_case(c, inp) for c in cands]
        pred = cands[0] if cands else inp

        h1 = any(is_soft_match(pred, e) for e in exps)
        hnc = any(is_soft_match_no_case(pred, e) for e in exps)
        h5 = any(any(is_soft_match(c, e) for e in exps) for c in cands[:5])

        ok1 += int(h1)
        ok_nc += int(hnc)
        ok5 += int(h5)
        by_cat[cat][0] += int(h1)
        by_cat[cat][1] += int(h5)
        by_cat[cat][2] += 1

        if "04" in cat and any("\u4e00" <= ch <= "\u9fff" for ch in pred):
            oversin += 1
        if is_hallucination(inp, pred):
            halluc += 1

    n = len(cases)
    print(f"\n================ [1] 500-SET BLIND EVAL: {tag} (n={n}, {time.perf_counter()-t0:.1f}s) ================", flush=True)
    print(
        f"  Top-1={ok1}/{n} ({ok1/n*100:.2f}%) | NoCase={ok_nc}/{n} ({ok_nc/n*100:.2f}%) | "
        f"Top-5={ok5}/{n} ({ok5/n*100:.2f}%) | OverSin={oversin} | Halluc={halluc}",
        flush=True,
    )
    print(f"  Latency: P50={np.median(lats):.1f}ms | P95={np.percentile(lats, 95):.1f}ms", flush=True)
    for cat in sorted(by_cat):
        c1, c5, cn = by_cat[cat]
        print(f"    {cat:28s}: Top-1={c1:3d}/{cn:3d} ({c1/cn*100:5.1f}%) | Top-5={c5:3d}/{cn:3d} ({c5/cn*100:5.1f}%)", flush=True)
    return {
        "top1": round(ok1 / n * 100, 2),
        "nocase": round(ok_nc / n * 100, 2),
        "top5": round(ok5 / n * 100, 2),
        "oversin": oversin,
        "halluc": halluc,
        "p50_ms": round(float(np.median(lats)), 1),
        "p95_ms": round(float(np.percentile(lats, 95)), 1),
        "by_cat": {k: {"t1": v[0], "t5": v[1], "n": v[2]} for k, v in sorted(by_cat.items())},
    }


def eval_unimetype_100(eng: EngineV3, tag: str) -> Dict:
    """Runs official UnimeType dev_zh_en_100.jsonl (100 cases, exact same logic as eval_zh_en.py)."""
    uni_path = BASE_DIR / "unimetype_eval" / "kit" / "dev_zh_en_100.jsonl"
    items = [json.loads(l) for l in uni_path.open("r", encoding="utf-8") if l.strip()]

    # Re-use UnimeType's exact normalizers if available
    def norm_relaxed(s: str) -> str:
        s = s.strip().lower()
        s = re.sub(r"[\s，。！？、；：,.!?;:'\"“”‘’（）()《》【】\[\]\-—…·]+", "", s)
        return s

    strict_ok = relaxed_ok = 0
    by_cat = defaultdict(lambda: [0, 0, 0])  # [strict, relaxed, n]
    lats = []
    t0 = time.perf_counter()

    for x in items:
        cat = x.get("category", "unk")
        op = x.get("operation", "convert")
        inp = x.get("input", "")
        ctx = x.get("left_context", "")
        accepted = x.get("accepted_outputs", [])

        if op == "reconvert":
            # Reconvert: pass pinyin or source span if present; matches our v6/v7 shell wrapper
            src_py = x.get("pinyin") or inp
            res = eng.predict(src_py, context=ctx, beam_size=4, use_cache=False)
            pred = postprocess_proper_case(res["pred"], src_py)
            lats.append(float(res["latency_ms"]))
        else:
            res = eng.predict(inp, context=ctx, beam_size=4, use_cache=False)
            pred = postprocess_proper_case(res["pred"], inp)
            lats.append(float(res["latency_ms"]))

        s_hit = any(pred.strip() == a.strip() for a in accepted)
        r_hit = any(norm_relaxed(pred) == norm_relaxed(a) for a in accepted)
        strict_ok += int(s_hit)
        relaxed_ok += int(r_hit)
        by_cat[cat][0] += int(s_hit)
        by_cat[cat][1] += int(r_hit)
        by_cat[cat][2] += 1

    n = len(items)
    print(f"\n================ [2] UNIMETYPE dev_zh_en_100: {tag} (n={n}, {time.perf_counter()-t0:.1f}s) ================", flush=True)
    print(f"  Strict={strict_ok}/{n} ({strict_ok/n*100:.1f}%) | Relaxed={relaxed_ok}/{n} ({relaxed_ok/n*100:.1f}%) | P50={np.median(lats):.1f}ms P95={np.percentile(lats,95):.1f}ms", flush=True)
    for cat in sorted(by_cat):
        s, r, cn = by_cat[cat]
        print(f"    {cat:28s}: Relaxed={r:2d}/{cn:2d} ({r/cn*100:5.1f}%) | Strict={s:2d}/{cn:2d}", flush=True)
    return {
        "strict": strict_ok,
        "relaxed": relaxed_ok,
        "p50_ms": round(float(np.median(lats)), 1),
        "p95_ms": round(float(np.percentile(lats, 95)), 1),
        "by_cat": {k: {"strict": v[0], "relaxed": v[1], "n": v[2]} for k, v in sorted(by_cat.items())},
    }


def eval_compose_3871(eng: EngineV3, tag: str) -> Dict:
    rows = [json.loads(l) for l in open(BASE_DIR / "compose-test-3871.jsonl", encoding="utf-8") if l.strip()]
    buckets = defaultdict(lambda: [0, 0, 0])  # [t1, t5, n]
    ok1 = ok5 = 0
    lats = []
    t0 = time.perf_counter()

    for idx, r in enumerate(rows, 1):
        inp = r["input"]
        ctx = r.get("context", "")
        exps = r["expected"] if isinstance(r["expected"], list) else [r["expected"]]
        bkey = f"{r.get('type','zh')}_typo{1 if r.get('typos') else 0}_hard{1 if r.get('hard') else 0}"

        res = eng.predict(inp, context=ctx, beam_size=4, use_cache=False)
        lats.append(float(res["latency_ms"]))
        cands = [postprocess_proper_case(c, inp) for c in res["candidates"]]
        pred = cands[0] if cands else inp

        h1 = any(is_soft_match(pred, e) for e in exps)
        h5 = any(any(is_soft_match(c, e) for e in exps) for c in cands[:5])
        ok1 += int(h1)
        ok5 += int(h5)
        buckets[bkey][0] += int(h1)
        buckets[bkey][1] += int(h5)
        buckets[bkey][2] += 1

        if idx % 500 == 0 or idx == len(rows):
            dt = time.perf_counter() - t0
            print(
                f"  [3871 progress] {idx:4d}/{len(rows)} | T1={ok1/idx*100:5.2f}% T5={ok5/idx*100:5.2f}% | "
                f"P50={np.median(lats):.1f}ms | elapsed={dt:.1f}s",
                flush=True,
            )

    n = len(rows)
    print(f"\n================ [3] FULL compose-test-3871: {tag} (n={n}, {time.perf_counter()-t0:.1f}s) ================", flush=True)
    print(f"  OVERALL Top-1={ok1}/{n} ({ok1/n*100:.2f}%) | Top-5={ok5}/{n} ({ok5/n*100:.2f}%) | P50={np.median(lats):.1f}ms P95={np.percentile(lats,95):.1f}ms", flush=True)
    for bk in sorted(buckets):
        c1, c5, cn = buckets[bk]
        print(f"    {bk:22s}: Top-1={c1:3d}/{cn:3d} ({c1/cn*100:5.2f}%) | Top-5={c5:3d}/{cn:3d} ({c5/cn*100:5.2f}%)", flush=True)
    return {
        "top1": round(ok1 / n * 100, 2),
        "top5": round(ok5 / n * 100, 2),
        "p50_ms": round(float(np.median(lats)), 1),
        "p95_ms": round(float(np.percentile(lats, 95)), 1),
        "buckets": {k: {"t1": v[0], "t5": v[1], "n": v[2], "t1_pct": round(v[0] / v[2] * 100, 2)} for k, v in sorted(buckets.items())},
    }


def main():
    dll = (ROOT / "raw_cache" / "rime_lmdg" / "librime_bin" / "dist" / "lib" / "rime.dll").resolve()
    ws = (ROOT / "raw_cache" / "rime_lmdg" / "wanxiang_ws").resolve()

    proc = psutil.Process(os.getpid())
    rime = RimeOctagramEngine(dll, ws, schema_id="wx_clean", min_log_level=2)
    eng = EngineV3(ROOT / "onnx_v8_prod", num_threads=4, beam_size=4, rime_engine=rime)
    mi = proc.memory_full_info()
    print(f"[Init v8 + Rime] RSS={mi.rss/1024/1024:.1f} MB | Private USS={mi.uss/1024/1024:.1f} MB | VRAM=0 MB", flush=True)

    res_all = {}
    res_all["500_set"] = eval_500(eng, "v8 Lattice-Guided 45M + Rime Wanxiang")
    res_all["unimetype_100"] = eval_unimetype_100(eng, "v8 Lattice-Guided 45M + Rime Wanxiang")
    res_all["compose_3871"] = eval_compose_3871(eng, "v8 Lattice-Guided 45M + Rime Wanxiang")

    mi2 = proc.memory_full_info()
    res_all["ram"] = {
        "rss_mb": round(mi2.rss / 1024 / 1024, 1),
        "uss_mb": round(mi2.uss / 1024 / 1024, 1),
        "vram_mb": 0.0,
    }
    print(f"\n[Final RAM] RSS={res_all['ram']['rss_mb']} MB | Private USS={res_all['ram']['uss_mb']} MB | VRAM=0 MB", flush=True)

    # Also test v8 standalone (draft disabled) on 500-set as ablation!
    eng.rime_engine = None
    res_all["500_set_no_rime_ablation"] = eval_500(eng, "v8 Ablation (NO Rime draft)")

    out_path = ROOT / "eval_v8_prod_report.json"
    out_path.write_text(json.dumps(res_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Saved] {out_path}", flush=True)
    rime.close()


if __name__ == "__main__":
    main()
