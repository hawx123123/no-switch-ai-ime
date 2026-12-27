# -*- coding: utf-8 -*-
"""Clean blind evaluator for Qingjian's zhiyi-compose-test-3871.json (STRICTLY BLIND — NEVER used in training!)."""
from __future__ import annotations
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from common.norm_eval import is_soft_match, is_soft_match_no_case
from infer.engine_v3 import EngineV3


def evaluate_zhiyi(
    onnx_dir: Path,
    zhiyi_path: Path,
    beam: int = 4,
    threads: int = 8,
    max_per_bucket: int = 0,
    out_json: Path | None = None,
) -> Dict[str, object]:
    eng = EngineV3(onnx_dir, num_threads=threads, beam_size=beam, cache_size=0)
    items = [json.loads(ln) for ln in zhiyi_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if max_per_bucket > 0:
        grouped = defaultdict(list)
        for x in items:
            grouped[(x["type"], bool(x["typos"]), bool(x["hard"]))].append(x)
        sub = []
        for k in sorted(grouped.keys()):
            sub.extend(grouped[k][:max_per_bucket])
        items = sub

    t0 = time.perf_counter()
    by_bucket: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "soft_ok": 0, "nocase_ok": 0, "top5_ok": 0})
    lats: List[float] = []
    tot_soft = tot_nc = tot_t5 = 0

    for idx, x in enumerate(items, 1):
        raw = x["input"]
        exps = x["expected"] if isinstance(x["expected"], list) else [x["expected"]]
        res = eng.predict(raw, context="", beam_size=beam, use_cache=False)
        pred = str(res["pred"])
        cands = [str(c) for c in res["candidates"]]
        lats.append(float(res["latency_ms"]))

        s_ok = any(is_soft_match(pred, e) for e in exps)
        nc_ok = any(is_soft_match_no_case(pred, e) for e in exps)
        t5_ok = any(any(is_soft_match(c, e) for e in exps) for c in cands[:5])

        tot_soft += int(s_ok)
        tot_nc += int(nc_ok)
        tot_t5 += int(t5_ok)

        bk = f"{x['type']}_typo{int(bool(x['typos']))}_hard{int(bool(x['hard']))}"
        st = by_bucket[bk]
        st["n"] += 1
        st["soft_ok"] += int(s_ok)
        st["nocase_ok"] += int(nc_ok)
        st["top5_ok"] += int(t5_ok)

        if idx % 500 == 0 or idx == len(items):
            print(f"  [zhiyi] {idx}/{len(items)} soft={tot_soft/idx*100:.2f}% top5={tot_t5/idx*100:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary = {
        "total": len(items),
        "soft_em": round(tot_soft / max(1, len(items)), 4),
        "nocase_em": round(tot_nc / max(1, len(items)), 4),
        "top5_oracle": round(tot_t5 / max(1, len(items)), 4),
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
        "by_bucket": {
            bk: {
                "n": st["n"],
                "soft_em": round(st["soft_ok"] / max(1, st["n"]), 4),
                "nocase_em": round(st["nocase_ok"] / max(1, st["n"]), 4),
                "top5_oracle": round(st["top5_ok"] / max(1, st["n"]), 4),
            }
            for bk, st in sorted(by_bucket.items())
        },
    }
    if out_json:
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", type=str, required=True)
    ap.add_argument("--zhiyi", type=str, required=True)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-per-bucket", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    evaluate_zhiyi(
        Path(args.onnx_dir),
        Path(args.zhiyi),
        beam=args.beam,
        threads=args.threads,
        max_per_bucket=args.max_per_bucket,
        out_json=Path(args.out) if args.out else None,
    )


if __name__ == "__main__":
    main()
