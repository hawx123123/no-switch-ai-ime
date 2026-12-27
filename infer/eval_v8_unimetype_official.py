# -*- coding: utf-8 -*-
"""Official UnimeType dev_zh_en_100.jsonl scorer for v8 (exact parity with v6_with_shell / v7_with_shell)
+ Warm 500-set latency check."""
from __future__ import annotations
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common.case_postproc import normalize_mixed_proper_nouns
from common.rime_octagram import RimeOctagramEngine
from infer.engine_v3 import EngineV3

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT.parent


def preprocess_with_lexicon(raw_input: str, lexicon) -> str:
    """Whole-token user-lexicon substitution matching v6/v7 shell (never triggers on split `qing he`!)."""
    if not lexicon or not raw_input:
        return raw_input
    entries = lexicon.get("entries", []) if isinstance(lexicon, dict) else lexicon
    out = raw_input
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        pref = entry.get("preferred") or ""
        surfaces = entry.get("surface") or []
        if not pref or not surfaces:
            continue
        for surf in surfaces:
            if not surf:
                continue
            # Match ONLY exact whole token (case-insensitive) so `qing he` does NOT match `qinghe`!
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(surf)}(?![A-Za-z0-9])", re.IGNORECASE)
            if pat.search(out):
                out = pat.sub(pref, out)
    return out


def main():
    dll = (ROOT / "raw_cache" / "rime_lmdg" / "librime_bin" / "dist" / "lib" / "rime.dll").resolve()
    ws = (ROOT / "raw_cache" / "rime_lmdg" / "wanxiang_ws").resolve()
    rime = RimeOctagramEngine(dll, ws, schema_id="wx_clean", min_log_level=2)
    eng = EngineV3(ROOT / "onnx_v8_prod", num_threads=4, beam_size=5, rime_engine=rime, rime_pure_zh_bonus=3.5)

    # Warmup Rime mmap + ORT thoroughly
    for w in ["wo ming tian zao shang fei xi an chu chai", "bang wo ba zhe duan json ge shi hua", "git status"]:
        eng.predict(w, beam_size=4, use_cache=False)

    ds_path = BASE_DIR / "unimetype_eval" / "kit" / "dev_zh_en_100.jsonl"
    cases = [json.loads(l) for l in ds_path.open("r", encoding="utf-8") if l.strip()]

    preds_raw = []
    preds_shell = []
    lats = []
    for c in cases:
        inp = c["input"]
        ctx = c.get("context", "") or ""
        op = c.get("operation", "convert")
        rejected = set(c.get("rejected_outputs") or [])
        lex = c.get("lexicon")

        t0 = time.perf_counter()
        res = eng.predict(inp, context=ctx, beam_size=5, use_cache=False)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        lats.append(ms)

        cands = [normalize_mixed_proper_nouns(x, inp) for x in res["candidates"]]
        raw_out = cands[0] if cands else inp
        preds_raw.append({"id": c["id"], "output": raw_out, "elapsed_ms": ms})

        # Shell: whole-token lexicon pre-sub + reconvert cycling
        if lex:
            lex_inp = preprocess_with_lexicon(inp, lex)
            if lex_inp != inp:
                res_sh = eng.predict(lex_inp, context=ctx, beam_size=5, use_cache=False)
                cands_sh = [normalize_mixed_proper_nouns(x, lex_inp) for x in res_sh["candidates"]]
                shell_out = cands_sh[0] if cands_sh else lex_inp
            else:
                shell_out = raw_out
        else:
            shell_out = raw_out

        if op == "reconvert" and rejected:
            for cand in cands:
                if cand.strip() not in rejected:
                    shell_out = cand
                    break
        preds_shell.append({"id": c["id"], "output": shell_out, "elapsed_ms": ms})

    rep_dir = ROOT / "unimetype_reports"
    rep_dir.mkdir(exist_ok=True)
    raw_f = rep_dir / "preds_v8_synergy_raw.jsonl"
    sh_f = rep_dir / "preds_v8_synergy_with_shell.jsonl"
    raw_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds_raw) + "\n", encoding="utf-8")
    sh_f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds_shell) + "\n", encoding="utf-8")

    eval_py = BASE_DIR / "unimetype_eval" / "kit" / "eval_zh_en.py"
    for label, pf, rf in [
        ("v8_synergy_raw", raw_f, rep_dir / "report_v8_synergy_raw.json"),
        ("v8_synergy_with_shell", sh_f, rep_dir / "report_v8_synergy_with_shell.json"),
    ]:
        print(f"\n================ OFFICIAL eval_zh_en.py: {label} ================", flush=True)
        subprocess.run(
            [sys.executable, str(eval_py), "--score", str(pf), "--model", label, "--save", str(rf)],
            check=True,
        )

    print(f"\n[UnimeType Warm Latency] P50={np.median(lats):.1f} ms | P95={np.percentile(lats,95):.1f} ms", flush=True)
    rime.close()


if __name__ == "__main__":
    main()
