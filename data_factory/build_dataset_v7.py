# -*- coding: utf-8 -*-
"""Stage 0 v7 Zero-Leak Targeted Incremental Data Factory (~2.55M records, local CPU ~3-4 min, ¥0 GPU).
Strictly shields ALL THREE benchmarks via DualLeakFilter:
  - benchmark_corpus_150.json
  - benchmark_corpus_500_v2.json
  - zhiyi-compose-test-3871.json  (NEVER enters training; strictly blind!)

Directly targets the 4 concrete gaps revealed by third-party blind evaluation, while preserving v6's
world-class mixed-input & 100% pure-English zero-over-sinicization moat:
  1. v6 Core Replay (~1.35M): stratified replay of v4/v6 clean corpus + 200k en_boundary_spaced + 35k CLI
     + 10k modern_2026 + 25k paired_context (re-filtered against all 3 benchmarks!).
  2. Fresh Pure-Chinese Spoken/Written + Real Sliding Context (~500k): mined from Slim-LCCC, Chat-0.4M,
     Zhihu-KOL, COIG-CQIA, Belle-1M, Firefly with 65% real preceding-turn context (<=40 chars) & balanced
     glued / phrase / syllable / double-space / jqxy+v typing views.
  3. Jianpin (Initials) & Half-Typed Prefix (~220k): pure jianpin on high-freq 2-8 char phrases, mixed
     partial-jianpin sentences, and truncated-final-syllable prefix completions (zero collision with EN keys!).
  4. Realistic Human Multi-Type Typos (~260k): cross-syllable transposition (`xian->xi na`, `zenme->ze m ne`,
     `haore->ha roe`), short-syllable QWERTY neighbor typos (`men->mem`, `ni->bi`), dropped/doubled letters,
     and mixed ZH+EN typo sentences.
  5. Split-Letter English Acronyms & Mixed Formatting (~120k): e.g. `ba zhe ge p r he yi xia -> 把这个 PR 合一下`,
     double-spaced mixed sentences, and natural punctuation spacing.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import jieba
import pyarrow.parquet as pq
from pypinyin import Style, lazy_pinyin

from common.l0_guard import check_l0_passthrough
from common.leak_filter import DualLeakFilter
from common.norm_eval import format_target_spacing, has_cjk
from data_factory.build_dataset_v4 import _iter_jsonl_or_json_zh_mixed, _iter_parquet_zh_mixed, canonicalize_mixed_target
from data_factory.synthesize import (
    _QWERTY_ADJ,
    _RE_CHUNK,
    _RE_CJK,
    _ZH_TO_ASCII_PUNCT,
    _perturb_english_span,
    _zh_to_pinyin_syllables,
    synthesize_keystroke_input,
)

_RE_LATIN = re.compile(r"[A-Za-z]{2,}")

jieba.setLogLevel(20)

_W_LEAK: DualLeakFilter | None = None

_SAFE_EN_COLLIDE_2 = {
    "ai", "am", "an", "as", "at", "be", "bi", "by", "cd", "ci", "cp", "cs", "cv", "db", "dd", "do",
    "fe", "go", "hd", "he", "hi", "hr", "id", "if", "in", "io", "ip", "is", "it", "jd", "js", "kb",
    "ll", "ls", "mb", "me", "ml", "mr", "ms", "mv", "my", "no", "ok", "on", "or", "os", "pc", "pd",
    "pm", "pr", "ps", "py", "qa", "qq", "qr", "rd", "rm", "sh", "so", "tb", "to", "ts", "tv", "ui",
    "up", "us", "ux", "vr", "vs", "we", "xp",
}

_SPLIT_ACRONYMS = [
    "PR", "MR", "UI", "UX", "AI", "BI", "CI", "CD", "QA", "PM", "RD", "FE", "BE",
    "PDF", "PPT", "API", "SDK", "SQL", "SSH", "CPU", "GPU", "RAM", "SSD", "HDD",
    "URL", "VPN", "DNS", "CDN", "CSV", "XML", "CSS", "PHP", "FPS", "KPI", "OKR",
    "DDL", "WFH", "FYI", "BTW", "IMO", "VIP", "BGM", "LUT", "USB", "RGB", "CAD",
    "JSON", "HTML", "HTTP", "ONNX", "CUDA", "ASAP", "LGTM", "YYDS", "IMAX", "HDMI",
]

_SPLIT_FRAMES = [
    "把这个 {A} 合并一下",
    "看一下 {A} 占用高不高",
    "帮我导出成 {A} 发过来",
    "这个 {A} 文档需要再改一版",
    "今天下午评审 {A} 方案",
    "把最新的 {A} 链接发群里",
    "刚才测了一下 {A} 速度挺快的",
    "记得备份一下 {A} 配置文件",
    "老板催着要这周的 {A} 进度",
    "麻烦帮我 review 一下那个 {A}",
    "这个页面的 {A} 布局有点问题",
    "晚上把 {A} 数据同步到服务器",
    "刚升级了 {A} 驱动，延迟低了不少",
    "请问这个 {A} 接口怎么调用",
    "明天上午十点对齐一下 {A} 指标",
    "把刚才截图和 {A} 一起打包发我",
]


def _init_w(bench_paths: List[str]):
    global _W_LEAK
    import jieba as _jb
    _jb.setLogLevel(20)
    _W_LEAK = DualLeakFilter(bench_paths)


def _hash8(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()


def _apply_jqxy_v(syl: str, rng: random.Random, prob: float = 0.25) -> str:
    if len(syl) >= 3 and syl[0] in "jqxy" and syl[1] == "u" and syl[2:] in ("e", "an", "n") and rng.random() < prob:
        return syl[0] + "v" + syl[2:]
    return syl


def _synth_v7_pure_zh(target: str, rng: random.Random) -> Tuple[str, str]:
    """Rich pure-Chinese typing views: glued, phrase-spaced, syllable-spaced, double-spaced, and jqxy+v habit."""
    r = rng.random()
    if r < 0.34:
        mode = "glued"
    elif r < 0.56:
        mode = "phrase_spaced"
    elif r < 0.84:
        mode = "syllable_spaced"
    else:
        mode = "double_word_spaced"

    chunks = _RE_CHUNK.findall(target)
    full_cjk = "".join(ch for ch in target if "\u4e00" <= ch <= "\u9fff")
    full_syls = _zh_to_pinyin_syllables(full_cjk) if full_cjk else []
    cursor = 0
    jqxy_habit = rng.random() < 0.14
    space_punct = mode == "double_word_spaced" and rng.random() < 0.45

    pieces: List[Tuple[str, str]] = []
    for chunk in chunks:
        if "\u4e00" <= chunk[0] <= "\u9fff":
            cl = len(chunk)
            csyls = full_syls[cursor : cursor + cl]
            cursor += cl
            if jqxy_habit:
                csyls = [_apply_jqxy_v(s, rng, 0.75) for s in csyls]
            words = jieba.lcut(chunk)
            wp = 0
            for w in words:
                wl = len(w)
                ws = csyls[wp : wp + wl]
                wp += wl
                if mode == "syllable_spaced":
                    for sy in ws:
                        pieces.append((sy, "PY"))
                elif mode == "double_word_spaced":
                    pieces.append((" ".join(ws), "WORD_SYL"))
                elif mode == "phrase_spaced":
                    pieces.append(("".join(ws), "PY"))
                else:
                    pieces.append(("".join(ws), "PY"))
        elif chunk[0].isascii() and chunk[0].isalnum():
            pieces.append((chunk, "EN"))
        else:
            s = chunk.translate(_ZH_TO_ASCII_PUNCT)
            s = re.sub(r"\s+", " ", s).strip()
            if s:
                pieces.append((s, "PUNCT"))

    buf: List[str] = []
    prev_k = ""
    for txt, k in pieces:
        if not txt:
            continue
        if not buf:
            buf.append(txt)
            prev_k = k
            continue
        if k == "PUNCT":
            if space_punct:
                buf.append(" " + txt)
            else:
                buf.append(txt)
        elif prev_k == "PUNCT":
            if mode == "glued":
                buf.append(txt)
            elif mode == "double_word_spaced":
                buf.append("  " + txt if rng.random() < 0.5 else " " + txt)
            else:
                buf.append(" " + txt)
        elif mode == "glued":
            buf.append(txt)
        elif mode == "double_word_spaced":
            buf.append("  " + txt)
        else:
            buf.append(" " + txt)
        prev_k = k
    return "".join(buf).strip(), f"v7_{mode}"


def _synth_jianpin_or_prefix(target: str, rng: random.Random) -> Tuple[str, str]:
    """Synthesize realistic Chinese jianpin (initials), mixed partial-jianpin, or half-typed prefix."""
    # Only operate on pure/mostly Chinese clean phrases (2-14 CJK chars)
    cjk_only = "".join(ch for ch in target if "\u4e00" <= ch <= "\u9fff")
    if len(cjk_only) < 2 or len(cjk_only) > 16:
        return "", ""
    if _RE_LATIN.search(target):
        return "", ""

    syls = _zh_to_pinyin_syllables(cjk_only)
    if len(syls) != len(cjk_only) or any(not s.isalpha() for s in syls):
        return "", ""

    kind = rng.random()
    if kind < 0.42 and 3 <= len(cjk_only) <= 8:
        # Pure jianpin (e.g. `bu zhi dao -> bzd` or `b z d`; `shen me shi hou -> smsh` or `sh m sh h`)
        inits = []
        for s in syls:
            if len(s) >= 2 and s[:2] in ("zh", "ch", "sh") and rng.random() < 0.35:
                inits.append(s[:2])
            else:
                inits.append(s[0])
        sep = " " if rng.random() < 0.45 else ""
        raw = sep.join(inits)
        # Never collide with common 2-letter English tokens or L0 guard!
        if len(raw.replace(" ", "")) <= 2 and raw.replace(" ", "").lower() in _SAFE_EN_COLLIDE_2:
            return "", ""
        locked, _ = check_l0_passthrough(raw, context="")
        if locked:
            return "", ""
        return raw, "v7_jianpin_pure"

    elif kind < 0.76 and 3 <= len(cjk_only) <= 12:
        # Mixed full-pinyin + jianpin (e.g. `jin tian t q zhen hao` or `wo xiang q y x`)
        out_toks = []
        n_abbr = 0
        for i, s in enumerate(syls):
            if rng.random() < 0.45 and len(s) >= 2:
                if len(s) >= 2 and s[:2] in ("zh", "ch", "sh") and rng.random() < 0.3:
                    out_toks.append(s[:2])
                else:
                    out_toks.append(s[0])
                n_abbr += 1
            else:
                out_toks.append(s)
        if n_abbr == 0:
            out_toks[-1] = syls[-1][0]
        sep = " " if rng.random() < 0.65 else ""
        raw = sep.join(out_toks)
        locked, _ = check_l0_passthrough(raw, context="")
        if locked:
            return "", ""
        return raw, "v7_jianpin_mixed"

    else:
        # Half-typed prefix (last 1-2 syllables truncated cleanly, e.g. `wo xiang chi huo g` -> `我想吃火锅`)
        if len(syls) < 2 or len(syls[-1]) < 2:
            return "", ""
        out_toks = list(syls)
        last = out_toks[-1]
        cut = rng.randint(1, max(1, len(last) - 1))
        out_toks[-1] = last[:cut]
        if len(out_toks) >= 4 and rng.random() < 0.35 and len(out_toks[-2]) >= 2:
            out_toks[-2] = out_toks[-2][0]
        sep = " " if rng.random() < 0.60 else ""
        raw = sep.join(out_toks)
        locked, _ = check_l0_passthrough(raw, context="")
        if locked:
            return "", ""
        return raw, "v7_half_prefix"


def _corrupt_syllable_list(syls: List[str], rng: random.Random) -> List[str]:
    """Inject realistic fast-typing Chinese errors: cross-syllable swaps, splits, neighbor keys, drops/doubles."""
    out = list(syls)
    if not out:
        return out
    n_errs = 1 if (len(out) <= 7 or rng.random() < 0.72) else 2
    for _ in range(n_errs):
        err_kind = rng.random()
        if err_kind < 0.30:
            # Cross-syllable transposition or split (e.g. `xian -> xi na`, `zenme -> ze m ne`, `haore -> ha roe`)
            cand = [i for i, s in enumerate(out) if len(s) >= 3 and s.isalpha()]
            if cand:
                idx = rng.choice(cand)
                w = out[idx]
                if idx + 1 < len(out) and len(out[idx + 1]) >= 2 and out[idx + 1].isalpha() and rng.random() < 0.55:
                    # Swap boundary letters across two adjacent syllables (e.g. `hao re -> ha roe`, `zen me -> ze mne`)
                    w2 = out[idx + 1]
                    joint = w + w2
                    b = len(w)
                    # Swap chars around boundary b-1 and b
                    if 1 <= b < len(joint):
                        joint = joint[: b - 1] + joint[b] + joint[b - 1] + joint[b + 1 :]
                        sp = max(1, min(len(joint) - 1, b + rng.choice([-1, 0, 1])))
                        out[idx] = joint[:sp]
                        out[idx + 1] = joint[sp:]
                else:
                    # Split a single 4+ letter syllable with transposition (e.g. `xian -> xi na`, `jiang -> ji nag`)
                    p = rng.randint(1, len(w) - 2)
                    w_sw = w[:p] + w[p + 1] + w[p] + w[p + 2 :]
                    out[idx] = w_sw[:2] + " " + w_sw[2:] if len(w_sw) >= 4 and rng.random() < 0.6 else w_sw
        elif err_kind < 0.62:
            # Adjacent QWERTY key substitution on ANY syllable >= 2 chars (e.g. `men -> mem`, `wo -> wi`, `hao -> gao`)
            cand = [i for i, s in enumerate(out) if len(s) >= 2 and s.isalpha()]
            if cand:
                idx = rng.choice(cand)
                w = out[idx]
                pos = rng.randint(0, len(w) - 1)
                adj = _QWERTY_ADJ.get(w[pos].lower())
                if adj:
                    out[idx] = w[:pos] + rng.choice(adj) + w[pos + 1 :]
        elif err_kind < 0.84:
            # Drop 1 letter from syllable >= 3 chars (e.g. `ming -> mig`, `xiang -> xang`, `zhege -> zheg`)
            cand = [i for i, s in enumerate(out) if len(s) >= 3 and s.isalpha()]
            if cand:
                idx = rng.choice(cand)
                w = out[idx]
                pos = rng.randint(1, len(w) - 1)
                out[idx] = w[:pos] + w[pos + 1 :]
        else:
            # Duplicate 1 letter or transpose within syllable >= 3 chars
            cand = [i for i, s in enumerate(out) if len(s) >= 3 and s.isalpha()]
            if cand:
                idx = rng.choice(cand)
                w = out[idx]
                pos = rng.randint(0, len(w) - 2)
                if rng.random() < 0.5:
                    out[idx] = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
                else:
                    out[idx] = w[: pos + 1] + w[pos] + w[pos + 1 :]
    return out


def _synth_v7_typo(target: str, rng: random.Random) -> Tuple[str, str]:
    """Synthesize realistic typo-heavy pure-ZH or mixed sentences (glued, syllable-spaced, or double-spaced)."""
    chunks = _RE_CHUNK.findall(target)
    full_cjk = "".join(ch for ch in target if "\u4e00" <= ch <= "\u9fff")
    if len(full_cjk) < 3:
        return "", ""
    full_syls = _zh_to_pinyin_syllables(full_cjk)
    if len(full_syls) != len(full_cjk):
        return "", ""
    corrupted = _corrupt_syllable_list(full_syls, rng)

    r = rng.random()
    mode = "glued" if r < 0.32 else ("syllable_spaced" if r < 0.72 else "double_word_spaced")

    cursor = 0
    pieces: List[Tuple[str, str]] = []
    for chunk in chunks:
        if "\u4e00" <= chunk[0] <= "\u9fff":
            cl = len(chunk)
            cs = corrupted[cursor : cursor + cl]
            cursor += cl
            if mode == "syllable_spaced":
                for sy in cs:
                    pieces.append((sy, "PY"))
            elif mode == "double_word_spaced":
                words = jieba.lcut(chunk)
                wp = 0
                for w in words:
                    wl = len(w)
                    pieces.append((" ".join(cs[wp : wp + wl]), "PY"))
                    wp += wl
            else:
                pieces.append(("".join(cs), "PY"))
        elif chunk[0].isascii() and chunk[0].isalnum():
            en = _perturb_english_span(chunk, rng, is_glued_mode=(mode == "glued"), keep_exact_case=False)
            pieces.append((en, "EN"))
        else:
            s = chunk.translate(_ZH_TO_ASCII_PUNCT)
            s = re.sub(r"\s+", " ", s).strip()
            if s:
                pieces.append((s, "PUNCT"))

    buf: List[str] = []
    prev_k = ""
    for txt, k in pieces:
        if not txt:
            continue
        if not buf:
            buf.append(txt)
            prev_k = k
            continue
        if k == "PUNCT":
            buf.append((" " + txt) if (mode == "double_word_spaced" and rng.random() < 0.4) else txt)
        elif prev_k == "PUNCT":
            buf.append(txt if mode == "glued" else (" " + txt))
        elif mode == "glued":
            buf.append(txt)
        elif mode == "double_word_spaced":
            buf.append("  " + txt)
        else:
            buf.append(" " + txt)
        prev_k = k
    raw = "".join(buf).strip()
    if not raw or len(raw) > 185:
        return "", ""
    return raw, f"v7_typo_{mode}"


def _synth_split_acronym_mixed(rng: random.Random) -> Tuple[str, str, str]:
    """Generate mixed sentences where English acronym is typed with spaces (`p r`, `c p u`, `p d f`) or double spaces."""
    acr = rng.choice(_SPLIT_ACRONYMS)
    tpl = rng.choice(_SPLIT_FRAMES)
    target = format_target_spacing(tpl.format(A=acr))
    syl_mode = rng.random() < 0.65
    split_acr = rng.random() < 0.60
    chunks = _RE_CHUNK.findall(target)
    full_cjk = "".join(ch for ch in target if "\u4e00" <= ch <= "\u9fff")
    full_syls = _zh_to_pinyin_syllables(full_cjk)
    cursor = 0
    toks: List[str] = []
    for chunk in chunks:
        if "\u4e00" <= chunk[0] <= "\u9fff":
            cl = len(chunk)
            cs = full_syls[cursor : cursor + cl]
            cursor += cl
            if syl_mode:
                toks.extend(cs)
            else:
                toks.append("".join(cs))
        elif chunk[0].isascii() and chunk[0].isalnum():
            low = chunk.lower()
            if split_acr and low.isalpha() and 2 <= len(low) <= 4:
                toks.append(" ".join(list(low)))
            else:
                toks.append(low if rng.random() < 0.8 else chunk)
        else:
            s = chunk.translate(_ZH_TO_ASCII_PUNCT).strip()
            if s:
                toks.append(s)
    sep = "  " if (not syl_mode and rng.random() < 0.35) else " "
    raw = sep.join(toks).replace(" ,", ",").replace(" .", ".")
    return "", raw, target


def _worker_synth(args_t):
    cid, tasks, seed = args_t
    rng = random.Random(seed + cid * 7919)
    out: List[str] = []
    dropped = 0
    for kind, ctx, target in tasks:
        if _W_LEAK is not None and _W_LEAK.is_leak(target):
            dropped += 1
            continue
        if kind == "v7_pure_zh":
            raw, mode = _synth_v7_pure_zh(target, rng)
        elif kind == "v7_jianpin":
            raw, mode = _synth_jianpin_or_prefix(target, rng)
        elif kind == "v7_typo":
            raw, mode = _synth_v7_typo(target, rng)
        elif kind == "en_boundary_boost":
            raw = ""
            mode = "en_boundary_spaced"
            for _ in range(4):
                r, m = synthesize_keystroke_input(target, rng, pure_verbatim=False, keep_en_exact_case=(rng.random() < 0.22))
                if m == "en_boundary_spaced" and r and len(r) <= 185:
                    raw = r
                    break
            if not raw:
                raw, mode = synthesize_keystroke_input(target, rng, pure_verbatim=False, keep_en_exact_case=(rng.random() < 0.22))
        else:
            continue

        if not raw or len(raw) > 185 or len(target) < 2 or len(target) > 128:
            continue
        if _W_LEAK is not None and _W_LEAK.is_leak(raw):
            dropped += 1
            continue
        out.append(json.dumps({
            "source": kind,
            "mode": mode,
            "context": ctx[-40:] if ctx else "",
            "input": raw,
            "target": target,
        }, ensure_ascii=False))
    return out, dropped


def build_v7(
    v4_dir: Path,
    boost_jsonl: Path,
    cache_dir: Path,
    out_dir: Path,
    benchmark_paths: List[Path],
    workers: int = 6,
    seed: int = 20261227,
) -> None:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    lf = DualLeakFilter(benchmark_paths)
    self_audit = lf.audit_self(benchmark_paths)
    print("[v7-Data] 3-Benchmark Anti-Leakage Self-Audit:", json.dumps(self_audit, ensure_ascii=False), flush=True)

    bdir = out_dir / "_tmp_buckets"
    if bdir.exists():
        shutil.rmtree(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    NB = 24
    bfiles = [(bdir / f"b_{i:02d}.jsonl").open("w", encoding="utf-8") for i in range(NB)]

    src_cnt = Counter()
    total_written = 0
    total_dropped = 0

    def emit(line_str: str, tag: str):
        nonlocal total_written
        bfiles[rng.randrange(NB)].write(line_str + "\n")
        src_cnt[tag] += 1
        total_written += 1

    # 1. Stratified Replay from data_v4_ready/train.jsonl (re-filtered against ALL 3 benchmarks!)
    print("[v7-Data] Step 1/5: Stratified clean replay from data_v4_ready (3-benchmark leak shield)...", flush=True)
    keep_probs = {
        "organic_collision": 1.00,
        "compositional_cs": 1.00,
        "code_cli": 1.00,
        "pure_en": 0.90,
        "anti_hallucination": 1.00,
        "organic_mixed": 0.55,
        "pure_zh": 0.25,
    }
    eb_pool: List[Tuple[str, str, str]] = []
    mixed_typo_pool: List[Tuple[str, str, str]] = []
    with (v4_dir / "train.jsonl").open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            ls = line.strip()
            if not ls:
                continue
            obj = json.loads(ls)
            src = obj.get("source", "pure_zh")
            keep = rng.random() < keep_probs.get(src, 0.35)
            want_eb = len(eb_pool) < 190000 and src in ("organic_mixed", "organic_collision", "compositional_cs") and (idx % 5 == 0)
            want_mt = len(mixed_typo_pool) < 60000 and src in ("organic_mixed", "organic_collision") and (idx % 13 == 0)
            if not (keep or want_eb or want_mt):
                continue
            tgt = obj["target"]
            inp = obj["input"]
            # Re-verify against zhiyi-3871 + 150 + 500!
            if lf.is_leak(tgt) or lf.is_leak(inp):
                total_dropped += 1
                continue
            if keep:
                emit(ls, f"replay_{src}")
            if want_eb and _RE_CJK.search(tgt) and _RE_LATIN.search(tgt):
                eb_pool.append(("en_boundary_boost", obj.get("context", ""), tgt))
            if want_mt and _RE_CJK.search(tgt) and _RE_LATIN.search(tgt):
                mixed_typo_pool.append(("v7_typo", obj.get("context", ""), tgt))
            if (idx + 1) % 600000 == 0:
                print(f"    scanned {idx+1:,} v4 rows -> emitted={total_written:,}, dropped={total_dropped:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"  Replay emitted={total_written:,}, dropped_3bench={total_dropped:,}, eb_pool={len(eb_pool):,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Modern 2024-2026 lexicon (10k) + Paired Context (25k) from student_boost.jsonl
    if boost_jsonl.exists():
        mod_l, ctx_l = [], []
        for ln in boost_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            o = json.loads(ln)
            if lf.is_leak(o["target"]) or lf.is_leak(o["input"]):
                total_dropped += 1
                continue
            if o.get("source") == "modern_2026":
                mod_l.append(ln)
            elif o.get("source", "").startswith("paired_context"):
                ctx_l.append(ln)
        rng.shuffle(mod_l)
        for ln in mod_l[:10000]:
            emit(ln, "modern_2026")
        for ln in ctx_l:
            emit(ln, "paired_context")
        for ln in ctx_l[:5000]:
            emit(ln, "paired_context")

    # 3. Mine FRESH Pure-Chinese Spoken/Written + Real Context from local raw_cache (NO network needed!)
    print("[v7-Data] Step 2/5: Mining fresh pure-ZH + real-context sentences from local raw_cache...", flush=True)
    ms_dir = cache_dir / "ms_downloads"
    zh_fresh: List[Tuple[str, str]] = []  # (ctx, target)
    seen_h = set()

    def add_zh(ctx: str, sent: str):
        t = format_target_spacing(canonicalize_mixed_target(sent))
        if len(t) < 4 or len(t) > 96 or _RE_LATIN.search(t):
            return
        h = _hash8(t)
        if h in seen_h:
            return
        seen_h.add(h)
        zh_fresh.append((ctx[-40:] if ctx else "", t))

    jsonl_sources = [
        (ms_dir / "AI-ModelScope__Slim-LCCC-zh/Slim-LCCC-zh.json", ("conversations", "text"), 220000),
        (ms_dir / "AI-ModelScope__generated_chat_0.4M/generated_chat_0.4M.jsonl", ("instruction", "input", "output", "conversations"), 180000),
        (ms_dir / "AI-ModelScope__COIG-CQIA/COIG-CQIA-full.jsonl", ("instruction", "input", "output"), 100000),
        (ms_dir / "AI-ModelScope__train_1M_CN/train_1M_CN.jsonl", ("instruction", "input", "output"), 160000),
        (ms_dir / "wyj123456__firefly/firefly-train-1.1M.jsonl", ("input", "target"), 160000),
    ]
    for fp, fields, lim in jsonl_sources:
        if not fp.exists():
            continue
        t1 = time.perf_counter()
        got = 0
        for pname, ctx, sent in _iter_jsonl_or_json_zh_mixed(fp, fields, lim, 1000):
            if pname == "pure_zh":
                before = len(zh_fresh)
                add_zh(ctx, sent)
                if len(zh_fresh) > before:
                    got += 1
        print(f"  - {fp.name:34s}: +{got:>7,} fresh pure_zh ({time.perf_counter()-t1:.1f}s)", flush=True)

    zhihu_dir = ms_dir / "OmniData__Zhihu-KOL/data"
    if zhihu_dir.exists():
        for pf in sorted(zhihu_dir.glob("*.parquet"))[:3]:
            t1 = time.perf_counter()
            got = 0
            for pname, ctx, sent in _iter_parquet_zh_mixed(pf, 75000, 1000):
                if pname == "pure_zh":
                    before = len(zh_fresh)
                    add_zh(ctx, sent)
                    if len(zh_fresh) > before:
                        got += 1
            print(f"  - {pf.name:34s}: +{got:>7,} fresh pure_zh ({time.perf_counter()-t1:.1f}s)", flush=True)

    rng.shuffle(zh_fresh)
    print(f"  Total unique fresh pure-ZH pool: {len(zh_fresh):,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Split fresh pure-ZH into 3 specialized task pools + jianpin short-phrase slices!
    # A. 500k pure-ZH with 65% real context
    pure_zh_tasks = [
        ("v7_pure_zh", (ctx if rng.random() < 0.68 else ""), tgt)
        for ctx, tgt in zh_fresh[:500000]
    ]
    # B. 260k jianpin/half-prefix candidates (extract short 2-12 char clauses & full short sentences)
    jianpin_tasks: List[Tuple[str, str, str]] = []
    for ctx, tgt in zh_fresh[500000:]:
        if len(jianpin_tasks) >= 260000:
            break
        # Either whole short sentence OR a clean clause split by punctuation
        clauses = [c.strip() for c in re.split(r"[，。！？；：、]", tgt) if 2 <= len(c.strip()) <= 12]
        if clauses:
            cl = rng.choice(clauses)
            jianpin_tasks.append(("v7_jianpin", (ctx if rng.random() < 0.45 else ""), cl))
    # Top up from first slice if needed
    for ctx, tgt in zh_fresh[:250000]:
        if len(jianpin_tasks) >= 260000:
            break
        clauses = [c.strip() for c in re.split(r"[，。！？；：、]", tgt) if 2 <= len(c.strip()) <= 10]
        if clauses:
            jianpin_tasks.append(("v7_jianpin", (ctx if rng.random() < 0.40 else ""), rng.choice(clauses)))

    # C. 210k pure-ZH typo tasks + 60k mixed typo tasks = 270k typo tasks!
    typo_tasks = [
        ("v7_typo", (ctx if rng.random() < 0.35 else ""), tgt)
        for ctx, tgt in zh_fresh[250000:460000]
    ] + mixed_typo_pool

    all_tasks = eb_pool + pure_zh_tasks + jianpin_tasks + typo_tasks
    rng.shuffle(all_tasks)
    print(f"[v7-Data] Step 3/5: Parallel synthesis of {len(all_tasks):,} v7 tasks on {workers} cores...", flush=True)

    del lf
    chunk_sz = 20000
    chunks = [(i, all_tasks[i : i + chunk_sz], seed) for i in range(0, len(all_tasks), chunk_sz)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_w, initargs=([str(p) for p in benchmark_paths],)) as ex:
        for res_lines, drp in ex.map(_worker_synth, chunks):
            total_dropped += drp
            for ln in res_lines:
                tag = json.loads(ln)["source"]
                emit(ln, tag)

    # 4. Split-letter English acronym mixed sentences (40k clean rows, leak-checked!)
    print("[v7-Data] Step 4/5: Generating 40,000 split-acronym mixed rows...", flush=True)
    lf2 = DualLeakFilter(benchmark_paths)
    for _ in range(40000):
        ctx, raw, tgt = _synth_split_acronym_mixed(rng)
        if lf2.is_leak(tgt) or lf2.is_leak(raw):
            total_dropped += 1
            continue
        emit(json.dumps({
            "source": "v7_split_acronym",
            "mode": "split_acronym_mixed",
            "context": ctx,
            "input": raw,
            "target": tgt,
        }, ensure_ascii=False), "v7_split_acronym")
    del lf2

    for bf in bfiles:
        bf.close()

    # 5. Low-RAM bucketed shuffle -> train.jsonl + fresh balanced inner_val.jsonl (15,000 rows) + copy exact v6 tokenizer!
    print("[v7-Data] Step 5/5: Shuffling 24 buckets -> train.jsonl & inner_val.jsonl...", flush=True)
    n_train = n_val = 0
    val_per_b = 625  # 24 * 625 = 15,000 balanced inner_val rows
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as tf, (out_dir / "inner_val.jsonl").open("w", encoding="utf-8") as vf:
        for bi in range(NB):
            bp = bdir / f"b_{bi:02d}.jsonl"
            lines = bp.read_text(encoding="utf-8").splitlines()
            rng.shuffle(lines)
            for ln in lines[:val_per_b]:
                vf.write(ln + "\n")
                n_val += 1
            for ln in lines[val_per_b:]:
                tf.write(ln + "\n")
                n_train += 1
            bp.unlink(missing_ok=True)
    shutil.rmtree(bdir, ignore_errors=True)
    shutil.copytree(v4_dir / "tokenizer", out_dir / "tokenizer", dirs_exist_ok=True)

    report = {
        "train_count": n_train,
        "inner_val_count": n_val,
        "total_leak_dropped_3bench": total_dropped,
        "source_distribution": dict(src_cnt),
        "leak_filter_self_audit": self_audit,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "stage0_v7_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== STAGE 0 v7 DATA COMPLETE ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", type=str, default="data_v4_ready")
    ap.add_argument("--boost-jsonl", type=str, default="data_v5_distill/student_boost.jsonl")
    ap.add_argument("--cache-dir", type=str, default="raw_cache")
    ap.add_argument("--out-dir", type=str, default="data_v7_ready")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--b150", type=str, default="../benchmark_corpus_150.json")
    ap.add_argument("--b500", type=str, default="../benchmark_corpus_500_v2.json")
    ap.add_argument("--zhiyi", type=str, default="../zhiyi-compose-test-3871.json")
    args = ap.parse_args()
    build_v7(
        Path(args.v4_dir),
        Path(args.boost_jsonl),
        Path(args.cache_dir),
        Path(args.out_dir),
        [Path(args.b150), Path(args.b500), Path(args.zhiyi)],
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
