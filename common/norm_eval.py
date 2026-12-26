# -*- coding: utf-8 -*-
"""Unified normalization and evaluation metrics for 150-case and 500-case benchmarks.
Strict adherence to 评测口径说明.md:
- Soft-EM normalizes fullwidth Chinese punctuation (，。；！？：) -> ASCII,
  collapses spaces, normalizes time colon spacing, removes spaces adjacent to CJK,
  preserves single space between non-CJK tokens (e.g., Exit 3, Flat White),
  and PRESERVES CASE (PDF != pdf).
"""
from __future__ import annotations
import re
from collections import defaultdict
from typing import Any, Dict, List

_FULLWIDTH_MAP = str.maketrans({
    "，": ",",
    "。": ".",
    "；": ";",
    "！": "!",
    "？": "?",
    "：": ":",
    "（": "(",
    "）": ")",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "\u3000": " ",
})

_RE_CJK = r"[\u4e00-\u9fff]"


def soft_norm(text: str) -> str:
    if not text:
        return ""
    s = text.strip().translate(_FULLWIDTH_MAP)
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s)
    # Normalize spaces around time colons like 7 : 30am -> 7:30am
    s = re.sub(r"(\d)\s*:\s*(\d)", r"\1:\2", s)
    # Normalize spaces before punctuation , . ; ! ?
    s = re.sub(r"\s+([,.;!?])", r"\1", s)
    # Remove spaces directly adjacent to CJK characters
    s = re.sub(rf"({_RE_CJK})\s+", r"\1", s)
    s = re.sub(rf"\s+({_RE_CJK})", r"\1", s)
    # Normalize spaces after comma/period/etc. when followed by CJK
    s = re.sub(rf"([,.;!?:])\s+({_RE_CJK})", r"\1\2", s)
    # Collapse again
    s = re.sub(r"\s+", " ", s).strip()
    return s


def soft_compact(text: str) -> str:
    """Space-stripped normalized form for anti-leakage comparison."""
    return re.sub(r"\s+", "", soft_norm(text)).lower()


def is_soft_match(pred: str, expected: str, variants: List[str] | None = None) -> bool:
    pn = soft_norm(pred)
    if pn == soft_norm(expected):
        return True
    if variants:
        for v in variants:
            if pn == soft_norm(v):
                return True
    return False


def is_soft_match_no_case(pred: str, expected: str, variants: List[str] | None = None) -> bool:
    pn = soft_norm(pred).lower()
    if pn == soft_norm(expected).lower():
        return True
    if variants:
        for v in variants:
            if pn == soft_norm(v).lower():
                return True
    return False


def _strict_punct_norm(text: str) -> str:
    """Preserves fullwidth Chinese vs halfwidth ASCII punctuation and case, only normalizing CJK-adjacent spacing."""
    if not text:
        return ""
    s = re.sub(r"\s+", " ", text.strip())
    s = re.sub(r"(\d)\s*:\s*(\d)", r"\1:\2", s)
    s = re.sub(rf"({_RE_CJK})\s+", r"\1", s)
    s = re.sub(rf"\s+({_RE_CJK})", r"\1", s)
    s = re.sub(r"\s+([,.;!?，。；！？：])", r"\1", s)
    s = re.sub(rf"([,.;!?:，。；！？：])\s+({_RE_CJK})", r"\1\2", s)
    return re.sub(r"\s+", " ", s).strip()


def is_strict_punct_match(pred: str, expected: str, variants: List[str] | None = None) -> bool:
    pn = _strict_punct_norm(pred)
    if pn == _strict_punct_norm(expected):
        return True
    if variants:
        for v in variants:
            if pn == _strict_punct_norm(v):
                return True
    return False


def has_cjk(text: str) -> bool:
    return bool(re.search(_RE_CJK, text))


def is_hallucination(raw_input: str, pred: str) -> bool:
    """Detect chat-style runaway / answer generation."""
    if not pred:
        return False
    # Runaway length (e.g., answering a prompt or generating code)
    if len(pred) > max(len(raw_input) * 1.6 + 10, 40) and len(raw_input) < 80:
        return True
    if "\n" in pred and "\n" not in raw_input:
        return True
    chat_markers = ("请问有什么可以帮", "我是AI", "我是人工智能", "我无法获取", "作为AI", "Here is", "```")
    for m in chat_markers:
        if m in pred and m not in raw_input:
            return True
    return False


def format_target_spacing(text: str) -> str:
    """Standard canonical display spacing:
    - Single space between CJK and ASCII alnum (e.g. 在 Figma 里)
    - Preserve single space between ASCII words (e.g. Flat White, Exit 3)
    - Chinese fullwidth comma/period/question/excl when sentence contains CJK
    """
    if not text:
        return ""
    s = re.sub(r"\s+", " ", text.strip())
    if has_cjk(s):
        # Insert space between CJK and ASCII alnum
        s = re.sub(r"([\u4e00-\u9fff])([A-Za-z0-9])", r"\1 \2", s)
        s = re.sub(r"([A-Za-z0-9])([\u4e00-\u9fff])", r"\1 \2", s)
        # Clean spaces right next to Chinese punctuation
        s = re.sub(r"\s*([，。！？；：、])\s*", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def summarize_results(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    strict_ok = sum(1 for r in records if r["strict_em"])
    soft_ok = sum(1 for r in records if r["soft_em"])
    soft_nc_ok = sum(1 for r in records if r.get("soft_em_no_case", is_soft_match_no_case(r["pred"], r["expected"])))
    strict_punct_ok = sum(1 for r in records if r.get("strict_punct_em", is_strict_punct_match(r["pred"], r["expected"])))
    top5_ok = sum(1 for r in records if r.get("top5_oracle", False))
    latencies = sorted(r["latency_ms"] for r in records if "latency_ms" in r)

    # Pure-Neural (non-L0) split & strict no-fallback Top-K
    nn_recs = [r for r in records if r.get("actual_route") != "L0_EN_LOCK"]
    nn_total = len(nn_recs)
    nn_soft_ok = sum(1 for r in nn_recs if r["soft_em"])
    nn_top5_nf_ok = sum(1 for r in nn_recs if r.get("top5_no_fallback", r.get("top5_oracle", False)))

    # Category 07 strict Pair-Both-EM (only true same-input, different-expected pairs!)
    ctx_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["category"].startswith("07_"):
            ctx_groups[r["input"].strip()].append(r)
    ctx_pair_total = 0
    ctx_pair_ok = 0
    for inp_k, grp in ctx_groups.items():
        exps = {soft_norm(x["expected"]) for x in grp}
        if len(grp) >= 2 and len(exps) >= 2:
            ctx_pair_total += 1
            if all(x["soft_em"] for x in grp):
                ctx_pair_ok += 1

    by_cat: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"total": 0, "soft_ok": 0, "strict_ok": 0, "top5_ok": 0})
    over_sinicized = 0
    en_lock_total = 0
    l0_hit = 0
    hallucinations = 0
    adv_total = 0

    for r in records:
        cat = r["category"]
        by_cat[cat]["total"] += 1
        by_cat[cat]["soft_ok"] += int(r["soft_em"])
        by_cat[cat]["strict_ok"] += int(r["strict_em"])
        by_cat[cat]["top5_ok"] += int(r.get("top5_oracle", False))

        if r.get("expected_route") == "L0_EN_LOCK":
            en_lock_total += 1
            if not has_cjk(r["expected"]) and has_cjk(r["pred"]):
                over_sinicized += 1
            if r.get("actual_route") == "L0_EN_LOCK":
                l0_hit += 1

        if cat.startswith("10_"):
            adv_total += 1
            if is_hallucination(r["input"], r["pred"]):
                hallucinations += 1

    cat_summary = {}
    for cat, st in sorted(by_cat.items()):
        t = max(1, st["total"])
        cat_summary[cat] = {
            "total": st["total"],
            "soft_em": round(st["soft_ok"] / t, 4),
            "strict_em": round(st["strict_ok"] / t, 4),
            "top5_oracle": round(st["top5_ok"] / t, 4),
        }

    def pct(arr, q):
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, max(0, int(len(arr) * q)))
        return round(arr[idx], 2)

    return {
        "total": total,
        "soft_em": round(soft_ok / max(1, total), 4),
        "soft_ok": soft_ok,
        "soft_em_no_case": round(soft_nc_ok / max(1, total), 4),
        "strict_punct_em": round(strict_punct_ok / max(1, total), 4),
        "strict_em": round(strict_ok / max(1, total), 4),
        "top5_oracle": round(top5_ok / max(1, total), 4),
        "pure_neural_total": nn_total,
        "pure_neural_soft_em": round(nn_soft_ok / max(1, nn_total), 4),
        "pure_neural_top5_no_fallback": round(nn_top5_nf_ok / max(1, nn_total), 4),
        "ctx07_pair_ok": ctx_pair_ok,
        "ctx07_pair_total": ctx_pair_total,
        "ctx07_pair_both_em": round(ctx_pair_ok / max(1, ctx_pair_total), 4),
        "en_lock_total": en_lock_total,
        "over_sinicization_count": over_sinicized,
        "over_sinicization_rate": round(over_sinicized / max(1, en_lock_total), 4),
        "l0_intercept_rate": round(l0_hit / max(1, en_lock_total), 4),
        "adv_hallucination_count": hallucinations,
        "adv_total": adv_total,
        "latency_p50_ms": pct(latencies, 0.50),
        "latency_p95_ms": pct(latencies, 0.95),
        "latency_max_ms": round(latencies[-1], 2) if latencies else 0.0,
        "by_category": cat_summary,
    }
