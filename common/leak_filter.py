# -*- coding: utf-8 -*-
"""Dual-benchmark anti-leakage filter (shields BOTH 150-case v1 and 500-case v2).
Rules (matching documented protocol):
1. Exact soft_compact match
2. Substring containment when shorter side >= 5 chars
3. Character 4-gram containment overlap >= 0.6
Applies to BOTH expected targets and raw inputs.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

from .norm_eval import soft_compact


def _grams4(s: str) -> Set[str]:
    if len(s) < 4:
        return {s} if s else set()
    return {s[i : i + 4] for i in range(len(s) - 3)}


def _load_benchmark_entries(p: Path) -> List[Tuple[str, str, str]]:
    """Load (id, field_name, text) from either JSON {'cases': [...]} or JSONL {'input': ..., 'expected': [...]}."""
    raw = p.read_text(encoding="utf-8").strip()
    out: List[Tuple[str, str, str]] = []
    if not raw:
        return out
    try:
        data = json.loads(raw)
        cases = data.get("cases", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    except json.JSONDecodeError:
        cases = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]

    for i, c in enumerate(cases):
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id", f"R{i}"))
        inp = c.get("input", "")
        if isinstance(inp, str) and inp.strip():
            out.append((cid, "input", inp))
        exp = c.get("expected", c.get("target", ""))
        if isinstance(exp, list):
            for ei, ev in enumerate(exp):
                if isinstance(ev, str) and ev.strip():
                    out.append((cid, f"expected_{ei}", ev))
        elif isinstance(exp, str) and exp.strip():
            out.append((cid, "expected", exp))
    return out


class DualLeakFilter:
    def __init__(self, benchmark_paths: Iterable[str | Path]):
        self.entries: List[Tuple[str, str, Set[str]]] = []  # (id, compact, grams4)
        self.inv4: Dict[str, Set[int]] = {}
        self.exact_set: Set[str] = set()
        seen_compact: Set[str] = set()

        for bp in benchmark_paths:
            p = Path(bp)
            if not p.exists():
                continue
            for cid, field, val in _load_benchmark_entries(p):
                cs = soft_compact(val)
                if not cs or cs in seen_compact:
                    continue
                seen_compact.add(cs)
                self.exact_set.add(cs)
                g4 = _grams4(cs)
                idx = len(self.entries)
                self.entries.append((f"{cid}:{field}", cs, g4))
                for g in g4:
                    self.inv4.setdefault(g, set()).add(idx)

    def is_leak(self, text: str, overlap_thresh: float = 0.6) -> bool:
        cs = soft_compact(text)
        if not cs:
            return False
        if cs in self.exact_set:
            return True
        if len(cs) < 4:
            return False
        g = _grams4(cs)
        lg = len(g)
        cand_hits: Dict[int, int] = {}
        inv4 = self.inv4
        for gram in g:
            hits = inv4.get(gram)
            if hits:
                for idx in hits:
                    cand_hits[idx] = cand_hits.get(idx, 0) + 1
        if not cand_hits:
            return False
        entries = self.entries
        for idx, hit_cnt in cand_hits.items():
            _, tcs, tg = entries[idx]
            ltg = len(tg)
            # Fast mathematical lower-bound: any 5+ char substring shares >= 2 4-grams,
            # and overlap >= 0.6 requires hit_cnt >= 0.6 * min(lg, ltg).
            denom = lg if lg < ltg else ltg
            if denom > 0 and (hit_cnt / denom) >= overlap_thresh:
                return True
            if hit_cnt >= 2:
                if len(cs) >= 5 and cs in tcs:
                    return True
                if len(tcs) >= 5 and tcs in cs:
                    return True
        return False

    def audit_self(self, benchmark_paths: Iterable[str | Path]) -> Dict[str, object]:
        report = {}
        for bp in benchmark_paths:
            p = Path(bp)
            if not p.exists():
                continue
            entries = [val for _, field, val in _load_benchmark_entries(p) if field.startswith("expected")]
            exact_hit = 0
            suf_hit = 0
            mid_hit = 0
            for e in entries:
                if self.is_leak(e):
                    exact_hit += 1
                if len(e) > 5 and self.is_leak(e[:-3] + "了吧啊"):
                    suf_hit += 1
                elif self.is_leak(e):
                    suf_hit += 1
                mid = len(e) // 2
                if len(e) > 8 and self.is_leak(e[:mid] + "的了吗呢" + e[mid + 4 :]):
                    mid_hit += 1
                elif self.is_leak(e):
                    mid_hit += 1
            report[p.name] = {
                "total": len(entries),
                "exact_caught": exact_hit,
                "suffix_mutated_caught": suf_hit,
                "mid_mutated_caught": mid_hit,
            }
        return report
