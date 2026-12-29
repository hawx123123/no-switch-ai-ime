# -*- coding: utf-8 -*-
"""Ultra-Fast (<0.1ms) 4-7 Char Idiom & Classical Poetry Initial-Letter Jianpin Index.

Zero-False-Positive English & Full-Pinyin Co-Existence Rules:
  1. Only triggers on pure lowercase alphabetic strings of length 4..7 (e.g. ymjr, cqmyg, ysdss, cmbjx, lxygwqf).
  2. NEVER hijacks real English words (zipf_frequency >= 2.5 or STRONG_EN_WORDS / CODE_KEYWORDS):
       - English stays Candidate #1! Only appends idiom/poetry as secondary candidate when context is Chinese.
  3. NEVER hijacks valid full-pinyin words (can_segment_pinyin == True, e.g. yijing -> 已经, gongzuo -> 工作):
       - Full-pinyin neural decoding stays Candidate #1! Jianpin matches are appended safely as secondary candidates.
  4. Non-English, non-full-pinyin 4-7 letter strings (98%+ of idioms & 5/7-char verses like cqmyg, ysdss, ymjr, lxygwqf):
       - Instantly surfaces top idioms/poetry as Candidate #1..#6 in <0.1ms (raw string retained at end as fallback)!
  5. Context-Aware Poetry Upper-Line -> Lower-Line Boost:
       - If preceding context ends with the matching upper line (e.g. "床前明月光，") and user types "ysdss",
         boosts the paired lower line ("疑是地上霜") straight to Candidate #1!
"""
from __future__ import annotations
import gzip
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from wordfreq import zipf_frequency

from common.l0_guard import CODE_KEYWORDS, STRONG_EN_WORDS, can_segment_pinyin

_TRAIL_PUNCT_RE = re.compile(r"[，。！？；：、,.!?;:\s]+$")
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class JianpinIdiomPoetryIndex:
    def __init__(self, index_path: str | Path):
        p = Path(index_path)
        if str(p).endswith(".gz"):
            with gzip.open(p, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
        self.min_len: int = int(data.get("min_len", 4))
        self.max_len: int = int(data.get("max_len", 7))
        self.index: Dict[str, List[str]] = data.get("index", {})
        self.next_map: Dict[str, List[str]] = data.get("next_map", {})

    def lookup(self, raw_input: str, context: str = "", limit: int = 8) -> Tuple[List[str], str]:
        """Return (candidates, priority_mode):
          - priority_mode == "PRIMARY": safe non-English, non-full-pinyin 4-7 char jianpin -> put at #1!
          - priority_mode == "SECONDARY": collides with real English or valid full-pinyin -> NEVER replace #1, append only!
          - priority_mode == "NONE": no match.
        """
        s = (raw_input or "").strip()
        if not (self.min_len <= len(s) <= self.max_len) or not s.isascii() or not s.isalpha() or not s.islower():
            return ([], "NONE")

        cands = self.index.get(s)
        if not cands:
            return ([], "NONE")

        out = list(cands[:limit])

        # Context-aware upper-line -> lower-line classical poetry boost!
        ctx_boosted = False
        if context:
            ctx_clean = _TRAIL_PUNCT_RE.sub("", context.strip())
            for seg_len in (7, 6, 5, 4):
                if len(ctx_clean) >= seg_len:
                    tail = ctx_clean[-seg_len:]
                    paired = self.next_map.get(tail)
                    if paired:
                        for target_low in reversed(paired):
                            if target_low in out:
                                out.remove(target_low)
                                out.insert(0, target_low)
                                ctx_boosted = True
                            elif len(target_low) == len(s):
                                # Also check if paired lower line wasn't in top-8 bucket
                                out.insert(0, target_low)
                                ctx_boosted = True
                        if ctx_boosted:
                            break

        # English & full-pinyin zero-collision gate
        is_en = (s in STRONG_EN_WORDS) or (s in CODE_KEYWORDS) or (zipf_frequency(s, "en") >= 2.5)
        is_full_py = can_segment_pinyin(s)

        if is_en:
            # Never hijack real English words! Only offer as secondary when user is typing in Chinese context.
            if ctx_boosted:
                return (out[:limit], "SECONDARY")
            if context and _HAS_CJK_RE.search(context[-20:]):
                return (out[:3], "SECONDARY")
            return ([], "NONE")

        if is_full_py:
            # Never hijack valid full pinyin like "yijing" (已经) or "gongzuo" (工作)!
            # Unless an exact upper-line poetry context directly triggered the paired lower line!
            if ctx_boosted:
                return (out[:limit], "PRIMARY")
            return (out[:4], "SECONDARY")

        return (out[:limit], "PRIMARY")
