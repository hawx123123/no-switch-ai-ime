# -*- coding: utf-8 -*-
"""Local Self-Learning Word Frequency Store for No-Switch AI IME (< 0.05 ms lookup).
Whenever the user selects a candidate (e.g. `bupian` -> `不骗`), increments its local count
and persists to `user_freq.json` so future predictions automatically promote the user's preferred word to #1.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


class UserFreqStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data: Dict[str, Dict[str, int]] = {}
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict):
                        self.data[str(k).lower()] = {str(ck): int(cv) for ck, cv in v.items() if int(cv) > 0}
        except Exception:
            self.data = {}

    def _save(self):
        try:
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def record(self, pinyin_core: str, chosen: str):
        key = pinyin_core.strip().lower()
        val = chosen.strip()
        if not key or not val or len(key) > 40 or key == val.lower():
            return
        bucket = self.data.setdefault(key, {})
        bucket[val] = int(bucket.get(val, 0)) + 1
        # Cap total keys gently to keep file tiny (< 100 KB)
        if len(self.data) > 5000:
            oldest = next(iter(self.data))
            if oldest != key:
                del self.data[oldest]
        self._save()

    def forget(self, pinyin_core: str, chosen: str) -> bool:
        """Remove a mistyped / unwanted learned word from local frequency memory."""
        key = pinyin_core.strip().lower()
        val = chosen.strip()
        bucket = self.data.get(key)
        if not bucket or val not in bucket:
            return False
        del bucket[val]
        if not bucket:
            del self.data[key]
        self._save()
        return True

    def rerank(self, pinyin_core: str, candidates: List[str]) -> List[str]:
        """Promote previously chosen candidates for this exact pinyin input to the front."""
        key = pinyin_core.strip().lower()
        bucket = self.data.get(key)
        if not bucket or not candidates:
            return candidates
        # Sort preferred words by descending frequency; keep remaining candidates in original model order
        preferred = sorted(bucket.items(), key=lambda kv: -kv[1])
        out: List[str] = []
        seen = set()
        for word, _cnt in preferred:
            if word and word not in seen:
                seen.add(word)
                out.append(word)
        for c in candidates:
            if c and c not in seen:
                seen.add(c)
                out.append(c)
        return out
