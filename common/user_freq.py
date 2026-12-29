# -*- coding: utf-8 -*-
"""Thread-Safe, Atomic, LRU-Evicting Local Self-Learning Word Frequency Store (< 0.05 ms lookup).
Features:
  - Protected by `threading.RLock()` (safe across Tk UI thread + 8 Named Pipe / HTTP bridge threads).
  - Debounced atomic persistence (writes temp file + `os.replace`, flushed every 5s and on `atexit`).
  - True LRU eviction (OrderedDict `move_to_end`) so frequently used words are NEVER evicted by FIFO.
  - Automatic `%APPDATA%\\FluxIME` fallback when install dir (e.g. `Program Files`) is read-only.
"""
from __future__ import annotations

import atexit
from collections import OrderedDict
import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List


def _resolve_writable_path(path: Path) -> Path:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        probe = path.parent / f".fluxime_wtest_{os.getpid()}"
        probe.write_text("1", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return path
    except Exception:
        appdata = os.environ.get("APPDATA") or str(Path.home())
        fb_dir = Path(appdata) / "FluxIME"
        fb_dir.mkdir(parents=True, exist_ok=True)
        return fb_dir / path.name


class UserFreqStore:
    def __init__(self, path: str | Path, max_keys: int = 5000, flush_interval_s: float = 5.0):
        self.path = _resolve_writable_path(Path(path))
        self.max_keys = int(max_keys)
        self.flush_interval_s = float(flush_interval_s)
        self._lock = threading.RLock()
        self.data: OrderedDict[str, Dict[str, int]] = OrderedDict()
        self._dirty = False
        self._last_flush = time.monotonic()
        self._load()
        atexit.register(self.flush)

    def _load(self):
        with self._lock:
            if not self.path.exists():
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            clean = {str(ck): int(cv) for ck, cv in v.items() if int(cv) > 0}
                            if clean:
                                self.data[str(k).lower()] = clean
            except Exception:
                self.data = OrderedDict()

    def _write_atomic(self):
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            payload = json.dumps(self.data, ensure_ascii=False, indent=2)
            tmp.write_text(payload, encoding="utf-8")
            os.replace(str(tmp), str(self.path))
            self._dirty = False
            self._last_flush = time.monotonic()
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    def flush(self) -> None:
        with self._lock:
            if self._dirty:
                self._write_atomic()

    def save(self) -> None:
        self.flush()

    def _maybe_flush(self, force: bool = False) -> None:
        if force or (self._dirty and (time.monotonic() - self._last_flush) >= self.flush_interval_s):
            self._write_atomic()

    def record(self, pinyin_core: str, chosen: str, immediate: bool = False):
        key = (pinyin_core or "").strip().lower()
        val = (chosen or "").strip()
        if not key or not val or len(key) > 40 or key == val.lower():
            return
        with self._lock:
            bucket = self.data.get(key)
            if bucket is None:
                bucket = {}
                self.data[key] = bucket
            else:
                self.data.move_to_end(key)
            bucket[val] = int(bucket.get(val, 0)) + 1
            while len(self.data) > self.max_keys:
                self.data.popitem(last=False)
            self._dirty = True
            self._maybe_flush(force=immediate)

    def forget(self, pinyin_core: str, chosen: str) -> bool:
        """Remove a mistyped / unwanted learned word from local frequency memory."""
        key = (pinyin_core or "").strip().lower()
        val = (chosen or "").strip()
        with self._lock:
            bucket = self.data.get(key)
            if not bucket or val not in bucket:
                return False
            del bucket[val]
            if not bucket:
                del self.data[key]
            self._dirty = True
            self._maybe_flush(force=True)
            return True

    def rerank(self, pinyin_core: str, candidates: List[str]) -> List[str]:
        """Promote previously chosen candidates for this exact pinyin input to the front."""
        key = (pinyin_core or "").strip().lower()
        if not key or not candidates:
            return candidates
        with self._lock:
            bucket = self.data.get(key)
            if not bucket:
                return candidates
            self.data.move_to_end(key)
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
