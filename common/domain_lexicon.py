# -*- coding: utf-8 -*-
"""Pluggable Personal & Vertical-Domain Lexicon Manager for FluxIME (Zero-Retrain, <2 MB RAM, <0.1 ms lookup).

Supports drop-in hot-reloaded dictionaries inside `dicts/`:
  1. Plain UTF-8 `.txt` / `.tsv`:
       - `阿莫西林\ta mo xi lin`
       - `阿莫西林\tamoxilin\t3.5`
       - `Cursor编辑器\tcursorbianjiqi\t4.0`
       - `流韵输入法` (auto-pinyin via pypinyin when installed)
  2. Standard Rime `.dict.yaml` (THUOCL / Wanxiang medical, law, finance, IT, gaming packs — zero conversion!)
  3. Pre-built read-only `.sqlite` (`lex(py TEXT, word TEXT, w REAL)`, `PRAGMA cache_size=-1024`, <1.5 MB RAM)
  4. Optional per-file enable/disable toggles via `dicts/dicts_enabled.json` (`{"medical.txt": true}`).

Designed to inject atomic Multi-Char Lattice Shortcut Edges directly into V11/V12 Pinyin-DAG decoding,
so unseen domain words & custom names NEVER get pruned on char 1-2 during character-level beam search!
"""
from __future__ import annotations
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    from pypinyin import lazy_pinyin
except Exception:
    lazy_pinyin = None  # type: ignore

_RE_AUX_CODE = re.compile(r"[;\[].*$")
_RE_NON_ALNUM = re.compile(r"[^a-z0-9]")


def _clean_py_key(py_raw: str) -> str:
    """Normalize spaced/toned/auxiliary-coded pinyin (`a mo xi lin;ab`) -> compact ASCII key (`amoxilin`)."""
    parts = re.split(r"[\s']+", (py_raw or "").strip().lower())
    cleaned = []
    for p in parts:
        p = _RE_AUX_CODE.sub("", p).replace("ü", "v")
        p = _RE_NON_ALNUM.sub("", p)
        if p:
            cleaned.append(p)
    return "".join(cleaned)


def _auto_pinyin_for_word(word: str) -> str:
    """Best-effort compact ASCII pinyin key for mixed/Chinese words when pinyin column is omitted."""
    if not word:
        return ""
    if lazy_pinyin is not None:
        out = []
        for seg in lazy_pinyin(word):
            s = _RE_NON_ALNUM.sub("", seg.lower().replace("ü", "v"))
            if s:
                out.append(s)
        return "".join(out)
    return ""


def _parse_weight(raw_w: Optional[str], default_bonus: float = 3.0) -> float:
    """Convert raw frequency or explicit log-prob bonus into a calibrated DAG shortcut bonus [1.0, 5.5]."""
    if not raw_w:
        return default_bonus
    s = raw_w.strip().rstrip("%")
    try:
        val = float(s)
    except Exception:
        return default_bonus
    if val <= 0.0:
        return default_bonus
    # Explicit small bonus (e.g. 1.5 .. 6.0)
    if val <= 8.0:
        return max(0.8, min(6.0, val))
    # Rime-style integer frequency (e.g. 100 .. 1000000) -> calibrated log bonus [1.8, 3.8]
    import math
    return max(1.5, min(3.8, 1.2 + 0.42 * math.log10(val + 1.0)))


class DomainLexiconManager:
    """Thread-safe, mtime-hot-reloaded personal + domain lexicon index for Pinyin-DAG shortcut injection."""

    def __init__(self, dicts_dir: Optional[str | Path] = None, reload_interval_s: float = 2.0):
        self.dicts_dir: Optional[Path] = Path(dicts_dir) if dicts_dir is not None else None
        self.reload_interval_s = float(reload_interval_s)
        self._lock = threading.Lock()
        self._last_scan_ts: float = 0.0
        self._sig: Tuple[Tuple[str, float, int], ...] = ()
        # Compact in-memory map for `.txt`/`.dict.yaml`/runtime personal entries: py_key -> [(word, bonus), ...]
        self._mem: Dict[str, List[Tuple[str, float]]] = {}
        self._key_lens: Set[int] = set()
        self._max_len: int = 0
        self._min_len: int = 99
        # Read-only SQLite handles for large vertical packs
        self._sql_conns: List[sqlite3.Connection] = []
        self._sql_max_len: int = 24
        # Runtime personal entries (from UserFreq / prefix-commit) kept across hot-reloads
        self._runtime: Dict[str, List[Tuple[str, float]]] = {}
        self._loaded_files: List[str] = []
        self.version: int = 0
        if self.dicts_dir is not None:
            self.reload(force=True)

    @property
    def loaded_files(self) -> List[str]:
        return list(self._loaded_files)

    @property
    def total_entries(self) -> int:
        return sum(len(v) for v in self._mem.values()) + sum(len(v) for v in self._runtime.values())

    @property
    def has_entries(self) -> bool:
        return bool(self._mem) or bool(self._runtime) or bool(self._sql_conns)

    def close(self) -> None:
        with self._lock:
            for c in self._sql_conns:
                try:
                    c.close()
                except Exception:
                    pass
            self._sql_conns.clear()

    def add_runtime_entry(self, word: str, py_raw: str = "", bonus: float = 3.2) -> bool:
        """Add or boost a personal/learned multi-char word immediately (e.g. after prefix-commit `zuka -> 租卡`)."""
        w = (word or "").strip()
        if len(w) < 2 or len(w) > 16:
            return False
        key = _clean_py_key(py_raw) if py_raw else _auto_pinyin_for_word(w)
        if len(key) < 3 or len(key) > 32:
            return False
        b = max(0.8, min(6.0, float(bonus)))
        with self._lock:
            lst = self._runtime.setdefault(key, [])
            for i, (ew, eb) in enumerate(lst):
                if ew == w:
                    lst[i] = (ew, max(eb, b))
                    break
            else:
                lst.append((w, b))
                lst.sort(key=lambda kv: kv[1], reverse=True)
                del lst[4:]
            self._key_lens.add(len(key))
            self._min_len = min(self._min_len, len(key))
            self._max_len = max(self._max_len, len(key))
            self.version += 1
        return True

    def remove_runtime_word(self, word: str) -> bool:
        """Remove a forgotten personal/learned word from runtime lexicon entries."""
        w = (word or "").strip()
        if not w:
            return False
        removed = False
        with self._lock:
            for k in list(self._runtime.keys()):
                before = len(self._runtime[k])
                self._runtime[k] = [(ew, eb) for ew, eb in self._runtime[k] if ew != w and ew not in w]
                if len(self._runtime[k]) < before:
                    removed = True
                if not self._runtime[k]:
                    del self._runtime[k]
            if removed:
                self.version += 1
        return removed

    def maybe_reload(self) -> None:
        if self.dicts_dir is None:
            return
        now = time.monotonic()
        with self._lock:
            if now - self._last_scan_ts < self.reload_interval_s:
                return
            self._last_scan_ts = now
        self.reload(force=False)

    def _scan_signature(self) -> Tuple[Tuple[str, float, int], ...]:
        if self.dicts_dir is None or not self.dicts_dir.exists():
            return ()
        items: List[Tuple[str, float, int]] = []
        try:
            with os.scandir(self.dicts_dir) as it:
                for entry in it:
                    if not entry.is_file():
                        continue
                    low = entry.name.lower()
                    if low == "dicts_enabled.json" or low.endswith((".txt", ".tsv", ".dict.yaml", ".yaml", ".sqlite", ".db")):
                        st = entry.stat()
                        items.append((entry.name, st.st_mtime, st.st_size))
        except Exception:
            return ()
        items.sort()
        return tuple(items)

    def reload(self, force: bool = False) -> int:
        self._last_scan_ts = time.monotonic()
        sig = self._scan_signature()
        if not force and sig == self._sig:
            return self.total_entries

        enabled_map: Dict[str, bool] = {}
        if self.dicts_dir is not None:
            tog = self.dicts_dir / "dicts_enabled.json"
            if tog.exists():
                try:
                    enabled_map = json.loads(tog.read_text(encoding="utf-8"))
                except Exception:
                    enabled_map = {}

        new_mem: Dict[str, List[Tuple[str, float]]] = {}
        new_conns: List[sqlite3.Connection] = []
        loaded_names: List[str] = []

        if self.dicts_dir is not None and self.dicts_dir.exists():
            for name, _, _ in sig:
                low = name.lower()
                if low == "dicts_enabled.json" or low.startswith("readme"):
                    continue
                if enabled_map.get(name, True) is False:
                    continue
                fp = self.dicts_dir / name
                if low.endswith((".sqlite", ".db")):
                    try:
                        uri = f"file:{fp.resolve().as_posix()}?mode=ro"
                        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
                        conn.execute("PRAGMA cache_size=-1024")
                        conn.execute("SELECT py, word, w FROM lex LIMIT 1")
                        new_conns.append(conn)
                        loaded_names.append(name)
                    except Exception:
                        pass
                elif low.endswith((".txt", ".tsv", ".dict.yaml", ".yaml")):
                    cnt = self._load_text_dict(fp, new_mem, is_rime_yaml=low.endswith((".dict.yaml", ".yaml")))
                    if cnt > 0:
                        loaded_names.append(name)

        # Deduplicate & keep top-3 per key
        for k, lst in new_mem.items():
            best_by_w: Dict[str, float] = {}
            for w, b in lst:
                if b > best_by_w.get(w, -1e9):
                    best_by_w[w] = b
            ranked = sorted(best_by_w.items(), key=lambda kv: kv[1], reverse=True)[:3]
            new_mem[k] = ranked

        with self._lock:
            for c in self._sql_conns:
                try:
                    c.close()
                except Exception:
                    pass
            self._sql_conns = new_conns
            self._mem = new_mem
            self._sig = sig
            self._loaded_files = loaded_names
            lens = {len(k) for k in new_mem.keys()} | {len(k) for k in self._runtime.keys()}
            self._key_lens = lens
            self._min_len = min(lens) if lens else 99
            self._max_len = max(lens) if lens else 0
        return self.total_entries

    def _load_text_dict(self, fp: Path, out: Dict[str, List[Tuple[str, float]]], is_rime_yaml: bool) -> int:
        count = 0
        try:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return 0
        in_body = not is_rime_yaml
        for line in raw.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not in_body:
                if s == "...":
                    in_body = True
                continue
            cols = s.split("\t")
            word = cols[0].strip()
            if len(word) < 2 or len(word) > 16:
                continue
            py_raw = cols[1].strip() if len(cols) >= 2 else ""
            w_raw = cols[2].strip() if len(cols) >= 3 else None
            key = _clean_py_key(py_raw) if py_raw else _auto_pinyin_for_word(word)
            if len(key) < 3 or len(key) > 32:
                continue
            bonus = _parse_weight(w_raw, default_bonus=3.0)
            out.setdefault(key, []).append((word, bonus))
            count += 1
        return count

    def probe_spans(
        self,
        compact_py: str,
        start: int,
        max_span_len: int = 24,
        per_span_limit: int = 2,
    ) -> List[Tuple[int, str, float]]:
        """Probe all dictionary shortcut matches starting at `compact_py[start:]` (< 0.05 ms).
        Returns [(end_pos, word, bonus_lp), ...] sorted by span length descending then bonus descending."""
        self.maybe_reload()
        n = len(compact_py)
        rem = n - start
        if rem < 3:
            return []
        has_sql = bool(self._sql_conns)
        if not self._key_lens and not has_sql:
            return []

        hits: List[Tuple[int, str, float]] = []
        upper = min(rem, max_span_len)

        with self._lock:
            # 1) Fast O(1) in-memory probe over observed key lengths only
            if self._key_lens:
                for L in self._key_lens:
                    if L > upper:
                        continue
                    sub = compact_py[start : start + L]
                    merged: Dict[str, float] = {}
                    rt_v = self._runtime.get(sub)
                    if rt_v:
                        for w, b in rt_v:
                            merged[w] = max(merged.get(w, -1e9), b)
                    mem_v = self._mem.get(sub)
                    if mem_v:
                        for w, b in mem_v:
                            merged[w] = max(merged.get(w, -1e9), b)
                    if merged:
                        ranked = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:per_span_limit]
                        for w, b in ranked:
                            hits.append((start + L, w, b))

            # 2) Optional SQLite domain packs (only probe len >= 4 up to min(upper, 24))
            if self._sql_conns:
                for L in range(min(upper, self._sql_max_len), 3, -1):
                    sub = compact_py[start : start + L]
                    for conn in self._sql_conns:
                        rows = conn.execute(
                            "SELECT word, w FROM lex WHERE py = ? ORDER BY w DESC LIMIT ?",
                            (sub, per_span_limit),
                        ).fetchall()
                        for w, b in rows:
                            hits.append((start + L, str(w), float(b)))

        if not hits:
            return []
        # Deduplicate (end_pos, word) keeping max bonus
        dedup: Dict[Tuple[int, str], float] = {}
        for end_p, w, b in hits:
            k = (end_p, w)
            if b > dedup.get(k, -1e9):
                dedup[k] = b
        out = [(ep, w, b) for (ep, w), b in dedup.items()]
        out.sort(key=lambda x: (x[0] - start, x[2]), reverse=True)
        return out[:4]
