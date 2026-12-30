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
import re
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from pypinyin import lazy_pinyin as _lazy_pinyin
except Exception:
    _lazy_pinyin = None  # type: ignore

_RE_NON_ALNUM_KEY = re.compile(r"[^a-z0-9]")
_RE_HAS_ASCII_SPAN = re.compile(r"[A-Za-z0-9]+")


def _text_to_compact_py(text: str) -> str:
    """Convert a Chinese/mixed phrase (e.g. 'AI短剧', '地铁E口') into its compact lowercase pinyin key."""
    if not text:
        return ""
    if _lazy_pinyin is not None:
        parts = []
        for seg in _lazy_pinyin(text):
            s = _RE_NON_ALNUM_KEY.sub("", seg.lower().replace("ü", "v"))
            if s:
                parts.append(s)
        return "".join(parts)
    return _RE_NON_ALNUM_KEY.sub("", text.lower())


def extract_learned_spans(
    raw_input: str,
    chosen: str,
    top1: str = "",
) -> List[Tuple[str, str, float]]:
    """Extract 1-shot minimal changed/pinned sub-phrases `(compact_py_key, target_phrase, bonus)`
    so choosing `我很爱看AI短剧` over `我很爱看爱短剧` (or typing ``wohenaikan`ai`duanju``) immediately
    teaches `aiduanju -> AI短剧` (and `kanai -> 看AI`) for EVERY future sentence!"""
    out: List[Tuple[str, str, float]] = []
    seen = set()

    def _add(py_k: str, phrase: str, bonus: float) -> None:
        pk = _RE_NON_ALNUM_KEY.sub("", (py_k or "").lower().replace("ü", "v"))
        ph = (phrase or "").strip()
        if not pk or not ph or len(pk) < 3 or len(pk) > 32 or len(ph) < 2 or len(ph) > 16:
            return
        if pk == ph.lower():
            return
        item = (pk, ph)
        if item not in seen:
            seen.add(item)
            out.append((pk, ph, bonus))

    ch = (chosen or "").strip()
    t1 = (top1 or "").strip()
    raw_clean = (raw_input or "").replace("`", "").strip()
    raw_compact = _RE_NON_ALNUM_KEY.sub("", raw_clean.lower().replace("ü", "v"))

    # 1) Whole phrase if reasonably compact (<= 10 chars, e.g. `aiduanju -> AI短剧`, `ditieekou -> 地铁E口`)
    if ch and 2 <= len(ch) <= 10 and 3 <= len(raw_compact) <= 28:
        _add(raw_compact, ch, 3.8)

    # 2) Minimal diff span between `top1` and `chosen` + 1-2 char context window!
    if ch and t1 and ch != t1:
        # Longest common prefix & suffix on characters
        lcp = 0
        lim = min(len(ch), len(t1))
        while lcp < lim and ch[lcp] == t1[lcp]:
            lcp += 1
        lcs = 0
        while lcs < (lim - lcp) and ch[len(ch) - 1 - lcs] == t1[len(t1) - 1 - lcs]:
            lcs += 1
        ch_mid_s = lcp
        ch_mid_e = len(ch) - lcs
        if ch_mid_e > ch_mid_s:
            # Exact changed span (if >= 2 chars)
            mid_txt = ch[ch_mid_s:ch_mid_e]
            if len(mid_txt) >= 2:
                _add(_text_to_compact_py(mid_txt), mid_txt, 4.0)
            # Right-anchored compound:
            # - 1-char change (`E` + `口` -> `E口`, `B` + `站` -> `B站`): capture r_ext=1,2
            # - 2+-char change (`AI` + `短剧` -> `AI短剧`): capture r_ext=2 (skip r_ext=1 half-word `AI短` so `aiduanlian` isn't polluted!)
            r_exts = (1, 2) if len(mid_txt) == 1 else (2,)
            for r_ext in r_exts:
                if ch_mid_e + r_ext <= len(ch):
                    span_r = ch[ch_mid_s : ch_mid_e + r_ext]
                    if 2 <= len(span_r) <= 8:
                        _add(_text_to_compact_py(span_r), span_r, 4.2)
            # Left-anchored compound (`地铁` + `E` -> `地铁E`, `看` + `AI` -> `看AI` only when >=2 chars)
            l_exts = (2,) if len(mid_txt) == 1 else (1, 2)
            for l_ext in l_exts:
                if ch_mid_s - l_ext >= 0:
                    span_l = ch[ch_mid_s - l_ext : ch_mid_e]
                    if 3 <= len(span_l) <= 8:
                        _add(_text_to_compact_py(span_l), span_l, 3.8)
            # Tight context window around changed span (`地铁E口`, `看AI短剧`)
            if ch_mid_s >= 1 and ch_mid_e + 1 <= len(ch):
                r_win = 1 if len(mid_txt) == 1 else 2
                if ch_mid_e + r_win <= len(ch):
                    span_lr = ch[max(0, ch_mid_s - 2) : ch_mid_e + r_win]
                    if 3 <= len(span_lr) <= 8:
                        _add(_text_to_compact_py(span_lr), span_lr, 4.0)

    # 3) Explicit backtick-pinned inline English spans (``wohenaikan`ai`duanju`` -> `AI短剧`, ``ditie`e`kou`` -> `地铁E口`)
    if "`" in (raw_input or "") and ch:
        for m in _RE_HAS_ASCII_SPAN.finditer(ch):
            ms, me = m.span()
            span_len = me - ms
            r_exts = (1, 2) if span_len == 1 else (2,)
            for r_ext in r_exts:
                if me + r_ext <= len(ch):
                    sp = ch[ms : me + r_ext]
                    if 2 <= len(sp) <= 8:
                        _add(_text_to_compact_py(sp), sp, 4.2)
            if ms >= 1 and me + (1 if span_len == 1 else 2) <= len(ch):
                sp = ch[max(0, ms - 2) : me + (1 if span_len == 1 else 2)]
                if 3 <= len(sp) <= 8:
                    _add(_text_to_compact_py(sp), sp, 4.0)

    return out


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
        # 1-Shot Span-Level Self-Learning table: compact_py_key -> {target_phrase: {"cnt": int, "bonus": float}}
        self.spans: OrderedDict[str, Dict[str, Dict[str, float]]] = OrderedDict()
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
                    spans_raw = raw.get("__spans__")
                    if isinstance(spans_raw, dict):
                        for sk, sv in spans_raw.items():
                            if isinstance(sv, dict):
                                clean_s: Dict[str, Dict[str, float]] = {}
                                for ph, meta in sv.items():
                                    if isinstance(meta, dict):
                                        cnt = int(meta.get("cnt", 1))
                                        bon = float(meta.get("bonus", 3.8))
                                        if cnt > 0:
                                            clean_s[str(ph)] = {"cnt": cnt, "bonus": bon}
                                if clean_s:
                                    self.spans[str(sk).lower()] = clean_s
                    for k, v in raw.items():
                        if k == "__spans__":
                            continue
                        if isinstance(v, dict):
                            clean = {str(ck): int(cv) for ck, cv in v.items() if int(cv) > 0}
                            if clean:
                                self.data[str(k).lower()] = clean
            except Exception:
                self.data = OrderedDict()
                self.spans = OrderedDict()

    def _write_atomic(self):
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            out_obj: Dict[str, object] = dict(self.data)
            if self.spans:
                out_obj["__spans__"] = dict(self.spans)
            payload = json.dumps(out_obj, ensure_ascii=False, indent=2)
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

    def record_choice_with_diff(
        self,
        raw_input: str,
        chosen: str,
        top1: str = "",
        domain_lexicon=None,
        immediate: bool = False,
    ) -> List[Tuple[str, str, float]]:
        """1-Shot Span-Level Self-Learning: record exact choice AND extract minimal changed/pinned sub-phrases,
        immediately injecting them into `domain_lexicon` (if provided) so WFST lattice learns in 1 tap!"""
        clean_key = (raw_input or "").replace("`", "").strip().lower()
        val = (chosen or "").strip()
        if clean_key and val:
            self.record(clean_key, val, immediate=False)

        learned = extract_learned_spans(raw_input, val, top1=top1)
        if learned:
            with self._lock:
                for pk, ph, bon in learned:
                    bkt = self.spans.get(pk)
                    if bkt is None:
                        bkt = {}
                        self.spans[pk] = bkt
                    else:
                        self.spans.move_to_end(pk)
                    prev = bkt.get(ph)
                    cnt = int(prev["cnt"]) + 1 if prev else 1
                    eff_bon = min(5.2, max(bon, float(prev["bonus"]) if prev else bon) + (0.25 if cnt >= 2 else 0.0))
                    bkt[ph] = {"cnt": cnt, "bonus": round(eff_bon, 2)}
                    if domain_lexicon is not None:
                        try:
                            domain_lexicon.add_runtime_entry(ph, pk, bonus=eff_bon)
                        except Exception:
                            pass
                while len(self.spans) > self.max_keys:
                    self.spans.popitem(last=False)
                self._dirty = True
                self._maybe_flush(force=immediate)
        elif immediate:
            self.flush()
        return learned

    def hydrate_domain_lexicon(self, domain_lexicon) -> int:
        """Rehydrate all persisted 1-shot learned spans into `domain_lexicon` on startup."""
        if domain_lexicon is None:
            return 0
        added = 0
        with self._lock:
            for pk, bkt in self.spans.items():
                for ph, meta in bkt.items():
                    try:
                        if domain_lexicon.add_runtime_entry(ph, pk, bonus=float(meta.get("bonus", 3.8))):
                            added += 1
                    except Exception:
                        pass
        return added

    def forget(self, pinyin_core: str, chosen: str, domain_lexicon=None) -> bool:
        """Remove a mistyped / unwanted learned word from local frequency & span memory."""
        key = (pinyin_core or "").replace("`", "").strip().lower()
        val = (chosen or "").strip()
        removed = False
        with self._lock:
            bucket = self.data.get(key)
            if bucket and val in bucket:
                del bucket[val]
                if not bucket:
                    del self.data[key]
                removed = True
            # Also purge any learned span whose target phrase is inside `val` or equals `val`
            to_del_keys: List[str] = []
            for sk, sbkt in self.spans.items():
                if val in sbkt:
                    del sbkt[val]
                    removed = True
                elif sk in key.replace(" ", ""):
                    for ph in list(sbkt.keys()):
                        if ph in val:
                            del sbkt[ph]
                            removed = True
                if not sbkt:
                    to_del_keys.append(sk)
            for sk in to_del_keys:
                del self.spans[sk]
            if removed:
                self._dirty = True
                self._maybe_flush(force=True)
        if removed and domain_lexicon is not None and hasattr(domain_lexicon, "remove_runtime_word"):
            try:
                domain_lexicon.remove_runtime_word(val)
            except Exception:
                pass
        return removed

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
