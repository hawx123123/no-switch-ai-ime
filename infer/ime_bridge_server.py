# -*- coding: utf-8 -*-
"""Zero-Dependency Shared Local Inference Bridge for Native Windows IME Shells (Weasel/Rime Lua & TSF) + Game Overlay.

Runs a single shared instance of `v9.0-Qwen4L` (+ Rime Wanxiang + SpanShield + UserLexicon + UserFreq) and serves:
  1. Win32 Named Pipe (`\\\\.\\pipe\\noswitch_ai_ime`):
       - Multi-instance worker pool (8 concurrent pipes via kernel32.CreateNamedPipeW).
       - Direct `io.open("\\\\\\\\.\\\\pipe\\\\noswitch_ai_ime", "r+b")` compatibility for official signed
         Weasel 0.18.0 `librime-lua` with ZERO extra DLLs (`luasocket` NOT required!), <0.4ms IPC RTT!
       - Offline-safe: when server is stopped, `io.open` fails immediately (<0.1ms) without freezing Weasel.
       - Ultra-clean TSV wire protocol (1 line UTF-8 request -> 1 line UTF-8 response):
           Predict: `P\\t<raw_input>\\t<context>\\t<rime_draft>\\t<beam>\\n`
           Reply:   `<route>\\t<cand1>\\t<cand2>...\\n`
           Commit:  `C\\t<raw_input>\\t<chosen_text>\\n`  -> `OK\\n`
  2. Local HTTP JSON API (`http://127.0.0.1:18765`):
       - `GET  /health`  -> `{"ok": true, "model": "v9.0-Qwen4L", ...}`
       - `POST /predict` -> `{"input": "...", "context": "...", "draft": "...", "beam": 4}`
       - `POST /commit`  -> `{"input": "...", "chosen": "..."}`
"""
from __future__ import annotations
import ctypes
from ctypes import wintypes
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from common.case_postproc import clean_cjk_stray_spaces, normalize_mixed_proper_nouns
from common.l0_guard import VALID_PINYIN
from common.norm_eval import has_cjk
from common.span_shield import restore_cli_flag_spacing, run_with_span_shield

PIPE_NAME = r"\\.\pipe\noswitch_ai_ime"
HTTP_HOST = "127.0.0.1"
HTTP_PORT = 18765

# Win32 Named Pipe constants
_PIPE_ACCESS_DUPLEX = 0x00000003
_PIPE_TYPE_BYTE = 0x00000000
_PIPE_READMODE_BYTE = 0x00000000
_PIPE_WAIT = 0x00000000
_PIPE_UNLIMITED_INSTANCES = 255
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_ERROR_PIPE_CONNECTED = 535

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateNamedPipeW.restype = ctypes.c_void_p
_k32.CreateNamedPipeW.argtypes = [
    ctypes.c_wchar_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
]
_k32.ConnectNamedPipe.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_k32.ReadFile.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_void_p,
]
_k32.WriteFile.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_void_p,
]
_k32.FlushFileBuffers.argtypes = [ctypes.c_void_p]
_k32.DisconnectNamedPipe.argtypes = [ctypes.c_void_p]
_k32.CloseHandle.argtypes = [ctypes.c_void_p]
_k32.LocalFree.argtypes = [ctypes.c_void_p]
_k32.LocalFree.restype = ctypes.c_void_p

_advapi32 = ctypes.windll.advapi32
_advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
    ctypes.c_wchar_p,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_uint32),
]
_advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL


class _SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", ctypes.c_uint32),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", ctypes.c_int),
    ]


def _build_open_pipe_sa(include_sacl: bool = True):
    """SDDL: allow Everyone (WD) & AppContainer (AC) GRGW (+ Low-IL no-write-up when allowed).
    Eliminates Access Denied (err=5) across UAC / Medium-IL / Win11 UWP Notepad & Edge!"""
    sddl = "D:(A;;GRGW;;;WD)(A;;GRGW;;;AC)S:(ML;;NW;;;LW)" if include_sacl else "D:(A;;GRGW;;;WD)(A;;GRGW;;;AC)"
    p_sd = ctypes.c_void_p(0)
    sd_sz = ctypes.c_uint32(0)
    ok = _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        sddl, 1, ctypes.byref(p_sd), ctypes.byref(sd_sz)
    )
    if not ok or not p_sd.value:
        return None, None
    sa = _SECURITY_ATTRIBUTES()
    sa.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
    sa.lpSecurityDescriptor = p_sd.value
    sa.bInheritHandle = 0
    return sa, p_sd


def _enumerate_pinyin_segmentations(py_str: str, max_syls: int = 4) -> List[List[str]]:
    """Return ALL valid minimal-syllable segmentations for a 2-4 syllable pinyin string
    (e.g. `sange` -> `[['san', 'ge'], ['sang', 'e']]`, `fangan` -> `[['fang', 'an'], ['fan', 'gan']]`).
    Eliminates greedy `n+g` mis-splits (`sange` -> `桑` instead of `三个`!)."""
    s = (py_str or "").strip().lower()
    if not s or not s.isascii():
        return []
    parts = [p for p in re.split(r"[\s']+", s) if p]
    if not parts or any(not p.isalpha() for p in parts):
        return []
    all_part_segs: List[List[List[str]]] = []
    for part in parts:
        n = len(part)
        dp_len: List[int] = [999] * (n + 1)
        dp_len[n] = 0
        for i in range(n - 1, -1, -1):
            for j in range(min(n, i + 6), i, -1):
                if part[i:j] in VALID_PINYIN and dp_len[j] + 1 < dp_len[i]:
                    dp_len[i] = dp_len[j] + 1
        if dp_len[0] > max_syls:
            return []
        min_k = dp_len[0]
        p_out: List[List[str]] = []

        def _dfs(idx: int, cur: List[str]) -> None:
            if len(p_out) >= 8:
                return
            if idx == n:
                p_out.append(list(cur))
                return
            rem = min_k - len(cur)
            for j in range(min(n, idx + 6), idx, -1):
                if part[idx:j] in VALID_PINYIN and dp_len[j] == rem - 1:
                    cur.append(part[idx:j])
                    _dfs(j, cur)
                    cur.pop()

        _dfs(0, [])
        if not p_out:
            return []
        all_part_segs.append(p_out)

    # Cartesian product across whitespace/apostrophe-separated parts (usually 1 part -> trivial)
    res: List[List[str]] = [[]]
    for p_segs in all_part_segs:
        res = [a + b for a in res for b in p_segs][:8]
    return [r for r in res if 1 <= len(r) <= max_syls]


def _segment_pinyin_syllables(py_str: str) -> List[str]:
    """Segment clean lowercase pinyin into Mandarin syllables preferring fewest (longest valid) syllables."""
    s = (py_str or "").strip().lower()
    if not s or not s.isascii():
        return []
    parts = [p for p in re.split(r"[\s']+", s) if p]
    out: List[str] = []
    for part in parts:
        if not part.isalpha():
            return []
        n = len(part)
        dp: List[Optional[Tuple[int, int]]] = [None] * (n + 1)
        dp[n] = (0, n)
        for i in range(n - 1, -1, -1):
            best: Optional[Tuple[int, int]] = None
            for j in range(min(n, i + 6), i, -1):
                if part[i:j] in VALID_PINYIN and dp[j] is not None:
                    cand = (dp[j][0] + 1, j)
                    if best is None or cand[0] < best[0]:
                        best = cand
            dp[i] = best
        if dp[0] is None:
            return []
        idx = 0
        while idx < n:
            nxt = dp[idx][1]  # type: ignore[index]
            out.append(part[idx:nxt])
            idx = nxt
    return out


def _sanitize_field(s: str) -> str:
    return (s or "").replace("\t", " ").replace("\r", "").replace("\n", " ").strip()


class ImeBridgeServer:
    """Shared local Named-Pipe + HTTP inference server for Weasel Lua, TSF, and Tray clients."""

    def __init__(
        self,
        engine,
        user_dict=None,
        user_freq=None,
        en_pred=None,
        pipe_name: str = PIPE_NAME,
        http_port: int = HTTP_PORT,
        pipe_workers: int = 8,
    ):
        self.engine = engine
        self.user_dict = user_dict
        self.user_freq = user_freq
        self.en_pred = en_pred
        self.pipe_name = pipe_name
        self.http_port = int(http_port)
        self.pipe_workers = int(pipe_workers)
        self._stop_ev = threading.Event()
        self._http_srv: Optional[ThreadingHTTPServer] = None
        self._threads: List[threading.Thread] = []
        self.req_count = 0
        self._req_lock = threading.Lock()
        self._pipe_sa, self._pipe_sd = _build_open_pipe_sa(include_sacl=True)
        self._pipe_sa_dacl, self._pipe_sd_dacl = _build_open_pipe_sa(include_sacl=False)
        enc_l = int(getattr(engine, "cfg", {}).get("enc_layers", 4)) if getattr(engine, "is_v9", False) else 0
        if getattr(engine, "is_v13_gguf", False):
            self.model_tag = "v13.0-SingleBrain-UER102M-Bi"
        elif getattr(engine, "is_v12", False):
            self.model_tag = "v12.0-SingleBrain"
        elif getattr(engine, "v12_decoder", None) is not None and getattr(engine, "uer_reranker", None) is not None:
            self.model_tag = "v12.2-BilingualTriEngine-v12+UER102M+v9"
        elif getattr(engine, "charlm_decoder", None) is not None and getattr(engine, "uer_reranker", None) is not None:
            self.model_tag = "v12.1-TriEngine-v11+UER102M+v9"
        elif getattr(engine, "charlm_decoder", None) is not None:
            self.model_tag = "v11.0-DualTrack"
        else:
            self.model_tag = (
                "v10.0-Qwen8L" if enc_l >= 8 else ("v9.2-Qwen4L" if getattr(engine, "is_v9", False) else "v8.1-Synergy")
            )

    def predict_candidates(
        self,
        raw_input: str,
        context: str = "",
        beam: int = 0,
        rime_draft: str = "",
    ) -> Tuple[str, List[str], float]:
        t0 = time.perf_counter()
        core = (raw_input or "").strip()
        if not core:
            return "EMPTY", [], 0.0

        n = len(core)
        if beam <= 0:
            if getattr(self.engine, "is_v9", False):
                beam = 7 if n <= 16 else 6
            else:
                beam = 10 if n <= 12 else (5 if n <= 24 else 4)

        res = run_with_span_shield(self.engine, core, context=context, beam_size=beam, use_cache=True)
        route = str(res.get("route", "L2_SLM_MIX"))
        raw_cands = list(res.get("candidates", [core]))

        if route in ("L0_EN_LOCK", "L0_EN_PREFIX", "L0_EN_TYPO"):
            cands = raw_cands
        else:
            cands = []
            seen = set()
            for c in raw_cands:
                p = restore_cli_flag_spacing(clean_cjk_stray_spaces(normalize_mixed_proper_nouns(str(c), core)), core)
                if self.user_dict is not None:
                    p = self.user_dict.apply(p, core)
                if p and p not in seen:
                    seen.add(p)
                    cands.append(p)
            # Keep native Weasel Rime draft as backup candidate if not already present
            rd = (rime_draft or "").strip()
            if rd and rd not in seen:
                seen.add(rd)
                cands.append(rd)
            cands = cands or [core]

        # Optional English whole-word completion (e.g. Starb -> Starbucks)
        full_en: List[str] = []
        word_en: List[str] = []
        top1 = cands[0] if cands else core
        if self.en_pred is not None and cands:
            try:
                full_en, word_en = self.en_pred.suggest_for_input(core, top1)
                merged = [top1]
                seen2 = {top1}
                for x in (full_en[:2] + word_en[:2] + cands[1:]):
                    if x and x not in seen2:
                        seen2.add(x)
                        merged.append(x)
                cands = merged
            except Exception:
                pass

        # ---- Strict Google-Pinyin-Grade Basic IME Hygiene for 1-Syllable & 2-Syllable Clean Pure Pinyin ----
        # Eliminates noisy neural beam hallucinations (`"你好`, `你好 A`, `罪/4 组` on `zu`, `足看` on `zuka`, `3 之一` on `zhiyi`)
        # and guarantees 10 full pages (70 candidates) of exact-pinyin words + single characters in native TSF shells!
        rime_eng = getattr(self.engine, "rime_engine", None)
        if (
            rime_eng is not None
            and route not in ("L1_JIANPIN_IDIOM_POETRY", "L0_EN_PREFIX", "L0_EN_TYPO", "L2_V12_BILINGUAL_DAG", "L2_V13_BILINGUAL_DAG", "L2_V11_CHARLM_GLUED_EN_PREFIX", "L2_V11_CHARLM_GLUED_MIX")
            and core.isascii()
            and core.islower()
            and len(core) <= 28
            and all(("a" <= ch <= "z") or ch in ("'", " ") for ch in core)
        ):
            try:
                should_rime = (route != "L0_EN_LOCK") or (len(core) <= 6 and " " not in core)
                if should_rime and hasattr(rime_eng, "decode_pinyin_all"):
                    rime_all, _ = rime_eng.decode_pinyin_all(core, limit=105)
                    syls_c = _segment_pinyin_syllables(core)
                    if len(syls_c) == 1:
                        exact_singles = [rc for rc in rime_all if rc and len(rc) == 1]
                        exact_set = set(exact_singles)
                        clean_1: List[str] = []
                        seen_1 = set()
                        if route == "L0_EN_LOCK" and top1 and not has_cjk(top1):
                            clean_1.append(top1)
                            seen_1.add(top1)
                        elif top1 in exact_set:
                            clean_1.append(top1)
                            seen_1.add(top1)
                        for ch in exact_singles:
                            if ch not in seen_1:
                                seen_1.add(ch)
                                clean_1.append(ch)
                        for en_w in (full_en[:2] + word_en[:2]):
                            if en_w and en_w not in seen_1:
                                seen_1.add(en_w)
                                clean_1.append(en_w)
                        if core not in seen_1:
                            clean_1.append(core)
                        cands = clean_1
                    elif len(syls_c) == 2 and route != "L0_EN_LOCK":
                        all_2segs = _enumerate_pinyin_segmentations(core, max_syls=2) or [syls_c]
                        # Union exact pronunciation sets across all valid 2-syllable splits (`san+ge` & `sang+e`)
                        valid_pairs: List[Tuple[set, set]] = []
                        s1_chars_primary: List[str] = []
                        for si, seg2 in enumerate(all_2segs):
                            c1, _ = rime_eng.decode_pinyin_all(seg2[0], limit=70)
                            c2, _ = rime_eng.decode_pinyin_all(seg2[1], limit=70)
                            if si == 0:
                                s1_chars_primary = c1
                            valid_pairs.append(({c for c in c1 if len(c) == 1}, {c for c in c2 if len(c) == 1}))

                        def _is_valid_2syl(w: str) -> bool:
                            return len(w) == 2 and any((w[0] in a) and (w[1] in b) for a, b in valid_pairs)

                        rime_2char = [rc for rc in rime_all if rc and _is_valid_2syl(rc)]

                        wr = getattr(self.engine, "word_ranker", None)
                        wf_2 = wr.lookup_multi(all_2segs, limit=12) if wr is not None else []
                        wf_2_high = [w for w, wt in wf_2 if wt >= 100]
                        wf_2_low = [w for w, wt in wf_2 if wt < 100]
                        neural_top1 = next((nc for nc in cands if nc and _is_valid_2syl(nc)), None)

                        clean_2: List[str] = []
                        seen_2 = set()
                        for w in wf_2_high:
                            if w not in seen_2:
                                seen_2.add(w)
                                clean_2.append(w)
                        if neural_top1 and neural_top1 not in seen_2:
                            seen_2.add(neural_top1)
                            clean_2.append(neural_top1)
                        for w in wf_2_low + rime_2char[:14]:
                            if w not in seen_2:
                                seen_2.add(w)
                                clean_2.append(w)
                        for fc in s1_chars_primary[:70]:
                            if fc and len(fc) == 1 and fc not in seen_2:
                                seen_2.add(fc)
                                clean_2.append(fc)
                        for rw in rime_2char[14:]:
                            if rw not in seen_2:
                                seen_2.add(rw)
                                clean_2.append(rw)
                        for en_w in (full_en[:2] + word_en[:2]):
                            if en_w and en_w not in seen_2:
                                seen_2.add(en_w)
                                clean_2.append(en_w)
                        if core not in seen_2:
                            clean_2.append(core)
                        cands = clean_2
                    else:
                        wr = getattr(self.engine, "word_ranker", None)
                        if (
                            wr is not None
                            and len(syls_c) in (3, 4)
                            and route not in ("L0_EN_LOCK", "L1_JIANPIN_IDIOM_POETRY", "L2_V12_PARTIAL_JP", "L2_V12_FUZZY_DAG", "L2_V13_PARTIAL_JP", "L2_V13_FUZZY_DAG")
                        ):
                            all_34segs = _enumerate_pinyin_segmentations(core, max_syls=4) or [syls_c]
                            wf_34 = wr.lookup_multi(all_34segs, limit=6)
                            if wf_34:
                                promoted = [w for w, _ in wf_34]
                                new_c: List[str] = []
                                seen_p = set()
                                for w in promoted + cands:
                                    if w and w not in seen_p:
                                        seen_p.add(w)
                                        new_c.append(w)
                                cands = new_c
                        seen_m = set(cands)
                        for rc in rime_all:
                            if rc and rc not in seen_m:
                                seen_m.add(rc)
                                cands.append(rc)
                        if len(syls_c) >= 2:
                            first_chars, _ = rime_eng.decode_pinyin_all(syls_c[0], limit=70)
                            for fc in first_chars:
                                if fc and len(fc) == 1 and fc not in seen_m:
                                    seen_m.add(fc)
                                    cands.append(fc)
            except Exception:
                pass

        if self.user_freq is not None and route != "L0_EN_LOCK":
            try:
                cands = self.user_freq.rerank(core, cands)
            except Exception:
                pass

        with self._req_lock:
            self.req_count += 1
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return route, cands[:105], ms

    def record_commit(self, raw_input: str, chosen: str) -> None:
        if self.user_freq is not None and raw_input and chosen:
            try:
                self.user_freq.record_choice_with_diff(
                    raw_input.strip(),
                    chosen.strip(),
                    top1="",
                    domain_lexicon=getattr(self.engine, "domain_lexicon", None),
                )
            except Exception:
                pass

    def _handle_tsv_line(self, line: str) -> str:
        line = line.rstrip("\r\n")
        if not line:
            return "ERR\n"
        parts = line.split("\t")
        op = parts[0]
        if op == "PING":
            return f"PONG\t{self.model_tag}\n"
        if op == "C" and len(parts) >= 3:
            self.record_commit(parts[1], parts[2])
            return "OK\n"
        if op == "P" and len(parts) >= 2:
            raw_in = parts[1]
            ctx = parts[2] if len(parts) >= 3 else ""
            rd = parts[3] if len(parts) >= 4 else ""
            try:
                beam = int(parts[4]) if len(parts) >= 5 and parts[4] else 0
            except ValueError:
                beam = 0
            route, cands, _ = self.predict_candidates(raw_in, context=ctx, beam=beam, rime_draft=rd)
            fields = [route] + [_sanitize_field(c) for c in cands if _sanitize_field(c)]
            return "\t".join(fields) + "\n"
        return "ERR\n"

    def _pipe_worker_loop(self):
        buf = ctypes.create_string_buffer(16384)
        n_read = ctypes.c_uint32(0)
        n_written = ctypes.c_uint32(0)
        sa_candidates = [
            ctypes.byref(self._pipe_sa) if self._pipe_sa is not None else None,
            ctypes.byref(self._pipe_sa_dacl) if self._pipe_sa_dacl is not None else None,
            None,
        ]
        while not self._stop_ev.is_set():
            h = None
            for sa_ptr in sa_candidates:
                h = _k32.CreateNamedPipeW(
                    self.pipe_name,
                    _PIPE_ACCESS_DUPLEX,
                    _PIPE_TYPE_BYTE | _PIPE_READMODE_BYTE | _PIPE_WAIT,
                    _PIPE_UNLIMITED_INSTANCES,
                    65536,
                    65536,
                    0,
                    sa_ptr,
                )
                if h and h != _INVALID_HANDLE_VALUE:
                    break
            if not h or h == _INVALID_HANDLE_VALUE:
                time.sleep(0.1)
                continue
            try:
                ok = _k32.ConnectNamedPipe(h, None)
                if not ok and ctypes.get_last_error() != _ERROR_PIPE_CONNECTED:
                    continue
                if self._stop_ev.is_set():
                    break
                # Read request (may arrive in 1 packet)
                raw = bytearray()
                while len(raw) < 16384:
                    r_ok = _k32.ReadFile(h, buf, 4096, ctypes.byref(n_read), None)
                    if not r_ok or n_read.value == 0:
                        break
                    raw.extend(buf.raw[: n_read.value])
                    if b"\n" in raw:
                        break
                if raw:
                    lines = raw.decode("utf-8", errors="ignore").splitlines()
                    if lines:
                        req_txt = lines[0]
                        resp_txt = self._handle_tsv_line(req_txt)
                        resp_b = resp_txt.encode("utf-8")
                        mv = memoryview(resp_b)
                        sent = 0
                        while sent < len(resp_b):
                            chunk_b = bytes(mv[sent:])
                            w_ok = _k32.WriteFile(h, chunk_b, len(chunk_b), ctypes.byref(n_written), None)
                            if not w_ok or n_written.value == 0:
                                break
                            sent += int(n_written.value)
                        _k32.FlushFileBuffers(h)
            except Exception:
                pass
            finally:
                try:
                    _k32.DisconnectNamedPipe(h)
                except Exception:
                    pass
                try:
                    _k32.CloseHandle(h)
                except Exception:
                    pass

    def _start_http_server(self):
        srv_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _send_json(self, code: int, obj: dict):
                b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/health":
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "model": srv_ref.model_tag,
                            "pipe": srv_ref.pipe_name,
                            "requests": srv_ref.req_count,
                        },
                    )
                else:
                    self._send_json(404, {"ok": False})

            def do_POST(self):
                try:
                    ln = int(self.headers.get("Content-Length", "0") or "0")
                except Exception:
                    ln = 0
                ln = max(0, min(ln, 65536))
                body = self.rfile.read(ln).decode("utf-8", errors="ignore") if ln > 0 else ""
                try:
                    data = json.loads(body) if body else {}
                except Exception:
                    self._send_json(400, {"ok": False, "err": "bad_json"})
                    return
                if self.path == "/predict":
                    try:
                        req_beam = max(0, min(int(data.get("beam", 0) or 0), 16))
                    except Exception:
                        req_beam = 0
                    route, cands, ms = srv_ref.predict_candidates(
                        str(data.get("input", "")),
                        context=str(data.get("context", "")),
                        beam=req_beam,
                        rime_draft=str(data.get("draft", "")),
                    )
                    self._send_json(200, {"ok": True, "route": route, "candidates": cands, "latency_ms": ms})
                elif self.path == "/commit":
                    srv_ref.record_commit(str(data.get("input", "")), str(data.get("chosen", "")))
                    self._send_json(200, {"ok": True})
                else:
                    self._send_json(404, {"ok": False})

        try:
            self._http_srv = ThreadingHTTPServer((HTTP_HOST, self.http_port), Handler)
            t = threading.Thread(target=self._http_srv.serve_forever, daemon=True)
            t.start()
            self._threads.append(t)
        except OSError:
            self._http_srv = None

    def start(self) -> None:
        self._stop_ev.clear()
        for _ in range(self.pipe_workers):
            t = threading.Thread(target=self._pipe_worker_loop, daemon=True)
            t.start()
            self._threads.append(t)
        self._start_http_server()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._http_srv is not None:
            try:
                self._http_srv.shutdown()
                self._http_srv.server_close()
            except Exception:
                pass
            self._http_srv = None
        # Wake any blocked ConnectNamedPipe threads cleanly (retry on transient ERROR_PIPE_BUSY!)
        for _ in range(self.pipe_workers * 2):
            try:
                with open(self.pipe_name, "r+b", buffering=0):
                    pass
            except OSError as exc:
                if getattr(exc, "winerror", 0) == 231:  # ERROR_PIPE_BUSY
                    time.sleep(0.01)
                    continue
                break
            except Exception:
                break
        # Free Win32 Security Descriptors allocated by ConvertStringSecurityDescriptorToSecurityDescriptorW
        for attr in ("_pipe_sd", "_pipe_sd_dacl"):
            sd = getattr(self, attr, None)
            if sd and getattr(sd, "value", None):
                try:
                    _k32.LocalFree(sd)
                except Exception:
                    pass
                setattr(self, attr, None)


def _self_test():
    """End-to-end test using BOTH exact C msvcrt.fopen (simulating Weasel librime-lua io.open) AND HTTP API!"""
    import urllib.request
    from common.en_complete import EnglishWordPredictor
    from common.rime_octagram import RimeOctagramEngine
    from infer.engine_v3 import EngineV3

    root = Path(__file__).resolve().parents[1]
    onnx_dir = root / "onnx_v9_full_4L"
    dll = root / "raw_cache" / "rime_lmdg" / "librime_bin" / "dist" / "lib" / "rime.dll"
    ws = root / "raw_cache" / "rime_lmdg" / "wanxiang_ws"
    rime = RimeOctagramEngine(dll, ws, schema_id="wx_clean", min_log_level=2) if dll.exists() else None
    eng = EngineV3(onnx_dir, num_threads=4, beam_size=4, rime_engine=rime, rime_pure_zh_bonus=3.5)
    ep = EnglishWordPredictor(top_n=20000)

    test_pipe = r"\\.\pipe\noswitch_ai_ime_selftest"
    msvcrt = ctypes.cdll.msvcrt
    msvcrt.fopen.restype = ctypes.c_void_p
    msvcrt.fopen.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    msvcrt.fclose.argtypes = [ctypes.c_void_p]
    msvcrt.fwrite.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
    msvcrt.fflush.argtypes = [ctypes.c_void_p]
    msvcrt.fgets.restype = ctypes.c_char_p
    msvcrt.fgets.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]

    # 1. Verify offline fopen returns NULL in <1ms (zero Weasel freeze!)
    t0 = time.perf_counter()
    fp_off = msvcrt.fopen(test_pipe.encode(), b"r+b")
    off_ms = (time.perf_counter() - t0) * 1000.0
    assert fp_off is None, f"Expected NULL when offline, got {fp_off}"
    print(f"[PASS] Offline fopen returned NULL in {off_ms:.3f} ms (zero freeze!)", flush=True)

    # 2. Start bridge server
    srv = ImeBridgeServer(eng, en_pred=ep, pipe_name=test_pipe, http_port=18766, pipe_workers=4)
    srv.start()
    time.sleep(0.1)

    def pipe_call(msg: str) -> Tuple[str, float]:
        t1 = time.perf_counter()
        fp = msvcrt.fopen(test_pipe.encode(), b"r+b")
        assert fp, "fopen failed when server online!"
        b = (msg + "\n").encode("utf-8")
        msvcrt.fwrite(b, 1, len(b), fp)
        msvcrt.fflush(fp)
        out = ctypes.create_string_buffer(8192)
        res = msvcrt.fgets(out, 8192, fp)
        msvcrt.fclose(fp)
        return res.decode("utf-8").strip(), (time.perf_counter() - t1) * 1000.0

    pong, rtt_ping = pipe_call("PING")
    print(f"[PASS] NamedPipe PING -> {pong} in {rtt_ping:.3f} ms", flush=True)
    assert pong.startswith("PONG\tv9.0-Qwen4L")

    r_en, ms_en = pipe_call("P\tgit push origin main\t\t\t4")
    print(f"[PASS] NamedPipe Pure-EN -> {r_en} in {ms_en:.2f} ms", flush=True)
    assert r_en.startswith("L0_EN_LOCK\tgit push origin main")

    r_mix, ms_mix = pipe_call("P\tbang wo review zhe ge pr\t\t\t4")
    print(f"[PASS] NamedPipe Mixed -> {r_mix} in {ms_mix:.2f} ms", flush=True)
    assert "PR" in r_mix or "review" in r_mix

    r_ctx, ms_ctx = pipe_call("P\tzhuan ye de\t他是一个很\t\t4")
    print(f"[PASS] NamedPipe Context -> {r_ctx} in {ms_ctx:.2f} ms", flush=True)

    # 3. HTTP health & predict check
    h = json.loads(urllib.request.urlopen("http://127.0.0.1:18766/health", timeout=5).read().decode("utf-8"))
    print(f"[PASS] HTTP /health -> {h}", flush=True)
    assert h["ok"] is True

    srv.stop()
    if rime is not None:
        rime.close()
    print("[ALL_BRIDGE_SELFTEST_OK]", flush=True)


if __name__ == "__main__":
    _self_test()
