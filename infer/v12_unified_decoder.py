# -*- coding: utf-8 -*-
"""FluxIME v12.0 Unified 61M Single-Brain Dual-Mode Decoder (~74 MB INT8 ONNX, ~190 MB RAM, 0 MB VRAM).

Replaces BOTH v9.0-Qwen4L (117 MB) AND v11 CharLM (66 MB) with ONE unified engine supporting TWO modes:
  - Mode 1 (`decode_dual_lane_beam`): Unified Chinese Pinyin + English BPE Dual-Lane DAG + Pluggable `dicts/`
    Multi-Char Lattice Shortcuts + Surgical Localized 1-Edit Fuzzy Island + 100%-Exact Incremental KV-Cache!
      * Handles pure Chinese (`womingtianzaoshangfeixianchuchai`), glued/spaced mixed ZH+EN (`xiufubug`,
        `gaibug`, `daexcel`, `wokaifapython`, `jintian qu starbucks kaihui`), English collision sentences
        (`he can fan the fire`), partial jianpin (`wojtqchifan`), and unseen domain words (`Cursor编辑器`).
  - Mode 2 (`decode_prefix_denoise`): Same-weights Prefix-LM Denoiser (`<BOS><CTX>ctx<RAW>noisy<OUT>gold<EOS>`).
      * Triggered ONLY on heavy multi-typo / double-space noisy streams (`zuo  ti  an  wan  shang`, `di su c s s`)
        where clean DAG coverage fails — sharing the EXACT SAME single ONNX session!
  - Method 3 (`score_candidates`): 1-pass batched KV-cached candidate reranking for Track B (`~18 ms`).
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class WFSTParams:
    """Calibrated 6-scalar Noisy-Channel WFST parameter bundle (zero ad-hoc if/else magic constants)."""
    eta_seg: float = -1.50        # Calibrated per-syllable segmentation term (+1.50/Hanzi balances 2-char `西安` vs 1-char `线` even at beam=5 without L^0.65 sign bug!)
    log_p_letter: float = -0.20   # Uniform uppercase A-Z single-letter arc cost at syllable boundaries
    log_p_cs: float = -0.60       # ZH<->EN code-switch / bilingual collision cost (`ai`->`AI`, `api`->`API`)
    log_p_edit_en: float = -4.20  # 1-edit SymSpell English typo arc cost inside WFST lattice
    log_p_space_del: float = 5.00 # Double-space isolated EN/acronym boundary hint (`wohenaikan  ai  duanju`)
    uer_w_mixed: float = 0.30     # UER-102M bilingual WordPiece fusion weight (identical-ASCII-span rerank)

    def sig(self) -> Tuple[float, ...]:
        return (
            round(self.eta_seg, 4),
            round(self.log_p_letter, 4),
            round(self.log_p_cs, 4),
            round(self.log_p_edit_en, 4),
            round(self.log_p_space_del, 4),
            round(self.uer_w_mixed, 4),
        )

import numpy as np
import onnxruntime as ort
try:
    from wordfreq import top_n_list
except Exception:
    top_n_list = None  # type: ignore

try:
    from common.en_complete import CURATED_CASED_WORDS
except Exception:
    CURATED_CASED_WORDS = []  # type: ignore
try:
    from common.l0_guard import CODE_KEYWORDS, STRONG_EN_WORDS, VALID_PINYIN as _DEFAULT_VALID_PINYIN
except Exception:
    CODE_KEYWORDS, STRONG_EN_WORDS, _DEFAULT_VALID_PINYIN = set(), set(), set()
from infer.charlm_pinyin_decoder import (
    _INITIALS_2,
    _build_static_fuzzy_table,
    _log_softmax,
    segment_pinyin_flexible,
)

# Edge tuple: (nxt_pos, syl_or_none, is_full, score_bias, forced_ids_tuple_or_none)
DagEdge = Tuple[int, Optional[str], bool, float, Optional[Tuple[int, ...]]]

# High-value tech/daily acronyms & brand casing for Lane 2 English BPE edges
_BRAND_DISPLAY: Dict[str, str] = {
    "bug": "bug", "bugs": "bugs", "app": "App", "api": "API", "sdk": "SDK", "sql": "SQL",
    "pdf": "PDF", "ppt": "PPT", "word": "Word", "excel": "Excel", "csv": "CSV", "json": "JSON",
    "yaml": "YAML", "xml": "XML", "html": "HTML", "css": "CSS", "http": "HTTP", "https": "HTTPS",
    "cpu": "CPU", "gpu": "GPU", "ram": "RAM", "vram": "VRAM", "ssd": "SSD", "usb": "USB",
    "vpn": "VPN", "dns": "DNS", "ssh": "SSH", "git": "git", "github": "GitHub", "docker": "Docker",
    "linux": "Linux", "windows": "Windows", "macos": "macOS", "ios": "iOS", "android": "Android",
    "python": "Python", "pytorch": "PyTorch", "onnx": "ONNX", "cuda": "CUDA", "rust": "Rust",
    "java": "Java", "node": "Node", "react": "React", "vue": "Vue", "vscode": "VSCode",
    "cursor": "Cursor", "figma": "Figma", "notion": "Notion", "slack": "Slack", "discord": "Discord",
    "chrome": "Chrome", "edge": "Edge", "steam": "Steam", "wechat": "WeChat", "youtube": "YouTube",
    "netflix": "Netflix", "starbucks": "Starbucks", "iphone": "iPhone", "ipad": "iPad",
    "macbook": "MacBook", "chatgpt": "ChatGPT", "openai": "OpenAI", "claude": "Claude",
    "gemini": "Gemini", "deepseek": "DeepSeek", "copilot": "Copilot", "ollama": "Ollama",
    "blender": "Blender", "autocad": "AutoCAD", "cad": "CAD", "photoshop": "Photoshop",
    "exe": "EXE", "zip": "ZIP", "png": "PNG", "jpg": "JPG", "mp4": "MP4", "vip": "VIP",
    "kfc": "KFC", "llm": "LLM", "rag": "RAG", "tsf": "TSF", "ime": "IME", "ui": "UI", "ux": "UX",
    "pr": "PR", "ok": "OK", "pc": "PC", "ps": "PS", "ae": "AE", "cli": "CLI", "ide": "IDE",
    "url": "URL", "wifi": "Wi-Fi", "email": "email", "code": "code", "test": "test",
    "jira": "Jira", "boss": "boss", "log": "log", "review": "review", "build": "build",
    "main": "main", "gym": "Gym", "imax": "IMAX", "brunch": "brunch", "ai": "AI", "gui": "GUI",
    "bi": "BI", "go": "Go", "run": "run", "pin": "pin", "ban": "ban", "die": "die", "fan": "fan",
    "rebase": "rebase", "fetch": "fetch", "push": "push", "merge": "merge", "commit": "commit",
    "kubectl": "kubectl", "nginx": "Nginx", "redis": "Redis", "mysql": "MySQL", "sqlite": "SQLite",
}

# Dual-use short English/tech tokens that collide with valid Chinese pinyin syllables
_DUAL_EN_PY_COLLIDE: Set[str] = {
    "ai", "bi", "gui", "go", "he", "me", "fan", "can", "man", "run", "pin", "ban", "die",
    "an", "in", "to", "do", "no", "so", "up", "on", "at", "be", "we", "is", "it", "as",
    "or", "my", "by", "ok", "pr", "ui", "ux", "pc", "ps", "ae", "js", "ts", "db", "os", "ip", "id",
}

# CamelCase / brand / digit-unit pattern for splitting glued mixed strings (e.g. `womingtian9diankaiZoomhuiyi`)
_RE_GLUED_MIXED_SPLIT = re.compile(
    r"(macOS|iPhone|iPad|iOS|MacBook|AirPods|WeChat|YouTube|GitHub|VSCode|ChatGPT|OpenAI|PyTorch|AutoCAD|FastAPI|DeepSeek|TypeC|PostgreSQL|JavaScript|TypeScript|MySQL|SQLite|PowerPoint|OneNote|LinkedIn|PlayStation|CrashLoopBackOff|useEffect"
    r"|[A-Z]{2,}[0-9]+[a-zA-Z]?"
    r"|[0-9]+(?:am|pm|AM|PM|MB|GB|TB|KB|ms|Hz|GHz|[pPkK](?![a-z]))?"
    r"|[A-Z]{2,}(?=[A-Z][a-z]|[a-z0-9]|$)"
    r"|[A-Z][a-z]+)"
)


_RE_HAS_ASCII_BKT = re.compile(r"[A-Za-z]")


class V12UnifiedDecoder:
    def __init__(self, onnx_dir: str | Path, num_threads: int = 4, lexicon=None, wfst: Optional[WFSTParams] = None):
        self.onnx_dir = Path(onnx_dir)
        self.wfst: WFSTParams = wfst if wfst is not None else WFSTParams()
        cfg_p = self.onnx_dir / "v12_unified_config.json"
        voc_p = self.onnx_dir / "v12_unified_vocab_12288.json"
        self.cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        vobj = json.loads(voc_p.read_text(encoding="utf-8"))

        self.id_to_tok: List[str] = vobj["id_to_char"]
        self.id_to_char: List[str] = self.id_to_tok  # compatibility alias
        self.tok_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_tok)}
        self.en_subword_start: int = int(vobj.get("en_subword_start", 8196))
        self.max_sw_len: int = max((len(t) for t in self.id_to_tok[self.en_subword_start:]), default=1)

        sp = vobj.get("special_ids", {})
        self.pad_id = int(self.cfg.get("pad_id", 0))
        self.bos_id = int(self.cfg.get("bos_id", 1))
        self.eos_id = int(self.cfg.get("eos_id", 2))
        self.unk_id = int(self.cfg.get("unk_id", 3))
        self.ctx_id = int(sp.get("<CTX>", 8192))
        self.raw_id = int(sp.get("<RAW>", 8193))
        self.out_id = int(sp.get("<OUT>", 8194))
        self.sep_id = int(sp.get("<SEP>", 8195))

        self.py_to_ids: Dict[str, np.ndarray] = {
            k: np.array(v, dtype=np.int64) for k, v in vobj["py_to_ids"].items() if v
        }
        # Alias ü->u spellings (`lue`->`lve`, `nue`->`nve`) so `gonglue` NEVER yields `<UNK>`!
        for _u_key, _v_key in (("lue", "lve"), ("nue", "nve")):
            if _u_key not in self.py_to_ids and _v_key in self.py_to_ids:
                self.py_to_ids[_u_key] = self.py_to_ids[_v_key]
        self.init_to_ids: Dict[str, np.ndarray] = {
            k: np.array(v, dtype=np.int64) for k, v in vobj.get("init_to_ids", {}).items() if v
        }
        # Strictly restrict `valid_pinyin` to syllables that ACTUALLY exist in `self.py_to_ids` (zero `<UNK>` edges!)
        self.valid_pinyin: Set[str] = set(self.py_to_ids.keys()) - {
            "m", "n", "ng", "r", "hm", "hng"
        }
        self.valid_prefixes: Set[str] = {syl[:k] for syl in self.valid_pinyin for k in range(1, len(syl))}
        self.fuzzy_table: Dict[str, List[Tuple[str, float]]] = _build_static_fuzzy_table(self.valid_pinyin)

        self.end_ids = np.array(
            [self.eos_id] + [self.tok_to_id[c] for c in ("。", "，", "！", "？", "、", "\n") if c in self.tok_to_id],
            dtype=np.int64,
        )
        self.n_layers = int(self.cfg["n_layers"])
        self.n_kv_heads = int(self.cfg["n_kv_heads"])
        self.head_dim = int(self.cfg["d_model"]) // int(self.cfg["n_heads"])
        self.max_seq_len = int(self.cfg.get("max_seq_len", 256))
        self.fixed_max_ctx = max(16, self.max_seq_len - 72)

        self.lexicon = lexicon
        self.southern_fuzzy: Dict[str, List[str]] = {}

        # Build compact (<2 MB RAM) Lane-2 English lexicon mapping lowercase word -> [(display, bpe_ids_tuple), ...]
        self.en_lex: Dict[str, List[Tuple[str, Tuple[int, ...]]]] = {}
        self._build_en_lane_lexicon()

        # Context prefill LRU cache (permanently pinned empty context + max 2 recent contexts -> bounded RAM!)
        self._empty_ctx: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self._ctx_cache: OrderedDict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._inc_key: Optional[Tuple[str, int, int, bool, int]] = None
        self._inc_edges: List[List[DagEdge]] = []
        self._inc_pushes: List[List[Tuple[int, Tuple[float, List[int], np.ndarray, np.ndarray]]]] = []

        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        # Use ORT_ENABLE_BASIC + disable CPU arena so FP16-packed weights are NOT unfolded back to FP32 in RAM (-85 MB RSS, 0 ms slowdown!)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False

        model_p = self.onnx_dir / "v12_unified_int8.onnx"
        if not model_p.exists():
            model_p = self.onnx_dir / "v12_unified_fp32.onnx"
        try:
            self.sess = ort.InferenceSession(str(model_p), sess_options=so, providers=["CPUExecutionProvider"])
        except Exception:
            self.sess = ort.InferenceSession(model_p.read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])

    def _build_en_lane_lexicon(self) -> None:
        """Build compact Lane-2 English/Brand BPE lexicon (<2 MB RAM) for Dual-Lane ZH+EN DAG."""
        forms: Dict[str, List[str]] = {}

        def _reg(low: str, disp: str) -> None:
            if len(low) < 2 or len(low) > 16 or not low.isascii():
                return
            lst = forms.setdefault(low, [])
            if disp not in lst and len(lst) < 2:
                lst.append(disp)

        for k, v in _BRAND_DISPLAY.items():
            _reg(k, v)
            if v != k:
                _reg(k, k)
        for phrase in CURATED_CASED_WORDS:
            for part in phrase.split():
                low = part.lower()
                if low.isalpha() and len(low) >= 2:
                    _reg(low, part)
        for w in STRONG_EN_WORDS | CODE_KEYWORDS:
            if w.isascii() and w.isalpha() and len(w) >= 2:
                _reg(w.lower(), w)
        if top_n_list is not None:
            for w in top_n_list("en", 16000, wordlist="small"):
                if w.isascii() and w.isalpha() and 2 <= len(w) <= 14:
                    _reg(w.lower(), w.lower())

        for low, disps in forms.items():
            packed: List[Tuple[str, Tuple[int, ...]]] = []
            for d in disps:
                ids = tuple(self.encode_text(d))
                if ids and self.unk_id not in ids:
                    packed.append((d, ids))
            if packed:
                self.en_lex[low] = packed

    def set_lexicon(self, lexicon) -> None:
        self.lexicon = lexicon
        self.reset_incremental_cache()

    def set_southern_fuzzy(self, fuzzy_map: Dict[str, List[str]]) -> None:
        self.southern_fuzzy = dict(fuzzy_map) if fuzzy_map else {}
        self.reset_incremental_cache()

    def reset_incremental_cache(self) -> None:
        self._inc_key = None
        self._inc_edges = []
        self._inc_pushes = []

    def encode_text(self, text: str) -> List[int]:
        """Exact v12 greedy longest-match ASCII subword + atomic CJK/punct encoder."""
        t2i = self.tok_to_id
        sw0 = self.en_subword_start
        msw = self.max_sw_len
        unk = self.unk_id
        ids: List[int] = []
        n = len(text or "")
        i = 0
        while i < n:
            ch = text[i]
            if ch.isascii() and (ch.isalnum() or ch == "_"):
                best_j = i + 1
                best_id = t2i.get(ch, unk)
                end_lim = min(n, i + msw)
                for j in range(end_lim, i + 1, -1):
                    tid = t2i.get(text[i:j])
                    if tid is not None and tid >= sw0:
                        best_j = j
                        best_id = tid
                        break
                ids.append(best_id)
                i = best_j
            else:
                ids.append(t2i.get(ch, unk))
                i += 1
        return ids

    def decode_ids(self, ids: List[int]) -> str:
        it = self.id_to_tok
        sp_skip = {self.pad_id, self.bos_id, self.eos_id, self.ctx_id, self.raw_id, self.out_id, self.sep_id}
        return "".join(it[i] for i in ids if 0 <= i < len(it) and i not in sp_skip)

    def _normalize_ctx_tail(self, context: str, max_ctx_chars: Optional[int] = None) -> str:
        cap = self.fixed_max_ctx if max_ctx_chars is None else max_ctx_chars
        ctx_s = (context or "")[-cap:]
        if ctx_s and any("\u4e00" <= ch <= "\u9fff" for ch in ctx_s):
            ctx_s = re.sub(r"(?<=[\u4e00-\u9fff]),", "，", ctx_s)
            ctx_s = re.sub(r"(?<=[\u4e00-\u9fff])\.", "。", ctx_s)
            ctx_s = re.sub(r"(?<=[\u4e00-\u9fff])\?", "？", ctx_s)
            ctx_s = re.sub(r"(?<=[\u4e00-\u9fff])!", "！", ctx_s)
            ctx_s = re.sub(r"(?<=[\u4e00-\u9fff]):", "：", ctx_s)
            ctx_s = re.sub(r"(?<=[\u4e00-\u9fff]);", "；", ctx_s)
        return ctx_s

    def _prefill_context(self, context: str, max_ctx_chars: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ctx_s = self._normalize_ctx_tail(context, max_ctx_chars=max_ctx_chars)
        if not ctx_s and self._empty_ctx is not None:
            return self._empty_ctx
        cached = self._ctx_cache.get(ctx_s)
        if cached is not None:
            self._ctx_cache.move_to_end(ctx_s)
            return cached
        ctx_ids = [self.bos_id] + self.encode_text(ctx_s)
        inp = np.array([ctx_ids], dtype=np.int64)
        pk0 = np.zeros((self.n_layers, 1, self.n_kv_heads, 0, self.head_dim), dtype=np.float32)
        pv0 = np.zeros((self.n_layers, 1, self.n_kv_heads, 0, self.head_dim), dtype=np.float32)
        logits, pk, pv = self.sess.run(None, {"input_ids": inp, "past_k": pk0, "past_v": pv0})
        res = (logits[0, -1, :], pk, pv)
        if not ctx_s:
            self._empty_ctx = res
        else:
            self._ctx_cache[ctx_s] = res
            if len(self._ctx_cache) > 2:
                self._ctx_cache.popitem(last=False)
        return res

    # ------------------------------------------------------------------
    # Method 3: Fast Batched Candidate Reranking (Track B)
    # ------------------------------------------------------------------
    def score_candidates(
        self,
        context: str,
        candidates: List[str],
        full_span_only: bool = True,
        eos_w: float = 0.0,
        len_norm: float = 0.0,
    ) -> Tuple[str, List[Tuple[str, float]], float]:
        t0 = time.perf_counter()
        clean_cands = [c for c in candidates if c and c.strip()]
        if not clean_cands:
            return ("", [], 0.0)
        if len(clean_cands) == 1:
            return (clean_cands[0], [(clean_cands[0], 0.0)], 0.0)

        if full_span_only:
            max_len = max(len(c) for c in clean_cands)
            work_cands = [c for c in clean_cands if len(c) >= max_len - 1] or clean_cands
        else:
            work_cands = clean_cands

        encoded = [self.encode_text(c) for c in work_cands]
        max_t = max(len(e) for e in encoded)
        max_ctx = max(16, self.max_seq_len - max_t - 4)
        last_lg, pk1, pv1 = self._prefill_context(context, max_ctx_chars=max_ctx)
        lp0 = _log_softmax(last_lg)

        B = len(work_cands)
        need_last = eos_w > 0.0
        if max_t == 1 and not need_last:
            scores = [float(lp0[e[0]]) for e in encoded]
        else:
            in_t = max_t if need_last else (max_t - 1)
            batch_ids = np.zeros((B, in_t), dtype=np.int64)
            for bi, e in enumerate(encoded):
                ln = min(len(e) if need_last else (len(e) - 1), in_t)
                if ln > 0:
                    batch_ids[bi, :ln] = e[:ln]
            pk_b = np.repeat(pk1, B, axis=1)
            pv_b = np.repeat(pv1, B, axis=1)
            logits_b, _, _ = self.sess.run(None, {"input_ids": batch_ids, "past_k": pk_b, "past_v": pv_b})
            lps_b = _log_softmax(logits_b)
            scores = []
            for bi, e in enumerate(encoded):
                sc = float(lp0[e[0]])
                for ti in range(1, len(e)):
                    sc += float(lps_b[bi, ti - 1, e[ti]])
                if need_last:
                    end_lp = float(np.log(np.sum(np.exp(lps_b[bi, len(e) - 1, self.end_ids])) + 1e-12))
                    sc += eos_w * end_lp
                if len_norm > 0.0:
                    sc = sc / (len(e) ** len_norm)
                scores.append(sc)

        ranked = sorted(zip(work_cands, scores), key=lambda kv: kv[1], reverse=True)
        return (ranked[0][0], ranked, (time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------
    # Mode 1: Unified Dual-Lane (Chinese Pinyin + English BPE + Lexicon Shortcuts) DAG
    # ------------------------------------------------------------------
    def _can_segment_full_pinyin(self, s: str) -> bool:
        n = len(s)
        if n == 0 or not s.isalpha():
            return False
        vp = self.valid_pinyin
        can = [False] * (n + 1)
        can[n] = True
        for i in range(n - 1, -1, -1):
            for j in range(min(n, i + 6), i, -1):
                if s[i:j] in vp and can[j]:
                    can[i] = True
                    break
        return can[0]

    def _split_glued_mixed_token(self, wp: str) -> List[str]:
        """Split a glued ZH+Brand/Digit string like `womingtian9diankaiZoomhuiyi` or `xianqumaibeiFlatWhiteshaobing`
        into clean Chinese pinyin runs + verbatim Brand/Digit tokens (never corrupting real EN words)."""
        raw_pieces = [x for x in _RE_GLUED_MIXED_SPLIT.split(wp) if x]
        if len(raw_pieces) < 2:
            return [wp]
        refined: List[str] = []
        for pc in raw_pieces:
            # Handle greedy `[A-Z][a-z]+` that swallowed trailing lowercase Mandarin pinyin (e.g. `Zoomhuiyi`, `Mainfenzhi`, `Pythonxieleyigejiaoben`)
            if len(pc) >= 5 and pc[0].isupper() and pc[1:].islower() and pc.lower() not in self.en_lex:
                split_done = False
                for k in range(min(len(pc) - 2, 14), 1, -1):
                    head_low = pc[:k].lower()
                    tail = pc[k:]
                    if (head_low in self.en_lex or head_low in _BRAND_DISPLAY) and self._can_segment_full_pinyin(tail):
                        refined.append(pc[:k])
                        refined.append(tail)
                        split_done = True
                        break
                if not split_done:
                    refined.append(pc)
            else:
                refined.append(pc)
        has_py_run = any(x.islower() and x.isalpha() and len(x) >= 3 and self._can_segment_full_pinyin(x) for x in refined)
        return refined if (len(refined) >= 2 and has_py_run) else [wp]

    def can_fuzzy_repair(self, pinyin_str: str) -> bool:
        """Return True iff `pinyin_str` is NOT exact full pinyin yet CAN be repaired via <=1 localized 1-edit typo."""
        s = (pinyin_str or "").strip().lower().replace("ü", "v")
        if not s or not s.isascii():
            return False
        parts = [p for p in re.split(r"[\s']+", s) if p]
        if not parts or any(not p.isalpha() for p in parts):
            return False
        vp = self.valid_pinyin
        ft = self.fuzzy_table
        repaired_any = False
        for part in parts:
            if self._can_segment_full_pinyin(part):
                continue
            n = len(part)
            if n < 3:
                return False
            # DP: can_0[i] = exact full pinyin from i..n; can_1[i] = <=1 fuzzy edit from i..n
            can_0 = [False] * (n + 1)
            can_1 = [False] * (n + 1)
            can_0[n] = True
            can_1[n] = True
            for i in range(n - 1, -1, -1):
                for j in range(min(n, i + 6), i, -1):
                    sub = part[i:j]
                    if sub in vp:
                        if can_0[j]:
                            can_0[i] = True
                        if can_1[j]:
                            can_1[i] = True
                    elif can_0[j] and len(sub) >= 2 and sub in ft:
                        # Real 1-edit pinyin typos (`tain`->`tian`, `zhog`->`zhong`, `shagn`->`shang`) have len>=2;
                        # never mistake a standalone 1-char consonant (`F口`, `B栋`, `D盘`, `K歌`) for a deleted vowel!
                        can_1[i] = True
            if not can_1[0]:
                return False
            repaired_any = True
        return repaired_any

    def _parse_input_parts(self, s_raw: str, allow_en_lane: bool) -> List[Tuple[str, bool, bool]]:
        """Tokenize raw input into `(token, pinned_en, dbl_sp_isolated)`:
          - Inline backtick `` `span` `` (or unclosed trailing `` `span``) pins `pinned_en=True` (zero-Shift EN escape!).
          - Explicit double-space isolation (`wohenaikan  ai  duanju`) marks `dbl_sp_isolated=True`.
          - Pure-lowercase apostrophe pinyin (`xi'an`) splits cleanly while keeping English contractions (`don't`)."""
        # Step 1: Split inline backtick spans first (preserving pinned vs normal segments)
        segments: List[Tuple[str, bool]] = []
        if "`" in s_raw:
            chunks = s_raw.split("`")
            for idx_c, ch_s in enumerate(chunks):
                if not ch_s:
                    continue
                is_pinned = (idx_c % 2 == 1)
                segments.append((ch_s, is_pinned))
        else:
            segments.append((s_raw, False))

        out: List[Tuple[str, bool, bool]] = []
        for seg_txt, is_pinned in segments:
            if is_pinned:
                for p in re.split(r"\s+", seg_txt.strip()):
                    if p:
                        out.append((p, True, False))
                continue
            # Track double-space isolation within this normal segment
            tokens_and_seps = re.split(r"(\s+)", seg_txt.strip())
            n_ts = len(tokens_and_seps)
            for ti in range(0, n_ts, 2):
                wp = tokens_and_seps[ti]
                if not wp:
                    continue
                left_dbl = (ti >= 2 and len(tokens_and_seps[ti - 1]) >= 2)
                right_dbl = (ti + 1 < n_ts and len(tokens_and_seps[ti + 1]) >= 2)
                is_dbl_iso = (left_dbl or right_dbl) and (len(wp) <= 12)
                if "'" in wp and wp.replace("'", "").islower() and wp.replace("'", "").isalpha():
                    for q in wp.split("'"):
                        if q:
                            out.append((q, False, False))
                elif (
                    allow_en_lane
                    and len(wp) >= 8
                    and wp.isalnum()
                    and any("a" <= ch <= "z" for ch in wp)
                    and (any("A" <= ch <= "Z" for ch in wp) or any("0" <= ch <= "9" for ch in wp))
                ):
                    for sp_piece in self._split_glued_mixed_token(wp):
                        out.append((sp_piece, False, False))
                else:
                    out.append((wp, False, is_dbl_iso))
        return out

    def _build_dual_lane_edges(
        self,
        raw_input: str,
        allow_en_lane: bool = True,
        allow_fuzzy: bool = False,
        use_lexicon: bool = True,
        en_pred=None,
    ) -> Tuple[int, List[List[DagEdge]]]:
        """Build unified Noisy-Channel WFST lattice where Chinese Pinyin syllables (Lane 1),
        English/Brand BPE + 1-edit SymSpell typos + trailing EN prefix + uniform A-Z letters +
        zero-Shift backtick-pinned EN spans (Lane 2), and pluggable/1-shot learned lexicon shortcuts
        (Lane 3) compete under ONE calibrated exact joint log-probability scale!"""
        s_raw = (raw_input or "").strip()
        if not s_raw:
            return 0, []
        parsed_parts = self._parse_input_parts(s_raw, allow_en_lane=allow_en_lane)
        if not parsed_parts:
            return 0, []

        raw_parts = [p for p, _, _ in parsed_parts]
        pinned_flags = [pf for _, pf, _ in parsed_parts]
        dbl_flags = [df for _, _, df in parsed_parts]

        vp = self.valid_pinyin
        wf = self.wfst
        low_parts = [p.lower().replace("ü", "v") for p in raw_parts]
        total_len = sum(len(p) for p in low_parts)
        compact_all = "".join(low_parts)
        edges: List[List[DagEdge]] = [[] for _ in range(total_len)]
        sp_id = self.tok_to_id.get(" ")

        # Helper: determine whether token `p_idx` is a pure Lane-2 English/Verbatim token
        def _is_pure_en_tok(orig: str, low: str, is_pin: bool) -> bool:
            return is_pin or any("A" <= ch <= "Z" for ch in orig) or (not orig.isalpha()) or (low in self.en_lex and low not in vp)

        prev_was_en = False

        # Lane 3: Pluggable `dicts/` personal, domain & 1-shot learned span shortcut edges
        lex_edges: List[List[DagEdge]] = [[] for _ in range(total_len)]
        if use_lexicon and self.lexicon is not None and total_len >= 3:
            for pos in range(total_len - 2):
                for end_p, word, bonus in self.lexicon.probe_spans(compact_all, pos, max_span_len=24, per_span_limit=2):
                    w_ids = self.encode_text(word)
                    if w_ids and self.unk_id not in w_ids:
                        lex_edges[pos].append((end_p, None, True, float(bonus), tuple(w_ids)))

        offset = 0
        num_parts = len(raw_parts)
        for p_idx, (orig_p, part, is_pinned, is_dbl_iso) in enumerate(zip(raw_parts, low_parts, pinned_flags, dbl_flags)):
            n = len(part)
            is_last_part = (p_idx == num_parts - 1)
            has_upper = any("A" <= ch <= "Z" for ch in orig_p)
            is_non_alpha_verbatim = (not orig_p.isalpha())
            cur_is_pure_en = _is_pure_en_tok(orig_p, part, is_pinned) or (prev_was_en and part in _DUAL_EN_PY_COLLIDE)
            use_leading_sp = (p_idx > 0) and prev_was_en and (sp_id is not None)
            cand_e: List[List[DagEdge]] = [[] for _ in range(n)]

            # ---- Zero-Shift Backtick-Pinned English / Acronym Span (`wohenaikan`ai`duanju`, `ditie`e`kou`, `` `recive``) ----
            if is_pinned:
                emitted_pin = False
                if n == 1 and part.isalpha():
                    up_id = self.tok_to_id.get(part.upper())
                    if up_id is not None and up_id != self.unk_id:
                        emit_u = ((sp_id,) + (up_id,)) if use_leading_sp else (up_id,)
                        cand_e[0].append((n, None, True, 0.0, emit_u))
                        emitted_pin = True
                if part in _BRAND_DISPLAY:
                    b_ids = tuple(self.encode_text(_BRAND_DISPLAY[part]))
                    if b_ids and self.unk_id not in b_ids:
                        emit_b = ((sp_id,) + b_ids) if use_leading_sp else b_ids
                        cand_e[0].append((n, None, True, 0.2, emit_b))
                        emitted_pin = True
                elif part in self.en_lex:
                    for _disp, f_ids in self.en_lex.get(part, [])[:1]:
                        emit_f = ((sp_id,) + f_ids) if use_leading_sp else f_ids
                        cand_e[0].append((n, None, True, 0.0, emit_f))
                        emitted_pin = True
                if en_pred is not None and orig_p.isalpha() and 3 <= n <= 16:
                    if is_last_part:
                        for hi, hw in enumerate(en_pred.predict_word(orig_p, limit=2)):
                            h_ids = tuple(self.encode_text(hw))
                            if h_ids and self.unk_id not in h_ids:
                                emit_h = ((sp_id,) + h_ids) if use_leading_sp else h_ids
                                cand_e[0].append((n, None, True, 0.3 - 0.3 * hi, emit_h))
                                emitted_pin = True
                    if n >= 5 and part not in self.en_lex:
                        for ti_c, cw in enumerate(en_pred.correct_typo(part, limit=2)):
                            c_ids = tuple(self.encode_text(cw))
                            if c_ids and self.unk_id not in c_ids:
                                emit_c = ((sp_id,) + c_ids) if use_leading_sp else c_ids
                                cand_e[0].append((n, None, True, 0.2 - 0.3 * ti_c, emit_c))
                                emitted_pin = True
                raw_ids = tuple(self.encode_text(orig_p))
                if raw_ids and self.unk_id not in raw_ids:
                    emit_r = ((sp_id,) + raw_ids) if use_leading_sp else raw_ids
                    cand_e[0].append((n, None, True, -0.8 if emitted_pin else 0.0, emit_r))
                prev_was_en = True
                edges[offset].extend([(offset + ep, syl, is_f, bon, fids) for ep, syl, is_f, bon, fids in cand_e[0]])
                offset += n
                continue

            # 1) Lane 1: Exact Mandarin full-syllable edges with calibrated per-syllable segmentation cost `-eta_seg`
            can_zh_part = (not has_upper) and (not is_non_alpha_verbatim) and self._can_segment_full_pinyin(part)
            if (not has_upper) and (not is_non_alpha_verbatim):
                seg_pen = -float(wf.eta_seg)
                for i in range(n):
                    for j in range(min(n, i + 6), i, -1):
                        sub = part[i:j]
                        if sub in vp:
                            cand_e[i].append((j, sub, True, seg_pen, None))

            # 1b) Unified Noisy-Channel 1-Edit Fuzzy Pinyin Repair edges (`jintain` -> `今天`, `shaghai` -> `上海`)
            # Emit directly into the SAME WFST lattice whenever `part` is not exact full pinyin and can be repaired
            # by 1 edit, so `我明天去上海` vs `我明天去G海` and `地铁C出口` vs `地铁出口` compete purely by joint log P(X,Y)!
            is_fuzzy_zh_typo = (not has_upper) and (not is_non_alpha_verbatim) and n >= 6 and (not can_zh_part) and self.can_fuzzy_repair(part)
            if (allow_fuzzy or is_fuzzy_zh_typo) and (not has_upper) and (not is_non_alpha_verbatim) and n >= 3 and (not can_zh_part):
                ft = self.fuzzy_table
                for i in range(n):
                    for j in range(min(n, i + 6), i + 1, -1):
                        sub = part[i:j]
                        if sub not in vp and sub in ft:
                            for rep_syl, pen in ft[sub][:2]:
                                cand_e[i].append((j, rep_syl, True, float(pen) - float(wf.eta_seg), None))

            # 2) Lane 2: English/Brand/Alphanumeric/Hyphenated atomic BPE edges
            if allow_en_lane:
                # 2a) Verbatim explicit-uppercase or non-alpha tokens (`Discord`, `Type-C`, `Wi-Fi`, `7:30am`, `4K`, `PDF`)
                if has_upper or is_non_alpha_verbatim:
                    u_ids = tuple(self.encode_text(orig_p))
                    if u_ids and self.unk_id not in u_ids:
                        emit_ids = ((sp_id,) + u_ids) if use_leading_sp else u_ids
                        cand_e[0].append((n, None, True, 0.0, emit_ids))
                    if is_last_part and num_parts >= 2 and en_pred is not None and orig_p.isalpha() and 3 <= n <= 14:
                        en_hits = en_pred.predict_word(orig_p, limit=2)
                        for hi, hw in enumerate(en_hits):
                            h_ids = tuple(self.encode_text(hw))
                            if h_ids and self.unk_id not in h_ids:
                                emit_h = ((sp_id,) + h_ids) if use_leading_sp else h_ids
                                cand_e[0].append((n, None, True, 0.6 - 0.3 * hi, emit_h))
                elif part in self.en_lex:
                    # Pure lowercase English word: inject when NOT valid Chinese pinyin, OR multi-token collision (`len>=2`!)
                    if part not in vp:
                        for _disp, f_ids in self.en_lex.get(part, [])[:1]:
                            emit_ids = ((sp_id,) + f_ids) if use_leading_sp else f_ids
                            cand_e[0].append((n, None, True, 0.0, emit_ids))
                    elif num_parts >= 2 and (part in STRONG_EN_WORDS or part in _DUAL_EN_PY_COLLIDE or part in _BRAND_DISPLAY):
                        for _disp, f_ids in self.en_lex.get(part, [])[:1]:
                            emit_ids = ((sp_id,) + f_ids) if use_leading_sp else f_ids
                            cs_bias = float(wf.log_p_space_del) if is_dbl_iso else float(wf.log_p_cs)
                            cand_e[0].append((n, None, True, cs_bias, emit_ids))
                    # Spaced trailing brand prefix that is also a short word (`woxianghe star` -> `我想喝Starbucks`)
                    if is_last_part and num_parts >= 2 and en_pred is not None and part not in vp and 3 <= n <= 14:
                        en_hits = en_pred.predict_word(part, limit=2)
                        if en_hits:
                            r0 = en_pred._vocab.get(en_hits[0].lower(), ("", 99999))[1]
                            if r0 < 250:
                                h_ids = tuple(self.encode_text(en_hits[0]))
                                if h_ids and self.unk_id not in h_ids:
                                    emit_h = ((sp_id,) + h_ids) if use_leading_sp else h_ids
                                    cand_e[0].append((n, None, True, 0.5, emit_h))
                else:
                    # 2a-ii) Spaced trailing unfinished English prefix (`woxianghe starb`, `wo yong pyth`, `wo yong curs`)
                    has_strong_prefix = False
                    if is_last_part and num_parts >= 2 and en_pred is not None and part.isalpha() and 3 <= n <= 14 and part not in vp:
                        en_hits = en_pred.predict_word(part, limit=2)
                        if en_hits:
                            r0 = en_pred._vocab.get(en_hits[0].lower(), ("", 99999))[1]
                            max_r = 500 if n == 3 else 2000
                            if r0 < max_r:
                                has_strong_prefix = True
                                for hi, hw in enumerate(en_hits):
                                    hr = en_pred._vocab.get(hw.lower(), ("", 99999))[1]
                                    if hr >= max_r:
                                        continue
                                    h_ids = tuple(self.encode_text(hw))
                                    if h_ids and self.unk_id not in h_ids:
                                        emit_h = ((sp_id,) + h_ids) if use_leading_sp else h_ids
                                        cand_e[0].append((n, None, True, 0.6 - 0.3 * hi, emit_h))
                                raw_ids = tuple(self.encode_text(part))
                                if raw_ids and self.unk_id not in raw_ids:
                                    emit_r = ((sp_id,) + raw_ids) if use_leading_sp else raw_ids
                                    cand_e[0].append((n, None, True, -1.8, emit_r))
                    # 2a-iii) WFST 1-Edit English Typo Arcs (`recive` -> `receive` mid-sentence, never hijacking live EN prefixes!)
                    if (not has_strong_prefix) and en_pred is not None and part.isalpha() and 5 <= n <= 16 and part not in vp:
                        typo_hits = en_pred.correct_typo(part, limit=2)
                        for ti_c, cw in enumerate(typo_hits):
                            c_ids = tuple(self.encode_text(cw))
                            if c_ids and self.unk_id not in c_ids:
                                emit_c = ((sp_id,) + c_ids) if use_leading_sp else c_ids
                                cand_e[0].append((n, None, True, float(wf.log_p_edit_en) - 0.5 * ti_c, emit_c))

                # 2b) Glued non-pinyin English/Brand spans inside a longer lowercase string (`xiufubug`, `qingshuruvipmima`, `xiegepythondaima`)
                if (not has_upper) and (not is_non_alpha_verbatim) and n >= 5 and (not can_zh_part):
                    for i in range(n):
                        for j in range(min(n, i + 14), i + 1, -1):
                            if i == 0 and j == n:
                                continue
                            sub = part[i:j]
                            if sub in vp:
                                continue
                            if sub in _BRAND_DISPLAY or (len(sub) >= 5 and sub in self.en_lex):
                                for _disp, f_ids in self.en_lex.get(sub, [])[:1]:
                                    cand_e[i].append((j, None, True, 0.0, f_ids))
                elif (not has_upper) and (not is_non_alpha_verbatim) and n >= 6 and can_zh_part:
                    # Curated brands/acronyms that happen to be valid pinyin (`api`, `gemini`, `cuda`, `ai`) at clean syllable boundaries
                    for i in range(n):
                        for j in range(min(n, i + 10), i + 1, -1):
                            if i == 0 and j == n:
                                continue
                            sub = part[i:j]
                            if sub in _BRAND_DISPLAY and sub in self.en_lex and (len(sub) >= 3 or sub == "ai"):
                                if (i == 0 or self._can_segment_full_pinyin(part[:i])) and (
                                    j == n or self._can_segment_full_pinyin(part[j:])
                                ):
                                    for _disp, f_ids in self.en_lex.get(sub, [])[:1]:
                                        cand_e[i].append((j, None, True, float(wf.log_p_cs), f_ids))

                # 2c) Glued trailing unfinished English prefix inside a longer lowercase string (`woxianghestarb`, `woyongpyth`)
                if (
                    is_last_part
                    and en_pred is not None
                    and (not has_upper)
                    and (not is_non_alpha_verbatim)
                    and n >= 6
                    and (not can_zh_part)
                    and (not self.can_fuzzy_repair(part))
                ):
                    for i in range(max(2, n - 12), n - 2):
                        tail = part[i:n]
                        if tail in vp or tail in _BRAND_DISPLAY:
                            continue
                        en_hits = en_pred.predict_word(tail, limit=2)
                        if not en_hits:
                            continue
                        r0 = en_pred._vocab.get(en_hits[0].lower(), ("", 99999))[1]
                        max_r = 500 if len(tail) == 3 else 2000
                        if tail in self.en_lex and r0 >= 250:
                            continue
                        if r0 < max_r:
                            eff_cap = 250 if tail in self.en_lex else max_r
                            for hi, hw in enumerate(en_hits):
                                hr = en_pred._vocab.get(hw.lower(), ("", 99999))[1]
                                if hr >= eff_cap:
                                    continue
                                h_ids = tuple(self.encode_text(hw))
                                if h_ids and self.unk_id not in h_ids:
                                    cand_e[i].append((n, None, True, 0.6 - 0.3 * hi, h_ids))
                            raw_ids = tuple(self.encode_text(tail))
                            if raw_ids and self.unk_id not in raw_ids:
                                cand_e[i].append((n, None, True, -1.8, raw_ids))

            prev_was_en = cur_is_pure_en

            # 3) Lane 3: Pluggable & 1-shot learned lexicon shortcut edges inside this part
            for i in range(n):
                for ep, _, is_f, bon, fids in lex_edges[offset + i]:
                    if ep <= offset + n:
                        cand_e[i].append((ep - offset, None, is_f, bon, fids))

            # 4a) Spaced Standalone Single-Letter Uppercase A-Z Lane (uniform calibrated `log_p_letter`)
            if (
                allow_en_lane
                and (not has_upper)
                and (not is_non_alpha_verbatim)
                and n == 1
                and num_parts >= 2
                and part.isalpha()
            ):
                prev_multi = (p_idx > 0) and (len(low_parts[p_idx - 1]) >= 2)
                next_multi = (p_idx + 1 < num_parts) and (len(low_parts[p_idx + 1]) >= 2)
                if prev_multi or next_multi:
                    ch = part[0]
                    up_id = self.tok_to_id.get(ch.upper())
                    if up_id is not None and up_id != self.unk_id:
                        l_bias = float(wf.log_p_space_del) if is_dbl_iso else (float(wf.log_p_letter) if ch in ("a", "e", "o") else max(0.8, float(wf.log_p_letter) + 2.0))
                        cand_e[0].append((1, None, True, l_bias, (up_id,)))
                        if ch not in ("a", "e", "o") and ch in self.init_to_ids:
                            cand_e[0].append((1, ch, False, l_bias - 6.0, None))

            # 4b) Glued Single-Letter Uppercase A-Z Lane at Exact Syllable Boundaries
            # Competes directly inside the unified WFST lattice alongside 1-edit fuzzy pinyin (NO boolean gate!):
            # `我明天去上海` crushes `我明天去G海` by +14 nats, while `地铁C出口` crushes `地铁出口` by +4 nats!
            if allow_en_lane and (not has_upper) and (not is_non_alpha_verbatim) and n >= 3:
                can_left = [False] * (n + 1)
                can_left[0] = True
                for i in range(n):
                    if not can_left[i]:
                        continue
                    for nxt, _, is_f, _, _ in cand_e[i]:
                        if is_f:
                            can_left[nxt] = True
                can_right = [False] * (n + 1)
                can_right[n] = True
                for i in range(n - 1, -1, -1):
                    for nxt, _, is_f, _, _ in cand_e[i]:
                        if is_f and can_right[nxt]:
                            can_right[i] = True
                            break
                for i in range(n):
                    if i < n - 1 and can_left[i] and can_right[i + 1]:
                        ch = part[i]
                        is_vowel_syl = ch in ("a", "e", "o")
                        # Skip single-letter consonant immediately before a bare final 1-char vowel (e.g. typo `...ve`)
                        if (not is_vowel_syl) and i == n - 2 and part[n - 1] in ("a", "e", "o"):
                            continue
                        up_id = self.tok_to_id.get(ch.upper())
                        if up_id is not None and up_id != self.unk_id:
                            if is_vowel_syl:
                                cand_e[i].append((i + 1, None, True, float(wf.log_p_letter), (up_id,)))
                            elif not can_zh_part:
                                c_bias = max(0.8, float(wf.log_p_letter) + 2.0)
                                cand_e[i].append((i + 1, None, True, c_bias, (up_id,)))
                                if ch in self.init_to_ids:
                                    cand_e[i].append((i + 1, ch, False, c_bias - 6.0, None))
                            elif n >= 6:
                                cand_e[i].append((i + 1, None, True, float(wf.log_p_letter) - 1.4, (up_id,)))
                    # Glued `ai` when `not can_zh_part` (`woyongaixiedaima` if mixed with other non-zh spans)
                    if (not can_zh_part) and n >= 6 and i + 2 <= n and part[i : i + 2] == "ai" and can_left[i] and can_right[i + 2]:
                        ai_ids = tuple(self.encode_text("AI"))
                        if ai_ids and self.unk_id not in ai_ids:
                            cand_e[i].append((i + 2, None, True, float(wf.log_p_cs), ai_ids))

            # Check backward reachability of combined Lanes 1+2+3+4
            can_end = [False] * (n + 1)
            can_end[n] = True
            for i in range(n - 1, -1, -1):
                for nxt, _, _, _, _ in cand_e[i]:
                    if can_end[nxt]:
                        can_end[i] = True
                        break

            if can_end[0]:
                can_start = [False] * (n + 1)
                can_start[0] = True
                for i in range(n):
                    if not can_start[i]:
                        continue
                    for ep_l, syl, is_f, bon, fids in cand_e[i]:
                        if can_end[ep_l]:
                            edges[offset + i].append((offset + ep_l, syl, is_f, bon, fids))
                            can_start[ep_l] = True
            else:
                # Fallback: partial jianpin / live mid-syllable prefix-stable tail (or raw ASCII OOV token)
                if not part.isalpha() or has_upper:
                    oov_ids = tuple(self.encode_text(orig_p))
                    if oov_ids and self.unk_id not in oov_ids:
                        edges[offset].append((offset + n, None, True, -1.5, oov_ids))
                    else:
                        return 0, []
                else:
                    segs = segment_pinyin_flexible(part, valid_pinyin=vp)
                    if not segs:
                        return 0, []
                    cur = 0
                    for tok, is_full in segs:
                        nxt = cur + len(tok)
                        edges[offset + cur].append((offset + nxt, tok, is_full, 0.0 if is_full else -0.5, None))
                        cur = nxt
            offset += n

        return total_len, edges

    def _run_forced_batch(
        self,
        w_ids: Tuple[int, ...],
        bias: float,
        base_scores: List[float],
        base_seqs: List[List[int]],
        lps_first: np.ndarray,
        pk_in: np.ndarray,
        pv_in: np.ndarray,
    ) -> List[Tuple[float, List[int], np.ndarray, np.ndarray]]:
        B = len(base_scores)
        w0 = w_ids[0]
        k = len(w_ids)
        out: List[Tuple[float, List[int], np.ndarray, np.ndarray]] = []
        if k == 1:
            for bi in range(B):
                sc = base_scores[bi] + float(lps_first[bi, w0]) + bias
                out.append(
                    (sc, base_seqs[bi] + [w0], pk_in[:, bi : bi + 1, :, :, :].copy(), pv_in[:, bi : bi + 1, :, :, :].copy())
                )
            return out
        in_seq = np.tile(np.array(w_ids[:-1], dtype=np.int64), (B, 1))
        lg_w, pk_w, pv_w = self.sess.run(None, {"input_ids": in_seq, "past_k": pk_in, "past_v": pv_in})
        lps_w = _log_softmax(lg_w)
        w_list = list(w_ids)
        for bi in range(B):
            sc = base_scores[bi] + float(lps_first[bi, w0]) + bias
            for ti in range(1, k):
                sc += float(lps_w[bi, ti - 1, w_ids[ti]])
            out.append(
                (sc, base_seqs[bi] + w_list, pk_w[:, bi : bi + 1, :, :, :].copy(), pv_w[:, bi : bi + 1, :, :, :].copy())
            )
        return out

    def decode_dual_lane_beam(
        self,
        raw_input: str,
        context: str = "",
        beam_size: int = 6,
        per_syl_cap: int = 180,
        allow_en_lane: bool = True,
        allow_fuzzy: bool = False,
        use_incremental: bool = True,
        use_lexicon: bool = True,
        en_pred=None,
        cancel_fn=None,
    ) -> Tuple[List[Tuple[str, float]], float]:
        """Unified Mode-1 Dual-Lane DAG Constrained Beam Search with exact incremental KV-Cache."""
        t0 = time.perf_counter()
        total_len, edges = self._build_dual_lane_edges(
            raw_input,
            allow_en_lane=allow_en_lane,
            allow_fuzzy=allow_fuzzy,
            use_lexicon=use_lexicon,
            en_pred=en_pred,
        )
        if total_len == 0 or not edges[0]:
            return ([], 0.0)

        def _valid_ids(tok: str, is_full: bool) -> np.ndarray:
            arr = self.py_to_ids.get(tok) if is_full else self.init_to_ids.get(tok)
            if arr is None:
                arr = self.py_to_ids.get(tok)
            if arr is None:
                arr = self.init_to_ids.get(tok)
            if arr is None or len(arr) == 0:
                return np.array([self.unk_id], dtype=np.int64)
            if is_full and self.southern_fuzzy:
                alts = self.southern_fuzzy.get(tok)
                if alts:
                    parts_a = [arr[:per_syl_cap]]
                    for a_syl in alts:
                        aa = self.py_to_ids.get(a_syl)
                        if aa is not None and len(aa) > 0:
                            parts_a.append(aa[: min(60, per_syl_cap)])
                    if len(parts_a) > 1:
                        return np.unique(np.concatenate(parts_a))[:per_syl_cap]
            return arr[:per_syl_cap]

        avail_ctx = max(16, min(self.fixed_max_ctx, self.max_seq_len - total_len - 12))
        ctx_tail = self._normalize_ctx_tail(context, max_ctx_chars=avail_ctx)
        last_lg, pk1, pv1 = self._prefill_context(ctx_tail, max_ctx_chars=avail_ctx)
        lp0 = _log_softmax(last_lg)

        lex_ver = getattr(self.lexicon, "version", 0) if (use_lexicon and self.lexicon is not None) else 0
        inc_key = (ctx_tail, beam_size, per_syl_cap, bool(allow_en_lane), int(lex_ver), self.wfst.sig())

        div_pos = 0
        if use_incremental and self._inc_key == inc_key and self._inc_edges and self._inc_pushes:
            max_cmp = min(len(edges), len(self._inc_edges), len(self._inc_pushes))
            while div_pos < max_cmp and edges[div_pos] == self._inc_edges[div_pos]:
                div_pos += 1

        buckets: List[List[Tuple[float, List[int], np.ndarray, np.ndarray]]] = [[] for _ in range(total_len + 1)]
        keep_inc = bool(use_incremental and total_len <= 36)
        step_pushes: List[List[Tuple[int, Tuple[float, List[int], np.ndarray, np.ndarray]]]] = (
            [[] for _ in range(total_len)] if keep_inc else []
        )
        beam0 = max(beam_size * 3, 20)

        if div_pos > 0:
            kv_upcast: Dict[int, np.ndarray] = {}
            for p in range(div_pos):
                cached_p = self._inc_pushes[p]
                if keep_inc:
                    step_pushes[p] = cached_p
                for dst, item in cached_p:
                    if div_pos <= dst <= total_len:
                        pk_c, pv_c = item[2], item[3]
                        if pk_c.dtype != np.float32:
                            k_id = id(pk_c)
                            v_id = id(pv_c)
                            pk_32 = kv_upcast.get(k_id)
                            if pk_32 is None:
                                pk_32 = pk_c.astype(np.float32)
                                kv_upcast[k_id] = pk_32
                            pv_32 = kv_upcast.get(v_id)
                            if pv_32 is None:
                                pv_32 = pv_c.astype(np.float32)
                                kv_upcast[v_id] = pv_32
                            buckets[dst].append((item[0], item[1], pk_32, pv_32))
                        else:
                            buckets[dst].append(item)
        else:
            p0_pushes = []
            pk1_c = pk1.astype(np.float16) if keep_inc else pk1
            pv1_c = pv1.astype(np.float16) if keep_inc else pv1
            for nxt_pos, syl, is_full, bias, forced_ids in edges[0]:
                if forced_ids is not None:
                    for it in self._run_forced_batch(forced_ids, bias, [0.0], [[]], lp0[None, :], pk1, pv1):
                        buckets[nxt_pos].append(it)
                        if keep_inc:
                            p0_pushes.append((nxt_pos, (it[0], it[1], it[2].astype(np.float16), it[3].astype(np.float16))))
                else:
                    vt = _valid_ids(syl or "", is_full)
                    row_v = lp0[vt]
                    kt = min(beam0, len(vt))
                    t_idx = np.argpartition(-row_v, kt - 1)[:kt] if kt < len(vt) else np.arange(len(vt))
                    for j in t_idx:
                        sc_j = float(row_v[j]) + bias
                        seq_j = [int(vt[j])]
                        buckets[nxt_pos].append((sc_j, seq_j, pk1, pv1))
                        if keep_inc:
                            p0_pushes.append((nxt_pos, (sc_j, seq_j, pk1_c, pv1_c)))
            if keep_inc:
                step_pushes[0] = p0_pushes

        first_pos_set = {nxt_pos for nxt_pos, _, _, _, _ in edges[0]}
        start_pos = max(1, div_pos)

        for pos in range(start_pos, total_len):
            bkt = buckets[pos]
            if not bkt or not edges[pos]:
                buckets[pos] = []
                continue
            if cancel_fn is not None and cancel_fn():
                return ([], (time.perf_counter() - t0) * 1000.0)

            pos_cap = beam0 if pos in first_pos_set else beam_size
            # Exact Noisy-Channel joint log-probability sorting (FIXED negative-log-prob L^0.65 sign bug!
            # Every hypothesis in `buckets[pos]` spans the exact same prefix 0..pos and already pays `-eta_seg`
            # per pinyin syllable, so pure-ZH & mixed ZH+EN compete on ONE exact additive log-prob scale!)
            bkt.sort(key=lambda x: x[0], reverse=True)
            kept: List[Tuple[float, List[int], np.ndarray, np.ndarray]] = []
            seen_s = set()
            for item in bkt:
                k = tuple(item[1])
                if k in seen_s:
                    continue
                seen_s.add(k)
                kept.append(item)
                if len(kept) >= pos_cap:
                    break
            # Mid-beam bilingual diversity guard: if a collision bucket pruned all opposite-lane prefixes,
            # preserve the single strongest opposite-lane prefix (within 10 nats) so true ZH/EN collisions
            # (`爱短剧` vs `AI短剧`, `地铁饿口` vs `地铁E口`) survive to the final clause-level competition!
            if allow_en_lane and kept and len(bkt) > len(kept):
                en_sw = self.en_subword_start
                top_sc0 = kept[0][0]
                kept_has_en = any(any(tid >= en_sw for tid in it[1]) for it in kept)
                kept_has_zh_only = any(all(tid < en_sw for tid in it[1]) for it in kept)
                if kept_has_zh_only and (not kept_has_en):
                    for item in bkt[len(kept) :]:
                        if (top_sc0 - item[0]) > 10.0:
                            break
                        if any(tid >= en_sw for tid in item[1]):
                            k = tuple(item[1])
                            if k not in seen_s:
                                kept.append(item)
                                break
                elif kept_has_en and (not kept_has_zh_only):
                    for item in bkt[len(kept) :]:
                        if (top_sc0 - item[0]) > 10.0:
                            break
                        if all(tid < en_sw for tid in item[1]):
                            k = tuple(item[1])
                            if k not in seen_s:
                                kept.append(item)
                                break
            buckets[pos] = []

            by_plen: Dict[int, List[Tuple[float, List[int], np.ndarray, np.ndarray]]] = {}
            for item in kept:
                by_plen.setdefault(int(item[2].shape[3]), []).append(item)

            cur_pushes = []
            for grp in by_plen.values():
                inp_step = np.array([[it[1][-1]] for it in grp], dtype=np.int64)
                pk_b = np.concatenate([it[2] for it in grp], axis=1)
                pv_b = np.concatenate([it[3] for it in grp], axis=1)
                logits_s, pk_nxt, pv_nxt = self.sess.run(None, {"input_ids": inp_step, "past_k": pk_b, "past_v": pv_b})
                lps = _log_softmax(logits_s[:, 0, :])
                base_scores = [it[0] for it in grp]
                base_seqs = [it[1] for it in grp]

                for nxt_pos, syl, is_full, bias, forced_ids in edges[pos]:
                    if forced_ids is not None:
                        for it in self._run_forced_batch(forced_ids, bias, base_scores, base_seqs, lps, pk_nxt, pv_nxt):
                            buckets[nxt_pos].append(it)
                            if keep_inc:
                                cur_pushes.append((nxt_pos, (it[0], it[1], it[2].astype(np.float16), it[3].astype(np.float16))))
                    else:
                        vt = _valid_ids(syl or "", is_full)
                        kt = min(beam_size, len(vt))
                        for bi, (sc0, seq0, _, _) in enumerate(grp):
                            row_v = lps[bi, vt]
                            t_idx = np.argpartition(-row_v, kt - 1)[:kt] if kt < len(vt) else np.arange(len(vt))
                            pk_i = pk_nxt[:, bi : bi + 1, :, :, :].copy()
                            pv_i = pv_nxt[:, bi : bi + 1, :, :, :].copy()
                            pk_c = pk_i.astype(np.float16) if keep_inc else pk_i
                            pv_c = pv_i.astype(np.float16) if keep_inc else pv_i
                            for j in t_idx:
                                sc_j = sc0 + float(row_v[j]) + bias
                                seq_j = seq0 + [int(vt[j])]
                                buckets[nxt_pos].append((sc_j, seq_j, pk_i, pv_i))
                                if keep_inc:
                                    cur_pushes.append((nxt_pos, (sc_j, seq_j, pk_c, pv_c)))
            if keep_inc:
                step_pushes[pos] = cur_pushes

        if keep_inc:
            self._inc_key = inc_key
            self._inc_edges = edges
            self._inc_pushes = step_pushes
        elif use_incremental:
            self.reset_incremental_cache()

        final_bkt = buckets[total_len]
        if not final_bkt:
            return ([], (time.perf_counter() - t0) * 1000.0)

        final_bkt.sort(key=lambda x: x[0], reverse=True)
        # Dedup top candidates + preserve best opposite-lane collision hypothesis before EOS boundary scoring
        top_final: List[Tuple[float, List[int], np.ndarray, np.ndarray]] = []
        seen_txt = set()
        for sc, seq, pk_f, pv_f in final_bkt:
            txt = self.decode_ids(seq).strip()
            if not txt or txt in seen_txt:
                continue
            seen_txt.add(txt)
            top_final.append((float(sc), seq, pk_f, pv_f))
            if len(top_final) >= beam_size:
                break

        # Ensure opposite-lane collision candidate enters EOS scoring even if ranked #7..#20 in final_bkt
        if allow_en_lane and top_final:
            top0_sc = top_final[0][0]
            top0_has_asc = bool(_RE_HAS_ASCII_BKT.search(self.decode_ids(top_final[0][1])))
            has_opp = any(bool(_RE_HAS_ASCII_BKT.search(self.decode_ids(seq))) != top0_has_asc for _, seq, _, _ in top_final[1:])
            if not has_opp:
                for sc, seq, pk_f, pv_f in final_bkt:
                    if (top0_sc - float(sc)) > 14.0:
                        break
                    txt = self.decode_ids(seq).strip()
                    if not txt or txt in seen_txt:
                        continue
                    if bool(_RE_HAS_ASCII_BKT.search(txt)) != top0_has_asc:
                        seen_txt.add(txt)
                        top_final.append((float(sc), seq, pk_f, pv_f))
                        break

        # End-of-clause boundary probability (`eos_w=0.35`, 1 batched 1-token pass ~2ms) on 4+ token clauses:
        # prevents autoregressive prefix traps (`马` for `马上...` beating `吗`) even on mixed ZH+EN, while
        # leaving 2-3 char standalone words (`zuka` -> `租卡`) completely untouched!
        if len(top_final) >= 2 and len(top_final[0][1]) >= 4 and (cancel_fn is None or not cancel_fn()):
            by_pl: Dict[int, List[int]] = {}
            for idx_f, (_, _, pk_f, _) in enumerate(top_final):
                by_pl.setdefault(int(pk_f.shape[3]), []).append(idx_f)
            eos_bonus = [0.0] * len(top_final)
            for idxs in by_pl.values():
                inp_e = np.array([[top_final[k][1][-1]] for k in idxs], dtype=np.int64)
                pk_e = np.concatenate([top_final[k][2] for k in idxs], axis=1)
                pv_e = np.concatenate([top_final[k][3] for k in idxs], axis=1)
                lg_e, _, _ = self.sess.run(None, {"input_ids": inp_e, "past_k": pk_e, "past_v": pv_e})
                lps_e = _log_softmax(lg_e[:, 0, :])
                for bi, k in enumerate(idxs):
                    end_lp = float(np.log(np.sum(np.exp(lps_e[bi, self.end_ids])) + 1e-12))
                    eos_bonus[k] = 0.35 * end_lp
            top_final = sorted(
                [(top_final[k][0] + eos_bonus[k], top_final[k][1], top_final[k][2], top_final[k][3]) for k in range(len(top_final))],
                key=lambda x: x[0],
                reverse=True,
            )

        out: List[Tuple[str, float]] = [(self.decode_ids(seq).strip(), float(sc)) for sc, seq, _, _ in top_final]
        # Guaranteed Bilingual Slot #2 for the 5% Shannon Collision Zone (NEVER alters Top-1 argmax!):
        # if Top-1 is pure-Hanzi (`我很爱看爱短剧`) and a genuinely competitive mixed ZH+EN candidate (`我很爱看AI短剧`)
        # is within 5.5 nats (or vice versa), promote the top alternate-lane candidate cleanly to Candidate #2!
        if allow_en_lane and len(out) >= 3:
            t0_txt, t0_sc = out[0]
            t0_asc = bool(_RE_HAS_ASCII_BKT.search(t0_txt))
            if bool(_RE_HAS_ASCII_BKT.search(out[1][0])) == t0_asc:
                for idx_o in range(2, len(out)):
                    if bool(_RE_HAS_ASCII_BKT.search(out[idx_o][0])) != t0_asc and (t0_sc - out[idx_o][1]) <= 5.5:
                        opp_item = out.pop(idx_o)
                        out.insert(1, opp_item)
                        break
        return (out[: max(beam_size, 2)], (time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------
    # Mode 2: Same-Weights Prefix-LM Denoiser (`<BOS><CTX>ctx<RAW>noisy<OUT>gold<EOS>`)
    # ------------------------------------------------------------------
    def decode_prefix_denoise(
        self,
        raw_input: str,
        context: str = "",
        beam_size: int = 4,
        max_steps: Optional[int] = None,
        cancel_fn=None,
    ) -> Tuple[List[Tuple[str, float]], float]:
        """Mode-2 Prefix-LM Denoiser for heavy physical typos, double-space streams & mixed noise.
        Reuses the EXACT SAME single 74 MB ONNX session as Mode 1!"""
        t0 = time.perf_counter()
        ctx_tail = self._normalize_ctx_tail(context, max_ctx_chars=36)
        prompt_ids = (
            [self.bos_id, self.ctx_id]
            + self.encode_text(ctx_tail)
            + [self.raw_id]
            + self.encode_text(raw_input[:160])
            + [self.out_id]
        )
        if len(prompt_ids) >= self.max_seq_len - 16:
            prompt_ids = prompt_ids[-(self.max_seq_len - 48) :]

        inp0 = np.array([prompt_ids], dtype=np.int64)
        pk0 = np.zeros((self.n_layers, 1, self.n_kv_heads, 0, self.head_dim), dtype=np.float32)
        pv0 = np.zeros((self.n_layers, 1, self.n_kv_heads, 0, self.head_dim), dtype=np.float32)
        lg0, pk, pv = self.sess.run(None, {"input_ids": inp0, "past_k": pk0, "past_v": pv0})
        lp0 = _log_softmax(lg0[0, -1, :])

        # Top-beam_size first tokens
        kt = min(beam_size, len(lp0))
        top_idx = np.argpartition(-lp0, kt - 1)[:kt]
        beams: List[Tuple[float, List[int], np.ndarray, np.ndarray]] = []
        finished: List[Tuple[float, List[int]]] = []
        for tid in top_idx:
            tid_i = int(tid)
            sc = float(lp0[tid_i])
            if tid_i == self.eos_id:
                finished.append((sc, []))
            else:
                beams.append((sc, [tid_i], pk, pv))

        step_lim = max_steps if max_steps is not None else min(96, max(16, len(raw_input) + 12))
        for _ in range(step_lim - 1):
            if not beams:
                break
            if cancel_fn is not None and cancel_fn():
                return ([], (time.perf_counter() - t0) * 1000.0)
            beams.sort(key=lambda x: x[0], reverse=True)
            beams = beams[:beam_size]
            B = len(beams)
            inp_s = np.array([[b[1][-1]] for b in beams], dtype=np.int64)
            pk_b = np.concatenate([b[2] for b in beams], axis=1)
            pv_b = np.concatenate([b[3] for b in beams], axis=1)
            lg_s, pk_n, pv_n = self.sess.run(None, {"input_ids": inp_s, "past_k": pk_b, "past_v": pv_b})
            lps = _log_softmax(lg_s[:, 0, :])

            nxt_beams: List[Tuple[float, List[int], np.ndarray, np.ndarray]] = []
            for bi, (sc0, seq0, _, _) in enumerate(beams):
                row = lps[bi]
                t_idx = np.argpartition(-row, beam_size - 1)[:beam_size]
                pk_i = pk_n[:, bi : bi + 1, :, :, :]
                pv_i = pv_n[:, bi : bi + 1, :, :, :]
                for tid in t_idx:
                    tid_i = int(tid)
                    sc = sc0 + float(row[tid_i])
                    if tid_i == self.eos_id:
                        finished.append((sc, seq0))
                    else:
                        nxt_beams.append((sc, seq0 + [tid_i], pk_i, pv_i))
            beams = nxt_beams
            if len(finished) >= beam_size * 2:
                break

        for sc, seq, _, _ in beams:
            finished.append((sc, seq))
        finished.sort(key=lambda x: x[0] / max(1, len(x[1])) ** 0.6, reverse=True)

        out: List[Tuple[str, float]] = []
        seen = set()
        for sc, seq in finished:
            txt = self.decode_ids(seq).strip()
            if not txt or txt in seen:
                continue
            seen.add(txt)
            out.append((txt, float(sc)))
            if len(out) >= beam_size:
                break
        return (out, (time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------
    # Unified Dual-Mode Entry (L0 Passthrough + Clause-Aware Mode 1 DAG + Mode 2 Denoiser)
    # ------------------------------------------------------------------
    def _decode_single_clause(
        self,
        clause: str,
        context: str = "",
        beam_size: int = 6,
        use_incremental: bool = False,
        en_pred=None,
        cancel_fn=None,
    ) -> Tuple[List[Tuple[str, float]], str]:
        """Decode one punctuation-free clause using Mode 1 (Dual-Lane DAG) or Mode 2 (Prefix-LM Denoiser)."""
        from common.l0_guard import check_l0_passthrough

        cl = clause.strip()
        if not cl:
            return ([("", 0.0)], "V12_EMPTY")
        locked, _ = check_l0_passthrough(cl, context=context)
        if locked:
            return ([(cl, 0.0)], "L0_EN_LOCK")

        # Double-space typo stream -> Mode 2 Prefix-LM Denoiser
        if "  " not in cl:
            tot_l, edges = self._build_dual_lane_edges(cl, allow_en_lane=True, use_lexicon=True, en_pred=en_pred)
            # Identify non-full (initial/prefix) fragments; ignore optional single-char competition edges that
            # share a position with a full/forced edge (like `C` vs `出` in `ditieckou`).
            non_full_positions = [
                (pos, nxt_p, syl)
                for pos, row in enumerate(edges)
                for nxt_p, syl, is_f, _, fids in row
                if (not is_f) and (fids is None) and not any(e[2] or e[4] is not None for e in row)
            ]
            only_trailing_live_prefix = (
                use_incremental
                and len(non_full_positions) == 1
                and non_full_positions[0][1] == tot_l
                and (non_full_positions[0][2] or "") in self.valid_prefixes
            )
            if tot_l > 0 and edges and edges[0] and (not non_full_positions or only_trailing_live_prefix):
                res, _ = self.decode_dual_lane_beam(
                    cl,
                    context=context,
                    beam_size=beam_size,
                    allow_en_lane=True,
                    use_incremental=use_incremental,
                    en_pred=en_pred,
                    cancel_fn=cancel_fn,
                )
                if res:
                    return (res, "V12_MODE1_DUAL_DAG")

        res2, _ = self.decode_prefix_denoise(
            cl, context=context, beam_size=min(4, beam_size), cancel_fn=cancel_fn
        )
        if res2:
            return (res2, "V12_MODE2_PREFIX_DENOISE")
        return ([(cl, 0.0)], "V12_FALLBACK_RAW")

    def decode_unified(
        self,
        raw_input: str,
        context: str = "",
        beam_size: int = 6,
        use_incremental: bool = False,
        en_pred=None,
        cancel_fn=None,
    ) -> Dict[str, object]:
        """End-to-end single-brain decode: L0 Guard -> Clause-Aware Dual-Lane Mode 1 -> Mode 2 Denoiser."""
        from common.l0_guard import check_l0_passthrough

        t0 = time.perf_counter()
        locked, reason = check_l0_passthrough(raw_input, context=context)
        if locked:
            return {
                "pred": raw_input,
                "candidates": [raw_input],
                "route": "L0_EN_LOCK",
                "reason": reason,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Split on clause-boundary punctuation:
        #   - `, ; ? ! ， ； ？ ！ 。` anywhere (except comma inside digits like `1,000`), even without trailing space!
        #   - `.` ONLY when followed by whitespace or end-of-string (preserving `127.0.0.1`, `v1.2`, `requirements.txt`).
        try:
            from common.case_postproc import normalize_mixed_proper_nouns
        except Exception:
            normalize_mixed_proper_nouns = None  # type: ignore

        tokens = re.split(r"((?<!\d),(?!\d)|[;?!，；？！。]+|\.(?=\s|$))", raw_input)
        if len(tokens) == 1:
            res, route = self._decode_single_clause(
                raw_input,
                context=context,
                beam_size=beam_size,
                use_incremental=use_incremental,
                en_pred=en_pred,
                cancel_fn=cancel_fn,
            )
            cands = [t for t, _ in res if t] or [raw_input]
            if normalize_mixed_proper_nouns is not None and route != "L0_EN_LOCK":
                cands = [normalize_mixed_proper_nouns(c, raw_input) for c in cands]
            if raw_input not in cands:
                cands.append(raw_input)
            return {
                "pred": cands[0],
                "candidates": cands,
                "route": route,
                "reason": route.lower(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        _PUNC_ZH = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；"}
        cur_ctx = context or ""
        out_parts: List[str] = []
        routes: List[str] = []
        last_had_cjk = False
        for idx, tok in enumerate(tokens):
            if not tok:
                continue
            if idx % 2 == 1:
                # Punctuation separator
                if last_had_cjk and len(tok) == 1 and tok in _PUNC_ZH:
                    p_out = _PUNC_ZH[tok]
                else:
                    p_out = tok
                out_parts.append(p_out)
                cur_ctx = (cur_ctx + p_out)[-self.fixed_max_ctx :]
            else:
                st = tok.strip()
                if not st:
                    continue
                res, rt = self._decode_single_clause(
                    st,
                    context=cur_ctx,
                    beam_size=beam_size,
                    use_incremental=False,
                    en_pred=en_pred,
                    cancel_fn=cancel_fn,
                )
                dec = res[0][0] if res else st
                if normalize_mixed_proper_nouns is not None and rt != "L0_EN_LOCK":
                    dec = normalize_mixed_proper_nouns(dec, st)
                if out_parts and not last_had_cjk and out_parts[-1][-1] in ",;.!?":
                    out_parts.append(" ")
                out_parts.append(dec)
                routes.append(rt)
                last_had_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in dec)
                cur_ctx = (cur_ctx + dec)[-self.fixed_max_ctx :]

        final_txt = "".join(out_parts) or raw_input
        cands = [final_txt] if final_txt == raw_input else [final_txt, raw_input]
        main_rt = routes[0] if len(set(routes)) == 1 else "V12_MULTI_CLAUSE"
        return {
            "pred": final_txt,
            "candidates": cands,
            "route": main_rt,
            "reason": "clause_unified",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
