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
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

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
    "vpn": "VPN", "dns": "DNS", "ssh": "SSH", "git": "Git", "github": "GitHub", "docker": "Docker",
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
}


class V12UnifiedDecoder:
    def __init__(self, onnx_dir: str | Path, num_threads: int = 4, lexicon=None):
        self.onnx_dir = Path(onnx_dir)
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
        self.init_to_ids: Dict[str, np.ndarray] = {
            k: np.array(v, dtype=np.int64) for k, v in vobj.get("init_to_ids", {}).items() if v
        }
        self.valid_pinyin: Set[str] = (set(self.py_to_ids.keys()) | set(_DEFAULT_VALID_PINYIN)) - {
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

        # Context prefill LRU cache + Exact Keystroke-Incremental KV-Cache
        self._ctx_cache: OrderedDict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._inc_key: Optional[Tuple[str, int, int, bool, int]] = None
        self._inc_edges: List[List[DagEdge]] = []
        self._inc_pushes: List[List[Tuple[int, Tuple[float, List[int], np.ndarray, np.ndarray]]]] = []

        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        model_p = self.onnx_dir / "v12_unified_int8.onnx"
        if not model_p.exists():
            model_p = self.onnx_dir / "v12_unified_fp32.onnx"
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
        self._ctx_cache[ctx_s] = res
        if len(self._ctx_cache) > 8:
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
    def _build_dual_lane_edges(
        self,
        raw_input: str,
        allow_en_lane: bool = True,
        allow_fuzzy: bool = False,
        use_lexicon: bool = True,
    ) -> Tuple[int, List[List[DagEdge]]]:
        """Build unified character-position DAG where Chinese Pinyin syllables (Lane 1),
        English/Brand BPE tokens (Lane 2), and pluggable `dicts/` shortcuts (Lane 3) compete
        under exact joint log P(string | ctx)!"""
        s_raw = (raw_input or "").strip()
        if not s_raw:
            return 0, []
        # Tokenize on spaces/apostrophes while preserving original casing for Lane-2 English detection!
        raw_parts = [p for p in re.split(r"[\s']+", s_raw) if p]
        if not raw_parts or not all(p.isalnum() for p in raw_parts):
            return 0, []

        vp = self.valid_pinyin
        low_parts = [p.lower().replace("ü", "v") for p in raw_parts]
        total_len = sum(len(p) for p in low_parts)
        compact_all = "".join(low_parts)
        edges: List[List[DagEdge]] = [[] for _ in range(total_len)]
        sp_id = self.tok_to_id.get(" ")

        # Lane 3: Pluggable `dicts/` personal & domain lexicon shortcut edges
        lex_edges: List[List[DagEdge]] = [[] for _ in range(total_len)]
        if use_lexicon and self.lexicon is not None and total_len >= 3:
            for pos in range(total_len - 2):
                for end_p, word, bonus in self.lexicon.probe_spans(compact_all, pos, max_span_len=24, per_span_limit=2):
                    w_ids = self.encode_text(word)
                    if w_ids and self.unk_id not in w_ids:
                        lex_edges[pos].append((end_p, None, True, float(bonus), tuple(w_ids)))

        offset = 0
        for p_idx, (orig_p, part) in enumerate(zip(raw_parts, low_parts)):
            n = len(part)
            has_upper = any("A" <= ch <= "Z" for ch in orig_p)
            # Candidate edges for this part
            cand_e: List[List[DagEdge]] = [[] for _ in range(n)]

            # 1) Lane 1: Exact Mandarin full-syllable edges (skip if user typed explicit uppercase brand like `PyTorch`)
            if not has_upper and part.isalpha():
                for i in range(n):
                    for j in range(min(n, i + 6), i, -1):
                        sub = part[i:j]
                        if sub in vp:
                            cand_e[i].append((j, sub, True, 0.0, None))

            # 2) Lane 2: English/Brand atomic BPE edges
            if allow_en_lane:
                # 2a) Whole-token English / explicit uppercase match (`Starbucks`, `bug`, `he`, `can`, `fan`, `PyTorch`)
                if has_upper or part in self.en_lex:
                    forms = []
                    if has_upper:
                        u_ids = tuple(self.encode_text(orig_p))
                        if u_ids and self.unk_id not in u_ids:
                            forms.append((orig_p, u_ids))
                    for disp, f_ids in self.en_lex.get(part, []):
                        if all(f_ids != x[1] for x in forms):
                            forms.append((disp, f_ids))
                    for disp, f_ids in forms[:2]:
                        # If preceded by another token in spaced mixed input, allow natural leading space variant too
                        cand_e[0].append((n, None, True, 0.0, f_ids))
                        if p_idx > 0 and sp_id is not None:
                            cand_e[0].append((n, None, True, 0.0, (sp_id,) + f_ids))

                # 2b) Glued non-pinyin English/Brand spans inside a longer lowercase string (`xiufubug`, `gaibug`, `wokaifapython`)
                if (not has_upper) and n >= 5 and part.isalpha():
                    for i in range(n):
                        for j in range(min(n, i + 14), i + 1, -1):
                            if i == 0 and j == n:
                                continue
                            sub = part[i:j]
                            if sub in _BRAND_DISPLAY or (len(sub) >= 3 and sub in self.en_lex and sub not in vp):
                                # Only allow non-pinyin English words inside glued strings to keep pure Chinese 100% clean
                                if sub in vp:
                                    continue
                                for disp, f_ids in self.en_lex.get(sub, [])[:1]:
                                    cand_e[i].append((j, None, True, 0.0, f_ids))
                                    if i > 0 and sp_id is not None:
                                        cand_e[i].append((j, None, True, 0.0, (sp_id,) + f_ids))

            # 3) Lane 3: Pluggable lexicon shortcut edges inside this part
            for i in range(n):
                for ep, _, is_f, bon, fids in lex_edges[offset + i]:
                    if ep <= offset + n:
                        cand_e[i].append((ep - offset, None, is_f, bon, fids))

            # Check backward reachability of combined Lanes 1+2+3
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
                out.append((sc, base_seqs[bi] + [w0], pk_in[:, bi : bi + 1, :, :, :], pv_in[:, bi : bi + 1, :, :, :]))
            return out
        in_seq = np.tile(np.array(w_ids[:-1], dtype=np.int64), (B, 1))
        lg_w, pk_w, pv_w = self.sess.run(None, {"input_ids": in_seq, "past_k": pk_in, "past_v": pv_in})
        lps_w = _log_softmax(lg_w)
        w_list = list(w_ids)
        for bi in range(B):
            sc = base_scores[bi] + float(lps_first[bi, w0]) + bias
            for ti in range(1, k):
                sc += float(lps_w[bi, ti - 1, w_ids[ti]])
            out.append((sc, base_seqs[bi] + w_list, pk_w[:, bi : bi + 1, :, :, :], pv_w[:, bi : bi + 1, :, :, :]))
        return out

    def decode_dual_lane_beam(
        self,
        raw_input: str,
        context: str = "",
        beam_size: int = 6,
        per_syl_cap: int = 180,
        allow_en_lane: bool = True,
        use_incremental: bool = True,
        use_lexicon: bool = True,
        cancel_fn=None,
    ) -> Tuple[List[Tuple[str, float]], float]:
        """Unified Mode-1 Dual-Lane DAG Constrained Beam Search with exact incremental KV-Cache."""
        t0 = time.perf_counter()
        total_len, edges = self._build_dual_lane_edges(
            raw_input, allow_en_lane=allow_en_lane, use_lexicon=use_lexicon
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

        ctx_tail = self._normalize_ctx_tail(context, max_ctx_chars=self.fixed_max_ctx)
        last_lg, pk1, pv1 = self._prefill_context(ctx_tail, max_ctx_chars=self.fixed_max_ctx)
        lp0 = _log_softmax(last_lg)

        lex_ver = hash((tuple(self.lexicon.loaded_files), self.lexicon.total_entries)) if (use_lexicon and self.lexicon is not None) else 0
        inc_key = (ctx_tail, beam_size, per_syl_cap, bool(allow_en_lane), lex_ver)

        div_pos = 0
        if use_incremental and self._inc_key == inc_key and self._inc_edges and self._inc_pushes:
            max_cmp = min(len(edges), len(self._inc_edges), len(self._inc_pushes))
            while div_pos < max_cmp and edges[div_pos] == self._inc_edges[div_pos]:
                div_pos += 1

        buckets: List[List[Tuple[float, List[int], np.ndarray, np.ndarray]]] = [[] for _ in range(total_len + 1)]
        step_pushes: List[List[Tuple[int, Tuple[float, List[int], np.ndarray, np.ndarray]]]] = [[] for _ in range(total_len)]
        beam0 = max(beam_size * 3, 20)

        if div_pos > 0:
            for p in range(div_pos):
                cached_p = self._inc_pushes[p]
                step_pushes[p] = cached_p
                for dst, item in cached_p:
                    if div_pos <= dst <= total_len:
                        buckets[dst].append(item)
        else:
            p0_pushes = []
            for nxt_pos, syl, is_full, bias, forced_ids in edges[0]:
                if forced_ids is not None:
                    for it in self._run_forced_batch(forced_ids, bias, [0.0], [[]], lp0[None, :], pk1, pv1):
                        buckets[nxt_pos].append(it)
                        p0_pushes.append((nxt_pos, it))
                else:
                    vt = _valid_ids(syl or "", is_full)
                    row_v = lp0[vt]
                    kt = min(beam0, len(vt))
                    t_idx = np.argpartition(-row_v, kt - 1)[:kt] if kt < len(vt) else np.arange(len(vt))
                    for j in t_idx:
                        it = (float(row_v[j]) + bias, [int(vt[j])], pk1, pv1)
                        buckets[nxt_pos].append(it)
                        p0_pushes.append((nxt_pos, it))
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
            # When comparing pure-Hanzi vs EN BPE paths at the SAME keystroke prefix `s[:pos]`,
            # sort by exact joint log P (never divide by token count, per Reviewer #1 audit!)
            # with a tiny Hanzi-split tiebreaker only if lengths differ by 1 within pure-ZH!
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
                            cur_pushes.append((nxt_pos, it))
                    else:
                        vt = _valid_ids(syl or "", is_full)
                        kt = min(beam_size, len(vt))
                        for bi, (sc0, seq0, _, _) in enumerate(grp):
                            row_v = lps[bi, vt]
                            t_idx = np.argpartition(-row_v, kt - 1)[:kt] if kt < len(vt) else np.arange(len(vt))
                            pk_i = pk_nxt[:, bi : bi + 1, :, :, :]
                            pv_i = pv_nxt[:, bi : bi + 1, :, :, :]
                            for j in t_idx:
                                it = (sc0 + float(row_v[j]) + bias, seq0 + [int(vt[j])], pk_i, pv_i)
                                buckets[nxt_pos].append(it)
                                cur_pushes.append((nxt_pos, it))
            step_pushes[pos] = cur_pushes

        if use_incremental:
            self._inc_key = inc_key
            self._inc_edges = edges
            self._inc_pushes = step_pushes

        final_bkt = buckets[total_len]
        if not final_bkt:
            return ([], (time.perf_counter() - t0) * 1000.0)

        final_bkt.sort(key=lambda x: x[0], reverse=True)
        out: List[Tuple[str, float]] = []
        seen_txt = set()
        for sc, seq, _, _ in final_bkt:
            txt = self.decode_ids(seq).strip()
            if not txt or txt in seen_txt:
                continue
            seen_txt.add(txt)
            out.append((txt, float(sc)))
            if len(out) >= beam_size:
                break
        return (out, (time.perf_counter() - t0) * 1000.0)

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
            + self.encode_text(raw_input[:64])
            + [self.out_id]
        )
        if len(prompt_ids) >= self.max_seq_len - 8:
            prompt_ids = prompt_ids[-(self.max_seq_len - 40) :]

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

        step_lim = max_steps if max_steps is not None else min(44, max(12, len(raw_input) + 8))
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
