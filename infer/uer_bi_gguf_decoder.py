# -*- coding: utf-8 -*-
"""FluxIME Phase 2 Single-Brain Native C++ `llama.cpp` Unified WFST Decoder (`UER-102M-Bi`, 105.2M, ~110 MB Q8_0 / ~185 MB RAM).

Replaces the 3-ONNX Tri-Engine (`v12 87 MB` + `UER 130 MB` + `v9 117 MB`, 546 MB RAM) with ONE unified bilingual
105.2M GPT-2 GGUF running directly on native C++ `llama.dll` (AlderLake AVX2+VNNI, 0 MB VRAM):
  - Atomic 1-char Hanzi (`0..21,127`) + 4,088 cased EN/Brand/Tech/A-Z whole-word tokens (`21,128..25,215`).
  - Unified 6-Scalar Noisy-Channel WFST Lattice (`Exact-PY | 1-Edit-PY | Exact-EN | 1-Edit-EN SymSpell | A-Z | Backtick | Double-Space | 1-Shot Lexicon`).
  - Native C++ `llama_memory_seq_cp` zero-copy KV-cache beam branching + batched LCP Track B / Rerank scoring (~10-18 ms).
  - Guaranteed Bilingual Slot #2 for the 5% Shannon Collision Zone (`爱短剧` vs `AI短剧`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from wordfreq import top_n_list, zipf_frequency

from common.en_complete import CURATED_CASED_WORDS
from common.l0_guard import CODE_KEYWORDS, STRONG_EN_WORDS, VALID_PINYIN as _DEFAULT_VALID_PINYIN
from infer.llama_gguf_pinyin_decoder import DEFAULT_BIN_DIR, _get_llama_lib, _log_softmax_1d

# Keep zero onnxruntime import in native llama.cpp single-brain module!
DagEdge = Tuple[int, Optional[str], bool, float, Optional[Tuple[int, ...]]]


@dataclass
class WFSTParams:
    eta_seg: float = 0.35
    log_p_letter: float = -0.20
    log_p_cs: float = -0.60
    log_p_edit_en: float = -4.20
    log_p_space_del: float = 5.00
    uer_w_mixed: float = 0.30

    def sig(self) -> Tuple[float, ...]:
        return (
            round(self.eta_seg, 3),
            round(self.log_p_letter, 3),
            round(self.log_p_cs, 3),
            round(self.log_p_edit_en, 3),
            round(self.log_p_space_del, 3),
            round(self.uer_w_mixed, 3),
        )


_BRAND_DISPLAY: Dict[str, str] = {
    "bug": "bug", "bugs": "bugs", "app": "App", "api": "API", "sdk": "SDK", "sql": "SQL",
    "pdf": "PDF", "ppt": "PPT", "word": "Word", "excel": "Excel", "csv": "CSV", "json": "JSON",
    "yaml": "YAML", "xml": "XML", "html": "HTML", "css": "CSS", "http": "HTTP", "https": "HTTPS",
    "cpu": "CPU", "gpu": "GPU", "ram": "RAM", "vram": "VRAM", "ssd": "SSD", "hdd": "HDD", "usb": "USB",
    "vpn": "VPN", "dns": "DNS", "cdn": "CDN", "ssh": "SSH", "git": "git", "github": "GitHub", "docker": "Docker",
    "linux": "Linux", "windows": "Windows", "macos": "macOS", "ios": "iOS", "android": "Android",
    "python": "Python", "pytorch": "PyTorch", "onnx": "ONNX", "cuda": "CUDA", "rust": "Rust",
    "java": "Java", "node": "Node", "react": "React", "vue": "Vue", "vscode": "VSCode",
    "cursor": "Cursor", "figma": "Figma", "notion": "Notion", "slack": "Slack", "discord": "Discord",
    "chrome": "Chrome", "edge": "Edge", "steam": "Steam", "wechat": "WeChat", "youtube": "YouTube",
    "netflix": "Netflix", "starbucks": "Starbucks", "iphone": "iPhone", "ipad": "iPad",
    "macbook": "MacBook", "airpods": "AirPods", "chatgpt": "ChatGPT", "openai": "OpenAI", "claude": "Claude",
    "gemini": "Gemini", "deepseek": "DeepSeek", "copilot": "Copilot", "ollama": "Ollama",
    "blender": "Blender", "autocad": "AutoCAD", "cad": "CAD", "photoshop": "Photoshop",
    "exe": "EXE", "zip": "ZIP", "png": "PNG", "jpg": "JPG", "mp4": "MP4", "vip": "VIP",
    "kfc": "KFC", "llm": "LLM", "rag": "RAG", "mcp": "MCP", "tsf": "TSF", "ime": "IME",
    "ui": "UI", "ux": "UX", "pr": "PR", "ok": "OK", "pc": "PC", "ps": "PS", "ae": "AE",
    "cli": "CLI", "ide": "IDE", "url": "URL", "wifi": "Wi-Fi", "email": "email", "code": "code",
    "test": "test", "jira": "Jira", "boss": "boss", "log": "log", "review": "review", "build": "build",
    "main": "main", "gym": "Gym", "imax": "IMAX", "brunch": "brunch", "ai": "AI", "gui": "GUI",
    "bi": "BI", "go": "Go", "run": "run", "pin": "pin", "ban": "ban", "die": "die", "fan": "fan",
    "rebase": "rebase", "fetch": "fetch", "push": "push", "merge": "merge", "commit": "commit",
    "kubectl": "kubectl", "nginx": "Nginx", "redis": "Redis", "mysql": "MySQL", "sqlite": "SQLite",
    "aws": "AWS", "gcp": "GCP", "azure": "Azure", "postgresql": "PostgreSQL", "mongodb": "MongoDB",
    "typescript": "TypeScript", "javascript": "JavaScript", "graphql": "GraphQL", "grpc": "gRPC",
    "ddl": "DDL", "wfh": "WFH", "fyi": "FYI", "tbd": "TBD", "yyds": "YYDS", "lgtm": "LGTM",
    "imo": "IMO", "eta": "ETA", "kpi": "KPI", "okr": "OKR", "roi": "ROI", "poc": "POC", "mvp": "MVP",
    "jwt": "JWT", "orm": "ORM", "wal": "WAL", "ota": "OTA", "doi": "DOI", "etf": "ETF", "esg": "ESG",
    "saas": "SaaS", "paas": "PaaS", "b2b": "B2B", "k8s": "K8s", "wasm": "WASM", "avx2": "AVX2",
    "int8": "INT8", "fp16": "FP16", "bf16": "BF16", "gguf": "GGUF", "lora": "LoRA", "vllm": "vLLM",
    "vlog": "Vlog", "teams": "Teams", "timeout": "timeout", "b-roll": "B-roll", "ci/cd": "CI/CD",
    "genshin": "Genshin", "apple": "Apple", "pro": "Pro", "max": "Max", "ultra": "Ultra",
}

_DUAL_EN_PY_COLLIDE: Set[str] = {
    "ai", "bi", "gui", "go", "he", "me", "fan", "can", "man", "run", "pin", "ban", "die",
    "an", "in", "to", "do", "no", "so", "up", "on", "at", "be", "we", "is", "it", "as",
    "or", "my", "by", "ok", "pr", "ui", "ux", "pc", "ps", "ae", "js", "ts", "db", "os", "ip", "id",
}

_RE_GLUED_MIXED_SPLIT = re.compile(
    r"(macOS|iPhone|iPad|iOS|MacBook|AirPods|WeChat|YouTube|GitHub|VSCode|ChatGPT|OpenAI|PyTorch|AutoCAD|FastAPI|DeepSeek|TypeC|PostgreSQL|JavaScript|TypeScript|MySQL|SQLite|PowerPoint|OneNote|LinkedIn|PlayStation|CrashLoopBackOff|useEffect"
    r"|[A-Z]{1,3}[0-9]+[A-Z]?"
    r"|[0-9]+(?:\.[0-9]+)?(?:am|pm|AM|PM|MB|GB|TB|KB|Mbps|Gbps|mAh|fps|min|sec|ms|km|kg|mg|ml|cm|mm|Hz|GHz|[sSpPkKBwW](?![a-z]))?"
    r"|[A-Z]{2,}(?=[A-Z][a-z]|[a-z0-9]|$)"
    r"|[A-Z][a-z]+)"
)


def _build_static_fuzzy_table(valid_pinyin: Set[str]) -> Dict[str, List[Tuple[str, float]]]:
    table: Dict[str, List[Tuple[str, float]]] = {}
    vp_list = sorted(valid_pinyin)
    for syl in vp_list:
        n = len(syl)
        if n < 2:
            continue
        for i in range(n - 1):
            if syl[i] != syl[i + 1]:
                t = syl[:i] + syl[i + 1] + syl[i] + syl[i + 2 :]
                if t not in valid_pinyin:
                    table.setdefault(t, []).append((syl, -3.2))
        if n >= 3:
            for i in range(n):
                d = syl[:i] + syl[i + 1 :]
                if len(d) >= 2 and d not in valid_pinyin:
                    table.setdefault(d, []).append((syl, -3.8))
        for i in range(n):
            dup = syl[: i + 1] + syl[i] + syl[i + 1 :]
            if dup not in valid_pinyin:
                table.setdefault(dup, []).append((syl, -3.8))
    return {k: sorted(set(v), key=lambda x: -x[1])[:3] for k, v in table.items()}


def segment_pinyin_flexible(s: str, valid_pinyin: Set[str]) -> List[Tuple[str, bool]]:
    s = (s or "").lower().replace("ü", "v")
    n = len(s)
    out: List[Tuple[str, bool]] = []
    i = 0
    while i < n:
        found = None
        for j in range(min(n, i + 6), i, -1):
            if s[i:j] in valid_pinyin:
                found = s[i:j]
                break
        if found:
            out.append((found, True))
            i += len(found)
        else:
            out.append((s[i], False))
            i += 1
    return out

_RE_TOK = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*|[0-9]+|.")
_RE_HAS_ASCII = re.compile(r"[A-Za-z]")


def _is_cjk_char(ch: str) -> bool:
    return len(ch) == 1 and ("\u4e00" <= ch <= "\u9fff")


class UERBiGGUFDecoder:
    """Single-Brain Native C++ llama.cpp Unified WFST Decoder over `UER-102M-Bi` GGUF (`Q8_0` / `Q5_K_M`)."""

    def __init__(
        self,
        gguf_path: str | Path,
        vocab_path: str | Path,
        py_table_json: Optional[str | Path] = None,
        bin_dir: str | Path = DEFAULT_BIN_DIR,
        n_threads: int = 4,
        n_ctx: int = 1536,
        n_batch: int = 64,
        n_seq_max: int = 32,
        lexicon=None,
        wfst: Optional[WFSTParams] = None,
    ):
        self.gguf_path = Path(gguf_path)
        self.vocab_path = Path(vocab_path)
        self.lexicon = lexicon
        self.wfst: WFSTParams = wfst if wfst is not None else WFSTParams()
        self._lock = threading.RLock()

        # 1. Exact line-by-line vocab load (never .splitlines()!)
        with self.vocab_path.open("r", encoding="utf-8") as f:
            self.vocab: List[str] = [ln.rstrip("\r\n") for ln in f]
        self.n_vocab = len(self.vocab)
        self.c2i: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.pad_id = int(self.c2i.get("[PAD]", 0))
        self.unk_id = int(self.c2i.get("[UNK]", 100))
        self.cls_id = int(self.c2i.get("[CLS]", 101))
        self.sep_id = int(self.c2i.get("[SEP]", 102))
        self.end_ids = np.array(
            [self.c2i[c] for c in ("[SEP]", "。", "？", "！", "，") if c in self.c2i],
            dtype=np.int64,
        )
        self._word_cache: Dict[str, Tuple[int, ...]] = {}
        self.southern_fuzzy: Dict[str, List[str]] = {}

        # 2. Load purged pinyin -> single-Hanzi token IDs table (inheriting clean purged v12 heteronyms!)
        self.py_to_ids: Dict[str, np.ndarray] = {}
        self.init_to_ids: Dict[str, np.ndarray] = {}
        self._build_pinyin_tables(py_table_json)
        self.valid_pinyin: Set[str] = set(self.py_to_ids.keys()) | set(_DEFAULT_VALID_PINYIN)
        self.valid_prefixes: Set[str] = {s[:k] for s in self.valid_pinyin for k in range(1, len(s) + 1)}
        self.fuzzy_table = _build_static_fuzzy_table(self.valid_pinyin)

        # 3. Build compact cased English/Brand lexicon -> token ID tuples
        self.en_lex: Dict[str, List[Tuple[str, Tuple[int, ...]]]] = {}
        self._build_en_lex()

        # 4. Initialize native C++ llama.cpp context (0 MB VRAM, mmap, AlderLake AVX2+VNNI)
        self.llama = _get_llama_lib(Path(bin_dir))
        mp = self.llama.llama_model_default_params()
        mp.n_gpu_layers = 0
        self.model = self.llama.llama_model_load_from_file(str(self.gguf_path).encode("utf-8"), mp)
        if not self.model:
            raise RuntimeError(f"Failed to load UER-102M-Bi GGUF: {self.gguf_path}")

        self.n_ctx = max(int(n_ctx), 1024)
        self.n_seq_max = min(int(n_seq_max), 32)
        self.n_batch = min(int(n_batch), 64)
        cp = self.llama.llama_context_default_params()
        cp.n_ctx = self.n_ctx
        cp.n_batch = self.n_batch
        cp.n_ubatch = self.n_batch
        cp.n_seq_max = self.n_seq_max
        cp.n_threads = int(n_threads)
        cp.n_threads_batch = int(n_threads)
        cp.kv_unified = True
        self.ctx = self.llama.llama_init_from_model(self.model, cp)
        if not self.ctx:
            raise RuntimeError("Failed to init llama_context for UER-102M-Bi")

        self.mem = self.llama.llama_get_memory(self.ctx)
        self.batch = self.llama.llama_batch_init(self.n_batch, 0, 1)

        # Lightweight exact incremental keystroke prefix + persistent KV cache (0 MB extra RAM, ~15-35ms live typing!)
        self._inc_key: Optional[Tuple] = None
        self._inc_edges: List[List[DagEdge]] = []
        self._inc_pushes: List[List[Tuple[int, Tuple[float, Tuple[int, ...]]]]] = []
        self._inc_kv_valid: bool = False
        self._inc_prefix_to_slot: Dict[Tuple[int, ...], int] = {}
        self._inc_slot_to_prefix: Dict[int, Tuple[int, ...]] = {}
        self._inc_slot_end_pos: Dict[int, int] = {}
        self._inc_next_free: int = 1

    def reset_incremental_cache(self) -> None:
        with self._lock:
            self._inc_key = None
            self._inc_edges = []
            self._inc_pushes = []
            self._inc_kv_valid = False
            self._inc_prefix_to_slot = {}
            self._inc_slot_to_prefix = {}
            self._inc_slot_end_pos = {}
            self._inc_next_free = 1

    def set_southern_fuzzy(self, fuzzy_map: Dict[str, List[str]]) -> None:
        with self._lock:
            self.southern_fuzzy = dict(fuzzy_map or {})
            self.reset_incremental_cache()

    def close(self):
        if getattr(self, "batch", None) is not None:
            try:
                self.llama.llama_batch_free(self.batch)
            except Exception:
                pass
            self.batch = None
        if getattr(self, "ctx", None):
            try:
                self.llama.llama_free(self.ctx)
            except Exception:
                pass
            self.ctx = None
        if getattr(self, "model", None):
            try:
                self.llama.llama_model_free(self.model)
            except Exception:
                pass
            self.model = None

    def _build_pinyin_tables(self, py_table_json: Optional[str | Path]):
        c2i = self.c2i
        loaded_from_v12 = False
        if py_table_json is not None and Path(py_table_json).exists():
            vobj = json.loads(Path(py_table_json).read_text(encoding="utf-8"))
            v12_id2c = vobj["id_to_char"]
            for syl, id_list in vobj.get("py_to_ids", {}).items():
                mapped = [c2i[v12_id2c[i]] for i in id_list if i < len(v12_id2c) and v12_id2c[i] in c2i]
                if mapped:
                    self.py_to_ids[syl] = np.array(mapped, dtype=np.int64)
            for ini, id_list in vobj.get("init_to_ids", {}).items():
                mapped = [c2i[v12_id2c[i]] for i in id_list if i < len(v12_id2c) and v12_id2c[i] in c2i]
                if mapped:
                    self.init_to_ids[ini] = np.array(mapped, dtype=np.int64)
            loaded_from_v12 = bool(self.py_to_ids)

        if not loaded_from_v12:
            from pypinyin import Style, pinyin as pypinyin_fn
            py_map: Dict[str, List[int]] = {}
            init_map: Dict[str, List[int]] = {}
            for tid, tok in enumerate(self.vocab[:21128]):
                if not _is_cjk_char(tok):
                    continue
                pys = pypinyin_fn(tok, style=Style.NORMAL, heteronym=True)
                if not pys or not pys[0]:
                    continue
                for s in pys[0]:
                    s_n = s.lower().replace("ü", "v")
                    if s_n in _DEFAULT_VALID_PINYIN:
                        py_map.setdefault(s_n, []).append(tid)
                        init_map.setdefault(s_n[0], []).append(tid)
            self.py_to_ids = {k: np.array(v, dtype=np.int64) for k, v in py_map.items()}
            self.init_to_ids = {k: np.array(v[:120], dtype=np.int64) for k, v in init_map.items()}

        for u_k, v_k in (("lue", "lve"), ("nue", "nve")):
            if u_k not in self.py_to_ids and v_k in self.py_to_ids:
                self.py_to_ids[u_k] = self.py_to_ids[v_k]

    def _build_en_lex(self):
        def _reg(low: str, disp: str):
            ids = self.encode_text(disp)
            if ids and self.unk_id not in ids:
                lst = self.en_lex.setdefault(low, [])
                if not any(d == disp for d, _ in lst):
                    lst.append((disp, tuple(ids)))

        for k, disp in _BRAND_DISPLAY.items():
            _reg(k.lower(), disp)
        for w in CURATED_CASED_WORDS:
            if w and w.isascii():
                _reg(w.lower(), w)
        for w in top_n_list("en", 12000, wordlist="small"):
            if w and w.isascii() and w.isalpha() and len(w) >= 2:
                _reg(w.lower(), _BRAND_DISPLAY.get(w.lower(), w.lower()))

    def _encode_ascii_word(self, word: str) -> Tuple[int, ...]:
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached
        c2i = self.c2i
        tid = c2i.get(word)
        if tid is not None:
            res = (tid,)
        else:
            low = word.lower()
            tid_l = c2i.get(low)
            if tid_l is not None:
                res = (tid_l,)
            else:
                i = 0
                n = len(low)
                sub: List[int] = []
                ok = True
                while i < n:
                    found = None
                    for j in range(min(n, i + 16), i, -1):
                        wp = low[i:j] if i == 0 else ("##" + low[i:j])
                        wid = c2i.get(wp)
                        if wid is not None:
                            found = (j, wid)
                            break
                    if found is None:
                        ok = False
                        break
                    sub.append(found[1])
                    i = found[0]
                res = tuple(sub) if (ok and sub) else (self.unk_id,)
        if len(self._word_cache) < 80000:
            self._word_cache[word] = res
        return res

    def encode_text(self, text: str) -> List[int]:
        c2i = self.c2i
        unk = self.unk_id
        out: List[int] = []
        for piece in _RE_TOK.findall(text or ""):
            if not piece or piece.isspace():
                continue
            if piece.isascii():
                if piece.isdigit():
                    tid = c2i.get(piece)
                    if tid is not None:
                        out.append(tid)
                    else:
                        out.extend(c2i.get(d, unk) for d in piece)
                elif piece[0].isalpha():
                    out.extend(self._encode_ascii_word(piece))
                else:
                    out.append(c2i.get(piece, unk))
            else:
                out.append(c2i.get(piece, unk))
        return out

    _NUM_UNITS: Set[str] = {
        "am", "pm", "gb", "mb", "tb", "kb", "ms", "hz", "ghz", "mhz", "khz",
        "px", "fps", "dpi", "k", "p", "w", "v", "a", "b", "t", "g", "kg", "mg",
        "km", "cm", "mm", "m", "ml", "l", "d", "h", "s", "min", "sec",
        "kw", "mah", "wh", "st", "nd", "rd", "th", "x",
    }

    def decode_ids(self, seq: Tuple[int, ...] | List[int]) -> str:
        """Detokenize token IDs cleanly: insert space between consecutive ASCII word tokens,
        NEVER between consecutive digits (`4090`, `5432`) or digit+unit (`9pm`, `20km`, `7B`, `16GB`),
        and keep space after `:` before English words (`Error: ECONNREFUSED`)!"""
        out: List[str] = []
        prev_tok = ""
        prev_ascii_word = False
        for tid in seq:
            tok = self.vocab[tid] if 0 <= tid < self.n_vocab else ""
            if not tok or (tok.startswith("[") and tok.endswith("]")):
                continue
            if tok.startswith("##"):
                out.append(tok[2:])
                prev_tok = tok[2:]
                prev_ascii_word = True
                continue
            is_aw = tok.isascii() and (tok[0].isalnum())
            if is_aw and prev_ascii_word:
                glue_num = prev_tok.isdigit() and (tok.isdigit() or tok.lower() in self._NUM_UNITS)
                if not glue_num:
                    out.append(" ")
            elif prev_tok == ":" and tok.isascii() and tok[0].isalpha():
                out.append(" ")
            out.append(tok)
            prev_tok = tok
            prev_ascii_word = is_aw
        return "".join(out)

    def _run_batch(self, items: List[Tuple[int, int, int, int]]) -> int:
        n = len(items)
        b = self.batch
        b.n_tokens = n
        for i, (tid, pos, sid, want_lg) in enumerate(items):
            b.token[i] = tid
            b.pos[i] = pos
            b.n_seq_id[i] = 1
            b.seq_id[i][0] = sid
            b.logits[i] = want_lg
        rc = self.llama.llama_decode(self.ctx, b)
        if rc != 0:
            raise RuntimeError(f"llama_decode failed rc={rc} (n={n})")
        return n - 1

    def _logits_at(self, idx: int) -> np.ndarray:
        ptr = self.llama.llama_get_logits_ith(self.ctx, idx)
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,))

    # ------------------------------------------------------------------
    # Fast Native C++ Scoring (Track B + Stage-2 Universal Bilingual Rerank)
    # ------------------------------------------------------------------
    def score_candidates(
        self,
        context: str,
        candidates: List[str],
        len_norm: float = 0.0,
        eos_w: float = 0.0,
        cancel_fn: Optional[Callable[[], bool]] = None,
    ) -> Optional[Dict[str, float]]:
        if not candidates:
            return {}
        if cancel_fn is not None and cancel_fn():
            return None
        with self._lock:
            ctx_ids = [self.cls_id] + self.encode_text((context or "")[-160:])
            encs = [self.encode_text(c) for c in candidates]
            if not any(encs):
                return {c: -1e9 for c in candidates}

            min_l = min(len(e) for e in encs)
            lcp_len = 0
            while lcp_len < min_l and all(e[lcp_len] == encs[0][lcp_len] for e in encs[1:]):
                lcp_len += 1
            lcp_len = min(lcp_len, max(0, min_l - 1))

            self._inc_kv_valid = False
            self.llama.llama_memory_clear(self.mem, True)
            prefix = ctx_ids + encs[0][:lcp_len]
            # Prefill context + shared LCP once in seq 0
            items_p = [(tid, i, 0, 1 if i >= len(ctx_ids) - 1 else 0) for i, tid in enumerate(prefix)]
            lcp_score = 0.0
            lcp_valid = 0
            lp_after_lcp = None
            for off in range(0, len(items_p), self.n_batch):
                sub = items_p[off : off + self.n_batch]
                self._run_batch(sub)
                for j, (tid, pos, _, wlg) in enumerate(sub):
                    if wlg == 1:
                        lp = _log_softmax_1d(self._logits_at(j))
                        nxt_i = pos + 1
                        if nxt_i < len(prefix):
                            nxt_t = prefix[nxt_i]
                            if nxt_t != self.unk_id:
                                lcp_score += float(lp[nxt_t])
                                lcp_valid += 1
                        else:
                            lp_after_lcp = lp

            assert lp_after_lcp is not None
            base_pos = len(prefix)
            out: Dict[str, float] = {}
            need_eos = (eos_w > 0.0) and (len(self.end_ids) > 0)

            for bi, (cand, enc) in enumerate(zip(candidates, encs)):
                if cancel_fn is not None and cancel_fn():
                    return None
                suf = enc[lcp_len:]
                sc = lcp_score
                nv = lcp_valid
                if not suf:
                    out[cand] = sc / (nv ** len_norm) if (len_norm > 0.0 and nv > 0) else sc
                    continue
                if suf[0] != self.unk_id:
                    sc += float(lp_after_lcp[suf[0]])
                    nv += 1
                if len(suf) > 1 or need_eos:
                    sid = 1
                    self.llama.llama_memory_seq_rm(self.mem, sid, -1, -1)
                    self.llama.llama_memory_seq_cp(self.mem, 0, sid, 0, -1)
                    feed = suf if need_eos else suf[:-1]
                    items_s = [(tid, base_pos + k, sid, 1) for k, tid in enumerate(feed)]
                    self._run_batch(items_s)
                    for k in range(len(suf) - 1):
                        lp = _log_softmax_1d(self._logits_at(k))
                        nt = suf[k + 1]
                        if nt != self.unk_id:
                            sc += float(lp[nt])
                            nv += 1
                    if need_eos:
                        lp_end = _log_softmax_1d(self._logits_at(len(suf) - 1))
                        end_lp = float(np.log(np.sum(np.exp(lp_end[self.end_ids])) + 1e-12))
                        sc += eos_w * end_lp
                if len_norm > 0.0 and nv > 0:
                    sc = sc / (nv ** len_norm)
                out[cand] = sc
            return out

    # ------------------------------------------------------------------
    # Unified Single-Brain Native C++ WFST Lattice Beam Search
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

    def can_fuzzy_repair(self, pinyin_str: str) -> bool:
        s = (pinyin_str or "").strip().lower().replace("ü", "v")
        if not s or not s.isascii():
            return False
        parts = [p for p in re.split(r"[\s']+", s) if p]
        if not parts or any(not p.isalpha() for p in parts):
            return False
        vp, ft = self.valid_pinyin, self.fuzzy_table
        repaired = False
        for part in parts:
            if self._can_segment_full_pinyin(part):
                continue
            n = len(part)
            if n < 3:
                return False
            c0 = [False] * (n + 1)
            c1 = [False] * (n + 1)
            c0[n] = c1[n] = True
            for i in range(n - 1, -1, -1):
                for j in range(min(n, i + 6), i, -1):
                    sub = part[i:j]
                    if sub in vp:
                        if c0[j]:
                            c0[i] = True
                        if c1[j]:
                            c1[i] = True
                    elif c0[j] and len(sub) >= 2 and sub in ft:
                        c1[i] = True
            if not c1[0]:
                return False
            repaired = True
        return repaired

    def _split_glued_mixed_token(self, wp: str) -> List[str]:
        raw_pieces = [x for x in _RE_GLUED_MIXED_SPLIT.split(wp) if x]
        if not raw_pieces:
            return [wp]
        refined: List[str] = []
        for pc in raw_pieces:
            pc_low = pc.lower()
            if (
                len(pc) >= 5
                and pc[0].isupper()
                and pc[1:].islower()
                and pc_low not in self.en_lex
                and pc_low not in _BRAND_DISPLAY
                and zipf_frequency(pc_low, "en", wordlist="best") < 2.2
            ):
                best_k = None
                best_sc = -1e9
                for k in range(min(len(pc) - 2, 14), 1, -1):
                    hl = pc[:k].lower()
                    tl = pc[k:]
                    if (hl in self.en_lex or hl in _BRAND_DISPLAY) and self._can_segment_full_pinyin(tl):
                        sc = zipf_frequency(hl, "en", wordlist="best") + (3.2 if hl in _BRAND_DISPLAY else 0.0)
                        if pc[k - 1 : k + 1].lower() in ("sh", "ch", "zh"):
                            sc -= 1.8  # avoid stealing 's' from `shaobing` (`Whites|haobing` -> `White|shaobing`)!
                        if sc > best_sc:
                            best_sc = sc
                            best_k = k
                if best_k is not None:
                    refined.append(pc[:best_k])
                    refined.append(pc[best_k:])
                else:
                    refined.append(pc)
            else:
                refined.append(pc)
        has_py = any(
            x.islower() and x.isalpha() and len(x) >= 2 and (
                self._can_segment_full_pinyin(x)
                or (len(x) >= 7 and any(self._can_segment_full_pinyin(x[i:]) for i in range(4, len(x) - 2)))
            )
            for x in refined
        )
        return refined if (len(refined) >= 2 and has_py) else [wp]

    _LEAD_WRAP = "\"'([{（【“"
    _TRAIL_WRAP = "\"')]}）】”:"

    def _peel_wrapper_punct(self, wp: str) -> List[str]:
        """Peel outer wrapper punctuation (`"ming`, `jian"`, `(yi`, `fu)`, `fu:`, `[ku`, `xiao]`) into separate tokens
        while keeping URLs, paths, emails, times (`7:30am`, `22:45`), IPs (`127.0.0.1:5432`), and `.env` untouched!"""
        if len(wp) <= 1 or any(m in wp for m in ("://", "@", "\\", "--")):
            return [wp]
        # Keep `Error:` / `TypeError:` intact if capitalized English before colon? No, peeling `:` works cleanly with `decode_ids`!
        lead: List[str] = []
        trail: List[str] = []
        core = wp
        while len(core) > 1 and core[0] in self._LEAD_WRAP:
            lead.append(core[0])
            core = core[1:]
        while len(core) > 1 and core[-1] in self._TRAIL_WRAP:
            # Never split a trailing colon off a pure-digit time or IP (rare at end, guarded anyway)
            if core[-1] == ":" and core[:-1].isdigit():
                break
            trail.append(core[-1])
            core = core[:-1]
        if not lead and not trail:
            return [wp]
        trail.reverse()
        return lead + ([core] if core else []) + trail

    def _parse_input_parts(self, s_raw: str, allow_en_lane: bool) -> List[Tuple[str, bool, bool]]:
        segments: List[Tuple[str, bool]] = []
        if "`" in s_raw:
            for idx_c, ch_s in enumerate(s_raw.split("`")):
                if ch_s:
                    segments.append((ch_s, idx_c % 2 == 1))
        else:
            segments.append((s_raw, False))

        out: List[Tuple[str, bool, bool]] = []
        for seg_txt, is_pin in segments:
            if is_pin:
                for p in re.split(r"\s+", seg_txt.strip()):
                    if p:
                        out.append((p, True, False))
                continue
            ts = re.split(r"(\s+)", seg_txt.strip())
            n_ts = len(ts)
            for ti in range(0, n_ts, 2):
                wp_orig = ts[ti]
                if not wp_orig:
                    continue
                left_d = (ti >= 2 and len(ts[ti - 1]) >= 2)
                right_d = (ti + 1 < n_ts and len(ts[ti + 1]) >= 2)
                dbl_iso = (left_d or right_d) and (len(wp_orig) <= 12)
                peeled = self._peel_wrapper_punct(wp_orig)
                for wp in peeled:
                    is_dbl_p = dbl_iso and (len(peeled) == 1)
                    if "'" in wp and wp.replace("'", "").islower() and wp.replace("'", "").isalpha() and wp.lower() not in STRONG_EN_WORDS:
                        # Only split Chinese apostrophe pinyin (`xi'an`, `fang'an`), NOT English contractions (`let's`, `don't`)!
                        ap_pts = [q for q in wp.split("'") if q]
                        if ap_pts and all(self._can_segment_full_pinyin(q) for q in ap_pts):
                            for q in ap_pts:
                                out.append((q, False, False))
                        else:
                            out.append((wp, False, is_dbl_p))
                    elif (
                        allow_en_lane
                        and (len(wp) >= 6 or (len(wp) >= 4 and wp[0].isdigit()))
                        and bool(re.fullmatch(r"[A-Za-z0-9]+(?:\.[0-9]+[A-Za-z]*)?", wp))
                        and any("a" <= c <= "z" for c in wp)
                        and (any("A" <= c <= "Z" for c in wp) or any("0" <= c <= "9" for c in wp))
                    ):
                        for pc in self._split_glued_mixed_token(wp):
                            out.append((pc, False, False))
                    else:
                        out.append((wp, False, is_dbl_p))
        return out

    def _build_dual_lane_edges(
        self,
        raw_input: str,
        allow_en_lane: bool = True,
        allow_fuzzy: bool = False,
        use_lexicon: bool = True,
        en_pred=None,
    ) -> Tuple[int, List[List[DagEdge]]]:
        s_raw = (raw_input or "").strip()
        if not s_raw:
            return 0, []
        parsed = self._parse_input_parts(s_raw, allow_en_lane=allow_en_lane)
        if not parsed:
            return 0, []

        raw_parts = [p for p, _, _ in parsed]
        pin_flags = [pf for _, pf, _ in parsed]
        dbl_flags = [df for _, _, df in parsed]
        low_parts = [p.lower().replace("ü", "v") for p in raw_parts]
        total_len = sum(len(p) for p in low_parts)
        compact_all = "".join(low_parts)
        edges: List[List[DagEdge]] = [[] for _ in range(total_len)]
        vp, wf = self.valid_pinyin, self.wfst

        lex_edges: List[List[DagEdge]] = [[] for _ in range(total_len)]
        if use_lexicon and self.lexicon is not None and total_len >= 3:
            for pos in range(total_len - 2):
                for ep, word, bonus in self.lexicon.probe_spans(compact_all, pos, max_span_len=24, per_span_limit=2):
                    w_ids = self.encode_text(word)
                    if w_ids and self.unk_id not in w_ids:
                        lex_edges[pos].append((ep, None, True, float(bonus), tuple(w_ids)))

        offset = 0
        num_parts = len(raw_parts)
        for p_idx, (orig_p, part, is_pin, is_dbl) in enumerate(zip(raw_parts, low_parts, pin_flags, dbl_flags)):
            n = len(part)
            is_last = (p_idx == num_parts - 1)
            has_upper = any("A" <= c <= "Z" for c in orig_p)
            non_alpha = not orig_p.isalpha()
            cand_e: List[List[DagEdge]] = [[] for _ in range(n)]

            if is_pin:
                emitted = False
                if n == 1 and part.isalpha():
                    uid = self.c2i.get(part.upper())
                    if uid is not None:
                        cand_e[0].append((n, None, True, 0.0, (uid,)))
                        emitted = True
                if part in _BRAND_DISPLAY:
                    bids = tuple(self.encode_text(_BRAND_DISPLAY[part]))
                    if bids and self.unk_id not in bids:
                        cand_e[0].append((n, None, True, 0.2, bids))
                        emitted = True
                elif part in self.en_lex:
                    for _, fids in self.en_lex.get(part, [])[:1]:
                        cand_e[0].append((n, None, True, 0.0, fids))
                        emitted = True
                if en_pred is not None and orig_p.isalpha() and 3 <= n <= 16:
                    if is_last:
                        for hi, hw in enumerate(en_pred.predict_word(orig_p, limit=2)):
                            hids = tuple(self.encode_text(hw))
                            if hids and self.unk_id not in hids:
                                cand_e[0].append((n, None, True, 0.3 - 0.3 * hi, hids))
                                emitted = True
                    if n >= 5 and part not in self.en_lex:
                        for ci, cw in enumerate(en_pred.correct_typo(part, limit=2)):
                            cids = tuple(self.encode_text(cw))
                            if cids and self.unk_id not in cids:
                                cand_e[0].append((n, None, True, 0.2 - 0.3 * ci, cids))
                                emitted = True
                rids = tuple(self.encode_text(orig_p))
                if rids and self.unk_id not in rids:
                    cand_e[0].append((n, None, True, -0.8 if emitted else 0.0, rids))
                edges[offset].extend([(offset + ep, syl, isf, bon, fids) for ep, syl, isf, bon, fids in cand_e[0]])
                offset += n
                continue

            can_zh = (not has_upper) and (not non_alpha) and self._can_segment_full_pinyin(part)
            if (not has_upper) and (not non_alpha):
                seg_pen = -float(wf.eta_seg)
                for i in range(n):
                    for j in range(min(n, i + 6), i, -1):
                        sub = part[i:j]
                        if sub in vp:
                            cand_e[i].append((j, sub, True, seg_pen, None))

            is_fuzzy = (not has_upper) and (not non_alpha) and n >= 6 and (not can_zh) and self.can_fuzzy_repair(part)
            if (allow_fuzzy or is_fuzzy) and (not has_upper) and (not non_alpha) and n >= 3 and (not can_zh):
                ft = self.fuzzy_table
                for i in range(n):
                    for j in range(min(n, i + 6), i + 1, -1):
                        sub = part[i:j]
                        if sub not in vp and sub in ft:
                            for rep_syl, pen in ft[sub][:2]:
                                cand_e[i].append((j, rep_syl, True, float(pen) - float(wf.eta_seg), None))

            if allow_en_lane:
                if has_upper or non_alpha:
                    uids = tuple(self.encode_text(orig_p))
                    if uids and self.unk_id not in uids:
                        cand_e[0].append((n, None, True, 0.0, uids))
                    if is_last and num_parts >= 2 and en_pred is not None and orig_p.isalpha() and 3 <= n <= 14:
                        for hi, hw in enumerate(en_pred.predict_word(orig_p, limit=2)):
                            hids = tuple(self.encode_text(hw))
                            if hids and self.unk_id not in hids:
                                cand_e[0].append((n, None, True, 0.6 - 0.3 * hi, hids))
                elif part in self.en_lex:
                    if part not in vp:
                        for _, fids in self.en_lex.get(part, [])[:1]:
                            cand_e[0].append((n, None, True, 0.0, fids))
                    elif num_parts >= 2 and (part in STRONG_EN_WORDS or part in _DUAL_EN_PY_COLLIDE or part in _BRAND_DISPLAY):
                        for _, fids in self.en_lex.get(part, [])[:1]:
                            cand_e[0].append((n, None, True, float(wf.log_p_space_del) if is_dbl else float(wf.log_p_cs), fids))
                    if is_last and num_parts >= 2 and en_pred is not None and part not in vp and 3 <= n <= 14:
                        eh = en_pred.predict_word(part, limit=2)
                        if eh and en_pred._vocab.get(eh[0].lower(), ("", 99999))[1] < 250:
                            hids = tuple(self.encode_text(eh[0]))
                            if hids and self.unk_id not in hids:
                                cand_e[0].append((n, None, True, 0.5, hids))
                else:
                    is_wide_en = (
                        part.isalpha()
                        and part not in vp
                        and (
                            part in CODE_KEYWORDS
                            or (en_pred is not None and part in en_pred._vocab)
                            or (len(part) >= 4 and zipf_frequency(part, "en", wordlist="small") >= 2.5)
                            or (len(part) >= 5 and zipf_frequency(part, "en", wordlist="best") >= 2.0)
                        )
                    )
                    if is_wide_en:
                        wids = tuple(self.encode_text(orig_p))
                        if wids and self.unk_id not in wids:
                            cand_e[0].append((n, None, True, 0.0, wids))
                    has_sp_pref = False
                    if (not is_wide_en) and is_last and num_parts >= 2 and en_pred is not None and part.isalpha() and 3 <= n <= 14 and part not in vp:
                        eh = en_pred.predict_word(part, limit=2)
                        if eh:
                            r0 = en_pred._vocab.get(eh[0].lower(), ("", 99999))[1]
                            max_r = 500 if n == 3 else 2000
                            if r0 < max_r:
                                has_sp_pref = True
                                for hi, hw in enumerate(eh):
                                    if en_pred._vocab.get(hw.lower(), ("", 99999))[1] < max_r:
                                        hids = tuple(self.encode_text(hw))
                                        if hids and self.unk_id not in hids:
                                            cand_e[0].append((n, None, True, 0.6 - 0.3 * hi, hids))
                                rids = tuple(self.encode_text(part))
                                if rids and self.unk_id not in rids:
                                    cand_e[0].append((n, None, True, -1.8, rids))
                    if (not is_wide_en) and (not has_sp_pref) and en_pred is not None and part.isalpha() and 5 <= n <= 16 and part not in vp:
                        for ci, cw in enumerate(en_pred.correct_typo(part, limit=2)):
                            cids = tuple(self.encode_text(cw))
                            if cids and self.unk_id not in cids:
                                cand_e[0].append((n, None, True, float(wf.log_p_edit_en) - 0.5 * ci, cids))

                if (not has_upper) and (not non_alpha) and n >= 5 and (not can_zh):
                    for i in range(n):
                        for j in range(min(n, i + 14), i + 1, -1):
                            if i == 0 and j == n:
                                continue
                            sub = part[i:j]
                            if sub in vp:
                                continue
                            if sub in _BRAND_DISPLAY or (len(sub) >= 5 and sub in self.en_lex):
                                for _, fids in self.en_lex.get(sub, [])[:1]:
                                    cand_e[i].append((j, None, True, 0.0, fids))
                            elif len(sub) >= 5 and (
                                (en_pred is not None and sub in en_pred._vocab)
                                or zipf_frequency(sub, "en", wordlist="best") >= 3.0
                            ):
                                sids = tuple(self.encode_text(sub))
                                if sids and self.unk_id not in sids:
                                    cand_e[i].append((j, None, True, 0.0, sids))
                elif (not has_upper) and (not non_alpha) and n >= 6 and can_zh:
                    for i in range(n):
                        for j in range(min(n, i + 10), i + 1, -1):
                            if i == 0 and j == n:
                                continue
                            sub = part[i:j]
                            if sub in _BRAND_DISPLAY and sub in self.en_lex and (len(sub) >= 3 or sub == "ai"):
                                if (i == 0 or self._can_segment_full_pinyin(part[:i])) and (j == n or self._can_segment_full_pinyin(part[j:])):
                                    for _, fids in self.en_lex.get(sub, [])[:1]:
                                        cand_e[i].append((j, None, True, float(wf.log_p_cs), fids))

                if is_last and en_pred is not None and (not has_upper) and (not non_alpha) and n >= 6 and (not can_zh) and (not is_fuzzy):
                    for i in range(max(2, n - 12), n - 2):
                        tail = part[i:n]
                        if tail in vp or tail in _BRAND_DISPLAY:
                            continue
                        eh = en_pred.predict_word(tail, limit=2)
                        if not eh:
                            continue
                        r0 = en_pred._vocab.get(eh[0].lower(), ("", 99999))[1]
                        max_r = 500 if len(tail) == 3 else 2000
                        if tail in self.en_lex and r0 >= 250:
                            continue
                        if r0 < max_r:
                            cap = 250 if tail in self.en_lex else max_r
                            for hi, hw in enumerate(eh):
                                if en_pred._vocab.get(hw.lower(), ("", 99999))[1] < cap:
                                    hids = tuple(self.encode_text(hw))
                                    if hids and self.unk_id not in hids:
                                        cand_e[i].append((n, None, True, 0.6 - 0.3 * hi, hids))

            for i in range(n):
                for ep, _, isf, bon, fids in lex_edges[offset + i]:
                    if ep <= offset + n:
                        cand_e[i].append((ep - offset, None, isf, bon, fids))

            if allow_en_lane and (not has_upper) and (not non_alpha) and n == 1 and num_parts >= 2 and part.isalpha():
                if (p_idx > 0 and len(low_parts[p_idx - 1]) >= 2) or (p_idx + 1 < num_parts and len(low_parts[p_idx + 1]) >= 2):
                    ch = part[0]
                    uid = self.c2i.get(ch.upper())
                    if uid is not None:
                        lb = float(wf.log_p_space_del) if is_dbl else (float(wf.log_p_letter) if ch in ("a", "e", "o") else max(0.8, float(wf.log_p_letter) + 2.0))
                        cand_e[0].append((1, None, True, lb, (uid,)))
                        if ch not in ("a", "e", "o") and ch in self.init_to_ids:
                            cand_e[0].append((1, ch, False, lb - 6.0, None))

            if allow_en_lane and (not has_upper) and (not non_alpha) and n >= 3:
                cl = [False] * (n + 1)
                cl[0] = True
                for i in range(n):
                    if cl[i]:
                        for nxt, _, isf, _, _ in cand_e[i]:
                            if isf:
                                cl[nxt] = True
                cr = [False] * (n + 1)
                cr[n] = True
                for i in range(n - 1, -1, -1):
                    for nxt, _, isf, _, _ in cand_e[i]:
                        if isf and cr[nxt]:
                            cr[i] = True
                            break
                for i in range(n):
                    if i < n - 1 and cl[i] and cr[i + 1]:
                        ch = part[i]
                        is_v = ch in ("a", "e", "o")
                        if (not is_v) and i == n - 2 and part[n - 1] in ("a", "e", "o"):
                            continue
                        uid = self.c2i.get(ch.upper())
                        if uid is not None:
                            if is_v:
                                cand_e[i].append((i + 1, None, True, float(wf.log_p_letter), (uid,)))
                            elif not can_zh:
                                cb = max(0.8, float(wf.log_p_letter) + 2.0)
                                cand_e[i].append((i + 1, None, True, cb, (uid,)))
                                if ch in self.init_to_ids:
                                    cand_e[i].append((i + 1, ch, False, cb - 6.0, None))
                            elif n >= 6:
                                cand_e[i].append((i + 1, None, True, float(wf.log_p_letter) - 1.4, (uid,)))
                    if (not can_zh) and n >= 6 and i + 2 <= n and part[i : i + 2] == "ai" and cl[i] and cr[i + 2]:
                        aids = tuple(self.encode_text("AI"))
                        if aids and self.unk_id not in aids:
                            cand_e[i].append((i + 2, None, True, float(wf.log_p_cs), aids))

            ce = [False] * (n + 1)
            ce[n] = True
            for i in range(n - 1, -1, -1):
                for nxt, _, _, _, _ in cand_e[i]:
                    if ce[nxt]:
                        ce[i] = True
                        break
            if ce[0]:
                cs = [False] * (n + 1)
                cs[0] = True
                for i in range(n):
                    if not cs[i]:
                        continue
                    for ep_l, syl, isf, bon, fids in cand_e[i]:
                        if ce[ep_l]:
                            edges[offset + i].append((offset + ep_l, syl, isf, bon, fids))
                            cs[ep_l] = True
            else:
                if non_alpha or has_upper:
                    oids = tuple(self.encode_text(orig_p))
                    if oids and self.unk_id not in oids:
                        edges[offset].append((offset + n, None, True, -1.5, oids))
                    else:
                        return 0, []
                else:
                    segs = segment_pinyin_flexible(part, valid_pinyin=vp)
                    if not segs:
                        return 0, []
                    full_chars = sum(len(t) for t, isf in segs if isf and len(t) >= 2)
                    # Structural anti-hallucination guard: do NOT chop unsegmentable keyboard mash / Latin /
                    # long-tail EN (`asdfghjkl`, `ibuprofen`, `lorem`) or multi-word all-consonant acronyms
                    # (`ddl`, `hdd`, `wfh`, `lgtm`) into single-letter Chinese initials!
                    is_non_zh_mash = (n >= 6 and (full_chars / n) < 0.55)
                    is_inline_acronym = (
                        allow_en_lane
                        and num_parts >= 2
                        and 2 <= n <= 5
                        and part.isalpha()
                        and not any(v in part for v in "aeiou")
                    )
                    if allow_en_lane and (is_non_zh_mash or is_inline_acronym):
                        disp_tok = orig_p.upper() if is_inline_acronym else orig_p
                        oids = tuple(self.encode_text(disp_tok))
                        if oids and self.unk_id not in oids:
                            edges[offset].append((offset + n, None, True, 0.0, oids))
                        else:
                            # Subword-fallback character-by-character verbatim ASCII (zero Chinese hallucination!)
                            cids = tuple(self.c2i.get(ch, self.unk_id) for ch in disp_tok)
                            if self.unk_id not in cids:
                                edges[offset].append((offset + n, None, True, 0.0, cids))
                            else:
                                return 0, []
                    else:
                        cur = 0
                        for tok_s, isf in segs:
                            edges[offset + cur].append((offset + cur + len(tok_s), tok_s, isf, 0.0 if isf else -0.5, None))
                            cur += len(tok_s)
            offset += n

        return total_len, edges

    def decode_dual_lane_beam(
        self,
        raw_input: str,
        context: str = "",
        beam_size: int = 5,
        per_syl_cap: int = 160,
        allow_en_lane: bool = True,
        allow_fuzzy: bool = False,
        use_incremental: bool = True,
        use_lexicon: bool = True,
        en_pred=None,
        cancel_fn=None,
    ) -> Tuple[List[Tuple[str, float]], float]:
        """Single-Brain Native C++ `llama_memory_seq_cp` Unified WFST Beam Search with exact incremental keystroke reuse."""
        t0 = time.perf_counter()
        total_len, edges = self._build_dual_lane_edges(
            raw_input, allow_en_lane=allow_en_lane, allow_fuzzy=allow_fuzzy, use_lexicon=use_lexicon, en_pred=en_pred
        )
        if total_len == 0 or not edges[0]:
            return ([], 0.0)

        def _valid_ids(tok: str, is_full: bool) -> np.ndarray:
            arr = self.py_to_ids.get(tok) if is_full else self.init_to_ids.get(tok)
            if arr is None:
                arr = self.py_to_ids.get(tok) or self.init_to_ids.get(tok)
            if arr is None or len(arr) == 0:
                return np.array([self.unk_id], dtype=np.int64)
            if is_full and self.southern_fuzzy:
                alts = self.southern_fuzzy.get(tok)
                if alts:
                    parts_a = [arr[:per_syl_cap]]
                    for a_s in alts:
                        aa = self.py_to_ids.get(a_s)
                        if aa is not None and len(aa) > 0:
                            parts_a.append(aa[: min(60, per_syl_cap)])
                    if len(parts_a) > 1:
                        return np.unique(np.concatenate(parts_a))[:per_syl_cap]
            return arr[:per_syl_cap]

        with self._lock:
            ctx_tail = (context or "")[-120:]
            ctx_ids = [self.cls_id] + self.encode_text(ctx_tail)
            base_pos = len(ctx_ids)
            lex_ver = getattr(self.lexicon, "version", 0) if (use_lexicon and self.lexicon is not None) else 0
            inc_key = (
                ctx_tail, beam_size, per_syl_cap, bool(allow_en_lane), bool(allow_fuzzy),
                int(lex_ver), round(self.wfst.eta_seg, 3), round(self.wfst.log_p_letter, 3),
                round(self.wfst.log_p_cs, 3),
            )

            div_pos = 0
            if use_incremental and self._inc_key == inc_key and self._inc_edges and self._inc_pushes:
                max_cmp = min(len(edges), len(self._inc_edges), len(self._inc_pushes))
                while div_pos < max_cmp and edges[div_pos] == self._inc_edges[div_pos]:
                    div_pos += 1

            reuse_kv = bool(div_pos > 0 and self._inc_kv_valid)
            lp0 = None
            if not reuse_kv:
                self._inc_kv_valid = False
                self.llama.llama_memory_clear(self.mem, True)
                last_i = self._run_batch([(tid, i, 0, 1 if i == base_pos - 1 else 0) for i, tid in enumerate(ctx_ids)])
                lp0 = _log_softmax_1d(self._logits_at(last_i))

            buckets: List[List[Tuple[float, Tuple[int, ...]]]] = [[] for _ in range(total_len + 1)]
            keep_inc = bool(use_incremental and total_len <= 40)
            step_pushes: List[List[Tuple[int, Tuple[float, Tuple[int, ...]]]]] = (
                [[] for _ in range(total_len)] if keep_inc else []
            )
            beam0 = max(beam_size * 3, 18)

            def _score_forced_from_seq(parent_sid: int, p_len: int, sc0: float, seq0: Tuple[int, ...], fids: Tuple[int, ...], bias: float, lp_first: np.ndarray) -> Tuple[float, Tuple[int, ...]]:
                sc = sc0 + float(lp_first[fids[0]]) + bias
                if len(fids) == 1:
                    return (sc, seq0 + fids)
                tmp_sid = self.n_seq_max - 1
                self.llama.llama_memory_seq_rm(self.mem, tmp_sid, -1, -1)
                self.llama.llama_memory_seq_cp(self.mem, parent_sid, tmp_sid, 0, -1)
                items_f = [(tid, base_pos + p_len + k, tmp_sid, 1) for k, tid in enumerate(fids[:-1])]
                self._run_batch(items_f)
                for k in range(len(fids) - 1):
                    lpf = _log_softmax_1d(self._logits_at(k))
                    sc += float(lpf[fids[k + 1]])
                return (sc, seq0 + fids)

            if div_pos > 0:
                for p in range(div_pos):
                    cp_p = self._inc_pushes[p]
                    if keep_inc:
                        step_pushes[p] = cp_p
                    for dst, item in cp_p:
                        if div_pos <= dst <= total_len:
                            buckets[dst].append(item)
            else:
                assert lp0 is not None
                p0_p = []
                for nxt, syl, isf, bias, fids in edges[0]:
                    if fids is not None:
                        it = _score_forced_from_seq(0, 0, 0.0, (), fids, bias, lp0)
                        buckets[nxt].append(it)
                        if keep_inc:
                            p0_p.append((nxt, it))
                    else:
                        vt = _valid_ids(syl or "", isf)
                        row = lp0[vt]
                        k = min(beam0, len(vt))
                        idx = np.argpartition(-row, k - 1)[:k] if k < len(vt) else np.arange(len(vt))
                        for j in idx:
                            it = (float(row[j]) + bias, (int(vt[j]),))
                            buckets[nxt].append(it)
                            if keep_inc:
                                p0_p.append((nxt, it))
                if keep_inc:
                    step_pushes[0] = p0_p

            max_slots = self.n_seq_max - 2  # reserve seq 0 (ctx) and seq n_seq_max-1 (forced scratch)
            if reuse_kv:
                prefix_to_slot: Dict[Tuple[int, ...], int] = dict(self._inc_prefix_to_slot)
                slot_to_prefix: Dict[int, Tuple[int, ...]] = dict(self._inc_slot_to_prefix)
                slot_end_pos: Dict[int, int] = dict(self._inc_slot_end_pos)
                next_free = int(self._inc_next_free)
            else:
                prefix_to_slot = {}
                slot_to_prefix = {}
                slot_end_pos = {}
                next_free = 1

            def _alloc(cur_pos: int, prot: Set[Tuple[int, ...]]) -> int:
                for s in range(1, max_slots + 1):
                    if s not in slot_to_prefix:
                        return s
                for s, ep in list(slot_end_pos.items()):
                    pf = slot_to_prefix.get(s)
                    if ep < cur_pos and (pf not in prot):
                        slot_end_pos.pop(s, None)
                        slot_to_prefix.pop(s, None)
                        if pf is not None:
                            prefix_to_slot.pop(pf, None)
                        self.llama.llama_memory_seq_rm(self.mem, s, -1, -1)
                        return s
                for s, pf in list(slot_to_prefix.items()):
                    if pf not in prot:
                        slot_end_pos.pop(s, None)
                        del prefix_to_slot[pf]
                        del slot_to_prefix[s]
                        self.llama.llama_memory_seq_rm(self.mem, s, -1, -1)
                        return s
                oldest = min(slot_end_pos.keys(), key=lambda x: slot_end_pos[x])
                pf = slot_to_prefix.pop(oldest, None)
                slot_end_pos.pop(oldest, None)
                if pf is not None:
                    prefix_to_slot.pop(pf, None)
                self.llama.llama_memory_seq_rm(self.mem, oldest, -1, -1)
                return oldest

            first_pos_set = {nxt for nxt, _, _, _, _ in edges[0]}
            start_pos = max(1, div_pos)
            for pos in range(start_pos, total_len):
                bkt = buckets[pos]
                if not bkt or not edges[pos]:
                    buckets[pos] = []
                    continue
                if cancel_fn is not None and cancel_fn():
                    self._inc_kv_valid = False
                    return ([], (time.perf_counter() - t0) * 1000.0)

                pos_cap = min(beam_size + 2, 10) if pos in first_pos_set else beam_size
                bkt.sort(key=lambda x: x[0], reverse=True)
                kept: List[Tuple[float, Tuple[int, ...]]] = []
                seen_s = set()
                for sc, seq in bkt:
                    if seq in seen_s:
                        continue
                    seen_s.add(seq)
                    kept.append((sc, seq))
                    if len(kept) >= pos_cap:
                        break
                # Mid-beam bilingual diversity guard (preserves 1 opposite-lane collision prefix within 10 nats!)
                if allow_en_lane and kept and len(bkt) > len(kept):
                    t0_sc = kept[0][0]
                    k_has_en = any(bool(_RE_HAS_ASCII.search(self.decode_ids(s))) for _, s in kept)
                    k_has_zh = any(not _RE_HAS_ASCII.search(self.decode_ids(s)) for _, s in kept)
                    if k_has_zh != k_has_en:
                        for sc, seq in bkt[len(kept) :]:
                            if (t0_sc - sc) > 10.0:
                                break
                            if seq not in seen_s and (bool(_RE_HAS_ASCII.search(self.decode_ids(seq))) != k_has_en):
                                kept.append((sc, seq))
                                break
                buckets[pos] = []

                future_p = {fseq[:-1] for fp in range(pos + 1, total_len) for _, fseq in buckets[fp] if len(fseq) > 1}
                prot = future_p | {s[:-1] for _, s in kept if len(s) > 1} | {s for _, s in kept}

                # Eagerly reclaim finished/dead KV slots BEFORE branching new beams so kv_unified NEVER fills up!
                for s_old, ep_old in list(slot_end_pos.items()):
                    pf_old = slot_to_prefix.get(s_old)
                    if ep_old < pos and (pf_old not in prot):
                        slot_end_pos.pop(s_old, None)
                        slot_to_prefix.pop(s_old, None)
                        if pf_old is not None:
                            prefix_to_slot.pop(pf_old, None)
                        self.llama.llama_memory_seq_rm(self.mem, s_old, -1, -1)

                # Snapshot ONLY slots already committed in llama KV memory BEFORE this pos step!
                # Pass 1: copy/allocate all NEW prefixes while committed parents are 100% intact in KV memory.
                # Pass 2: only AFTER all seq_cp's finish, truncate+re-eval any existing slot in `kept`!
                committed_slots = dict(prefix_to_slot)
                batch_items: List[Tuple[int, int, int, int]] = []
                kept_sids: List[int] = [0] * len(kept)
                reuse_existing: List[Tuple[int, Tuple[int, ...], int]] = []
                for ki, (sc, seq) in enumerate(kept):
                    if seq in committed_slots:
                        sid = committed_slots[seq]
                        slot_end_pos[sid] = pos
                        kept_sids[ki] = sid
                        reuse_existing.append((ki, seq, sid))
                        continue
                    sid = _alloc(pos, prot)
                    parent = seq[:-1]
                    if not parent:
                        self.llama.llama_memory_seq_cp(self.mem, 0, sid, 0, -1)
                        batch_items.append((seq[0], base_pos, sid, 1))
                    elif parent in committed_slots and slot_to_prefix.get(committed_slots[parent]) == parent:
                        self.llama.llama_memory_seq_cp(self.mem, committed_slots[parent], sid, 0, -1)
                        batch_items.append((seq[-1], base_pos + len(parent), sid, 1))
                    else:
                        self.llama.llama_memory_seq_cp(self.mem, 0, sid, 0, -1)
                        for ti, tid in enumerate(seq):
                            batch_items.append((tid, base_pos + ti, sid, 1 if ti == len(seq) - 1 else 0))
                    prefix_to_slot[seq] = sid
                    slot_to_prefix[sid] = seq
                    slot_end_pos[sid] = pos
                    kept_sids[ki] = sid

                # Map each kept index -> its output token index in batch_items!
                ki_to_out_idx: Dict[int, int] = {}
                cur_out = 0
                for ki, (_, seq) in enumerate(kept):
                    if seq in committed_slots:
                        continue
                    # Advance cur_out to the item with want_lg==1 for this ki
                    while cur_out < len(batch_items) and batch_items[cur_out][3] != 1:
                        cur_out += 1
                    ki_to_out_idx[ki] = cur_out
                    cur_out += 1

                for ki, seq, sid in reuse_existing:
                    self.llama.llama_memory_seq_rm(self.mem, sid, base_pos + len(seq) - 1, -1)
                    ki_to_out_idx[ki] = len(batch_items)
                    batch_items.append((seq[-1], base_pos + len(seq) - 1, sid, 1))

                row_lps: Dict[int, np.ndarray] = {}
                for b_off in range(0, len(batch_items), self.n_batch):
                    sub = batch_items[b_off : b_off + self.n_batch]
                    self._run_batch(sub)
                    for j, it in enumerate(sub):
                        if it[3] == 1:
                            row_lps[b_off + j] = _log_softmax_1d(self._logits_at(j))

                cur_p = []
                for bi, ((sc0, seq0), sid0) in enumerate(zip(kept, kept_sids)):
                    lp = row_lps[ki_to_out_idx[bi]]
                    for nxt, syl, isf, bias, fids in edges[pos]:
                        if fids is not None:
                            it = _score_forced_from_seq(sid0, len(seq0), sc0, seq0, fids, bias, lp)
                            buckets[nxt].append(it)
                            if keep_inc:
                                cur_p.append((nxt, it))
                        else:
                            vt = _valid_ids(syl or "", isf)
                            row = lp[vt]
                            k = min(max(beam_size, 8), len(vt))
                            idx = np.argpartition(-row, k - 1)[:k] if k < len(vt) else np.arange(len(vt))
                            for j in idx:
                                it = (sc0 + float(row[j]) + bias, seq0 + (int(vt[j]),))
                                buckets[nxt].append(it)
                                if keep_inc:
                                    cur_p.append((nxt, it))
                if keep_inc:
                    step_pushes[pos] = cur_p

            if keep_inc:
                self._inc_key = inc_key
                self._inc_edges = edges
                self._inc_pushes = step_pushes
                self._inc_kv_valid = True
                self._inc_prefix_to_slot = prefix_to_slot
                self._inc_slot_to_prefix = slot_to_prefix
                self._inc_slot_end_pos = slot_end_pos
                self._inc_next_free = next_free
            elif use_incremental:
                self._inc_key = None
                self._inc_edges = []
                self._inc_pushes = []
                self._inc_kv_valid = False
            else:
                self._inc_kv_valid = False

            final_bkt = buckets[total_len]
            if not final_bkt:
                return ([], (time.perf_counter() - t0) * 1000.0)
            final_bkt.sort(key=lambda x: x[0], reverse=True)

            # Preserve exact user-typed casing & glued alphanumeric spacing (`Airbnb`, `P95`, `F1`, `7B`, `int8`, `v2.3.1`, `20km`, `MP4`)
            case_hints: Dict[str, str] = {}
            glued_alnum_pats: List[Tuple[re.Pattern, str]] = []
            if allow_en_lane:
                parsed_hints = self._parse_input_parts(raw_input.strip(), allow_en_lane=True)
                seen_ga: Set[str] = set()
                for orig_tok, _, _ in parsed_hints:
                    low_t = orig_tok.lower()
                    if low_t in _BRAND_DISPLAY and orig_tok.islower() and _BRAND_DISPLAY[low_t] != low_t:
                        case_hints.setdefault(low_t, _BRAND_DISPLAY[low_t])
                    if any("A" <= ch <= "Z" for ch in orig_tok):
                        for sub_w in re.findall(r"[A-Za-z][A-Za-z0-9]*", orig_tok):
                            if any("A" <= c <= "Z" for c in sub_w) and len(sub_w) >= 2:
                                case_hints.setdefault(sub_w.lower(), sub_w)
                    for m_ga in re.finditer(r"(?<![A-Za-z0-9])([A-Za-z]+\d+[A-Za-z0-9.]*|\d+(?:\.\d+)?[A-Za-z]+)(?![A-Za-z0-9])", orig_tok):
                        tok_ga = m_ga.group(1)
                        if tok_ga in seen_ga or len(tok_ga) > 16:
                            continue
                        seen_ga.add(tok_ga)
                        parts_ga = re.findall(r"[A-Za-z]+|\d+|\.", tok_ga)
                        if len(parts_ga) >= 2:
                            pat_s = r"(?<![A-Za-z0-9])" + r"\s*".join(re.escape(p) for p in parts_ga) + r"(?![A-Za-z0-9])"
                            disp_ga = _BRAND_DISPLAY.get(tok_ga.lower(), tok_ga)
                            glued_alnum_pats.append((re.compile(pat_s, re.I), disp_ga))

            def _restore_case(s_txt: str) -> str:
                res_s = s_txt
                for pat_g, rep_g in glued_alnum_pats:
                    res_s = pat_g.sub(rep_g, res_s)
                if case_hints:
                    res_s = re.sub(
                        r"(?<![A-Za-z$])[A-Za-z][A-Za-z0-9]*(?![A-Za-z])",
                        lambda m: case_hints.get(m.group(0).lower(), m.group(0)),
                        res_s,
                    )
                # Smart Chinese punctuation inside single-clause output (e.g. `请回复:收到` -> `请回复：收到`, `bug(已经修复)` -> `bug（已经修复）`)
                res_s = re.sub(r"([\u4e00-\u9fff]):(?=[\u4e00-\u9fff])", r"\1：", res_s)
                res_s = re.sub(r"\(([\u4e00-\u9fff][^()]*)\)", r"（\1）", res_s)
                return res_s

            out: List[Tuple[str, float]] = []
            seen_t = set()
            for sc, seq in final_bkt:
                txt = _restore_case(self.decode_ids(seq).strip())
                if txt and txt not in seen_t:
                    seen_t.add(txt)
                    out.append((txt, float(sc)))
                    if len(out) >= max(beam_size, 6):
                        break

            # Guaranteed Bilingual Slot #2 (NEVER alters Top-1 argmax!)
            if allow_en_lane and len(out) >= 3:
                t0_txt, t0_sc = out[0]
                t0_asc = bool(_RE_HAS_ASCII.search(t0_txt))
                if bool(_RE_HAS_ASCII.search(out[1][0])) == t0_asc:
                    for idx_o in range(2, len(out)):
                        if bool(_RE_HAS_ASCII.search(out[idx_o][0])) != t0_asc and (t0_sc - out[idx_o][1]) <= 6.0:
                            opp = out.pop(idx_o)
                            out.insert(1, opp)
                            break

            return (out[: max(beam_size, 2)], (time.perf_counter() - t0) * 1000.0)
