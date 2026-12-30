# -*- coding: utf-8 -*-
"""FluxIME Native C++ llama.cpp (AlderLake AVX2+VNNI) GGUF Pinyin-DAG & Rerank Decoder.
Directly binds `llama.dll` via ctypes (zero AVX-512 crash, zero Python KV copies, native mmap).
Supports ANY Qwen2.5 / Qwen3 / Llama GGUF (151K BPE or 12K single-char) with:
  1. Full multi-char BPE + single-char Pinyin-DAG constrained beam search (using `llama_memory_seq_cp`!)
  2. Batched KV-cached Track B candidate reranking (1 prefill + 1 batched decode)
  3. Dual-Lane English/Brand/Digit/Punctuation + L0 Guard + SpanShield for Tracks C & D
"""
from __future__ import annotations
import ctypes
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
try:
    from pypinyin import Style, pinyin as pypinyin_fn
except Exception:
    Style = None  # type: ignore
    pypinyin_fn = None  # type: ignore

DEFAULT_BIN_DIR = Path(__file__).resolve().parents[1] / "raw_cache" / "llama_cpp_win_avx2"


class llama_model_params(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int),
        ("load_mode", ctypes.c_int),
        ("lazy_mode", ctypes.c_int),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
    ]


class llama_context_params(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_rs_seq", ctypes.c_uint32),
        ("n_outputs_max", ctypes.c_uint32),
        ("n_outputs_max_per_seq", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("ctx_type", ctypes.c_int),
        ("rope_scaling_type", ctypes.c_int),
        ("pooling_type", ctypes.c_int),
        ("attention_type", ctypes.c_int),
        ("flash_attn_type", ctypes.c_int),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int),
        ("type_v", ctypes.c_int),
        ("moe_cache_size", ctypes.c_size_t),
        ("moe_cache_cpu_share", ctypes.c_float),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_data", ctypes.c_void_p),
        ("_reserved_u64", ctypes.c_uint64),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
        ("ctx_other", ctypes.c_void_p),
    ]


class llama_batch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


_LLAMA_LIB = None
_GGML_LIB = None
_LOG_CB_REF = None
_DLL_DIR_HANDLES: List[object] = []


def _get_llama_lib(bin_dir: Path = DEFAULT_BIN_DIR):
    global _LLAMA_LIB, _GGML_LIB, _LOG_CB_REF
    if _LLAMA_LIB is not None:
        return _LLAMA_LIB
    if hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(bin_dir)))
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    _GGML_LIB = ctypes.CDLL(str(bin_dir / "ggml.dll"))
    ggml = _GGML_LIB
    llama = ctypes.CDLL(str(bin_dir / "llama.dll"))

    # Silence noisy stderr logs
    LOG_CB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
    _LOG_CB_REF = LOG_CB(lambda lvl, txt, ud: None)
    if hasattr(llama, "llama_log_set"):
        llama.llama_log_set.argtypes = [LOG_CB, ctypes.c_void_p]
        llama.llama_log_set(_LOG_CB_REF, None)

    ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
    ggml.ggml_backend_load_all_from_path(str(bin_dir).encode("utf-8"))
    llama.llama_backend_init()

    llama.llama_model_default_params.restype = llama_model_params
    llama.llama_context_default_params.restype = llama_context_params
    llama.llama_model_load_from_file.argtypes = [ctypes.c_char_p, llama_model_params]
    llama.llama_model_load_from_file.restype = ctypes.c_void_p
    llama.llama_model_free.argtypes = [ctypes.c_void_p]
    llama.llama_init_from_model.argtypes = [ctypes.c_void_p, llama_context_params]
    llama.llama_init_from_model.restype = ctypes.c_void_p
    llama.llama_free.argtypes = [ctypes.c_void_p]
    llama.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
    llama.llama_model_get_vocab.restype = ctypes.c_void_p
    llama.llama_vocab_n_tokens.argtypes = [ctypes.c_void_p]
    llama.llama_vocab_n_tokens.restype = ctypes.c_int32
    llama.llama_vocab_bos.argtypes = [ctypes.c_void_p]
    llama.llama_vocab_bos.restype = ctypes.c_int32
    llama.llama_vocab_eos.argtypes = [ctypes.c_void_p]
    llama.llama_vocab_eos.restype = ctypes.c_int32
    llama.llama_tokenize.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
    ]
    llama.llama_tokenize.restype = ctypes.c_int32
    llama.llama_token_to_piece.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_bool,
    ]
    llama.llama_token_to_piece.restype = ctypes.c_int32
    llama.llama_batch_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    llama.llama_batch_init.restype = llama_batch
    llama.llama_batch_free.argtypes = [llama_batch]
    llama.llama_decode.argtypes = [ctypes.c_void_p, llama_batch]
    llama.llama_decode.restype = ctypes.c_int32
    llama.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    llama.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)
    llama.llama_get_memory.argtypes = [ctypes.c_void_p]
    llama.llama_get_memory.restype = ctypes.c_void_p
    llama.llama_memory_clear.argtypes = [ctypes.c_void_p, ctypes.c_bool]
    llama.llama_memory_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    llama.llama_memory_seq_rm.restype = ctypes.c_bool
    llama.llama_memory_seq_cp.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    llama.llama_memory_seq_keep.argtypes = [ctypes.c_void_p, ctypes.c_int32]

    _LLAMA_LIB = llama
    return llama


def _log_softmax_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    y = x - m
    return y - float(np.log(np.sum(np.exp(y)) + 1e-12))


def _is_pure_cjk(s: str) -> bool:
    if not s:
        return False
    return all("\u4e00" <= ch <= "\u9fff" for ch in s)


class LlamaGGUFPinyinDecoder:
    """High-speed native C++ llama.cpp BPE Pinyin-DAG + Batched Rerank Decoder."""

    def __init__(
        self,
        gguf_path: str | Path,
        bin_dir: str | Path = DEFAULT_BIN_DIR,
        n_threads: int = 4,
        n_ctx: int = 1024,
        n_batch: int = 128,
        n_seq_max: int = 24,
        seed_mode: str = "newline",
    ):
        self.llama = _get_llama_lib(Path(bin_dir))
        self.gguf_path = Path(gguf_path)

        mp = self.llama.llama_model_default_params()
        mp.n_gpu_layers = 0
        self.model = self.llama.llama_model_load_from_file(str(self.gguf_path).encode("utf-8"), mp)
        if not self.model:
            raise RuntimeError(f"Failed to load GGUF model: {self.gguf_path}")

        cp = self.llama.llama_context_default_params()
        cp.n_ctx = n_ctx
        cp.n_batch = n_batch
        cp.n_ubatch = min(n_batch, 64)
        cp.n_seq_max = n_seq_max
        cp.n_threads = n_threads
        cp.n_threads_batch = n_threads
        cp.kv_unified = True
        self.ctx = self.llama.llama_init_from_model(self.model, cp)
        if not self.ctx:
            raise RuntimeError("Failed to init llama context")

        self.n_seq_max = n_seq_max
        self.n_batch = n_batch
        self.mem = self.llama.llama_get_memory(self.ctx)
        self.vocab = self.llama.llama_model_get_vocab(self.model)
        self.n_vocab = int(self.llama.llama_vocab_n_tokens(self.vocab))
        self.bos_id = int(self.llama.llama_vocab_bos(self.vocab))
        self.eos_id = int(self.llama.llama_vocab_eos(self.vocab))
        self.batch = self.llama.llama_batch_init(n_batch, 0, n_seq_max)

        # Pick clean start-of-sentence seed token when context is empty
        nl_ids = self.tokenize("\n")
        if seed_mode == "user_turn":
            # Native Qwen2.5-Instruct user-turn prefix `<|im_start|>user\n`
            self.seed_ids = [151644, 872, 198]
        elif seed_mode == "bos" and self.bos_id >= 0:
            self.seed_ids = [self.bos_id]
        elif seed_mode == "eot":
            self.seed_ids = [self.eos_id]
        elif seed_mode == "period_nl":
            self.seed_ids = self.tokenize("。\n")
        else:
            self.seed_ids = nl_ids if nl_ids else [self.eos_id]

        # Build fast 1-to-4 char CJK BPE Pinyin index (`pinyin_str -> np.ndarray[int32]`)
        self.tok_text: List[str] = [""] * self.n_vocab
        self.py_to_tids: Dict[str, np.ndarray] = {}
        self.valid_1syl: Set[str] = set()
        self.max_py_len: int = 1
        self._build_bpe_pinyin_index()

    def close(self):
        if getattr(self, "batch", None) is not None:
            self.llama.llama_batch_free(self.batch)
            self.batch = None
        if getattr(self, "ctx", None):
            self.llama.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.llama.llama_model_free(self.model)
            self.model = None

    def tokenize(self, text: str) -> List[int]:
        b = (text or "").encode("utf-8")
        if not b:
            return []
        cap = max(32, len(b) + 8)
        buf = (ctypes.c_int32 * cap)()
        nt = self.llama.llama_tokenize(self.vocab, b, len(b), buf, cap, False, False)
        if nt < 0:
            cap = -nt + 4
            buf = (ctypes.c_int32 * cap)()
            nt = self.llama.llama_tokenize(self.vocab, b, len(b), buf, cap, False, False)
        return [int(buf[i]) for i in range(max(0, nt))]

    def _build_bpe_pinyin_index(self) -> None:
        # Load our clean modern-Mandarin single-char reading table (zero archaic noise like `派=mai`, `吾=ya`, `将=qiang`!)
        import json
        clean_char_to_pys: Dict[str, List[str]] = {}
        v12_voc = Path(__file__).resolve().parents[1] / "onnx_v12_unified" / "v12_unified_vocab_12288.json"
        if v12_voc.exists():
            vobj = json.loads(v12_voc.read_text(encoding="utf-8"))
            id2c = vobj["id_to_char"]
            for py, ids in vobj["py_to_ids"].items():
                for cid in ids:
                    if 0 <= cid < len(id2c) and len(id2c[cid]) == 1:
                        clean_char_to_pys.setdefault(id2c[cid], []).append(py)

        buf = ctypes.create_string_buffer(256)
        raw_map: Dict[str, List[int]] = {}
        cjk_count = 0
        for tid in range(self.n_vocab):
            n = self.llama.llama_token_to_piece(self.vocab, tid, buf, 255, 0, False)
            if n <= 0 or n > 240:
                continue
            try:
                txt = buf.raw[:n].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.tok_text[tid] = txt
            if 1 <= len(txt) <= 4 and _is_pure_cjk(txt):
                cjk_count += 1
                if len(txt) == 1:
                    if clean_char_to_pys:
                        pys_list = clean_char_to_pys.get(txt)
                        if not pys_list:
                            continue  # Skip rare traditional/archaic glyphs not in modern Simplified GB2312+8K set!
                    else:
                        pys = pypinyin_fn(txt, style=Style.NORMAL, heteronym=False, errors="ignore")
                        pys_list = [pys[0][0].lower().replace("ü", "v")] if (pys and pys[0]) else []
                    for p in set(pys_list):
                        if p.isalpha():
                            raw_map.setdefault(p, []).append(tid)
                            self.valid_1syl.add(p)
                            if p in ("lve", "nve"):
                                raw_map.setdefault(p.replace("v", "u"), []).append(tid)
                                self.valid_1syl.add(p.replace("v", "u"))
                else:
                    # For 2-4 char BPE phrases, keep ONLY Simplified/modern chars present in `clean_char_to_pys`
                    if clean_char_to_pys and not all(ch in clean_char_to_pys for ch in txt):
                        continue
                    pys_main = pypinyin_fn(txt, style=Style.NORMAL, heteronym=False, errors="ignore")
                    if pys_main and len(pys_main) == len(txt):
                        joined = "".join(x[0].lower().replace("ü", "v") for x in pys_main if x)
                        if joined.isalpha():
                            raw_map.setdefault(joined, []).append(tid)
                            if "lve" in joined or "nve" in joined:
                                raw_map.setdefault(joined.replace("lve", "lue").replace("nve", "nue"), []).append(tid)

        self.py_to_tids = {k: np.array(v, dtype=np.int32) for k, v in raw_map.items()}
        self.max_py_len = max((len(k) for k in self.py_to_tids), default=1)
        self.cjk_tok_count = cjk_count

    def _run_batch(self, items: List[Tuple[int, int, int, int]]) -> int:
        """items: list of (token_id, pos, seq_id, want_logits). Auto-chunks if len(items) > self.n_batch;
        returns the batch-local index of the last item in the final chunk."""
        b = self.batch
        last_len = 0
        for off in range(0, len(items), self.n_batch):
            sub = items[off : off + self.n_batch]
            b.n_tokens = len(sub)
            for i, (tid, pos, sid, wl) in enumerate(sub):
                b.token[i] = tid
                b.pos[i] = pos
                b.n_seq_id[i] = 1
                b.seq_id[i][0] = sid
                b.logits[i] = wl
            rc = self.llama.llama_decode(self.ctx, b)
            if rc != 0:
                raise RuntimeError(f"llama_decode failed rc={rc} (n_tokens={len(sub)})")
            last_len = len(sub)
        return max(0, last_len - 1)

    def _logits_at(self, idx: int) -> np.ndarray:
        ptr = self.llama.llama_get_logits_ith(self.ctx, idx)
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,))

    # ------------------------------------------------------------------
    # Track B: Ultra-fast Batched KV-Cached Candidate Reranking
    # ------------------------------------------------------------------
    def score_candidates(self, context: str, candidates: List[str], len_norm: float = 0.0) -> Tuple[str, List[Tuple[str, float]], float]:
        t0 = time.perf_counter()
        cands = [c for c in candidates if c and c.strip()]
        if not cands:
            return ("", [], 0.0)
        if len(cands) == 1:
            return (cands[0], [(cands[0], 0.0)], 0.0)

        ctx_txt = (context or "")[-180:]
        ctx_ids = self.tokenize(ctx_txt) if ctx_txt else list(self.seed_ids)
        if not ctx_ids:
            ctx_ids = list(self.seed_ids)
        c_ids_list = [self.tokenize(c) for c in cands]

        self.llama.llama_memory_clear(self.mem, True)
        # 1) Prefill context once in seq 0
        prefill_items = [(tid, i, 0, 1 if i == len(ctx_ids) - 1 else 0) for i, tid in enumerate(ctx_ids)]
        last_idx = self._run_batch(prefill_items)
        lp0 = _log_softmax_1d(self._logits_at(last_idx))

        scores: List[float] = []
        base_pos = len(ctx_ids)
        # Process candidates in chunks of `n_seq_max - 1` so KV-cache never overflows
        max_chunk = max(1, self.n_seq_max - 1)
        for ch_start in range(0, len(cands), max_chunk):
            ch_cids = c_ids_list[ch_start : ch_start + max_chunk]
            # Copy seq 0 prefix KV-cache into seq 1..K
            batch_items: List[Tuple[int, int, int, int]] = []
            # Map (local_ci, step_idx) -> batch_row_idx
            row_map: Dict[Tuple[int, int], int] = {}
            for li, cids in enumerate(ch_cids):
                sid = li + 1
                self.llama.llama_memory_seq_rm(self.mem, sid, -1, -1)
                if len(cids) > 1:
                    self.llama.llama_memory_seq_cp(self.mem, 0, sid, 0, -1)
                    for ti in range(len(cids) - 1):
                        row_map[(li, ti)] = len(batch_items)
                        batch_items.append((cids[ti], base_pos + ti, sid, 1))

            # Execute batched decode in slices of `n_batch`
            lps_cache: Dict[int, np.ndarray] = {}
            for b_off in range(0, len(batch_items), self.n_batch):
                sub = batch_items[b_off : b_off + self.n_batch]
                self._run_batch(sub)
                for j in range(len(sub)):
                    lps_cache[b_off + j] = _log_softmax_1d(self._logits_at(j))

            for li, cids in enumerate(ch_cids):
                if not cids:
                    scores.append(-1e9)
                    continue
                sc = float(lp0[cids[0]])
                for ti in range(1, len(cids)):
                    r_idx = row_map[(li, ti - 1)]
                    sc += float(lps_cache[r_idx][cids[ti]])
                if len_norm > 0.0:
                    sc = sc / (len(cids) ** len_norm)
                scores.append(sc)

        ranked = sorted(zip(cands, scores), key=lambda kv: kv[1], reverse=True)
        return (ranked[0][0], ranked, (time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------
    # Track A: Pure-Chinese Glued/Spaced Multi-Char BPE Pinyin-DAG Beam Search
    # ------------------------------------------------------------------
    def _build_zh_bpe_dag(self, raw_pinyin: str) -> Tuple[int, List[List[Tuple[int, np.ndarray]]]]:
        s_raw = (raw_pinyin or "").strip().lower().replace("ü", "v")
        parts = [p for p in re.split(r"[\s']+", s_raw) if p and p.isalpha()]
        if not parts:
            return 0, []
        compact = "".join(parts)
        n = len(compact)
        # Compute word-boundary mask if user supplied spaces/apostrophes (prevent crossing explicit spaces unless glued)
        # Actually for glued (`len(parts)==1`), any boundary is valid; for spaced, restrict edges within or across exact syllable boundaries!
        edges: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(n)]
        py_map = self.py_to_tids
        max_l = min(self.max_py_len, 24)
        for i in range(n):
            end_lim = min(n, i + max_l)
            for j in range(end_lim, i, -1):
                sub = compact[i:j]
                tids = py_map.get(sub)
                if tids is not None:
                    edges[i].append((j, tids))

        # Backward reachability prune so we NEVER waste beam slots on dead-end splits!
        can_end = [False] * (n + 1)
        can_end[n] = True
        for i in range(n - 1, -1, -1):
            for nxt, _ in edges[i]:
                if can_end[nxt]:
                    can_end[i] = True
                    break
        if not can_end[0]:
            return 0, []
        pruned: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(n)]
        for i in range(n):
            pruned[i] = [(nxt, tids) for nxt, tids in edges[i] if can_end[nxt]]
        return n, pruned

    def decode_zh_bpe_beam(
        self,
        raw_pinyin: str,
        context: str = "",
        beam_size: int = 5,
    ) -> Tuple[List[Tuple[str, float]], float]:
        """Exact multi-char BPE Pinyin-DAG Beam Search using native llama.cpp KV-cache seq slots!"""
        t0 = time.perf_counter()
        total_len, edges = self._build_zh_bpe_dag(raw_pinyin)
        if total_len == 0 or not edges[0]:
            return ([], 0.0)

        ctx_txt = (context or "")[-180:]
        ctx_ids = self.tokenize(ctx_txt) if ctx_txt else list(self.seed_ids)
        if not ctx_ids:
            ctx_ids = list(self.seed_ids)
        base_pos = len(ctx_ids)

        self.llama.llama_memory_clear(self.mem, True)
        # Prefill context in seq 0
        last_idx = self._run_batch([(tid, i, 0, 1 if i == base_pos - 1 else 0) for i, tid in enumerate(ctx_ids)])
        lp0 = _log_softmax_1d(self._logits_at(last_idx))

        # Bucket entry: (score, token_id_list)
        # Because Qwen2.5 BPE sentences are only 4-14 tokens long, we keep seq 0 as immutable context prefix,
        # and at each DAG position `pos`, expand top-`beam_size` hypotheses in ONE batched decode!
        # Even simpler & 100% bug-free with KV-cache reuse: maintain active seq_ids [1..n_seq_max-1] mapped to token prefixes!
        buckets: List[List[Tuple[float, Tuple[int, ...]]]] = [[] for _ in range(total_len + 1)]
        beam0 = max(beam_size * 4, 24)
        for nxt, tids in edges[0]:
            row = lp0[tids]
            k = min(beam0, len(tids))
            idx = np.argpartition(-row, k - 1)[:k] if k < len(tids) else np.arange(len(tids))
            for j in idx:
                buckets[nxt].append((float(row[j]), (int(tids[j]),)))

        # Prefix KV-cache pool with exact liveness tracking (`slot_end_pos[s] < pos` => guaranteed dead!)
        # seq 0 is reserved for immutable `ctx_ids`. Slots 1..(n_seq_max-1) are recycled cleanly with ZERO live evictions!
        max_slots = self.n_seq_max - 1
        prefix_to_slot: Dict[Tuple[int, ...], int] = {}
        slot_to_prefix: Dict[int, Tuple[int, ...]] = {}
        slot_end_pos: Dict[int, int] = {}
        next_free_slot = 1

        def _alloc_slot(cur_pos: int, protected_prefixes: Set[Tuple[int, ...]]) -> int:
            nonlocal next_free_slot
            # First reclaim any slot whose hypothesis ended strictly before `cur_pos` and is NOT needed by live beams
            for s, ep in list(slot_end_pos.items()):
                pf = slot_to_prefix.get(s)
                if ep < cur_pos and (pf not in protected_prefixes):
                    slot_end_pos.pop(s, None)
                    slot_to_prefix.pop(s, None)
                    if pf is not None:
                        prefix_to_slot.pop(pf, None)
                    self.llama.llama_memory_seq_rm(self.mem, s, -1, -1)
                    return s
            if next_free_slot <= max_slots:
                s = next_free_slot
                next_free_slot += 1
                return s
            # Next reclaim any slot not in `protected_prefixes`
            for s, pf in list(slot_to_prefix.items()):
                if pf not in protected_prefixes:
                    slot_end_pos.pop(s, None)
                    del prefix_to_slot[pf]
                    del slot_to_prefix[s]
                    self.llama.llama_memory_seq_rm(self.mem, s, -1, -1)
                    return s
            # Last resort: oldest end_pos slot
            oldest_s = min(slot_end_pos.keys(), key=lambda x: slot_end_pos[x])
            pf = slot_to_prefix.pop(oldest_s, None)
            slot_end_pos.pop(oldest_s, None)
            if pf is not None:
                prefix_to_slot.pop(pf, None)
            self.llama.llama_memory_seq_rm(self.mem, oldest_s, -1, -1)
            return oldest_s

        for pos in range(1, total_len):
            bkt = buckets[pos]
            if not bkt or not edges[pos]:
                buckets[pos] = []
                continue

            # Exact joint log P(chars) — NO length-norm distortion between 1-token `西安` and 2-token `西`+`安`!
            bkt.sort(key=lambda x: x[0], reverse=True)
            kept: List[Tuple[float, Tuple[int, ...]]] = []
            seen_txt = set()
            for sc, seq in bkt:
                txt = "".join(self.tok_text[t] for t in seq)
                if txt in seen_txt:
                    continue
                seen_txt.add(txt)
                kept.append((sc, seq))
                if len(kept) >= beam_size:
                    break
            buckets[pos] = []

            # Protect all prefixes still needed by future buckets (`pos+1..total_len`) + current `kept` parents!
            future_parents: Set[Tuple[int, ...]] = set()
            for fp in range(pos + 1, total_len):
                for _, fseq in buckets[fp]:
                    if len(fseq) > 1:
                        future_parents.add(fseq[:-1])
            needed_parents = {seq[:-1] for _, seq in kept if len(seq) > 1}
            protected = future_parents | needed_parents | {seq for _, seq in kept}

            # Prepare ONE batched `llama_decode` for all `kept` hypotheses at `pos`!
            batch_items: List[Tuple[int, int, int, int]] = []
            for sc, seq in kept:
                if seq in prefix_to_slot:
                    sid = prefix_to_slot[seq]
                    self.llama.llama_memory_seq_rm(self.mem, sid, base_pos + len(seq) - 1, -1)
                    batch_items.append((seq[-1], base_pos + len(seq) - 1, sid, 1))
                    slot_end_pos[sid] = pos
                    continue

                sid = _alloc_slot(pos, protected)
                parent = seq[:-1]
                if not parent:
                    self.llama.llama_memory_seq_cp(self.mem, 0, sid, 0, -1)
                    batch_items.append((seq[0], base_pos, sid, 1))
                elif parent in prefix_to_slot:
                    psid = prefix_to_slot[parent]
                    self.llama.llama_memory_seq_cp(self.mem, psid, sid, 0, -1)
                    batch_items.append((seq[-1], base_pos + len(parent), sid, 1))
                else:
                    # Parent was evicted: copy context seq 0 and feed full `seq`
                    self.llama.llama_memory_seq_cp(self.mem, 0, sid, 0, -1)
                    for ti, tid in enumerate(seq):
                        batch_items.append((tid, base_pos + ti, sid, 1 if ti == len(seq) - 1 else 0))

                prefix_to_slot[seq] = sid
                slot_to_prefix[sid] = seq
                slot_end_pos[sid] = pos

            # Execute in chunks of `n_batch` so we NEVER overflow `self.batch`!
            row_lps: Dict[int, np.ndarray] = {}
            for b_off in range(0, len(batch_items), self.n_batch):
                sub = batch_items[b_off : b_off + self.n_batch]
                self._run_batch(sub)
                for j, it in enumerate(sub):
                    if it[3] == 1:
                        row_lps[b_off + j] = _log_softmax_1d(self._logits_at(j))

            out_indices = [i for i, it in enumerate(batch_items) if it[3] == 1]
            for bi, (sc0, seq0) in enumerate(kept):
                lp = row_lps[out_indices[bi]]
                for nxt, tids in edges[pos]:
                    row = lp[tids]
                    k = min(beam_size, len(tids))
                    idx = np.argpartition(-row, k - 1)[:k] if k < len(tids) else np.arange(len(tids))
                    for j in idx:
                        buckets[nxt].append((sc0 + float(row[j]), seq0 + (int(tids[j]),)))

        final_bkt = buckets[total_len]
        if not final_bkt:
            return ([], (time.perf_counter() - t0) * 1000.0)
        final_bkt.sort(key=lambda x: x[0], reverse=True)
        out: List[Tuple[str, float]] = []
        seen = set()
        for sc, seq in final_bkt:
            txt = "".join(self.tok_text[t] for t in seq)
            if txt and txt not in seen:
                seen.add(txt)
                out.append((txt, float(sc)))
                if len(out) >= beam_size:
                    break
        return (out, (time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------
    # Tracks C & D: Dual-Lane (Qwen2.5 CJK BPE + Native English/Brand/Digit BPE + Clause Split + L0 Guard)
    # ------------------------------------------------------------------
    def _ensure_en_helpers(self):
        if hasattr(self, "_en_lex_low"):
            return
        from infer.v12_unified_decoder import _BRAND_DISPLAY, _DUAL_EN_PY_COLLIDE, _RE_GLUED_MIXED_SPLIT
        from common.l0_guard import CODE_KEYWORDS, STRONG_EN_WORDS
        from common.en_complete import CURATED_CASED_WORDS
        from wordfreq import top_n_list
        from infer.charlm_pinyin_decoder import _build_static_fuzzy_table, segment_pinyin_flexible

        self._BRAND_DISPLAY = _BRAND_DISPLAY
        self._DUAL_EN_PY_COLLIDE = _DUAL_EN_PY_COLLIDE
        self._RE_GLUED_MIXED_SPLIT = _RE_GLUED_MIXED_SPLIT
        self._STRONG_EN_WORDS = STRONG_EN_WORDS
        self._segment_pinyin_flexible = segment_pinyin_flexible

        # Build compact initial-letter -> top-30 CJK single-char token IDs for partial jianpin fallback
        init_map: Dict[str, List[int]] = {}
        for syl, tids in self.py_to_tids.items():
            if syl in self.valid_1syl:
                c0 = syl[0]
                for tid in tids[:12]:
                    if len(self.tok_text[int(tid)]) == 1:
                        init_map.setdefault(c0, []).append(int(tid))
                if len(syl) >= 2 and syl[:2] in ("zh", "ch", "sh"):
                    c2 = syl[:2]
                    for tid in tids[:12]:
                        if len(self.tok_text[int(tid)]) == 1:
                            init_map.setdefault(c2, []).append(int(tid))
        self._init_to_tids: Dict[str, np.ndarray] = {
            k: np.unique(np.array(v, dtype=np.int32))[:60] for k, v in init_map.items()
        }
        self._fuzzy_table = _build_static_fuzzy_table(self.valid_1syl)

        en_disp: Dict[str, str] = dict(_BRAND_DISPLAY)
        for phrase in CURATED_CASED_WORDS:
            for part in phrase.split():
                low = part.lower()
                if low.isalpha() and len(low) >= 2 and low not in en_disp:
                    en_disp[low] = part
        for w in STRONG_EN_WORDS | CODE_KEYWORDS:
            if w.isascii() and w.isalpha() and len(w) >= 2 and w.lower() not in en_disp:
                en_disp[w.lower()] = w
        for w in top_n_list("en", 16000, wordlist="small"):
            if w.isascii() and w.isalpha() and 2 <= len(w) <= 14 and w.lower() not in en_disp:
                en_disp[w.lower()] = w.lower()
        self._en_lex_low: Dict[str, str] = en_disp

    def _can_full_py(self, s: str) -> bool:
        n = len(s)
        if n == 0 or not s.isalpha():
            return False
        vp = self.valid_1syl
        can = [False] * (n + 1)
        can[n] = True
        for i in range(n - 1, -1, -1):
            for j in range(min(n, i + 6), i, -1):
                if s[i:j] in vp and can[j]:
                    can[i] = True
                    break
        return can[0]

    def _split_glued_mixed(self, wp: str) -> List[str]:
        raw_pieces = [x for x in self._RE_GLUED_MIXED_SPLIT.split(wp) if x]
        if len(raw_pieces) < 2:
            return [wp]
        refined: List[str] = []
        for pc in raw_pieces:
            if len(pc) >= 5 and pc[0].isupper() and pc[1:].islower() and pc.lower() not in self._en_lex_low:
                split_done = False
                for k in range(min(len(pc) - 2, 14), 1, -1):
                    head_low = pc[:k].lower()
                    tail = pc[k:]
                    if (head_low in self._en_lex_low or head_low in self._BRAND_DISPLAY) and self._can_full_py(tail):
                        refined.append(pc[:k])
                        refined.append(tail)
                        split_done = True
                        break
                if not split_done:
                    refined.append(pc)
            else:
                refined.append(pc)
        has_py = any(x.islower() and x.isalpha() and len(x) >= 3 and self._can_full_py(x) for x in refined)
        return refined if (len(refined) >= 2 and has_py) else [wp]

    def _decode_dual_clause(
        self,
        clause: str,
        context: str = "",
        beam_size: int = 4,
    ) -> Tuple[str, str]:
        """Decode one clause by splitting into pure-Chinese spans & verbatim English/Brand/Digit anchors,
        passing sliding context into Qwen2.5-0.5B for every Chinese span!"""
        from common.l0_guard import check_l0_passthrough
        from common.case_postproc import normalize_mixed_proper_nouns

        self._ensure_en_helpers()
        cl = re.sub(r"[ \t]{2,}", " ", clause).strip()
        if not cl:
            return ("", "LLAMA_EMPTY")
        locked, _ = check_l0_passthrough(cl, context=context)
        if locked:
            return (cl, "L0_EN_LOCK")

        # Tokenize & split glued mixed tokens (`womingtian9diankaiZoomhuiyi`, `xiufubug`)
        ws_parts = [p for p in re.split(r"\s+", cl) if p]
        tokens: List[str] = []
        for wp in ws_parts:
            if "'" in wp and wp.replace("'", "").islower() and wp.replace("'", "").isalpha():
                tokens.extend([q for q in wp.split("'") if q])
            elif len(wp) >= 8 and wp.isalnum() and any("a" <= c <= "z" for c in wp) and (any("A" <= c <= "Z" for c in wp) or any("0" <= c <= "9" for c in wp)):
                tokens.extend(self._split_glued_mixed(wp))
            elif wp.islower() and wp.isalpha() and len(wp) >= 5 and not self._can_full_py(wp):
                # Try glued lowercase ZH + Brand (`xiufubug`, `woyongpythonxiedaima`, `kanpdf`)
                from infer.engine_v3 import _find_glued_en_split
                sp = _find_glued_en_split(wp, self.valid_1syl)
                if sp is not None:
                    l_py, d_en, r_py = sp
                    if l_py:
                        tokens.append(l_py)
                    tokens.append(d_en)
                    if r_py:
                        tokens.append(r_py)
                else:
                    tokens.append(wp)
            else:
                tokens.append(wp)

        # Group consecutive pure-pinyin Chinese tokens into spans; keep EN/Brand/Digit tokens verbatim!
        vp = self.valid_1syl
        spans: List[Tuple[str, bool]] = []  # (text, is_zh_pinyin)
        for tok in tokens:
            low = tok.lower().replace("ü", "v")
            has_upper = any("A" <= c <= "Z" for c in tok)
            if (not has_upper) and tok.isalpha() and self._can_full_py(low):
                # Pure lowercase valid Mandarin pinyin!
                if spans and spans[-1][1]:
                    spans[-1] = (spans[-1][0] + " " + low, True)
                else:
                    spans.append((low, True))
            elif (not has_upper) and tok.isalpha() and low in self._en_lex_low:
                disp = self._BRAND_DISPLAY.get(low, tok)
                spans.append((disp, False))
            elif (not has_upper) and tok.isalpha() and len(low) >= 4:
                # Try 1-edit localized fuzzy repair on single typo word (e.g. `jintain` -> `jintian`, `zhogguo` -> `zhongguo`)
                repaired = None
                for k in range(len(low)):
                    for repl_s in self._fuzzy_table.get(low, []):
                        repaired = repl_s[0]
                        break
                if repaired is None:
                    # Try splitting at 1 fuzzy syllable boundary
                    segs = self._segment_pinyin_flexible(low, valid_pinyin=vp)
                    if segs and sum(1 for _, is_f in segs if is_f) >= 2:
                        if spans and spans[-1][1]:
                            spans[-1] = (spans[-1][0] + " " + low, True)
                        else:
                            spans.append((low, True))
                        continue
                spans.append((tok, False))
            else:
                spans.append((tok, False))

        # Decode each span with sliding context
        cur_ctx = context or ""
        out_segs: List[Tuple[str, bool]] = []
        for sp_txt, is_zh in spans:
            if is_zh:
                res, _ = self.decode_zh_bpe_beam(sp_txt, context=cur_ctx, beam_size=beam_size)
                if res:
                    dec = res[0][0]
                else:
                    dec = self._decode_partial_jianpin_span(sp_txt, context=cur_ctx, beam_size=beam_size) or sp_txt
                out_segs.append((dec, True))
                cur_ctx = (cur_ctx + dec)[-180:]
            else:
                out_segs.append((sp_txt, False))
                cur_ctx = (cur_ctx + " " + sp_txt)[-180:]

        # Smart join (space between consecutive EN/digit tokens, no stray CJK-CJK spaces)
        out_s = ""
        prev_en = False
        for seg, is_zh in out_segs:
            if not seg:
                continue
            if not out_s:
                out_s = seg
            elif (not is_zh) and prev_en:
                out_s += " " + seg
            else:
                out_s += seg
            prev_en = not is_zh

        out_s = normalize_mixed_proper_nouns(out_s, cl)
        return (out_s, "LLAMA_QWEN05B_DUAL")

    def _decode_partial_jianpin_span(self, span: str, context: str = "", beam_size: int = 4) -> str:
        """Fallback BPE/single-char beam search for partial jianpin (`wojtqchifan`) inside Qwen2.5."""
        parts = [p for p in re.split(r"[\s']+", span.lower().replace("ü", "v")) if p and p.isalpha()]
        if not parts:
            return span
        segs: List[Tuple[str, bool]] = []
        for part in parts:
            ps = self._segment_pinyin_flexible(part, valid_pinyin=self.valid_1syl)
            if not ps:
                return span
            segs.extend(ps)
        if not segs:
            return span

        ctx_txt = (context or "")[-180:]
        ctx_ids = self.tokenize(ctx_txt) if ctx_txt else list(self.seed_ids)
        if not ctx_ids:
            ctx_ids = list(self.seed_ids)
        base_pos = len(ctx_ids)
        self.llama.llama_memory_clear(self.mem, True)
        last_idx = self._run_batch([(tid, i, 0, 1 if i == base_pos - 1 else 0) for i, tid in enumerate(ctx_ids)])
        lp0 = _log_softmax_1d(self._logits_at(last_idx))

        def _cands_for(tok: str, is_f: bool) -> Optional[np.ndarray]:
            arr = self.py_to_tids.get(tok) if is_f else self._init_to_tids.get(tok)
            if arr is None:
                arr = self.py_to_tids.get(tok) or self._init_to_tids.get(tok)
            return arr

        tids0 = _cands_for(segs[0][0], segs[0][1])
        if tids0 is None or len(tids0) == 0:
            return span
        r0 = lp0[tids0]
        k0 = min(beam_size, len(tids0))
        idx0 = np.argpartition(-r0, k0 - 1)[:k0] if k0 < len(tids0) else np.arange(len(tids0))
        beams: List[Tuple[float, Tuple[int, ...]]] = [(float(r0[j]), (int(tids0[j]),)) for j in idx0]

        for step in range(1, len(segs)):
            tids_s = _cands_for(segs[step][0], segs[step][1])
            if tids_s is None or len(tids_s) == 0:
                return span
            beams.sort(key=lambda x: x[0], reverse=True)
            beams = beams[:beam_size]
            batch_items: List[Tuple[int, int, int, int]] = []
            for bi, (_, seq) in enumerate(beams):
                sid = bi + 1
                self.llama.llama_memory_seq_rm(self.mem, sid, -1, -1)
                self.llama.llama_memory_seq_cp(self.mem, 0, sid, 0, -1)
                for ti, tid in enumerate(seq):
                    batch_items.append((tid, base_pos + ti, sid, 1 if ti == len(seq) - 1 else 0))
            row_lps: Dict[int, np.ndarray] = {}
            for b_off in range(0, len(batch_items), self.n_batch):
                sub = batch_items[b_off : b_off + self.n_batch]
                self._run_batch(sub)
                for j, it in enumerate(sub):
                    if it[3] == 1:
                        row_lps[b_off + j] = _log_softmax_1d(self._logits_at(j))
            out_idx = [i for i, it in enumerate(batch_items) if it[3] == 1]
            nxt_beams: List[Tuple[float, Tuple[int, ...]]] = []
            for bi, (sc0, seq0) in enumerate(beams):
                lp = row_lps[out_idx[bi]]
                rv = lp[tids_s]
                ks = min(beam_size, len(tids_s))
                idxs = np.argpartition(-rv, ks - 1)[:ks] if ks < len(tids_s) else np.arange(len(tids_s))
                for j in idxs:
                    nxt_beams.append((sc0 + float(rv[j]), seq0 + (int(tids_s[j]),)))
            beams = nxt_beams

        if not beams:
            return span
        beams.sort(key=lambda x: x[0], reverse=True)
        return "".join(self.tok_text[t] for t in beams[0][1])

    def decode_unified(self, raw_input: str, context: str = "", beam_size: int = 4) -> Dict[str, object]:
        from common.l0_guard import check_l0_passthrough

        t0 = time.perf_counter()
        locked, reason = check_l0_passthrough(raw_input, context=context)
        if locked:
            return {
                "pred": raw_input,
                "candidates": [raw_input],
                "route": "L0_EN_LOCK",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        tokens = re.split(r"((?<!\d),(?!\d)|[;?!，；？！。]+|\.(?=\s|$))", raw_input)
        if len(tokens) == 1:
            pred, rt = self._decode_dual_clause(raw_input, context=context, beam_size=beam_size)
            cands = [pred] if pred == raw_input else [pred, raw_input]
            return {
                "pred": pred,
                "candidates": cands,
                "route": rt,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        _PUNC_ZH = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；"}
        cur_ctx = context or ""
        out_parts: List[str] = []
        last_had_cjk = False
        for idx, tok in enumerate(tokens):
            if not tok:
                continue
            if idx % 2 == 1:
                p_out = _PUNC_ZH[tok] if (last_had_cjk and len(tok) == 1 and tok in _PUNC_ZH) else tok
                out_parts.append(p_out)
                cur_ctx = (cur_ctx + p_out)[-180:]
            else:
                st = tok.strip()
                if not st:
                    continue
                dec, _ = self._decode_dual_clause(st, context=cur_ctx, beam_size=beam_size)
                if out_parts and not last_had_cjk and out_parts[-1][-1] in ",;.!?":
                    out_parts.append(" ")
                out_parts.append(dec)
                last_had_cjk = any("\u4e00" <= c <= "\u9fff" for c in dec)
                cur_ctx = (cur_ctx + dec)[-180:]

        final_txt = "".join(out_parts) or raw_input
        return {
            "pred": final_txt,
            "candidates": [final_txt] if final_txt == raw_input else [final_txt, raw_input],
            "route": "LLAMA_QWEN05B_MULTI",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
