# -*- coding: utf-8 -*-
"""Pure CPU ONNX Runtime Inference Engine for v3_neural (0 MB VRAM, < 150 MB RAM, < 100 ms P50).
Pipeline:
  0. L0 Guard (< 1ms): pure English / code / CLI / path / URL / noise -> immediate verbatim passthrough.
  1. LRU Cache (< 0.1ms)
  2. Model A Encoder (once per sentence, precomputes cross_k / cross_v)
  3. Model A Incremental Decoder (KV-cache batched Beam Search, default beam_size=5)
  4. Anti-Hallucination & Verbatim Fallback Guard (always appends raw_input as safe fallback candidate)
"""
from __future__ import annotations
import json
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort

from common.cased_wp import CasedWordPieceTokenizer
from common.jianpin_index import JianpinIdiomPoetryIndex
from common.l0_guard import check_l0_passthrough
from common.norm_eval import is_hallucination
from common.tokenizers import BOS_ID, EOS_ID, DecoderTokenizer, EncoderTokenizer
from common.v9_tokenizer import V9SpanAwareEncoderTokenizer
try:
    from infer.charlm_pinyin_decoder import V11CharLMPinyinDecoder, segment_pinyin_flexible
except Exception:
    V11CharLMPinyinDecoder = None  # type: ignore
    segment_pinyin_flexible = None  # type: ignore

# Safe zero-false-positive Chinese typing habit normalizer (runs ONLY after L0 guard allows conversion):
# 1. j/q/x/y + v -> u (e.g. qvan -> quan, xve -> xue, jve -> jue, yvn -> yun): never occurs in English words.
# 2. Collapse repeated whitespace (e.g. double-space word delimiters) and stray space before `,?!;:`.
_RE_JQXY_V = re.compile(r"(?<![A-Za-z0-9_@/\.:-])([jqxy])v(e|an|n)(?![A-Za-z0-9_@/\.:-])")
_RE_JQXY_V_GLUED = re.compile(r"([jqxy])v(e|an|n)")
_RE_MULTI_SP = re.compile(r"[ \t]{2,}")
_RE_STRAY_PUNCT_SP = re.compile(r"(?<=[A-Za-z0-9\u4e00-\u9fff])\s+([,?!;:])")


def normalize_neural_input(raw_input: str) -> str:
    """Lossless pre-encoder normalization for common Chinese pinyin typing habits (zero impact on L0 pure EN/CLI)."""
    s = _RE_MULTI_SP.sub(" ", raw_input).strip()
    s = _RE_STRAY_PUNCT_SP.sub(r"\1", s)
    # Only normalize lowercase j/q/x/y+v inside tokens that don't look like URLs/emails/paths/identifiers
    if "v" in s:
        parts = s.split(" ")
        fixed = []
        for tok in parts:
            if tok and not any(ch in tok for ch in ("@", "/", "\\", "_", ":", ".")):
                if tok.islower():
                    tok = _RE_JQXY_V_GLUED.sub(r"\1u\2", tok)
                else:
                    tok = _RE_JQXY_V.sub(r"\1u\2", tok)
            fixed.append(tok)
        s = " ".join(fixed)
    return s or raw_input


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    y = x - m
    return y - np.log(np.sum(np.exp(y), axis=-1, keepdims=True) + 1e-12)


def _classify_charlm_route(text: str, charlm) -> str:
    """Classify pure lowercase pinyin for Dual-Track v11 CharLM routing:
      - 'FULL': 100% valid full-syllable Mandarin pinyin (len >= 4, zero typos/English)
      - 'PARTIAL_JP': mixed full-syllable + initial-letter partial jianpin (e.g. `nihaowsm`, `wojtqchifan`)
      - '': route to v9.0-4L Seq2Seq (1-syl short words, mixed ZH+EN, CLI, code, physical typos)
    """
    s = (text or "").strip()
    if len(s) < 4 or len(s) > 120:
        return ""
    if not s.isascii() or not s.islower():
        return ""
    if not all(("a" <= ch <= "z") or ch in (" ", "'") for ch in s):
        return ""
    parts = [p for p in re.split(r"[\s']+", s) if p]
    if not parts:
        return ""
    vp = charlm.valid_pinyin
    all_full = True
    for part in parts:
        n = len(part)
        can = [False] * (n + 1)
        can[n] = True
        for i in range(n - 1, -1, -1):
            for j in range(min(n, i + 6), i, -1):
                if part[i:j] in vp and can[j]:
                    can[i] = True
                    break
        if not can[0]:
            all_full = False
            break
    if all_full:
        # 1-syllable inputs (`zu`, `zhi`, `ni`) are better served by Rime 105-char single-char recall + v9
        if len(parts) == 1 and parts[0] in vp and len(parts[0]) <= 5:
            return ""
        return "FULL"
    # Mixed partial jianpin check (`nihaowsm`, `wojtqchifan`): >= 5 chars, >= 1 full multi-char syllable + >= 2 initials, no typos
    if len(s) >= 5 and segment_pinyin_flexible is not None:
        segs = segment_pinyin_flexible(s, valid_pinyin=vp)
        if segs and len(segs) >= 3:
            n_full = sum(1 for tok, is_f in segs if is_f and len(tok) >= 2)
            n_init = sum(1 for _, is_f in segs if not is_f)
            if n_full >= 1 and n_init >= 1 and (n_full + n_init) == len(segs):
                return "PARTIAL_JP"
    return ""


class EngineV3:
    def __init__(
        self,
        onnx_dir: str | Path,
        num_threads: int = 4,
        beam_size: int = 5,
        cache_size: int = 2048,
        rime_engine=None,
        rime_pure_zh_bonus: float = 3.5,
        rime_ctx_zh_bonus: float = 2.0,
        jianpin_index=None,
        enable_jianpin: bool = True,
        charlm_decoder=None,
        enable_charlm: bool = True,
    ):
        self.onnx_dir = Path(onnx_dir)
        self.is_v9 = (self.onnx_dir / "v9_model_config.json").exists()
        if self.is_v9:
            self.cfg = json.loads((self.onnx_dir / "v9_model_config.json").read_text(encoding="utf-8"))
            self.enc_tok = V9SpanAwareEncoderTokenizer.load(self.onnx_dir / "v9_enc_vocab.json")
        else:
            self.cfg = json.loads((self.onnx_dir / "model_config.json").read_text(encoding="utf-8"))
            self.enc_tok = EncoderTokenizer.load(self.onnx_dir / "encoder_vocab.json")
        self.dec_tok = DecoderTokenizer.load(self.onnx_dir)
        self.beam_size = beam_size
        self.cache_size = cache_size
        self.rime_engine = rime_engine
        self.rime_pure_zh_bonus = float(rime_pure_zh_bonus)
        self.rime_ctx_zh_bonus = float(rime_ctx_zh_bonus)
        self.jianpin_index = jianpin_index
        if self.jianpin_index is None and enable_jianpin:
            for cand_jp in (
                self.onnx_dir / "jianpin_idiom_poetry.sqlite",
                self.onnx_dir.parent / "assets" / "jianpin_idiom_poetry.sqlite",
                Path(__file__).resolve().parents[1] / "assets" / "jianpin_idiom_poetry.sqlite",
                self.onnx_dir / "jianpin_idiom_poetry.json.gz",
                self.onnx_dir.parent / "assets" / "jianpin_idiom_poetry.json.gz",
                Path(__file__).resolve().parents[1] / "assets" / "jianpin_idiom_poetry.json.gz",
            ):
                if cand_jp.exists():
                    try:
                        self.jianpin_index = JianpinIdiomPoetryIndex(cand_jp)
                    except Exception:
                        self.jianpin_index = None
                    break
        self.charlm_decoder = charlm_decoder
        if self.charlm_decoder is None and enable_charlm and V11CharLMPinyinDecoder is not None:
            for cand_clm in (
                self.onnx_dir.parent / "onnx_v11_charlm",
                self.onnx_dir / "onnx_v11_charlm",
                Path(__file__).resolve().parents[1] / "onnx_v11_charlm",
            ):
                if (cand_clm / "v11_charlm_int8.onnx").exists() and (cand_clm / "v11_char_vocab_8192.json").exists():
                    try:
                        self.charlm_decoder = V11CharLMPinyinDecoder(cand_clm, num_threads=num_threads)
                    except Exception:
                        self.charlm_decoder = None
                    break
        self.max_src_len = int(self.cfg.get("max_src_len", 256))
        self.max_ctx_toks = int(self.cfg.get("max_ctx_toks", 40))
        self._cache: OrderedDict[Tuple[str, str, int], Dict[str, object]] = OrderedDict()

        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if self.is_v9:
            enc_path = self.onnx_dir / "v9_encoder_int8.onnx"
            if not enc_path.exists():
                enc_path = self.onnx_dir / "v9_encoder.onnx"
            dec_path = self.onnx_dir / "v9_decoder_step_int8.onnx"
            if not dec_path.exists():
                dec_path = self.onnx_dir / "v9_decoder_step.onnx"
            self.dec_layers = int(self.cfg["dec_layers"])
            self.n_heads = int(self.cfg["dec_n_heads"])
            self.head_dim = int(self.cfg["dec_d_model"]) // self.n_heads
        else:
            enc_path = self.onnx_dir / "model_a_encoder_int8.onnx"
            if not enc_path.exists():
                enc_path = self.onnx_dir / "model_a_encoder.onnx"
            dec_path = self.onnx_dir / "model_a_decoder_step_int8.onnx"
            if not dec_path.exists():
                dec_path = self.onnx_dir / "model_a_decoder_step.onnx"
            self.dec_layers = int(self.cfg["dec_layers"])
            self.n_heads = int(self.cfg["n_heads"])
            self.head_dim = int(self.cfg["d_model"]) // self.n_heads
        # Load via bytes so Chinese/Unicode install paths on any Windows PC work 100% reliably
        self.enc_sess = ort.InferenceSession(enc_path.read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(dec_path.read_bytes(), sess_options=so, providers=["CPUExecutionProvider"])

        # Optional Stage-2 Model B Cased Pretrained Cross-Encoder Reranker
        self.rerank_sess = None
        self.rerank_tok = None
        self.alpha_a = 1.0
        self.beta_b = 0.3
        rb_onnx = self.onnx_dir / "model_b_reranker.onnx"
        rb_vocab = self.onnx_dir / "reranker_vocab.txt"
        if rb_onnx.exists() and rb_vocab.exists():
            self.rerank_sess = ort.InferenceSession(str(rb_onnx), sess_options=so, providers=["CPUExecutionProvider"])
            self.rerank_tok = CasedWordPieceTokenizer(rb_vocab)
            fcfg = self.onnx_dir / "fusion_config.json"
            if fcfg.exists():
                fc = json.loads(fcfg.read_text(encoding="utf-8"))
                self.alpha_a = float(fc.get("alpha_model_a", 1.0))
                self.beta_b = float(fc.get("beta_model_b", 0.3))
        self.warmup()

    def warmup(self) -> None:
        self.predict("nihao", context="", beam_size=1, use_cache=False)

    def _score_candidate_with_mem(
        self,
        cross_k_1: np.ndarray,
        cross_v_1: np.ndarray,
        mask_arr: np.ndarray,
        cand_text: str,
    ) -> float:
        """Fast 2-layer decoder log-prob scoring reusing already-computed encoder memory (zero extra encoder cost!)."""
        tgt_ids = self.dec_tok.encode(cand_text, add_bos=True, add_eos=True)
        L, H, Dh = self.dec_layers, self.n_heads, self.head_dim
        pk = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)
        pv = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)
        tot_lp = 0.0
        max_t = min(len(tgt_ids) - 1, int(self.cfg["max_tgt_len"]) - 2)
        for step in range(max_t):
            tid = np.array([[tgt_ids[step]]], dtype=np.int64)
            pos = np.array([step], dtype=np.int64)
            logits, pk, pv = self.dec_sess.run(
                None,
                {
                    "tgt_id": tid,
                    "step_pos": pos,
                    "src_mask": mask_arr,
                    "cross_k": cross_k_1,
                    "cross_v": cross_v_1,
                    "past_k": pk,
                    "past_v": pv,
                },
            )
            lps = _log_softmax(logits)[0]
            tot_lp += float(lps[tgt_ids[step + 1]])
        return tot_lp / (((5.0 + (max_t + 1)) / 6.0) ** 0.6)

    def _beam_decode(self, src_ids: List[int], beam_size: int, max_steps: int) -> List[Tuple[str, float]]:
        out, _, _, _, _ = self._beam_decode_with_mem(src_ids, beam_size, max_steps)
        return out

    def _beam_decode_with_mem(self, src_ids: List[int], beam_size: int, max_steps: int, cancel_fn=None):
        S = len(src_ids)
        src_arr = np.array([src_ids], dtype=np.int64)
        mask_arr = np.ones((1, S), dtype=np.float32)

        cross_k_1, cross_v_1 = self.enc_sess.run(None, {"src_ids": src_arr, "src_mask": mask_arr})

        L, H, Dh = self.dec_layers, self.n_heads, self.head_dim
        # Step 0 (batch=1)
        pk = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)
        pv = np.zeros((L, 1, H, 0, Dh), dtype=np.float32)
        tgt0 = np.array([[BOS_ID]], dtype=np.int64)
        pos0 = np.array([0], dtype=np.int64)
        logits0, pk1, pv1 = self.dec_sess.run(
            None,
            {
                "tgt_id": tgt0,
                "step_pos": pos0,
                "src_mask": mask_arr,
                "cross_k": cross_k_1,
                "cross_v": cross_v_1,
                "past_k": pk,
                "past_v": pv,
            },
        )
        lp0 = _log_softmax(logits0[0])
        K = min(beam_size, lp0.shape[0])
        top_ids = np.argpartition(-lp0, K)[:K]
        top_ids = top_ids[np.argsort(-lp0[top_ids])]

        beams_seq: List[List[int]] = [[int(t)] for t in top_ids]
        beams_score = lp0[top_ids].astype(np.float64)
        finished: List[Tuple[List[int], float]] = []

        # Tile KV caches to active beam count
        active_indices = []
        for idx in range(K):
            if beams_seq[idx][-1] == EOS_ID:
                finished.append((beams_seq[idx], float(beams_score[idx])))
            else:
                active_indices.append(idx)

        if not active_indices:
            return [(self.dec_tok.decode(s), sc) for s, sc in finished], cross_k_1, cross_v_1, mask_arr, False

        beams_seq = [beams_seq[i] for i in active_indices]
        beams_score = beams_score[active_indices]
        B = len(beams_seq)
        pk_cur = np.repeat(pk1, B, axis=1)
        pv_cur = np.repeat(pv1, B, axis=1)
        cross_k_b = np.repeat(cross_k_1, B, axis=1)
        cross_v_b = np.repeat(cross_v_1, B, axis=1)
        mask_b = np.repeat(mask_arr, B, axis=0)

        cancelled = False
        for step in range(1, max_steps):
            if B == 0:
                break
            if cancel_fn is not None and cancel_fn():
                cancelled = True
                break
            tgt_step = np.array([[seq[-1]] for seq in beams_seq], dtype=np.int64)
            pos_step = np.array([step], dtype=np.int64)
            logits, pk_next, pv_next = self.dec_sess.run(
                None,
                {
                    "tgt_id": tgt_step,
                    "step_pos": pos_step,
                    "src_mask": mask_b,
                    "cross_k": cross_k_b,
                    "cross_v": cross_v_b,
                    "past_k": pk_cur,
                    "past_v": pv_cur,
                },
            )
            log_probs = _log_softmax(logits)  # [B, V]
            V = log_probs.shape[1]

            # Per-beam top-K expansion
            cand_scores = []
            cand_meta = []  # (beam_idx, token_id)
            per_k = min(beam_size, V)
            for bi in range(B):
                row = log_probs[bi]
                tids = np.argpartition(-row, per_k)[:per_k]
                for tid in tids:
                    cand_scores.append(float(beams_score[bi]) + float(row[tid]))
                    cand_meta.append((bi, int(tid)))

            order = np.argsort(cand_scores)[::-1]
            next_seqs: List[List[int]] = []
            next_scores: List[float] = []
            parent_idxs: List[int] = []

            for oi in order:
                bi, tid = cand_meta[oi]
                sc = cand_scores[oi]
                new_seq = beams_seq[bi] + [tid]
                if tid == EOS_ID:
                    # Length-normalized score (alpha=0.6)
                    norm_sc = sc / (((5.0 + len(new_seq)) / 6.0) ** 0.6)
                    finished.append((new_seq, norm_sc))
                else:
                    next_seqs.append(new_seq)
                    next_scores.append(sc)
                    parent_idxs.append(bi)
                    if len(next_seqs) >= beam_size:
                        break

            if len(finished) >= beam_size and (not next_scores or max(s for _, s in finished) >= max(next_scores) / (((5.0 + step + 2) / 6.0) ** 0.6)):
                break

            beams_seq = next_seqs
            beams_score = np.array(next_scores, dtype=np.float64)
            new_B = len(beams_seq)
            if new_B == 0:
                break
            p_arr = np.array(parent_idxs, dtype=np.int64)
            pk_cur = pk_next[:, p_arr, :, :, :]
            pv_cur = pv_next[:, p_arr, :, :, :]
            if new_B != B:
                B = new_B
                cross_k_b = np.repeat(cross_k_1, B, axis=1)
                cross_v_b = np.repeat(cross_v_1, B, axis=1)
                mask_b = np.repeat(mask_arr, B, axis=0)

        # Include any unfinished beams if finished is empty
        if not finished:
            for seq, sc in zip(beams_seq, beams_score):
                norm_sc = float(sc) / (((5.0 + len(seq)) / 6.0) ** 0.6)
                finished.append((seq, norm_sc))

        finished.sort(key=lambda x: x[1], reverse=True)
        out: List[Tuple[str, float]] = []
        seen = set()
        for seq, sc in finished:
            txt = self.dec_tok.decode(seq).strip()
            if txt and txt not in seen:
                seen.add(txt)
                out.append((txt, sc))
        return out, cross_k_1, cross_v_1, mask_arr, cancelled

    def predict(
        self,
        raw_input: str,
        context: str = "",
        beam_size: int | None = None,
        use_cache: bool = True,
        cancel_fn=None,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        bs = beam_size or self.beam_size
        cache_key = (context[-120:] if context else "", raw_input, bs)
        if use_cache and cache_key in self._cache:
            res = dict(self._cache[cache_key])
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            res["cache_hit"] = True
            return res

        # 1. L0 Fast Guard (< 1ms)
        locked, reason = check_l0_passthrough(raw_input, context=context)
        if locked:
            res = {
                "pred": raw_input,
                "candidates": [raw_input],
                "route": "L0_EN_LOCK",
                "reason": reason,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cache_hit": False,
            }
            if use_cache:
                self._put_cache(cache_key, res)
            return res

        # 1.5 Fast 4-7 Char Idiom & Classical Poetry Initial-Letter Jianpin (< 0.05 ms, zero English/full-pinyin hijack!)
        jp_secondary: List[str] = []
        if self.jianpin_index is not None:
            jp_cands, jp_mode = self.jianpin_index.lookup(raw_input, context=context, limit=max(6, bs))
            if jp_mode == "PRIMARY" and jp_cands:
                cands_out = list(jp_cands)
                if raw_input not in cands_out:
                    cands_out.append(raw_input)
                res = {
                    "pred": cands_out[0],
                    "candidates": cands_out[: max(6, bs)],
                    "route": "L1_JIANPIN_IDIOM_POETRY",
                    "reason": "jianpin_4_7_primary",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "cache_hit": False,
                }
                if use_cache:
                    self._put_cache(cache_key, res)
                return res
            elif jp_mode == "SECONDARY" and jp_cands:
                jp_secondary = jp_cands

        # 1.8 Dual-Track v11 CharLM Pure-ZH & Partial-Jianpin Route (66 MB INT8, ZERO .gram!)
        # Keep double-space noisy/typo streams on typo-tolerant v9.0-4L; route clean glued/spaced pinyin to v11 CharLM!
        norm_in = normalize_neural_input(raw_input)
        if self.charlm_decoder is not None and ("  " not in raw_input):
            clm_kind = _classify_charlm_route(norm_in, self.charlm_decoder)
            if clm_kind:
                clm_beam = max(5, min(bs, 6)) if clm_kind == "FULL" else max(6, min(bs, 8))
                clm_res, _ = self.charlm_decoder.decode_pinyin_beam(
                    norm_in, context=context, beam_size=clm_beam, eos_w=0.0, cancel_fn=cancel_fn
                )
                if cancel_fn is not None and cancel_fn():
                    return {
                        "pred": raw_input,
                        "candidates": [raw_input],
                        "route": "CANCELLED",
                        "reason": "preempted_by_newer_keystroke",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                        "cancelled": True,
                    }
                if clm_res:
                    cands_out: List[str] = [t for t, _ in clm_res if t]
                    for js in jp_secondary:
                        if js and js not in cands_out:
                            cands_out.append(js)
                    if raw_input not in cands_out:
                        cands_out.append(raw_input)
                    res = {
                        "pred": cands_out[0],
                        "candidates": cands_out,
                        "route": "L2_V11_CHARLM_DAG" if clm_kind == "FULL" else "L2_V11_CHARLM_PARTIAL_JP",
                        "reason": f"v11_charlm_{clm_kind.lower()}",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "cache_hit": False,
                    }
                    if use_cache:
                        self._put_cache(cache_key, res)
                    return res

        # 2. Neural Seq2Seq Beam Decoding (with safe Chinese typing-habit normalization + optional v8/v9 Rime draft)
        rime_draft = ""
        is_clean_pure_zh = False
        if self.rime_engine is not None and (self.is_v9 or self.max_src_len >= 384):
            if hasattr(self.rime_engine, "generate_draft_info"):
                rime_draft, is_clean_pure_zh = self.rime_engine.generate_draft_info(norm_in)
            else:
                rime_draft = self.rime_engine.generate_draft(norm_in)
        if self.is_v9:
            src_ids = self.enc_tok.encode_segments(
                context=context,
                raw_input=norm_in,
                draft=rime_draft,
                max_src_len=self.max_src_len,
                max_ctx_toks=self.max_ctx_toks,
                max_draft_toks=80,
            )
        else:
            max_in = 200 if self.max_src_len >= 384 else 168
            max_dr = 120 if self.max_src_len >= 384 else 0
            src_ids = self.enc_tok.encode_pair(
                context, norm_in, max_ctx=40, max_in=max_in, draft=rime_draft, max_draft=max_dr
            )
            if len(src_ids) > self.max_src_len:
                src_ids = src_ids[: self.max_src_len - 1] + [EOS_ID]
        max_steps = min(int(self.cfg["max_tgt_len"]) - 2, max(16, len(norm_in) + 16))
        beam_cands, cross_k_1, cross_v_1, mask_arr, was_cancelled = self._beam_decode_with_mem(
            src_ids, beam_size=bs, max_steps=max_steps, cancel_fn=cancel_fn
        )
        if was_cancelled:
            return {
                "pred": raw_input,
                "candidates": [raw_input],
                "route": "CANCELLED",
                "reason": "preempted_by_newer_keystroke",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "cache_hit": False,
                "cancelled": True,
            }

        # 2.5 Clean Pure-ZH Rime Synergy: reuse encoder memory (~6ms) to co-score Rime's billion-char draft
        #     when input is 100% valid Mandarin pinyin without explicit context, and always retain in Top-5!
        rime_clean = ""
        if is_clean_pure_zh and rime_draft:
            rime_clean = (
                rime_draft.replace(", ", "，")
                .replace(",", "，")
                .replace(". ", "。")
                .replace("?", "？")
                .replace("!", "！")
            )
            if not is_hallucination(raw_input, rime_clean):
                active_bonus = self.rime_pure_zh_bonus if (not context) else self.rime_ctx_zh_bonus
                if active_bonus > 0.0:
                    existing = {t: lp for t, lp in beam_cands}
                    if rime_clean in existing:
                        r_sc = existing[rime_clean] + active_bonus
                    else:
                        r_sc = self._score_candidate_with_mem(cross_k_1, cross_v_1, mask_arr, rime_clean) + active_bonus
                    existing[rime_clean] = max(existing.get(rime_clean, -1e9), r_sc)
                    beam_cands = sorted(existing.items(), key=lambda kv: kv[1], reverse=True)
                elif all(t != rime_clean for t, _ in beam_cands):
                    min_lp = min((lp for _, lp in beam_cands), default=-5.0) - 0.1
                    beam_cands.append((rime_clean, min_lp))

        # 3. Anti-hallucination filter + optional Stage-2 Model B Cased Reranking
        filtered: List[Tuple[str, float]] = []
        for txt, lp in beam_cands:
            if not is_hallucination(raw_input, txt):
                filtered.append((txt, lp))
        if not any(t == raw_input for t, _ in filtered):
            min_lp = min((lp for _, lp in filtered), default=-5.0) - 1.5
            filtered.append((raw_input, min_lp))

        if self.rerank_sess is not None and self.rerank_tok is not None and self.beta_b > 0.0 and len(filtered) > 1 and bs > 1:
            # Rerank ONLY genuine neural candidates (exclude synthetic raw_input fallback from Model B)
            neural_cands = [x for x in filtered if x[0] != raw_input] or filtered
            enc_list = [self.rerank_tok.encode_triple(context, raw_input, t, 96) for t, _ in neural_cands]
            max_l = max(len(x[0]) for x in enc_list)
            K = len(enc_list)
            ids_np = np.zeros((K, max_l), dtype=np.int64)
            mask_np = np.zeros((K, max_l), dtype=np.float32)
            seg_np = np.zeros((K, max_l), dtype=np.int64)
            case_np = np.zeros((K, max_l), dtype=np.int64)
            for j, (ii, ss, cc) in enumerate(enc_list):
                n = len(ii)
                ids_np[j, :n] = ii
                mask_np[j, :n] = 1.0
                seg_np[j, :n] = ss
                case_np[j, :n] = cc
            b_scores = self.rerank_sess.run(
                None,
                {"input_ids": ids_np, "attention_mask": mask_np, "token_type_ids": seg_np, "case_ids": case_np},
            )[0]
            fused = [(t, self.alpha_a * lp + self.beta_b * float(bs_val)) for (t, lp), bs_val in zip(neural_cands, b_scores)]
            fused.sort(key=lambda x: x[1], reverse=True)
            clean_cands = [t for t, _ in fused]
            reason_tag = "seq2seq_plus_reranker"
        else:
            clean_cands = [t for t, _ in filtered]
            reason_tag = "seq2seq_beam"

        if jp_secondary:
            for jc in jp_secondary:
                if jc not in clean_cands:
                    clean_cands.append(jc)
        if raw_input not in clean_cands:
            clean_cands.append(raw_input)
        pred = clean_cands[0] if clean_cands else raw_input

        res = {
            "pred": pred,
            "candidates": clean_cands[: max(5, bs)],
            "route": "L2_SLM_MIX",
            "reason": reason_tag,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cache_hit": False,
        }
        if use_cache:
            self._put_cache(cache_key, res)
        return res

    def _put_cache(self, key, val):
        self._cache[key] = val
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
