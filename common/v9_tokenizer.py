# -*- coding: utf-8 -*-
"""v9 Span-Aware Native Qwen2.5 Encoder Tokenizer (Zero-Dependency, 100% Train==Infer Exact).

Design (Audit-Validated):
  - Lives 100% in Qwen2.5-0.5B's native embedding geometry (NO mean-pooling hacks, NO greedy syllable corruption!).
  - Compact pruned vocab (~18,000 tokens -> FP16 enc_emb is only ~30.8 MiB!):
      [0] [PAD]   (zeroed embedding)
      [1] [EOS]   <- Qwen <|endoftext|> (151643)
      [2] [CTX]   <- Qwen <|im_start|>  (151644)
      [3] [RAW]   <- Qwen <|im_end|>    (151645)
      [4] [DRAFT] <- Qwen <|object_ref_start|> (151646)
      [5] [SEP]   <- Qwen <|object_ref_end|>   (151647)
      [6..261]    <- All 256 native Qwen single-byte tokens (includes ALL printable ASCII 0x20..0x7E & 100% lossless byte fallback!)
      [262..~5k]  <- All frequent single-character Hanzi & CJK punctuation that exist as native single tokens in Qwen2.5
      [~5k..18k]  <- Top frequent multi-char Qwen2.5 BPE words/subwords (Chinese words + cased English words/subwords)
  - Span-Aware Encoding:
      * [CTX] & [DRAFT]: encoded via longest-match over pruned native Qwen BPE pieces (~2x compression, rich pretrained word vectors!).
      * [RAW] (<raw_input>): encoded STRICTLY character-by-character using Qwen's native single-char / byte token IDs
        (ZERO BPE boundary corruption on glued mixed strings like "woxiangquchiapple" or typos like "jingcah"!).
  - Strict Truncation Priority:
      1. NEVER truncate [RAW] (unless raw_input alone exceeds max_src_len - 2).
      2. Fit [DRAFT] next (truncate tail if needed).
      3. Fit [CTX] last (keep rightmost / nearest-to-cursor tokens).
"""
from __future__ import annotations
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

V9_PAD_ID = 0
V9_EOS_ID = 1
V9_CTX_ID = 2
V9_RAW_ID = 3
V9_DRAFT_ID = 4
V9_SEP_ID = 5

V9_SPECIALS: List[Tuple[str, int]] = [
    ("[PAD]", 151643),
    ("[EOS]", 151643),
    ("[CTX]", 151644),
    ("[RAW]", 151645),
    ("[DRAFT]", 151646),
    ("[SEP]", 151647),
]


def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_B2U = _gpt2_bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


def decode_qwen_token_bytes(bpe_str: str) -> Optional[bytes]:
    try:
        return bytes(_U2B[ch] for ch in bpe_str)
    except KeyError:
        return None


class V9SpanAwareEncoderTokenizer:
    """Zero-dependency pure-Python Span-Aware Native Qwen2.5 Encoder Tokenizer."""

    def __init__(
        self,
        kept_qwen_ids: List[int],
        byte_to_local: List[int],
        pieces: Dict[str, int],
        max_piece_len: int = 16,
    ):
        self.kept_qwen_ids = list(kept_qwen_ids)
        self.byte_to_local = list(byte_to_local)  # len == 256
        assert len(self.byte_to_local) == 256
        self.pieces = dict(pieces)  # decoded UTF-8 str -> local_id
        self.char_to_local: Dict[str, int] = {k: v for k, v in self.pieces.items() if len(k) == 1}
        # Ensure all 1-byte ASCII chars map directly in char_to_local
        for b in range(128):
            self.char_to_local.setdefault(chr(b), self.byte_to_local[b])
        self.max_piece_len = int(max_piece_len)
        # Fast first-char -> max length index for O(L) longest-match BPE lookup
        self._first_max: Dict[str, int] = {}
        for k in self.pieces:
            if len(k) > 1:
                c0 = k[0]
                lk = len(k)
                if lk > self._first_max.get(c0, 1):
                    self._first_max[c0] = min(lk, self.max_piece_len)

    @property
    def vocab_size(self) -> int:
        return len(self.kept_qwen_ids)

    def encode_raw(self, raw_input: str) -> List[int]:
        """Strictly character-level encoding using Qwen2.5 native single-char / byte IDs."""
        out: List[int] = []
        c2l = self.char_to_local
        b2l = self.byte_to_local
        for ch in raw_input:
            tid = c2l.get(ch)
            if tid is not None:
                out.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    out.append(b2l[b])
        return out

    def encode_bpe_text(self, text: str) -> List[int]:
        """Fast pure-Python greedy longest-match over kept native Qwen2.5 BPE pieces (for [CTX] & [DRAFT])."""
        if not text:
            return []
        out: List[int] = []
        pieces = self.pieces
        c2l = self.char_to_local
        b2l = self.byte_to_local
        fmax = self._first_max
        n = len(text)
        i = 0
        while i < n:
            ch = text[i]
            ml = fmax.get(ch, 1)
            matched = False
            if ml > 1:
                hi = min(ml, n - i)
                for l in range(hi, 1, -1):
                    tid = pieces.get(text[i : i + l])
                    if tid is not None:
                        out.append(tid)
                        i += l
                        matched = True
                        break
            if not matched:
                tid = c2l.get(ch)
                if tid is not None:
                    out.append(tid)
                else:
                    for b in ch.encode("utf-8"):
                        out.append(b2l[b])
                i += 1
        return out

    def encode_segments(
        self,
        context: str = "",
        raw_input: str = "",
        draft: str = "",
        max_src_len: int = 256,
        max_ctx_toks: int = 40,
        max_draft_toks: int = 80,
    ) -> List[int]:
        """Span-aware encoding with strict truncation priority:
        [CTX] ctx_bpe [RAW] raw_chars ([DRAFT] draft_bpe)? [EOS]
        Priority: preserve [RAW] first, then [DRAFT], then rightmost [CTX].
        """
        raw_ids = self.encode_raw(raw_input or "")
        # Reserve [RAW] + raw_ids + [EOS] first!
        max_raw_budget = max(1, max_src_len - 2)
        if len(raw_ids) > max_raw_budget:
            raw_ids = raw_ids[:max_raw_budget]

        rem = max_src_len - (len(raw_ids) + 2)  # remaining budget for [DRAFT] & [CTX]

        draft_ids: List[int] = []
        if draft and rem >= 2:
            d_all = self.encode_bpe_text(draft)
            d_cap = min(max_draft_toks, rem - 1)
            if d_all and d_cap > 0:
                draft_ids = d_all[:d_cap]
                rem -= len(draft_ids) + 1

        ctx_ids: List[int] = []
        if context and rem >= 2:
            # Keep trailing chars first to avoid encoding huge history
            c_all = self.encode_bpe_text(context[-160:])
            c_cap = min(max_ctx_toks, rem - 1)
            if c_all and c_cap > 0:
                ctx_ids = c_all[-c_cap:]
                rem -= len(ctx_ids) + 1

        out: List[int] = []
        if ctx_ids:
            out.append(V9_CTX_ID)
            out.extend(ctx_ids)
        out.append(V9_RAW_ID)
        out.extend(raw_ids)
        if draft_ids:
            out.append(V9_DRAFT_ID)
            out.extend(draft_ids)
        out.append(V9_EOS_ID)
        return out

    def save(self, path: str | Path) -> None:
        obj = {
            "version": "v9_span_aware_qwen25",
            "vocab_size": len(self.kept_qwen_ids),
            "max_piece_len": self.max_piece_len,
            "kept_qwen_ids": self.kept_qwen_ids,
            "byte_to_local": self.byte_to_local,
            "pieces": self.pieces,
        }
        Path(path).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "V9SpanAwareEncoderTokenizer":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            kept_qwen_ids=obj["kept_qwen_ids"],
            byte_to_local=obj["byte_to_local"],
            pieces=obj["pieces"],
            max_piece_len=obj.get("max_piece_len", 16),
        )

    @classmethod
    def build_from_qwen_and_corpus(
        cls,
        qwen_tokenizer_json: str | Path,
        corpus_jsonl_paths: Iterable[str | Path],
        max_vocab: int = 18000,
        scan_rows: int = 120000,
        max_single_hanzi: int = 5500,
    ) -> Tuple["V9SpanAwareEncoderTokenizer", Dict]:
        """Build pruned native Qwen2.5 encoder vocab directly from Qwen2.5 tokenizer.json + corpus statistics."""
        from tokenizers import Tokenizer as HfTokenizer

        t0 = time.perf_counter()
        qpath = Path(qwen_tokenizer_json)
        raw_json = json.loads(qpath.read_text(encoding="utf-8"))
        q_vocab: Dict[str, int] = raw_json["model"]["vocab"]

        # Map Qwen token_id -> raw bytes & decoded UTF-8 string (if valid UTF-8)
        byte_to_qwen: Dict[int, int] = {}
        qid_to_str: Dict[int, str] = {}
        single_char_to_qid: Dict[str, int] = {}

        for bpe_str, qid in q_vocab.items():
            rb = decode_qwen_token_bytes(bpe_str)
            if rb is None:
                continue
            if len(rb) == 1:
                byte_to_qwen[rb[0]] = qid
            try:
                s = rb.decode("utf-8")
            except UnicodeDecodeError:
                continue
            qid_to_str[qid] = s
            if len(s) == 1:
                single_char_to_qid.setdefault(s, qid)

        assert len(byte_to_qwen) == 256, f"Expected 256 single-byte tokens, got {len(byte_to_qwen)}"

        # Scan corpus using real Qwen2.5 BPE tokenizer to rank multi-char tokens & single-char frequency
        hf_tok = HfTokenizer.from_file(str(qpath))
        if hasattr(hf_tok, "compile"):
            hf_tok = hf_tok.compile()

        bpe_freq: Counter = Counter()
        char_freq: Counter = Counter()
        seen = 0
        for cp in corpus_jsonl_paths:
            p = Path(cp)
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if seen >= scan_rows:
                        break
                    obj = json.loads(line)
                    ctx = obj.get("context", "")[-60:]
                    inp = obj.get("input", "")
                    dr = obj.get("draft", "")
                    tgt = obj.get("target", "")
                    for ch in inp:
                        char_freq[ch] += 1
                    for ch in tgt:
                        char_freq[ch] += 1
                    txt_bpe = f"{ctx}\n{dr}\n{tgt}"
                    bpe_freq.update(hf_tok.encode(txt_bpe).ids)
                    seen += 1
            if seen >= scan_rows:
                break

        # Assemble compact local vocabulary (0 .. max_vocab - 1)
        kept_qwen_ids: List[int] = []
        qid_to_local: Dict[int, int] = {}
        pieces: Dict[str, int] = {}

        # 1) Slots 0..5: Specials
        for _, qid in V9_SPECIALS:
            kept_qwen_ids.append(qid)

        # 2) Slots 6..261: All 256 single-byte tokens (covers all ASCII 0x20..0x7E & lossless UTF-8 fallback!)
        byte_to_local: List[int] = [-1] * 256
        for b in range(256):
            qid = byte_to_qwen[b]
            lid = len(kept_qwen_ids)
            kept_qwen_ids.append(qid)
            byte_to_local[b] = lid
            qid_to_local[qid] = lid
            if 0x20 <= b <= 0x7E:
                pieces[chr(b)] = lid

        # 3) Single-character Hanzi & CJK punctuation present as native single tokens in Qwen2.5
        zh_punct = "，。！？；：、“”‘’（）【】《》—…·～￥、"
        single_added = 0
        for ch in zh_punct:
            qid = single_char_to_qid.get(ch)
            if qid is not None and qid not in qid_to_local:
                lid = len(kept_qwen_ids)
                kept_qwen_ids.append(qid)
                qid_to_local[qid] = lid
                pieces[ch] = lid
                single_added += 1

        for ch, _ in char_freq.most_common():
            if single_added >= max_single_hanzi:
                break
            qid = single_char_to_qid.get(ch)
            if qid is not None and qid not in qid_to_local:
                lid = len(kept_qwen_ids)
                kept_qwen_ids.append(qid)
                qid_to_local[qid] = lid
                pieces[ch] = lid
                single_added += 1

        # Also add remaining single-char CJK tokens from Qwen vocab up to max_single_hanzi
        if single_added < max_single_hanzi:
            for ch, qid in single_char_to_qid.items():
                if single_added >= max_single_hanzi:
                    break
                if "\u4e00" <= ch <= "\u9fff" and qid not in qid_to_local:
                    lid = len(kept_qwen_ids)
                    kept_qwen_ids.append(qid)
                    qid_to_local[qid] = lid
                    pieces[ch] = lid
                    single_added += 1

        # 4) Fill remaining slots up to max_vocab with top frequent valid-UTF-8 Qwen2.5 multi-char BPE pieces
        bpe_added = 0
        max_plen = 1
        for qid, _ in bpe_freq.most_common():
            if len(kept_qwen_ids) >= max_vocab:
                break
            if qid in qid_to_local:
                continue
            s = qid_to_str.get(qid)
            if not s or len(s) > 16 or "\n" in s or "\r" in s:
                continue
            lid = len(kept_qwen_ids)
            kept_qwen_ids.append(qid)
            qid_to_local[qid] = lid
            pieces[s] = lid
            bpe_added += 1
            if len(s) > max_plen:
                max_plen = len(s)

        tok = cls(kept_qwen_ids=kept_qwen_ids, byte_to_local=byte_to_local, pieces=pieces, max_piece_len=max_plen)

        # Quick real compression & coverage check on 5,000 samples
        raw_lens, draft_char_lens, draft_tok_lens, tot_lens = [], [], [], []
        for cp in corpus_jsonl_paths:
            p = Path(cp)
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx >= 5000:
                        break
                    obj = json.loads(line)
                    ctx = obj.get("context", "")
                    inp = obj.get("input", "")
                    dr = obj.get("draft", "")
                    ids = tok.encode_segments(ctx, inp, dr, max_src_len=256)
                    tot_lens.append(len(ids))
                    raw_lens.append(len(tok.encode_raw(inp)))
                    if dr:
                        draft_char_lens.append(len(dr))
                        draft_tok_lens.append(len(tok.encode_bpe_text(dr)))
            break

        stats = {
            "vocab_size": len(kept_qwen_ids),
            "single_chars_native_qwen": single_added,
            "bpe_multichar_pieces": bpe_added,
            "rows_scanned": seen,
            "mean_raw_tok_len": round(sum(raw_lens) / max(1, len(raw_lens)), 1),
            "mean_draft_compression": round(
                sum(draft_char_lens) / max(1, sum(draft_tok_lens)), 2
            ),
            "mean_total_src_len": round(sum(tot_lens) / max(1, len(tot_lens)), 1),
            "p95_total_src_len": sorted(tot_lens)[int(0.95 * len(tot_lens))] if tot_lens else 0,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        return tok, stats
