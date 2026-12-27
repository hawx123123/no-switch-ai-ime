# -*- coding: utf-8 -*-
"""Cased Tokenizers for v3_neural Seq2Seq IME (fixes bert-base-chinese uncased A-Z bug!).

Architecture:
1. EncoderTokenizer (Char-level, 100% Cased, Zero-UNK via UTF-8 byte fallback):
   - Specials: [PAD]=0, [BOS]=1, [EOS]=2, [UNK]=3, [CTX]=4, [SEP]=5
   - All 95 printable ASCII characters (0x20..0x7E) including A-Z and a-z!
   - 256 byte-fallback tokens <0x00>..<0xFF> so ANY rare CJK/emoji is lossless.
   - Top N Chinese characters (~6,500) seen in training contexts/targets.
   -> Never fragments unspaced pinyin/English streams with WordPiece!
   -> 100% preserves uppercase anchors like Exit3 / FlatWhite / WeChat!

2. DecoderTokenizer (Cased Hybrid: Atomic Hanzi + Cased English SentencePiece BPE + Byte Fallback):
   - Specials: [PAD]=0, [BOS]=1, [EOS]=2, [UNK]=3
   - All 95 printable ASCII chars (explicitly includes A-Z, a-z, digits, symbols)
   - 256 byte-fallback tokens <0x00>..<0xFF>
   - Atomic single Chinese characters (~6,500-7,500) + Chinese punctuation
   - ~4,500-5,500 Cased English BPE subwords trained ONLY on English spans via SentencePiece
   -> Total vocab ~12,500 (41% smaller than bert-base-chinese 21,128 -> faster CPU matmul!)
   -> 100% preserves uppercase/mixed-case outputs (Figma, PDF, WeChat, WASD, PyTorch, iOS)!
"""
from __future__ import annotations
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import sentencepiece as spm

SPECIALS = ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "[CTX]", "[SEP]"]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
CTX_ID = 4
SEP_ID = 5

ASCII_PRINTABLE = [chr(i) for i in range(0x20, 0x7F)]  # 95 chars, includes A-Z & a-z
BYTE_TOKENS = [f"<0x{b:02X}>" for b in range(256)]
ZH_PUNCT = list("，。！？；：、“”‘’（）【】《》—…·～")

_RE_EN_SPAN = re.compile(r"[A-Za-z][A-Za-z0-9_\-\./]*")
_RE_CJK_CHAR = re.compile(r"[\u4e00-\u9fff]")


class EncoderTokenizer:
    """Lossless Cased Char-level Encoder Tokenizer."""

    def __init__(self, vocab: List[str]):
        self.id2tok = list(vocab)
        self.tok2id = {t: i for i, t in enumerate(self.id2tok)}
        self.byte_offset = self.tok2id["<0x00>"]

    @property
    def vocab_size(self) -> int:
        return len(self.id2tok)

    @classmethod
    def build(cls, texts: Iterable[str], max_cjk: int = 6500) -> "EncoderTokenizer":
        cjk_freq: Counter = Counter()
        for t in texts:
            for ch in t:
                if "\u4e00" <= ch <= "\u9fff":
                    cjk_freq[ch] += 1
        vocab: List[str] = []
        seen = set()
        for tok in SPECIALS + ASCII_PRINTABLE + ZH_PUNCT + BYTE_TOKENS:
            if tok not in seen:
                vocab.append(tok)
                seen.add(tok)
        for ch, _ in cjk_freq.most_common(max_cjk):
            if ch not in seen:
                vocab.append(ch)
                seen.add(ch)
        return cls(vocab)

    def _encode_str(self, s: str) -> List[int]:
        ids: List[int] = []
        tok2id = self.tok2id
        byte_off = self.byte_offset
        for ch in s:
            tid = tok2id.get(ch)
            if tid is not None:
                ids.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    ids.append(byte_off + b)
        return ids

    def encode_pair(
        self,
        context: str,
        raw_input: str,
        max_ctx: int = 40,
        max_in: int = 168,
        draft: str = "",
        max_draft: int = 120,
    ) -> List[int]:
        ctx = (context or "")[-max_ctx:]
        inp = (raw_input or "")[:max_in]
        ids = [CTX_ID]
        if ctx:
            ids.extend(self._encode_str(ctx))
        ids.append(SEP_ID)
        ids.extend(self._encode_str(inp))
        if draft:
            dr = draft[:max_draft]
            ids.append(SEP_ID)
            ids.extend(self._encode_str(dr))
        ids.append(EOS_ID)
        return ids

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.id2tok}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "EncoderTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["vocab"])


class DecoderTokenizer:
    """Lossless Cased Hybrid Decoder Tokenizer (Atomic Hanzi + Cased English BPE + Byte Fallback)."""

    def __init__(self, vocab: List[str], sp_model_path: str | Path | None = None):
        self.id2tok = list(vocab)
        self.tok2id = {t: i for i, t in enumerate(self.id2tok)}
        self.byte_offset = self.tok2id["<0x00>"]
        self.sp = None
        self.sp_piece_to_id: Dict[str, int] = {}
        if sp_model_path is not None and Path(sp_model_path).exists():
            self.sp = spm.SentencePieceProcessor()
            # Load via bytes so Windows non-ASCII/Chinese install paths NEVER fail!
            self.sp.load_from_serialized_proto(Path(sp_model_path).read_bytes())
            for i in range(self.sp.get_piece_size()):
                p = self.sp.id_to_piece(i)
                sp_tok = f"▁EN:{p}"
                if sp_tok in self.tok2id:
                    self.sp_piece_to_id[p] = self.tok2id[sp_tok]

    @property
    def vocab_size(self) -> int:
        return len(self.id2tok)

    @classmethod
    def build(
        cls,
        targets: Iterable[str],
        save_dir: str | Path,
        max_cjk: int = 6800,
        en_bpe_size: int = 4500,
    ) -> "DecoderTokenizer":
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        cjk_freq: Counter = Counter()
        en_spans: List[str] = []

        for t in targets:
            for ch in t:
                if "\u4e00" <= ch <= "\u9fff":
                    cjk_freq[ch] += 1
            for m in _RE_EN_SPAN.finditer(t):
                w = m.group(0)
                if len(w) >= 2:
                    en_spans.append(w)

        sp_prefix = save_dir / "dec_en_bpe"
        sp_model_file = Path(f"{sp_prefix}.model")
        sp_pieces: List[str] = []

        if len(en_spans) >= 200:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
                for w in en_spans:
                    tf.write(w + "\n")
                tmp_path = tf.name
            # Determine safe vocab_size based on unique spans/chars
            uniq_chars = len(set("".join(en_spans[:50000])))
            eff_size = min(en_bpe_size, max(256, len(set(en_spans)) + uniq_chars + 16))
            try:
                spm.SentencePieceTrainer.train(
                    input=tmp_path,
                    model_prefix=str(sp_prefix),
                    vocab_size=eff_size,
                    model_type="bpe",
                    character_coverage=1.0,
                    normalization_rule_name="identity",  # CRITICAL: keep exact case A-Z!
                    hard_vocab_limit=False,
                    split_by_whitespace=True,
                    bos_id=-1,
                    eos_id=-1,
                    unk_id=0,
                    pad_id=-1,
                    minloglevel=2,
                )
                sp = spm.SentencePieceProcessor()
                sp.load(str(sp_model_file))
                for i in range(1, sp.get_piece_size()):
                    p = sp.id_to_piece(i)
                    # Only keep multi-char pieces (single ASCII chars already in base vocab)
                    clean = p.lstrip("▁")
                    if len(clean) >= 2:
                        sp_pieces.append(f"▁EN:{p}")
            finally:
                Path(tmp_path).unlink(missing_ok=True)

        vocab: List[str] = []
        seen = set()
        for tok in SPECIALS[:4] + ASCII_PRINTABLE + ZH_PUNCT + BYTE_TOKENS:
            if tok not in seen:
                vocab.append(tok)
                seen.add(tok)
        for ch, _ in cjk_freq.most_common(max_cjk):
            if ch not in seen:
                vocab.append(ch)
                seen.add(ch)
        for p in sp_pieces:
            if p not in seen:
                vocab.append(p)
                seen.add(p)

        (save_dir / "decoder_vocab.json").write_text(
            json.dumps({"vocab": vocab}, ensure_ascii=False), encoding="utf-8"
        )
        return cls(vocab, sp_model_file if sp_model_file.exists() else None)

    def _encode_chars(self, s: str) -> List[int]:
        ids: List[int] = []
        tok2id = self.tok2id
        byte_off = self.byte_offset
        for ch in s:
            tid = tok2id.get(ch)
            if tid is not None:
                ids.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    ids.append(byte_off + b)
        return ids

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids: List[int] = [BOS_ID] if add_bos else []
        if self.sp is None:
            ids.extend(self._encode_chars(text))
        else:
            pos = 0
            for m in _RE_EN_SPAN.finditer(text):
                start, end = m.span()
                if start > pos:
                    ids.extend(self._encode_chars(text[pos:start]))
                span = m.group(0)
                if len(span) >= 2:
                    pieces = self.sp.encode_as_pieces(span)
                    for p in pieces:
                        tid = self.sp_piece_to_id.get(p)
                        if tid is not None:
                            ids.append(tid)
                        else:
                            ids.extend(self._encode_chars(p.lstrip("▁")))
                else:
                    ids.extend(self._encode_chars(span))
                pos = end
            if pos < len(text):
                ids.extend(self._encode_chars(text[pos:]))
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: List[int]) -> str:
        out_chunks: List[str] = []
        byte_buf = bytearray()

        def flush_bytes():
            if byte_buf:
                out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        id2tok = self.id2tok
        byte_off = self.byte_offset
        for tid in ids:
            if tid in (PAD_ID, BOS_ID):
                continue
            if tid == EOS_ID:
                break
            if byte_off <= tid < byte_off + 256:
                byte_buf.append(tid - byte_off)
                continue
            flush_bytes()
            tok = id2tok[tid] if 0 <= tid < len(id2tok) else ""
            if tok.startswith("▁EN:"):
                out_chunks.append(tok[4:].lstrip("▁"))
            elif tok != "[UNK]":
                out_chunks.append(tok)
        flush_bytes()
        return "".join(out_chunks)

    @classmethod
    def load(cls, save_dir: str | Path) -> "DecoderTokenizer":
        save_dir = Path(save_dir)
        data = json.loads((save_dir / "decoder_vocab.json").read_text(encoding="utf-8"))
        sp_file = save_dir / "dec_en_bpe.model"
        return cls(data["vocab"], sp_file if sp_file.exists() else None)
