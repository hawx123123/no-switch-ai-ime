# -*- coding: utf-8 -*-
"""Zero-dependency Cased WordPiece Tokenizer for Model B (MiniRBT-h256 + 5-way case_ids).
Pure Python (NO torch dependency!) so Windows CPU inference runs cleanly without PyTorch.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple


def word_case_id(tok_raw: str) -> int:
    """Compute 5-way casing signal: 0=other, 1=lower, 2=Title, 3=UPPER, 4=MixedCase."""
    letters = [c for c in tok_raw if ("A" <= c <= "Z") or ("a" <= c <= "z")]
    if not letters:
        return 0
    s = "".join(letters)
    if s.islower():
        return 1
    if s.isupper():
        return 3
    if len(s) >= 2 and s[0].isupper() and s[1:].islower():
        return 2
    return 4


class CasedWordPieceTokenizer:
    def __init__(self, vocab_path: str | Path):
        lines = Path(vocab_path).read_text(encoding="utf-8").splitlines()
        self.id2tok = lines
        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(lines)}
        self.pad_id = self.tok2id.get("[PAD]", 0)
        self.unk_id = self.tok2id.get("[UNK]", 100)
        self.cls_id = self.tok2id.get("[CLS]", 101)
        self.sep_id = self.tok2id.get("[SEP]", 102)

    def _basic_split(self, text: str) -> List[str]:
        out: List[str] = []
        buf: List[str] = []
        for ch in text:
            code = ord(ch)
            if ch.isspace():
                if buf:
                    out.append("".join(buf))
                    buf.clear()
            elif (0x4E00 <= code <= 0x9FFF) or (not ch.isalnum()):
                if buf:
                    out.append("".join(buf))
                    buf.clear()
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    def _wordpiece(self, word_raw: str) -> Tuple[List[int], List[int]]:
        cid = word_case_id(word_raw)
        low = word_raw.lower()
        if low in self.tok2id:
            return [self.tok2id[low]], [cid]
        if len(low) > 40:
            return [self.unk_id], [cid]
        ids: List[int] = []
        cids: List[int] = []
        start = 0
        n = len(low)
        while start < n:
            end = n
            found = None
            while start < end:
                sub = low[start:end] if start == 0 else "##" + low[start:end]
                tid = self.tok2id.get(sub)
                if tid is not None:
                    found = tid
                    break
                end -= 1
            if found is None:
                return [self.unk_id], [cid]
            ids.append(found)
            cids.append(cid)
            start = end
        return ids, cids

    def encode_triple(
        self,
        context: str,
        raw_input: str,
        candidate: str,
        max_len: int = 96,
    ) -> Tuple[List[int], List[int], List[int]]:
        """Encode `[CLS] ctx(<=28) [SEP] candidate(<=64) [SEP]` for pure in-distribution Chinese+Cased-EN fluency reranking.
        (Deliberately omits noisy raw_input pinyin which is out-of-distribution for pretrained Chinese MiniRBT;
         pinyin faithfulness is already enforced by Model A's Beam search!)
        """
        def enc_seg(s: str, limit: int):
            i_list, c_list = [], []
            for w in self._basic_split(s):
                wi, wc = self._wordpiece(w)
                if len(i_list) + len(wi) > limit:
                    break
                i_list.extend(wi)
                c_list.extend(wc)
            return i_list, c_list

        ctx_ids, ctx_c = enc_seg((context or "")[-28:], 28)
        cand_ids, cand_c = enc_seg((candidate or "")[:96], max(8, max_len - len(ctx_ids) - 3))

        ids = [self.cls_id] + ctx_ids + [self.sep_id] + cand_ids + [self.sep_id]
        seg = [0] * (len(ctx_ids) + 2) + [1] * (len(cand_ids) + 1)
        cids = [0] + ctx_c + [0] + cand_c + [0]
        return ids[:max_len], seg[:max_len], cids[:max_len]
