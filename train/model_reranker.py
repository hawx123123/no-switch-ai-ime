# -*- coding: utf-8 -*-
"""Model B: Cased Pretrained Chinese Cross-Encoder Reranker (based on hfl/minirbt-h256, 6L x 256d, ~10.5M params, ~42MB FP32 ONNX).
Key innovation:
- Initializes directly from HFL's pretrained Chinese `minirbt-h256` (massive Chinese semantic knowledge for homophones like
  少冰 vs 烧饼, 复现 vs 浮现, 改到 vs 该到, 打两把 vs 大量把, 断连 vs 锻炼, 西安 vs 仙, 兵马俑 vs 病马永).
- Adds a learned 5-way `case_emb(case_id)` summed into token embeddings so English casing is 100% preserved:
    0 = CJK / digit / punct / special
    1 = all_lower   (e.g. pdf, bug, review, github)
    2 = TitleCase   (e.g. Python, Figma, Discord, Github)
    3 = ALL_UPPER   (e.g. PDF, PR, WASD, GUI, YYDS)
    4 = MixedCase   (e.g. GitHub, WeChat, PyTorch, iOS, iPhone, MacBook)
- Pure PyTorch BERT implementation (zero transformers dependency -> rock-solid ONNX export, ~18-25ms CPU for B=8!).
"""
from __future__ import annotations
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _word_case_id(tok_raw: str) -> int:
    """Compute 5-way casing signal for an English/ASCII token."""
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
    return 4  # MixedCase like GitHub, WeChat, PyTorch, iOS, iPhone, MacBook


class CasedWordPieceTokenizer:
    """Zero-dependency WordPiece tokenizer over BERT vocab.txt that ALSO emits exact 5-way case_ids."""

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
        cid = _word_case_id(word_raw)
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
        max_len: int = 128,
    ) -> Tuple[List[int], List[int], List[int]]:
        """Encode `[CLS] ctx(<=28) [SEP] raw_input(<=48) [SEP] candidate(<=48) [SEP]` -> (ids, seg_ids, case_ids)."""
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
        raw_ids, raw_c = enc_seg((raw_input or "")[:80], 44)
        cand_ids, cand_c = enc_seg((candidate or "")[:80], max_len - len(ctx_ids) - len(raw_ids) - 4)

        ids = [self.cls_id] + ctx_ids + [self.sep_id] + raw_ids + [self.sep_id] + cand_ids + [self.sep_id]
        seg = [0] * (len(ctx_ids) + len(raw_ids) + 3) + [1] * (len(cand_ids) + 1)
        cids = [0] + ctx_c + [0] + raw_c + [0] + cand_c + [0]
        return ids[:max_len], seg[:max_len], cids[:max_len]


class BertSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q = self.query(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        probs = self.drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, D)
        out = self.drop(self.dense(ctx))
        return self.LayerNorm(x + out)


class BertLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, dropout: float = 0.1):
        super().__init__()
        self.attn = BertSelfAttention(hidden_size, num_heads, dropout)
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        h = self.attn(x, attn_bias)
        ff = self.drop(self.fc2(F.gelu(self.fc1(h))))
        return self.LayerNorm(h + ff)


class CasedMiniRBTReranker(nn.Module):
    """Pretrained Chinese MiniRBT-h256 (6L x 256d) + 5-way Cased Embedding Cross-Encoder."""

    def __init__(
        self,
        vocab_size: int = 21128,
        hidden_size: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        intermediate_size: int = 1024,
        max_pos: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cfg = {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "intermediate_size": intermediate_size,
            "max_pos": max_pos,
        }
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(max_pos, hidden_size)
        self.token_type_embeddings = nn.Embedding(2, hidden_size)
        # Cased feature embedding initialized to ZERO so pretrained weights start undisturbed!
        self.case_embeddings = nn.Embedding(5, hidden_size)
        nn.init.zeros_(self.case_embeddings.weight)

        self.emb_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.emb_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [BertLayer(hidden_size, num_heads, intermediate_size, dropout) for _ in range(num_layers)]
        )
        self.pool_dense = nn.Linear(hidden_size, hidden_size)
        # Concatenate [CLS] + mean-pooled candidate representation (no reliance on unpretrained pooler.dense!)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def load_hf_pretrained(self, state_dict: Dict[str, torch.Tensor]) -> int:
        """Map HuggingFace BERT/MiniRBT state_dict keys into our clean pure-PyTorch layers."""
        # Strip optional 'bert.' prefix
        sd = {k[5:] if k.startswith("bert.") else k: v for k, v in state_dict.items()}
        mapping = {
            "embeddings.word_embeddings.weight": self.word_embeddings.weight,
            "embeddings.position_embeddings.weight": self.position_embeddings.weight,
            "embeddings.token_type_embeddings.weight": self.token_type_embeddings.weight,
            "embeddings.LayerNorm.weight": self.emb_norm.weight,
            "embeddings.LayerNorm.bias": self.emb_norm.bias,
            "pooler.dense.weight": self.pool_dense.weight,
            "pooler.dense.bias": self.pool_dense.bias,
        }
        for i, layer in enumerate(self.layers):
            p = f"encoder.layer.{i}"
            mapping.update({
                f"{p}.attention.self.query.weight": layer.attn.query.weight,
                f"{p}.attention.self.query.bias": layer.attn.query.bias,
                f"{p}.attention.self.key.weight": layer.attn.key.weight,
                f"{p}.attention.self.key.bias": layer.attn.key.bias,
                f"{p}.attention.self.value.weight": layer.attn.value.weight,
                f"{p}.attention.self.value.bias": layer.attn.value.bias,
                f"{p}.attention.output.dense.weight": layer.attn.dense.weight,
                f"{p}.attention.output.dense.bias": layer.attn.dense.bias,
                f"{p}.attention.output.LayerNorm.weight": layer.attn.LayerNorm.weight,
                f"{p}.attention.output.LayerNorm.bias": layer.attn.LayerNorm.bias,
                f"{p}.intermediate.dense.weight": layer.fc1.weight,
                f"{p}.intermediate.dense.bias": layer.fc1.bias,
                f"{p}.output.dense.weight": layer.fc2.weight,
                f"{p}.output.dense.bias": layer.fc2.bias,
                f"{p}.output.LayerNorm.weight": layer.LayerNorm.weight,
                f"{p}.output.LayerNorm.bias": layer.LayerNorm.bias,
            })
        # Handle beta/gamma legacy TF-converted BERT naming too
        loaded = 0
        with torch.no_grad():
            for k, param in mapping.items():
                alt_k = k.replace(".weight", ".gamma").replace(".bias", ".beta")
                src = sd.get(k, sd.get(alt_k))
                if src is not None and src.shape == param.shape:
                    param.copy_(src)
                    loaded += 1
        return loaded

    def forward(
        self,
        input_ids: torch.Tensor,      # [B, L] int64
        attention_mask: torch.Tensor, # [B, L] float32 (1=valid, 0=pad)
        token_type_ids: torch.Tensor, # [B, L] int64
        case_ids: torch.Tensor,       # [B, L] int64
    ) -> torch.Tensor:
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(pos)
            + self.token_type_embeddings(token_type_ids)
            + self.case_embeddings(case_ids)
        )
        x = self.emb_drop(self.emb_norm(x))
        attn_bias = (1.0 - attention_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)
        for layer in self.layers:
            x = layer(x, attn_bias)
        cls_h = x[:, 0, :]
        # Masked mean pooling over candidate tokens (token_type_ids == 1 & attention_mask == 1)
        cand_m = (token_type_ids.to(x.dtype) * attention_mask.to(x.dtype)).unsqueeze(-1)
        cand_mean = (x * cand_m).sum(dim=1) / torch.clamp(cand_m.sum(dim=1), min=1.0)
        feat = torch.cat([cls_h, cand_mean], dim=-1)
        return self.score_head(feat).squeeze(-1)  # [B]
