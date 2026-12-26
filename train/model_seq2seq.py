# -*- coding: utf-8 -*-
"""Model A: Asymmetric 6L-Encoder + 4L-Decoder x 256d Cased Seq2Seq Transformer (~13.7M params, ~55MB FP32 ONNX).
Designed specifically for:
1. Fast BF16/FP16 parallel teacher-forcing training on cloud RTX 3090/4090.
2. Clean, zero-hack ONNX export with precomputed cross-attention K/V + incremental self-attention KV cache.
3. Sub-100ms CPU Beam-5 decoding on AVX2 (no-VNNI) Windows desktops.
"""
from __future__ import annotations
import math
from dataclasses import asdict, dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Seq2SeqConfig:
    enc_vocab_size: int
    dec_vocab_size: int
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024
    enc_layers: int = 6
    dec_layers: int = 4
    dropout: float = 0.1
    max_src_len: int = 256
    max_tgt_len: int = 192
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    def to_dict(self):
        return asdict(self)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def project_kv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
        pre_k: torch.Tensor | None = None,
        pre_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, _ = q_in.shape
        q = self.q_proj(q_in).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        if pre_k is not None and pre_v is not None:
            k, v = pre_k, pre_v
        else:
            src = q_in if kv_in is None else kv_in
            k, v = self.project_kv(src)

        if not torch.onnx.is_in_onnx_export() and q.is_cuda:
            # Fast Flash/Memory-Efficient SDPA on cloud GPU (~1.7x faster + 50% less VRAM!)
            dp = self.drop.p if self.training else 0.0
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=dp)
            ctx = ctx.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
            return self.o_proj(ctx)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias
        probs = F.softmax(scores, dim=-1)
        probs = self.drop(probs)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        return self.o_proj(ctx)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_bias: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.self_attn(self.norm1(x), attn_bias=src_bias))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        causal_bias: torch.Tensor,
        src_bias: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.drop(self.self_attn(self.norm1(x), attn_bias=causal_bias))
        x = x + self.drop(self.cross_attn(self.norm2(x), kv_in=memory, attn_bias=src_bias))
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x

    def forward_step(
        self,
        x: torch.Tensor,  # [B, 1, D]
        past_k: torch.Tensor,  # [B, H, P, Dh]
        past_v: torch.Tensor,  # [B, H, P, Dh]
        cross_k: torch.Tensor,  # [B, H, S, Dh]
        cross_v: torch.Tensor,  # [B, H, S, Dh]
        src_bias: torch.Tensor,  # [B, 1, 1, S]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = self.norm1(x)
        cur_k, cur_v = self.self_attn.project_kv(h1)
        new_k = torch.cat([past_k, cur_k], dim=2)
        new_v = torch.cat([past_v, cur_v], dim=2)
        x = x + self.self_attn(h1, pre_k=new_k, pre_v=new_v)
        x = x + self.cross_attn(self.norm2(x), pre_k=cross_k, pre_v=cross_v, attn_bias=src_bias)
        x = x + self.ffn(self.norm3(x))
        return x, new_k, new_v


class Seq2SeqIME(nn.Module):
    def __init__(self, cfg: Seq2SeqConfig):
        super().__init__()
        self.cfg = cfg
        self.enc_emb = nn.Embedding(cfg.enc_vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.enc_pos = nn.Embedding(cfg.max_src_len, cfg.d_model)
        self.dec_emb = nn.Embedding(cfg.dec_vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.dec_pos = nn.Embedding(cfg.max_tgt_len, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.enc_layers = nn.ModuleList(
            [EncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.enc_layers)]
        )
        self.enc_norm = nn.LayerNorm(cfg.d_model)

        self.dec_layers = nn.ModuleList(
            [DecoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout) for _ in range(cfg.dec_layers)]
        )
        self.dec_norm = nn.LayerNorm(cfg.d_model)

        # Tied output projection (saves 2.9M params & improves rare-char recall!)
        self.lm_head = nn.Linear(cfg.d_model, cfg.dec_vocab_size, bias=False)
        self.lm_head.weight = self.dec_emb.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    nn.init.zeros_(m.weight[m.padding_idx])
        # Re-tie after init
        self.lm_head.weight = self.dec_emb.weight

    def encode(self, src_ids: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        """src_mask: float32 [B, S] where 1.0 = valid token, 0.0 = pad."""
        B, S = src_ids.shape
        pos = torch.arange(S, device=src_ids.device).unsqueeze(0)
        x = self.emb_drop(self.enc_emb(src_ids) * math.sqrt(self.cfg.d_model) + self.enc_pos(pos))
        src_bias = (1.0 - src_mask).unsqueeze(1).unsqueeze(2) * (-1e4)
        for layer in self.enc_layers:
            x = layer(x, src_bias)
        return self.enc_norm(x)

    def forward(self, src_ids: torch.Tensor, src_mask: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        memory = self.encode(src_ids, src_mask)
        B, T = tgt_in_ids.shape
        pos = torch.arange(T, device=tgt_in_ids.device).unsqueeze(0)
        x = self.emb_drop(self.dec_emb(tgt_in_ids) * math.sqrt(self.cfg.d_model) + self.dec_pos(pos))

        causal = torch.triu(torch.ones((T, T), device=tgt_in_ids.device, dtype=x.dtype), diagonal=1)
        causal_bias = causal.unsqueeze(0).unsqueeze(0) * (-1e4)
        src_bias = (1.0 - src_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)

        for layer in self.dec_layers:
            x = layer(x, memory, causal_bias, src_bias)
        x = self.dec_norm(x)
        return self.lm_head(x)


class EncoderExportWrapper(nn.Module):
    """Exports Encoder + precomputed cross-attention K/V for all decoder layers."""

    def __init__(self, model: Seq2SeqIME):
        super().__init__()
        self.model = model

    def forward(self, src_ids: torch.Tensor, src_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mem = self.model.encode(src_ids, src_mask)
        ks, vs = [], []
        for layer in self.model.dec_layers:
            k, v = layer.cross_attn.project_kv(mem)
            ks.append(k)
            vs.append(v)
        return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


class DecoderStepExportWrapper(nn.Module):
    """Exports 1-step incremental Decoder with explicit KV cache tensors."""

    def __init__(self, model: Seq2SeqIME):
        super().__init__()
        self.model = model
        self.scale_emb = math.sqrt(model.cfg.d_model)

    def forward(
        self,
        tgt_id: torch.Tensor,      # [B, 1] int64
        step_pos: torch.Tensor,    # [1] int64
        src_mask: torch.Tensor,    # [B, S] float32 (1=valid, 0=pad)
        cross_k: torch.Tensor,     # [L, B, H, S, Dh]
        cross_v: torch.Tensor,     # [L, B, H, S, Dh]
        past_k: torch.Tensor,      # [L, B, H, P, Dh]
        past_v: torch.Tensor,      # [L, B, H, P, Dh]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.model.dec_emb(tgt_id) * self.scale_emb + self.model.dec_pos(step_pos).unsqueeze(0)
        src_bias = (1.0 - src_mask).unsqueeze(1).unsqueeze(2) * (-1e4)

        new_ks, new_vs = [], []
        for idx, layer in enumerate(self.model.dec_layers):
            x, nk, nv = layer.forward_step(
                x,
                past_k[idx],
                past_v[idx],
                cross_k[idx],
                cross_v[idx],
                src_bias,
            )
            new_ks.append(nk)
            new_vs.append(nv)

        x = self.model.dec_norm(x)
        logits = self.model.lm_head(x).squeeze(1)  # [B, V]
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)
