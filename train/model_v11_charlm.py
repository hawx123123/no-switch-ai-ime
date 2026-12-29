# -*- coding: utf-8 -*-
"""FluxIME v11 Character-Level Chinese Causal LM (~58.3M params -> ~65 MB INT8+FP16 ONNX, 0 MB VRAM pure-CPU):
  - Vocabulary: 8,192 atomic single-character tokens (1 token = 1 Hanzi/punct, ZERO UTF-8 byte-splitting!)
  - Architecture: 12L x 640d, GQA (10Q / 2KV, head_dim=64), SwiGLU (1792), RoPE, RMSNorm, weight-tied LM head.
  - Unified Incremental ONNX Graph:
      Inputs : input_ids [B, T], start_pos [1], past_k [L, B, 2, P, 64], past_v [L, B, 2, P, 64]
      Outputs: logits [B, T, 8192], present_k [L, B, 2, P+T, 64], present_v [L, B, 2, P+T, 64]
    Supports BOTH 1-pass prefill/scoring (T=1..256) AND batched KV-cached Pinyin-DAG Beam Search (B=5, T=1, ~4ms/step!).
"""
from __future__ import annotations
import math
from dataclasses import asdict, dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class V11CharLMConfig:
    vocab_size: int = 8192
    d_model: int = 640
    n_layers: int = 12
    n_heads: int = 10
    n_kv_heads: int = 2
    d_ff: int = 1792
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_eps: float = 1e-6
    dropout: float = 0.0
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class CharLMAttention(nn.Module):
    def __init__(self, cfg: V11CharLMConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward_train(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, T, self.head_dim).reshape(B, self.n_heads, T, self.head_dim)
            v = v.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, T, self.head_dim).reshape(B, self.n_heads, T, self.head_dim)

        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(ctx)

    def forward_kv(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_k: torch.Tensor,  # [B, Hkv, P, Dh]
        past_v: torch.Tensor,  # [B, Hkv, P, Dh]
        causal_bias: torch.Tensor,  # [1, 1, T, P+T]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        nk = torch.cat([past_k, k], dim=2)
        nv = torch.cat([past_v, v], dim=2)
        S = nk.shape[2]

        if self.n_rep > 1:
            k_exp = nk.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, S, self.head_dim).reshape(B, self.n_heads, S, self.head_dim)
            v_exp = nv.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, S, self.head_dim).reshape(B, self.n_heads, S, self.head_dim)
        else:
            k_exp, v_exp = nk, nv

        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale + causal_bias
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v_exp)
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(ctx), nk, nv


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: V11CharLMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class CharLMBlock(nn.Module):
    def __init__(self, cfg: V11CharLMConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.attn = CharLMAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward_train(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn.forward_train(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_kv(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
        causal_bias: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, nk, nv = self.attn.forward_kv(self.norm1(x), cos, sin, past_k, past_v, causal_bias)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, nk, nv


class V11CharLM(nn.Module):
    def __init__(self, cfg: V11CharLMConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([CharLMBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight

        head_dim = cfg.d_model // cfg.n_heads
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(cfg.max_seq_len + 64, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos().unsqueeze(0).unsqueeze(0), persistent=False)  # [1,1,M,Dh]
        self.register_buffer("rope_sin", emb.sin().unsqueeze(0).unsqueeze(0), persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        x = self.emb(input_ids)
        cos = self.rope_cos[:, :, :T, :].to(dtype=x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(dtype=x.dtype)
        for layer in self.layers:
            x = layer.forward_train(x, cos, sin)
        return self.lm_head(self.norm(x))


class V11CharLMExportWrapper(nn.Module):
    """Unified incremental ONNX wrapper (supports BOTH prefill T>1 and KV-cached step T=1!)."""

    def __init__(self, model: V11CharLM):
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,  # [B, T]
        past_k: torch.Tensor,     # [L, B, Hkv, P, Dh]
        past_v: torch.Tensor,     # [L, B, Hkv, P, Dh]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = input_ids.shape
        P = past_k.shape[3]
        S = P + T

        x = self.model.emb(input_ids)
        # Dynamic slice of precomputed RoPE buffers using [P : P + T]
        pos_idx = torch.arange(T, device=input_ids.device, dtype=torch.long) + P
        cos = self.model.rope_cos.index_select(2, pos_idx).to(dtype=x.dtype)
        sin = self.model.rope_sin.index_select(2, pos_idx).to(dtype=x.dtype)

        # Build exact causal bias [1, 1, T, P+T]: query at (P + i) can attend to keys <= (P + i)
        q_pos = pos_idx.unsqueeze(1)  # [T, 1]
        k_pos = torch.arange(S, device=input_ids.device, dtype=torch.long).unsqueeze(0)  # [1, P+T]
        mask = (k_pos > q_pos).to(dtype=x.dtype)
        causal_bias = mask.unsqueeze(0).unsqueeze(0) * (-1e4)

        new_ks, new_vs = [], []
        for i, layer in enumerate(self.model.layers):
            x, nk, nv = layer.forward_kv(x, cos, sin, past_k[i], past_v[i], causal_bias)
            new_ks.append(nk)
            new_vs.append(nv)

        logits = self.model.lm_head(self.model.norm(x))
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)
