# -*- coding: utf-8 -*-
"""v9 Asymmetric Pretrained-Encoder + Shallow-Decoder IME (~95M-155M params, 0 MB VRAM pure-CPU):
  - Encoder: Pruned-vocab Qwen2.5-0.5B first K layers (4L / 6L / 8L, 896d, GQA 14Q/2KV, SwiGLU 4864, RoPE, RMSNorm)
             with causal mask REMOVED (Bidirectional PrefixLM unmasking so <ctx>, <py>, and <rime_draft> attend mutually!).
  - Bridge:  Linear(896 -> 512) + LayerNorm(512)
  - Decoder: Ultra-light 2L or 3L x 512d Cased Hybrid Seq2Seq Decoder (reuses v8's 13,772-vocab DecoderTokenizer
             and can warm-start directly from ckpt_v8_prod decoder weights!).
  - Clean ONNX export: EncoderExportWrapper (runs ONCE per sentence, precomputes decoder cross K/V) +
                       DecoderStepExportWrapper (1-step incremental KV cache, <25 MB INT8 streamed per step!).
"""
from __future__ import annotations
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.model_seq2seq import DecoderLayer


@dataclass
class V9AsymConfig:
    # Pruned Qwen2.5-0.5B Encoder config (Audit-Revised Slim v9: 6L native GQA, 18k span-aware vocab)
    enc_vocab_size: int = 18000
    enc_d_model: int = 896
    enc_n_heads: int = 14
    enc_n_kv_heads: int = 2
    enc_d_ff: int = 4864
    enc_layers: int = 6
    enc_rms_eps: float = 1e-6
    enc_rope_theta: float = 1000000.0
    max_src_len: int = 320  # Span-aware: char-level [RAW] + BPE [CTX]/[DRAFT]
    enc_pad_id: int = 0

    # Lightweight Shallow Decoder config (compatible with v8 13,772-vocab Cased Hybrid Decoder!)
    dec_vocab_size: int = 13772
    dec_d_model: int = 512
    dec_n_heads: int = 8
    dec_d_ff: int = 2048
    dec_layers: int = 2
    max_tgt_len: int = 192
    dropout: float = 0.05
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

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
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class Qwen2BidirectionalAttention(nn.Module):
    """Exact Qwen2.5 GQA Attention (14 Q heads, 2 KV heads, QKV biases, RoPE) WITHOUT causal mask (Bidirectional Encoder)."""

    def __init__(self, cfg: V9AsymConfig):
        super().__init__()
        self.n_heads = cfg.enc_n_heads
        self.n_kv_heads = cfg.enc_n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = cfg.enc_d_model // cfg.enc_n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(cfg.enc_d_model, self.n_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(cfg.enc_d_model, self.n_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(cfg.enc_d_model, self.n_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.enc_d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,  # [1, 1, S, Dh]
        sin: torch.Tensor,  # [1, 1, S, Dh]
        src_bias: torch.Tensor,  # [B, 1, 1, S]
    ) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        # Repeat KV heads for GQA (clean ONNX-exportable repeat_interleave via expand+reshape)
        if self.n_rep > 1:
            k = k.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, S, self.head_dim).reshape(B, self.n_heads, S, self.head_dim)
            v = v.unsqueeze(2).expand(B, self.n_kv_heads, self.n_rep, S, self.head_dim).reshape(B, self.n_heads, S, self.head_dim)

        if not torch.onnx.is_in_onnx_export() and q.is_cuda:
            dp = self.drop.p if self.training else 0.0
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=src_bias, dropout_p=dp)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + src_bias
            probs = self.drop(F.softmax(scores, dim=-1))
            ctx = torch.matmul(probs, v)

        ctx = ctx.transpose(1, 2).contiguous().view(B, S, self.n_heads * self.head_dim)
        return self.o_proj(ctx)


class Qwen2SwiGLUMLP(nn.Module):
    def __init__(self, cfg: V9AsymConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.enc_d_model, cfg.enc_d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.enc_d_model, cfg.enc_d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.enc_d_ff, cfg.enc_d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2EncoderBlock(nn.Module):
    def __init__(self, cfg: V9AsymConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.enc_d_model, eps=cfg.enc_rms_eps)
        self.self_attn = Qwen2BidirectionalAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.enc_d_model, eps=cfg.enc_rms_eps)
        self.mlp = Qwen2SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, src_bias: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, src_bias)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class V9AsymIME(nn.Module):
    """Pretrained Qwen2.5-0.5B Pruned Bidirectional Encoder + Ultra-Fast Shallow 2-3L 512d Decoder."""

    def __init__(self, cfg: V9AsymConfig):
        super().__init__()
        self.cfg = cfg

        # Encoder (Qwen2.5-0.5B exact layout)
        self.enc_emb = nn.Embedding(cfg.enc_vocab_size, cfg.enc_d_model, padding_idx=cfg.enc_pad_id)
        self.enc_layers = nn.ModuleList([Qwen2EncoderBlock(cfg) for _ in range(cfg.enc_layers)])
        self.enc_norm = RMSNorm(cfg.enc_d_model, eps=cfg.enc_rms_eps)

        # Precompute RoPE cos/sin table up to max_src_len (registered as buffers -> zero runtime trig ops in ONNX!)
        head_dim = cfg.enc_d_model // cfg.enc_n_heads
        inv_freq = 1.0 / (cfg.enc_rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(cfg.max_src_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos().unsqueeze(0).unsqueeze(0), persistent=False)  # [1,1,M,Dh]
        self.register_buffer("rope_sin", emb.sin().unsqueeze(0).unsqueeze(0), persistent=False)

        # Bridge: 896d -> 512d
        self.bridge = nn.Sequential(
            nn.Linear(cfg.enc_d_model, cfg.dec_d_model),
            nn.LayerNorm(cfg.dec_d_model),
        )

        # Shallow Decoder (exact v8 compatible layout!)
        self.dec_emb = nn.Embedding(cfg.dec_vocab_size, cfg.dec_d_model, padding_idx=cfg.pad_id)
        self.dec_pos = nn.Embedding(cfg.max_tgt_len, cfg.dec_d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.dec_layers = nn.ModuleList(
            [DecoderLayer(cfg.dec_d_model, cfg.dec_n_heads, cfg.dec_d_ff, cfg.dropout) for _ in range(cfg.dec_layers)]
        )
        self.dec_norm = nn.LayerNorm(cfg.dec_d_model)
        self.lm_head = nn.Linear(cfg.dec_d_model, cfg.dec_vocab_size, bias=False)
        self.lm_head.weight = self.dec_emb.weight

    def load_qwen25_encoder_weights(self, safetensors_path: Path, kept_token_ids: List[int]) -> Dict[str, int]:
        """Slice real Qwen2.5-0.5B pretrained weights cleanly into the pruned bidirectional encoder!"""
        from safetensors.torch import load_file
        sd = load_file(str(safetensors_path), device="cpu")
        loaded = 0
        with torch.no_grad():
            # Slice embedding table (index 0 = pad -> zeros; remaining = kept_token_ids)
            emb_w = sd["model.embed_tokens.weight"].float()
            assert len(kept_token_ids) <= self.cfg.enc_vocab_size
            idx_t = torch.tensor(kept_token_ids, dtype=torch.long)
            self.enc_emb.weight[: len(kept_token_ids)].copy_(emb_w[idx_t])
            self.enc_emb.weight[self.cfg.enc_pad_id].zero_()
            loaded += 1

            for li in range(self.cfg.enc_layers):
                blk = self.enc_layers[li]
                p = f"model.layers.{li}"
                blk.input_layernorm.weight.copy_(sd[f"{p}.input_layernorm.weight"].float())
                blk.post_attention_layernorm.weight.copy_(sd[f"{p}.post_attention_layernorm.weight"].float())
                for proj in ("q_proj", "k_proj", "v_proj"):
                    getattr(blk.self_attn, proj).weight.copy_(sd[f"{p}.self_attn.{proj}.weight"].float())
                    getattr(blk.self_attn, proj).bias.copy_(sd[f"{p}.self_attn.{proj}.bias"].float())
                blk.self_attn.o_proj.weight.copy_(sd[f"{p}.self_attn.o_proj.weight"].float())
                for mlp_p in ("gate_proj", "up_proj", "down_proj"):
                    getattr(blk.mlp, mlp_p).weight.copy_(sd[f"{p}.mlp.{mlp_p}.weight"].float())
                loaded += 12

            self.enc_norm.weight.copy_(sd["model.norm.weight"].float())
            loaded += 1
        return {"loaded_tensors": loaded, "enc_layers": self.cfg.enc_layers, "vocab_kept": len(kept_token_ids)}

    def load_v8_decoder_warmstart(self, v8_ckpt_path: Path) -> int:
        """Warm-start decoder embeddings + first min(v8_L, v9_L) decoder layers from ckpt_v8_prod/best_model.pt!"""
        ck = torch.load(v8_ckpt_path, map_location="cpu")
        st = ck["model_state"]
        copied = 0
        with torch.no_grad():
            for name in ("dec_emb.weight", "dec_pos.weight", "dec_norm.weight", "dec_norm.bias"):
                if name in st and self.state_dict()[name].shape == st[name].shape:
                    self.state_dict()[name].copy_(st[name])
                    copied += 1
            for li in range(min(2, self.cfg.dec_layers)):
                prefix = f"dec_layers.{li}."
                for k, v in st.items():
                    if k.startswith(prefix) and k in self.state_dict() and self.state_dict()[k].shape == v.shape:
                        self.state_dict()[k].copy_(v)
                        copied += 1
            self.lm_head.weight = self.dec_emb.weight
        return copied

    def encode(self, src_ids: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        B, S = src_ids.shape
        x = self.enc_emb(src_ids)
        cos = self.rope_cos[:, :, :S, :].to(dtype=x.dtype)
        sin = self.rope_sin[:, :, :S, :].to(dtype=x.dtype)
        src_bias = (1.0 - src_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)
        for layer in self.enc_layers:
            x = layer(x, cos, sin, src_bias)
        x = self.enc_norm(x)
        return self.bridge(x)

    def forward(self, src_ids: torch.Tensor, src_mask: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        memory = self.encode(src_ids, src_mask)
        B, T = tgt_in_ids.shape
        pos = torch.arange(T, device=tgt_in_ids.device).unsqueeze(0)
        x = self.emb_drop(self.dec_emb(tgt_in_ids) * math.sqrt(self.cfg.dec_d_model) + self.dec_pos(pos))
        causal = torch.triu(torch.ones((T, T), device=tgt_in_ids.device, dtype=x.dtype), diagonal=1)
        causal_bias = causal.unsqueeze(0).unsqueeze(0) * (-1e4)
        src_bias = (1.0 - src_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * (-1e4)
        for layer in self.dec_layers:
            x = layer(x, memory, causal_bias, src_bias)
        x = self.dec_norm(x)
        return self.lm_head(x)


class V9EncoderExportWrapper(nn.Module):
    def __init__(self, model: V9AsymIME):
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


class V9DecoderStepExportWrapper(nn.Module):
    def __init__(self, model: V9AsymIME):
        super().__init__()
        self.model = model
        self.scale_emb = math.sqrt(model.cfg.dec_d_model)

    def forward(
        self,
        tgt_id: torch.Tensor,      # [B, 1]
        step_pos: torch.Tensor,    # [1]
        src_mask: torch.Tensor,    # [B, S]
        cross_k: torch.Tensor,     # [L, B, H, S, Dh]
        cross_v: torch.Tensor,     # [L, B, H, S, Dh]
        past_k: torch.Tensor,      # [L, B, H, P, Dh]
        past_v: torch.Tensor,      # [L, B, H, P, Dh]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.model.dec_emb(tgt_id) * self.scale_emb + self.model.dec_pos(step_pos).unsqueeze(0)
        src_bias = (1.0 - src_mask).unsqueeze(1).unsqueeze(2) * (-1e4)
        new_ks, new_vs = [], []
        for i, layer in enumerate(self.model.dec_layers):
            x, nk, nv = layer.forward_step(x, past_k[i], past_v[i], cross_k[i], cross_v[i], src_bias)
            new_ks.append(nk)
            new_vs.append(nv)
        logits = self.model.lm_head(self.model.dec_norm(x)).squeeze(1)
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)
