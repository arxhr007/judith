"""UltraBERT encoder (dmis-lab/UltraBERT-*, arXiv 2610.15028, Apache-2.0), written from its published configuration, so
that loading a model never runs downloaded code.

Pre-norm Transformer: RMSNorm, rotary positions with one base for local and one for global layers, SwiGLU, no biases.
Two of every three layers see a window of positions to each side, every third layer sees everything the mask allows.
Called like Hugging Face's ModernBertModel: input_ids, attention_mask={"full_attention", "sliding_attention"},
position_ids; returns an object with last_hidden_state.
"""
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        y = x.float()
        y = y / torch.sqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight.to(x.dtype) * y.to(x.dtype)


def _rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class Layer(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        d, inner = c.hidden_size, c.num_attention_heads * c.head_dim
        self.window, self.base = c.attention_windows[i], c.rope_theta[i]
        self.heads, self.head_dim = c.num_attention_heads, c.head_dim
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(d, inner, bias=False) for _ in range(3))
        self.o_proj = nn.Linear(inner, d, bias=False)
        self.gate_proj, self.up_proj = (nn.Linear(d, c.intermediate_size, bias=False) for _ in range(2))
        self.down_proj = nn.Linear(c.intermediate_size, d, bias=False)
        self.input_layernorm = RMSNorm(d, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(d, c.rms_norm_eps)

    def forward(self, x, mask, cos, sin):
        b, n, _ = x.shape
        y = self.input_layernorm(x)
        q, k, v = (f(y).view(b, n, self.heads, self.head_dim).transpose(1, 2)
                   for f in (self.q_proj, self.k_proj, self.v_proj))
        y = F.scaled_dot_product_attention(_rotate(q, cos, sin), _rotate(k, cos, sin), v, attn_mask=mask)
        x = x + self.o_proj(y.transpose(1, 2).reshape(b, n, self.heads * self.head_dim))
        y = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))


class UltraEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = self.config = SimpleNamespace(**cfg)
        if c.hidden_act != "silu" or c.attention_bias or c.mlp_bias or c.num_key_value_heads != c.num_attention_heads:
            raise ValueError("this encoder configuration is not supported")
        c.sliding_window = max(w for w in c.attention_windows if w)
        self.embeddings = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(Layer(c, i) for i in range(c.num_hidden_layers))
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)

    def forward(self, input_ids, attention_mask, position_ids):
        x, rope = self.embeddings(input_ids), {}
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        d = self.config.head_dim
        for base in sorted({layer.base for layer in self.layers}):
            inv = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32, device=x.device) / d))
            with torch.autocast(x.device.type, enabled=False):
                a = position_ids[:, :, None].float() * inv
                a = torch.cat((a, a), -1)[:, None]
                rope[base] = a.cos().to(x.dtype), a.sin().to(x.dtype)
        for layer in self.layers:
            mask = attention_mask["sliding_attention" if layer.window else "full_attention"]
            x = layer(x, mask, *rope[layer.base])
        return SimpleNamespace(last_hidden_state=self.norm(x))
