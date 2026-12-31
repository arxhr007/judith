"""UltraBERT encoder (dmis-lab/UltraBERT-*, arXiv 2610.15028, Apache-2.0), written from its published configuration, so
that loading a model never runs downloaded code.

Pre-norm Transformer: RMSNorm, rotary positions with one base for local and one for global layers, SwiGLU, no biases.
Two of every three layers see a window of positions to each side, every third layer sees everything the mask allows.
Called like Hugging Face's ModernBertModel: input_ids, attention_mask={"full_attention", "sliding_attention"},
position_ids; returns an object with last_hidden_state. For long texts attention_mask can be a LongMasks instead: same
result, but the window layers compute only each token's window and no length x length mask is made.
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


class LongMasks:
    """What each token may see when a long text follows the question blocks.

    rule [batch, h, h]: who may see whom among the first h tokens of each row (the question blocks, whose positions
    repeat). From there on the text runs with consecutive positions, and all of it sees itself and the blocks.
    length [batch]: tokens per row, padding follows. window: positions a window layer sees to each side."""

    def __init__(self, rule, position_ids, length, window, chunk=256):
        n, h, dev = position_ids.shape[1], rule.shape[1], rule.device
        self.h, self.length, self.window, self.chunk = h, [int(x) for x in length], window, chunk
        real = torch.arange(n, device=dev)[None] < length[:, None]
        top = real[:, None, :].repeat(1, h, 1)
        top[:, :, :h] &= rule
        self.top_full = top[:, None]                       # global layers: the blocks' own rows, the text needs no mask
        # window layers, first part: the blocks and the `window` tokens after them, which can still see blocks
        a = self.a = min(n, h + window)
        e = self.e = min(n, a + window)
        near = (position_ids[:, :a, None] - position_ids[:, None, :e]).abs() <= window
        near &= real[:, None, :e]
        near[:, :h, :h] &= rule
        i = torch.arange(a, device=dev)
        near[:, i, i] = True                               # padding needs something to look at
        self.top_near = near[:, None]
        # the rest in chunks; the keys of a chunk reach `window` further on each side
        self.m = m = -(-(n - a) // chunk)
        if m:
            q, k = torch.arange(chunk, device=dev)[:, None], torch.arange(chunk + 2 * window, device=dev)[None] - window
            at = a + torch.arange(m, device=dev)[:, None] * chunk + k
            band = ((k - q).abs() <= window)[None, None] & (at[None] < length[:, None, None])[:, :, None, :]
            self.band = (band | (k == q)[None, None]).flatten(0, 1)[:, None]

    def full(self, q, k, v):
        """Attention of a global layer. q, k, v: [batch, heads, n, d]."""
        out = [F.scaled_dot_product_attention(q[:, :, :self.h], k, v, attn_mask=self.top_full)]
        rows = [F.scaled_dot_product_attention(q[i:i + 1, :, self.h:], k[i:i + 1, :, :t], v[i:i + 1, :, :t])
                for i, t in enumerate(self.length)]
        return torch.cat(out + [torch.cat(rows)], 2)

    def near(self, q, k, v):
        """Attention of a window layer."""
        (b, heads, n, d), a, c, m, w = q.shape, self.a, self.chunk, self.m, self.window
        top = F.scaled_dot_product_attention(q[:, :, :a], k[:, :, :self.e], v[:, :, :self.e], attn_mask=self.top_near)
        if not m:
            return top
        pad = a + m * c - n

        def windows(x):
            x = F.pad(x[:, :, a - w:], (0, 0, 0, pad + w)).unfold(2, c + 2 * w, c)          # [b, heads, m, d, c + 2w]
            return x.permute(0, 2, 1, 4, 3).flatten(0, 1)

        q = F.pad(q[:, :, a:], (0, 0, 0, pad)).reshape(b, heads, m, c, d).transpose(1, 2).flatten(0, 1)
        y = F.scaled_dot_product_attention(q, windows(k), windows(v), attn_mask=self.band)
        y = y.reshape(b, m, heads, c, d).transpose(1, 2).reshape(b, heads, m * c, d)[:, :, :n - a]
        return torch.cat((top, y), 2)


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
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if isinstance(mask, LongMasks):
            y = mask.near(q, k, v) if self.window else mask.full(q, k, v)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.o_proj(y.transpose(1, 2).reshape(b, n, self.heads * self.head_dim))
        y = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))


def _joined(*weights):
    w = torch.cat(weights)
    m = nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
    m.weight = nn.Parameter(w, requires_grad=False)
    return m


class FusedNorm(nn.Module):
    """RMSNorm in fewer steps: x / sqrt(|x|^2 + d eps) * (sqrt(d) weight), worked out in float32."""

    def __init__(self, norm):
        super().__init__()
        d = len(norm.weight)
        self.weight = nn.Parameter(norm.weight.detach() * d ** 0.5, requires_grad=False)
        self.register_buffer("least", self.weight.new_tensor((norm.eps * d) ** 0.5))

    def forward(self, x):
        size = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
        return (x / torch.hypot(size, self.least)).mul_(self.weight).to(x.dtype)


class FusedLayer(nn.Module):
    """A Layer with half as many steps for the GPU, the same mathematics: q, k and v in one multiplication, q and k turned
    together as complex numbers (their rows are reordered so that the two halves of a pair are neighbours), gate and
    up in one."""

    def __init__(self, layer):
        super().__init__()
        self.window, self.base, self.heads, self.head_dim = layer.window, layer.base, layer.heads, layer.head_dim
        i = torch.arange(self.heads * self.head_dim, device=layer.q_proj.weight.device)
        i = i.view(self.heads, 2, -1).transpose(1, 2).reshape(-1)
        self.qkv = _joined(layer.q_proj.weight[i], layer.k_proj.weight[i], layer.v_proj.weight)
        self.gate_up = _joined(layer.gate_proj.weight, layer.up_proj.weight)
        self.o_proj, self.down_proj = layer.o_proj, layer.down_proj
        self.input_layernorm = FusedNorm(layer.input_layernorm)
        self.post_attention_layernorm = FusedNorm(layer.post_attention_layernorm)

    def forward(self, x, mask, turn):
        b, n, _ = x.shape
        qkv = self.qkv(self.input_layernorm(x)).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        qk = torch.view_as_complex(qkv[:2].float().reshape(2, b, self.heads, n, -1, 2)) * turn
        (q, k), v = torch.view_as_real(qk).flatten(-2).to(x.dtype), qkv[2]
        if isinstance(mask, LongMasks):
            y = mask.near(q, k, v) if self.window else mask.full(q, k, v)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.o_proj(y.transpose(1, 2).reshape(b, n, -1))
        gate, up = self.gate_up(self.post_attention_layernorm(x)).chunk(2, -1)
        return x + self.down_proj(F.silu(gate) * up)


class UltraEncoder(nn.Module):
    fused = False

    def __init__(self, cfg):
        super().__init__()
        c = self.config = SimpleNamespace(**cfg)
        if c.hidden_act != "silu" or c.attention_bias or c.mlp_bias or c.num_key_value_heads != c.num_attention_heads:
            raise ValueError("this encoder configuration is not supported")
        c.sliding_window = max(w for w in c.attention_windows if w)
        self.embeddings = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(Layer(c, i) for i in range(c.num_hidden_layers))
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)

    @torch.no_grad()
    def fuse(self):
        """Replace the layers by FusedLayers, one after the other. For the GPU, where every step costs time to start; the
        CPU gains nothing, and the ONNX export needs the plain layers."""
        for i in range(len(self.layers)):
            self.layers[i] = FusedLayer(self.layers[i])
        self.norm, self.fused = FusedNorm(self.norm), True

    def forward(self, input_ids, attention_mask, position_ids):
        x, rope = self.embeddings(input_ids), {}
        if torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        d = self.config.head_dim
        for base in sorted({layer.base for layer in self.layers}):
            inv = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32, device=x.device) / d))
            with torch.autocast(x.device.type, enabled=False):
                a = position_ids[:, :, None].float() * inv
                if self.fused:
                    rope[base] = (torch.polar(torch.ones_like(a), a)[None, :, None],)
                    continue
                a = torch.cat((a, a), -1)[:, None]
                rope[base] = a.cos().to(x.dtype), a.sin().to(x.dtype)
        if self.fused and not isinstance(attention_mask, LongMasks):       # once instead of in every layer
            attention_mask = {k: torch.zeros(v.shape, dtype=x.dtype, device=v.device).masked_fill_(~v, float("-inf"))
                              for k, v in attention_mask.items()}
        for layer in self.layers:
            mask = attention_mask
            if not isinstance(mask, LongMasks):
                mask = mask["sliding_attention" if layer.window else "full_attention"]
            x = layer(x, mask, *rope[layer.base])
        return SimpleNamespace(last_hidden_state=self.norm(x))
