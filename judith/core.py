"""Judith inference: typed decisions (choice, yes/no, score) over a text or JSON state in one encoder pass.

Questions use the same format as Laya's `system_one`, so code written for Laya can switch with no rewrite:
    choice: {"type": "choice", "instructions": "...", "criteria": {"optA": "description or ''", ...}}
    noul:   {"type": "noul",   "instructions": "...", "criteria": {"false": "...", "true": "..."}}  (criteria optional)
    score:  {"type": "score",  "instructions": "...", "criteria": ["level 0", "level 1", ...]}
"""
import contextlib
import json
import os
import threading

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .layout import TYPE, Base, _lsm, _options, _softmax, batch_layout, split_logits, split_vectors  # noqa: F401


class _Packed(nn.Module):
    def __init__(self, enc_config):
        super().__init__()
        self.enc = AutoModel.from_config(enc_config, dtype=torch.float32)
        d = enc_config.hidden_size
        self.type_emb = nn.Embedding(3, d)
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))


class _Marked(nn.Module):
    """Format 2: an option's score = cosine(option marker + question marker, mean of the state) / tau + MLP(marker)."""

    def __init__(self, enc, d, proj):
        super().__init__()
        self.enc, self.norm = enc, nn.LayerNorm(d)
        self.w_o, self.w_q, self.w_p = nn.Linear(d, proj), nn.Linear(d, proj), nn.Linear(d, proj)
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.cls_mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(2 * d, 1))


LONG = 1500      # text tokens from which encoder.LongMasks is faster than full masks


def masks(pos, opt, qs, length, window, long=False):
    """The attention masks of layout.encoder_inputs, worked out on the model's device: (global, window), or for long
    texts one encoder.LongMasks if the encoder knows it (long=True)."""
    n = pos.shape[1]
    h = int((qs >= 0).any(0).nonzero()[-1]) + 1
    q, o, p = qs[:, :h].short(), opt[:, :h], pos.short() if n < 32_000 else pos
    qa, qb, oa, ob = q[:, :, None], q[:, None, :], o[:, :, None], o[:, None, :]
    rule = (qa < 0) | (qb < 0) | ((qa == qb) & ((oa == 0) | (ob == 0) | (oa == ob)))
    if long and n - h >= LONG:
        from .encoder import LongMasks
        return LongMasks(rule, pos, length, window)
    full = (torch.arange(n, device=pos.device)[None] < length[:, None])[:, None, :].repeat(1, n, 1)
    full[:, :h, :h] &= rule
    near = (p[:, :, None] - p[:, None, :]).abs_() <= window
    near &= full
    return full[:, None], near[:, None]


class Judith(Base):
    """A loaded Judith model (PyTorch). Create it with `judith.load(path_or_model_id)`."""

    def __init__(self, path: str, device: str = None, quantize: bool = False, cpu_bf16: bool = False):
        self._init_common(json.load(open(os.path.join(path, "judith.json"), encoding="utf8")))
        self.path = path
        if quantize:
            raise ValueError("8-bit weights are not offered with PyTorch: load a lite model, such as arxhr007/judith-v2-lite")
        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cpu_bf16 = cpu_bf16  # bfloat16 on CPU: faster only on CPUs with native bfloat16 support
        cuda = self.device.startswith("cuda")
        self._half = torch.float16 if cuda else torch.bfloat16 if cpu_bf16 else None
        self._exact = threading.Lock()
        self.tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"))
        raw = json.load(open(os.path.join(path, "encoder", "config.json"), encoding="utf8"))
        ultra = self.format == 2 and raw.get("model_type") == "ultrabert"
        with torch.device("meta") if ultra else contextlib.nullcontext():       # no memory or time for random weights
            if self.format == 1:
                enc_cfg = AutoConfig.from_pretrained(os.path.join(path, "encoder"))
                model = _Packed(enc_cfg)
            else:
                if ultra:
                    from .encoder import UltraEncoder
                    enc = UltraEncoder(raw)
                else:
                    enc = AutoConfig.from_pretrained(os.path.join(path, "encoder"))
                    enc = AutoModel.from_config(enc, dtype=torch.float32)
                enc_cfg = enc.config
                model = _Marked(enc, enc_cfg.hidden_size, self.cfg["projection"])
        # The encoder's linear layers run in half precision (autocast), so their weights are kept that way: converting
        # them at every call costs as much time as a quarter of a short text. Everything else stays float32.
        half = {f"{n}.{k}" for n, x in model.named_modules() if n.startswith("enc.") and isinstance(x, nn.Linear)
                for k in ("weight", "bias")} if self._half else ()
        from safetensors.torch import load_file
        state = load_file(os.path.join(path, "model.safetensors"), device=self.device)
        for k in list(state):       # one after the other and always a copy: a tensor of the file keeps the whole file mapped
            state[k] = state[k].to(self._half if k in half else torch.float32, copy=True)
        model.load_state_dict(state, assign=True)
        self.model = model.eval().to(self.device)
        if ultra and cuda:
            enc.fuse()
        self._window = getattr(enc_cfg, "sliding_window", None) or enc_cfg.local_attention // 2

    @torch.no_grad()
    def _forward(self, built, types, vectors=None):
        """Logits per text, question and option. vectors: a list that gets, per text and question, the encoder's vectors
        of the text, the question and its options (format 2)."""
        dev = self.device
        ids, pos, opt, qs, length = (torch.from_numpy(x).to(dev) for x in batch_layout(built, self.tok.pad_token_id))
        m = self.model
        mask = masks(pos, opt, qs, length, self._window, long=type(m.enc).__name__ == "UltraEncoder")
        if isinstance(mask, tuple):
            mask = {"full_attention": mask[0], "sliding_attention": mask[1]}
        cuda = dev.startswith("cuda")

        def encode(half):   # float16 is closer to full precision than bfloat16; the readout below is always float32
            with torch.autocast("cuda" if cuda else "cpu", dtype=self._half, enabled=half):
                return m.enc(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state.float()
        h = encode(self._half is not None)
        if cuda and not torch.isfinite(h).all():    # a value beyond float16's range: once more in float32
            linear = [x for x in m.enc.modules() if isinstance(x, nn.Linear)]
            with self._exact:                       # calls from other threads work with weights of either kind
                for x in linear:
                    x.float()
                h = encode(False)
                for x in linear:
                    x.to(self._half)
        if self.format == 1:
            pooled, owner = [], []
            for b, (x, ty) in enumerate(zip(built, types)):
                for d_spans, t in zip(x[1], ty):
                    for a, e in d_spans:
                        pooled.append(h[b, a:e].mean(0))
                        owner.append(t)
            reps = torch.stack(pooled) + m.type_emb(torch.tensor(owner, device=dev))
            return split_logits(m.scorer(reps).squeeze(-1).cpu().numpy(), built)
        # all options of all questions of all texts at once: which text, which marker, which question
        q_rows = [(b, a) for b, x in enumerate(built) for a in x[4]]
        o_rows = [(b, a) for b, x in enumerate(built) for spans in x[1] for a, _ in spans]
        sizes = [len(spans) for x in built for spans in x[1]]
        (qb, qa), (ob, oa) = (torch.from_numpy(np.array(x).T).to(dev) for x in (q_rows, o_rows))
        of = torch.from_numpy(np.repeat(np.arange(len(sizes)), sizes)).to(dev)
        text = torch.stack([h[b, x[5][0]:x[5][1]].mean(0) for b, x in enumerate(built)])
        q, o, unit = h[qb, qa], h[ob, oa], nn.functional.normalize
        u = unit(m.w_o(m.norm(o)) + m.w_q(m.norm(q))[of], dim=-1)
        z = (u * unit(m.w_p(m.norm(text)), dim=-1)[ob]).sum(-1) / m.log_tau.exp() + m.cls_mlp(o).squeeze(-1)
        if vectors is not None:
            vectors += split_vectors(*(x.cpu().numpy() for x in (text, q, o)), built)
        return split_logits(z.cpu().numpy(), built)

    def export_onnx(self, out_dir: str = None) -> str:
        """Write the encoder as ONNX (fp32) and the small scoring head as numpy arrays into out_dir (default:
        <model folder>/onnx). Load it with judith.load(model_folder, backend="onnx"); onnxruntime, tokenizers and
        numpy are then enough, PyTorch is not needed. Returns out_dir."""
        from .onnx_backend import export
        return export(self, out_dir or os.path.join(self.path, "onnx"))


def load(path: str, device: str = None, cpu_bf16: bool = False, quantize: bool = False) -> Judith:
    """Load a Judith model: a local model folder, or a Hugging Face model id (downloaded once, then cached).

    device: "cuda", "cpu" or None (GPU if available). cpu_bf16: run in bfloat16 on CPU (the GPU uses float16);
    faster on CPUs with native bfloat16. quantize: not offered here, load a lite model instead."""
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        path = snapshot_download(path)
    return Judith(path, device=device, quantize=quantize, cpu_bf16=cpu_bf16)
