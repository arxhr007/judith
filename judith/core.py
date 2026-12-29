"""Judith inference: typed decisions (choice, yes/no, score) over a text or JSON state in one encoder pass.

Questions use the same format as Laya's `system_one`, so code written for Laya can switch with no rewrite:
    choice: {"type": "choice", "instructions": "...", "criteria": {"optA": "description or ''", ...}}
    noul:   {"type": "noul",   "instructions": "...", "criteria": {"false": "...", "true": "..."}}  (criteria optional)
    score:  {"type": "score",  "instructions": "...", "criteria": ["level 0", "level 1", ...]}
"""
import json
import os

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .layout import FORMAT_VERSION, TYPE, Base, _lsm, _options, _softmax, encoder_inputs, split_logits  # noqa: F401


class _Packed(nn.Module):
    def __init__(self, enc_config):
        super().__init__()
        self.enc = AutoModel.from_config(enc_config, dtype=torch.float32)
        d = enc_config.hidden_size
        self.type_emb = nn.Embedding(3, d)
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))


class Judith(Base):
    """A loaded Judith model (PyTorch). Create it with `judith.load(path_or_model_id)`."""

    def __init__(self, path: str, device: str = None, quantize: bool = False, cpu_bf16: bool = False):
        self._init_common(json.load(open(os.path.join(path, "judith.json"), encoding="utf8")))
        self.path = path
        if quantize:
            raise ValueError("int8 quantization is not offered: in our check it changed 17% of answers")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(os.path.join(path, "tokenizer"))
        enc_cfg = AutoConfig.from_pretrained(os.path.join(path, "encoder"))
        model = _Packed(enc_cfg)
        from safetensors.torch import load_file
        state = load_file(os.path.join(path, "model.safetensors"))
        model.load_state_dict({k: v.float() for k, v in state.items()})
        model.eval()
        self.model = model.to(self.device)
        self.cpu_bf16 = cpu_bf16  # bfloat16 on CPU: faster only on CPUs with native bfloat16 support
        self._window = getattr(enc_cfg, "sliding_window", None) or enc_cfg.local_attention // 2

    @torch.no_grad()
    def _forward(self, built, types):
        dev = self.device
        ids, pos, full, near = (torch.from_numpy(x).to(dev) for x in
                                encoder_inputs(built, self.tok.pad_token_id, self._window))
        kw = {"attention_mask": {"full_attention": full, "sliding_attention": near}, "position_ids": pos}
        with torch.autocast("cuda" if dev.startswith("cuda") else "cpu", dtype=torch.bfloat16,
                            enabled=dev.startswith("cuda") or self.cpu_bf16):
            h = self.model.enc(input_ids=ids, **kw).last_hidden_state
            pooled, owner = [], []
            for b, ((_, sp, _, _), ty) in enumerate(zip(built, types)):
                for d_spans, t in zip(sp, ty):
                    for a, e in d_spans:
                        pooled.append(h[b, a:e].mean(0))
                        owner.append(t)
            reps = torch.stack(pooled) + self.model.type_emb(torch.tensor(owner, device=dev))
            z = self.model.scorer(reps).squeeze(-1).float().cpu().numpy()
        return split_logits(z, built)

    def export_onnx(self, out_dir: str = None) -> str:
        """Write the encoder as ONNX (fp32) and the small scoring head as numpy arrays into out_dir (default:
        <model folder>/onnx). Load it with judith.load(model_folder, backend="onnx"); onnxruntime, tokenizers and
        numpy are then enough, PyTorch is not needed. Returns out_dir."""
        from .onnx_backend import export
        return export(self, out_dir or os.path.join(self.path, "onnx"))


def load(path: str, device: str = None, cpu_bf16: bool = False, quantize: bool = False) -> Judith:
    """Load a Judith model: a local model folder, or a Hugging Face model id (downloaded once, then cached).

    device: "cuda", "cpu" or None (GPU if available). cpu_bf16: run in bfloat16 on CPU (the GPU always does);
    faster on CPUs with native bfloat16. quantize: not offered (dynamic int8 changed 17% of answers)."""
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        path = snapshot_download(path)
    return Judith(path, device=device, quantize=quantize, cpu_bf16=cpu_bf16)
