"""ONNX backend: run a Judith model with onnxruntime, tokenizers and numpy only (no PyTorch, no transformers).

    model = judith.load("models/judith-v1", device="cpu")   # PyTorch, once
    model.export_onnx()                                       # writes models/judith-v1/onnx/
    fast = judith.load("models/judith-v1", backend="onnx")    # later, anywhere: pip install onnxruntime tokenizers

The encoder is exported in fp32 and gives the same answers as the PyTorch model on CPU (tests/test_onnx.py). Speed on
our test CPU (16 threads, fast=True): a short email with 1 question 181 ms (PyTorch 280), with 5 questions 489 ms
(541); a 1,655-token input 13.5 s (PyTorch 7.0 s), because the attention masks are dense. int8 quantization of the
ONNX graph changed about 1 in 5 answers and was no faster, so it is not offered.
"""
import json
import math
import os

import numpy as np

from .layout import Base

ONNX_FORMAT = 1
_erf = np.vectorize(math.erf, otypes=[np.float32])


def export(model, out_dir):
    """Export a loaded PyTorch Judith model (device="cpu") to out_dir: encoder.onnx, head.npz, meta.json."""
    import torch
    if not str(model.device).startswith("cpu"):
        raise ValueError('load the model with device="cpu" before exporting to ONNX')
    os.makedirs(out_dir, exist_ok=True)
    enc = model.model.enc

    class _Enc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = enc

        def forward(self, ids, pos, full, near):
            return self.enc(input_ids=ids, position_ids=pos,
                            attention_mask={"full_attention": full, "sliding_attention": near}).last_hidden_state

    n = 64
    args = (torch.randint(5, 1000, (2, n)), torch.arange(n).repeat(2, 1),
            torch.ones(2, 1, n, n, dtype=torch.bool), torch.ones(2, 1, n, n, dtype=torch.bool))
    with torch.no_grad():
        torch.onnx.export(_Enc().eval(), args, os.path.join(out_dir, "encoder.onnx"), dynamo=False, opset_version=17,
                          input_names=["ids", "pos", "full", "near"], output_names=["hidden"],
                          dynamic_axes={"ids": {0: "batch", 1: "len"}, "pos": {0: "batch", 1: "len"},
                                        "full": {0: "batch", 2: "len", 3: "len"},
                                        "near": {0: "batch", 2: "len", 3: "len"}, "hidden": {0: "batch", 1: "len"}})
    sc = model.model.scorer
    np.savez(os.path.join(out_dir, "head.npz"),
             type_emb=model.model.type_emb.weight.detach().float().numpy(),
             ln_w=sc[0].weight.detach().float().numpy(), ln_b=sc[0].bias.detach().float().numpy(),
             w1=sc[1].weight.detach().float().numpy(), b1=sc[1].bias.detach().float().numpy(),
             w2=sc[3].weight.detach().float().numpy(), b2=sc[3].bias.detach().float().numpy())
    t = model.tok
    json.dump({"onnx_format": ONNX_FORMAT, "window": int(model._window), "ln_eps": float(sc[0].eps),
               "cls": t.cls_token_id, "sep": t.sep_token_id, "mask": t.mask_token_id, "pad": t.pad_token_id},
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    return out_dir


class _Tok:
    """The few tokenizer calls Judith makes, on the `tokenizers` library (no transformers)."""

    def __init__(self, path, meta):
        from tokenizers import Tokenizer
        self._t = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        self._t.no_truncation()
        self._t.no_padding()
        self.cls_token_id, self.sep_token_id = meta["cls"], meta["sep"]
        self.mask_token_id, self.pad_token_id = meta["mask"], meta["pad"]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self._t.encode(text, add_special_tokens=add_special_tokens).ids}


class JudithOnnx(Base):
    """A Judith model on onnxruntime (CPU). Create it with judith.load(path, backend="onnx")."""

    def __init__(self, path: str, onnx_dir: str = None, threads: int = None):
        import onnxruntime as ort
        self._init_common(json.load(open(os.path.join(path, "judith.json"), encoding="utf8")))
        self.path, self.device = path, "cpu"
        d = onnx_dir or os.path.join(path, "onnx")
        if not os.path.exists(os.path.join(d, "encoder.onnx")):
            raise FileNotFoundError(f"no ONNX export in {d}: run judith.load(path, device='cpu').export_onnx() "
                                    "or `judith export-onnx MODEL` first")
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf8"))
        if meta.get("onnx_format") != ONNX_FORMAT:
            raise ValueError(f"ONNX export has format {meta.get('onnx_format')}, this package reads {ONNX_FORMAT}")
        self.tok = _Tok(os.path.join(path, "tokenizer"), meta)
        self._window, self._eps = meta["window"], meta["ln_eps"]
        self._head = dict(np.load(os.path.join(d, "head.npz")))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(os.path.join(d, "encoder.onnx"), so, providers=["CPUExecutionProvider"])

    def _score(self, reps):
        h = self._head
        x = (reps - reps.mean(-1, keepdims=True)) / np.sqrt(reps.var(-1, keepdims=True) + self._eps)
        x = x * h["ln_w"] + h["ln_b"]
        x = x @ h["w1"].T + h["b1"]
        x = 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))
        return (x @ h["w2"].T + h["b2"])[:, 0]

    def _forward(self, built, types):
        from .layout import encoder_inputs, split_logits
        ids, pos, full, near = encoder_inputs(built, self.tok.pad_token_id, self._window)
        h = self._sess.run(None, {"ids": ids, "pos": pos, "full": full, "near": near})[0]
        pooled, owner = [], []
        for b, ((_, sp, _, _), ty) in enumerate(zip(built, types)):
            for d_spans, t in zip(sp, ty):
                for a, e in d_spans:
                    pooled.append(h[b, a:e].mean(0))
                    owner.append(t)
        reps = np.stack(pooled).astype(np.float32) + self._head["type_emb"][owner]
        return split_logits(self._score(reps), built)
