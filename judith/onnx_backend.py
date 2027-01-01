"""ONNX backend: run a Judith model with onnxruntime, tokenizers and numpy only (no PyTorch, no transformers).

    model = judith.load("models/judith-v2", device="cpu")   # PyTorch, once
    model.export_onnx()                                       # writes models/judith-v2/onnx/
    fast = judith.load("models/judith-v2", backend="onnx")    # later, anywhere: pip install onnxruntime tokenizers

The encoder is exported in fp32 and gives the same answers as the PyTorch model on CPU (tests/test_onnx.py). Speed on
our test CPU (16 threads, fast=True): a short email with 1 question 181 ms (PyTorch 280), with 5 questions 489 ms
(541); a 1,655-token input 13.5 s (PyTorch 7.0 s), because the attention masks are dense.

export_lite() makes a model folder for this backend alone, with the weights in 8 bits (judith-v2-lite): about a third of
the memory. Only the weights are kept in 8 bits; the values of the text get a scale per token while they are multiplied.
One scale for a whole text (onnxruntime's quantize_dynamic) changed about 1 in 5 answers, so that way is not offered.
"""
import json
import math
import os

import numpy as np

from .layout import Base

ONNX_FORMAT = 2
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
    args = (torch.randint(5, min(1000, enc.config.vocab_size), (2, n)), torch.arange(n).repeat(2, 1),
            torch.ones(2, 1, n, n, dtype=torch.bool), torch.ones(2, 1, n, n, dtype=torch.bool))
    with torch.no_grad():
        torch.onnx.export(_Enc().eval(), args, os.path.join(out_dir, "encoder.onnx"), dynamo=False, opset_version=17,
                          input_names=["ids", "pos", "full", "near"], output_names=["hidden"],
                          dynamic_axes={"ids": {0: "batch", 1: "len"}, "pos": {0: "batch", 1: "len"},
                                        "full": {0: "batch", 2: "len", 3: "len"},
                                        "near": {0: "batch", 2: "len", 3: "len"}, "hidden": {0: "batch", 1: "len"}})
    m = model.model
    ln = m.norm if model.format == 2 else m.scorer[0]
    head = {n: p.detach().float().numpy() for n, p in m.named_parameters() if not n.startswith("enc.")}
    np.savez(os.path.join(out_dir, "head.npz"), **head)
    t = model.tok
    json.dump({"onnx_format": ONNX_FORMAT, "window": int(model._window), "ln_eps": float(ln.eps),
               "cls": t.cls_token_id, "sep": t.sep_token_id, "mask": t.mask_token_id, "pad": t.pad_token_id,
               "bos": t.bos_token_id, "eos": t.eos_token_id},
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    return out_dir


def export_lite(path, out_dir):
    """Make a small model folder from the model folder `path`, which needs an ONNX export: weights in 8 bits, the word table in
    float16, no PyTorch weights. judith.load(out_dir) runs it on onnxruntime. Needs judith[export]. Returns out_dir."""
    import hashlib
    import shutil

    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    if os.path.exists(os.path.join(out_dir, "model.safetensors")):
        raise ValueError(f"{out_dir} holds another model: choose a new folder")
    src, dst = os.path.join(path, "onnx"), os.path.join(out_dir, "onnx")
    os.makedirs(dst, exist_ok=True)
    g = onnx.load(os.path.join(src, "encoder.onnx"))
    q = MatMulNBitsQuantizer(g, bits=8, block_size=128, is_symmetric=True, accuracy_level=4)
    q.process()
    g = q.model.model
    words = next(n for n in g.graph.node if n.op_type == "Gather" and n.input[1] == "ids")
    table = next(x for x in g.graph.initializer if x.name == words.input[0])
    if sum(table.name in n.input for n in g.graph.node) != 1:
        raise ValueError("the word table is used more than once in this graph")
    table.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(table).astype(np.float16), table.name))
    out = words.output[0]
    words.output[0] = out + "_half"
    at = list(g.graph.node).index(words) + 1
    g.graph.node.insert(at, helper.make_node("Cast", [out + "_half"], [out], to=TensorProto.FLOAT, name="words_to_float32"))
    onnx.save(g, os.path.join(dst, "encoder.onnx"))
    for f in ("head.npz", "meta.json"):
        shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    shutil.copytree(os.path.join(path, "tokenizer"), os.path.join(out_dir, "tokenizer"), dirs_exist_ok=True)
    cfg = json.load(open(os.path.join(path, "judith.json"), encoding="utf8"))
    h = hashlib.sha256()
    for f in ("encoder.onnx", "head.npz"):
        with open(os.path.join(dst, f), "rb") as r:
            while part := r.read(1 << 24):
                h.update(part)
    cfg.update(name=cfg.get("name", "judith") + "-lite", made_from=cfg.get("weights_sha256"), weights_sha256=h.hexdigest(),
               sort_options=True)
    with open(os.path.join(out_dir, "judith.json"), "w", encoding="utf8") as w:
        json.dump(cfg, w, indent=1)
    return out_dir


class _Tok:
    """The few tokenizer calls Judith makes, on the `tokenizers` library (no transformers)."""

    def __init__(self, path, meta):
        from tokenizers import Tokenizer
        self._t = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        if hasattr(self._t, "compile"):         # tokenizers 1.0 and later
            self._t.truncation = self._t.padding = None
            self._t = self._t.compile()
        else:
            self._t.no_truncation()
            self._t.no_padding()
        self.cls_token_id, self.sep_token_id = meta["cls"], meta["sep"]
        self.mask_token_id, self.pad_token_id = meta["mask"], meta["pad"]
        self.bos_token_id, self.eos_token_id = meta["bos"], meta["eos"]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self._t.encode(text, add_special_tokens=add_special_tokens).ids}


class JudithOnnx(Base):
    """A Judith model on onnxruntime (CPU). Create it with judith.load(path, backend="onnx")."""

    def __init__(self, path: str, onnx_dir: str = None, threads: int = None):
        try:
            import onnxruntime as ort
            import tokenizers  # noqa: F401
        except ImportError as e:
            raise ImportError('this model runs on ONNX Runtime: pip install "judith[onnx]"') from e
        self._init_common(json.load(open(os.path.join(path, "judith.json"), encoding="utf8")))
        self.path, self.device = path, "cpu"
        d = onnx_dir or os.path.join(path, "onnx")
        if not os.path.exists(os.path.join(d, "encoder.onnx")):
            raise FileNotFoundError(f"no ONNX export in {d}: run judith.load(path, device='cpu').export_onnx() "
                                    "or `judith export-onnx MODEL` first")
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf8"))
        if meta.get("onnx_format") != ONNX_FORMAT:
            raise ValueError(f"ONNX export has format {meta.get('onnx_format')}, this package reads {ONNX_FORMAT}: "
                             "export the model again")
        self.tok = _Tok(os.path.join(path, "tokenizer"), meta)
        self._window, self._eps = meta["window"], meta["ln_eps"]
        self._head = dict(np.load(os.path.join(d, "head.npz")))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(os.path.join(d, "encoder.onnx"), so, providers=["CPUExecutionProvider"])

    def _linear(self, name, x):
        return x @ self._head[name + ".weight"].T + self._head[name + ".bias"]

    def _norm(self, name, x):
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + self._eps)
        return x * self._head[name + ".weight"] + self._head[name + ".bias"]

    def _forward(self, built, types, vectors=None):
        from .layout import encoder_inputs, split_logits
        ids, pos, full, near = encoder_inputs(built, self.tok.pad_token_id, self._window)
        h = self._sess.run(None, {"ids": ids, "pos": pos, "full": full, "near": near})[0]
        if self.format == 2:
            def unit(x):
                return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
            z = []
            for b, (_, spans, _, _, qmarks, (s0, s1)) in enumerate(built):
                text = h[b, s0:s1].mean(0)
                v = unit(self._linear("w_p", self._norm("norm", text)))
                if vectors is not None:
                    vectors.append([(text, h[b, q], h[b, [a for a, _ in o]]) for q, o in zip(qmarks, spans)])
                for q, o_spans in zip(qmarks, spans):
                    o = h[b, [a for a, _ in o_spans]]
                    u = unit(self._linear("w_o", self._norm("norm", o)) + self._linear("w_q", self._norm("norm", h[b, q])))
                    z.append(u @ v / np.exp(self._head["log_tau"])
                             + self._linear("cls_mlp.3", np.maximum(self._linear("cls_mlp.0", o), 0))[:, 0])
            return split_logits(np.concatenate(z), built)
        pooled, owner = [], []
        for b, (x, ty) in enumerate(zip(built, types)):
            for d_spans, t in zip(x[1], ty):
                for a, e in d_spans:
                    pooled.append(h[b, a:e].mean(0))
                    owner.append(t)
        x = np.stack(pooled).astype(np.float32) + self._head["type_emb.weight"][owner]
        x = self._linear("scorer.1", self._norm("scorer.0", x))
        x = 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))
        return split_logits(self._linear("scorer.3", x)[:, 0], built)
