"""Judith: a small, fast decision model. Typed questions (choice, yes/no, score) over text, one encoder pass.

    import judith
    model = judith.load("models/judith-v2")
    out = model.predict({"email": "Win a free phone, click here"},
                        {"spam": {"type": "noul", "instructions": "Is this email spam?"}})
    out["answers"]["spam"]["noul"]   # P(true)

PyTorch is imported only by the default backend; lite models and judith.load(path, backend="onnx") need onnxruntime,
tokenizers and numpy only.
"""
import os

from .check import load_cutoffs
from .fit import load_heads
from .presets import questions
from .router import Router, detect

__version__ = "0.4.0"
__all__ = ["Judith", "JudithOnnx", "Listener", "Router", "detect", "load", "load_cutoffs", "load_heads", "questions",
           "Viewer", "__version__"]


def load(path: str = "arxhr007/judith-v2", device: str = None, cpu_bf16: bool = False, quantize: bool = False, backend: str = None,
         threads: int = None):
    """Load a Judith model: a local model folder, or a Hugging Face model id (downloaded once, then cached).
    Without a name: judith-v2, the English model.

    backend=None (default): PyTorch, or ONNX Runtime for a lite model, which has no PyTorch weights.
    backend="torch": device "cuda", "cpu" or None (GPU if available); cpu_bf16 runs bfloat16 on CPU
    (faster on CPUs with native bfloat16). quantize: not offered here, load a lite model instead.
    backend="onnx": CPU, onnxruntime; needs an export in <folder>/onnx (model.export_onnx() or
    `judith export-onnx MODEL`); threads sets onnxruntime's thread count."""
    if backend not in (None, "torch", "onnx"):
        raise ValueError('backend must be "torch" or "onnx"')
    if not os.path.isdir(path):
        from huggingface_hub import snapshot_download
        path = snapshot_download(path)
    lite = not os.path.exists(os.path.join(path, "model.safetensors")) and os.path.exists(os.path.join(path, "onnx", "encoder.onnx"))
    if lite and backend == "torch":
        raise ValueError("this is a lite model, for the processor only: load the full model to use PyTorch")
    if lite or backend == "onnx":
        if device not in (None, "cpu") or cpu_bf16 or quantize:
            raise ValueError("ONNX Runtime and lite models run on the processor only: drop device, cpu_bf16 and quantize")
        from .onnx_backend import JudithOnnx
        return JudithOnnx(path, threads=threads)
    if threads is not None:
        raise ValueError('threads is for backend="onnx"; for PyTorch use torch.set_num_threads')
    from .core import Judith
    return Judith(path, device=device, quantize=quantize, cpu_bf16=cpu_bf16)


def __getattr__(name):
    if name == "Judith":
        from .core import Judith
        return Judith
    if name == "JudithOnnx":
        from .onnx_backend import JudithOnnx
        return JudithOnnx
    if name == "Listener":
        from .audio import Listener
        return Listener
    if name == "Viewer":
        from .images import Viewer
        return Viewer
    raise AttributeError(f"module 'judith' has no attribute {name!r}")
