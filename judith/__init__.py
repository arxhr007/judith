"""Judith: a small, fast decision model. Typed questions (choice, yes/no, score) over text, one encoder pass.

    import judith
    model = judith.load("models/judith-v1")
    out = model.predict({"email": "Win a free phone, click here"},
                        {"spam": {"type": "noul", "instructions": "Is this email spam?"}})
    out["answers"]["spam"]["noul"]   # P(true)
"""
from .core import Judith, load

__version__ = "0.1.0"
__all__ = ["Judith", "load", "__version__"]
