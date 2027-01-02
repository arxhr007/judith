"""The System One format of TypeSafe's public API (POST /v1/systemone), which several decision models share: programs written for
it can use judith-serve by changing the address. An independent implementation of the published format, not affiliated with TypeSafe.

Differences that stay: "model" may be any name and the answer says which Judith model read the text; "confidence" is the
probability of the answer given; "instructions" are needed; pictures ("assets") and box questions are refused.
"""
import json
import sys
import zlib

from .layout import Base

FIELDS = {"model", "state", "questions", "assets"}


class Refused(ValueError):
    """A request that cannot be answered: the HTTP status and what goes into "detail"."""

    def __init__(self, status, detail):
        super().__init__(str(detail))
        self.status, self.detail = status, detail


def _invalid(loc, msg):
    return Refused(422, [{"loc": ["body", *loc], "msg": msg, "type": "value_error"}])


def words(x):
    """Instructions and criteria may be any JSON data; Judith takes text."""
    return "" if x is None else x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)


def question(name, q):
    """A question of the System One format (LangChain's is the same) as Judith takes it."""
    kind, crit = q.get("type"), q.get("criteria")
    if kind == "box":
        raise ValueError(f"question {name!r}: Judith reads text and cannot find places in a picture")
    if kind == "choice" and isinstance(crit, dict):
        crit = {k: words(v) for k, v in crit.items()}
    elif kind == "noul" and isinstance(crit, dict):
        yes, no = words(crit.get("true")), words(crit.get("false"))
        crit = {"false": no or "anything else", "true": yes or "anything else"} if yes or no else None
    elif kind == "score" and isinstance(crit, (list, tuple)):
        crit = [words(c) for c in crit]
    return {"type": kind, "instructions": words(q.get("instructions")), **({"criteria": crit} if crit else {})}


def _zstd(data, limit):
    try:
        if sys.version_info >= (3, 14):
            from compression.zstd import ZstdDecompressor
        else:
            from backports.zstd import ZstdDecompressor
    except ImportError:
        raise Refused(415, 'this server cannot read zstd: on the server, pip install "judith[serve]"; or in the client, '
                           "compression=False (Python) or compression: false (JavaScript)") from None
    return ZstdDecompressor().decompress(data, max_length=limit + 1)


def unpack(data, encoding, limit):
    """The body of a request with this Content-Encoding, never more than limit bytes of it."""
    encoding = (encoding or "identity").strip().lower()
    if encoding == "identity":
        return data
    if encoding not in ("gzip", "x-gzip", "zstd"):
        raise Refused(415, f"Content-Encoding {encoding!r} is not supported: use zstd, gzip or none")
    try:
        out = _zstd(data, limit) if encoding == "zstd" else zlib.decompressobj(31).decompress(data, limit + 1)
    except Refused:
        raise
    except Exception:                               # each library has its own error class
        raise Refused(400, f"the body is not valid {encoding}") from None
    if len(out) > limit:
        raise Refused(413, f"the body is larger than {limit} bytes")
    return out


def request(body):
    """(state, questions as Judith takes them) of a request's JSON."""
    if not isinstance(body, dict):
        raise _invalid([], "the body must be a JSON object")
    unknown = sorted(set(body) - FIELDS)
    if unknown:
        raise Refused(400, f"unknown field {unknown[0]!r}; this endpoint takes model, state and questions")
    if body.get("assets"):
        raise Refused(400, "Judith reads text: this endpoint takes no pictures (assets)")
    state, asked = body.get("state"), body.get("questions")
    if not isinstance(state, (str, dict, list)):
        raise _invalid(["state"], "the state must be a text, an object or a list")
    if not isinstance(asked, dict) or not asked:
        raise _invalid(["questions"], "questions must be an object with at least one question")
    questions = {}
    for name, q in asked.items():
        try:
            if not isinstance(q, dict):
                raise ValueError(f"question {name!r}: a question is an object with type and instructions")
            questions[name] = question(name, q)
            Base._prepare({name: questions[name]})
        except ValueError as e:
            raise _invalid(["questions", name], str(e)) from None
    return state, questions


def response(out, asked, model):
    """Judith's output as a System One response. asked: the questions as they came, for the legend."""
    answers = {}
    for name, a in out["answers"].items():
        keep = ("type", "noul") if a["type"] == "noul" else ("type", "choice", "score", "confidence", "probabilities")
        answers[name] = {k: a[k] for k in keep if k in a}
        if a["type"] == "score":
            answers[name]["legend"] = {str(i): c for i, c in enumerate(asked[name]["criteria"])}
    return {"model": model, "answers": answers, "usage": {"input_tokens": out["usage"]["state_tokens"], "output_tokens": 0}}


def models(name):
    """The answer to GET /v1/models."""
    return {"models": [{"name": name, "description": "The Judith model on this server; it answers whatever model a request names.",
                        "release_date": ""}]}
