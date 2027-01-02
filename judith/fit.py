"""Learn from labelled examples in seconds, without training the model.

    heads = model.fit(examples)                                # [(state, questions, gold), ...], from about 30 per question
    print(heads)                                               # per question: right before and after, cross-validated
    model.predict(state, questions, heads=heads)
    heads.save("routing.npz")                                  # later: judith.load_heads("routing.npz")

Each question gets a small linear model on what the frozen encoder already knows about the text (its vectors of the text, of
the question and of each option), added to the model's own scores. How far it may move them is chosen by cross-validation
on the examples, and a question where that does not beat the model alone keeps the model's own answer. A head belongs to
the exact question it was fitted for: its type, wording and options (in any order), not its id. Needs numpy only.
"""
import json

import numpy as np

FORMAT = 1
STRENGTHS = (0.0, 0.1, 1.0, 10.0, 100.0)      # how far a head may move the scores; 0: scale and offsets only
SIZE = 256                                     # directions kept of the vectors
CLEAR = 1.5                                    # a head is used if its gain is this many standard errors above zero


def signature(row):
    """What a head belongs to. The order of a choice's options does not matter; heads store the options sorted."""
    o = list(row["options"])
    return json.dumps([row["type"], row["ins"], sorted(o) if row["type"] == "choice" else o], ensure_ascii=False)


def order(row):
    """The order in which a head sees a question's options."""
    return np.argsort(row["options"], kind="stable") if row["type"] == "choice" else np.arange(len(row["options"]))


def _log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def _minimize(f, x, steps=60, memory=8, tol=1e-5):
    """L-BFGS with step halving. f(x) -> (value, gradient)."""
    v, g = f(x)
    S, Y = [], []
    for _ in range(steps):
        q, al = g.copy(), []
        for s, y in zip(reversed(S), reversed(Y)):
            al.append(s @ q / (s @ y))
            q -= al[-1] * y
        if S:
            q *= S[-1] @ Y[-1] / (Y[-1] @ Y[-1])
        else:
            q /= max(1.0, np.linalg.norm(g))
        for (s, y), a in zip(zip(S, Y), reversed(al)):
            q += (a - y @ q / (s @ y)) * s
        step, slope = 1.0, g @ q
        while True:
            new = x - step * q
            v2, g2 = f(new)
            if v2 <= v - 1e-4 * step * slope or step < 1e-6:
                break
            step /= 2
        s, y = new - x, g2 - g
        if v2 > v:
            break
        x, done, v, g = new, v - v2 < tol * max(1.0, abs(v)), v2, g2
        if done:
            break
        if s @ y > 1e-12:
            S, Y = (S + [s])[-memory:], (Y + [y])[-memory:]
    return x


def _basis(X, size=SIZE):
    """Mean and main directions of the rows of X, scaled so that the kept part has length 1 on average."""
    mean = X.mean(0)
    C = X - mean
    k = min(size, len(C) - 1, C.shape[1])
    P, _ = np.linalg.qr(C.T @ np.random.default_rng(0).normal(size=(len(C), min(k + 16, *C.shape))).astype(X.dtype))
    for _ in range(3):                      # randomized subspace iteration: the full decomposition takes much longer
        P, _ = np.linalg.qr(C.T @ (C @ P))
    w, U = np.linalg.eigh((C @ P).T @ (C @ P))
    P = P @ U[:, ::-1][:, :k]
    scale = np.sqrt(((C @ P) ** 2).sum(1).mean())
    return mean.astype(np.float32), (P / max(scale, 1e-9)).astype(np.float32)


class _Data:
    """Examples of one question: Z [n, K] own log-probabilities, X [n, r] text and question, O [n, K, r] options."""

    def __init__(self, Z, X, O, y=None):
        self.Z, self.X, self.O, self.y = Z, X, O, y

    def at(self, i):
        return _Data(self.Z[i], self.X[i], self.O[i], self.y[i])


def _train(d, strength, start=None):
    """Weights [scale, offsets K, W K x r, w ro] of the scores scale * Z + offsets + X W' + O w, the last two with a
    Gaussian prior of variance `strength`."""
    n, K = d.Z.shape
    r, ro = d.X.shape[1], d.O.shape[2]
    rows, full = np.arange(n), strength > 0
    size = 1 + K + (K * r + ro if full else 0)
    O = d.O.reshape(n * K, ro)

    def f(x):
        a, b = x[0], x[1:1 + K]
        s = a * d.Z + b
        if full:
            v = x[1 + K:].astype(np.float32)
            W, w = v[:K * r].reshape(K, r), v[K * r:]
            s = s + d.X @ W.T + (O @ w).reshape(n, K)
        lp = _log_softmax(s)
        e = np.exp(lp)
        e[rows, d.y] -= 1
        val = -lp[rows, d.y].sum() + 0.5 * (a - 1) ** 2 + 0.5 * b @ b
        g = np.empty_like(x)
        g[0], g[1:1 + K] = (e * d.Z).sum() + (a - 1), e.sum(0) + b
        if full:
            e = e.astype(np.float32)
            val += 0.5 * x[1 + K:] @ x[1 + K:] / strength
            g[1 + K:] = np.concatenate([(e.T @ d.X).ravel(), e.ravel() @ O]) + x[1 + K:] / strength
        return val / n, g / n
    x0 = np.zeros(size)
    x0[0] = 1.0
    if start is not None and len(start) == size:
        x0 = start
    return _minimize(f, x0)


def _scores(d, x):
    K, r = d.Z.shape[1], d.X.shape[1]
    s = x[0] * d.Z + x[1:1 + K]
    if len(x) > 1 + K:
        s = s + d.X @ x[1 + K:1 + K + K * r].reshape(K, r).T + d.O @ x[1 + K + K * r:]
    return s


def _folds(y, k):
    """Fold number per example, each answer spread evenly."""
    out, rng = np.empty(len(y), int), np.random.default_rng(0)
    at = 0
    for c in np.unique(y):
        i = rng.permutation(np.flatnonzero(y == c))
        out[i] = (at + np.arange(len(i))) % k
        at += len(i)
    return out


def _temperature(s, y):
    """The temperature with the lowest log loss (golden section on its logarithm)."""
    f = lambda t: -_log_softmax(s / np.exp(t))[np.arange(len(y)), y].mean()  # noqa: E731
    a, b, g = np.log(0.2), np.log(5.0), (5 ** 0.5 - 1) / 2
    for _ in range(40):
        c, d = b - g * (b - a), a + g * (b - a)
        a, b = (a, d) if f(c) < f(d) else (c, b)
    return float(np.exp((a + b) / 2))


def fit_question(lp, text, question, options, y, folds=5):
    """One head. lp [n, K]: the model's own calibrated log-probabilities; text, question [n, d], options [n, K, d]: the
    encoder's vectors; y: right options. Returns (head or None, report)."""
    lp, y = np.asarray(lp, float), np.asarray(y, int)
    n, K = lp.shape
    rows = np.arange(n)
    before = {"right": float((lp.argmax(1) == y).mean()), "log_loss": float(-lp[rows, y].mean())}
    text, question = np.asarray(text, np.float32), np.asarray(question, np.float32)
    options = np.asarray(options, np.float32)
    options = options - options.mean(1, keepdims=True)           # what tells the options of one example apart
    h = _Head.project(text, question, options)                  # looks at the texts only, not at the answers
    every = _Data(lp, *h.inputs(text, question, options), y)
    fold, best, start = _folds(y, folds), None, [None] * folds
    data = [(np.flatnonzero(fold == k), every.at(fold != k), every.at(fold == k)) for k in range(folds)]
    for strength in STRENGTHS:
        s = np.empty((n, K))
        for j, (test, d, d2) in enumerate(data):
            start[j] = _train(d, strength, start[j])
            s[test] = _scores(d2, start[j])
        t = _temperature(s, y)
        p = _log_softmax(s / t)
        loss = -p[rows, y]
        if best is None or loss.mean() < best[0].mean():
            best = loss, strength, t, float((p.argmax(1) == y).mean())
    loss, strength, t, right = best
    gain = -lp[rows, y] - loss              # has to be clearly above what chance does with this many examples
    report = {"n": n, "options": K, "right_before": before["right"], "right_after": right,
              "log_loss_before": before["log_loss"], "log_loss_after": float(loss.mean()), "strength": strength,
              "used": bool(gain.mean() > CLEAR * gain.std() / n ** 0.5 and right >= before["right"])}
    if not report["used"]:
        return None, report
    h.x, h.t = _train(every, strength), t
    return h, report


class _Head:
    """The fitted numbers of one question; options in sorted order."""

    @classmethod
    def project(cls, text, question, options):
        h = cls()
        h.parts = [_basis(text), _basis(question), _basis(options.reshape(-1, options.shape[-1]))]
        h.x, h.t = None, 1.0
        return h

    def inputs(self, text, question, options):
        (mt, Pt), (mq, Pq), (mo, Po) = self.parts
        return np.concatenate([(text - mt) @ Pt, (question - mq) @ Pq], 1), (options - mo) @ Po

    def answer(self, lp, text, question, options):
        o = options - options.mean(0, keepdims=True)
        X, O = self.inputs(text[None], question[None], o[None])
        return np.exp(_log_softmax(_scores(_Data(np.asarray(lp, float)[None], X, O), self.x) / self.t))[0]


class Heads:
    """Fitted heads by question. `report`: per question what was measured, also for the ones that were not better;
    `model`: the model they belong to (its vectors mean nothing to another one); `separate`: how the questions were asked."""

    def __init__(self, model, heads=None, report=None, separate=False):
        self.model, self.heads, self.report, self.separate = model, heads or {}, report or {}, bool(separate)

    @classmethod
    def fitted(cls, model, data, min_examples=20, separate=False):
        """data: {signature: [(probabilities, vector of the text, of the question, of the options, right option)]}, options
        in the order of order()."""
        out = cls(model, separate=separate)
        for s, items in data.items():
            p, text, question, options, y = (np.stack(x) for x in zip(*items))
            if len(y) < min_examples or len(np.unique(y)) < 2:
                why = f"fewer than {min_examples} examples or only one answer among them"
                out.report[s] = {"n": len(y), "used": False, "reason": why}
                continue
            head, out.report[s] = fit_question(np.log(np.clip(p, 1e-9, 1)), text, question, options, y)
            if head is not None:
                out.heads[s] = head
        return out

    def __repr__(self):
        lines = [f"{len(self.heads)} of {len(self.report)} questions answer with a head (right answers, cross-validated):"]
        for s, r in self.report.items():
            if "reason" in r:
                said = r["reason"]
            else:
                after = f"{r['right_after']:.1%} with the head" if r["used"] else "not clearly better with a head, not used"
                said = f"{r['right_before']:.1%} before, {after}"
            lines.append(f"  {json.loads(s)[1][:60]!r}: {r['n']} examples, {said}")
        return "\n".join(lines)

    def apply(self, rows, ps, vectors):
        """The probabilities of one text's answers, with the heads where there are any, and which questions those are."""
        out, fitted = list(ps), []
        for j, (row, p, (text, question, options)) in enumerate(zip(rows, ps, vectors)):
            h = self.heads.get(signature(row))
            if h is not None:
                o, new = order(row), np.empty(len(p))
                new[o] = h.answer(np.log(np.clip(np.asarray(p, float)[o], 1e-9, 1)), text, question, options[o])
                out[j] = new
                fitted.append(j)
        return out, fitted

    def save(self, path):
        meta = {"format": FORMAT, "model": self.model, "report": self.report, "heads": list(self.heads),
                "separate": self.separate}
        arrays = {"meta": json.dumps(meta)}
        for i, h in enumerate(self.heads.values()):
            arrays.update({f"{i}.x": h.x.astype(np.float32), f"{i}.t": np.float32(h.t)})
            for name, (m, P) in zip("tqo", h.parts):
                arrays.update({f"{i}.{name}.mean": m, f"{i}.{name}.basis": P.astype(np.float16)})
        with open(path, "wb") as f:
            np.savez(f, **arrays)
        return path


def load_heads(path):
    """Heads written by Heads.save."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("format") != FORMAT:
            raise ValueError(f"heads file has format {meta.get('format')}, this package reads {FORMAT}")
        out = Heads(meta["model"], report=meta["report"], separate=meta.get("separate", False))
        for i, s in enumerate(meta["heads"]):
            h = _Head()
            h.x, h.t = z[f"{i}.x"].astype(float), float(z[f"{i}.t"])
            h.parts = [(z[f"{i}.{n}.mean"], z[f"{i}.{n}.basis"].astype(np.float32)) for n in "tqo"]
            out.heads[s] = h
    return out
