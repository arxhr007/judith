"""Unit tests that need no model weights (run in CI)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judith.core import _lsm, _options, _softmax  # noqa: E402
from judith.layout import Base  # noqa: E402


def test_choice_options_keep_order_and_descriptions():
    keys, opts = _options({"type": "choice", "criteria": {"billing": "invoices", "sales": ""}})
    assert keys == ["billing", "sales"]
    assert opts == ["billing: invoices", "sales"]


def test_noul_options_with_and_without_criteria():
    assert _options({"type": "noul"}) == (["false", "true"], ["false", "true"])
    keys, opts = _options({"type": "noul", "criteria": {"false": "no", "true": "yes"}})
    assert keys == ["false", "true"] and opts == ["false: no", "true: yes"]


def test_score_options_are_numbered_levels():
    keys, opts = _options({"type": "score", "criteria": ["low", "high"]})
    assert keys == ["0", "1"]
    assert opts == ["level 0 of 1: low", "level 1 of 1: high"]


@pytest.mark.parametrize("q", [
    "spam?", {"instructions": "x"}, {"type": "rank"}, {"type": "score", "criteria": {"a": ""}},
    {"type": "choice"}, {"type": "choice", "criteria": "a, b"}, {"type": "choice", "criteria": ["a", "a"]},
    {"type": "choice", "criteria": ["a", None]},
    {"type": "noul", "criteria": ["no", "yes"]}, {"type": "noul", "criteria": {"true": "only one side"}}])
def test_bad_questions_raise(q):
    with pytest.raises(ValueError):
        _options(q)


def test_choice_options_can_be_a_list():
    described = {"type": "choice", "criteria": {"billing": "", "sales": ""}}
    assert _options({"type": "choice", "criteria": ["billing", "sales"]}) == _options(described)


def test_questions_without_instructions_are_named():
    for q in ({"type": "noul"}, {"type": "noul", "instructions": " "}, {"type": "noul", "instructions": None}):
        with pytest.raises(ValueError, match="'spam'.*instructions"):
            Base._prepare({"spam": q})
    with pytest.raises(ValueError, match="dict"):
        Base._prepare([{"type": "noul", "instructions": "x"}])


def test_what_counts_as_an_empty_text():
    from judith.layout import _blank, _text
    assert all(map(_blank, ["", " \n", {}, [], {"subject": "", "body": None}, {"a": [" "]}]))
    assert not any(map(_blank, ["a", "👍", 0, False, {"subject": "", "n": 0}]))
    for bad in (None, b"bytes", {"when": {1, 2}}):
        with pytest.raises(ValueError):
            _text(bad)


def test_softmax_and_log_softmax():
    z = np.array([1.0, 2.0, 3.0])
    p = _softmax(z, 1.0)
    assert abs(p.sum() - 1) < 1e-9 and np.argmax(p) == 2
    assert np.allclose(np.exp(_lsm(z)), p)
    assert _softmax(z, 10.0).max() < p.max()  # a higher temperature flattens


def test_fit_thresholds_accept_and_escalate():
    from judith.decide import decision, fit_thresholds
    conf = [0.95] * 50 + [0.7] * 50 + [0.4] * 50
    right = [True] * 48 + [False] * 2 + [True] * 30 + [False] * 20 + [True] * 10 + [False] * 40
    th = fit_thresholds(conf, right, target_accuracy=0.9, max_escalate_accuracy=1 / 3)
    assert th["accept"] == 0.95 and th["escalate"] == 0.7
    assert decision(0.96, th) == "accept" and decision(0.8, th) == "verify" and decision(0.5, th) == "escalate"
    assert abs(th["accept_share"] - 1 / 3) < 1e-9 and th["accept_accuracy"] == 0.96


def test_fit_thresholds_accepts_nothing_when_target_unreachable():
    from judith.decide import fit_thresholds
    th = fit_thresholds([0.6, 0.7, 0.8], [False, True, False], target_accuracy=0.99)
    assert th["accept"] == 1.01 and th["accept_accuracy"] is None


@pytest.mark.parametrize("bad", [([], []), ([0.5], [True, False]), ([1.5], [True])])
def test_fit_thresholds_rejects_bad_input(bad):
    from judith.decide import fit_thresholds
    with pytest.raises(ValueError):
        fit_thresholds(*bad)


def test_prediction_sets_hold_the_right_answer_as_often_as_asked():
    from judith.decide import fit_set, prediction_set
    rng = np.random.default_rng(0)

    def draw(n):
        p = rng.dirichlet([0.5] * 4, size=n)
        return p, np.array([rng.choice(4, p=q) for q in p])
    p, y = draw(2000)
    cut = fit_set(list(p[np.arange(2000), y]), 0.9)
    p, y = draw(4000)
    sets = [prediction_set({"type": "choice", "probabilities": dict(zip("abcd", q))}, cut) for q in p]
    assert np.mean(["abcd"[k] in s for k, s in zip(y, sets)]) == pytest.approx(0.9, abs=0.02)
    assert min(map(len, sets)) == 1 and np.mean([len(s) for s in sets]) < 3
    assert prediction_set({"type": "noul", "noul": 0.6}, 0.3) == [True, False]
    assert prediction_set({"type": "score", "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}}, 0.9) == [2]
    assert fit_set([0.5] * 5, 0.9) == 0.0, "too few examples for the coverage: every option stays in"


def test_thresholds_per_type_lookup():
    from judith.decide import for_type
    one = {"accept": 0.8, "escalate": 0.4}
    assert for_type(one, "noul") is one
    assert for_type({"noul": one}, "noul") is one and for_type({"noul": one}, "score") is None


def _long(cfg):
    m = Base.__new__(Base)
    m.cfg = cfg
    return m._long_noul


def test_long_yes_no_without_a_fit_is_the_most_confident_window():
    p = _long({})([0.1, 0.8, 0.3])
    assert np.allclose(p, [0.2, 0.8])


def test_long_yes_no_fit_counts_windows_and_leaves_a_single_window_alone():
    cal = {"long_noul": {"max": 1.0, "log_windows": -1.0, "mean": 0.0, "bias": 0.0}}
    f = _long(cal)
    assert np.allclose(f([0.8]), [0.2, 0.8])                       # one window: same as predict
    two, many = f([0.8, 0.1])[1], f([0.8] + [0.1] * 19)[1]
    assert 0.8 > two > many                                        # the same best window counts for less among more
    assert np.isclose(two, 4 / (4 + 2))                            # odds 4 divided by 2 windows
    assert np.allclose(sum(f([1.0, 0.0])), 1)                      # no overflow at the ends


class _Tok:
    cls_token_id, sep_token_id, mask_token_id, pad_token_id = 1, 2, 3, 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + hash(w) % 1000 for w in text.split()]}


def test_question_blocks_cannot_see_each_other():
    from judith.layout import encoder_inputs
    m = Base.__new__(Base)
    m.tok, m.max_len, m._cache, m.format = _Tok(), 200, {}, 1
    rows = [{"type": "noul", "ins": q, "options": ["false", "true"]} for q in ("is it red", "is it blue")]
    ids, spans, layout, _ = m._build(rows, list(range(50, 60)), [0, 1], [[0, 1]] * 2)
    pos, opt, block = layout
    starts = [min(a for a, _ in s) for s in spans]
    assert pos[starts[0]] == pos[starts[1]]                                # same positions: only the mask tells them apart
    _, _, full, near = encoder_inputs([(ids, spans, layout, 0)], 0, 10_000)
    see = full[0, 0]
    assert (near == full).all()
    for i in range(2):
        mine, theirs = block == i, block == 1 - i
        assert not see[np.ix_(mine, theirs)].any()
        assert see[np.ix_(mine, block == -1)].all() and see[np.ix_(block == -1, mine)].all()
        text = mine & (opt == 0)
        assert see[np.ix_(mine, text)].all()                               # options read their own question
        (a, b), (c, d) = spans[i]
        assert not see[a:b, c:d].any()                                     # and not each other


# ---------------------------------------------------------------- format 2, with a tiny untrained model
def _tiny(tmp_path, encoder):
    """A random model of a few thousand weights in a folder judith.load can read (needs no download)."""
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from judith.core import _Marked
    words = [f"w{i}" for i in range(200)] + "no yes level of 0 1 2 : red blue green is it the".split()
    vocab = {w: i for i, w in enumerate(["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"] + words)}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="[PAD]", bos_token="[CLS]", eos_token="[SEP]",
                                  cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]", unk_token="[UNK]")
    n, d = len(tok), 32
    marks = {k: n + i for i, k in enumerate(("[Q]", "[O]", "[SEP_SCHEMA]", "[SEG_user]"))}
    torch.manual_seed(0)
    os.makedirs(tmp_path / "encoder")
    if encoder == "ultrabert":
        from judith.encoder import UltraEncoder
        cfg = dict(model_type="ultrabert", vocab_size=n + 4, hidden_size=d, num_hidden_layers=3, num_attention_heads=2,
                   num_key_value_heads=2, head_dim=16, intermediate_size=48, hidden_act="silu", attention_bias=False,
                   mlp_bias=False, rms_norm_eps=1e-6, attention_windows=[8, 8, None], rope_theta=[1e4, 1e4, 1e5])
        json.dump(cfg, open(tmp_path / "encoder" / "config.json", "w"))
        enc = UltraEncoder(cfg)
    else:
        from transformers import AutoModel, ModernBertConfig
        c = ModernBertConfig(vocab_size=n + 4, hidden_size=d, num_hidden_layers=3, num_attention_heads=2,
                             intermediate_size=48, local_attention=16, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                             cls_token_id=1, sep_token_id=2)
        c.save_pretrained(tmp_path / "encoder")
        enc = AutoModel.from_config(c)
    save_file({k: v.contiguous() for k, v in _Marked(enc, d, 16).state_dict().items()}, tmp_path / "model.safetensors")
    tok.save_pretrained(tmp_path / "tokenizer")
    json.dump({"format_version": 2, "max_len": 600, "markers": marks, "projection": 16,
               "temperatures": {"choice": 1.5, "noul": 1.2, "score": 1.0},
               "yes_shift": {"short": 0.1, "long": -0.4, "tokens": 90}},
              open(tmp_path / "judith.json", "w"))
    import judith
    return judith.load(str(tmp_path), device="cpu")


Q2 = {"colour": {"type": "choice", "instructions": "w1 w2 w3",
                 "criteria": {"red": "w4 w5", "blue": "", "green": "w6 w7 w8 w9"}},
      "warm": {"type": "noul", "instructions": "is it red"},
      "level": {"type": "score", "instructions": "w10 w11", "criteria": ["w12", "w13 w14", "w15"]}}


def _text(n, seed):
    return " ".join(f"w{i}" for i in np.random.default_rng(seed).integers(0, 200, n))


@pytest.fixture(params=["ultrabert", "modernbert"])
def tiny(request, tmp_path):
    return _tiny(tmp_path, request.param)


def test_format_2_order_and_company_do_not_matter(tiny):
    text = _text(120, 1)
    a = tiny.predict(text, Q2)["answers"]
    turned = {q: dict(d) for q, d in reversed(Q2.items())}
    turned["colour"]["criteria"] = dict(reversed(Q2["colour"]["criteria"].items()))
    b = tiny.predict(text, turned)["answers"]
    for k, v in a["colour"]["probabilities"].items():
        assert b["colour"]["probabilities"][k] == pytest.approx(v, abs=2e-3)
    assert a["warm"]["noul"] == pytest.approx(b["warm"]["noul"], abs=2e-3)
    batch = tiny.predict_batch([_text(5, 2), text, _text(300, 3)], Q2)[1]["answers"]
    assert batch["warm"]["noul"] == pytest.approx(a["warm"]["noul"], abs=2e-3)
    assert batch["level"]["score"] == pytest.approx(a["level"]["score"], abs=4e-3)


def test_separate_questions_do_not_influence_each_other(tiny):
    texts, (_, rows, _) = [_text(120, 1), _text(7, 2), _text(40, 3)], tiny._prepare(Q2)
    alone = [[tiny._raw([r], [t], 1)[0][0][0] for r in rows] for t in texts]

    def far(out):                                                          # of the raw scores: this model's answers are all near 1/3
        return max(np.abs(a - b).max() for x, y in zip(alone, out) for a, b in zip(x, y))
    apart, together = far(tiny._raw(rows, texts, 4, separate=True)[0]), far(tiny._raw(rows, texts, 4)[0])
    assert apart < 1e-5 and together > 20 * apart                          # in one pass the text carries a little across
    out = tiny.predict_batch(texts, Q2, separate=True)
    for t, o in zip(texts, out):
        for k, q in Q2.items():
            want = tiny.predict(t, {k: q})["answers"][k]
            for got in (o, tiny.predict(t, Q2, separate=True), tiny.predict_long(t, Q2, separate=True)):
                assert got["answers"][k]["confidence"] == pytest.approx(want["confidence"], abs=2e-4)


def test_short_texts_on_a_gpu_are_read_question_by_question(tiny):
    from types import SimpleNamespace as Heads
    texts, (_, rows, _) = [_text(40, 1), _text(300, 2), _text(7, 3)], tiny._prepare(Q2)
    way, sizes = tiny._way, [10, 150, 151]
    assert way(None, None, None, rows, sizes) == [False] * 3               # this model is on the CPU
    tiny.device = "cuda:0"
    assert way(None, None, None, rows, sizes) == way(None, "default", None, rows, sizes) == [True, True, False]
    assert way(None, None, None, rows[:1], sizes) == [False] * 3
    assert way(False, None, None, rows, sizes) == [False] * 3 and way(True, None, None, rows, sizes) == [True] * 3
    for made in (True, False):                                             # cutoffs and heads: the way they were made
        assert way(None, {"questions": {}, "separate": made}, None, rows, sizes) == [made] * 3
        assert way(None, None, Heads(separate=made), rows, sizes) == [made] * 3
    for older in ({"questions": {}}, {"choice": {}}):
        assert way(None, older, None, rows, sizes) == [False] * 3
    tiny.device = "cpu"
    va, vb, vm = [], [], []
    a, b = tiny._raw(rows, texts, 4, vectors=va, separate=True)[0], tiny._raw(rows, texts, 4, vectors=vb)[0]
    mixed = tiny._raw(rows, texts, 4, vectors=vm, separate=[True, False, True])[0]
    for i, (z, v) in enumerate(((a, va), (b, vb), (a, va))):
        assert all(np.allclose(x, y, atol=1e-5) for x, y in zip(mixed[i], z[i]))
        assert all(np.allclose(x, y, atol=1e-4) for p, q in zip(vm[i], v[i]) for x, y in zip(p, q))
    assert tiny.predict(texts[0], Q2, separate=True)["usage"]["separate"] is True
    assert "separate" not in tiny.predict(texts[0], Q2)["usage"]


def test_cutoffs_belong_to_the_way_of_asking(tiny, tmp_path):
    import judith
    report = tiny.check(_labelled(30, 1), separate=True)
    assert report.thresholds["separate"] is True
    assert tiny.predict("w1", Q2, thresholds=report.thresholds)["usage"]["separate"] is True
    with pytest.raises(ValueError, match="separate=True"):
        tiny.predict("w1", Q2, thresholds=report.thresholds, separate=False)
    heads = tiny.fit(_labelled(120, 1), separate=True)
    state, q, gold = _labelled(1, 5)[0]
    for h in (heads, judith.load_heads(heads.save(tmp_path / "h.npz"))):
        out = tiny.predict(state, q, heads=h)
        assert out["answers"]["colour"]["choice"] == gold["colour"] and out["usage"]["separate"] is True
    assert tiny.check(_labelled(30, 2), heads=heads).thresholds["separate"] is True


def test_empty_texts_get_no_opinion(tiny):
    full, empty = tiny.predict_batch([_text(20, 1), {"subject": "", "body": " "}], Q2)
    assert "empty" not in full["usage"] and empty["usage"]["empty"] is True
    assert set(empty["answers"]["colour"]["probabilities"].values()) == {0.3333} and empty["answers"]["warm"]["confidence"] == 0.5
    assert tiny.predict_long(" ", Q2)["answers"] == tiny.predict("", Q2)["answers"]
    for call in (tiny.predict, tiny.predict_long):
        with pytest.raises(ValueError, match="None"):
            call(None, Q2)


def test_format_2_masks_agree_on_both_backends(tiny):
    import torch

    from judith.core import masks
    from judith.layout import batch_layout, encoder_inputs
    _, rows, _ = tiny._prepare(Q2)
    built = [tiny._build(rows, tiny._toks(_text(n, n)), None, None) for n in (3, 40, 200)]
    _, pos, opt, qs, length = (torch.from_numpy(x) for x in batch_layout(built, 0))
    full, near = masks(pos, opt, qs, length, 8)
    _, _, f, n = encoder_inputs(built, 0, 8)
    assert (full.numpy() == f).all() and (near.numpy() == n).all()


def test_fused_layers_give_the_same_answers(tmp_path):
    """The GPU runs encoder.FusedLayer, the CPU and the ONNX export encoder.Layer."""
    model = _tiny(tmp_path, "ultrabert")
    rows = model._prepare(Q2)[1]
    texts = [_text(n, n) for n in (3, 120, 560, 2100)]      # the last one with LongMasks
    batches = [[t] for t in texts] + [texts[:3]]
    plain = [model._raw(rows, b, 3)[0] for b in batches]
    model.model.enc.fuse()
    for batch, before in zip(batches, plain):
        for a, b in zip(before, model._raw(rows, batch, 3)[0]):
            assert np.concatenate(b) == pytest.approx(np.concatenate(a), abs=1e-5)


def test_long_text_attention_gives_the_same_answers(tmp_path, monkeypatch):
    """encoder.LongMasks computes only the windows of the window layers; the answers may not change."""
    from judith import core
    model, used = _tiny(tmp_path, "ultrabert"), []
    real = core.masks
    monkeypatch.setattr(core, "masks", lambda *a, **k: used.append(real(*a, **k)) or used[-1])
    for lengths in ((3,), (120,), (560,), (30, 500, 290)):      # several lengths in one batch: padding
        built = [model._build(model._prepare(Q2)[1], model._toks(_text(n, n)), None, None) for n in lengths]
        z = {}
        for limit in (10 ** 9, 1):
            monkeypatch.setattr(core, "LONG", limit)
            z[limit] = np.concatenate([x for case in model._forward(built, None) for x in case])
        assert isinstance(used[-2], tuple) and type(used[-1]).__name__ == "LongMasks"
        assert z[1] == pytest.approx(z[10 ** 9], abs=1e-4)


def test_half_precision_keeps_only_the_linear_layers_in_half(tiny):
    """What autocast would convert at every call is stored converted; the rest, and the readout, stay float32."""
    import torch

    import judith
    half = judith.load(tiny.path, device="cpu", cpu_bf16=True)
    kinds = {n: p.dtype for n, p in half.model.named_parameters()}
    linear = {f"{n}.weight" for n, x in half.model.named_modules() if n.startswith("enc.") and isinstance(x, torch.nn.Linear)}
    assert linear and all((t == torch.bfloat16) == (n.removesuffix("bias") + "weight" in linear if n.endswith("bias") else n in linear)
                          for n, t in kinds.items())
    text = _text(120, 8)
    a, b = tiny.predict(text, Q2)["answers"], half.predict(text, Q2)["answers"]
    assert a["colour"]["probabilities"] == pytest.approx(b["colour"]["probabilities"], abs=0.02)
    assert a["warm"]["noul"] == pytest.approx(b["warm"]["noul"], abs=0.02)


def _labelled(n, seed):
    """Texts whose right answers depend on a word: something a head can learn and an untrained model does not know."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        c = i % 3
        words = [f"w{100 + 7 * c}"] * 6 + [f"w{j}" for j in rng.integers(0, 90, 10)]
        out.append((" ".join(rng.permutation(words)), Q2, {"colour": ("red", "blue", "green")[c], "warm": c == 0}))
    return out


def test_heads_learn_from_labelled_examples(tiny, tmp_path):
    import judith
    heads = tiny.fit(_labelled(120, 1))
    said = {json.loads(s)[1]: r for s, r in heads.report.items()}
    assert set(said) == {"w1 w2 w3", "is it red"} and all(r["used"] for r in said.values())
    test = _labelled(60, 2)
    out = [tiny.predict(t, q, heads=heads)["answers"] for t, q, _ in test]
    assert np.mean([a["colour"]["choice"] == g["colour"] for a, (_, _, g) in zip(out, test)]) > 0.9
    assert np.mean([a["warm"]["answer"] == g["warm"] for a, (_, _, g) in zip(out, test)]) > 0.9
    assert out[0]["colour"]["fitted"] is True and "fitted" not in out[0]["level"]
    assert out[0]["level"] == tiny.predict(test[0][0], Q2)["answers"]["level"]
    # the order of the options and the ids do not matter; the wording does
    turned = {"x": dict(Q2["colour"], criteria=dict(reversed(Q2["colour"]["criteria"].items()))), "level": Q2["level"],
              "warm": dict(Q2["warm"], instructions="is it blue")}
    b = tiny.predict(test[0][0], turned, heads=heads)["answers"]
    for k, v in out[0]["colour"]["probabilities"].items():
        assert b["x"]["probabilities"][k] == pytest.approx(v, abs=0.01)
    assert "fitted" not in b["warm"]
    # one window or the whole text, saved and loaded again
    assert tiny.predict_long(test[0][0], Q2, heads=heads)["answers"]["colour"]["fitted"] is True
    again = judith.load_heads(heads.save(tmp_path / "heads.npz"))
    a = tiny.predict(test[1][0], Q2, heads=again)["answers"]["colour"]["probabilities"]
    assert a == pytest.approx(out[1]["colour"]["probabilities"], abs=2e-3)
    again.model = "another model"
    with pytest.raises(ValueError):
        tiny.predict("w1", Q2, heads=again)


def test_heads_from_the_command_line_and_in_the_router(tiny, tmp_path, capsys):
    from judith import Router
    from judith.__main__ import main
    model, path, out = tiny.path, tmp_path / "examples.jsonl", str(tmp_path / "heads.npz")
    path.write_text("\n".join(json.dumps({"state": s, "questions": q, "gold": g}) for s, q, g in _labelled(60, 4)), encoding="utf8")
    main(["fit", model, str(path), "--out", out, "--device", "cpu"])
    assert "with the head" in capsys.readouterr().out
    questions, (state, _, gold) = tmp_path / "q.json", _labelled(1, 5)[0]
    questions.write_text(json.dumps(Q2))
    main([model, "--questions", str(questions), "--state", state, "--heads", out, "--device", "cpu"])
    a = json.loads(capsys.readouterr().out)["answers"]["colour"]
    assert a["fitted"] and a["choice"] == gold["colour"]
    r = Router(tiny, tiny)
    heads = r.fit(_labelled(60, 4), model="multilingual")
    assert len(heads) == 1 and r.predict(state, Q2, model="multilingual", heads=heads)["answers"]["colour"]["fitted"]
    heads[0].model = "another model"
    assert "fitted" not in r.predict(state, Q2, model="english", heads=heads)["answers"]["colour"]


def test_a_head_is_not_used_when_there_is_nothing_to_learn():
    from judith.fit import fit_question
    used = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        n, y = 80, rng.integers(0, 3, 80)
        z = rng.normal(size=(n, 3))
        z[np.arange(n), y] += 1
        p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        head, r = fit_question(np.log(p), rng.normal(size=(n, 40)), rng.normal(size=(n, 40)), rng.normal(size=(n, 3, 40)), y)
        used += r["used"]
    assert used <= 2


def test_thresholds_fitted_through_the_model(tiny):
    examples = _labelled(60, 6)
    heads = tiny.fit(examples)
    th = tiny.fit_thresholds(_labelled(40, 7), heads=heads)
    assert set(th) == {"choice", "noul"} and th["choice"]["accept_accuracy"] >= 0.9
    a = tiny.predict(examples[0][0], Q2, heads=heads, thresholds=th)["answers"]
    assert a["colour"]["choice"] in a["colour"]["prediction_set"] and a["warm"]["answer"] in a["warm"]["prediction_set"]
    assert "decision" in a["warm"] and "prediction_set" not in a["level"]


def test_fit_says_what_is_wrong(tiny):
    with pytest.raises(ValueError):
        tiny.fit([("w1", Q2, {"colour": "purple"})])
    heads = tiny.fit([("w1", Q2, {"colour": "red"})] * 5)
    assert not heads.heads and "fewer than" in str(heads)


def test_format_2_long_text_whole_then_in_windows(tiny):
    whole = tiny.predict_long(_text(400, 4), Q2)
    assert whole["usage"]["windows"] == 1
    assert whole["answers"]["warm"]["noul"] == tiny.predict(_text(400, 4), Q2)["answers"]["warm"]["noul"]
    assert tiny.predict_long(_text(1500, 5), Q2)["usage"]["windows"] > 1
    assert tiny.predict(_text(1500, 5), Q2)["usage"]["truncated"] is True


def test_format_2_yes_shift_grows_with_length(tiny):
    rows = [{"type": "noul"}]
    p = [tiny._probs([[0.0, 0.0]], rows, None, True, n)[0][1] for n in (0, 30, 60, 90, 5000)]
    assert np.allclose(np.log(p) - np.log(1 - np.array(p)), [0.1, 0.1, -0.15, -0.4, -0.4])


def test_format_2_onnx_gives_the_same_answers(tiny):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import judith
    tiny.export_onnx()
    ox = judith.load(tiny.path, backend="onnx")
    for text in (_text(4, 6), _text(250, 7)):
        a, b = tiny.predict(text, Q2)["answers"], ox.predict(text, Q2)["answers"]
        assert a["colour"]["probabilities"] == pytest.approx(b["colour"]["probabilities"], abs=1e-3)
        assert a["warm"]["noul"] == pytest.approx(b["warm"]["noul"], abs=1e-3)
        assert a["level"]["score"] == pytest.approx(b["level"]["score"], abs=1e-3)
    heads = tiny.fit(_labelled(60, 3))          # fitted with PyTorch, used with ONNX
    a, b = (m.predict(_text(30, 8), Q2, heads=heads)["answers"]["colour"] for m in (tiny, ox))
    assert a["fitted"] and a["probabilities"] == pytest.approx(b["probabilities"], abs=2e-3)


def test_load_without_a_name_takes_the_english_model(monkeypatch):
    import huggingface_hub

    import judith
    asked = []

    def stop(name):
        asked.append(name)
        raise OSError("no download in a test")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", stop)
    with pytest.raises(OSError):
        judith.load()
    assert asked == ["arxhr007/judith-v2"]
