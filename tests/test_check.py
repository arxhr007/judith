"""judith/check.py: does a cutoff keep its promise, and does the whole way from examples to decisions work? No weights needed."""
import json

import numpy as np
import pytest

import judith
from judith import check as C
from test_unit import Q2, _labelled, tiny  # noqa: F401 - tiny is a fixture


def test_tail_is_the_binomial_tail():
    assert C.tail(0, 10, 0.9) == 1 and C.tail(10, 10, 0.9) == pytest.approx(0.9 ** 10)
    assert C.tail(1, 2, 0.5) == pytest.approx(0.75)
    assert C.tail(1900, 2000, 0.9) < 1e-10


def test_cutoffs_keep_equal_confidences_together():
    found = C.cuts([0.9] * 30 + [0.6] * 20, [True] * 50)
    assert found == [(0.9, 30, 30), (0.0, 50, 50)]


@pytest.mark.parametrize("target", [0.8, 0.9, 0.95])
def test_a_wrong_cutoff_passes_in_at_most_a_tenth_of_the_tests(target):
    """The worst case: answers are right just less often than asked, whatever the confidence says."""
    rng, wrong, runs = np.random.default_rng(3), 0, 600
    for i in range(runs):
        n = (60, 200, 500)[i % 3]
        wrong += C.find_cutoff(rng.random(n).tolist(), (rng.random(n) < target - 0.001).tolist(), target) is not None
    assert wrong / runs < 0.12


def test_a_good_model_is_used():
    rng = np.random.default_rng(4)
    conf = rng.uniform(0.5, 1, 400)
    right = rng.random(400) < np.where(conf > 0.7, 0.98, 0.6)
    cutoff, accepted, ok = C.find_cutoff(conf.tolist(), right.tolist(), 0.9)
    assert 0.6 < cutoff < 0.8 and ok / accepted > 0.9


def test_examples_needed():
    assert 30 < C.examples_needed([0.9] * 20, [True] * 20, 0.9) <= 60
    assert C.examples_needed([0.9] * 50, [i % 2 == 0 for i in range(50)], 0.9) is None


def test_from_examples_to_decisions(tiny, tmp_path):  # noqa: F811
    report = tiny.check(_labelled(240, 1), learn=True)
    assert report.learned_from == 120 and report.questions["colour"]["n"] == 120
    said = str(report)
    assert "AUTOMATE" in said and "with what it learned" in said and "level" not in report.questions
    cutoffs = judith.load_cutoffs(report.save(tmp_path / "cutoffs.json"))
    new = _labelled(90, 9)
    out = [r["answers"] for r in tiny.predict_batch([s for s, _, _ in new], Q2, heads=report.heads, thresholds=cutoffs)]
    accepted = [a["colour"]["choice"] == g["colour"] for a, (_, _, g) in zip(out, new) if a["colour"]["decision"] == "accept"]
    assert len(accepted) > 45 and np.mean(accepted) >= 0.9
    assert "decision" not in out[0]["level"]                                    # not in the check: no verdict
    assert out[0]["colour"]["choice"] in out[0]["colour"]["prediction_set"]


def test_the_report_speaks_in_words(tiny):  # noqa: F811
    examples = [(s, Q2, dict(g, level=i % 2)) for i, (s, _, g) in enumerate(_labelled(60, 6))]
    said = str(tiny.check(examples))
    assert "example " in said and ("labelled yes" in said or "labelled no" in said) and "labelled True" not in said
    assert any(f"labelled {i} ({Q2['level']['criteria'][i]})" in said for i in (0, 1))


def test_the_server_uses_the_cutoffs(tiny):  # noqa: F811
    import threading
    from http.server import ThreadingHTTPServer

    from judith.serve import make_handler
    from test_server import _call
    cutoffs = tiny.check(_labelled(60, 2)).thresholds
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tiny, "tiny", cutoffs=cutoffs))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        code, out = _call(url, "/predict", {"state": "w1 w2", "questions": Q2})
        assert code == 200 and "decision" in out["answers"]["colour"]
        code, out = _call(url, "/predict", {"state": "w1 w2", "questions": Q2, "thresholds": None})
        assert code == 200 and "decision" not in out["answers"]["colour"]
    finally:
        srv.shutdown()


def test_cutoffs_are_refused_where_they_do_not_belong(tiny):  # noqa: F811
    report = tiny.check(_labelled(60, 2))
    th, text = report.thresholds, "w1 w2"
    assert "decision" in tiny.predict(text, Q2, thresholds=th)["answers"]["colour"]
    turned = dict(Q2, colour=dict(Q2["colour"], criteria=dict(reversed(Q2["colour"]["criteria"].items()))))
    assert "decision" in tiny.predict(text, turned, thresholds=th)["answers"]["colour"]
    with pytest.raises(ValueError, match="another wording"):
        tiny.predict(text, dict(Q2, colour=dict(Q2["colour"], instructions="what shade")), thresholds=th)
    with pytest.raises(ValueError, match="without heads"):
        tiny.predict(text, Q2, thresholds=th, heads=tiny.fit(_labelled(120, 1)))
    with pytest.raises(ValueError, match="measured on"):
        tiny.predict(text, Q2, thresholds=dict(th, model="another model"))


def test_what_is_wrong_with_the_examples_is_said(tiny):  # noqa: F811
    good = _labelled(30, 3)
    for bad in ([], [("w1", Q2, {"colour": "purple"})], [("w1", Q2, {"size": "big"})], [("w1", Q2, {"warm": "yes"})],
                good + [("w1", {"colour": dict(Q2["colour"], instructions="another")}, {"colour": "red"})]):
        with pytest.raises(ValueError):
            tiny.check(bad)
    with pytest.raises(ValueError):
        tiny.check(good, target_accuracy=1.0)
    few = tiny.check(good[:5] + good[:5])
    assert few.repeated == 5 and "Too few" in str(few) and few.questions["colour"]["accept"] > 1


def test_check_from_the_command_line(tiny, tmp_path, capsys):  # noqa: F811
    from judith.__main__ import main
    path, qs, out, heads = (str(tmp_path / n) for n in ("examples.jsonl", "q.json", "cutoffs.json", "heads.npz"))
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(json.dumps({"state": s, "gold": g}) for s, _, g in _labelled(200, 4)))
    with open(qs, "w", encoding="utf8") as f:
        json.dump(Q2, f)
    main(["check", tiny.path, path, "--questions", qs, "--learn", heads, "--out", out, "--device", "cpu"])
    said = capsys.readouterr().out
    assert "AUTOMATE" in said and "saved:" in said
    main([tiny.path, "--questions", qs, "--state", _labelled(1, 5)[0][0], "--heads", heads, "--cutoffs", out, "--device", "cpu"])
    assert json.loads(capsys.readouterr().out)["answers"]["colour"]["decision"] in ("accept", "verify")
