"""Unit tests that need no model weights (run in CI)."""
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


@pytest.mark.parametrize("q", [{"type": "choice"}, {"type": "score", "criteria": {"a": ""}}, {"type": "rank"}])
def test_bad_questions_raise(q):
    with pytest.raises(ValueError):
        _options(q)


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
