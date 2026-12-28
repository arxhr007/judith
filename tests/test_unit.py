"""Unit tests that need no model weights (run in CI)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judith.core import _lsm, _options, _softmax  # noqa: E402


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
