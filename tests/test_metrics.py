import math

import pytest

from search.config import EvalConfig
from search.eval import metrics as m

GAINS = EvalConfig().gains


def test_official_gains():
    assert GAINS == {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def test_ndcg_perfect_and_reversed():
    judged = {"a": "E", "b": "S", "c": "I"}
    assert m.ndcg_at_k(["a", "b", "c"], judged, GAINS, 10) == pytest.approx(1.0)
    reversed_ = m.ndcg_at_k(["c", "b", "a"], judged, GAINS, 10)
    expected = (0.1 / math.log2(3) + 1.0 / math.log2(4)) / (1.0 + 0.1 / math.log2(3))
    assert reversed_ == pytest.approx(expected)


def test_ndcg_unjudged_counts_as_zero_and_cutoff_applies():
    judged = {"a": "E"}
    assert m.ndcg_at_k(["x", "a"], judged, GAINS, 1) == 0.0
    assert m.ndcg_at_k(["x", "a"], judged, GAINS, 2) == pytest.approx(1 / math.log2(3))


def test_ndcg_undefined_without_gain():
    assert m.ndcg_at_k(["a"], {"a": "I"}, GAINS, 10) is None


def test_mrr_recall_unjudged():
    judged = {"a": "S", "b": "E", "c": "E"}
    assert m.mrr_at_k(["a", "b"], judged, 10) == 0.5
    assert m.mrr_at_k(["a"], judged, 10) == 0.0
    assert m.mrr_at_k(["a"], {"a": "S"}, 10) is None
    assert m.recall_at_k(["b", "x"], judged, 100) == 0.5
    assert m.unjudged_rate_at_k(["a", "x", "y", "b"], judged, 10) == 0.5
    assert m.unjudged_rate_at_k([], judged, 10) is None


def test_mean_and_percentile():
    assert m.mean([1.0, None, 0.0]) == (0.5, 2)
    assert m.mean([None]) == (None, 0)
    assert m.percentile([5, 1, 3, 2, 4], 50) == 3
    assert m.percentile([5, 1, 3, 2, 4], 100) == 5
