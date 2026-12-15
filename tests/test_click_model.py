"""Position-based click model and IPW (simulated clicks)."""

import itertools

import numpy as np
import pytest

from search.config import FeedbackConfig
from search.feedback.click_model import estimate, examination, simulate

CFG = FeedbackConfig()


def test_examination_falls_with_rank():
    probs = [examination(r, CFG.eta) for r in range(1, 11)]
    assert probs[0] == 1.0
    assert all(a > b for a, b in itertools.pairwise(probs))


def test_simulated_ctr_matches_model():
    rng = np.random.default_rng(0)
    ranking = ["a", "b", "c"]
    labels = {"a": "E", "b": "E", "c": "I"}
    events = simulate(ranking, labels, 1, CFG, rng, sessions=20_000)
    naive = estimate(events, CFG.eta, ipw=False)
    assert naive[(1, "a")] == pytest.approx(0.9 * 1.0, abs=0.01)
    assert naive[(1, "b")] == pytest.approx(0.9 * 0.5, abs=0.01)  # same label, lower rank
    assert naive[(1, "c")] == pytest.approx(0.05 / 3, abs=0.01)


def test_ipw_removes_position_bias():
    rng = np.random.default_rng(1)
    labels = {"a": "S", "b": "E"}  # E shown below S: naive CTR gets the order wrong
    events = simulate(["a", "b"], labels, 1, CFG, rng, sessions=20_000)
    naive = estimate(events, CFG.eta, ipw=False)
    ipw = estimate(events, CFG.eta, ipw=True)
    assert naive[(1, "a")] > naive[(1, "b")]
    assert ipw[(1, "b")] > ipw[(1, "a")]
    assert ipw[(1, "b")] == pytest.approx(0.9, abs=0.03)
    assert ipw[(1, "a")] == pytest.approx(0.5, abs=0.03)


def test_simulation_is_deterministic_for_a_seed():
    labels = {"a": "E", "b": "I"}
    a = simulate(["a", "b"], labels, 1, CFG, np.random.default_rng(7))
    b = simulate(["a", "b"], labels, 1, CFG, np.random.default_rng(7))
    assert a == b
