"""Unit tests for fusion and the pipeline's fallbacks. No database or model files needed:
retrieval and models are replaced with stubs."""

import time

import numpy as np
import pytest

from search import pipeline
from search.config import Settings
from search.embed.onnx_models import ce_text, doc_text
from search.pipeline import Components, ce_reorder
from search.query.parse import QueryParser
from search.retrieve import fusion
from search.retrieve.bm25 import Hit


def test_rrf_scores_and_tie_break():
    fused = fusion.rrf([["a", "b", "c"], ["c", "a", "d"]], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert [p for p, _ in fused][:2] == ["a", "c"]
    tied = fusion.rrf([["x"], ["y"]], k=60)
    assert [p for p, _ in tied] == ["x", "y"]  # equal scores -> product_id order


def test_rrf_handles_empty_list():
    assert [p for p, _ in fusion.rrf([["a", "b"], []], k=60)] == ["a", "b"]


def test_ce_reorder_only_touches_head():
    ordered = [("a", 3.0), ("b", 2.0), ("c", 1.0), ("d", 0.5)]
    out = ce_reorder(ordered, {"a": 0.1, "b": 0.9}, depth=2)
    assert [p for p, _ in out] == ["b", "a", "c", "d"]
    assert out[2:] == ordered[2:]


def test_doc_and_ce_text_skip_empty_fields():
    assert doc_text("Red shoe", "", "", "") == "Red shoe"
    assert "Brand: Acme" in doc_text("Shoe", "Acme", "red", "Comfy")
    assert ce_text("Shoe", "") == "Shoe"


class FakeEncoder:
    def __init__(self, fail: bool = False, delay: float = 0.0) -> None:
        self.fail, self.delay, self.calls = fail, delay, 0

    def encode(self, texts, batch_size=64):
        self.calls += 1
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("encoder down")
        return np.ones((len(texts), 4), dtype=np.float32)


class FakeCE:
    def __init__(self, fail: bool = False, delay: float = 0.0) -> None:
        self.fail, self.delay = fail, delay

    def score(self, query, docs, batch_size=32):
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("cross-encoder down")
        return np.arange(len(docs), dtype=np.float32)  # reverses the head


class FakeLTR:
    version = "ltr-test"
    needs_cosine = True

    def __init__(self, fail: bool = False, delay: float = 0.0) -> None:
        self.fail, self.delay, self.calls = fail, delay, 0

    def rank(self, conn, p, cands, cfg, cosine=None):
        self.calls += 1
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("ltr broken")
        return sorted(((c, cosine[c]) for c in cands), key=lambda t: (-t[1], t[0]))


@pytest.fixture
def stubs(monkeypatch):
    monkeypatch.setattr(
        pipeline.bm25,
        "search",
        lambda conn, text, k, cfg, brand=None, colour=None: [
            Hit("p1", 3.0),
            Hit("p2", 2.0),
            Hit("p3", 1.0),
        ],
    )
    monkeypatch.setattr(
        pipeline.vector,
        "search",
        lambda conn, table, qvec, k, ef_search=None, exact=False: [Hit("p4", 0.9), Hit("p1", 0.8)],
    )
    monkeypatch.setattr(
        pipeline.vector,
        "cosine_for",
        lambda conn, table, qvec, cands: {c: 1.0 - int(c[1:]) / 10 for c in cands},
    )
    monkeypatch.setattr(pipeline, "ce_texts", lambda conn, ids: list(ids))


def comps(**kw) -> Components:
    s = Settings()
    s.embed.ce_timeout_ms = 200
    s.embed.vector_timeout_ms = 200
    s.resilience.ltr_timeout_ms = 200
    s.resilience.breaker_failures = 2
    base = {
        "settings": s,
        "parser": QueryParser({}, set(), spelling=False),
        "bi_encoder": FakeEncoder(),
        "emb": {"version": "v", "table": "emb_v"},
        "ltr": None,
        "cross_encoder": None,
    }
    base.update(kw)
    return Components(**base)


def run(c: Components, ce_depth: int = 0):
    p = c.parser.parse("red shoe")
    return pipeline.run(object(), object(), c, "red shoe", p, 10, ce_depth=ce_depth)


def test_hybrid_fuses_both_lists(stubs):
    r = run(comps())
    assert r.ranker == "rrf"
    assert r.fallbacks == []
    assert [p for p, _ in r.ordered][:2] == ["p1", "p4"]  # p1 is in both lists
    assert {p for p, _ in r.ordered} == {"p1", "p2", "p3", "p4"}


def test_vector_failure_falls_back_to_bm25(stubs):
    r = run(comps(bi_encoder=FakeEncoder(fail=True)))
    assert r.ranker == "bm25"
    assert r.fallbacks == ["vector_unavailable"]
    assert [p for p, _ in r.ordered] == ["p1", "p2", "p3"]


def test_vector_timeout_falls_back_to_bm25(stubs):
    r = run(comps(bi_encoder=FakeEncoder(delay=0.5)))
    assert r.ranker == "bm25"
    assert r.fallbacks == ["vector_timeout"]


def test_missing_embeddings_fall_back_to_bm25(stubs):
    r = run(comps(emb=None))
    assert r.ranker == "bm25" and r.fallbacks == ["vector_unavailable"]


def test_ltr_reorders_and_failure_keeps_fused_order(stubs):
    ok = run(comps(ltr=FakeLTR()))
    assert ok.ranker == "ltr"
    assert [p for p, _ in ok.ordered] == ["p1", "p2", "p3", "p4"]  # by stub cosine
    fused = run(comps())
    broken = run(comps(ltr=FakeLTR(fail=True)))
    assert broken.ranker == "rrf"
    assert broken.fallbacks == ["reranker_failed"]
    assert broken.ordered == fused.ordered


def test_ltr_needing_cosine_without_vectors_degrades(stubs):
    r = run(comps(ltr=FakeLTR(), bi_encoder=FakeEncoder(fail=True)))
    assert r.ranker == "bm25"
    assert r.fallbacks == ["vector_unavailable", "reranker_failed"]


def test_cross_encoder_reranks_head(stubs):
    r = run(comps(ltr=FakeLTR(), cross_encoder=FakeCE()), ce_depth=2)
    assert r.ranker == "ltr+ce2"
    assert [p for p, _ in r.ordered] == ["p2", "p1", "p3", "p4"]


@pytest.mark.parametrize(
    ("ce", "fallback"),
    [
        (FakeCE(fail=True), "cross_encoder_failed"),
        (FakeCE(delay=0.5), "cross_encoder_timeout"),
        (None, "cross_encoder_unavailable"),
    ],
)
def test_cross_encoder_problems_keep_ltr_order(stubs, ce, fallback):
    base = run(comps(ltr=FakeLTR()))
    r = run(comps(ltr=FakeLTR(), cross_encoder=ce), ce_depth=2)
    assert r.ranker == "ltr"
    assert r.fallbacks == [fallback]
    assert r.ordered == base.ordered


def test_pipeline_is_deterministic(stubs):
    c = comps(ltr=FakeLTR(), cross_encoder=FakeCE())
    assert run(c, 2).ordered == run(c, 2).ordered


def test_bi_encoder_returns_input_order_despite_length_sorting():
    from search.embed.onnx_models import BiEncoder

    e = Settings().embed
    model_dir = e.onnx_dir / e.bi_encoder.name
    if not (model_dir / "model.onnx").exists():
        pytest.skip("ONNX export not present (run jobs/export_models.py or artifacts fetch)")
    enc = BiEncoder(model_dir, e.query_max_tokens, 1)
    texts = ["a much longer product title with many words in it", "shoe", "red running shoe"]
    together = enc.encode(texts, batch_size=2)
    one_by_one = np.vstack([enc.encode([t]) for t in texts])
    assert np.allclose(together, one_by_one, atol=1e-5)
    assert np.allclose(np.linalg.norm(together, axis=1), 1.0, atol=1e-5)


# --- Phase 5: fallback matrix ("reranker slow or down", circuit breakers) ---


def test_ltr_timeout_keeps_fused_order(stubs):
    fused = run(comps())
    r = run(comps(ltr=FakeLTR(delay=0.5)))
    assert r.ranker == "rrf"
    assert r.fallbacks == ["reranker_timeout"]
    assert r.ordered == fused.ordered


def test_vector_breaker_opens_and_skips_the_stage(stubs):
    enc = FakeEncoder(fail=True)
    c = comps(bi_encoder=enc)
    assert run(c).fallbacks == ["vector_unavailable"]
    assert run(c).fallbacks == ["vector_unavailable"]  # 2nd failure opens the breaker
    r = run(c)
    assert r.fallbacks == ["vector_circuit_open"]
    assert r.ranker == "bm25"
    assert enc.calls == 2  # the open breaker skipped the encoder


def test_ltr_breaker_opens_after_timeouts(stubs):
    ltr = FakeLTR(delay=0.5)
    c = comps(ltr=ltr)
    run(c), run(c)
    r = run(c)
    assert r.fallbacks == ["reranker_circuit_open"]
    assert r.ranker == "rrf"
    assert ltr.calls == 2


def test_cross_encoder_breaker_opens(stubs):
    c = comps(ltr=FakeLTR(), cross_encoder=FakeCE(fail=True))
    run(c, 2), run(c, 2)
    assert run(c, 2).fallbacks == ["cross_encoder_circuit_open"]


def test_vector_outage_does_not_open_the_ltr_breaker(stubs):
    c = comps(ltr=FakeLTR(), bi_encoder=FakeEncoder(fail=True))
    for _ in range(3):
        run(c)
    assert c.breaker("ltr").state == "closed"
