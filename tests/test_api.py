import psycopg
import pytest
from fastapi.testclient import TestClient

from search.retrieve import bm25
from search.serve import app as app_module


def failing_connect(*args, **kwargs):
    raise psycopg.OperationalError("connection refused (simulated)")


@pytest.fixture
def client_db_down(monkeypatch):
    monkeypatch.setattr(app_module, "connect", failing_connect)
    with TestClient(app_module.app) as c:
        yield c


def test_db_down_returns_clear_degraded_response(client_db_down):
    r = client_db_down.get("/search", params={"q": "running shoes"})
    assert r.status_code == 503
    body = r.json()
    assert body["degraded"] is True
    assert "postgres_unavailable" in body["fallbacks"]
    assert "parser_resources_unavailable" in body["fallbacks"]
    assert body["results"] == []
    assert body["parsed"]["tokens"] == ["running", "shoes"]


def test_query_validation(client_db_down):
    assert client_db_down.get("/search", params={"q": ""}).status_code == 422
    assert client_db_down.get("/search", params={"q": "x" * 201}).status_code == 422
    assert client_db_down.get("/search", params={"q": "a", "k": 0}).status_code == 422
    assert client_db_down.get("/search", params={"q": "a", "k": 101}).status_code == 422


def test_health(client_db_down):
    assert client_db_down.get("/health").json() == {"status": "ok"}


def test_bm25_sql_uses_config_boosts_and_filters():
    from search.config import SearchConfig

    q = bm25.build_query(SearchConfig(), brand="nike", colour="black", candidates=["a"])
    text = q.as_string(None)
    assert '"title" ||| %(q)s::pdb.boost(3.0)' in text
    assert '"description" ||| %(q)s::pdb.boost(1.0)' in text
    assert "brand &&& %(brand)s::pdb.const(0)" in text
    assert "color &&& %(colour)s::pdb.const(0)" in text
    assert "product_id = ANY(%(candidates)s)" in text
    assert text.endswith("ORDER BY score DESC, product_id LIMIT %(k)s")


def test_matched_terms():
    prod = {"title": "Red Running Shoes", "brand": "Nike", "description": "great for running"}
    assert bm25.matched_terms(["running", "shoes", "nike"], prod) == {
        "title": ["running", "shoes"],
        "brand": ["nike"],
        "description": ["running"],
    }


# ---- integration: needs `docker compose up -d` + ingest + build_index ----


@pytest.fixture
def live_client():
    with TestClient(app_module.app) as c:
        yield c


@pytest.mark.integration
def test_live_search_returns_results_with_explain(live_client):
    r = live_client.get("/search", params={"q": "wireles mouse", "k": 5, "explain": True})
    assert r.status_code == 200
    body = r.json()
    assert body["degraded"] is False
    assert body["parsed"]["corrections"] == {"wireles": "wireless"}
    assert len(body["results"]) == 5
    assert body["results"][0]["matched_terms"]
    assert body["index_build_id"]


@pytest.mark.integration
def test_live_search_is_deterministic(live_client):
    params = {"q": "usb c charger", "k": 50}
    a = live_client.get("/search", params=params).json()["results"]
    b = live_client.get("/search", params=params).json()["results"]
    assert [(x["product_id"], x["score"]) for x in a] == [(x["product_id"], x["score"]) for x in b]


@pytest.mark.integration
def test_live_brand_filter(live_client):
    r = live_client.get("/search", params={"q": "running shoes", "brand": "nike", "k": 10})
    results = r.json()["results"]
    assert results
    assert all("nike" in x["brand"].lower() for x in results)


class BrokenModel:
    version = "broken"
    needs_cosine = False

    def rank(self, *args, **kwargs):
        raise RuntimeError("simulated reranker failure")


class BrokenEncoder:
    def encode(self, *args, **kwargs):
        raise RuntimeError("simulated encoder failure")


@pytest.mark.integration
def test_live_ltr_is_used_when_model_is_active(live_client):
    body = live_client.get("/search", params={"q": "usb c charger", "k": 5}).json()
    if live_client.app.state.search.live.comps.ltr is None:
        pytest.skip("no active LTR model")
    assert body["ranker"].startswith("ltr")
    assert body["model_version"].startswith("ltr-")
    assert body["degraded"] is False


@pytest.mark.integration
def test_live_hybrid_uses_vectors_when_active(live_client):
    if live_client.app.state.search.live.comps.emb is None:
        pytest.skip("no active embedding version")
    body = live_client.get("/search", params={"q": "usb c charger", "k": 10}).json()
    assert body["degraded"] is False
    assert body["embedding_version"]
    assert "vector" in body["timings_ms"] and "encode" in body["timings_ms"]
    assert all(r["cosine"] is not None for r in body["results"])


@pytest.mark.integration
def test_live_reranker_failure_falls_back_to_fused_order(live_client):
    comps = live_client.app.state.search.live.comps
    original = comps.ltr
    comps.ltr = BrokenModel()
    try:
        body = live_client.get("/search", params={"q": "usb c charger", "k": 10}).json()
    finally:
        comps.ltr = original
    assert body["ranker"] in ("rrf", "bm25")
    assert body["degraded"] is True
    assert "reranker_failed" in body["fallbacks"]
    scores = [r["score"] for r in body["results"]]
    assert len(scores) == 10
    assert scores == sorted(scores, reverse=True)


@pytest.mark.integration
def test_live_vector_failure_falls_back_to_bm25(live_client):
    comps = live_client.app.state.search.live.comps
    if comps.emb is None:
        pytest.skip("no active embedding version")
    original = comps.bi_encoder
    comps.bi_encoder = BrokenEncoder()
    try:
        r = live_client.get("/search", params={"q": "usb c charger", "k": 10})
    finally:
        comps.bi_encoder = original
    body = r.json()
    assert r.status_code == 200
    assert body["degraded"] is True
    assert "vector_unavailable" in body["fallbacks"]
    assert body["embedding_version"] is None
    assert len(body["results"]) == 10


# --- Phase 5: "Postgres slow or down" -> last healthy response, else a clear 503 ---


class FakeConn:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        return self

    def fetchall(self):
        return [("p1", "Red shoe", "Acme", "red", "", "")]


def test_postgres_failure_serves_last_good_response(monkeypatch):
    from search.pipeline import Result

    db = {"up": False}

    def connect(*args, **kwargs):
        if not db["up"]:
            raise psycopg.errors.QueryCanceled("statement timeout (simulated slow Postgres)")
        return FakeConn()

    monkeypatch.setattr(app_module, "connect", connect)
    monkeypatch.setattr(
        app_module,
        "run_pipeline",
        lambda *a, **kw: Result([("p1", 1.0)], {"p1": 1.0}, {}, "bm25", [], {}),
    )
    with TestClient(app_module.app) as c:
        db["up"] = True
        healthy = c.get("/search", params={"q": "red shoe"})
        assert healthy.status_code == 200
        assert "served_from_cache" not in healthy.json()["fallbacks"]

        db["up"] = False
        cached = c.get("/search", params={"q": "red shoe"})
        assert cached.status_code == 200
        body = cached.json()
        assert body["degraded"] is True
        assert {"postgres_unavailable", "served_from_cache"} <= set(body["fallbacks"])
        assert body["results"] == healthy.json()["results"]

        uncached = c.get("/search", params={"q": "blue shoe"})
        assert uncached.status_code == 503
        assert "served_from_cache" not in uncached.json()["fallbacks"]


@pytest.mark.integration
def test_live_replay_reproduces_logged_results(live_client, request_log_in_tmp):
    """Determinism (phase 5): logged requests replayed against the same index build return
    identical IDs, order and scores."""
    from search.serve.request_log import read, replay

    queries = [
        {"q": "usb c charger", "k": 50},
        {"q": "wireles mouse", "k": 20, "explain": True},
        {"q": "running shoes", "brand": "nike", "k": 10},
        {"q": "red dress", "color": "red", "k": 10},
        {"q": "aaa batteries 24 pack", "k": 20},
        {"q": "iphone 12 case", "k": 20},
    ]
    for params in queries:
        assert live_client.get("/search", params=params).status_code == 200
    records = read(request_log_in_tmp)
    assert len(records) == len(queries)
    assert all(r["versions"]["index_build_id"] for r in records)
    state = live_client.app.state.search

    def send(params):
        return live_client.get(
            "/search", params={k: v for k, v in params.items() if v is not None}
        ).json()

    outcomes = replay(records, send, state.versions(), state.search_params())
    assert [o["outcome"] for o in outcomes] == ["match"] * len(queries)


@pytest.mark.integration
def test_live_bundle_validation_activate_and_rollback(tmp_path):
    """Serving-bundle pointer (phase 5) against the real registry. Runs in one transaction
    that is always rolled back, with LTR files copied to a temporary directory."""
    import json
    import shutil

    from search import bundle as bundles
    from search.config import get_settings
    from search.db import connect

    s = get_settings().model_copy(deep=True)
    real_models = s.rank.model_dir
    with connect(s) as conn:
        try:
            cur = bundles.current(conn, s)
            s.rank.model_dir = tmp_path
            shutil.copytree(real_models / cur.ltr_model, tmp_path / cur.ltr_model)
            bundles.validate(conn, s, cur)  # the live bundle is consistent

            with pytest.raises(ValueError, match="not ready"):
                bundles.validate(conn, s, bundles.Bundle("no-such", None, cur.encoder))
            other = tmp_path / "ltr-other"
            shutil.copytree(tmp_path / cur.ltr_model, other)
            meta = json.loads((other / "metadata.json").read_text(encoding="utf-8"))
            meta["embedding_version"] = "some-other-version"
            (other / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            mixed = bundles.Bundle(cur.embedding_version, "ltr-other", cur.encoder)
            with pytest.raises(ValueError, match="trained on embeddings"):
                bundles.activate(conn, s, mixed)  # rejected before anything is written

            bundles.activate(conn, s, cur)
            assert bundles.current(conn, s) == cur
            assert bundles.rollback(conn, s) == cur  # previous of a same-bundle switch
            assert (tmp_path / "ACTIVE").read_text(encoding="utf-8").strip() == cur.ltr_model
        finally:
            conn.rollback()


@pytest.mark.integration
def test_live_dual_write_updates_every_version():
    """A product changed during a backfill is re-embedded for every version being built or
    served (phase 5). One transaction, always rolled back."""
    import numpy as np

    from search.config import get_settings
    from search.db import connect
    from search.embed.onnx_models import BiEncoder, doc_text
    from search.index import vectors

    s = get_settings()
    with connect(s) as conn:
        try:
            versions = vectors.writable_versions(conn)
            if not versions:
                pytest.skip("no embedding version")
            pid = conn.execute("SELECT min(product_id) FROM products").fetchone()[0]
            conn.execute(
                "UPDATE products SET title = 'Dual write test kettle' WHERE product_id = %s",
                [pid],
            )
            written = vectors.upsert_embeddings(conn, s, [pid])
            assert written == {v[0]: 1 for v in versions}
            row = conn.execute(
                "SELECT title, brand, color, bullet_point FROM products WHERE product_id = %s",
                [pid],
            ).fetchone()
            for version, table, repo, revision in versions:
                enc = BiEncoder(
                    vectors.encoder_dir_for(s, repo, revision), s.embed.doc_max_tokens, 1
                )
                want = enc.encode([doc_text(*row)])[0]
                stored = conn.execute(
                    f"SELECT embedding::text FROM {table} WHERE product_id = %s", [pid]
                ).fetchone()[0]
                got = np.array([float(x) for x in stored.strip("[]").split(",")])
                assert float(got @ want) > 0.999, version  # halfvec rounding only
        finally:
            conn.rollback()
