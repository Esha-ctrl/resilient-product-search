"""Zero-downtime serving-bundle switch in the API (phase 5). No database or models: the
loader and the pipeline are stubbed so the test isolates the swap mechanism itself."""

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from search.bundle import Bundle
from search.config import get_settings
from search.observability import tracing
from search.pipeline import Components, Result
from search.query.parse import QueryParser
from search.serve import app as app_module
from search.serve.request_log import read

A = Bundle("emb-a", "ltr-a", "enc-a")
B = Bundle("emb-b", "ltr-b", "enc-b")
BROKEN = Bundle("emb-c", "ltr-c", "enc-c")


class FakeConn:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        return self

    def fetchone(self):
        return ({"build_id": "bm25-build"},)

    def fetchall(self):
        return []


class FakeLTR:
    def __init__(self, version: str) -> None:
        self.version = version


def fake_load_components(conn, settings, *, with_cross_encoder=True, bundle=None):
    bundle = bundle or app_module.bundles.current(conn, settings)  # as the real loader
    comps = Components(
        settings=settings,
        parser=QueryParser({}, set(), spelling=False),
        bi_encoder=object(),
        ltr=FakeLTR(bundle.ltr_model),
        emb={"version": bundle.embedding_version, "table": "t", "index_build_id": "hnsw"},
        bundle=bundle,
    )
    problems = ["vector_unavailable"] if bundle == BROKEN else []
    return comps, problems


def fake_pipeline(conn, vec_conn, comps, q, p, k, **kw):
    time.sleep(0.002)  # a request spans some time, so switches happen mid-request
    pid = f"result-of-{comps.ltr.version}"
    return Result([(pid, 1.0)], {pid: 1.0}, {}, "ltr", [], {})


@pytest.fixture
def swap_client(monkeypatch):
    pointer = {"bundle": A}
    monkeypatch.setattr(app_module, "connect", lambda *a, **kw: FakeConn())
    monkeypatch.setattr(app_module, "load_components", fake_load_components)
    monkeypatch.setattr(app_module, "run_pipeline", fake_pipeline)
    monkeypatch.setattr(app_module.bundles, "current", lambda conn, s: pointer["bundle"])
    monkeypatch.setattr(app_module.bundles, "shadow", lambda conn, s: pointer.get("shadow"))
    monkeypatch.setattr(get_settings().serve, "bundle_poll_s", 0.02)
    with TestClient(app_module.app) as client:
        yield client, pointer


def test_switch_under_load_has_zero_errors_and_never_mixes_versions(swap_client):
    client, pointer = swap_client
    stop = threading.Event()
    seen: list[tuple] = []
    errors: list[str] = []

    def hammer():
        while not stop.is_set():
            try:
                r = client.get("/search", params={"q": "red shoe"})
                body = r.json()
                seen.append(
                    (
                        r.status_code,
                        body["model_version"],
                        body["embedding_version"],
                        body["results"][0]["product_id"],
                    )
                )
            except Exception as e:  # any exception is a failed request
                errors.append(repr(e))

    threads = [threading.Thread(target=hammer) for _ in range(4)]
    for t in threads:
        t.start()
    for target in (B, A, B):  # switch, roll back, switch again
        time.sleep(0.3)
        pointer["bundle"] = target
    time.sleep(0.3)
    stop.set()
    for t in threads:
        t.join()

    assert errors == []
    assert len(seen) > 100
    assert {s[0] for s in seen} == {200}
    consistent = {
        ("ltr-a", "emb-a", "result-of-ltr-a"),
        ("ltr-b", "emb-b", "result-of-ltr-b"),
    }
    assert {s[1:] for s in seen} == consistent  # both served, never a mixed response
    assert client.app.state.search.live.comps.bundle == B


def test_bundle_that_loads_badly_is_not_switched_to(swap_client):
    client, pointer = swap_client
    state = client.app.state.search
    assert state.live.comps.bundle == A
    pointer["bundle"] = BROKEN
    assert state.poll_bundle() is False
    assert state.live.comps.bundle == A
    assert "loaded with problems" in state.last_reload_error
    assert client.get("/search", params={"q": "x"}).json()["model_version"] == "ltr-a"
    pointer["bundle"] = B
    assert state.poll_bundle() is True
    assert state.last_reload_error is None


def wait_for(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_shadow_scores_requests_off_the_request_path(swap_client, tmp_path):
    from search.serve.request_log import read

    client, pointer = swap_client
    state = client.app.state.search
    pointer["shadow"] = (B, 1.0)
    wait_for(lambda: state.live.shadow is not None)
    for _ in range(5):
        body = client.get("/search", params={"q": "red shoe"}).json()
        assert body["model_version"] == "ltr-a"  # responses come from the live bundle only
    shadow_log = tmp_path / "shadow.jsonl"
    wait_for(lambda: shadow_log.exists() and len(read(shadow_log)) == 5)
    rec = read(shadow_log)[0]
    assert rec["live"]["ltr_model"] == "ltr-a" and rec["shadow"]["ltr_model"] == "ltr-b"
    assert rec["overlap_at_10"] == 0.0  # the stub returns a different product per bundle
    pointer["bundle"] = B  # the candidate goes live: nothing left to shadow
    wait_for(lambda: state.live.comps.bundle == B and state.live.shadow is None)


def spans(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_api_exports_metrics_and_traces_each_request(swap_client):
    client, _ = swap_client
    s = get_settings().serve
    before = REGISTRY.get_sample_value("search_requests_total", {"status": "200"}) or 0.0
    r = client.get("/search", params={"q": "kettle"})
    assert r.status_code == 200
    body = client.get("/metrics").text
    assert REGISTRY.get_sample_value("search_requests_total", {"status": "200"}) == before + 1
    assert 'search_serving_bundle_info{embedding_version="emb-a",encoder="enc-a",' in body
    assert 'search_stage_seconds_bucket{le="0.005",stage="total"}' in body

    logged = read(s.request_log_path)[-1]
    assert logged["request_id"] == r.json()["request_id"]
    tracing.shutdown()  # flush the app's exporter (the app restarts tracing per lifespan)
    trace = [x for x in spans(s.trace_log_path) if x["trace_id"] == logged["trace_id"]]
    names = {x["name"] for x in trace}
    assert {"search", "parse", "fetch"} <= names
    root = next(x for x in trace if x["name"] == "search")
    assert root["parent_id"] is None
    assert root["attributes"]["request_id"] == logged["request_id"]
