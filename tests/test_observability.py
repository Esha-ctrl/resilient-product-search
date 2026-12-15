"""Metrics and tracing (phase 5): per-stage spans, thread propagation, /metrics content."""

import json
from concurrent.futures import ThreadPoolExecutor

from prometheus_client import REGISTRY

from search.observability import metrics, tracing


def spans(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_spans_on_worker_threads_join_the_request_trace(tmp_path):
    path = tmp_path / "traces.jsonl"
    tracing.setup(path)
    try:
        with ThreadPoolExecutor(1) as pool, tracing.span("search") as root:

            def stage():
                with tracing.span("vector", table="t"):
                    return tracing.current_trace_id()

            in_thread = pool.submit(tracing.bind(stage)).result()
            unbound = pool.submit(tracing.current_trace_id).result()
            trace_id = tracing.current_trace_id()
            assert root.is_recording()
    finally:
        tracing.shutdown()  # flushes
    assert in_thread == trace_id
    assert unbound is None  # without bind, a pool thread has no request context
    by_name = {s["name"]: s for s in spans(path)}
    assert by_name["vector"]["parent_id"] == by_name["search"]["span_id"]
    assert by_name["vector"]["trace_id"] == by_name["search"]["trace_id"] == trace_id
    assert by_name["vector"]["attributes"] == {"table": "t"}


def test_tracing_off_is_a_no_op(tmp_path):
    tracing.setup(None)
    with tracing.span("search"):
        assert tracing.current_trace_id() is None


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_observe_counts_status_stages_fallbacks_and_zero_results():
    before = (
        value("search_requests_total", status="200"),
        value("search_stage_seconds_count", stage="ltr"),
        value("search_fallbacks_total", fallback="reranker_timeout"),
        value("search_degraded_total"),
        value("search_zero_results_total"),
    )
    metrics.observe(200, {"ltr": 120.0, "total": 300.0}, ["reranker_timeout"], 0)
    after = (
        value("search_requests_total", status="200"),
        value("search_stage_seconds_count", stage="ltr"),
        value("search_fallbacks_total", fallback="reranker_timeout"),
        value("search_degraded_total"),
        value("search_zero_results_total"),
    )
    assert [a - b for a, b in zip(after, before, strict=True)] == [1, 1, 1, 1, 1]
