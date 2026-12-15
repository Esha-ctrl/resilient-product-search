"""Prometheus metrics for the search API (phase 5), exposed at GET /metrics.

Rates and percentiles are computed in Prometheus from these counters and histograms
(dashboards/search.json): request rate and error rate by status, p50/p95/p99 latency per
stage, fallback rate by type (cache hit rate = served_from_cache / postgres_unavailable),
degraded and zero-result rates, circuit breaker state and the live serving bundle.
"""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS = Counter("search_requests_total", "Search requests by HTTP status", ["status"])
STAGE_SECONDS = Histogram(
    "search_stage_seconds",
    "Latency per pipeline stage ('total' = whole request)",
    ["stage"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
)
FALLBACKS = Counter("search_fallbacks_total", "Fallbacks that fired, by type", ["fallback"])
DEGRADED = Counter("search_degraded_total", "Responses served degraded")
ZERO_RESULTS = Counter("search_zero_results_total", "Responses with no results")
CIRCUIT_OPEN = Gauge(
    "search_circuit_open", "1 if the stage's circuit breaker is not closed", ["stage"]
)
BUNDLE = Gauge(
    "search_serving_bundle_info",
    "Live serving bundle (value 1)",
    ["embedding_version", "ltr_model", "encoder"],
)
SHADOW_DROPPED = Counter("search_shadow_dropped_total", "Shadow scoring skipped: pool busy")


def observe(status: int, timings_ms: dict[str, float], fallbacks: list[str], n_results: int):
    REQUESTS.labels(str(status)).inc()
    for stage, ms in timings_ms.items():
        STAGE_SECONDS.labels(stage).observe(ms / 1000)
    for f in fallbacks:
        FALLBACKS.labels(f).inc()
    if fallbacks:
        DEGRADED.inc()
    if n_results == 0:
        ZERO_RESULTS.inc()


def set_breakers(breakers: dict) -> None:
    for stage, b in breakers.items():
        CIRCUIT_OPEN.labels(stage).set(0 if b.state == "closed" else 1)


def set_bundle(bundle) -> None:
    BUNDLE.clear()
    if bundle is not None:
        BUNDLE.labels(bundle.embedding_version or "", bundle.ltr_model or "", bundle.encoder).set(1)


def exposition() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
