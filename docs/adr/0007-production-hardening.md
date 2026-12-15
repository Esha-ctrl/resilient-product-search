# ADR 0007: Production hardening: fallbacks, replay, zero-downtime model swap

- Status: accepted
- Phase: 5

Measured results live in generated files; this ADR links to them and does not repeat numbers:
`reports/phase5_swap/`, `reports/phase5_observability/`, `reports/phase5_load/`, `reports/phase5_chaos/`.

## Context

Phases 1-4 built a search system whose quality is measured. Phase 5 makes it survive
failures and change: a slow or broken dependency must degrade the answer, not break it
(principle 7); any result must be explainable and reproducible later (principle 6); and the
embedding model must be replaceable while traffic is served.

## Decisions

### Fallback matrix

| Failure | Behaviour | Response flag |
|---|---|---|
| Vector search or query encoder down / slow | BM25 only | `vector_unavailable` / `vector_timeout` |
| LTR reranker down / slow | Fused (RRF) order; the running query is cancelled | `reranker_failed` / `reranker_timeout` |
| Cross-encoder down / slow (when enabled) | Previous order | `cross_encoder_failed` / `cross_encoder_timeout` |
| A stage keeps failing | Circuit breaker skips it for a cool-down, then one trial request | `*_circuit_open` |
| Postgres slow or down | Last healthy response for the same request, else a clear 503 | `postgres_unavailable`, `served_from_cache` |
| Redis down | Not applicable: no Redis (below) | — |

Every response carries `degraded` and the list of fallbacks that fired.

- **Circuit breakers** (`src/search/resilience.py`), one per optional stage: a timeout only
  bounds one request; under a persistent fault every request would still wait for it. After
  N consecutive failures the stage is skipped until a cool-down passes, then a single trial
  request decides whether it is back. A vector outage is not counted against the LTR breaker,
  so one fault does not open two breakers.
- **Last-good cache, in-process, not Redis.** ESCI has one row per unique query, so query
  repetition, the only reason for a shared result cache, cannot be measured. A bounded LRU of
  the last healthy response per request covers the "Postgres slow" row without a new service.
  The serving versions are part of the key, so a cached answer is exactly what the current
  system served. Redis is added when real traffic shows repetition.
- **Postgres connect timeout**, so a hung database cannot block a request indefinitely.

### Request log and exact replay

Every request is logged as one JSON line with everything a result depends on: query and
parameters, BM25 index build, embedding version, HNSW index build, LTR model, search
settings, fallbacks, timings, and result IDs with scores. Responses carry a `request_id`.
`jobs/replay.py` re-runs logged requests and requires identical IDs, order and scores;
requests that were degraded when served are skipped (their failure was transient), and
requests from other versions are reported as version mismatches. The integration suite,
which runs in CI, replays a set of logged queries, so non-determinism fails the build.

### Serving bundle and zero-downtime swap

The LTR model uses the bi-encoder cosine as a feature, so it fits only the embedding version
it was trained on, and query vectors must come from the encoder that embedded the documents.
These three are one **serving bundle** behind one pointer (`src/search/bundle.py`):

1. **Register and backfill** the new embedding version in its own table (resumable job),
   build its HNSW index, train an LTR model on its cosines. Nothing changes for serving.
2. **Dual-write** (`upsert_embeddings`): a product written during the backfill is embedded
   for every version being built or served. The backfill inserts without overwriting, so
   whichever runs first, a product ends with the embedding of its newest text.
3. **Shadow scoring**: a sampled share of live requests is also scored on the candidate
   bundle in a small separate pool, after the response is built; work is dropped, never
   queued, when the pool is busy. Comparisons go to a shadow log.
4. **Switch**: `activate` validates the bundle (version ready, LTR trained on it, encoder
   sha256 and model identity) and switches the pointer in one transaction, keeping the
   previous bundle. The API polls the pointer, loads the new bundle off the request path and
   swaps one immutable snapshot; in-flight requests finish on their bundle. A bundle that
   loads with problems is not switched to.
5. **Rollback** is the same switch back. The old version's table stays until it is retired
   explicitly.

Identity of own models: an exported fine-tuned encoder is named by the sha256 of its weights
(repo `local/<run>`), so the embedding version, encoder manifest and bundle check all refer to
the exact checkpoint.

### Observability

- **Metrics: Prometheus** (`src/search/observability/metrics.py`, `GET /metrics`): requests by
  status, a latency histogram per stage and for the whole request, fallbacks by type,
  degraded and zero-result counts, circuit breaker state, the live serving bundle and dropped
  shadow work. Percentiles and rates are computed in Prometheus, so the API keeps only
  counters. Histograms rather than summaries, because summaries cannot be aggregated across
  instances.
- **Traces: OpenTelemetry**, one span per stage under a `search` root span, with the model,
  table and candidate counts as attributes. Stages on worker threads are attached to the
  request's span explicitly (thread pools do not inherit context). Spans are written as JSON
  lines; the request log stores each request's `trace_id`, so a slow or wrong result leads
  from the log to its stage timings. No trace backend (Jaeger, Tempo) is run: at one instance
  the file answers the same questions, and an OTLP exporter can replace it without touching
  the instrumentation.
- **Dashboard: Grafana**, provisioned read-only from `dashboards/search.json`. The monitoring
  services are an opt-in compose profile so the default stack and CI stay database-only.
  Grafana's admin password is a generated, git-ignored secret file: an empty password
  variable would silently fall back to Grafana's default password.
- `jobs/observability_check.py` runs the API under load and records what Prometheus, Grafana
  and the traces actually show.

### Load testing

**Locust** (`loadtests/locustfile.py`, dev dependency) drives the API in a closed loop with
golden-set queries; `jobs/load_test.py` steps the number of concurrent users and combines the
client view (throughput, p50/p95/p99, failures) with the server view read from the API's own
`/metrics` before and after each step (p95 per stage, fallbacks). The per-stage numbers show
which stage saturates first; findings and options are in runbook case 22.

### Chaos testing

`jobs/chaos_test.py` breaks one dependency at a time under continuous traffic: stops the
Postgres container, holds an exclusive lock on the active embedding table (the vector index
becomes unreachable), terminates the API's database sessions every second, and stops the
monitoring services. Faults are injected without changing data and are always undone. Every
response is classified (ok, degraded, the documented 503, or error) and the run fails on any
error. It uses plain HTTP clients rather than Locust so that each response body can be
classified. Findings: runbook cases 22-23.

## Consequences

- Failures degrade instead of failing, each with a test per matrix row.
- Any logged result can be reproduced or shown to differ, with the version that changed.
- A model swap is a pointer switch with a validated, instant rollback; the demo in
  `reports/phase5_swap/` measures errors, version consistency and switch delay under load.
- Cost: each embedding version keeps its own table and HNSW index until retired (sizes in
  `docs/cost-model.md`); the switch takes effect within one poll interval plus load time.
- Each stage's latency, every fallback and the serving bundle are visible on one dashboard,
  and any request's trace can be found from its log line.
- Not covered: multi-instance coordination (each API instance polls on its own, so instances
  switch within one poll interval of each other); alerting rules; trace and log rotation
  (the JSON-lines files grow until rotated or shipped to a backend).
