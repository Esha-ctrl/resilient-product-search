# Runbook: failure cases and how to debug them

Format: symptom → root cause → fix → regression test. Only real cases hit while building this.

## 1. Dataset files are 133 bytes and fail to parse
- **Symptom:** the downloaded `shopping_queries_dataset_*.parquet` is a tiny text file; pyarrow fails.
- **Root cause:** the ESCI repo stores the parquet files in Git LFS. The GitHub contents API and
  raw URLs return the LFS *pointer* (`version https://git-lfs...`, `oid sha256:...`), not the data.
- **Fix:** download from `media.githubusercontent.com/media/<repo>/<commit>/...` and verify the
  SHA-256 and size against the LFS `oid` pinned in `src/search/config.py`. Ingest refuses to run
  on a mismatch (`ChecksumError`).
- **Regression test:** `tests/test_ingest_checksum.py`.

## 2. Planner warning: "not using Top K scan"
- **Symptom:** `WARNING: Query has LIMIT 100 but is not using Top K scan ... only partial prefix
  of ORDER BY can be pushed down`.
- **Root cause:** results are ordered by `score DESC, product_id` so that ties are broken deterministically.
  `product_id` is not indexed as a sortable fast field, so ParadeDB scores every match and Postgres
  sorts them (e.g. 3,022 matches for "wireless mouse", about 6 ms).
- **Fix (current):** accepted trade-off at 100K products (p95 full retrieval about 40 ms,
  `reports/phase1_baseline`). The warning is silenced only in batch eval
  (`SET paradedb.planner_warnings = off`). **If latency grows with catalog size:** index
  `product_id` with the literal tokenizer, as the warning suggests, and measure again.
- **Regression test:** `tests/test_api.py::test_live_search_is_deterministic` (integration).

## 3. Spelling correction changes correct words (open)
- **Symptom:** `seems → seeds`, `recent → regent`, `aircon → zircon`, `thred → three`.
- **Root cause:** the lexicon is built only from titles and brands of the 100K subset. Common
  English words that are missing from titles look like typos and get "corrected" to the most
  frequent term at edit distance 1.
- **Status:** open. Spelling is still a net gain (see the "Spelling correction impact" table in
  `reports/phase1_baseline/report.md`). **Fix to try next:** add bullet points and
  descriptions to the lexicon; keep the original token next to the correction (BM25 OR semantics).
  Accept only if NDCG improves on the eval set.
- **Regression test:** none yet. The per-query better/worse counts in every eval report track it.

## 4. Postgres unreachable
- **Symptom:** `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine`
  (Docker Desktop not running), or connection refused on 127.0.0.1:5432.
- **Behaviour:** the API starts anyway with spelling and brand detection disabled
  (`parser_resources_unavailable`), and `/search` returns **503 with `degraded: true`** and
  `fallbacks: ["postgres_unavailable"]` instead of a stack trace. Phase 5 adds cache-backed fallback.
- **Fix:** start Docker Desktop, then `docker compose up -d --wait`.
- **Regression test:** `tests/test_api.py::test_db_down_returns_clear_degraded_response`.

## 5. `uv add --exact` fails
- **Symptom:** `Usage: uv add --active <PACKAGES...>`.
- **Root cause:** `--exact` belongs to `uv sync`, not `uv add`.
- **Fix:** `uv add --bounds exact <pkg>` writes `pkg==x.y.z` to `pyproject.toml`.

## 6. LightGBM: "Model format error, expect a tree here" (Windows)
- **Symptom:** loading a freshly trained `model.txt` fails with `[LightGBM] [Fatal] Model format
  error, expect a tree here`.
- **Root cause:** `Path.write_text()` writes in text mode, which on Windows turns `\n` into
  `\r\n`. LightGBM's model parser does not accept CRLF.
- **Fix:** write the model with `newline="\n"` (`src/search/rank/train.py`).
- **Regression test:** CI trains and loads the model (`eval-gate` job). Locally, the integration
  test `test_live_ltr_is_used_when_model_is_active`.

## 7. MLflow rejects metric name `valid_ndcg@10`
- **Symptom:** `MlflowException: Invalid value "valid_ndcg@10" ... Names may only contain
  alphanumerics, underscores ...`.
- **Fix:** metric names are logged as `valid_ndcg_at_10`. The model metadata keeps `ndcg@10`.

## 8. Reranker fails at request time
- **Behaviour:** the API keeps BM25 order and returns `ranker: "bm25"`, `degraded: true`,
  `fallbacks: ["reranker_failed"]`. If no model can be loaded at startup: `ltr_model_unavailable`.
- **Debug:** check `models/ltr/ACTIVE` and that `metadata.json` feature names match
  `FEATURE_NAMES` (a mismatch raises on load instead of scoring with the wrong columns).
- **Regression tests:** `tests/test_api.py::test_live_reranker_failure_falls_back_to_bm25_order`,
  `tests/test_features.py::test_missing_model_degrades_instead_of_failing`.

## 9. ONNX export: `forward() got multiple values for argument 'use_cache'`
- **Symptom:** `torch.onnx.export` of the Hugging Face BERT model fails with
  `BertModel.forward() got multiple values for argument 'use_cache'`.
- **Root cause:** the exporter passes the example inputs positionally; the model's positional
  order does not match (`input_ids, attention_mask, token_type_ids` vs the forward signature).
- **Fix:** export a small wrapper module that takes the three tensors and calls the model with
  keyword arguments (`jobs/export_models.py`, `_Wrap`). Parity against sentence-transformers
  is checked before anything is written.

## 10. ONNX export: "Module onnx is not installed!"
- **Symptom:** `torch.onnx.export` raises `Module onnx is not installed!`.
- **Root cause:** recent torch needs the `onnx` package even for the TorchScript exporter.
- **Fix:** `onnx` is in the local-only `embed` dependency group. Serving
  and CI need only `onnxruntime`.

## 11. Catalog embedding is slow (~60 products/s)
- **Symptom:** `jobs/embed_catalog.py` logs about 60 products/s; 150K products take ~40 min.
- **Root cause:** unsorted batches are padded to the longest text in the batch (128 tokens),
  and other CPU-heavy work on the machine (tests, benchmarks) competes for the cores.
- **Fix:** batches are length-sorted inside `BiEncoder.encode` (results returned in input
  order); about 1.6x faster in isolation. The backfill is resumable, so it can be stopped and
  restarted. CI does not re-embed: it loads the released embeddings (ADR 0005).
- **Regression test:** `tests/test_pipeline.py` (encode order) and the CI gate.

## 12. Vector search, LTR or cross-encoder fails or is slow at request time
- **Behaviour:** the response stays 200 with `degraded: true` and one of `vector_unavailable`,
  `vector_timeout`, `reranker_failed`, `cross_encoder_failed`, `cross_encoder_timeout`
  (table in ADR 0005). `ranker` shows which stage produced the order.
- **Debug:** `timings_ms` per stage in the response; for vectors check
  `SELECT * FROM embedding_versions` and `build_meta['active_embedding_version']`; an LTR model
  trained on another embedding version is refused at load (`ltr_model_unavailable` in the log).
- **Regression tests:** `tests/test_pipeline.py` (one test per row).

## 13. Full evaluation takes many hours with no sign of progress
- **Symptom:** `jobs/evaluate.py` ran 17 hours overnight without output.
- **Root cause:** (1) the laptop slept overnight, pausing the job; (2) each query runs exact
  vector search over the catalog, LTR features for 100 candidates and the cross-encoder on up to
  100 products in two modes, about 2 CPU-hours awake for 2,000 queries; (3) no progress log.
- **Fix:** the eval loop logs progress, rate and time left every 100 query-modes. Run long jobs
  with the machine kept awake, and time a small sample before the full run.

## 14. Latency job crashed after measuring, and the shell reported success
- **Symptom:** `jobs/latency_curve.py` finished the curve, then raised
  `TypeError: search() takes 4 positional arguments ...` in the HNSW-recall step; no report was
  written, and the background command exited 0 because of a trailing `; tail`.
- **Root cause:** `vector.search` takes `ef_search` keyword-only; the job passed it
  positionally. All results were only written at the very end.
- **Fix:** keyword argument; the job writes `curve_partial.json` before the recall step; run
  with `python -u` and check the job's own exit code (`echo exit=$?`).

## 15. Training stats report no memory use on Windows
- **Symptom:** `peak_rss_mb` in `train_stats.json` was `null` for every run.
- **Root cause:** `K32GetProcessMemoryInfo` was called through `ctypes` without declared
  argument and return types; on 64-bit Windows the process handle was truncated and the call
  failed silently.
- **Fix:** explicit `argtypes` and `GetCurrentProcess.restype = c_void_p`
  (`src/search/train/bi_encoder.py`).
- **Regression test:** `tests/test_lora.py::test_peak_rss_is_measured`.

## 16. Bi-encoder fine-tuning on CPU is too slow
- **Symptom:** a short test run trained at only a few pairs per second, which would make the
  planned experiments take hours.
- **Root cause:** attention cost grows with sequence length, and products were padded to 128
  tokens; the default thread count did not use all cores.
- **Fix:** products truncated to 64 tokens in training only (128 at evaluation and serving),
  8 threads. A short benchmark (not kept as a report) showed roughly twice the throughput;
  bf16 autocast was slower on this CPU and is not used. Measured throughput per run is in
  `reports/phase4_finetune/`.

## 17. Gate job exited 1 after writing its report
- **Symptom:** `jobs/gate_finetuned.py` exited with code 1 after a 28-minute run.
- **Root cause:** after writing `summary.json` and `report.md`, it printed the report to a
  console using the Windows `cp1252` encoding, which cannot encode `Δ`
  (`UnicodeEncodeError`). The written files were complete.
- **Fix:** jobs write reports as UTF-8 files and print only the file path. Results are
  checked from the files, and the job's own exit code is always inspected (case 14).

## 18. LTR timeouts under concurrent load
- **Symptom:** during the swap demo (`reports/phase5_swap/`) a few responses carried
  `reranker_timeout` and were served in fused order.
- **Root cause:** four concurrent clients plus shadow scoring share one 8-core laptop; LTR
  feature queries and scoring then occasionally exceed the 500 ms budget.
- **Behaviour:** correct: the request is cancelled and degrades instead of failing, and the
  circuit breaker would open if it persisted. Watch the fallback rate (observability); raise
  `resilience.ltr_timeout_ms` or scale out if the rate grows. Shadow scoring visibly raises
  latency on shared CPU, so keep its sample rate low and its duration short.

## 19. Swap demo reported "mixed-version" responses that were fallbacks
- **Symptom:** the first demo run counted 4 responses as serving mixed versions.
- **Root cause:** the check required the exact (LTR model, embedding version) pair; responses
  that fell back after an LTR timeout correctly report no LTR model, so they matched neither
  bundle. The request log showed all 4 were `reranker_timeout` responses from the old bundle.
- **Fix:** a response belongs to a bundle when its embedding version matches and its LTR model
  is that bundle's or absent; degraded responses are counted in their own column.

## 20. Grafana would start with its default password
- **Symptom (caught in review, before first start):** with `GF_SECURITY_ADMIN_PASSWORD` set
  from an empty or missing variable, Grafana falls back to its default `admin` password.
  Making the variable required instead broke `docker compose up` for the database-only stack
  and CI, which do not run Grafana.
- **Fix:** Grafana reads its password from a generated, git-ignored file
  (`GF_SECURITY_ADMIN_PASSWORD__FILE`, compose secret `secrets/grafana_admin_password`);
  compose checks the file only when Grafana starts.
  Generate it once (never printed):
  `uv run python -c "import pathlib, secrets; p = pathlib.Path('secrets'); p.mkdir(exist_ok=True); (p / 'grafana_admin_password').write_text(secrets.token_urlsafe(32))"`
- **Regression check:** `jobs/observability_check.py` asserts in its report that anonymous
  access and `admin/admin` both get HTTP 401.

## 21. Dashboard error rate showed "no data" instead of 0
- **Symptom:** with no failed requests the error-rate panel (and the observability report)
  showed no value.
- **Root cause:** a counter series exists only after its first increment, so
  `sum(rate(search_requests_total{status=~"5.."}[1m]))` returns an empty result, and an empty
  result divided by anything is still empty.
- **Fix:** `(... or vector(0)) / ...`, so the rate is 0 when there are requests but no errors.

## 22. Under overload the LTR circuit breaker stays open and ranking quality drops
- **Symptom:** in the load test (`reports/phase5_load/`) at the highest user count almost
  every response was degraded with `reranker_circuit_open`; throughput rose and latency
  stopped growing, but results were served in fused (RRF) order without LTR.
- **Root cause:** saturation, not a fault. Throughput levels off from a few concurrent users;
  beyond that requests queue and the Postgres-bound stages (LTR feature queries, BM25, fetch)
  slow down together. LTR passes its time budget, five consecutive timeouts open the
  breaker, and each half-open trial request under the same load times out again.
- **Behaviour:** as designed for a fault (degrade, never fail), and it acts as load
  shedding: skipping LTR is what kept errors at zero. For overload it is a blunt tool: a
  quality drop for every request instead of a slower answer for some.
- **Options, by cost:** fewer LTR candidates or a cheaper feature query (less database work
  per request); a connection pool (each request currently opens its own connections); admission
  control (reject or queue beyond the measured saturation point, with a 503 and Retry-After);
  more API and database capacity. Each needs a before/after run of `jobs/load_test.py`.
- **Watch:** the dashboard's fallback-rate and circuit-breaker panels; a breaker that opens
  with no error in the logs points to load, not to a broken stage.

## 23. While Postgres is down, every request waits for the connect timeout
- **Symptom:** in the chaos test (`reports/phase5_chaos/`) requests during the Postgres
  outage were answered from the last-good cache with no errors, but p95 latency rose to about
  the connect timeout (`resilience.connect_timeout_s`, 2 s) and throughput fell.
- **Root cause:** there is no circuit breaker in front of Postgres itself: each request tries
  to connect, waits for the timeout, then falls back to the cache.
- **Options:** a Postgres breaker that serves the cache immediately while open (one trial
  connection per cool-down), or a lower connect timeout. Either needs a before/after chaos
  run; neither is implemented.
