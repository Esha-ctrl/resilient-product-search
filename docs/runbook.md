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
- **Root cause:** we order by `score DESC, product_id` so that ties are broken deterministically.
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
