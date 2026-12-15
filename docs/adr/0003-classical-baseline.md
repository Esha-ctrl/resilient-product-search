# ADR 0003: Classical baseline (BM25 + rule-based query parsing)

- Status: accepted
- Date: 2026-12-14
- Phase: 1

## Context

Phase 1 must not use any neural models. It needs field-weighted BM25, rule-based query
parsing, attribute filters, and a measured baseline in both evaluation modes.

## Decisions

### BM25 via `pg_search`, field boosts at query time
- One `paradedb` index over `product_id, title, brand, color, bullet_point, description`.
- Query: a disjunction (`|||`) of the query text against each field, with boosts
  **title 3.0 > brand 2.0 > bullet points 1.5 > description 1.0** (`src/search/config.py`).
- The boost values were **chosen a priori and not tuned** (never on test data). Phase 2
  (LTR) learns per-field weights from the train split. Tuning these hand boosts would be
  wasted effort.
- Ties are broken by `product_id` (determinism, principle 6). Cost: ParadeDB cannot use its
  Top-K pushdown for this ORDER BY (planner warning, see runbook case 2). At 100K products,
  p95 full-retrieval latency is still about 40 ms (reports/phase1_baseline).
- Filters (`brand`, `color`) use `&&& ...::pdb.const(0)`. They restrict the result set
  without changing scores.

### Query parsing: rules and catalog-derived dictionaries
- Normalisation: NFKD + strip accents, lower case, alphanumeric tokens (`src/search/text.py`).
- Spelling: Norvig-style, edit distance 1, against a lexicon of title + brand terms with
  frequency ≥ 3. Only alphabetic tokens of length ≥ 4 that are not already in the lexicon are
  corrected. Candidates are ranked by frequency, with ties broken by term. Edit distance 2 was
  not used: it is about 50× more candidates per token in pure Python, too slow for the request path.
- Brands: gazetteer of normalised brand names with ≥ 5 products. The longest n-gram match wins.
  Used for explain and for query segments, **not** as an automatic filter, because a wrong
  brand filter removes every relevant result.
- Colours (fixed list) and sizes (regex with units, `size N`, apparel sizes) are extracted for
  explain. They are not used for automatic filtering in phase 1.

### Spelling stays on because it was measured to help
From `reports/phase1_baseline/report.md` (2,000 eval queries): NDCG@10 rerank 0.6947 → 0.6979,
full 0.3628 → 0.3683 with spelling on. Some corrections are wrong (runbook case 3). The
report's "Spelling correction impact" table counts helped and hurt queries, so this is a small
net gain, not a clean win.

### No popularity prior; content-quality score deferred
ESCI has no sales, ratings or click data, so there is no popularity prior. The optional
content-quality score (computed from product fields only, never from labels) is **deferred
to phase 2**. There it becomes one LTR feature, and its value is measured by feature
importance instead of a hand-tuned score multiplier.

## Known limitations (phase 1)
- API container in docker-compose. It needs a pinned, official Python base image and the uv
  image, which are not chosen yet. The API runs on the host with `uv run uvicorn`.
- Spelling lexicon from bullet points and descriptions (would fix runbook case 3).
- Automatic attribute filters from parsed colour, size and brand (needs a measured precision first).
