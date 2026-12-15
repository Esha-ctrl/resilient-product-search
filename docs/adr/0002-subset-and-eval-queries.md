# ADR 0002: Product subset and evaluation queries

- Status: accepted
- Date: 2026-12-14
- Phase: 1

## Context

The evaluation rules ([principles](../principles.md) §3) call for a configurable product subset (default 100,000) that contains
**every labelled product of every query used in evaluation**, filled up with seeded random
products, and never drops a labelled product to hit the size target.

Measured on the pinned dataset (ESCI commit `7916cdf6ab`, US locale, `small_version == 1`):

| Split | Queries | Judgements | Distinct products |
|---|---|---|---|
| train | 20,888 | 419,653 | 351,961 |
| test | 8,956 | 181,701 | 164,900 |

Using all 8,956 test queries would need 164,900 labelled products, more than the
100,000 default. The constraints cannot all hold at once.

## Options

1. Raise the default subset to about 200K products. All test queries are evaluated, but the
   catalog no longer fits the "runs on a laptop" goal as comfortably, and phase 3
   embedding costs double.
2. **Evaluate on a fixed, seeded sample of test queries** and keep the subset at 100K.
3. Drop labelled products. This is ruled out: it would bias the evaluation.

## Decision

Option 2.

- `subset.n_eval_queries = 2000`: a seeded random sample (`seed = 42`) of US small-version
  **test** queries. These 2,000 need 39,881 labelled products. The other 60,119 are a seeded
  random fill from all US products.
- `subset.n_golden_queries = 200`: a seeded sample (`seed + 1`) **of the eval queries**,
  used by the CI gate.
- `choose_subset` raises an error instead of dropping labelled products when the size is too
  small (tested in `tests/test_subset.py`).
- All US small-version queries and judgements (both splits) are stored, so phase 2 can add
  train queries. Their labelled products are not guaranteed to be in the catalog yet.
- Everything is in `src/search/config.py` and recorded in `build_meta` on every ingest.

## Consequences

- Reported numbers are for **2,000 of 8,956 test queries**. This is a sample, not the full
  test set. Every report says so.
- About 40% of the catalog is labelled for eval queries. That share is far higher than in a
  real catalog, so full-retrieval numbers are optimistic about how often judged products
  appear. The unjudged rate is reported next to every full-mode NDCG.
- Phase 2 (LTR on train queries) must extend the subset with the labelled products of its
  training queries, or compute BM25 features outside the catalog. This is decided in phase 2.
- Scaling up means raising `subset.size` and `subset.n_eval_queries` together.

## Update 2026-12-14 (phase 2)

The default subset grew to **150,000** products so that it also holds the judged products of
3,000 train-split LTR queries (2,500 train / 500 early-stopping). The eval sample is
unchanged: same seed, same 2,000 test queries, same 200 golden queries. Required labelled
products: 95,060, plus 54,940 random fill. See ADR 0004.
