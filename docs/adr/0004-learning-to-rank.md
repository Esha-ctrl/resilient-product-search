# ADR 0004: Learning to rank with LightGBM LambdaMART

- Status: accepted
- Date: 2026-12-14
- Phase: 2

## Context

Phase 1's BM25 uses hand-picked field boosts and cannot combine signals such as token
overlap, attribute matches or product text length. Phase 2 adds a learned reranker on top
of BM25. It must be trained on the train split only, use no label-derived features, and beat
the baseline on the eval set (principle 2), or it is removed.

## Decisions

### Model: LightGBM LambdaMART (`objective = lambdarank`)
- Fast to train (under 1 s on 50K pairs), cheap CPU inference, explainable through feature
  importance. It is the standard strong baseline for LTR on tabular features.
- `label_gain = [0, 0.01, 0.1, 1.0]` for grades I=0, C=1, S=2, E=3, which are **the official
  KDD Cup gains**. LambdaRank therefore optimises exactly the reported NDCG@10, rather than
  LightGBM's default exponential gains.
- Deterministic: `deterministic = true`, fixed `seed`, `num_threads`, no bagging or feature
  subsampling. The model version is a content hash of the model text (`ltr-<sha256[:12]>`).
  Retraining on the same machine produced the same version. **Across platforms it does not:**
  CI (Linux) trained `ltr-31725ab5396d`, while local (Windows) training produced
  `ltr-a5e0f89182d8`. Both give identical golden-set NDCG@10 (CI run 49297017261). The model
  text differs slightly (likely float formatting or split thresholds), so it is "deterministic
  per platform, equivalent across platforms". Exact replay therefore pins the model **file**,
  not just the training config (phase 5).
- Stored in LightGBM's text format (no pickle) under `models/ltr/<version>/` with
  `metadata.json`. `models/ltr/ACTIVE` names the version being served (alias switch).
- Runs and metrics are logged to MLflow (local SQLite store in `data/`, git-ignored).

### Training data (option A)
- 3,000 train-split queries, sampled with a seed: 2,500 for training and 500 for early stopping.
  **No test query is used for training, early stopping or tuning.**
- Their judged products must be in the catalog so BM25 features come from the same index that is
  serve from. So the default subset grows **100K → 150K** (95,060 labelled + 54,940 random
  fill). The alternative was computing features outside the catalog. That was rejected
  because the model would be trained on products the live system can never return.
- Candidates per training query: its judged products (official Task 1 setup).
  Unjudged products are **not** used as negatives, because unlabelled does not mean irrelevant.

### Features (`src/search/rank/features.py`)
- BM25: the phase 1 combined score plus one unboosted score per field (title, brand, bullet
  points, description). The model learns the field weights that phase 1 chose by hand.
- Text: query length, title length, bullet and description length (log), query-token overlap
  with the title and with any field, in-order bigram overlap with the title.
- Attributes: brand match, colour match, numeric-token match, size match, plus
  "query has X" flags.
- Content quality: field presence (brand, bullet points, description) and title length, scaled 0 to 1.
  This replaces phase 1's deferred content-quality score. It is computed from product fields only.
- All features are **pointwise** (they never depend on the other candidates), so one model
  serves both eval modes and production.
- No feature uses ESCI labels, label counts or test queries.

### Serving
- BM25 retrieves the top `rerank_depth = 100`, LTR reorders them, and the top k is returned.
  Ties are broken by `product_id`.
- If the model is missing or fails to load, the API serves BM25 order with
  `ltr_model_unavailable`. If reranking throws, it serves BM25 order with `reranker_failed`.
  Both cases are tested. A true per-stage timeout and circuit breaker come in phase 5.

## Results

See `reports/phase2_ltr/report.md` (generated) and `reports/phase2_ltr/feature_importance.md`.
In short, LTR beats BM25 + spelling in both modes and in every query segment, and the
paired-bootstrap 95% CI of the per-query NDCG@10 difference excludes zero. The cost is
latency: full-mode p95 goes up because feature extraction adds one database round trip and
Python tokenisation of up to 100 product texts.

Observations:
- `any_field_overlap` and `bm25_title` carry most of the gain. The model mainly learns
  "do all query tokens appear somewhere, and is the title a strong match".
- Early stopping picks a small model (about 20 trees). Training more rounds does not improve
  validation NDCG with these features. More expressive features (phase 3 embeddings and the
  cross-encoder) are the next lever, not a bigger GBDT.
- `brand_match`, `has_bullets` and `has_description` are never used. They overlap with
  other features (`bm25_brand`, the length features).

## Consequences
- The CI gate now gates the **served system** (`ltr`). CI retrains the model from scratch
  (deterministic) before gating.
- Recall@100 does not change in full mode: LTR only reorders BM25's top 100. Improving recall
  is phase 3's job (vector retrieval and fusion).
- BM25 numbers on the 150K catalog are lower than the phase 1 report (100K catalog), because
  there are more distractors. Comparisons are only made within the same report.
