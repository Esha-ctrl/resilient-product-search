# ADR 0005: Embeddings, hybrid retrieval, cross-encoder rerank, LLM judge

- Status: accepted
- Date: 2026-12-14
- Phase: 3

Measured results live in generated files; this ADR links to them and does not repeat numbers:
`reports/phase3_hybrid/`, `reports/phase3_latency/`, `reports/llm_judge/`, `docs/cost-model.md`.

## Context

Phase 2 (BM25 + LambdaMART) is the baseline to beat (principle 2). BM25 fails when the query
and the product use different words (synonyms, paraphrases), which an embedding model can
cover. A cross-encoder scores the query and product together and is usually the strongest
ranker, but it is also the most expensive, so its depth has to be chosen from a measured
latency/quality curve.

## Decisions

### Models (pinned, safetensors only)

| Role | Model | Revision |
|---|---|---|
| Bi-encoder (384 dims) | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Cross-encoder | `cross-encoder/ms-marco-MiniLM-L6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |

Small (6 layers, ~22M parameters) so CPU serving is cheap; both are Apache-2.0.

### Serving: project-built ONNX export, no torch at request time

`jobs/export_models.py` (dependency group `embed`, local only) downloads the pinned
safetensors, exports with `torch.onnx.export` (opset 17), and checks parity against
sentence-transformers (max abs diff threshold 1e-4) before writing. Serving and CI use only
`onnxruntime` + `tokenizers`. Options considered:

- sentence-transformers at serving time: pulls torch (~1 GB wheels, larger attack surface)
  into the API and CI. Rejected.
- Pre-exported ONNX files from the Hub: third-party export that cannot be verified. Rejected.

Mean pooling and L2 normalisation are done in numpy, matching the sentence-transformers
pooling config. Batches are length-sorted to cut padding (about 1.6x faster on the catalog).

### Storage: pgvector `halfvec(384)`, one table per embedding version

- `embedding_versions` registry (status building / ready / retired) and one table
  `emb_<version>` per version, with an HNSW index (`halfvec_cosine_ops`, m=16,
  ef_construction=64). The active version is a pointer in `build_meta`.
- A version id is `<model>-<revision[:8]>-<doc text version>`, so changing the model *or*
  the text that is embedded produces a new version. This is the base for the phase 5
  zero-downtime swap (build next to the old one, switch the pointer, keep the old one).
- `halfvec` halves storage vs float32 (see `docs/cost-model.md`).
- Backfill is resumable and idempotent: it embeds only products missing from the table.

### Retrieval: BM25 and vector in parallel, reciprocal rank fusion

- RRF (k=60) instead of score blending: BM25 and cosine scores are on different scales, and
  RRF needs no tuning. Ties are broken by `product_id` (determinism).
- Serving uses HNSW with a fixed `ef_search` (config); evaluation uses exact search, so
  offline numbers do not depend on the graph. HNSW recall against exact search is reported in
  `reports/phase3_latency/`.
- Brand / colour filters are applied in BM25 SQL; vector hits are kept only if they pass the
  same filter.

### Rerank: LTR v2 with a `cosine` feature, then optional cross-encoder

- The LambdaMART model gets one new feature, the query-product cosine. It is computed for
  every candidate (also BM25-only ones). Models select their feature columns by name, so a
  phase 2 model still runs next to a phase 3 model. An LTR model records the embedding
  version it was trained with, and the API refuses to load it against a different one.
- Cross-encoder depth k is chosen from the curve in `reports/phase3_latency/report.md`; the
  chosen value and its reason are recorded in the README and in `EmbedConfig.ce_depth`.

### Fallbacks (principle 7)

| Failure | Behaviour | `fallbacks` value |
|---|---|---|
| Query encoder / vector search error | BM25 only | `vector_unavailable` |
| Vector branch slower than `vector_timeout_ms` | BM25 only | `vector_timeout` |
| LTR error (or needs cosine but no vectors) | fused order | `reranker_failed` |
| Cross-encoder error | LTR order | `cross_encoder_failed` |
| Cross-encoder slower than `ce_timeout_ms` | LTR order | `cross_encoder_timeout` |
| Postgres error | 503 with `degraded` body | `postgres_unavailable` |

Timeouts use futures on a shared worker pool: a stage that misses its budget keeps running
in the background and its result is discarded. Each row is unit-tested in
`tests/test_pipeline.py`.

### CI without torch

CI downloads the ONNX exports and the exported embeddings from a GitHub release of this
private repo, checks each file against the sha256 in the committed `artifacts.lock.json`,
loads the embeddings, builds HNSW, retrains LTR and runs the golden gate. Re-embedding 150K
products on a CI runner would take most of an hour per run.

### LLM judge for unjudged results (offline only)

`claude-opus-5-5`, prompt `src/search/eval/prompts/judge_v1.txt`, structured JSON output with
the four ESCI labels, effort `low`. Validated on 200 ESCI-labelled train pairs (50 per label)
before its numbers are used. Every request and raw response is cached in
`data/llm_judgements.jsonl`; reports are reproduced by replaying the cache. Server-side
refusal fallbacks are **not** enabled: a fallback would answer with a different model, which
breaks the pinned-model rule. A refusal is recorded and excluded from the counts. The judge is
never imported by serving code (tested).

## Consequences

- Two more model artifacts to version and ship; the release-asset + lock-file flow handles it.
- Query encoding adds a few ms per request, run in parallel with BM25.
- Changing `doc_text()` requires bumping `doc_text_version` and re-embedding.
- The cross-encoder is English-only and trained on MS MARCO web passages, not products;
  fine-tuning it on ESCI is phase 4.
