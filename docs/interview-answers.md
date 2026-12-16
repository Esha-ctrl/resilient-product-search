# Short answers to the design questions

Two or three sentences per question, for a quick read. Every claim links to the code or to a
generated report; the measured numbers are in the [README](../README.md#results-at-a-glance)
tables, which are filled from [`reports/`](../reports/) by a script.

**1. Design end to end; bottlenecks.** Rules-based query parsing, BM25 and vector search in
parallel, reciprocal rank fusion, a LightGBM ranker, all on one Postgres; offline jobs ingest,
index, train, evaluate and promote. Under load the Postgres-bound stages (ranker features,
BM25) saturate first; offline, re-embedding the catalog is the slowest step.
[README §1](../README.md#1-can-you-design-a-system-end-to-end-what-are-the-bottlenecks),
[load test](../reports/phase5_load/report.md).

**2. Cost.** Measured in resources, not prices: storage per component scaled to 1M products,
API CPU per 1,000 queries, re-embedding throughput. The biggest lever is rerank depth, then
vector precision (`halfvec`), then dimensions; caching cannot be sized without real traffic.
[Cost model](cost-model.md).

**3. Latency vs quality.** Measure the curve, then choose: the cross-encoder multiplies p95
latency and CPU for a gain that shows only in the evaluation mode blurred by unlabelled
results, so it is off. Parallel retrieval, HNSW, ONNX on CPU and per-stage timeouts keep the
served path fast. [Latency curve](../reports/phase3_latency/report.md).

**4. Self-hosted LLM?** Not needed: no LLM in the request path. One offline use, an LLM judge
for unlabelled results, validated against human labels first, cached, and reported
separately. Self-host only for data that cannot leave, very high volume, or latency an API
cannot meet. [Judge validation](../reports/llm_judge/validation.md).

**5. Fine-tuning on behaviour; serving.** (Simulated) clicks become weighted training pairs;
an own PyTorch loop fine-tunes the bi-encoder with InfoNCE, checked against
sentence-transformers; full, frozen-layer and LoRA variants are compared. The model is
exported to ONNX and served on CPU as part of a versioned bundle with its embeddings and
ranker. [Fine-tuning report](../reports/phase4_finetune/report.md),
[training loop](../src/search/train/bi_encoder.py).

**6. Dataset, loss, MLOps.** Train split only, fixed golden set, a catalog that keeps every
labelled product of the evaluation queries, BM25-mined hard negatives. LambdaRank for the
ranker (list-wise, targets NDCG), InfoNCE for the bi-encoder, binary cross-entropy for the
cross-encoder. MLflow runs, content-hashed versions, CI gate on golden-set NDCG, promotion
behind a gate fixed in advance. [ADR 0006](adr/0006-feedback-loop-fine-tuning.md).

**7. Database.** Postgres only (ParadeDB image): catalog, BM25 (`pg_search`) and vectors
(`pgvector`) in one place, one backup, no sync job. No Redis: no measured repetition to
justify it. [ADR 0001](adr/0001-stack.md).

**8. Metrics.** NDCG@10, MRR, recall@100 and unjudged rate in two evaluation modes and per
query segment, with bootstrap confidence intervals; per-stage latency percentiles, error,
fallback, degraded and zero-result rates; storage and CPU cost.
[Metrics code](../src/search/observability/metrics.py), [evaluation](../src/search/eval/).

**9. Monitoring and debugging.** A Grafana dashboard on Prometheus metrics, an OpenTelemetry
span per stage, and a request log with everything a result depends on, keyed by trace id.
Debug with `explain=true`, replay logged requests, and follow the runbook.
[Runbook](runbook.md), [dashboard](../dashboards/search.json).

**10. Feedback loop.** Log impressions with positions, simulate clicks with a position-based
model on train queries only, correct position bias with inverse propensity weighting, test the
correction against a known bias, and always compare off-the-shelf, label-trained and
click-trained models, because the clicks are derived from labels.
[Click report](../reports/phase4_clicks/report.md), [gate](../reports/phase4_gate/report.md).

**11. Determinism.** Pinned versions and parameters, seeds, no sampling, ties broken by
product id, an id for every index build, and a request log complete enough to replay any
result; a CI test checks identical results for identical requests.
[ADR 0007](adr/0007-production-hardening.md), [replay](../jobs/replay.py).

**12. Zero-downtime embedding swap.** New version in its own table, resumable backfill,
dual-write, a ranker retrained on the new cosines, shadow scoring, then one atomic pointer
switch picked up by hot reload; rollback is the same switch. Shown under load with no
errors. [Swap report](../reports/phase5_swap/report.md), [bundle](../src/search/bundle.py).

**13. Fallbacks.** Ranker down: fused order. Vector down: BM25 only. Postgres down: last good
response, else a clear 503. Circuit breakers skip failing stages; every response says whether
it is degraded and why. [Chaos test](../reports/phase5_chaos/report.md).

**14. Without LLMs or vector databases.** BM25 with field boosts, rules and gazetteers for
spelling and attributes, and a gradient-boosted ranker on hand-built features: the baseline
rows of the quality table. [ADR 0003](adr/0003-classical-baseline.md),
[BM25 by hand](fundamentals/bm25.md).

**15. Tokenization and embeddings from scratch.** BPE trained on product titles and compared
with WordPiece; a two-tower model trained with InfoNCE and compared with BM25 and MiniLM.
[Tokenization](fundamentals/tokenization.md), [embeddings](fundamentals/embeddings.md).

**16. What happens during fine-tuning.** Forward, loss, backward, clip, AdamW step,
warmup + cosine learning rate; a small learning rate, frozen layers or LoRA limit how far the
pretrained weights move.
[Explained](fundamentals/embeddings.md#what-actually-happens-during-fine-tuning),
[measured](../reports/phase4_finetune/report.md).
