# Resilient Product Search

A production-style product search engine on the Amazon Shopping Queries Dataset (ESCI),
built to show **fundamentals and resilience, not flashiness**: classical information
retrieval first, every later component kept only if it beats the measured baseline, no LLM in
the request path, and every stage able to fail without taking search down.

- **Every number is generated.** Results come from scripts and land in [`reports/`](reports/);
  the tables in this README are filled from those files by
  [`jobs/render_readme.py`](jobs/render_readme.py), and a test fails if they drift apart.
- **Clicks are simulated.** There are no real users; the feedback loop runs on a documented
  click model and is presented as a working pipeline, not as proof that clicks improve search.
- **Latency is laptop latency.** Client, API and Postgres share one machine; compare numbers
  with each other, not with production.

**Demo: https://esha-ctrl.github.io/resilient-product-search/** ([source](demo/index.html)), a single static page with the real
responses of the running system for the golden test queries, recorded by
[`jobs/build_demo.py`](jobs/build_demo.py): pick a query, see how it was parsed, ranked and
timed, then pull the plug on vector search and see the same query answered by the fallback.

[![Demo: the same query answered while the vector index is locked: degraded banner,
keyword-only results with their ESCI labels, and the vector stage timing out after 1 s](docs/img/demo-unplugged.png)](https://esha-ctrl.github.io/resilient-product-search/#q=20+inch+range+hood&unplugged=1)

**Stakeholder dashboard: https://esha-ctrl.github.io/resilient-product-search/dashboard/**
([source](dashboard/index.html)): the results in plain language for non-engineers (is it
better, does it stay up, is it fast and cheap, why it was built this way), generated from the
reports by [`jobs/build_dashboard.py`](jobs/build_dashboard.py).

## Results at a glance

**Search quality.** *Rerank*: rank only the products ESCI annotators labelled for each query
(the official KDD Cup setup, no judgement gaps). *Full*: search the whole catalog; results
nobody labelled count as irrelevant, so the unjudged share is shown next to it.

<!-- generated:quality -->
| System | Rerank NDCG@10 | Full NDCG@10 | Full recall@100 | Full unjudged@10 |
|---|---|---|---|---|
| BM25 (pg_search, field boosts) + spelling correction | 0.6973 | 0.3396 | 0.6202 | 59.8% |
| + learning to rank (LightGBM LambdaMART) | 0.7146 | 0.3718 | 0.6202 | 59.4% |
| Vector search only (MiniLM, HNSW) | 0.7200 | 0.3752 | 0.6720 | 58.1% |
| Hybrid: BM25 + vector, reciprocal rank fusion | 0.7235 | 0.4060 | 0.7138 | 53.9% |
| **Hybrid + LTR with cosine feature (served)** | 0.7386 | 0.4376 | 0.7280 | 52.8% |
| Served + cross-encoder rerank of the top 20 | 0.7264 | 0.4610 | 0.7280 | 48.9% |

2000 ESCI test queries, 150K-product catalog. Source: [`reports/phase3_hybrid/report.md`](reports/phase3_hybrid/report.md) (per segment, with paired-bootstrap confidence intervals).
<!-- /generated:quality -->

**Latency vs quality.** Each step deeper in cross-encoder reranking costs latency and CPU; the
served operating point is depth 0 (why: [question 3](#3-how-do-you-reduce-latency-what-is-a-good-latency-vs-quality-trade-off)).

![NDCG@10 against p95 latency for cross-encoder rerank depth 0, 20, 50 and 100](docs/img/latency-vs-quality.svg)

The gain from deeper reranking shows only in full-retrieval mode, where unlabelled results blur
the comparison; in the fair rerank mode the cross-encoder does not beat the served ranker. Chart
drawn from the same report by [`jobs/render_charts.py`](jobs/render_charts.py).

<!-- generated:latency -->
| Cross-encoder depth k | NDCG@10 (golden, full) | p95 latency | API CPU per query |
|---|---|---|---|
| 0 | 0.4498 | 212 ms | 372 ms |
| 20 | 0.4699 | 474 ms | 1252 ms |
| 50 | 0.4850 | 644 ms | 1974 ms |
| 100 | 0.4911 | 1541 ms | 3997 ms |

HNSW recall@100 vs exact search: 0.909 (p95 8.4 ms vs 45.0 ms exact). Source: [`reports/phase3_latency/report.md`](reports/phase3_latency/report.md).
<!-- /generated:latency -->

**Resilience.** One dependency at a time broken while the API serves continuous traffic.

<!-- generated:resilience -->
| Fault injected under load | Requests | Errors | Degraded (answered) | Healthy again after |
|---|---|---|---|---|
| postgres down | 107 | 0 | 97 | 0.0 s |
| vector index slow | 657 | 0 | 657 | 12.6 s |
| connections killed | 220 | 0 | 65 | 0.1 s |
| monitoring down | 194 | 0 | 2 | 0.1 s |

- Embedding model swap and rollback under load: 881 requests, 0 errors, 0 responses mixing two model versions; the switch reached traffic in 1.76 s.
- Load test: highest throughput without fallbacks 10.7 req/s at 4 concurrent users (p95 520 ms), on one laptop running client, API and Postgres.

Sources: [`reports/phase5_chaos/`](reports/phase5_chaos/report.md), [`reports/phase5_swap/`](reports/phase5_swap/report.md), [`reports/phase5_load/`](reports/phase5_load/report.md).
<!-- /generated:resilience -->

**From scratch.** BM25, a BPE tokenizer and a two-tower embedding model written by hand and
measured against the production components.

<!-- generated:from-scratch -->
- **BM25 by hand vs pg_search** (200 golden queries): same top-1 result on 200, identical top-10 on 188; rerank NDCG@10 0.6781 vs 0.6782.
- **BPE trained on product titles vs MiniLM's WordPiece**: tokens per title word 1.282 (BPE 8k) and 1.089 (BPE 30k) vs 1.267 (WordPiece 30k).

| Model (rerank NDCG@10, test queries) | NDCG@10 | vs BM25 (95% CI) |
|---|---|---|
| BM25 (pg_search) | 0.6731 | - |
| Two-tower, untrained | 0.5695 | -0.1036 [-0.1161, -0.0910] |
| Two-tower, trained from scratch | 0.6834 | +0.0103 [+0.0006, +0.0200] |
| MiniLM off the shelf (pretrained) | 0.7200 | +0.0469 [+0.0376, +0.0565] |

Sources: [`reports/phase6_bm25/`](reports/phase6_bm25/report.md), [`reports/phase6_tokenizers/`](reports/phase6_tokenizers/report.md), [`reports/phase6_two_tower/`](reports/phase6_two_tower/report.md).
<!-- /generated:from-scratch -->

## Architecture

**Request path.** Solid arrows are the normal path; dashed arrows are the fallbacks. Every
stage has a timeout and a circuit breaker, and every response says whether it is degraded and
which fallback fired.

```mermaid
flowchart TB
    Q["Query<br/>GET /search"]
    P["Query parsing (rules)<br/>normalise · spelling · brand, colour, size"]
    BM["BM25<br/>pg_search, field boosts"]
    ENC["Query encoder<br/>MiniLM, ONNX on CPU"]
    VEC["Vector search<br/>pgvector HNSW, halfvec"]
    FUS["Reciprocal rank fusion"]
    LTR["Learning to rank<br/>LightGBM LambdaMART<br/>features + cosine"]
    RESP["Response<br/>results · degraded flag · fallbacks · per-stage timings"]
    CACHE["Last good response<br/>for the same request"]
    PG[("Postgres (ParadeDB)<br/>catalog · BM25 index · embeddings per version<br/>serving-bundle pointer")]
    OBS["Request log · OpenTelemetry traces<br/>Prometheus metrics → Grafana"]

    Q --> P
    P --> BM
    P --> ENC --> VEC
    BM --> FUS
    VEC --> FUS
    FUS --> LTR --> RESP
    VEC -. "timeout or breaker open:<br/>BM25 only" .-> FUS
    LTR -. "slow or failing:<br/>fused order" .-> RESP
    PG -. "down: cached answer,<br/>else a clear 503" .-> CACHE -.-> RESP
    BM <--> PG
    VEC <--> PG
    LTR <-->|"feature queries"| PG
    RESP -.-> OBS
```

**Offline lifecycle.** Batch jobs build the indexes, train and evaluate models, and promote a
new version only after it passes a gate fixed in advance; the switch is one atomic pointer
change, and rollback is the same switch back.

```mermaid
flowchart LR
    ESCI["ESCI dataset<br/>pinned commit, checksums"]
    ING["Ingest<br/>150K-product subset"]
    IDX["BM25 index<br/>build id"]
    EMB["Embedding backfill<br/>versioned table · resumable · dual-write"]
    CLK["Simulated clicks<br/>position-based model<br/>train queries only"]
    TRN["Training<br/>LightGBM · own PyTorch loop<br/>MLflow"]
    GATE{"Offline gate<br/>golden set, fixed in advance"}
    SHD["Shadow scoring<br/>on live requests"]
    SW["Atomic pointer switch<br/>API hot-reloads the bundle"]
    REP["reports/ → README tables<br/>CI fails on NDCG drop"]

    ESCI --> ING --> IDX
    ING --> EMB
    ESCI -->|"train split labels"| TRN
    CLK -->|"IPW-weighted pairs"| TRN
    TRN -->|"new encoder"| EMB
    TRN --> GATE
    EMB --> GATE
    GATE -->|"pass"| SHD --> SW
    GATE -. "fail: stays offline" .-> REP
    GATE --> REP
```

One database (Postgres via the ParadeDB image) holds the catalog, the BM25 index and the
vectors. The API is FastAPI; models run on CPU with ONNX Runtime.

## The design questions

### 1. Can you design a system end to end? What are the bottlenecks?

Ingestion ([`jobs/ingest.py`](jobs/ingest.py), pinned dataset commit, checksums), indexing
([`jobs/build_index.py`](jobs/build_index.py), [`jobs/embed_catalog.py`](jobs/embed_catalog.py)),
query parsing ([`src/search/query/`](src/search/query/)), retrieval and fusion
([`src/search/retrieve/`](src/search/retrieve/)), ranking ([`src/search/rank/`](src/search/rank/)),
serving with fallbacks ([`src/search/pipeline.py`](src/search/pipeline.py),
[`src/search/serve/app.py`](src/search/serve/app.py)), offline evaluation
([`src/search/eval/`](src/search/eval/)) and the training and promotion jobs in [`jobs/`](jobs/).
Each component has a decision record ([ADRs](docs/adr/)).

**Bottlenecks, measured:** the load test reads per-stage p95 from the API's own metrics at
each load step. The Postgres-bound stages (LTR feature queries, BM25, fetching products)
slow down first as concurrency grows; query parsing and encoding stay cheap
([`reports/phase5_load/`](reports/phase5_load/report.md)). Under overload the LTR circuit
breaker sheds the reranker: zero errors, lower ranking quality
([runbook case 22](docs/runbook.md)). Offline, re-embedding the catalog is the slowest job
and the main cost of a model swap ([cost model](docs/cost-model.md)).

### 2. How do you estimate cost, and how do you reduce it?

[`docs/cost-model.md`](docs/cost-model.md) is generated from measured numbers: storage per
component (catalog, BM25 index, vectors, HNSW) scaled to 1M products, API CPU per 1,000 queries
per rerank depth, and re-embedding throughput. It states costs in resources (GB, vCPU-seconds),
not prices, because provider prices could not be verified. The levers in order of effect:
rerank depth (the cross-encoder dominates CPU), vector precision (`halfvec` halves storage,
already used), fewer dimensions (computed, quality not measured), and caching (not sized:
ESCI has no query repetition to measure). Running everything in one Postgres instead of
Postgres + a search cluster removes a whole service.

### 3. How do you reduce latency? What is a good latency vs quality trade-off?

Measured, not guessed: the latency curve above
([`reports/phase3_latency/`](reports/phase3_latency/report.md)) shows each step deeper in
cross-encoder reranking multiplying p95 latency and CPU, for a gain that appears only in
full-retrieval mode, where unjudged results blur the comparison; in rerank mode the
cross-encoder does not beat the served LTR. So the served depth is 0. Other levers in use:
BM25 and vector search in parallel, HNSW instead of exact search (with its recall measured),
ONNX Runtime on CPU, length-sorted batches, a per-stage timeout so a slow stage cannot hold a
request, and a fixed LTR time budget.

### 4. Do you really need a self-hosted LLM? When is it needed?

Not here. Nothing in the request path calls an LLM: ranking is BM25, embeddings and a
gradient-boosted ranker, all running on CPU within a few hundred milliseconds. An LLM is used
once, **offline**, as a judge to estimate how many unlabelled results are actually relevant:
validated first against human labels and reported separately, never mixed into metrics
([`reports/llm_judge/`](reports/llm_judge/validation.md)). Its responses are cached, so results
replay without new calls. About half of the served system's top-10 results have no ESCI label;
the judge (moderate agreement with ESCI annotators, lenient on irrelevant products) labels
about half of a sample of them as relevant, an upper bound that is never used in the metrics.
Self-hosting would be worth it with data that may not leave the
company, a volume where per-call pricing exceeds GPU cost, or latency needs an API cannot meet;
for an offline judge on a few hundred items, a hosted API is cheaper and simpler.

### 5. How do you fine-tune models on user behaviour? Which framework? How do you serve them?

Clicks (simulated, [`src/search/feedback/`](src/search/feedback/)) become (query, clicked
product) pairs with inverse-propensity weights; a bi-encoder is fine-tuned on them with an own
PyTorch loop ([`src/search/train/bi_encoder.py`](src/search/train/bi_encoder.py)), reproduced
with sentence-transformers as a check
([`jobs/train_st_reproduction.py`](jobs/train_st_reproduction.py)). Full fine-tuning,
frozen bottom layers and LoRA are compared on quality, time and memory
([`reports/phase4_finetune/`](reports/phase4_finetune/report.md)): fine-tuning improves
vector-only ranking slightly, every variant is statistically tied, and freezing the bottom
layers gives the same quality with less time and memory. Serving: export to ONNX
with a parity check, named by the sha256 of its weights, then served on CPU with ONNX Runtime
([`jobs/export_finetuned.py`](jobs/export_finetuned.py)). Because the ranker uses the
embedding cosine as a feature, a new encoder ships together with its embeddings and a
retrained ranker as one **serving bundle** (question 12).

### 6. How do you build the dataset, pick the loss function, and run MLOps?

- **Dataset:** train split only, test queries never seen in training or tuning; a fixed
  200-query golden set for CI; a product subset that keeps every labelled product of the
  evaluation queries ([ADR 0002](docs/adr/0002-subset-and-eval-queries.md)). Hard negatives
  are mined from BM25.
- **Losses:** LambdaRank for the LightGBM ranker (optimises NDCG directly over a ranked list);
  InfoNCE with in-batch negatives for the bi-encoder (learns a ranking among many candidates
  per step); binary cross-entropy for the cross-encoder (scores one pair at a time)
  ([ADR 0006](docs/adr/0006-feedback-loop-fine-tuning.md)).
- **MLOps:** MLflow tracks runs; models are versioned by content hash; pinned model exports
  are fetched with sha256 checks ([`jobs/artifacts.py`](jobs/artifacts.py)); CI runs lint,
  tests, dependency and secret scans and a golden-set NDCG gate on every push; promotion goes
  offline gate -> shadow scoring -> atomic switch, with the gate fixed before the run. The
  click-trained model did not pass its gate, so it was not promoted
  ([`reports/phase4_gate/`](reports/phase4_gate/report.md)).

### 7. Which database and why (SQL, vector, NoSQL)?

PostgreSQL only, via the ParadeDB image: the catalog (source of truth, transactions), BM25 with
`pg_search`, and vectors with `pgvector` (`halfvec` + HNSW), each embedding version in its own
table. One database means one backup, one consistency model and no sync job between a
database and a search cluster. A separate vector database or Elasticsearch was not needed at
this scale ([ADR 0001](docs/adr/0001-stack.md)). Redis is not used: there is no measured
query repetition to justify a shared cache; an in-process last-good cache covers outages.

### 8. Which metrics do you track, and how?

- **Offline relevance:** NDCG@10, MRR@10, recall@100 and the unjudged rate, in both evaluation
  modes and per query segment (short/long, brand, numbers), with paired-bootstrap confidence
  intervals ([`src/search/eval/`](src/search/eval/)).
- **Online (simulated):** click-through and the bias-correction test
  ([`reports/phase4_clicks/`](reports/phase4_clicks/report.md)).
- **System:** Prometheus histograms per stage (p50/p95/p99), error rate, fallback rate by
  type, degraded and zero-result rates, circuit-breaker state and the live serving bundle
  ([`src/search/observability/metrics.py`](src/search/observability/metrics.py)).
- **Cost:** storage and CPU per 1,000 queries ([`docs/cost-model.md`](docs/cost-model.md)).

### 9. How do you monitor the system and debug failure cases?

A Grafana dashboard ([`dashboards/search.json`](dashboards/search.json)) shows the metrics
above; [`reports/phase5_observability/`](reports/phase5_observability/report.md) records what
it showed under load. Every request is traced (one OpenTelemetry span per stage) and logged
with everything its result depends on (versions, index builds, parameters, timings, result
IDs and scores), and the log line carries the trace id. To debug: `explain=true` shows
matched terms and scores; [`jobs/replay.py`](jobs/replay.py) re-runs logged requests and
reports the first rank that differs; the [runbook](docs/runbook.md) lists real failures with
symptom, root cause, fix and regression test.

![Grafana dashboard during a chaos run](docs/img/grafana-chaos.png)

The dashboard during a chaos run: fallbacks and the vector circuit breaker fire while the
database and the vector index are broken, the degraded share rises, and both return to
normal once the faults end. This run also shows an open issue: after the vector index was
released, 4 requests hung for about 6 minutes in connection cleanup, and the API answered
almost nothing until they finished (the gap after 12:20). The recorded run in
`reports/phase5_chaos` and a later rerun had 0 errors; the cause is not fixed yet.

![Grafana dashboard across two chaos runs](docs/img/grafana-recovery.png)

The same run over a longer window: the stall, then the remaining faults (database
connections cut, monitoring stopped) handled without errors once traffic resumed.

### 10. How does the feedback loop work, and how is it evaluated?

Impressions are logged with positions; clicks are simulated with a position-based click model
(examination falls with rank, attractiveness from ESCI labels) on train-split queries only.
Inverse propensity weighting corrects position bias; a test simulates clicks with known bias
and checks how well the correction recovers the true order
([`reports/phase4_clicks/`](reports/phase4_clicks/report.md)): with enough sessions per query
IPW recovers it, with only 10 it adds variance instead. Because clicks derive from the
labels, three models are always compared: off the shelf, trained on labels, trained on
clicks; the gap between the last two is what the click pipeline loses. Promotion requires
the offline gate; shadow scoring then compares the candidate with the live model on real
requests before any switch. The click-trained model's gain inside the served system was not
significant, so the gate did not pass; the pipeline accepts real click logs in the same
format.

### 11. How do you make the system deterministic?

Pinned versions of every model, index build and search parameter; fixed seeds; no sampling;
ties broken by product id; fixed HNSW search parameters and exact search for evaluation.
HNSW graphs and BM25 segments can change when data changes, so every index build has an id,
and each request log stores query, versions, index build ids, parameters and timings. A CI test
runs the same query twice and requires identical ids, order and scores; the replay job
reproduces logged requests exactly ([ADR 0007](docs/adr/0007-production-hardening.md)).

### 12. How do you replace the embedding model and backfill embeddings with zero downtime?

1. Register the new version with its own table; resumable, idempotent backfill; build its
   HNSW index.
2. Dual-write: products changed during the backfill are embedded for every version being
   built or served.
3. Train the ranker on the new version's cosines; validate the bundle (version ready,
   ranker trained on it, encoder checksum).
4. Shadow-score a sample of live requests against the candidate, off the request path.
5. Switch one pointer in one transaction; the API hot-reloads and swaps an immutable
   snapshot, so in-flight requests finish on their bundle. Rollback is the same switch back.

Demonstrated under load with zero errors and no response mixing two versions (table above,
[`reports/phase5_swap/`](reports/phase5_swap/report.md),
[`src/search/bundle.py`](src/search/bundle.py)).

### 13. What are the fallback mechanisms?

| Failure | Behaviour |
|---|---|
| Ranker (LTR) slow or failing | Fused (RRF) order; the running query is cancelled |
| Vector search or query encoder down / slow | BM25 only |
| Postgres slow or down | Last healthy response for the same request, else a clear 503 |
| A stage keeps failing | Circuit breaker skips it for a cool-down, then one trial request |
| Redis down | Not applicable: no Redis (question 7) |
| Every response | `degraded` flag and the list of fallbacks that fired |

Each row has a test; the chaos test breaks each dependency under traffic
([`reports/phase5_chaos/`](reports/phase5_chaos/report.md)).

### 14. How would you solve it without LLMs or vector databases?

The baseline does: BM25 with field boosts, rule-based query parsing (normalisation,
dictionary spelling correction, brand/colour/size extraction with gazetteers) and a
LightGBM ranker on hand-built features. It is the first rows of the quality table; vector
search adds to it, it does not replace it. BM25 itself is
[written by hand](docs/fundamentals/bm25.md) and ranks like `pg_search`, so search also works
on a Postgres without `pg_search`, or with no search engine at all.

### 15. Can you explain tokenization and embeddings from scratch?

- [Tokenization](docs/fundamentals/tokenization.md): BPE implemented and trained on product
  titles, compared with the served model's WordPiece.
- [Embeddings](docs/fundamentals/embeddings.md): a two-tower model trained from scratch with
  InfoNCE, compared with BM25 and the pretrained MiniLM, with probes of what it learns and
  where it fails (word order, negation).
- [BM25](docs/fundamentals/bm25.md): the formula, and what it took to match an existing engine.

### 16. What actually happens during fine-tuning?

Forward pass, loss, backpropagation, gradient clipping, an AdamW step (momentum, per-weight
step sizes, decoupled weight decay), a learning rate with warmup and cosine decay; then the
choices specific to fine-tuning: a small learning rate to avoid forgetting, freezing bottom
layers, LoRA as a low-rank update merged after training
([explained](docs/fundamentals/embeddings.md#what-actually-happens-during-fine-tuning),
[implemented](src/search/train/bi_encoder.py),
[measured](reports/phase4_finetune/report.md)).

## Run it locally

Requirements: Docker, [uv](https://docs.astral.sh/uv/), about 3 GB of disk for data.

```bash
cp .env.example .env            # then fill in a random password (see the comment inside)
docker compose up -d --wait     # ParadeDB (Postgres 18 + pg_search), bound to 127.0.0.1
uv sync --locked
uv run python jobs/ingest.py        # downloads ESCI at a pinned commit, verifies checksums
uv run python jobs/build_index.py   # BM25 index, spelling lexicon, brand gazetteer
uv run python jobs/artifacts.py fetch  # pinned ONNX models + embeddings (sha256-checked)
uv run python jobs/embed_catalog.py   # load/compute embeddings, HNSW index, activate version
uv run python jobs/train_ltr.py     # LightGBM LambdaMART on train-split queries (MLflow-logged)
uv run uvicorn search.serve.app:app --host 127.0.0.1 --port 8000
curl "http://127.0.0.1:8000/search?q=wireles%20mouse&k=5&explain=true"
# interactive API docs: http://127.0.0.1:8000/docs
```

Reproducing the reports:

```bash
uv run python jobs/evaluate.py --ltr-phase2 <phase-2 model>  # reports/phase3_hybrid/
uv run python jobs/latency_curve.py # reports/phase3_latency/
uv run python jobs/cost_model.py    # docs/cost-model.md
# feedback loop and fine-tuning: local only, CPU, needs the `embed` group (torch)
uv run python jobs/simulate_clicks.py                       # reports/phase4_clicks/
uv run --group embed python jobs/train_bi_encoder.py --source clicks --variant full --max-pairs 3000 --save
uv run --group embed python jobs/eval_bi_encoder.py         # reports/phase4_finetune/
uv run --group embed python jobs/gate_finetuned.py          # reports/phase4_gate/
# resilience: each job starts its own API process on 127.0.0.1
uv run python jobs/replay.py --last 20       # re-run logged requests, exit 1 on any mismatch
uv run --group embed python jobs/export_finetuned.py --run bi-clicks-full-3000 --name ft-clicks
uv run python jobs/embed_catalog.py --encoder ft-clicks --no-activate  # backfill new version
uv run python jobs/swap_demo.py --encoder ft-clicks  # switch + rollback under load
uv run python jobs/load_test.py              # Locust steps, reports/phase5_load/
uv run python jobs/chaos_test.py             # stops and restarts the db container
# from scratch
uv run python jobs/compare_bm25.py                       # reports/phase6_bm25/
uv run python jobs/compare_tokenizers.py                 # reports/phase6_tokenizers/
uv run --group embed python jobs/train_two_tower.py      # reports/phase6_two_tower/
uv run python jobs/render_readme.py                      # refresh the tables in this README
uv run python jobs/render_charts.py                      # redraw docs/img/*.svg from the reports
uv run python jobs/build_dashboard.py                    # stakeholder page, dashboard/index.html
uv run python jobs/build_demo.py                         # record the demo page, demo/index.html
```

Monitoring (optional): generate Grafana's admin password once (runbook case 20), then
`docker compose --profile observability up -d`. Prometheus scrapes the API's `/metrics` on
127.0.0.1:8000; the dashboard is at http://127.0.0.1:3000 (user `admin`). Traces are written
to `data/logs/traces.jsonl`, and each request log line carries its `trace_id`.
`uv run python jobs/observability_check.py` writes `reports/phase5_observability/`.

Checks: `uv run ruff check . && uv run ruff format --check . && uv run pytest`
(integration tests against the running stack: `uv run pytest -m integration`).
CI also runs pip-audit, gitleaks and the golden-set NDCG@10 gate (`jobs/eval_gate.py`).

## Design records and notes

- [Design principles and evaluation rules](docs/principles.md)
- [ADR 0001: stack and pre-flight findings](docs/adr/0001-stack.md)
- [ADR 0002: product subset and evaluation queries](docs/adr/0002-subset-and-eval-queries.md)
- [ADR 0003: classical baseline](docs/adr/0003-classical-baseline.md)
- [ADR 0004: learning to rank](docs/adr/0004-learning-to-rank.md)
- [ADR 0005: embeddings, hybrid retrieval, cross-encoder, LLM judge](docs/adr/0005-embeddings-hybrid-rerank.md)
- [ADR 0006: feedback loop, fine-tuning and promotion gate](docs/adr/0006-feedback-loop-fine-tuning.md)
- [ADR 0007: production hardening: fallbacks, replay, zero-downtime swap, observability](docs/adr/0007-production-hardening.md)
- [Fundamentals: BM25](docs/fundamentals/bm25.md), [tokenization](docs/fundamentals/tokenization.md), [embeddings and fine-tuning](docs/fundamentals/embeddings.md)
- [Runbook: failure cases, root causes, fixes](docs/runbook.md)
- [Cost model](docs/cost-model.md)
- [Short answers to the design questions](docs/interview-answers.md)

## Known limitations

**Data and evaluation**
- Clicks are simulated and derived from ESCI labels; no real user behaviour is involved.
- ESCI labels only a few dozen products per query, so full-retrieval numbers undercount
  relevant results (hence the unjudged rate and the separately reported LLM-judged sample).
- Full retrieval mode for a fine-tuned bi-encoder would need the catalog re-embedded with it;
  it is not measured. The simulated interleaving test is not run, because no model passed the
  offline gate.
- Forgetting on a general benchmark is not measured: no benchmark with a clear licence was
  available. Retrieval quality at reduced vector dimensions is computed in the cost model,
  not measured.

**Query parsing and models**
- The spelling lexicon uses titles and brands only (known false corrections: runbook case 3).
  Parsed colour, size and brand are shown in `explain` but not applied as automatic filters.
- No hyperparameter search for the ranker beyond early stopping on validation queries.
- Re-exporting the models needs the local-only `embed` dependency group (torch);
  `jobs/artifacts.py fetch` downloads pinned exports instead.
- Fine-tuning is CPU-only and small (one epoch, a few thousand pairs); the cross-encoder is
  not fine-tuned and not served.
- When vector search is down, the LTR model (which needs the cosine) cannot run either, so
  the fallback is BM25 order; a second ranker without the cosine is not implemented.
- The MLflow model registry is not used; versions are content hashes plus pointer files.

**Serving and operations**
- Load and chaos tests run client, API and Postgres on one laptop: the saturation point is
  relative, not a production capacity figure.
- One API instance, not containerised; each instance would poll the bundle pointer on its
  own, so a fleet switches within one poll interval of each other.
- No admission control: under overload the LTR breaker sheds work instead (runbook case 22).
  While Postgres is down, requests wait for the connect timeout before the cache answers
  (runbook case 23).
- Traces and request logs are JSON lines on disk, not rotated; no alerting rules.
- Trivy image scanning is not in CI (pip-audit and gitleaks are).
- The demo is static: recorded responses for the golden test queries, not a live API, so
  visitors choose among recorded queries rather than typing new ones. Queries whose text or
  results contain profanity or sexual content are left out of it.

## Credits and licences

- Data: [Amazon Shopping Queries Dataset (ESCI)](https://github.com/amazon-science/esci-data),
  Apache-2.0. Reddy et al., "Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving
  Product Search", 2022.
- Models: [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  and [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), Apache-2.0.
- [ParadeDB](https://github.com/paradedb/paradedb) `pg_search` is AGPL-3.0 (commercial licence available).
