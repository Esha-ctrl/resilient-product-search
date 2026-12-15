# Design principles and evaluation rules

These rules shape every component of the system. Code comments and ADRs refer to them by
section (for example "principles §3").

## 1. Principles

1. **Simple beats flashy.** Every component has a written reason (an ADR in `docs/adr/`).
   Without a measured need, it does not go in.
2. **Classical first.** The first version uses no neural models. Every later addition must
   beat the previous baseline on the evaluation set, or it is removed.
3. **No LLM in the request path.** No agents and no generative calls while serving a search.
   LLMs are used offline only (the evaluation judge, §4.4).
4. **Never invent results.** Every number in the README and docs comes from a script that was
   run. Results tables are generated from evaluation output files. Anything not measured is
   marked "not measured".
5. **Honest about simulation.** There are no real users. Clicks are simulated with a
   documented click model, and every click-based result says so.
6. **Deterministic by default.** Same query + same model and index versions = same results:
   pinned versions, fixed seeds, ties broken by `product_id`, fixed HNSW search parameters,
   exact search for evaluation.
7. **Degrade, don't fail.** Every stage has a timeout and a fallback, and every response
   reports whether it was degraded and which fallback fired.
8. **Zero cost by default.** Everything runs locally in Docker.
9. **Secure by default.** See §5.

## 2. Architecture

```
ONLINE (per request)
  query -> parsing (rules: normalisation, spelling, brand/colour/size)
        -> BM25 (pg_search) || vector ANN (pgvector)
        -> reciprocal rank fusion -> learning to rank -> (optional cross-encoder)
        -> response with degraded flag, fallbacks and per-stage timings

OFFLINE (batch jobs)
  ingestion -> Postgres (source of truth) -> BM25 index + versioned embeddings
  feedback log -> training data (position-bias corrected)
  train + evaluate -> offline gate -> promote (version pointer switch)
```

Postgres is the only database for data and search.

## 3. Data

- Amazon Shopping Queries Dataset (ESCI), English (US) locale, reduced version, pinned commit,
  checksums verified.
- A configurable product subset that always contains every labelled product of every
  evaluation query; the rest is a seeded random sample (ADR 0002).
- Official train/test split. Nothing is tuned on the test set. A fixed golden set of 200 test
  queries runs in CI.
- Relevance gains from the official KDD Cup evaluation: E 1.0, S 0.1, C 0.01, I 0.

## 4. Evaluation

1. **Rerank mode:** rank only the judged candidates of each query (the official KDD Cup
   Task 1 setup). Measures ranking quality without judgement gaps.
2. **Full retrieval mode:** search the whole catalog subset; report NDCG@10, MRR, recall@100
   and the **unjudged rate** (share of top-10 results without an ESCI label), because
   unjudged results are scored as irrelevant.
3. **CI gate:** the build fails if golden-set NDCG@10 of the served system drops more than
   one point against the last accepted run.
4. **LLM judge (offline only):** estimates how many unjudged results are actually relevant.
   Pinned model, versioned prompt, structured output, every request and response cached and
   replayable. Validated against ESCI labels before use; its labels are reported separately
   and never mixed into the metrics or used for training.
5. **Simulated clicks:** generated only for train-split queries; test queries never produce
   clicks. Click-trained models are always compared with a model trained directly on labels.

## 5. Security and supply chain

- Python dependencies pinned to exact versions in `uv.lock`, installed with
  `uv sync --locked`; only well-known packages.
- Docker images: official or vendor images only, pinned by version tag and digest.
- Models only from well-known publishers, pinned to a commit hash, loaded from `safetensors`
  only, never with `trust_remote_code`. Own checkpoints are saved as safetensors.
- Every port bound to `127.0.0.1`. No default passwords: secrets are generated into a
  git-ignored `.env`.
- CI runs `pip-audit` (known vulnerabilities in locked dependencies) and `gitleaks`
  (committed secrets); a failing check fails the build. Image scanning (trivy) is not in CI
  yet.
