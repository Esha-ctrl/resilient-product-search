# ADR 0006: Feedback loop, bi-encoder fine-tuning and promotion gate

- Status: accepted
- Phase: 4

Measured results live in generated files; this ADR links to them and does not repeat numbers:
`reports/phase4_clicks/`, `reports/phase4_finetune/`, `reports/phase4_gate/`.

## Context

A search system improves from how people use it: clicks show which results were useful. ESCI
has no interaction data, so this phase builds the feedback pipeline end to end on
**simulated** clicks and measures what it can and cannot do. Two risks shape every decision:

1. **Position bias.** Users click high-ranked results more, whatever their relevance. Naive
   click-through rates learn the old ranking back.
2. **Circularity.** Simulated clicks are derived from ESCI labels, so a click-trained model can
   at best approach a model trained on the labels directly. Results are therefore presented
   as "the pipeline works and is ready for real logs", never as "clicks improved search".

## Decisions

### Click simulation: position-based model (PBM)

- P(click) = P(examine rank r) x P(attractive | label), with examination (1/r)^eta and graded
  attractiveness per ESCI label (values in `FeedbackConfig`, `src/search/config.py`).
- PBM rather than a cascade model: it is the standard model behind inverse propensity
  weighting, and its examination curve is a single, explainable parameter.
- Impressions are the served LTR ranking of each query's judged candidates (top 10), so the
  bias comes from the real ranker. Clicks are simulated **only for train-split queries**;
  test queries never produce clicks.
- Event log schema (`data/feedback/events.parquet`): query, session, product, rank, clicked.
  Real logs in the same schema replace the simulator without other changes.

### Position-bias correction: inverse propensity weighting (IPW)

- Each click is weighted by 1 / P(examine rank). Propensities are known here (simulation); with
  real logs they would be estimated from randomised or interleaved traffic.
- A bias-correction test checks that IPW recovers the true attractiveness order, against
  naive CTR, for different amounts of traffic and with or without shuffled rankings.

### Training data and losses

| Stage | Loss | Why |
|---|---|---|
| Bi-encoder | InfoNCE, in-batch negatives + one BM25-mined hard negative | Retrieval is a contrastive problem: the query must be closer to its product than to every other product. In-batch negatives are free; BM25 negatives are the lexically similar near-misses the model must learn to separate. |
| LTR | LambdaRank (ADR 0004) | Optimises NDCG directly over the whole candidate list. |
| Cross-encoder | Binary cross-entropy (not trained) | Pointwise relevance score. Out of scope: the cross-encoder is not served (ADR 0005). |

Positives: clicked products (weighted by IPW) or, for the comparison model, ESCI Exact
labels. Products labelled or clicked as relevant are never used as negatives.

### Own training loop first

`src/search/train/bi_encoder.py`: AdamW, linear warmup + cosine decay, gradient clipping,
fixed seeds and deterministic algorithms, MLflow logging, safetensors checkpoints. Writing it
by hand makes every step inspectable. It is then reproduced with sentence-transformers'
model and `MultipleNegativesRankingLoss` (`jobs/train_st_reproduction.py`) as a check of the
own loss. The library's `SentenceTransformerTrainer` is not used, because it needs the
`datasets` and `accelerate` packages, which the project does not otherwise depend on.

### Variants: full fine-tune, frozen bottom layers, LoRA

- **Freeze:** embeddings and the bottom 3 of 6 transformer layers frozen; the lower layers
  hold general language features, the upper layers adapt to the task.
- **LoRA:** own implementation (`LoRALinear`, rank 8 on query/key/value) rather than the
  `peft` library: about 40 lines, no new dependency, and the merge back into plain linear
  layers is tested to be exact (`tests/test_lora.py`), so serving needs no LoRA code.
- **Training on CPU only**, kept small (a few thousand pairs, one epoch). Products are
  truncated to 64 tokens in training (128 at evaluation and serving) to make CPU training fast
  enough.

### Model comparison

Every model is evaluated in rerank mode on the 2,000 evaluation queries with paired bootstrap
confidence intervals against the off-the-shelf model and between variants. The three-way
comparison (off-the-shelf / label-trained / click-trained) is always reported together.

### Promotion gate

A fine-tuned model is promoted only through an offline gate defined **before** it runs:
the served system with the candidate's cosines (LTR retrained on them) must beat the served
system with a paired 95% confidence interval above zero. Passing is necessary, not
sufficient: full retrieval mode, the golden-set CI gate and a simulated interleaving test
would follow on a re-embedded catalog. The candidate is the click-trained model, because that
is what the feedback pipeline produces; it is not picked by its test score.

## Consequences

- The feedback pipeline runs end to end: impressions, simulated clicks, IPW, training data,
  fine-tuning, evaluation and the gate.
- The fine-tuned bi-encoder improves the vector-only ranking, but inside the full hybrid +
  LTR system the gain is not significant, so the gate did not pass and the served model is
  unchanged (`reports/phase4_gate/`). The re-embedding, ONNX re-export and new release that
  promotion would require are not done.
- With only 10 simulated sessions per query, IPW adds variance rather than accuracy; it
  helps from about 100 sessions per query (`reports/phase4_clicks/`).
- Not measured: forgetting on a general benchmark (no benchmark with a clear licence was
  available), and the simulated interleaving test (nothing passed the offline gate).
- LTR training takes a pluggable cosine source (`rank.train.CosineFn`); retraining from the
  database reproduces the active model exactly.
