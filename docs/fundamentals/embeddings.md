# Embeddings from scratch: a two-tower model, and what training actually does

Code: [`scratch/two_tower.py`](../../scratch/two_tower.py), training and evaluation in
[`jobs/train_two_tower.py`](../../jobs/train_two_tower.py), results in
[`reports/phase6_two_tower/report.md`](../../reports/phase6_two_tower/report.md) (generated).
Tokenization (the step before this one): [`tokenization.md`](tokenization.md).

## From tokens to a vector

An embedding model turns a text into a fixed-length vector so that related texts point in
similar directions; relevance is then a dot product (cosine for unit vectors), which a vector
index can search quickly.

The smallest version that works, built here:

1. **Tokens -> ids:** the BPE tokenizer trained on product titles.
2. **Ids -> vectors:** an embedding table, one learned row per token. Before training the
   rows are random, so the vectors mean nothing.
3. **Many vectors -> one:** mean pooling, the average of the token vectors (padding ignored).
4. **Two towers:** queries and products are different kinds of text (three words vs a long
   title), so each gets its own linear projection on top of the shared token table. Products
   can be encoded once offline; only the query tower runs per request.
5. **Normalise** to unit length, so the dot product is the cosine.

## How it learns: contrastive loss with in-batch negatives

Training data is (query, Exact product) pairs from the train split. For a batch of B pairs the
model computes all B x B query-product similarities. **InfoNCE** treats each row as a
classification problem: among the B products in the batch, pick the query's own one
(softmax + cross-entropy on the diagonal). The other B - 1 products are free negatives.

- **Scale (temperature):** cosines lie in [-1, 1], too flat for a softmax. Multiplying by a
  scale (here 20, temperature 0.05) sharpens it, so the model is pushed to separate the right
  product clearly rather than slightly.
- **False negatives:** the same query can have several Exact products in one batch; treating
  them as negatives would teach the model to push relevant products apart. They are masked
  out of the softmax (unit-tested).
- **Why not binary cross-entropy?** BCE scores each pair alone; InfoNCE learns a *ranking*
  within the batch, which is what retrieval needs, and it gets B - 1 negatives per pair for
  free. The cross-encoder in phase 3/4 uses BCE because it scores one pair at a time.

## What the experiment shows

See the report for all numbers. In short:

- **Training matters, and is cheap:** the untrained model (random embeddings) ranks far below
  BM25; after a short CPU training run the from-scratch model is roughly on par with BM25.
- **Pretraining matters more:** the off-the-shelf MiniLM, pretrained on a very large amount
  of text and never trained on this data, is clearly better than the model trained from
  scratch on this data alone. Its knowledge of language (synonyms, word order, context)
  cannot be learned from tens of thousands of pairs.
- **Subwords help with unseen words:** on queries containing a word that never appeared in a
  training query, the from-scratch model holds up better than BM25, because the pieces of an
  unknown word still carry meaning.
- **What it learned is uneven:** tokens that appear in many queries get meaningful
  neighbours (`charger` next to `lightning`, `usb`, `mfi`; `dog` next to `dogs`, `pet`,
  `puppy`), while tokens seen rarely in queries keep near-random embeddings.
- **Where it fails, by construction:** mean pooling has no notion of order, so a reordered
  query gets *exactly* the same vector; "with" and "without" differ by one token in a short
  average, so a negated query stays very close to the original. Transformers fix order and
  context with attention, which is the difference between this model and MiniLM.

## What actually happens during fine-tuning

Fine-tuning (phase 4) is the same loop as training from scratch, started from pretrained
weights instead of random ones. Code: [`src/search/train/bi_encoder.py`](../../src/search/train/bi_encoder.py),
results: [`reports/phase4_finetune/report.md`](../../reports/phase4_finetune/report.md).

One step:

1. **Forward pass:** encode a batch of queries and products, compute the InfoNCE loss.
2. **Backward pass:** backpropagation computes the gradient of the loss with respect to every
   trainable weight: the direction in which a small change would lower the loss.
3. **Gradient clipping:** if the gradient's overall length exceeds a limit, it is scaled down.
   One bad batch then cannot throw the weights far from where they were.
4. **Optimizer step (AdamW):** instead of moving each weight by its raw gradient, Adam keeps
   running averages of each weight's gradient (momentum: smooths noise between batches) and
   of its squared gradient (scales the step so rarely-updated weights still move). The "W"
   is decoupled weight decay: weights shrink slightly every step, independent of the
   gradient, which keeps them from growing without need.
5. **Learning rate schedule:** the step size starts near zero and rises over a short
   **warmup** (early gradients are large and noisy, and Adam's averages are still empty),
   then follows a **cosine decay** towards zero, so late steps make fine adjustments instead
   of undoing earlier ones.

Choices that are specific to fine-tuning:

- **Learning rate:** much smaller than from scratch (the from-scratch model here uses a
  large one): pretrained weights are already good, and large steps destroy what pretraining
  learned (catastrophic forgetting).
- **Layer freezing:** the bottom transformer layers learn general language features, the top
  ones task-specific ones. Freezing the bottom layers (no gradients, no optimizer state) cuts
  memory and time and protects general knowledge; phase 4 measured the trade-off.
- **LoRA:** instead of updating a large weight matrix W, train a small low-rank correction
  W + B·A (A and B have rank r, far fewer numbers than W) and merge it into W afterwards, so
  serving cost does not change. Phase 4 implements it by hand and compares it with full
  fine-tuning and layer freezing.
