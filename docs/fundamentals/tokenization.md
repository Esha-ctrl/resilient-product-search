# Tokenization from scratch: BPE vs WordPiece

Code: [`scratch/bpe.py`](../../scratch/bpe.py). Comparison with the tokenizer used in serving:
[`jobs/compare_tokenizers.py`](../../jobs/compare_tokenizers.py), results in
[`reports/phase6_tokenizers/report.md`](../../reports/phase6_tokenizers/report.md) (generated).

## Why models do not read words

A neural model needs a fixed list of symbols (its vocabulary), each mapped to a row of an
embedding table. Two extremes both fail:

- **Words as symbols:** the vocabulary grows without limit (model numbers, brand names,
  typos), and every word not in the list becomes one useless "unknown" symbol. The report
  measures how many words in held-out product titles and in queries never appear in the
  training titles: a word-level vocabulary would lose all of them.
- **Characters as symbols:** nothing is unknown, but sequences become several times longer
  (attention cost grows with the square of the length) and the model has to learn spelling
  before it can learn meaning.

**Subword tokenizers** sit in between: frequent words are one token, rare ones are split
into known pieces, so nothing is lost and common text stays short.

## Byte-pair encoding (BPE)

Training is a greedy compression loop:

1. Split text into words and count them; spell each word as characters, marking the last one
   with `</w>` so a piece at the end of a word ("er</w>" in "mixer") differs from the same
   letters inside one ("er" in "eraser").
2. Count all adjacent symbol pairs, weighted by word frequency.
3. Merge the most frequent pair into a new symbol, record the merge, and repeat until the
   vocabulary has the requested size.

The first merges are the most common letter pairs in product titles (`in`, `an`, `er</w>`,
...); later ones build whole words, then brand names. Encoding a new word replays the merges
in the order they were learned, so the result is deterministic.

The naive loop recounts every pair after every merge. The implementation instead updates
only the words that contain the merged pair and keeps candidate pairs in a heap, which
makes a 30K vocabulary train in seconds in pure Python; a unit test checks that it learns
exactly the same merges as the naive version.

## WordPiece, the tokenizer in the served model

MiniLM uses WordPiece (BERT's tokenizer): the same idea of subwords, with two differences.
Pieces that continue a word are written with `##` instead of marking the end of a word, and
merges are chosen by how much they increase the likelihood of the training text, not by raw
frequency. Encoding is greedy longest-match-first from the start of the word.

## What the comparison shows

- **The training text matters more than the algorithm.** BPE trained on product titles needs
  far fewer pieces per word on product text than general-English WordPiece of the same
  vocabulary size, and roughly matches it with a much smaller vocabulary. WordPiece splits
  brand and product words it rarely saw in general text (`air|pods`, `kitchen|aid`,
  `fuji|film`), the title-trained BPE keeps them whole.
- **Vocabulary size is a trade-off.** A 1K vocabulary splits most words into several
  pieces (long sequences, little meaning per token); larger vocabularies keep more words
  whole but need a bigger embedding table, and rare tokens get few training examples each.
- **Nothing helps with misspellings by itself.** "wireles" becomes `wire|les` in every
  tokenizer: a different token sequence from "wireless", which is why query-side spelling
  correction (phase 1) still matters in front of a neural model.
- **Model numbers are split into fragments** (`b|07|xy|z|12`) by every subword tokenizer.
  Exact identifiers are a job for lexical search (BM25), not for embeddings: one more reason
  the served system is hybrid.

## Why the served model keeps its own tokenizer

A pretrained model's embedding table is indexed by its tokenizer's vocabulary: a new
tokenizer means new token ids, so the model would have to be trained again from scratch. A
domain tokenizer is worth it only when training a model from scratch (as in the two-tower
experiment, `docs/fundamentals/embeddings.md`) or when sequences are long enough that their
length dominates cost.
