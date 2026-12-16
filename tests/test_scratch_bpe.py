"""From-scratch BPE (phase 6): merge order, encoding, unknown characters, determinism, and
the fast incremental trainer against a slow reference that recounts every pair each step."""

import random
from collections import Counter
from itertools import pairwise

from scratch.bpe import BPE, END, UNK, pre_tokenize

TOY = ["low"] * 5 + ["lower"] * 2 + ["newest"] * 6 + ["widest"] * 3


def reference_merges(texts: list[str], n_merges: int) -> list[tuple[str, str]]:
    """Textbook BPE: after every merge, count all pairs again from scratch."""
    freqs = Counter(w for t in texts for w in pre_tokenize(t))
    words = {w: [*w[:-1], w[-1] + END] for w in freqs}
    merges = []
    for _ in range(n_merges):
        counts = Counter()
        for w, symbols in words.items():
            for p in pairwise(symbols):
                counts[p] += freqs[w]
        if not counts or max(counts.values()) < 2:
            break
        top = max(counts.values())
        best = min(p for p, c in counts.items() if c == top)  # same tie rule
        merges.append(best)
        for w, symbols in words.items():
            out, j = [], 0
            while j < len(symbols):
                if j + 1 < len(symbols) and (symbols[j], symbols[j + 1]) == best:
                    out.append(best[0] + best[1])
                    j += 2
                else:
                    out.append(symbols[j])
                    j += 1
            words[w] = out
    return merges


def test_first_merges_on_the_classic_example():
    bpe = BPE.train(TOY, vocab_size=1000)
    # "es" and "st</w>" both occur 9 times; the tie goes to the alphabetically smaller pair.
    assert bpe.merges[:3] == [("e", "s"), ("es", "t" + END), ("l", "o")]


def test_incremental_training_matches_the_reference():
    rng = random.Random(0)
    syllables = ["ka", "to", "mi", "ne", "ru", "so", "ba", "li"]
    words = ["".join(rng.choice(syllables) for _ in range(rng.randint(1, 4))) for _ in range(60)]
    texts = [" ".join(rng.choice(words) for _ in range(rng.randint(2, 8))) for _ in range(300)]
    bpe = BPE.train(texts, vocab_size=10_000)  # until no pair occurs twice
    assert bpe.merges == reference_merges(texts, len(bpe.merges) + 5)


def test_encode_decode_and_unknown_characters():
    bpe = BPE.train(TOY * 3, vocab_size=1000)
    assert bpe.encode("lowest") == ["low", "est" + END]
    assert bpe.decode(bpe.encode("lowest newer")) == "lowest newer"
    assert bpe.encode("lox") == ["lo", UNK]  # "x" never occurred in training


def test_training_is_deterministic_and_respects_the_vocabulary_size():
    a = BPE.train(TOY, vocab_size=15)
    b = BPE.train(TOY, vocab_size=15)
    assert a.merges == b.merges
    assert len(a.alphabet) + len(a.merges) == 15


def test_pre_tokenize_splits_words_and_punctuation():
    assert pre_tokenize("Men's USB-C, 10.5oz") == ["men", "'", "s", "usb", "-", "c", ",", "10",
                                                   ".", "5oz"]  # fmt: skip
