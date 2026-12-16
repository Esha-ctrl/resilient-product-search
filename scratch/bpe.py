"""Byte-pair encoding from scratch (phase 6), trained on product titles and compared with the
pretrained MiniLM WordPiece tokenizer (jobs/compare_tokenizers.py,
docs/fundamentals/tokenization.md).

Training (Sennrich et al., 2016):
  1. Split text into words (pre-tokenisation) and count each distinct word once with its
     frequency, so the work grows with the vocabulary, not with the corpus.
  2. Spell every word as characters; the last one carries an end-of-word marker, so "case"
     at the end of a word ("case</w>") stays distinct from "case" inside "casein".
  3. Count every adjacent symbol pair, weighted by word frequency. Merge the most frequent
     pair into a new symbol everywhere, record the merge, and repeat until the vocabulary
     has the requested size. Ties go to the alphabetically smallest pair (deterministic).

Encoding replays the learned merges on a new word in the order they were learned. Characters
never seen in training become <unk>.

The pair counts are updated incrementally: a merge touches only the words that contain the
merged pair, and a heap finds the next most frequent pair (stale heap entries are skipped).
"""

import heapq
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import pairwise

END = "</w>"
UNK = "<unk>"
# Pre-tokenisation: runs of letters/digits, or a single punctuation character.
_PRE_RE = re.compile(r"[^\W_]+|[^\w\s]|_")

Pair = tuple[str, str]


def pre_tokenize(text: str) -> list[str]:
    return _PRE_RE.findall(text.lower())


def _spell(word: str) -> list[str]:
    return [*word[:-1], word[-1] + END]


def _pairs(symbols: list[str]) -> Iterable[Pair]:
    return pairwise(symbols)


class BPE:
    def __init__(self, merges: list[Pair], alphabet: set[str]) -> None:
        self.merges = merges
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.alphabet = alphabet
        self.vocab = sorted(alphabet | {a + b for a, b in merges} | {UNK})
        self._cache: dict[str, tuple[str, ...]] = {}

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> "BPE":
        freqs = Counter(w for t in texts for w in pre_tokenize(t))
        words = [_spell(w) for w in freqs]
        counts = list(freqs.values())
        alphabet = {s for w in words for s in w}

        pair_count: Counter[Pair] = Counter()
        where: dict[Pair, set[int]] = defaultdict(set)  # pair -> words containing it
        for i, symbols in enumerate(words):
            for p in _pairs(symbols):
                pair_count[p] += counts[i]
                where[p].add(i)
        heap = [(-n, p) for p, n in pair_count.items()]
        heapq.heapify(heap)

        merges: list[Pair] = []
        while len(alphabet) + len(merges) < vocab_size and heap:
            neg, best = heapq.heappop(heap)
            if pair_count.get(best, 0) != -neg or -neg < 2:
                continue  # stale entry (the count changed since it was pushed), or too rare
            merges.append(best)
            merged = best[0] + best[1]
            for i in list(where[best]):
                old = words[i]
                new, j = [], 0
                while j < len(old):
                    if j + 1 < len(old) and (old[j], old[j + 1]) == best:
                        new.append(merged)
                        j += 2
                    else:
                        new.append(old[j])
                        j += 1
                touched = set()
                for p in _pairs(old):  # remove the word's old pairs ...
                    pair_count[p] -= counts[i]
                    where[p].discard(i)
                    touched.add(p)
                for p in _pairs(new):  # ... and add its new ones
                    pair_count[p] += counts[i]
                    where[p].add(i)
                    touched.add(p)
                words[i] = new
                for p in touched:
                    if pair_count[p] > 0:
                        heapq.heappush(heap, (-pair_count[p], p))
            del pair_count[best], where[best]
        return cls(merges, alphabet)

    def encode_word(self, word: str) -> tuple[str, ...]:
        if word in self._cache:
            return self._cache[word]
        symbols = [s if s in self.alphabet else UNK for s in _spell(word)]
        while len(symbols) > 1:
            ranked = [(self.ranks.get(p, len(self.ranks)), k) for k, p in
                      enumerate(_pairs(symbols))]  # fmt: skip
            rank, _ = min(ranked)
            if rank == len(self.ranks):
                break  # no learned merge applies any more
            pair = self.merges[rank]
            out, j = [], 0
            while j < len(symbols):
                if j + 1 < len(symbols) and (symbols[j], symbols[j + 1]) == pair:
                    out.append(pair[0] + pair[1])
                    j += 2
                else:
                    out.append(symbols[j])
                    j += 1
            symbols = out
        result = tuple(symbols)
        self._cache[word] = result
        return result

    def encode(self, text: str) -> list[str]:
        return [s for w in pre_tokenize(text) for s in self.encode_word(w)]

    def decode(self, tokens: list[str]) -> str:
        """Inverse of encode for known characters: words separated by single spaces."""
        return "".join(tokens).replace(END, " ").strip()
