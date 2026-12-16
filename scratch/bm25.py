"""BM25 from scratch (phase 6), written to match what pg_search (Tantivy) computes, so the two
can be compared ranking by ranking (jobs/compare_bm25.py, docs/notes/bm25-from-scratch.md).

For a query q and a document d, with each field f scored separately and then boosted:

    score(q, d) = sum over fields f:  boost_f * sum over terms t in q:  idf_f(t) * tf_part

    idf_f(t) = ln(1 + (N - df_f(t) + 0.5) / (df_f(t) + 0.5))
    tf_part  = tf * (k1 + 1) / (tf + k1 * (1 - b + b * len_f(d) / avglen_f))

N is the number of documents, df_f(t) the number of documents whose field f contains t,
tf the count of t in d's field f, len_f(d) its token count and avglen_f the mean over all
documents (empty fields count as length 0). Like Lucene, Tantivy stores each field length
in one byte, so lengths above 23 are rounded down to a coarse scale (`quantize_length`); the
average uses exact counts. k1 = 1.2 controls how fast repeated terms stop
adding score; b = 0.75 how much long fields are penalised. These are Tantivy's defaults.

Storage is a sparse term-count matrix per field (scipy.sparse, columns = terms), only so
that 150K products fit in memory; all BM25 arithmetic is written out below.
"""

import math
import unicodedata
from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy import sparse

K1 = 1.2
B = 0.75

# pg_search's default tokenizer is Unicode word segmentation (UAX #29, "unicode_words"),
# lower-cased. The rules that matter for product text, written out:
#   letters, digits and marks in a row form one word ("b07xyz12", "128gb", "5mm", "café")
#   ' . : join letters on both sides ("men's", "e.g", also the full-width colon)
#   . , ; ' join digits on both sides ("3.5", "1,000")
#   _ joins anything word-like ("a_b")
#   other numbers ("²", "½", "①") and pictographs ("™", "©", emoji) are one-character
#   tokens of their own
# Everything else (spaces, punctuation, most symbols) separates words and is dropped.
# Measured agreement with pg_search's own tokenizer: reports/phase6_bm25/.
_WORD_CATEGORIES = {"Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Nl", "Mn", "Mc", "Me", "Pc"}
# UAX #29 MidLetter + MidNumLet (join letters) and MidNum + MidNumLet (join digits).
_MID_NUM_LET = set(".'\u2018\u2019\u2024\ufe52\uff07\uff0e")
_JOIN_LETTERS = _MID_NUM_LET | set(":\u00b7\u0387\u055f\u05f4\u2027\ufe13\ufe55\uff1a")
_JOIN_DIGITS = _MID_NUM_LET | set(
    ",;\u037e\u0589\u060c\u060d\u066c\u07f8\u2044\ufe10\ufe14\ufe50\ufe54\uff0c\uff1b"
)
_EXTEND = {"Mn", "Mc", "Me"}  # combining marks and variation selectors attach to what precedes


def _is_word_char(c: str) -> bool:
    return unicodedata.category(c) in _WORD_CATEGORIES


def _is_letter(c: str) -> bool:
    return unicodedata.category(c)[0] == "L" or unicodedata.category(c) == "Nl"


def _is_single_token(c: str) -> bool:
    """Approximation of Extended_Pictographic plus 'other numbers' (Python has no property
    for the former): emoji blocks and the common trade-mark signs."""
    cat = unicodedata.category(c)
    return cat == "No" or (cat == "So" and (ord(c) >= 0x1F000 or c in "\u00a9\u00ae\u2122"))


def tokenize(text: str) -> list[str]:
    """pg_search's default tokenizer (Unicode words, lower case)."""
    text = text.lower()
    tokens: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if _is_single_token(c):
            start = i
            i += 1
            while i < n and (unicodedata.category(text[i]) in _EXTEND or text[i] == "\u200d"):
                i += 1  # e.g. the emoji variation selector U+FE0F belongs to the emoji
            tokens.append(text[start:i])
            continue
        if not _is_word_char(c) or unicodedata.category(c) in _EXTEND:
            i += 1  # a mark without a base character, or a separator
            continue
        start = i
        i += 1
        while i < n:
            c = text[i]
            if _is_word_char(c):
                i += 1
                continue
            if i + 1 >= n or not _is_word_char(text[i + 1]):
                break
            prev, nxt = text[i - 1], text[i + 1]
            letters = c in _JOIN_LETTERS and _is_letter(prev) and _is_letter(nxt)
            digits = c in _JOIN_DIGITS and prev.isdecimal() and nxt.isdecimal()
            if not (letters or digits):
                break
            i += 2
        tokens.append(text[start:i])
    return tokens


def _long_to_int4(i: int) -> int:
    """Lucene's SmallFloat.longToInt4: a float with a 3-bit mantissa, rounded down."""
    n_bits = i.bit_length()
    if n_bits < 4:
        return i
    shift = n_bits - 4
    return ((i >> shift) & 0x07) | ((shift + 1) << 3)


def _int4_to_long(i: int) -> int:
    bits, shift = i & 0x07, (i >> 3) - 1
    return bits if shift == -1 else (bits | 0x08) << shift


_FREE = 255 - _long_to_int4(2**31 - 1)  # 24 lengths stored exactly


def quantize_length(n: int) -> int:
    """The length Tantivy (and Lucene) see after one-byte encoding: exact below 24, then
    3 significant bits (e.g. 100 -> 88, 1000 -> 984)."""
    if n < _FREE:
        return n
    return _FREE + _int4_to_long(_long_to_int4(n - _FREE))


def idf(n_docs: int, df: np.ndarray) -> np.ndarray:
    """Rare terms weigh more; the +1 inside the log keeps it positive for very common terms."""
    return np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def tf_part(tf: np.ndarray, length: np.ndarray, avg_length: float, k1: float, b: float):
    """Saturating term frequency with length normalisation."""
    norm = k1 * (1.0 - b + b * length / avg_length)
    return tf * (k1 + 1.0) / (tf + norm)


class _Field:
    """Term counts of one field: a documents x terms matrix stored column-wise (CSC), so the
    documents containing a term are one contiguous slice (an inverted index)."""

    def __init__(self, counts: sparse.csc_matrix, lengths: np.ndarray) -> None:
        self.counts = counts
        self.avg_length = float(lengths.mean()) if len(lengths) else 0.0  # exact counts
        table = {int(n): quantize_length(int(n)) for n in np.unique(lengths)}
        self.lengths = np.array([table[int(n)] for n in lengths], dtype=np.float64)
        self.df = np.diff(counts.indptr)  # documents per term (nonzeros per column)

    def postings(self, term_id: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.counts.indptr[term_id], self.counts.indptr[term_id + 1]
        return self.counts.indices[lo:hi], self.counts.data[lo:hi]


class BM25:
    def __init__(
        self,
        ids: Sequence[str],
        fields: dict[str, Sequence[str]],
        boosts: dict[str, float],
        *,
        k1: float = K1,
        b: float = B,
    ) -> None:
        self.ids = np.asarray(ids)
        self.n_docs = len(ids)
        self.boosts = boosts
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        built: dict[str, tuple[list[int], list[int], list[int], np.ndarray]] = {}
        for name, texts in fields.items():
            rows: list[int] = []
            cols: list[int] = []
            vals: list[int] = []
            lengths = np.zeros(self.n_docs, dtype=np.float64)
            for d, text in enumerate(texts):
                tokens = tokenize(text or "")
                lengths[d] = len(tokens)
                for term, n in Counter(tokens).items():
                    rows.append(d)
                    cols.append(self.vocab.setdefault(term, len(self.vocab)))
                    vals.append(n)
            built[name] = (rows, cols, vals, lengths)
        shape = (self.n_docs, len(self.vocab))  # one shared term id space for all fields
        self.fields = {
            name: _Field(
                sparse.csc_matrix(
                    (np.asarray(vals, np.float64), (rows, cols)), shape=shape
                ),  # duplicates cannot occur: one entry per (document, term)
                lengths,
            )
            for name, (rows, cols, vals, lengths) in built.items()
        }
        # Ties are broken by product_id ascending, as in the served SQL.
        self._id_rank = np.argsort(np.argsort(self.ids, kind="stable"), kind="stable")

    def scores(self, query: str) -> np.ndarray:
        """Score of every document (0 where no query term occurs in any field)."""
        out = np.zeros(self.n_docs)
        terms = tokenize(query)  # as in Tantivy, a repeated query term is scored each time
        for name, field in self.fields.items():
            boost = self.boosts[name]
            for term in terms:
                t = self.vocab.get(term)
                if t is None or field.df[t] == 0:
                    continue
                docs, tf = field.postings(t)
                w = idf(self.n_docs, np.float64(field.df[t]))
                out[docs] += (
                    boost * w * tf_part(tf, field.lengths[docs], field.avg_length, self.k1, self.b)
                )
        return out

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        s = self.scores(query)
        hits = np.flatnonzero(s > 0)
        if len(hits) > k:  # only the top k need a full sort
            hits = hits[np.argpartition(-s[hits], k - 1)[:k]]
            # keep every document tied with the k-th score, so tie-breaking stays exact
            hits = np.flatnonzero(s >= s[hits].min())
        order = np.lexsort((self._id_rank[hits], -s[hits]))[:k]
        return [(str(self.ids[hits[i]]), float(s[hits[i]])) for i in order]

    def memory_bytes(self) -> int:
        return sum(
            f.counts.data.nbytes + f.counts.indices.nbytes + f.counts.indptr.nbytes
            + f.lengths.nbytes
            for f in self.fields.values()
        )  # fmt: skip


def _check_formula() -> None:  # pragma: no cover - documentation of the math by example
    """idf of a term in 1 of 3 documents: ln(1 + 2.5 / 1.5)."""
    assert math.isclose(float(idf(3, np.float64(1))), math.log(1 + 2.5 / 1.5))
