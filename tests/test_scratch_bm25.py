"""From-scratch BM25 (phase 6): formula by hand-computed examples, tokenizer rules,
tie-breaking and length quantisation. Agreement with pg_search: jobs/compare_bm25.py."""

import math

import pytest

from scratch.bm25 import BM25, quantize_length, tokenize


def test_tokenizer_follows_unicode_word_rules():
    assert tokenize("Men's Running-Shoes, Size 10.5 (2-Pack)") == [
        "men's", "running", "shoes", "size", "10.5", "2", "pack",
    ]  # fmt: skip
    assert tokenize("3.5mm jack 1,000 pcs B07XYZ12 e.g. a_b") == [
        "3.5mm", "jack", "1,000", "pcs", "b07xyz12", "e.g", "a_b",
    ]  # fmt: skip
    colon = chr(0xFF1A)  # full-width colon, common in imported listings; joins letters
    assert tokenize(f"Color{colon}Black") == [f"color{colon}black"]
    assert tokenize("Café 2m² ½ cup™") == ["café", "2m", "²", "½", "cup", "™"]
    tree = "\U0001f384\ufe0f"  # emoji + variation selector: one token, the selector stays on it
    assert tokenize(f"{tree}soft") == [tree, "soft"]
    # Known gap (reports/phase6_bm25/): pictographs in older Unicode blocks such as U+2764
    # are dropped here, while pg_search keeps them as tokens.
    assert tokenize("\u2764 soft") == ["soft"]
    assert tokenize("a.1 x-y !!") == ["a", "1", "x", "y"]


def test_length_quantisation_matches_lucene_small_float():
    assert [quantize_length(n) for n in range(24)] == list(range(24))  # exact below 24
    assert [quantize_length(n) for n in (24, 31, 32, 39, 40, 41, 100, 1000)] == [
        24, 31, 32, 39, 40, 40, 96, 984,
    ]  # fmt: skip
    assert all(quantize_length(n) <= n for n in range(5000))  # always rounds down


def bm25_by_hand(tf, length, avg_length, n_docs, df, k1=1.2, b=0.75):
    idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
    return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_length))


def test_scores_match_the_formula_computed_by_hand():
    docs = {"d1": "red shoe", "d2": "red red dress", "d3": "blue shirt for men"}
    index = BM25(list(docs), {"title": list(docs.values())}, {"title": 2.0})
    avg = (2 + 3 + 4) / 3
    scores = dict(zip(index.ids, index.scores("red"), strict=True))
    assert scores["d1"] == pytest.approx(2.0 * bm25_by_hand(1, 2, avg, 3, 2))
    assert scores["d2"] == pytest.approx(2.0 * bm25_by_hand(2, 3, avg, 3, 2))
    assert scores["d3"] == 0.0
    # a repeated query term is scored twice, as in Tantivy
    assert index.scores("red red")[0] == pytest.approx(2 * scores["d1"])


def test_fields_are_scored_separately_and_boosted():
    index = BM25(
        ["a", "b"],
        {"title": ["kettle", "toaster"], "description": ["toaster", "kettle"]},
        {"title": 3.0, "description": 1.0},
    )
    one = bm25_by_hand(1, 1, 1.0, 2, 1)  # each term in 1 of 2 docs per field, length 1
    assert index.scores("kettle").tolist() == pytest.approx([3.0 * one, 1.0 * one])
    assert [p for p, _ in index.search("kettle", 2)] == ["a", "b"]  # title boost wins


def test_ties_are_broken_by_product_id_and_only_matches_are_returned():
    index = BM25(["c", "a", "b", "z"], {"title": ["x", "x", "x", "y"]}, {"title": 1.0})
    hits = index.search("x", 10)
    assert [p for p, _ in hits] == ["a", "b", "c"]
    assert [p for p, _ in index.search("x", 2)] == ["a", "b"]
    assert index.search("nothing", 5) == []
