from search.query.parse import QueryParser, edits1
from search.text import clean_field, tokenize

LEXICON = {"stainless": 50, "steel": 80, "shower": 30, "adidas": 40, "dress": 25, "drees": 1}
BRANDS = {"adidas", "under armour", "amazon basics"}


def parser(**kw) -> QueryParser:
    return QueryParser(LEXICON, BRANDS, **kw)


def test_clean_field_strips_html_and_entities():
    assert clean_field("<p>Soft &amp; warm</p>\n<br/> cotton") == "Soft & warm cotton"
    assert clean_field(None) == ""


def test_tokenize_normalises_case_accents_and_punctuation():
    assert tokenize("Café  BLACK-Shoes, 2.5 oz!") == ["cafe", "black", "shoes", "2.5", "oz"]


def test_edits1_contains_all_edit_types():
    e = edits1("abc")
    assert {"ab", "bac", "abd", "abcd"} <= e


def test_spelling_corrects_to_known_term():
    p = parser().parse("stainlss steel")
    assert p.search_tokens == ["stainless", "steel"]
    assert p.corrections == {"stainlss": "stainless"}


def test_spelling_prefers_most_frequent_candidate():
    # "dreas" is one edit from both "dress" (25) and "drees" (1)
    assert parser().correct("dreas") == "dress"


def test_spelling_leaves_short_numeric_and_known_tokens():
    p = parser()
    assert p.correct("abc") == "abc"  # shorter than min_token_len
    assert p.correct("64gb") == "64gb"  # not alphabetic
    assert p.correct("steel") == "steel"


def test_spelling_can_be_disabled():
    p = parser(spelling=False).parse("stainlss steel")
    assert p.search_tokens == ["stainlss", "steel"]
    assert p.corrections == {}


def test_brand_longest_match_wins():
    assert parser().parse("under armour hoodie").brand == "under armour"
    assert parser().parse("addidas bag").brand == "adidas"  # after spelling correction
    assert parser().parse("plain hoodie").brand is None


def test_colours_sizes_and_numbers():
    p = parser().parse("Black running shoes size 10 and 12 oz bottle XL")
    assert p.colours == ["black"]
    assert "12 oz" in p.sizes and "size 10" in p.sizes and "xl" in p.sizes
    assert p.has_number


def test_parse_is_deterministic():
    p = parser()
    assert p.parse("stainlss shower adidas") == p.parse("stainlss shower adidas")
