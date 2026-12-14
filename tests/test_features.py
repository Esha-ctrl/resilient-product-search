import pytest

from search.config import EvalConfig, Settings
from search.query.parse import QueryParser
from search.rank.features import FEATURE_NAMES, FIELD_FEATURES, Product, pair_features
from search.rank.ltr import LABEL_GRADES, label_gain
from search.serve.app import AppState

PARSER = QueryParser({"shoes": 10, "running": 10}, {"nike"}, spelling=False)

PRODUCT = Product(
    product_id="p1",
    title="Nike Air Running Shoes Black 12 oz",
    brand="Nike",
    color="Black/White",
    bullet_point="Lightweight mesh. Size 10 available.",
    description="",
)


def test_feature_names_are_unique_and_cover_db_and_text_features():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    text_features = set(pair_features(PARSER.parse("x"), PRODUCT))
    db_features = {"bm25_all", *FIELD_FEATURES.values()}
    assert text_features | db_features == set(FEATURE_NAMES)
    assert not text_features & db_features


def test_pair_features_values():
    f = pair_features(PARSER.parse("nike black running shoes 12 oz"), PRODUCT)
    assert f["title_overlap"] == 1.0
    # query bigrams: nike black, black running, running shoes, shoes 12, 12 oz
    assert f["title_bigram_overlap"] == pytest.approx(2 / 5)  # running shoes, 12 oz
    assert f["brand_match"] == 1.0 and f["query_has_brand"] == 1.0
    assert f["colour_match"] == 1.0
    assert f["number_match"] == 1.0 and f["size_match"] == 1.0
    assert f["has_description"] == 0.0 and f["has_bullets"] == 1.0
    assert 0.0 <= f["content_quality"] <= 1.0


def test_pair_features_no_match():
    f = pair_features(PARSER.parse("garden hose"), PRODUCT)
    assert f["title_overlap"] == 0.0 and f["any_field_overlap"] == 0.0
    assert f["brand_match"] == 0.0 and f["query_has_brand"] == 0.0


def test_label_gain_matches_official_gains_by_grade():
    gains = EvalConfig().gains
    lg = label_gain(gains)
    for label, grade in LABEL_GRADES.items():
        assert lg[grade] == gains[label]
    assert lg == [0.0, 0.01, 0.1, 1.0]


def test_missing_model_degrades_instead_of_failing(tmp_path):
    s = Settings()
    s.rank.model_dir = tmp_path  # no ACTIVE pointer
    state = AppState(s)
    state.load_model()
    assert state.model is None
    assert state.model_fallback == "ltr_model_unavailable"
