import pyarrow as pa
import pytest

from search.config import SubsetConfig
from search.ingest.esci import choose_subset


def examples() -> pa.Table:
    rows = []
    for qid in range(10):  # 10 test queries, 3 labelled products each
        rows += [(qid, f"t{qid}-{i}", "test") for i in range(3)]
    for qid in range(100, 110):  # 10 train queries, 2 labelled products each
        rows += [(qid, f"r{qid}-{i}", "train") for i in range(2)]
    qids, pids, splits = zip(*rows, strict=True)
    return pa.table({"query_id": list(qids), "product_id": list(pids), "split": list(splits)})


ALL_PRODUCTS = (
    [f"t{q}-{i}" for q in range(10) for i in range(3)]
    + [f"r{q}-{i}" for q in range(100, 110) for i in range(2)]
    + [f"x{i}" for i in range(50)]
)


def cfg(**kw) -> SubsetConfig:
    base = dict(
        size=30,
        n_eval_queries=4,
        n_golden_queries=2,
        n_train_queries=3,
        n_valid_queries=2,
        seed=1,
    )
    return SubsetConfig(**{**base, **kw})


def test_subset_contains_every_labelled_product_of_selected_queries():
    s = choose_subset(examples(), ALL_PRODUCTS, cfg())
    assert len(s.eval_query_ids) == 4
    assert set(s.golden_query_ids) <= set(s.eval_query_ids)
    for qid in s.eval_query_ids:
        assert {f"t{qid}-{i}" for i in range(3)} <= set(s.product_ids)
    for qid in s.train_query_ids + s.valid_query_ids:
        assert {f"r{qid}-{i}" for i in range(2)} <= set(s.product_ids)
    assert len(s.product_ids) == 30
    assert s.n_required == 4 * 3 + 5 * 2


def test_splits_never_mix():
    s = choose_subset(examples(), ALL_PRODUCTS, cfg())
    assert all(q < 100 for q in s.eval_query_ids)  # test split only
    assert all(q >= 100 for q in s.train_query_ids + s.valid_query_ids)  # train split only
    assert not set(s.train_query_ids) & set(s.valid_query_ids)
    assert (len(s.train_query_ids), len(s.valid_query_ids)) == (3, 2)


def test_subset_is_deterministic_and_seed_dependent():
    assert choose_subset(examples(), ALL_PRODUCTS, cfg()) == choose_subset(
        examples(), ALL_PRODUCTS, cfg()
    )
    assert choose_subset(examples(), ALL_PRODUCTS, cfg(seed=2)) != choose_subset(
        examples(), ALL_PRODUCTS, cfg()
    )


def test_subset_never_drops_labelled_products():
    with pytest.raises(ValueError, match="labelled products"):
        choose_subset(examples(), ALL_PRODUCTS, cfg(size=5))
