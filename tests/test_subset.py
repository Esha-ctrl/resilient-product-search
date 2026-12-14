import pyarrow as pa
import pytest

from search.config import SubsetConfig
from search.ingest.esci import choose_subset


def examples() -> pa.Table:
    rows = []
    for qid in range(10):  # 10 test queries, 3 labelled products each
        rows += [(qid, f"t{qid}-{i}", "test") for i in range(3)]
    rows += [(100, "train-only", "train")]
    qids, pids, splits = zip(*rows, strict=True)
    return pa.table({"query_id": list(qids), "product_id": list(pids), "split": list(splits)})


ALL_PRODUCTS = [f"t{q}-{i}" for q in range(10) for i in range(3)] + [f"x{i}" for i in range(50)]


def test_subset_contains_every_labelled_product_of_eval_queries():
    cfg = SubsetConfig(size=20, n_eval_queries=4, n_golden_queries=2, seed=1)
    s = choose_subset(examples(), ALL_PRODUCTS, cfg)
    assert len(s.eval_query_ids) == 4
    assert set(s.golden_query_ids) <= set(s.eval_query_ids)
    for qid in s.eval_query_ids:
        assert {f"t{qid}-{i}" for i in range(3)} <= set(s.product_ids)
    assert len(s.product_ids) == 20
    assert s.n_required == 12


def test_subset_is_deterministic_and_seed_dependent():
    cfg = SubsetConfig(size=20, n_eval_queries=4, n_golden_queries=2, seed=1)
    assert choose_subset(examples(), ALL_PRODUCTS, cfg) == choose_subset(
        examples(), ALL_PRODUCTS, cfg
    )
    other = choose_subset(examples(), ALL_PRODUCTS, cfg.model_copy(update={"seed": 2}))
    assert other != choose_subset(examples(), ALL_PRODUCTS, cfg)


def test_subset_never_drops_labelled_products():
    cfg = SubsetConfig(size=5, n_eval_queries=4, n_golden_queries=2, seed=1)
    with pytest.raises(ValueError, match="labelled products"):
        choose_subset(examples(), ALL_PRODUCTS, cfg)
