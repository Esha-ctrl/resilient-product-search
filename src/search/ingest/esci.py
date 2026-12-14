"""Load the ESCI dataset (US locale, reduced version) into Postgres.

Idempotent: every run rebuilds the tables in one transaction from the pinned, checksum-verified
files, so re-running gives the same catalog. Subset construction follows ADR 0002.
"""

import hashlib
import logging
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from psycopg.types.json import Jsonb

from search.config import DatasetConfig, DatasetFile, Settings, SubsetConfig
from search.db import ensure_schema
from search.text import clean_field

log = logging.getLogger(__name__)

PRODUCT_COLUMNS = {
    "product_title": "title",
    "product_brand": "brand",
    "product_color": "color",
    "product_bullet_point": "bullet_point",
    "product_description": "description",
}


class ChecksumError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch_verified(cfg: DatasetConfig, f: DatasetFile) -> Path:
    """Return the local path of a dataset file, downloading it if missing. Always verifies."""
    path = cfg.raw_dir / f.name
    if not path.exists():
        cfg.raw_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        log.info("downloading %s", cfg.url(f))
        urllib.request.urlretrieve(cfg.url(f), tmp)
        tmp.replace(path)
    digest = sha256_file(path)
    if digest != f.sha256 or path.stat().st_size != f.size:
        raise ChecksumError(f"{path.name}: sha256 {digest} != expected {f.sha256}")
    return path


@dataclass(frozen=True)
class Subset:
    eval_query_ids: list[int]
    golden_query_ids: list[int]
    train_query_ids: list[int]  # LTR training queries (train split)
    valid_query_ids: list[int]  # LTR early-stopping queries (train split, disjoint)
    product_ids: list[str]  # sorted
    n_required: int  # labelled products of the eval + train/valid queries


def _labelled(rows: pa.Table, qids: list[int]) -> set[str]:
    return set(
        pc.unique(rows.filter(pc.is_in(rows["query_id"], pa.array(qids)))["product_id"]).to_pylist()
    )


def choose_subset(examples: pa.Table, all_product_ids: list[str], cfg: SubsetConfig) -> Subset:
    """Pick eval, golden, train and valid queries and the product subset (ADR 0002, 0004).

    Every labelled product of every selected query is included; the rest is a seeded random
    fill. Raises instead of dropping labelled products when the target size is too small.
    Eval queries come only from the test split; train/valid only from the train split.
    """
    test = examples.filter(pc.equal(examples["split"], "test"))
    test_qids = sorted(pc.unique(test["query_id"]).to_pylist())
    rng = random.Random(cfg.seed)
    eval_qids = sorted(rng.sample(test_qids, min(cfg.n_eval_queries, len(test_qids))))
    golden = sorted(random.Random(cfg.seed + 1).sample(eval_qids, cfg.n_golden_queries))

    train = examples.filter(pc.equal(examples["split"], "train"))
    train_all = sorted(pc.unique(train["query_id"]).to_pylist())
    n_ltr = min(cfg.n_train_queries + cfg.n_valid_queries, len(train_all))
    ltr_qids = random.Random(cfg.seed + 2).sample(train_all, n_ltr)
    valid_qids = sorted(ltr_qids[: cfg.n_valid_queries])
    train_qids = sorted(ltr_qids[cfg.n_valid_queries :])

    required = _labelled(test, eval_qids) | _labelled(train, ltr_qids)
    if len(required) > cfg.size:
        raise ValueError(
            f"{len(required)} labelled products needed for the selected queries, "
            f"but subset size is {cfg.size}. Increase subset.size or select fewer queries."
        )
    pool = sorted(set(all_product_ids) - required)
    fill = rng.sample(pool, min(cfg.size - len(required), len(pool)))
    return Subset(
        eval_qids, golden, train_qids, valid_qids, sorted(required | set(fill)), len(required)
    )


def load_examples(path: Path, locale: str) -> pa.Table:
    t = pq.read_table(
        path,
        columns=[
            "query_id",
            "query",
            "product_id",
            "product_locale",
            "esci_label",
            "small_version",
            "split",
        ],
    )
    mask = pc.and_(pc.equal(t["product_locale"], locale), pc.equal(t["small_version"], 1))
    return t.filter(mask)


def iter_products(path: Path, locale: str, wanted: set[str]):
    """Yield cleaned product rows for the wanted ids, streaming the large parquet file."""
    pf = pq.ParquetFile(path)
    cols = ["product_id", "product_locale", *PRODUCT_COLUMNS]
    wanted_arr = pa.array(sorted(wanted))
    for batch in pf.iter_batches(columns=cols, batch_size=50_000):
        mask = pc.and_(
            pc.equal(batch["product_locale"], locale), pc.is_in(batch["product_id"], wanted_arr)
        )
        for row in batch.filter(mask).to_pylist():
            yield (row["product_id"], *(clean_field(row[c]) for c in PRODUCT_COLUMNS))


def us_product_ids(path: Path, locale: str) -> list[str]:
    t = pq.read_table(path, columns=["product_id", "product_locale"])
    return t.filter(pc.equal(t["product_locale"], locale))["product_id"].to_pylist()


def ingest(conn: psycopg.Connection, settings: Settings) -> dict:
    cfg = settings.dataset
    ex_path = fetch_verified(cfg, cfg.examples)
    pr_path = fetch_verified(cfg, cfg.products)

    examples = load_examples(ex_path, cfg.locale)
    subset = choose_subset(examples, us_product_ids(pr_path, cfg.locale), settings.subset)
    log.info(
        "subset: %d products (%d labelled for %d eval + %d LTR queries)",
        len(subset.product_ids),
        subset.n_required,
        len(subset.eval_query_ids),
        len(subset.train_query_ids) + len(subset.valid_query_ids),
    )

    with conn.transaction():
        ensure_schema(conn)
        # Indexes on products are rebuilt by the index job (jobs/build_index.py).
        conn.execute("DROP INDEX IF EXISTS products_bm25")
        conn.execute(
            "TRUNCATE products, queries, judgements, eval_queries, ltr_queries, lexicon, brands"
        )
        with conn.cursor() as cur:
            with cur.copy(
                "COPY products (product_id, title, brand, color, bullet_point, description) "
                "FROM STDIN"
            ) as cp:
                n_products = 0
                for row in iter_products(pr_path, cfg.locale, set(subset.product_ids)):
                    cp.write_row(row)
                    n_products += 1

            q = examples.group_by(["query_id", "query", "split"]).aggregate([])
            with cur.copy("COPY queries (query_id, query, split) FROM STDIN") as cp:
                for r in q.sort_by("query_id").to_pylist():
                    cp.write_row((r["query_id"], r["query"], r["split"]))

            with cur.copy("COPY judgements (query_id, product_id, esci_label) FROM STDIN") as cp:
                for r in examples.select(["query_id", "product_id", "esci_label"]).to_pylist():
                    cp.write_row((r["query_id"], r["product_id"], r["esci_label"]))

            golden = set(subset.golden_query_ids)
            with cur.copy("COPY eval_queries (query_id, golden) FROM STDIN") as cp:
                for qid in subset.eval_query_ids:
                    cp.write_row((qid, qid in golden))

            with cur.copy("COPY ltr_queries (query_id, fold) FROM STDIN") as cp:
                for qid in subset.train_query_ids:
                    cp.write_row((qid, "train"))
                for qid in subset.valid_query_ids:
                    cp.write_row((qid, "valid"))

        if n_products != len(subset.product_ids):
            raise RuntimeError(f"expected {len(subset.product_ids)} products, got {n_products}")

        meta = {
            "dataset_commit": cfg.commit,
            "checksums": {
                cfg.examples.name: cfg.examples.sha256,
                cfg.products.name: cfg.products.sha256,
            },
            "subset": settings.subset.model_dump(),
            "n_products": n_products,
            "n_required_products": subset.n_required,
            "n_eval_queries": len(subset.eval_query_ids),
            "n_golden_queries": len(golden),
            "n_train_queries": len(subset.train_query_ids),
            "n_valid_queries": len(subset.valid_query_ids),
        }
        conn.execute(
            "INSERT INTO build_meta (key, value) VALUES ('ingest', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            [Jsonb(meta)],
        )
    return meta
