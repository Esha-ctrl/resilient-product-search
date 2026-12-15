"""Training examples for the bi-encoder (phase 4). No torch here, so it is unit-testable in CI.

Two sources, same queries (LTR train fold, train split only):
- labels: positive = a product labelled E for the query.
- clicks: positive = a product clicked at least once (SIMULATED clicks, data/feedback/),
  weighted by its IPW-corrected click rate if `ipw`, else 1.
Hard negative (both): a BM25 top-50 product for the query that is not a positive. For labels,
products labelled E, S or C are never negatives; for clicks, clicked products are never
negatives (the click source must not see labels).
"""

import random
from collections import defaultdict
from dataclasses import dataclass

import psycopg
import pyarrow.parquet as pq

from search.config import Settings
from search.embed.onnx_models import doc_text
from search.feedback.click_model import Event, estimate
from search.query.parse import QueryParser
from search.rank.train import load_fold
from search.retrieve import bm25

HARD_NEG_DEPTH = 50


@dataclass(frozen=True)
class Example:
    query: str
    positive: str
    negative: str
    weight: float = 1.0


def label_positives(fold: dict) -> dict[int, tuple[list[str], set[str]]]:
    """query_id -> (positives, products that must not be negatives)."""
    out = {}
    for qid, (_, judged) in fold.items():
        pos = sorted(p for p, lab in judged.items() if lab == "E")
        if pos:
            out[qid] = (pos, {p for p, lab in judged.items() if lab in "ESC"})
    return out


def click_positives(
    settings: Settings, qids: set[int], ipw: bool
) -> dict[int, tuple[list[tuple[str, float]], set[str]]]:
    t = pq.read_table(settings.feedback.data_dir / "events.parquet").to_pylist()
    events = [Event(**r) for r in t if r["query_id"] in qids]
    est = estimate(events, settings.feedback.eta, ipw=ipw)
    clicked: dict[int, set[str]] = defaultdict(set)
    for e in events:
        if e.clicked:
            clicked[e.query_id].add(e.product_id)
    return {q: (sorted((p, est[(q, p)]) for p in ps), set(ps)) for q, ps in clicked.items() if ps}


def build_examples(
    conn: psycopg.Connection,
    settings: Settings,
    source: str,
    max_pairs: int,
    seed: int,
    fold_name: str = "train",
    ipw: bool = True,
) -> list[Example]:
    fold = load_fold(conn, fold_name)
    if source == "labels":
        pos = {q: ([(p, 1.0) for p in ps], ex) for q, (ps, ex) in label_positives(fold).items()}
    elif source == "clicks":
        pos = click_positives(settings, set(fold), ipw)
    else:
        raise ValueError(source)
    pairs = sorted((q, p, w) for q, (ps, _) in pos.items() for p, w in ps)
    rng = random.Random(seed)
    if len(pairs) > max_pairs:
        pairs = sorted(rng.sample(pairs, max_pairs))
    parser = QueryParser.from_db(conn, min_token_len=settings.search.spelling_min_token_len)
    negatives: dict[int, list[str]] = {}
    for q in sorted({q for q, _, _ in pairs}):
        hits = bm25.search(conn, parser.parse(fold[q][0]).text, HARD_NEG_DEPTH, settings.search)
        negatives[q] = [h.product_id for h in hits if h.product_id not in pos[q][1]]
    pairs = [(q, p, w) for q, p, w in pairs if negatives[q]]
    neg_for = {(q, p): rng.choice(negatives[q]) for q, p, _ in pairs}
    ids = sorted({p for q, p, _ in pairs} | set(neg_for.values()))
    text = {
        r[0]: doc_text(*r[1:])
        for r in conn.execute(
            "SELECT product_id, title, brand, color, bullet_point FROM products "
            "WHERE product_id = ANY(%s)",
            [ids],
        ).fetchall()
    }
    return [Example(fold[q][0], text[p], text[neg_for[(q, p)]], w) for q, p, w in pairs]
