"""Learning-to-rank features for (query, product) pairs.

Rules (CLAUDE.md phase 2): features come only from the query text and product fields.
Nothing is derived from ESCI labels, label counts or test queries.
All features are pointwise (they do not depend on which other candidates are in the list),
so the same model works on judged candidates (rerank eval) and on BM25 top-k (full eval, serving).
"""

import itertools
import math
import re
from dataclasses import dataclass

import numpy as np
import psycopg
from psycopg import sql

from search.config import SearchConfig
from search.query.parse import ParsedQuery
from search.retrieve import bm25
from search.text import tokenize

FIELD_FEATURES = {
    "title": "bm25_title",
    "brand": "bm25_brand",
    "bullet_point": "bm25_bullet_point",
    "description": "bm25_description",
}

FEATURE_NAMES: tuple[str, ...] = (
    "bm25_all",  # the phase 1 field-boosted BM25 score
    *FIELD_FEATURES.values(),
    "query_len",
    "title_len",
    "bullet_len_log",
    "description_len_log",
    "title_overlap",  # share of query tokens found in the title
    "any_field_overlap",  # share of query tokens found in any field
    "title_bigram_overlap",  # share of adjacent query token pairs found in the title, in order
    "query_has_brand",
    "brand_match",  # parsed query brand equals or is contained in the product brand
    "query_has_colour",
    "colour_match",  # share of query colours found in product colour or title
    "query_has_number",
    "number_match",  # share of numeric query tokens found in title or bullet points
    "size_match",  # a parsed size (e.g. "12 oz") appears in title or bullet points
    "has_brand",
    "has_bullets",
    "has_description",
    "content_quality",  # 0..1 from field presence and title length only (ADR 0004)
    "cosine",  # bi-encoder cosine(query, product) from the active embedding version (ADR 0005)
)

_NUM_RE = re.compile(r"\d")


@dataclass(frozen=True)
class Product:
    product_id: str
    title: str
    brand: str
    color: str
    bullet_point: str
    description: str


def fetch_products(conn: psycopg.Connection, product_ids: list[str]) -> dict[str, Product]:
    rows = conn.execute(
        "SELECT product_id, title, brand, color, bullet_point, description "
        "FROM products WHERE product_id = ANY(%s)",
        [product_ids],
    ).fetchall()
    return {r[0]: Product(*r) for r in rows}


def field_scores(
    conn: psycopg.Connection, text: str, candidates: list[str]
) -> dict[str, dict[str, float]]:
    """Unboosted BM25 score per field for each candidate (one round trip)."""
    out: dict[str, dict[str, float]] = {f: {} for f in FIELD_FEATURES}
    if not text.strip() or not candidates:
        return out
    parts = [
        sql.SQL(
            "SELECT {name}::text AS field, product_id, pdb.score(product_id) AS score "
            "FROM products WHERE {f} ||| %(q)s AND product_id = ANY(%(c)s)"
        ).format(name=sql.Literal(f), f=sql.Identifier(f))
        for f in FIELD_FEATURES
    ]
    query = sql.SQL(" UNION ALL ").join(parts)
    for field, pid, score in conn.execute(query, {"q": text, "c": candidates}).fetchall():
        out[field][pid] = float(score)
    return out


def _share(needles: list[str], haystack: set[str]) -> float:
    return sum(1 for n in needles if n in haystack) / len(needles) if needles else 0.0


def pair_features(p: ParsedQuery, prod: Product) -> dict[str, float]:
    """Text features that need no database access."""
    q = list(dict.fromkeys(p.search_tokens))
    title = tokenize(prod.title)
    title_set = set(title)
    brand_norm = " ".join(tokenize(prod.brand))
    bullets = tokenize(prod.bullet_point)
    desc = tokenize(prod.description)
    all_tokens = (
        title_set | set(bullets) | set(desc) | set(brand_norm.split()) | set(tokenize(prod.color))
    )
    title_bigrams = set(itertools.pairwise(title))
    q_bigrams = list(itertools.pairwise(p.search_tokens))
    numbers = [t for t in q if _NUM_RE.search(t)]
    title_bullets = title_set | set(bullets)
    colour_tokens = set(tokenize(prod.color)) | title_set
    title_text = " ".join(title + bullets)

    has_brand = bool(prod.brand.strip())
    has_bullets = bool(bullets)
    has_desc = bool(desc)
    quality = (
        0.25 * has_brand + 0.25 * has_bullets + 0.25 * has_desc + 0.25 * min(len(title), 20) / 20
    )
    return {
        "query_len": float(len(p.search_tokens)),
        "title_len": float(len(title)),
        "bullet_len_log": math.log1p(len(bullets)),
        "description_len_log": math.log1p(len(desc)),
        "title_overlap": _share(q, title_set),
        "any_field_overlap": _share(q, all_tokens),
        "title_bigram_overlap": _share(q_bigrams, title_bigrams),
        "query_has_brand": float(p.brand is not None),
        "brand_match": float(
            p.brand is not None
            and bool(brand_norm)
            and (p.brand == brand_norm or p.brand in brand_norm or brand_norm in p.brand)
        ),
        "query_has_colour": float(bool(p.colours)),
        "colour_match": _share(p.colours, colour_tokens),
        "query_has_number": float(bool(numbers)),
        "number_match": _share(numbers, title_bullets),
        "size_match": float(any(s in title_text for s in p.sizes)),
        "has_brand": float(has_brand),
        "has_bullets": float(has_bullets),
        "has_description": float(has_desc),
        "content_quality": quality,
    }


def compute_features(
    conn: psycopg.Connection,
    p: ParsedQuery,
    candidates: list[str],
    cfg: SearchConfig,
    cosine: dict[str, float] | None = None,
) -> np.ndarray:
    """Feature matrix, one row per candidate, columns in FEATURE_NAMES order.

    `cosine` maps product_id -> bi-encoder similarity. When it is None the column is NaN, so a
    model that needs it fails loudly instead of scoring with a silent zero.
    """
    if not candidates:
        return np.zeros((0, len(FEATURE_NAMES)))
    combined = {
        h.product_id: h.score
        for h in bm25.search(conn, p.text, len(candidates), cfg, candidates=candidates)
    }
    per_field = field_scores(conn, p.text, candidates)
    products = fetch_products(conn, candidates)
    rows = []
    for pid in candidates:
        prod = products[pid]
        f = {"bm25_all": combined.get(pid, 0.0)}
        for field, name in FIELD_FEATURES.items():
            f[name] = per_field[field].get(pid, 0.0)
        f.update(pair_features(p, prod))
        f["cosine"] = cosine.get(pid, 0.0) if cosine is not None else float("nan")
        rows.append([f[n] for n in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)
