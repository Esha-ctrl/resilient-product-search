"""BM25 retrieval with pg_search, field-weighted: title > brand > bullet points > description.

Determinism: ties are broken by product_id (docs/principles.md §1.6).
Filters use pdb.const(0) so they restrict results without changing scores.
"""

from dataclasses import dataclass

import psycopg
from psycopg import sql

from search.config import SearchConfig
from search.text import tokenize

FIELDS = ("title", "brand", "bullet_point", "description")


@dataclass(frozen=True)
class Hit:
    product_id: str
    score: float


def _boost(cfg: SearchConfig, f: str) -> float:
    return float(getattr(cfg, f"boost_{f}"))


def build_query(
    cfg: SearchConfig,
    *,
    brand: str | None = None,
    colour: str | None = None,
    candidates: list[str] | None = None,
) -> sql.Composed:
    """SQL for a field-boosted BM25 search. Boost factors come from config, never from users."""
    should = sql.SQL(" OR ").join(
        sql.SQL("{f} ||| %(q)s::pdb.boost({b})").format(
            f=sql.Identifier(f), b=sql.Literal(_boost(cfg, f))
        )
        for f in FIELDS
    )
    where = [sql.SQL("({})").format(should)]
    if brand:
        where.append(sql.SQL("brand &&& %(brand)s::pdb.const(0)"))
    if colour:
        where.append(sql.SQL("color &&& %(colour)s::pdb.const(0)"))
    if candidates is not None:
        where.append(sql.SQL("product_id = ANY(%(candidates)s)"))
    return sql.SQL(
        "SELECT product_id, pdb.score(product_id) AS score FROM products WHERE {w} "
        "ORDER BY score DESC, product_id LIMIT %(k)s"
    ).format(w=sql.SQL(" AND ").join(where))


def search(
    conn: psycopg.Connection,
    text: str,
    k: int,
    cfg: SearchConfig,
    *,
    brand: str | None = None,
    colour: str | None = None,
    candidates: list[str] | None = None,
) -> list[Hit]:
    if not text.strip() or k <= 0:
        return []
    query = build_query(cfg, brand=brand, colour=colour, candidates=candidates)
    params = {"q": text, "k": k, "brand": brand, "colour": colour, "candidates": candidates}
    rows = conn.execute(query, params).fetchall()
    return [Hit(pid, round(float(score), 6)) for pid, score in rows]


def matched_terms(query_tokens: list[str], product: dict[str, str]) -> dict[str, list[str]]:
    """For explain: which query tokens occur in which field (exact token match)."""
    q = list(dict.fromkeys(query_tokens))
    out = {}
    for f in FIELDS:
        field_tokens = set(tokenize(product.get(f, "")))
        hits = [t for t in q if t in field_tokens]
        if hits:
            out[f] = hits
    return out
