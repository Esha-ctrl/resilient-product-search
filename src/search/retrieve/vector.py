"""Vector retrieval with pgvector (cosine distance on halfvec).

- ANN (serving): HNSW with a fixed `hnsw.ef_search` from config (deterministic per index build).
- Exact (evaluation): the index is disabled for the query, so results do not depend on the
  HNSW graph (docs/principles.md §1.6: exact search for evaluation).
Ties are broken by product_id.
"""

import numpy as np
import psycopg
from psycopg import sql

from search.index.vectors import vec_literal
from search.retrieve.bm25 import Hit


def search(
    conn: psycopg.Connection,
    table: str,
    qvec: np.ndarray,
    k: int,
    *,
    ef_search: int,
    exact: bool = False,
) -> list[Hit]:
    q = vec_literal(qvec)
    dims = len(qvec)
    inner = sql.SQL(
        "SELECT product_id, embedding <=> %(q)s::halfvec({d}) AS dist FROM {t} "
        "ORDER BY embedding <=> %(q)s::halfvec({d}) LIMIT %(k)s"
    ).format(t=sql.Identifier(table), d=sql.Literal(dims))
    query = sql.SQL("SELECT product_id, dist FROM ({inner}) s ORDER BY dist, product_id").format(
        inner=inner
    )
    with conn.transaction():
        if exact:
            conn.execute("SET LOCAL enable_indexscan = off")
        else:
            conn.execute(sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(ef_search)))
        rows = conn.execute(query, {"q": q, "k": k}).fetchall()
    return [Hit(pid, round(1.0 - float(d), 6)) for pid, d in rows]


def cosine_for(
    conn: psycopg.Connection, table: str, qvec: np.ndarray, candidates: list[str]
) -> dict[str, float]:
    """Cosine similarity between the query and each candidate (exact, no index)."""
    if not candidates:
        return {}
    query = sql.SQL(
        "SELECT product_id, 1 - (embedding <=> %(q)s::halfvec({d})) FROM {t} "
        "WHERE product_id = ANY(%(c)s)"
    ).format(t=sql.Identifier(table), d=sql.Literal(len(qvec)))
    rows = conn.execute(query, {"q": vec_literal(qvec), "c": candidates}).fetchall()
    return {pid: round(float(c), 6) for pid, c in rows}
