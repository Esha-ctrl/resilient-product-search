"""Versioned product embeddings in pgvector (halfvec + HNSW).

One table per embedding version (`emb_<version>`), registered in `embedding_versions`.
`build_meta['active_embedding_version']` points at the version that serves traffic, so a
new model can be backfilled next to the old one and switched atomically (phase 5).

The backfill is resumable, checkpointed and idempotent: each batch embeds only products that
have no row yet and commits on its own, so a crash loses at most one batch.
"""

import logging
import re
import time
import uuid
from pathlib import Path

import numpy as np
import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from search.config import Settings
from search.embed.onnx_models import BiEncoder, doc_text

log = logging.getLogger(__name__)

REGISTRY_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS embedding_versions (
    version        text PRIMARY KEY,
    model_repo     text NOT NULL,
    model_revision text NOT NULL,
    dims           integer NOT NULL,
    table_name     text NOT NULL UNIQUE,
    status         text NOT NULL CHECK (status IN ('building', 'ready', 'retired')),
    index_build_id text,
    n_rows         integer,
    created_at     timestamptz NOT NULL DEFAULT now()
);
"""


def table_name(version: str) -> str:
    return "emb_" + re.sub(r"[^a-z0-9]+", "_", version.lower())


def vec_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def ensure_version(conn: psycopg.Connection, settings: Settings) -> str:
    e = settings.embed
    version, table = e.embedding_version(), table_name(e.embedding_version())
    with conn.transaction():
        conn.execute(REGISTRY_SQL)
        conn.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {t} ("
                " product_id text PRIMARY KEY REFERENCES products ON DELETE CASCADE,"
                " embedding halfvec({d}) NOT NULL)"
            ).format(t=sql.Identifier(table), d=sql.Literal(e.dims))
        )
        conn.execute(
            "INSERT INTO embedding_versions (version, model_repo, model_revision, dims, "
            "table_name, status) VALUES (%s, %s, %s, %s, %s, 'building') "
            "ON CONFLICT (version) DO NOTHING",
            [version, e.bi_encoder.repo, e.bi_encoder.revision, e.dims, table],
        )
    return table


def backfill(
    conn: psycopg.Connection, settings: Settings, encoder: BiEncoder, db_batch: int = 2048
) -> int:
    """Embed every product that has no embedding yet for the current version."""
    table = table_name(settings.embed.embedding_version())
    missing = sql.SQL(
        "SELECT p.product_id, p.title, p.brand, p.color, p.bullet_point FROM products p "
        "LEFT JOIN {t} e USING (product_id) WHERE e.product_id IS NULL "
        "ORDER BY p.product_id LIMIT %s"
    ).format(t=sql.Identifier(table))
    total, t0 = 0, time.perf_counter()
    while True:
        rows = conn.execute(missing, [db_batch]).fetchall()
        if not rows:
            break
        vecs = encoder.encode(
            [doc_text(t, b, c, bp) for _, t, b, c, bp in rows], settings.embed.batch_size
        )
        with conn.transaction(), conn.cursor() as cur:
            copy = sql.SQL("COPY {t} (product_id, embedding) FROM STDIN").format(
                t=sql.Identifier(table)
            )
            with cur.copy(copy) as cp:
                for (pid, *_), v in zip(rows, vecs, strict=True):
                    cp.write_row((pid, vec_literal(v)))
        total += len(rows)
        log.info("embedded %d products (%.0f/s)", total, total / (time.perf_counter() - t0))
    return total


def build_hnsw(conn: psycopg.Connection, settings: Settings) -> dict:
    e = settings.embed
    version, table = e.embedding_version(), table_name(e.embedding_version())
    build_id = uuid.uuid4().hex
    t0 = time.perf_counter()
    with conn.transaction():
        conn.execute(sql.SQL("DROP INDEX IF EXISTS {i}").format(i=sql.Identifier(f"{table}_hnsw")))
        conn.execute(
            sql.SQL(
                "CREATE INDEX {i} ON {t} USING hnsw (embedding halfvec_cosine_ops) "
                "WITH (m = {m}, ef_construction = {efc})"
            ).format(
                i=sql.Identifier(f"{table}_hnsw"),
                t=sql.Identifier(table),
                m=sql.Literal(e.hnsw_m),
                efc=sql.Literal(e.hnsw_ef_construction),
            )
        )
        n = conn.execute(sql.SQL("SELECT count(*) FROM {t}").format(t=sql.Identifier(table)))
        n_rows = n.fetchone()[0]
        conn.execute(
            "UPDATE embedding_versions SET status = 'ready', index_build_id = %s, n_rows = %s "
            "WHERE version = %s",
            [build_id, n_rows, version],
        )
    return {
        "version": version,
        "table": table,
        "index_build_id": build_id,
        "n_rows": n_rows,
        "hnsw_build_seconds": round(time.perf_counter() - t0, 1),
    }


def activate(conn: psycopg.Connection, version: str) -> None:
    """Atomically point serving at a ready embedding version."""
    with conn.transaction():
        row = conn.execute(
            "SELECT table_name, status FROM embedding_versions WHERE version = %s", [version]
        ).fetchone()
        if row is None or row[1] != "ready":
            raise ValueError(f"embedding version {version} is not ready")
        conn.execute(
            "INSERT INTO build_meta (key, value) VALUES ('active_embedding_version', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            [Jsonb({"version": version, "table": row[0]})],
        )


def active_version(conn: psycopg.Connection) -> dict | None:
    row = conn.execute(
        "SELECT value FROM build_meta WHERE key = 'active_embedding_version'"
    ).fetchone()
    return row[0] if row else None


def export_cache(conn: psycopg.Connection, settings: Settings) -> Path:
    """Write the current version's embeddings to data/embeddings/<version>.npz (float16)."""
    e = settings.embed
    table = table_name(e.embedding_version())
    rows = conn.execute(
        sql.SQL("SELECT product_id, embedding::text FROM {t} ORDER BY product_id").format(
            t=sql.Identifier(table)
        )
    ).fetchall()
    ids = np.array([r[0] for r in rows])
    vecs = np.array([np.array(r[1][1:-1].split(","), dtype=np.float32) for r in rows])
    e.cache_dir.mkdir(parents=True, exist_ok=True)
    path = e.cache_dir / f"{e.embedding_version()}.npz"
    np.savez_compressed(path, product_ids=ids, embeddings=vecs.astype(np.float16))
    return path


def import_cache(conn: psycopg.Connection, settings: Settings) -> int:
    """Load cached embeddings for products that have none yet. Returns rows loaded."""
    e = settings.embed
    path = e.cache_dir / f"{e.embedding_version()}.npz"
    if not path.exists():
        return 0
    data = np.load(path)
    table = table_name(e.embedding_version())
    have = {
        r[0]
        for r in conn.execute(
            sql.SQL("SELECT product_id FROM {t}").format(t=sql.Identifier(table))
        ).fetchall()
    }
    catalog = {r[0] for r in conn.execute("SELECT product_id FROM products").fetchall()}
    n = 0
    with conn.transaction(), conn.cursor() as cur:
        copy = sql.SQL("COPY {t} (product_id, embedding) FROM STDIN").format(
            t=sql.Identifier(table)
        )
        with cur.copy(copy) as cp:
            for pid, v in zip(data["product_ids"], data["embeddings"], strict=True):
                pid = str(pid)
                if pid in catalog and pid not in have:
                    cp.write_row((pid, vec_literal(v.astype(np.float32))))
                    n += 1
    return n
