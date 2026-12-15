"""Postgres connection helpers. Postgres is the single source of truth (docs/principles.md §2)."""

import psycopg

from search.config import Settings, get_settings

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS pg_search;

CREATE TABLE IF NOT EXISTS products (
    product_id   text PRIMARY KEY,
    title        text NOT NULL DEFAULT '',
    brand        text NOT NULL DEFAULT '',
    color        text NOT NULL DEFAULT '',
    bullet_point text NOT NULL DEFAULT '',
    description  text NOT NULL DEFAULT ''
);

-- All US small-version queries and judgements. Products of non-eval queries
-- may be missing from the catalog subset (ADR 0002).
CREATE TABLE IF NOT EXISTS queries (
    query_id bigint PRIMARY KEY,
    query    text NOT NULL,
    split    text NOT NULL CHECK (split IN ('train', 'test'))
);

CREATE TABLE IF NOT EXISTS judgements (
    query_id   bigint NOT NULL,
    product_id text NOT NULL,
    esci_label char(1) NOT NULL CHECK (esci_label IN ('E', 'S', 'C', 'I')),
    PRIMARY KEY (query_id, product_id)
);

-- Fixed sample of test queries used for evaluation; golden = CI gate set.
CREATE TABLE IF NOT EXISTS eval_queries (
    query_id bigint PRIMARY KEY,
    golden   boolean NOT NULL
);

-- Train-split queries used to train (fold = train) and early-stop (fold = valid) the LTR model.
CREATE TABLE IF NOT EXISTS ltr_queries (
    query_id bigint PRIMARY KEY,
    fold     text NOT NULL CHECK (fold IN ('train', 'valid'))
);

-- Vocabulary for dictionary-based spelling correction, built from the catalog.
CREATE TABLE IF NOT EXISTS lexicon (
    term text PRIMARY KEY,
    freq integer NOT NULL
);

-- Brand gazetteer, built from the catalog.
CREATE TABLE IF NOT EXISTS brands (
    brand_norm text PRIMARY KEY,
    n_products integer NOT NULL
);

CREATE TABLE IF NOT EXISTS build_meta (
    key   text PRIMARY KEY,
    value jsonb NOT NULL
);
"""


def connect(settings: Settings | None = None, *, autocommit: bool = False) -> psycopg.Connection:
    s = settings or get_settings()
    return psycopg.connect(
        s.conninfo(),
        autocommit=autocommit,
        connect_timeout=s.resilience.connect_timeout_s,
        options=f"-c statement_timeout={s.search.statement_timeout_ms}",
    )


def connect_batch(settings: Settings | None = None) -> psycopg.Connection:
    """Connection for batch jobs: no statement timeout."""
    s = settings or get_settings()
    return psycopg.connect(s.conninfo(), options="-c statement_timeout=0")


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA_SQL)
