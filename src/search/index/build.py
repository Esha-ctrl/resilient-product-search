"""Build the BM25 index and the query-parsing resources (lexicon, brand gazetteer).

Every build gets a build ID, stored in `build_meta`, so results can be tied to an index build.
"""

import uuid
from collections import Counter
from datetime import UTC, datetime

import psycopg
from psycopg.types.json import Jsonb

from search.config import Settings
from search.text import tokenize

BM25_INDEX_SQL = """
CREATE INDEX products_bm25 ON products
USING paradedb (product_id, title, brand, color, bullet_point, description)
"""


def build_lexicon(rows: list[tuple[str, str]], min_freq: int) -> dict[str, int]:
    """Term frequencies over titles and brands, for spelling correction."""
    counts: Counter[str] = Counter()
    for title, brand in rows:
        counts.update(tokenize(title))
        counts.update(tokenize(brand))
    return {t: n for t, n in counts.items() if n >= min_freq and not t.isdigit()}


def build_brands(brands: list[str], min_products: int) -> dict[str, int]:
    """Normalised brand name -> number of products, for brands with enough products."""
    counts = Counter(" ".join(tokenize(b)) for b in brands)
    counts.pop("", None)
    return {b: n for b, n in counts.items() if n >= min_products and len(b) >= 2}


def build_index(conn: psycopg.Connection, settings: Settings) -> dict:
    cfg = settings.search
    with conn.transaction():
        rows = conn.execute("SELECT title, brand FROM products").fetchall()
        lexicon = build_lexicon(rows, cfg.spelling_min_term_freq)
        brands = build_brands([b for _, b in rows], cfg.brand_min_products)

        conn.execute("TRUNCATE lexicon, brands")
        with conn.cursor() as cur:
            with cur.copy("COPY lexicon (term, freq) FROM STDIN") as cp:
                for term in sorted(lexicon):
                    cp.write_row((term, lexicon[term]))
            with cur.copy("COPY brands (brand_norm, n_products) FROM STDIN") as cp:
                for b in sorted(brands):
                    cp.write_row((b, brands[b]))

        conn.execute("DROP INDEX IF EXISTS products_bm25")
        conn.execute(BM25_INDEX_SQL)

        meta = {
            "build_id": uuid.uuid4().hex,
            "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "n_products": len(rows),
            "n_lexicon_terms": len(lexicon),
            "n_brands": len(brands),
        }
        conn.execute(
            "INSERT INTO build_meta (key, value) VALUES ('index', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            [Jsonb(meta)],
        )
    conn.execute("ANALYZE products")
    return meta
