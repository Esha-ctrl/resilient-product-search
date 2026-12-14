"""Ingest the ESCI subset into Postgres. Idempotent: safe to re-run.

Usage: uv run python jobs/ingest.py
"""

import json
import logging
import time

from search.config import get_settings
from search.db import connect_batch
from search.ingest.esci import ingest

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.perf_counter()
    settings = get_settings()
    with connect_batch(settings) as conn:
        meta = ingest(conn, settings)
    print(json.dumps(meta, indent=2))
    print(f"ingest finished in {time.perf_counter() - t0:.1f}s")
