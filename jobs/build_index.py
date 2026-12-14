"""Build the BM25 index, spelling lexicon and brand gazetteer.

Usage: uv run python jobs/build_index.py
"""

import json
import logging
import time

from search.config import get_settings
from search.db import connect_batch
from search.index.build import build_index

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.perf_counter()
    settings = get_settings()
    with connect_batch(settings) as conn:
        meta = build_index(conn, settings)
    print(json.dumps(meta, indent=2))
    print(f"index build finished in {time.perf_counter() - t0:.1f}s")
