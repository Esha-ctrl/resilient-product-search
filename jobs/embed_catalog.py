"""Backfill product embeddings for the configured version, build HNSW, and activate it.

Resumable: re-running continues where it stopped. Usage:
    uv run python jobs/embed_catalog.py [--no-activate]
    uv run python jobs/embed_catalog.py --encoder ft-clicks --no-activate --no-export-cache
(--encoder: another exported model in models/onnx/; its version is named after its manifest.)
"""

import argparse
import json
import logging
import time

from search.config import get_settings
from search.db import connect_batch
from search.embed.onnx_models import BiEncoder
from search.index.vectors import (
    activate,
    backfill,
    build_hnsw,
    ensure_version,
    export_cache,
    import_cache,
    settings_for_encoder,
)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-activate", action="store_true")
    ap.add_argument("--encoder", default=None, help="directory under models/onnx/")
    ap.add_argument("--no-export-cache", action="store_true")
    args = ap.parse_args()
    s = get_settings()
    if args.encoder:
        s = settings_for_encoder(s, args.encoder)
    e = s.embed
    encoder = BiEncoder(e.onnx_dir / e.bi_encoder.name, e.doc_max_tokens, e.batch_threads)
    t0 = time.perf_counter()
    with connect_batch(s) as conn:
        conn.autocommit = True
        ensure_version(conn, s)
        cached = import_cache(conn, s)
        n = backfill(conn, s, encoder)
        t_embed = time.perf_counter() - t0
        meta = build_hnsw(conn, s)
        if not args.no_activate:
            activate(conn, meta["version"])
        if n and not args.no_export_cache:
            export_cache(conn, s)
    meta |= {
        "loaded_from_cache": cached,
        "newly_embedded": n,
        "embed_seconds": round(t_embed, 1),
    }
    print(json.dumps(meta, indent=2))
