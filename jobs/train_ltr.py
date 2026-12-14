"""Train the LTR model on train-split queries and make it the active version.

Usage: uv run python jobs/train_ltr.py [--no-activate]
"""

import argparse
import json
import logging

from search.config import get_settings
from search.db import connect_batch
from search.embed.onnx_models import BiEncoder
from search.index.vectors import active_version
from search.rank.train import train

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-activate", action="store_true")
    ap.add_argument("--no-cosine", action="store_true", help="phase 2 features only")
    args = ap.parse_args()
    settings = get_settings()
    e = settings.embed
    with connect_batch(settings) as conn:
        conn.execute("SET paradedb.planner_warnings = off")
        emb = None if args.no_cosine else active_version(conn)
        encoder = (
            BiEncoder(e.onnx_dir / e.bi_encoder.name, e.query_max_tokens, e.onnx_threads)
            if emb
            else None
        )
        meta = train(conn, settings, encoder, emb)
    if not args.no_activate:
        (settings.rank.model_dir / "ACTIVE").write_text(meta["version"] + "\n", encoding="utf-8")
    summary = {k: v for k, v in meta.items() if k not in ("feature_importance", "params")}
    print(json.dumps(summary, indent=2))
