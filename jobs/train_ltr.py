"""Train the LTR model on train-split queries and make it the active version.

Usage: uv run python jobs/train_ltr.py [--no-activate]
"""

import argparse
import json
import logging

from search.config import get_settings
from search.db import connect_batch
from search.rank.train import train

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-activate", action="store_true")
    args = ap.parse_args()
    settings = get_settings()
    with connect_batch(settings) as conn:
        conn.execute("SET paradedb.planner_warnings = off")
        meta = train(conn, settings)
    if not args.no_activate:
        (settings.rank.model_dir / "ACTIVE").write_text(meta["version"] + "\n", encoding="utf-8")
    summary = {k: v for k, v in meta.items() if k not in ("feature_importance", "params")}
    print(json.dumps(summary, indent=2))
