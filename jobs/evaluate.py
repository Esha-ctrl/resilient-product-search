"""Run offline evaluation (both modes) and write reports/<name>/.

Usage: uv run python jobs/evaluate.py [--name phase1_baseline] [--golden-only]
"""

import argparse
import logging
import time

from search.config import get_settings
from search.db import connect
from search.eval.run import (
    environment,
    evaluate,
    load_eval_set,
    spelling_impact,
    write_report,
)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="phase1_baseline")
    ap.add_argument("--title", default="Phase 1: classical BM25 baseline")
    ap.add_argument("--golden-only", action="store_true")
    args = ap.parse_args()

    settings = get_settings()
    t0 = time.perf_counter()
    with connect(settings, autocommit=True) as conn:
        conn.execute("SET paradedb.planner_warnings = off")
        queries = load_eval_set(conn, golden_only=args.golden_only)
        summary, per_query = evaluate(conn, settings, queries)
        report = {
            "environment": environment(conn),
            "systems": summary,
            "spelling_impact": spelling_impact(per_query, f"ndcg@{settings.eval.ndcg_k}"),
        }
    out = settings.eval.reports_dir / args.name
    write_report(out, args.title, report, per_query, settings)
    print(f"evaluated {len(queries)} queries in {time.perf_counter() - t0:.1f}s -> {out}")
