"""CI eval gate: fail if golden-set NDCG@10 drops more than gate_max_drop vs the accepted run.

Usage:
  uv run python jobs/eval_gate.py           # compare against reports/accepted/golden.json
  uv run python jobs/eval_gate.py --accept  # write the current numbers as the accepted run
"""

import argparse
import json
import sys

from search.config import get_settings
from search.db import connect
from search.eval.run import evaluate, load_eval_set

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    system = "bm25_spelling" if s.search.spelling_enabled else "bm25"
    key = f"ndcg@{s.eval.ndcg_k}"
    with connect(s, autocommit=True) as conn:
        conn.execute("SET paradedb.planner_warnings = off")
        summary, _ = evaluate(conn, s, load_eval_set(conn, golden_only=True))
    current = {mode: summary[system][mode]["all"][key] for mode in ("rerank", "full")}
    path = s.eval.reports_dir / "accepted" / "golden.json"

    if args.accept:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "system": system,
            "metric": key,
            "golden_queries": s.subset.n_golden_queries,
            **current,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"accepted {payload} -> {path}")
        sys.exit(0)

    accepted = json.loads(path.read_text(encoding="utf-8"))
    failed = False
    for mode, value in current.items():
        drop = accepted[mode] - value
        ok = drop <= s.eval.gate_max_drop
        failed |= not ok
        print(
            f"{'PASS' if ok else 'FAIL'} {mode}: {key} {value:.4f} "
            f"(accepted {accepted[mode]:.4f}, drop {drop:+.4f}, max {s.eval.gate_max_drop})"
        )
    sys.exit(1 if failed else 0)
