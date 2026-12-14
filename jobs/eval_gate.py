"""CI eval gate: fail if golden-set NDCG@10 of the served system drops more than
gate_max_drop vs the accepted run.

Usage:
  uv run python jobs/eval_gate.py           # compare against reports/accepted/golden.json
  uv run python jobs/eval_gate.py --accept  # write the current numbers as the accepted run
"""

import argparse
import json
import sys

from search.config import get_settings
from search.db import connect
from search.eval.run import EvalContext, evaluate, load_eval_set
from search.pipeline import load_components


def served_system(comps, ce_depth: int) -> str:
    if comps.ltr is None:
        return "hybrid_rrf" if comps.emb else "bm25_spelling"
    if comps.ltr.needs_cosine and comps.emb:
        return f"hybrid_ltr_ce{ce_depth}" if ce_depth > 0 else "hybrid_ltr"
    return "ltr_phase2"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    key = f"ndcg@{s.eval.ndcg_k}"
    with connect(s, autocommit=True) as conn:
        conn.execute("SET paradedb.planner_warnings = off")
        comps, problems = load_components(conn, s, with_cross_encoder=s.embed.ce_depth > 0)
        system = served_system(comps, s.embed.ce_depth)
        ctx = EvalContext(conn, s, comps, comps.ltr if system == "ltr_phase2" else None)
        summary, _ = evaluate(ctx, load_eval_set(conn, golden_only=True), only=(system,))
    current = {mode: summary[system][mode]["all"][key] for mode in ("rerank", "full")}
    path = s.eval.reports_dir / "accepted" / "golden.json"
    print(f"served system: {system} (missing components: {problems or 'none'})")

    if args.accept:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "system": system,
            "model_version": comps.ltr.version if comps.ltr else None,
            "embedding_version": comps.emb["version"] if comps.emb else None,
            "metric": key,
            "golden_queries": s.subset.n_golden_queries,
            **current,
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"accepted {payload} -> {path}")
        sys.exit(0)

    accepted = json.loads(path.read_text(encoding="utf-8"))
    print(f"accepted run: {accepted['system']}")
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
