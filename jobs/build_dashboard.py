"""Build the stakeholder dashboard: one static page, in plain language, from the reports.

Every number is read from a generated report; confidence ranges come from the same seeded
paired bootstrap the evaluation uses (src/search/eval/metrics.py). No database needed.

  uv run python jobs/build_dashboard.py          # writes dashboard/index.html
  uv run python jobs/build_dashboard.py --check  # exit 1 if the page is out of date (tests)
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from search.eval.metrics import bootstrap_ci  # noqa: E402

REPORTS = ROOT / "reports"
TEMPLATE = ROOT / "jobs" / "dashboard_template.html"
OUT = ROOT / "dashboard" / "index.html"
BASE = "bm25_spelling"

STEPS = [  # (system, plain name, adopted?)
    ("ltr_phase2", "Keyword search + learning to rank", True),
    ("vector", "Vector (meaning-based) search, a part used inside the live system", True),
    ("hybrid_rrf", "Keyword + vector search combined", True),
    ("hybrid_ltr", "Combined + learning to rank (live system)", True),
    ("hybrid_ltr_ce20", "Live system + slower AI reranker", False),
]
SEGMENTS = [  # (report segment key, plain name)
    ("brand: with brand", "Names a brand (e.g. “dji mavic air case”)"),
    ("brand: without brand", "No brand"),
    ("numeric: with number", "Contains numbers or sizes (e.g. “20 inch range hood”)"),
    ("numeric: without number", "No numbers"),
    ("length: short (1-3 tokens)", "Short, 1 to 3 words"),
    ("length: long (4+ tokens)", "Long, 4+ words"),
]
FAULTS = {
    "postgres_down": ("The database is stopped", "answered from the last good result"),
    "vector_index_slow": ("The vector index is blocked", "fell back to keyword search"),
    "connections_killed": ("Database connections are cut every second", "retried and answered"),
    "monitoring_down": ("Monitoring is stopped", "no effect on search"),
}


def load(path: str) -> dict:
    return json.loads((REPORTS / path).read_text(encoding="utf-8"))


def per_query_ndcg(mode: str) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = defaultdict(dict)
    with (REPORTS / "phase3_hybrid" / "per_query.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] == mode and r["metrics"]["ndcg@10"] is not None:
                out[r["system"]][r["query_id"]] = r["metrics"]["ndcg@10"]
    return out


def gain(per: dict[str, dict[int, float]], system: str, base: str = BASE) -> dict:
    ids = sorted(set(per[system]) & set(per[base]))
    deltas = [per[system][i] - per[base][i] for i in ids]
    lo, hi = bootstrap_ci(deltas)
    return {"delta": round(sum(deltas) / len(deltas), 4), "ci": [lo, hi], "n": len(ids)}


def build() -> dict:
    hy = load("phase3_hybrid/summary.json")
    sysm = hy["systems"]
    per = per_query_ndcg("rerank")

    # guard: the bootstrap here must reproduce the report's published comparison
    published = next(c for c in hy["comparisons"] if c["title"] == "Vector only vs BM25")
    mine = gain(per, "vector")
    if mine["ci"] != published["result"]["rerank"]["ci95"]:
        raise SystemExit(f"bootstrap mismatch: {mine['ci']} vs {published['result']}")

    base_ndcg = sysm[BASE]["rerank"]["all"]["ndcg@10"]
    served = sysm["hybrid_ltr"]["rerank"]["all"]
    steps = [
        {
            "name": name,
            "adopted": adopted,
            "ndcg": sysm[s]["rerank"]["all"]["ndcg@10"],
            **gain(per, s),
        }
        for s, name, adopted in STEPS
    ]
    segs = []
    for key, name in SEGMENTS:
        a = sysm["hybrid_ltr"]["rerank"]["segments"][key]
        b = sysm[BASE]["rerank"]["segments"][key]
        segs.append(
            {
                "name": name,
                "n": a["n_queries"],
                "served": a["ndcg@10"],
                "keyword": b["ndcg@10"],
                "delta": round(a["ndcg@10"] - b["ndcg@10"], 4),
            }
        )

    chaos, swap = load("phase5_chaos/summary.json"), load("phase5_swap/summary.json")
    rec = {
        p["phase"].removeprefix("recovery after "): p.get("recovered_after_s")
        for p in chaos["phases"]
        if p["phase"].startswith("recovery")
    }
    faults = []
    for p in chaos["phases"]:
        if p["phase"] in FAULTS:
            what, how = FAULTS[p["phase"]]
            faults.append(
                {
                    "what": what,
                    "how": how,
                    "requests": p["requests"],
                    "errors": p["errors"],
                    "answered": p["ok"] + p["degraded"],
                    "recovered_s": rec.get(p["phase"]),
                }
            )
    n_fault_requests = sum(p["requests"] for p in chaos["phases"])

    curve = load("phase3_latency/curve.json")
    k0 = next(r for r in curve["curve"] if r["k"] == 0)
    k20 = next(r for r in curve["curve"] if r["k"] == 20)
    cost = load("cost_model/summary.json")
    ce = next(c for c in hy["comparisons"] if c["title"] == "Cross-encoder top 20 vs hybrid LTR")
    gate = next(
        c for c in load("phase4_gate/summary.json")["comparisons"]
        if c["comparison"] == "retrained minus baseline"
    )  # fmt: skip
    judge_u, judge_v = load("llm_judge/unjudged.json"), load("llm_judge/validation.json")
    full = sysm["hybrid_ltr"]["full"]["all"]

    return {
        "n_queries": served["n_queries"],
        "n_products": cost["n_products"],
        "quality": {
            "served": served["ndcg@10"],
            "keyword": base_ndcg,
            "relative": round((served["ndcg@10"] - base_ndcg) / base_ndcg, 4),
        },
        "found": {
            "served": full["recall@100"],
            "keyword": sysm[BASE]["full"]["all"]["recall@100"],
            "unjudged": full["unjudged@10"],
        },
        "steps": steps,
        "segments": segs,
        "reliability": {
            "faults": faults,
            "requests": n_fault_requests,
            "errors": chaos["total_errors"],
            "swap_requests": swap["totals"]["requests"],
            "swap_errors": swap["totals"]["errors"] + swap["totals"]["non_200"],
            "swap_mixed": swap["totals"]["mixed"],
        },
        "speed": {"p50": k0["p50"], "p95": k0["p95"], "p95_with_reranker": k20["p95"]},
        "cost": {
            "cpu_s_per_1000": round(k0["api_cpu_ms_per_query"]),
            "cpu_s_per_1000_with_reranker": round(k20["api_cpu_ms_per_query"]),
            "storage_gb_per_million": round(cost["storage_bytes_per_million"] / 1e9, 2),
            "reembed_hours_per_million": cost["reembed_million_hours"],
        },
        "decisions": {
            "reranker": {
                "rerank_delta": ce["result"]["rerank"]["mean_delta"],
                "rerank_ci": ce["result"]["rerank"]["ci95"],
                "full_delta": ce["result"]["full"]["mean_delta"],
            },
            "clicks": {"delta": round(gate["delta"], 4), "ci": gate["ci95"]},
            "judge": {
                "relevant_share": judge_u["relevant_ES_share"],
                "n": judge_u["n_sampled"],
                "kappa": judge_v["binary_relevant_ES_kappa"],
            },
        },
    }


def render(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/{}", payload)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    html = render(build())
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != html:
            print("dashboard out of date: run `uv run python jobs/build_dashboard.py`")
            sys.exit(1)
        print("dashboard matches the reports")
    else:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(html, encoding="utf-8")
        print(f"-> {OUT}")
