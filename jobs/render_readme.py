"""Fill the README's results blocks from the generated reports, so no number in them is typed
by hand. Each block sits between `<!-- generated:NAME -->` and `<!-- /generated:NAME -->`.

  uv run python jobs/render_readme.py          # rewrite the blocks
  uv run python jobs/render_readme.py --check  # exit 1 if the README is out of date (CI)

Reads only files under reports/ (no database).
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
REPORTS = ROOT / "reports"


def load(path: str) -> dict:
    return json.loads((REPORTS / path).read_text(encoding="utf-8"))


def f4(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def quality() -> str:
    s = load("phase3_hybrid/summary.json")["systems"]
    rows = [
        ("bm25_spelling", "BM25 (pg_search, field boosts) + spelling correction"),
        ("ltr_phase2", "+ learning to rank (LightGBM LambdaMART)"),
        ("vector", "Vector search only (MiniLM, HNSW)"),
        ("hybrid_rrf", "Hybrid: BM25 + vector, reciprocal rank fusion"),
        ("hybrid_ltr", "**Hybrid + LTR with cosine feature (served)**"),
        ("hybrid_ltr_ce20", "Served + cross-encoder rerank of the top 20"),
    ]
    out = [
        "| System | Rerank NDCG@10 | Full NDCG@10 | Full recall@100 | Full unjudged@10 |",
        "|---|---|---|---|---|",
    ]
    for key, name in rows:
        r, f = s[key]["rerank"]["all"], s[key]["full"]["all"]
        out.append(
            f"| {name} | {f4(r['ndcg@10'])} | {f4(f['ndcg@10'])} | {f4(f.get('recall@100'))} "
            f"| {f['unjudged@10']:.1%} |"
        )
    n = s["hybrid_ltr"]["rerank"]["all"]["n_queries"]
    out += [
        "",
        f"{n} ESCI test queries, 150K-product catalog. Source: "
        "[`reports/phase3_hybrid/report.md`](reports/phase3_hybrid/report.md) (per segment, "
        "with paired-bootstrap confidence intervals).",
    ]
    return "\n".join(out)


def latency() -> str:
    c = load("phase3_latency/curve.json")
    out = [
        "| Cross-encoder depth k | NDCG@10 (golden, full) | p95 latency | API CPU per query |",
        "|---|---|---|---|",
    ]
    for r in c["curve"]:
        out.append(
            f"| {r['k']} | {r['ndcg@10']:.4f} | {r['p95']:.0f} ms "
            f"| {r['api_cpu_ms_per_query']:.0f} ms |"
        )
    a = c["ann_recall"]
    out += [
        "",
        f"HNSW recall@100 vs exact search: {a['mean_recall']:.3f} (p95 {a['hnsw_p95_ms']:.1f} ms "
        f"vs {a['exact_p95_ms']:.1f} ms exact). Source: "
        "[`reports/phase3_latency/report.md`](reports/phase3_latency/report.md).",
    ]
    return "\n".join(out)


def resilience() -> str:
    chaos, swap = load("phase5_chaos/summary.json"), load("phase5_swap/summary.json")
    load_t = load("phase5_load/summary.json")
    faults = [p for p in chaos["phases"] if not p["phase"].startswith(("baseline", "recovery"))]
    recovery = {p["phase"].removeprefix("recovery after "): p.get("recovered_after_s")
                for p in chaos["phases"] if p["phase"].startswith("recovery")}  # fmt: skip
    out = [
        "| Fault injected under load | Requests | Errors | Degraded (answered) | "
        "Healthy again after |",
        "|---|---|---|---|---|",
    ]
    for p in faults:
        rec = recovery.get(p["phase"])
        out.append(
            f"| {p['phase'].replace('_', ' ')} | {p['requests']} | {p['errors']} "
            f"| {p['degraded'] + p['clear_503']} | {'-' if rec is None else f'{rec} s'} |"
        )
    t = swap["totals"]
    peak = max(load_t["steps"], key=lambda r: r["client"]["rps"] if not r["server"]["degraded"]
               else 0)  # fmt: skip
    out += [
        "",
        f"- Embedding model swap and rollback under load: {t['requests']} requests, "
        f"{t['errors'] + t['non_200']} errors, {t['mixed']} responses mixing two model "
        f"versions; the switch reached traffic in {swap['switch']['to_new_s']} s.",
        f"- Load test: highest throughput without fallbacks {peak['client']['rps']} req/s at "
        f"{peak['users']} concurrent users (p95 {peak['client']['p95_ms']:.0f} ms), on one "
        "laptop running client, API and Postgres.",
        "",
        "Sources: [`reports/phase5_chaos/`](reports/phase5_chaos/report.md), "
        "[`reports/phase5_swap/`](reports/phase5_swap/report.md), "
        "[`reports/phase5_load/`](reports/phase5_load/report.md).",
    ]
    return "\n".join(out)


def from_scratch() -> str:
    bm, tt = load("phase6_bm25/summary.json"), load("phase6_two_tower/summary.json")
    tok = load("phase6_tokenizers/summary.json")
    a, q = bm["agreement"], bm["quality"]
    held = tok["eval"]["held_out_titles"]
    out = [
        f"- **BM25 by hand vs pg_search** ({bm['n_queries']} golden queries): same top-1 "
        f"result on {a['same_top1']}, identical top-10 on {a['identical_top10']}; rerank "
        f"NDCG@10 {q['scratch']['rerank_ndcg@10']:.4f} vs {q['pg_search']['rerank_ndcg@10']:.4f}.",
        f"- **BPE trained on product titles vs MiniLM's WordPiece**: tokens per title word "
        f"{held['BPE 8k']['tokens_per_word']} (BPE 8k) and {held['BPE 30k']['tokens_per_word']} "
        f"(BPE 30k) vs {held['WordPiece (MiniLM)']['tokens_per_word']} (WordPiece 30k).",
        "",
        "| Model (rerank NDCG@10, test queries) | NDCG@10 | vs BM25 (95% CI) |",
        "|---|---|---|",
    ]
    for name, r in tt["systems"].items():
        ci = r.get("vs_bm25_ci")
        vs = "-" if ci is None else f"{r['vs_bm25']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
        out.append(f"| {name} | {r['ndcg@10']:.4f} | {vs} |")
    out += [
        "",
        "Sources: [`reports/phase6_bm25/`](reports/phase6_bm25/report.md), "
        "[`reports/phase6_tokenizers/`](reports/phase6_tokenizers/report.md), "
        "[`reports/phase6_two_tower/`](reports/phase6_two_tower/report.md).",
    ]
    return "\n".join(out)


BLOCKS = {
    "quality": quality,
    "latency": latency,
    "resilience": resilience,
    "from-scratch": from_scratch,
}


def render(text: str) -> str:
    for name, build in BLOCKS.items():
        pattern = re.compile(
            rf"(<!-- generated:{name} -->\n)(?:.*?\n)?(<!-- /generated:{name} -->)", re.DOTALL
        )
        if not pattern.search(text):
            raise SystemExit(f"README has no block '{name}'")
        body = build()
        text = pattern.sub(lambda m, body=body: m.group(1) + body + "\n" + m.group(2), text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    current = README.read_text(encoding="utf-8")
    new = render(current)
    if args.check:
        if new != current:
            print("README results are out of date: run `uv run python jobs/render_readme.py`")
            sys.exit(1)
        print("README results match the reports")
    else:
        README.write_text(new, encoding="utf-8")
        print(f"-> {README}")
