"""Build the static demo page: real responses of the served API, saved, in one HTML file.

For each golden test query the job records two responses from a local API process:
  served   the normal pipeline (BM25 || vector -> RRF -> LTR), with explain on
  unplugged the same query while the vector table is locked (the chaos test's fault), so
            the API falls back to BM25 only and says so
Each result gets its ESCI label for that query; NDCG@10 is computed per run with the
official gains. Headline numbers come from the generated reports. Nothing on the page is
typed by hand.

  docker compose up -d --wait
  uv run python jobs/build_demo.py   # writes demo/index.html (open it in a browser)
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jobs"))

from chaos_test import vector_index_slow  # noqa: E402

from search import bundle as bundles  # noqa: E402
from search.config import get_settings  # noqa: E402
from search.db import connect  # noqa: E402
from search.eval.metrics import ndcg_at_k  # noqa: E402
from search.eval.run import load_eval_set  # noqa: E402

API = "http://127.0.0.1:8002"
TEMPLATE = ROOT / "jobs" / "demo_template.html"
OUT = ROOT / "demo" / "index.html"
K = 10
# A public page for a general audience: leave out queries whose text or shown results contain
# profanity or sexual content (ESCI is real Amazon search traffic). The page states how many.
NOT_FOR_DEMO = re.compile(r"fuck|f\*\*k|masturbat|dildo|porn|vagina|penis|\bsex(ual)?\b", re.I)
KEEP_RESULT = ("product_id", "title", "brand", "score", "bm25_score", "cosine", "matched_terms")
KEEP_RESPONSE = ("ranker", "degraded", "fallbacks", "timings_ms")


def load_report(path: str) -> dict:
    return json.loads((ROOT / "reports" / path).read_text(encoding="utf-8"))


def scoreboard() -> list[dict]:
    """Headline tiles, each read from a generated report."""
    systems = load_report("phase3_hybrid/summary.json")["systems"]
    bm25 = systems["bm25_spelling"]["rerank"]["all"]["ndcg@10"]
    served = systems["hybrid_ltr"]["rerank"]["all"]["ndcg@10"]
    full_b = systems["bm25_spelling"]["full"]["all"]["recall@100"]
    full_s = systems["hybrid_ltr"]["full"]["all"]["recall@100"]
    chaos = load_report("phase5_chaos/summary.json")
    n_chaos = sum(p["requests"] for p in chaos["phases"])
    swap = load_report("phase5_swap/summary.json")
    latency = load_report("phase3_latency/curve.json")
    k0 = next(r for r in latency["curve"] if r["k"] == 0)
    return [
        {
            "value": f"{served:.3f}",
            "label": "NDCG@10, served system",
            "note": f"BM25 baseline {bm25:.3f}, on 2,000 held-out test queries",
        },
        {
            "value": f"{full_s:.0%}",
            "label": "relevant products found in the top 100",
            "note": f"BM25 alone finds {full_b:.0%}; hybrid search adds the rest",
        },
        {
            "value": str(chaos["total_errors"]),
            "label": "errors while breaking things",
            "note": f"{n_chaos:,} requests while Postgres, the vector index and "
            "connections were knocked out",
        },
        {
            "value": f"{k0['p95']:.0f} ms",
            "label": "p95 latency, whole pipeline",
            "note": "one laptop, database included",
        },
        {
            "value": str(swap["totals"]["errors"] + swap["totals"]["non_200"]),
            "label": "errors during a live model swap",
            "note": f"embedding model switched and rolled back under {swap['totals']['requests']} "
            "requests",
        },
    ]


def wait_health() -> None:
    for _ in range(240):
        try:
            if httpx.get(f"{API}/health", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise SystemExit("API did not start")


def record(client: httpx.Client, query: str, judged: dict[str, str], gains: dict) -> dict:
    r = client.get("/search", params={"q": query, "k": K, "explain": "true"})
    r.raise_for_status()
    body = r.json()
    results = []
    for item in body["results"]:
        row = {key: item.get(key) for key in KEEP_RESULT}
        row["label"] = judged.get(item["product_id"])
        results.append(row)
    ranked = [x["product_id"] for x in body["results"]]
    out = {key: body[key] for key in KEEP_RESPONSE}
    out["results"] = results
    out["ndcg"] = round(ndcg_at_k(ranked, judged, gains, K) or 0.0, 4)
    return out


def tags(query: str, parsed: dict) -> list[str]:
    t = []
    # a real spelling fix, not only a plural folded to the singular (halos -> halo)
    if any(src != dst + "s" for src, dst in parsed["corrections"].items()):
        t.append("typo")
    if parsed["brand"]:
        t.append("brand")
    if re.search(r"\d", query):
        t.append("numbers")
    if len(parsed["tokens"]) >= 6:
        t.append("long")
    return t


def featured(rows: list[dict], per: int = 5) -> dict[str, list[str]]:
    def stable(r: dict) -> str:
        return hashlib.md5(r["query"].encode()).hexdigest()

    pick: dict[str, list[str]] = {}
    for tag in ("typo", "brand", "numbers", "long"):
        pool = sorted((r for r in rows if tag in r["tags"]), key=stable)
        pick[tag] = [r["query"] for r in pool[:per]]
    gain = sorted(rows, key=lambda r: (r["unplugged"]["ndcg"] - r["served"]["ndcg"], r["query"]))
    pick["wins"] = [r["query"] for r in gain[:per]]
    pick["losses"] = [
        r["query"] for r in gain[::-1][:3] if r["served"]["ndcg"] < r["unplugged"]["ndcg"]
    ]
    return pick


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="first N golden queries (testing)")
    args = ap.parse_args()
    s = get_settings()
    gains = s.eval.gains
    with connect(s, autocommit=True) as conn:
        evals = sorted(load_eval_set(conn, golden_only=True), key=lambda q: q.query)
        live = bundles.current(conn, s)
        table = conn.execute(
            "SELECT table_name FROM embedding_versions WHERE version = %s",
            [live.embedding_version],
        ).fetchone()[0]
        n_products = conn.execute("SELECT count(*) FROM products").fetchone()[0]
    evals = evals[: args.limit] if args.limit else evals

    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "search.serve.app:app", "--host", "127.0.0.1",
         "--port", "8002", "--log-level", "warning"],
        cwd=ROOT,
    )  # fmt: skip
    rows: list[dict] = []
    try:
        wait_health()
        with httpx.Client(base_url=API, timeout=30) as c:
            for q in evals[:20]:  # warm-up: caches, ONNX sessions, connections
                c.get("/search", params={"q": q.query, "k": K})
            for q in evals:
                served = record(c, q.query, q.judged, gains)
                parsed = c.get("/search", params={"q": q.query, "k": 1}).json()["parsed"]
                rows.append(
                    {
                        "query": q.query,
                        "parsed": parsed,
                        "tags": tags(q.query, parsed),
                        "n_judged": len(q.judged),
                        "served": served,
                    }
                )
            print(f"served: {len(rows)} queries")
            with vector_index_slow(s, table):
                for row, q in zip(rows, evals, strict=True):
                    row["unplugged"] = record(c, q.query, q.judged, gains)
            print("unplugged: done")
    finally:
        api.terminate()
        api.wait(timeout=30)

    def shown_text(r: dict) -> str:
        titles = [x["title"] for run in ("served", "unplugged") for x in r[run]["results"]]
        return " ".join([r["query"], *titles])

    left_out = [r["query"] for r in rows if NOT_FOR_DEMO.search(shown_text(r))]
    rows = [r for r in rows if r["query"] not in left_out]
    print(f"left out (content): {len(left_out)}")
    degraded = sum(r["unplugged"]["degraded"] for r in rows)
    if degraded != len(rows):
        raise SystemExit(f"only {degraded}/{len(rows)} unplugged responses were degraded")
    data = {
        "queries": rows,
        "featured": featured(rows),
        "scoreboard": scoreboard(),
        "n_products": n_products,
        "n_left_out": len(left_out),
        "versions": {
            "model": live.ltr_model,
            "embedding": live.embedding_version,
        },
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/{}", payload)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"-> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
