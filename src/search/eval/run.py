"""Run offline evaluation in both modes (CLAUDE.md section 5) and write reports.

- rerank: rank only the judged candidates of each query (official KDD Cup Task 1 setup).
- full:   search the whole catalog subset; also report the unjudged rate.

Reports are generated files: never edit them by hand.
"""

import json
import os
import platform
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from search.config import ROOT, Settings
from search.eval import metrics as m
from search.query.parse import ParsedQuery, QueryParser
from search.rank.ltr import LtrModel
from search.retrieve import bm25

MODES = ("rerank", "full")


@dataclass(frozen=True)
class EvalQuery:
    query_id: int
    query: str
    golden: bool
    judged: dict[str, str]


@dataclass(frozen=True)
class System:
    name: str
    spelling: bool
    ltr: bool = False


SYSTEMS = (
    System("bm25", spelling=False),
    System("bm25_spelling", spelling=True),
    System("ltr", spelling=True, ltr=True),  # BM25 (+spelling) candidates, LambdaMART order
)


def load_eval_set(conn: psycopg.Connection, golden_only: bool = False) -> list[EvalQuery]:
    rows = conn.execute(
        """
        SELECT e.query_id, q.query, e.golden, j.product_id, j.esci_label
        FROM eval_queries e
        JOIN queries q USING (query_id)
        JOIN judgements j USING (query_id)
        WHERE e.golden OR NOT %s
        ORDER BY e.query_id, j.product_id
        """,
        [golden_only],
    ).fetchall()
    grouped: dict[int, tuple[str, bool, dict[str, str]]] = {}
    for qid, query, golden, pid, label in rows:
        grouped.setdefault(qid, (query, golden, {}))[2][pid] = label
    return [EvalQuery(q, t, g, j) for q, (t, g, j) in grouped.items()]


def segments(p: ParsedQuery) -> dict[str, str]:
    return {
        "length": "short (1-3 tokens)" if len(p.tokens) <= 3 else "long (4+ tokens)",
        "brand": "with brand" if p.brand else "without brand",
        "numeric": "with number" if p.has_number else "without number",
    }


def _query_metrics(mode: str, ranked: list[str], q: EvalQuery, s: Settings) -> dict:
    e = s.eval
    out = {
        f"ndcg@{e.ndcg_k}": m.ndcg_at_k(ranked, q.judged, e.gains, e.ndcg_k),
        f"mrr@{e.ndcg_k}": m.mrr_at_k(ranked, q.judged, e.ndcg_k),
    }
    if mode == "full":
        out[f"recall@{e.recall_k}"] = m.recall_at_k(ranked, q.judged, e.recall_k)
        out[f"unjudged@{e.ndcg_k}"] = m.unjudged_rate_at_k(ranked, q.judged, e.ndcg_k)
    return out


def run_query(
    conn: psycopg.Connection,
    parser: QueryParser,
    mode: str,
    q: EvalQuery,
    s: Settings,
    model: LtrModel | None = None,
) -> tuple[list[str], float]:
    p = parser.parse(q.query)
    t0 = time.perf_counter()
    if mode == "rerank":
        cands = sorted(q.judged)
        if model is not None:
            ranked = [pid for pid, _ in model.rank(conn, p, cands, s.search)]
        else:
            hits = bm25.search(conn, p.text, len(cands), s.search, candidates=cands)
            ranked = [h.product_id for h in hits]
            seen = set(ranked)
            ranked += [c for c in cands if c not in seen]  # unmatched: score 0, by product_id
    elif model is not None:
        hits = bm25.search(conn, p.text, s.rank.rerank_depth, s.search)
        ranked = [pid for pid, _ in model.rank(conn, p, [h.product_id for h in hits], s.search)]
    else:
        ranked = [h.product_id for h in bm25.search(conn, p.text, s.eval.recall_k, s.search)]
    return ranked, (time.perf_counter() - t0) * 1000


def _aggregate(rows: list[dict]) -> dict:
    out: dict = {"n_queries": len(rows)}
    for key in rows[0]["metrics"] if rows else []:
        value, n = m.mean([r["metrics"][key] for r in rows])
        out[key] = None if value is None else round(value, 4)
        out[f"{key} n"] = n
    lat = [r["latency_ms"] for r in rows]
    out["latency_ms"] = {f"p{q}": round(m.percentile(lat, q) or 0, 2) for q in (50, 95, 99)}
    return out


def evaluate(
    conn: psycopg.Connection,
    settings: Settings,
    queries: list[EvalQuery],
    model: LtrModel | None = None,
    systems: tuple[System, ...] = SYSTEMS,
) -> tuple[dict, list[dict]]:
    """Evaluate each system in both modes. LTR systems are skipped when no model is given."""
    base_parser = QueryParser.from_db(conn, min_token_len=settings.search.spelling_min_token_len)
    seg_parser = base_parser  # segments always use the full parser (spelling on)
    per_query: list[dict] = []
    summary: dict = {}
    for system in systems:
        if system.ltr and model is None:
            continue
        parser = QueryParser(
            base_parser.lexicon,
            base_parser.brands,
            spelling=system.spelling,
            min_token_len=settings.search.spelling_min_token_len,
        )
        summary[system.name] = {}
        for mode in MODES:
            rows = []
            for q in queries:
                ranked, ms = run_query(
                    conn, parser, mode, q, settings, model if system.ltr else None
                )
                row = {
                    "system": system.name,
                    "mode": mode,
                    "query_id": q.query_id,
                    "query": q.query,
                    "golden": q.golden,
                    "segments": segments(seg_parser.parse(q.query)),
                    "corrections": parser.parse(q.query).corrections,
                    "metrics": _query_metrics(mode, ranked, q, settings),
                    "latency_ms": round(ms, 3),
                    "top10": ranked[:10],
                }
                rows.append(row)
            per_query.extend(rows)
            by_seg: dict[str, list[dict]] = defaultdict(list)
            for r in rows:
                for dim, val in r["segments"].items():
                    by_seg[f"{dim}: {val}"].append(r)
            summary[system.name][mode] = {
                "all": _aggregate(rows),
                "golden": _aggregate([r for r in rows if r["golden"]]),
                "segments": {k: _aggregate(v) for k, v in sorted(by_seg.items())},
            }
    return summary, per_query


def paired_impact(
    per_query: list[dict], base: str, new: str, metric: str, only_corrected: bool = False
) -> dict:
    """Per mode: on how many queries `new` beats, loses to, or ties `base` on `metric`."""
    ref = {(r["mode"], r["query_id"]): r for r in per_query if r["system"] == base}
    out = {}
    for mode in MODES:
        rows = [
            r
            for r in per_query
            if r["system"] == new
            and r["mode"] == mode
            and (r["corrections"] or not only_corrected)
            and (mode, r["query_id"]) in ref
        ]
        delta = [
            (r["metrics"][metric] or 0.0) - (ref[(mode, r["query_id"])]["metrics"][metric] or 0.0)
            for r in rows
        ]
        lo, hi = m.bootstrap_ci(delta)
        out[mode] = {
            "queries": len(rows),
            "better": sum(d > 0 for d in delta),
            "worse": sum(d < 0 for d in delta),
            "unchanged": sum(d == 0 for d in delta),
            "mean_delta": round(sum(delta) / len(delta), 4) if delta else None,
            "ci95": [lo, hi],
        }
    return out


def environment(conn: psycopg.Connection) -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!reports"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", None
    meta = dict(conn.execute("SELECT key, value FROM build_meta").fetchall())
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "note": "latency measured client-side, Postgres in local Docker; not production",
        },
        "postgres": conn.execute("SELECT version()").fetchone()[0],
        "ingest": meta.get("ingest"),
        "index": meta.get("index"),
    }


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def render_markdown(report: dict, settings: Settings) -> str:
    k, rk = settings.eval.ndcg_k, settings.eval.recall_k
    env = report["environment"]
    lines = [
        f"# {report['title']}",
        "",
        "_Generated by `jobs/evaluate.py`. Do not edit by hand._",
        "",
        f"- Generated: {env['generated_at']} | git `{env['git_commit'][:10]}`"
        + (" (uncommitted changes)" if env["git_dirty"] else ""),
        f"- Dataset: ESCI `{env['ingest']['dataset_commit'][:10]}`, US, small version; "
        f"{env['ingest']['n_products']:,} products; "
        f"{env['ingest']['n_eval_queries']:,} eval test queries "
        f"({env['ingest']['n_golden_queries']} golden)",
        f"- Index build: `{env['index']['build_id']}`"
        + (f" | LTR model: `{env['ltr_model']}`" if env.get("ltr_model") else ""),
        f"- Gains: {settings.eval.gains}",
        f"- Hardware: {env['hardware']['platform']}, {env['hardware']['cpu_count']} CPUs. "
        f"{env['hardware']['note']}.",
        "",
        "**rerank** = rank only the judged candidates (official KDD Cup Task 1 setup). "
        "**full** = search the whole subset; unjudged results count as irrelevant, so the "
        "unjudged rate is shown next to NDCG.",
        "",
        "## Overall",
        "",
        f"| System | Mode | Queries | NDCG@{k} | MRR@{k} | Recall@{rk} | Unjudged@{k} "
        "| p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sys_name, modes in report["systems"].items():
        for mode, res in modes.items():
            for scope in ("all", "golden"):
                a = res[scope]
                lines.append(
                    f"| {sys_name} | {mode}{' (golden)' if scope == 'golden' else ''} "
                    f"| {a['n_queries']} | {_fmt(a.get(f'ndcg@{k}'))} | {_fmt(a.get(f'mrr@{k}'))} "
                    f"| {_fmt(a.get(f'recall@{rk}'))} | {_fmt(a.get(f'unjudged@{k}'))} "
                    f"| {a['latency_ms']['p50']} | {a['latency_ms']['p95']} |"
                )
    for comp in report.get("comparisons", []):
        lines += [
            "",
            f"## {comp['title']} (NDCG@{k} per query)",
            "",
            "| Mode | Queries | Better | Worse | Unchanged | Mean delta | 95% CI (bootstrap) |",
            "|---|---|---|---|---|---|---|",
        ]
        for mode, v in comp["result"].items():
            lo, hi = v["ci95"]
            lines.append(
                f"| {mode} | {v['queries']} | {v['better']} | {v['worse']} | {v['unchanged']} "
                f"| {_fmt(v['mean_delta'])} | [{_fmt(lo)}, {_fmt(hi)}] |"
            )
    lines += ["", "## By query segment (all eval queries)", ""]
    for mode in MODES:
        lines += [
            f"### Mode: {mode}",
            "",
            "| Segment | Queries | "
            + " | ".join(f"{s} NDCG@{k}" for s in report["systems"])
            + (f" | {next(iter(report['systems']))} Unjudged@{k}" if mode == "full" else "")
            + " |",
            "|---|---|" + "---|" * len(report["systems"]) + ("---|" if mode == "full" else ""),
        ]
        first = next(iter(report["systems"].values()))[mode]["segments"]
        for seg in first:
            cells = [
                _fmt(report["systems"][s][mode]["segments"][seg].get(f"ndcg@{k}"))
                for s in report["systems"]
            ]
            extra = f" | {_fmt(first[seg].get(f'unjudged@{k}'))}" if mode == "full" else ""
            lines.append(f"| {seg} | {first[seg]['n_queries']} | {' | '.join(cells)}{extra} |")
        lines.append("")
    return "\n".join(lines)


def write_report(out_dir: Path, title: str, report: dict, per_query: list[dict], s: Settings):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "per_query.jsonl").open("w", encoding="utf-8") as f:
        for r in per_query:
            f.write(json.dumps(r) + "\n")
    report = {**report, "title": title}
    (out_dir / "report.md").write_text(render_markdown(report, s) + "\n", encoding="utf-8")
