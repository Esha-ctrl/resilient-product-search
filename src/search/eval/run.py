"""Run offline evaluation in both modes (docs/principles.md §4) and write reports.

- rerank: rank only the judged candidates of each query (official KDD Cup Task 1 setup).
- full:   search the whole catalog subset; also report the unjudged rate.

Reports are generated files: never edit them by hand.
"""

import json
import logging
import os
import platform
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from search.config import ROOT, Settings
from search.eval import metrics as m
from search.pipeline import Components, ce_rerank
from search.query.parse import ParsedQuery
from search.rank.ltr import LtrModel
from search.retrieve import bm25, fusion, vector

log = logging.getLogger(__name__)

MODES = ("rerank", "full")
CE_DEPTHS = (20, 50, 100)


@dataclass(frozen=True)
class EvalQuery:
    query_id: int
    query: str
    golden: bool
    judged: dict[str, str]


@dataclass
class EvalContext:
    conn: psycopg.Connection
    settings: Settings
    comps: Components  # parser (spelling on), encoders, served LTR model, active embeddings
    ltr_phase2: LtrModel | None = None  # previous LTR model, for comparison only


class QueryRun:
    """One query in one mode. Each stage is computed once, timed, and shared by all systems.

    rerank mode: every stage works on the judged candidates only.
    full mode:   BM25 top 100 and exact vector top 100 over the whole catalog.
    """

    def __init__(self, ctx: EvalContext, q: EvalQuery, mode: str) -> None:
        self.ctx, self.q, self.mode = ctx, q, mode
        self.p: ParsedQuery = ctx.comps.parser.parse(q.query)
        self.cands = sorted(q.judged) if mode == "rerank" else None
        self.timings: dict[str, float] = {}
        self._memo: dict[str, object] = {}

    def _stage(self, name: str, fn):
        if name not in self._memo:
            t = time.perf_counter()
            self._memo[name] = fn()
            self.timings[name] = (time.perf_counter() - t) * 1000
        return self._memo[name]

    def bm25(self) -> list[str]:
        def go():
            s = self.ctx.settings
            if self.cands is not None:
                hits = bm25.search(
                    self.ctx.conn, self.p.text, len(self.cands), s.search, candidates=self.cands
                )
                ranked = [h.product_id for h in hits]
                seen = set(ranked)
                return ranked + [c for c in self.cands if c not in seen]
            hits = bm25.search(self.ctx.conn, self.p.text, s.rank.rerank_depth, s.search)
            return [h.product_id for h in hits]

        return self._stage("bm25", go)

    def qvec(self):
        c = self.ctx.comps
        return self._stage("encode", lambda: c.bi_encoder.encode([self.q.query])[0])

    def vector(self) -> tuple[list[str], dict[str, float]]:
        def go():
            c, e = self.ctx.comps, self.ctx.settings.embed
            table = c.emb["table"]
            if self.cands is not None:
                cos = vector.cosine_for(self.ctx.conn, table, self.qvec(), self.cands)
                return sorted(self.cands, key=lambda p: (-cos.get(p, -1.0), p)), cos
            hits = vector.search(
                self.ctx.conn,
                table,
                self.qvec(),
                e.vector_k,
                ef_search=e.hnsw_ef_search,
                exact=True,
            )
            return [h.product_id for h in hits], {h.product_id: h.score for h in hits}

        self.qvec()
        return self._stage("vector", go)

    def fused(self) -> list[str]:
        k = self.ctx.settings.embed.rrf_k
        b, (v, _) = self.bm25(), self.vector()
        return self._stage("rrf", lambda: [p for p, _ in fusion.rrf([b, v], k)])

    def ltr_phase2(self) -> list[str]:
        model = self.ctx.ltr_phase2
        b = self.bm25()
        return self._stage(
            "ltr_phase2",
            lambda: [
                p
                for p, _ in model.rank(
                    self.ctx.conn, self.p, self.cands or b, self.ctx.settings.search
                )
            ],
        )

    def ltr_hybrid(self) -> list[tuple[str, float]]:
        fused = self.fused()
        _, cos_known = self.vector()

        def go():
            c = self.ctx.comps
            cands = self.cands or fused
            cos = None
            if c.ltr.needs_cosine:
                missing = [p for p in cands if p not in cos_known]
                cos = dict(cos_known)
                cos.update(vector.cosine_for(self.ctx.conn, c.emb["table"], self.qvec(), missing))
            return c.ltr.rank(self.ctx.conn, self.p, cands, self.ctx.settings.search, cos)

        return self._stage("ltr", go)

    def ce(self, depth: int) -> list[str]:
        """Cross-encoder scores are computed once at the largest depth and reused for smaller
        depths (a pair's score does not depend on the other pairs). Per-depth latency is
        measured separately by jobs/latency_curve.py."""
        ordered = self.ltr_hybrid()
        full = self._stage(
            "cross_encoder",
            lambda: ce_rerank(
                self.ctx.conn,
                self.ctx.comps.cross_encoder,
                self.q.query,
                ordered,
                max(CE_DEPTHS),
            ),
        )
        scores = dict(full[: max(CE_DEPTHS)])
        head = sorted(((p, scores[p]) for p, _ in ordered[:depth]), key=lambda t: (-t[1], t[0]))
        return [p for p, _ in head] + [p for p, _ in ordered[depth:]]

    def latency(self, stages: tuple[str, ...]) -> float | None:
        if any(st not in self.timings for st in stages):
            return None
        return sum(self.timings[st] for st in stages)


@dataclass(frozen=True)
class System:
    name: str
    rank: Callable[[QueryRun], list[str]]
    stages: tuple[str, ...]  # for the (sequential) latency estimate; empty = not reported
    needs: tuple[str, ...] = ()  # components that must be present


def systems() -> tuple[System, ...]:
    out = [
        System("bm25_spelling", lambda r: r.bm25(), ("bm25",)),
        System("ltr_phase2", lambda r: r.ltr_phase2(), ("bm25", "ltr_phase2"), ("ltr_phase2",)),
        System("vector", lambda r: r.vector()[0], ("encode", "vector"), ("vector",)),
        System("hybrid_rrf", lambda r: r.fused(), ("bm25", "encode", "vector", "rrf"), ("vector",)),
        System(
            "hybrid_ltr",
            lambda r: [p for p, _ in r.ltr_hybrid()],
            ("bm25", "encode", "vector", "rrf", "ltr"),
            ("vector", "ltr"),
        ),
    ]
    for d in CE_DEPTHS:
        out.append(System(f"hybrid_ltr_ce{d}", lambda r, d=d: r.ce(d), (), ("vector", "ltr", "ce")))
    return tuple(out)


SYSTEMS = systems()


def available(ctx: EvalContext, s: System) -> bool:
    have = {
        "vector": ctx.comps.bi_encoder is not None and ctx.comps.emb is not None,
        "ltr": ctx.comps.ltr is not None,
        "ce": ctx.comps.cross_encoder is not None,
        "ltr_phase2": ctx.ltr_phase2 is not None,
    }
    return all(have[n] for n in s.needs)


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


def _aggregate(rows: list[dict]) -> dict:
    out: dict = {"n_queries": len(rows)}
    for key in rows[0]["metrics"] if rows else []:
        value, n = m.mean([r["metrics"][key] for r in rows])
        out[key] = None if value is None else round(value, 4)
        out[f"{key} n"] = n
    lat = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    out["latency_ms"] = (
        {f"p{q}": round(m.percentile(lat, q) or 0, 2) for q in (50, 95, 99)} if lat else None
    )
    return out


def evaluate(
    ctx: EvalContext,
    queries: list[EvalQuery],
    only: tuple[str, ...] | None = None,
) -> tuple[dict, list[dict]]:
    """Evaluate every available system in both modes. `only` restricts to named systems."""
    settings = ctx.settings
    chosen = [s for s in SYSTEMS if available(ctx, s) and (only is None or s.name in only)]
    rows_by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    t_start, n_total, done = time.perf_counter(), len(MODES) * len(queries), 0
    for mode in MODES:
        for q in queries:
            done += 1
            if done % 100 == 0:
                rate = done / (time.perf_counter() - t_start)
                log.info(
                    "eval %d/%d query-modes, %.1f/s, ~%.0f min left",
                    done,
                    n_total,
                    rate,
                    (n_total - done) / rate / 60,
                )
            run = QueryRun(ctx, q, mode)
            seg = segments(run.p)
            corrections = run.p.corrections
            for system in chosen:
                ranked = system.rank(run)
                rows_by[(system.name, mode)].append(
                    {
                        "system": system.name,
                        "mode": mode,
                        "query_id": q.query_id,
                        "query": q.query,
                        "golden": q.golden,
                        "segments": seg,
                        "corrections": corrections,
                        "metrics": _query_metrics(mode, ranked, q, settings),
                        "latency_ms": (
                            round(lat, 3)
                            if system.stages and (lat := run.latency(system.stages)) is not None
                            else None
                        ),
                        "top10": ranked[:10],
                    }
                )
    summary: dict = {}
    per_query: list[dict] = []
    for system in chosen:
        summary[system.name] = {}
        for mode in MODES:
            rows = rows_by[(system.name, mode)]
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
                lat = a["latency_ms"] or {}
                lines.append(
                    f"| {sys_name} | {mode}{' (golden)' if scope == 'golden' else ''} "
                    f"| {a['n_queries']} | {_fmt(a.get(f'ndcg@{k}'))} | {_fmt(a.get(f'mrr@{k}'))} "
                    f"| {_fmt(a.get(f'recall@{rk}'))} | {_fmt(a.get(f'unjudged@{k}'))} "
                    f"| {lat.get('p50', 'n/a')} | {lat.get('p95', 'n/a')} |"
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
