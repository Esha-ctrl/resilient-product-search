"""The online search pipeline (docs/principles.md §2), shared by the API and the latency benchmark.

    parse -> [BM25 || encode query + vector ANN] -> RRF -> LTR -> cross-encoder top-k

Every stage after BM25 degrades instead of failing (principle 7):
- query encoder or vector search fails  -> BM25 only           (`vector_unavailable`)
- ... or exceeds vector_timeout_ms      -> BM25 only           (`vector_timeout`)
- LTR fails / exceeds ltr_timeout_ms    -> fused (RRF) order   (`reranker_failed`,
                                                                `reranker_timeout`)
- cross-encoder fails / exceeds budget  -> previous order      (`cross_encoder_failed`,
                                                                `cross_encoder_timeout`)
- a stage's circuit breaker is open     -> stage skipped       (`vector_circuit_open`,
                                                                `reranker_circuit_open`,
                                                                `cross_encoder_circuit_open`)
BM25 failing is a Postgres failure and is handled by the caller (cached response or 503).
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field

import numpy as np
import psycopg

from search.bundle import Bundle
from search.config import Settings
from search.embed.onnx_models import BiEncoder, CrossEncoder, ce_text
from search.observability.tracing import bind, span
from search.query.parse import ParsedQuery, QueryParser
from search.rank.ltr import LtrModel
from search.resilience import CircuitBreaker
from search.retrieve import bm25, fusion, vector

log = logging.getLogger(__name__)

# Shared worker threads for stages that run beside the request thread or under a time budget.
# A stage that misses its budget keeps running in the background; its result is discarded.
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="search-stage")


@dataclass
class Components:
    settings: Settings
    parser: QueryParser
    bi_encoder: BiEncoder | None = None
    cross_encoder: CrossEncoder | None = None
    ltr: LtrModel | None = None
    emb: dict | None = None  # embedding version: {"version", "table", "index_build_id"}
    bundle: Bundle | None = None  # the versions these components were loaded for
    breakers: dict[str, CircuitBreaker] = field(default_factory=dict)

    def breaker(self, stage: str) -> CircuitBreaker:
        r = self.settings.resilience
        if stage not in self.breakers:
            self.breakers[stage] = CircuitBreaker(stage, r.breaker_failures, r.breaker_reset_s)
        return self.breakers[stage]


@dataclass
class Result:
    ordered: list[tuple[str, float]]
    bm25_scores: dict[str, float]
    cosine: dict[str, float]
    ranker: str
    fallbacks: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


def _cancel_running_query(conn: object) -> None:
    """Cancel the statement a timed-out stage is running, so the connection can be reused."""
    cancel = getattr(conn, "cancel_safe", None)
    if cancel is not None:
        try:
            cancel(timeout=1.0)
        except Exception:
            log.exception("could not cancel the running query")


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 3)


def ce_texts(conn: psycopg.Connection, ids: list[str]) -> list[str]:
    rows = {
        pid: (t, b)
        for pid, t, b in conn.execute(
            "SELECT product_id, title, brand FROM products WHERE product_id = ANY(%s)", [ids]
        ).fetchall()
    }
    return [ce_text(*rows[p]) for p in ids]


def ce_reorder(
    ordered: list[tuple[str, float]], scores: dict[str, float], depth: int
) -> list[tuple[str, float]]:
    """Reorder the top `depth` by cross-encoder score (ties by product_id); keep the rest."""
    head = sorted(
        ((pid, round(float(scores[pid]), 6)) for pid, _ in ordered[:depth]),
        key=lambda t: (-t[1], t[0]),
    )
    return head + ordered[depth:]


def ce_rerank(
    conn: psycopg.Connection,
    ce: CrossEncoder,
    query: str,
    ordered: list[tuple[str, float]],
    depth: int,
    batch_size: int = 32,
) -> list[tuple[str, float]]:
    """Cross-encoder rerank of the top `depth`, without a time budget (offline use)."""
    ids = [pid for pid, _ in ordered[:depth]]
    if not ids:
        return ordered
    scores = ce.score(query, ce_texts(conn, ids), batch_size)
    return ce_reorder(ordered, dict(zip(ids, scores, strict=True)), depth)


def run(
    conn: psycopg.Connection,
    vec_conn: psycopg.Connection | None,
    comps: Components,
    query: str,
    p: ParsedQuery,
    k: int,
    *,
    brand: str | None = None,
    colour: str | None = None,
    ce_depth: int | None = None,
) -> Result:
    s = comps.settings
    e = s.embed
    fallbacks: list[str] = []
    timings: dict[str, float] = {}
    depth = max(k, s.rank.rerank_depth)
    use_vector = comps.bi_encoder is not None and comps.emb is not None and vec_conn is not None
    if not use_vector:
        fallbacks.append("vector_unavailable")
    elif not comps.breaker("vector").allow():
        use_vector = False
        fallbacks.append("vector_circuit_open")

    def vector_branch() -> tuple[np.ndarray, list[bm25.Hit]]:
        t = time.perf_counter()
        with span("encode"):
            qvec = comps.bi_encoder.encode([query])[0]
        timings["encode"] = _ms(t)
        t = time.perf_counter()
        with span("vector", table=comps.emb["table"], ef_search=e.hnsw_ef_search):
            hits = vector.search(
                vec_conn, comps.emb["table"], qvec, e.vector_k, ef_search=e.hnsw_ef_search
            )
        timings["vector"] = _ms(t)
        return qvec, hits

    t_all = time.perf_counter()
    qvec, vec_hits = None, []
    fut = _POOL.submit(bind(vector_branch)) if use_vector else None
    t = time.perf_counter()
    try:
        with span("bm25", k=depth):
            bm25_hits = bm25.search(conn, p.text, depth, s.search, brand=brand, colour=colour)
    finally:
        timings["bm25"] = _ms(t)
    if fut is not None:
        remaining = e.vector_timeout_ms / 1000 - (time.perf_counter() - t_all)
        try:
            qvec, vec_hits = fut.result(timeout=max(remaining, 0.0))
            comps.breaker("vector").record_success()
        except FutureTimeout:
            log.warning("vector branch exceeded %d ms; serving BM25 only", e.vector_timeout_ms)
            _cancel_running_query(vec_conn)
            fallbacks.append("vector_timeout")
            comps.breaker("vector").record_failure()
        except Exception:
            log.exception("vector branch failed; serving BM25 only")
            fallbacks.append("vector_unavailable")
            comps.breaker("vector").record_failure()
    timings["retrieve"] = _ms(t_all)

    bm25_scores = {h.product_id: h.score for h in bm25_hits}
    if brand or colour:
        # Filters are applied in BM25 SQL only; keep vector hits that pass them too.
        vec_hits = [h for h in vec_hits if h.product_id in bm25_scores]
    fused = fusion.rrf(
        [[h.product_id for h in bm25_hits], [h.product_id for h in vec_hits]], e.rrf_k
    )
    ordered, ranker = fused, "rrf" if vec_hits else "bm25"
    if not vec_hits:
        ordered = [(h.product_id, h.score) for h in bm25_hits]

    cosine: dict[str, float] = {}
    if comps.ltr is not None and ordered:
        t = time.perf_counter()
        ltr, brk = comps.ltr, comps.breaker("ltr")
        if ltr.needs_cosine and qvec is None:
            # Not an LTR fault (the vector branch is down), so the breaker is not touched.
            log.warning("LTR needs cosine but the vector branch is unavailable")
            fallbacks.append("reranker_failed")
        elif not brk.allow():
            fallbacks.append("reranker_circuit_open")
        else:
            cands = [pid for pid, _ in ordered]

            def ltr_stage() -> tuple[dict[str, float], list[tuple[str, float]]]:
                with span("ltr", model=ltr.version, candidates=len(cands)):
                    cos = (
                        vector.cosine_for(conn, comps.emb["table"], qvec, cands)
                        if ltr.needs_cosine
                        else {}
                    )
                    return cos, ltr.rank(conn, p, cands, s.search, cos or None)

            fut = _POOL.submit(bind(ltr_stage))
            try:
                cosine, ordered = fut.result(timeout=s.resilience.ltr_timeout_ms / 1000)
                ranker = "ltr"
                brk.record_success()
            except FutureTimeout:
                log.warning("LTR exceeded %d ms; serving fused order", s.resilience.ltr_timeout_ms)
                _cancel_running_query(conn)
                fallbacks.append("reranker_timeout")
                brk.record_failure()
            except Exception:
                log.exception("LTR failed; serving fused order")
                fallbacks.append("reranker_failed")
                brk.record_failure()
        timings["ltr"] = _ms(t)

    ce_depth = e.ce_depth if ce_depth is None else ce_depth
    if ce_depth > 0 and ordered:
        t = time.perf_counter()
        brk = comps.breaker("cross_encoder")
        if comps.cross_encoder is None:
            fallbacks.append("cross_encoder_unavailable")
        elif not brk.allow():
            fallbacks.append("cross_encoder_circuit_open")
        else:
            try:
                ids = [pid for pid, _ in ordered[:ce_depth]]
                texts = ce_texts(conn, ids)

                def ce_stage():
                    with span("cross_encoder", depth=ce_depth):
                        return comps.cross_encoder.score(query, texts, 32)

                fut = _POOL.submit(bind(ce_stage))
                scores = fut.result(timeout=e.ce_timeout_ms / 1000)
                ordered = ce_reorder(ordered, dict(zip(ids, scores, strict=True)), ce_depth)
                ranker = f"{ranker}+ce{ce_depth}"
                brk.record_success()
            except FutureTimeout:
                log.warning("cross-encoder exceeded %d ms; serving previous order", e.ce_timeout_ms)
                fallbacks.append("cross_encoder_timeout")
                brk.record_failure()
            except psycopg.Error:
                raise
            except Exception:
                log.exception("cross-encoder failed; serving previous order")
                fallbacks.append("cross_encoder_failed")
                brk.record_failure()
        timings["cross_encoder"] = _ms(t)

    timings["pipeline"] = _ms(t_all)
    return Result(ordered[:k], bm25_scores, cosine, ranker, fallbacks, timings)


def load_ltr(
    settings: Settings, emb: dict | None, version: str | None = None
) -> tuple[LtrModel | None, str | None]:
    """Load an LTR model (default: the ACTIVE one); refuse one trained on a different
    embedding version."""
    from search.rank.ltr import load_model

    try:
        model = load_model(settings.rank.model_dir, version)
        if model.embedding_version and emb and model.embedding_version != emb["version"]:
            raise ValueError(
                f"LTR model {model.version} was trained on embeddings "
                f"{model.embedding_version}, active is {emb['version']}"
            )
        return model, None
    except Exception:
        log.exception("LTR model unavailable")
        return None, "ltr_model_unavailable"


def load_components(
    conn: psycopg.Connection,
    settings: Settings,
    *,
    with_cross_encoder: bool = True,
    bundle: Bundle | None = None,
) -> tuple[Components, list[str]]:
    """Load everything the pipeline needs for one serving bundle (default: the live one).
    Missing parts are reported, never fatal."""
    from search import bundle as bundles

    s, e = settings, settings.embed
    problems: list[str] = []
    parser = QueryParser.from_db(
        conn, spelling=s.search.spelling_enabled, min_token_len=s.search.spelling_min_token_len
    )
    b = bundle or bundles.current(conn, s)
    comps = Components(settings=s, parser=parser, bundle=b)
    try:
        if b.embedding_version is not None:
            row = conn.execute(
                "SELECT table_name, index_build_id FROM embedding_versions WHERE version = %s",
                [b.embedding_version],
            ).fetchone()
            if row is None:
                raise ValueError(f"embedding version {b.embedding_version} is not registered")
            comps.emb = {
                "version": b.embedding_version,
                "table": row[0],
                "index_build_id": row[1],
            }
            comps.bi_encoder = BiEncoder(e.onnx_dir / b.encoder, e.query_max_tokens, e.onnx_threads)
    except Exception:
        log.exception("query encoder or embeddings unavailable")
        comps.emb, comps.bi_encoder = None, None
        problems.append("vector_unavailable")
    if comps.emb is None:
        problems.append("vector_unavailable")
    if s.rank.enabled:
        comps.ltr, problem = load_ltr(s, comps.emb, b.ltr_model)
        if problem:
            problems.append(problem)
    if with_cross_encoder:
        try:
            comps.cross_encoder = CrossEncoder(
                e.onnx_dir / e.cross_encoder.name, e.ce_max_tokens, e.onnx_threads
            )
        except Exception:
            log.exception("cross-encoder unavailable")
            problems.append("cross_encoder_unavailable")
    return comps, sorted(set(problems))
