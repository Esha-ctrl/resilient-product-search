"""Search API. No LLM in the request path (principle 3).

GET /search?q=...&k=20&brand=...&color=...&explain=true

Pipeline (src/search/pipeline.py): parse -> [BM25 || vector] -> RRF -> LTR -> cross-encoder.
Every response carries `degraded` and the fallbacks that fired (principle 7). When Postgres
fails, the last healthy response for the same request is served (`served_from_cache`), else a
clear 503.
"""

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from search import bundle as bundles
from search.bundle import Bundle
from search.config import Settings, get_settings
from search.db import connect
from search.observability import metrics, tracing
from search.observability.tracing import span
from search.pipeline import Components, load_components
from search.pipeline import run as run_pipeline
from search.query.parse import QueryParser
from search.resilience import ResponseCache
from search.retrieve import bm25
from search.serve.request_log import RequestLog, now_iso

log = logging.getLogger(__name__)


class ParsedOut(BaseModel):
    tokens: list[str]
    search_text: str
    corrections: dict[str, str]
    brand: str | None
    colours: list[str]
    sizes: list[str]


class ResultOut(BaseModel):
    product_id: str
    score: float  # score of the last stage that ordered the results (see `ranker`)
    bm25_score: float | None
    cosine: float | None
    title: str
    brand: str
    color: str
    matched_terms: dict[str, list[str]] | None = None


class SearchResponse(BaseModel):
    request_id: str  # key into the request log (data/logs/requests.jsonl)
    query: str
    parsed: ParsedOut
    results: list[ResultOut]
    ranker: str  # e.g. "bm25", "rrf", "ltr", "ltr+ce20"
    degraded: bool
    fallbacks: list[str]
    index_build_id: str | None
    model_version: str | None
    embedding_version: str | None
    timings_ms: dict[str, float]


@dataclass(frozen=True)
class Live:
    """One consistent serving snapshot. A request reads `state.live` once and uses only it,
    so a bundle switch never mixes versions inside one request."""

    comps: Components
    load_problems: list[str]
    index_build_id: str | None
    shadow: Components | None = None  # candidate bundle scored off the request path
    shadow_rate: float = 0.0

    def versions(self) -> dict:
        """Everything a result depends on besides the query and the search settings."""
        c = self.comps
        return {
            "index_build_id": self.index_build_id,
            "embedding_version": c.emb["version"] if c.emb else None,
            "vector_index_build_id": c.emb.get("index_build_id") if c.emb else None,
            "ltr_model": c.ltr.version if c.ltr else None,
        }


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.live = Live(
            Components(settings=settings, parser=QueryParser({}, set(), spelling=False)),
            ["parser_resources_unavailable"],
            None,
        )
        self.cache = ResponseCache(settings.resilience.cache_entries)
        self.request_log = RequestLog(settings.serve.request_log_path)
        self.last_reload_error: str | None = None
        self.shadow_log = RequestLog(settings.serve.shadow_log_path)
        self.shadow_slots = threading.BoundedSemaphore(settings.serve.shadow_max_in_flight)
        self.shadow_dropped = 0

    def versions(self) -> dict:
        return self.live.versions()

    def search_params(self) -> dict:
        s = self.settings
        return {
            "search": s.search.model_dump(),
            "hnsw_ef_search": s.embed.hnsw_ef_search,
            "vector_k": s.embed.vector_k,
            "rrf_k": s.embed.rrf_k,
            "ce_depth": s.embed.ce_depth,
            "rerank_depth": s.rank.rerank_depth,
        }

    def _load(self, conn: psycopg.Connection, bundle: Bundle | None) -> Live:
        comps, problems = load_components(
            conn,
            self.settings,
            with_cross_encoder=self.settings.embed.ce_depth > 0,
            bundle=bundle,
        )
        row = conn.execute("SELECT value FROM build_meta WHERE key = 'index'").fetchone()
        return Live(comps, problems, row[0]["build_id"] if row else None)

    def load(self) -> None:
        """Load parser resources and the live bundle. Anything missing degrades, never crashes."""
        try:
            with connect(self.settings, autocommit=True) as conn:
                self.live = self._load(conn, None)
                metrics.set_bundle(self.live.comps.bundle)
        except psycopg.Error:
            log.exception("could not load parser resources; spelling and brands disabled")

    def poll_bundle(self) -> bool:
        """Switch to the live bundle if the pointer changed. The new bundle is fully loaded
        before the swap; one reference assignment makes it visible to new requests. A bundle
        that loads worse than the current one is not switched to (degrade, don't fail).
        Returns True if a switch happened."""
        live = self.live
        switched = False
        with connect(self.settings, autocommit=True) as conn:
            target = bundles.current(conn, self.settings)
            new = live
            if target != live.comps.bundle:
                candidate = self._load(conn, target)
                if set(candidate.load_problems) <= set(live.load_problems):
                    new, switched = candidate, True
                    self.last_reload_error = None
                    log.info("serving bundle switched: %s -> %s", live.comps.bundle, target)
                else:
                    self.last_reload_error = (
                        f"bundle {target} loaded with problems {candidate.load_problems}; "
                        f"keeping {live.comps.bundle}"
                    )
                    log.error(self.last_reload_error)
            want = bundles.shadow(conn, self.settings)
            want_bundle, rate = want if want else (None, 0.0)
            if want_bundle == new.comps.bundle:  # already live: nothing to compare
                want_bundle, rate = None, 0.0
            have = live.shadow.bundle if live.shadow else None
            if want_bundle != have or rate != live.shadow_rate:
                shadow = None
                if want_bundle is not None:
                    loaded = self._load(conn, want_bundle)
                    if {"vector_unavailable", "ltr_model_unavailable"} & set(loaded.load_problems):
                        log.error("shadow bundle %s failed to load; no shadow", want_bundle)
                        rate = 0.0
                    else:
                        shadow = loaded.comps
                new = replace(new, shadow=shadow, shadow_rate=rate if shadow else 0.0)
            elif new is not live:
                new = replace(new, shadow=live.shadow, shadow_rate=live.shadow_rate)
        if new is not live:
            self.live = new
            metrics.set_bundle(new.comps.bundle)
        return switched

    def maybe_shadow(self, live: Live, request_id: str, run_args: dict, served: list) -> None:
        """Score this request on the shadow bundle too, in the background; never blocks or
        fails the request. Sampling is a deterministic function of the request id."""
        if live.shadow is None or int(request_id[:8], 16) / 2**32 >= live.shadow_rate:
            return
        if not self.shadow_slots.acquire(blocking=False):
            self.shadow_dropped += 1
            metrics.SHADOW_DROPPED.inc()
            return
        _SHADOW_POOL.submit(self._shadow_run, live, request_id, run_args, served)

    def _shadow_run(self, live: Live, request_id: str, run_args: dict, served: list) -> None:
        try:
            t0 = time.perf_counter()
            sh = live.shadow
            with ExitStack() as stack:
                conn = stack.enter_context(connect(self.settings, autocommit=True))
                vec_conn = stack.enter_context(connect(self.settings, autocommit=True))
                a = run_args
                res = run_pipeline(
                    conn,
                    vec_conn,
                    sh,
                    a["query"],
                    a["p"],
                    a["k"],
                    brand=a["brand"],
                    colour=a["colour"],
                )
            live_ids = [pid for pid, _ in served]
            shadow_ids = [pid for pid, _ in res.ordered]
            top = min(10, len(live_ids), len(shadow_ids)) or 1
            self.shadow_log.write(
                {
                    "request_id": request_id,
                    "ts": now_iso(),
                    "query": run_args["query"],
                    "live": {**live.versions(), "results": live_ids},
                    "shadow": {
                        "embedding_version": sh.emb["version"] if sh.emb else None,
                        "ltr_model": sh.ltr.version if sh.ltr else None,
                        "results": shadow_ids,
                        "ranker": res.ranker,
                        "fallbacks": res.fallbacks,
                        "ms": round((time.perf_counter() - t0) * 1000, 3),
                    },
                    "overlap_at_10": len(set(live_ids[:10]) & set(shadow_ids[:10])) / top,
                }
            )
        except Exception:
            log.exception("shadow scoring failed (live traffic unaffected)")
        finally:
            self.shadow_slots.release()


_SHADOW_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="shadow")


def _poll_loop(state: AppState, stop: threading.Event, every_s: float) -> None:
    while not stop.wait(every_s):
        try:
            state.poll_bundle()
        except Exception:
            log.exception("bundle poll failed; serving continues on the current bundle")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = AppState(get_settings())
    tracing.setup(state.settings.serve.trace_log_path)
    state.load()
    app.state.search = state
    stop = threading.Event()
    every_s = state.settings.serve.bundle_poll_s
    poller = None
    if every_s > 0:
        poller = threading.Thread(
            target=_poll_loop, args=(state, stop, every_s), name="bundle-poll", daemon=True
        )
        poller.start()
    yield
    stop.set()
    if poller is not None:
        poller.join(timeout=5)
    tracing.shutdown()


app = FastAPI(title="Resilient Product Search", version="0.3.0", lifespan=lifespan)


def get_state(request: Request) -> AppState:
    return request.app.state.search


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def prometheus_metrics() -> Response:
    body, content_type = metrics.exposition()
    return Response(body, media_type=content_type)


@app.get("/search", response_model=SearchResponse)
def search(
    state: Annotated[AppState, Depends(get_state)],
    q: Annotated[str, Query(min_length=1, max_length=200)],
    k: Annotated[int | None, Query(ge=1, le=100)] = None,
    brand: Annotated[str | None, Query(max_length=100)] = None,
    color: Annotated[str | None, Query(max_length=50)] = None,
    explain: bool = False,
):
    with span("search", k=k or 0, filtered=bool(brand or color)) as root:
        response = _search(state, q, k, brand, color, explain)
        body = response if isinstance(response, SearchResponse) else None
        if body is not None:
            root.set_attribute("ranker", body.ranker)
            root.set_attribute("degraded", body.degraded)
            root.set_attribute("request_id", body.request_id)
        return response


def _search(
    state: AppState,
    q: str,
    k: int | None,
    brand: str | None,
    color: str | None,
    explain: bool,
):
    s = state.settings.search
    live = state.live  # one snapshot for the whole request (bundle switches are atomic)
    comps = live.comps
    k = min(k or s.default_k, s.max_k)
    request_id = uuid.uuid4().hex
    received_at = now_iso()
    params = {"q": q, "k": k, "brand": brand, "color": color, "explain": explain}

    def logged(status: int, body: "SearchResponse"):
        metrics.observe(status, body.timings_ms, body.fallbacks, len(body.results))
        metrics.set_breakers(live.comps.breakers)
        state.request_log.write(
            {
                "request_id": request_id,
                "trace_id": tracing.current_trace_id(),
                "ts": received_at,
                "query": q,
                "params": params,
                "status": status,
                "versions": live.versions(),
                "search_params": state.search_params(),
                "ranker": body.ranker,
                "degraded": body.degraded,
                "fallbacks": body.fallbacks,
                "timings_ms": body.timings_ms,
                "results": [[r.product_id, r.score] for r in body.results],
            }
        )
        if status == 200:
            return body
        return JSONResponse(status_code=status, content=body.model_dump())

    fallbacks = list(live.load_problems)
    t0 = time.perf_counter()
    with span("parse"):
        p = comps.parser.parse(q)
    parse_ms = round((time.perf_counter() - t0) * 1000, 3)
    parsed = ParsedOut(
        tokens=p.tokens,
        search_text=p.text,
        corrections=p.corrections,
        brand=p.brand,
        colours=p.colours,
        sizes=p.sizes,
    )

    # The serving versions are part of the key, so a cached response is exactly what this
    # index build and these models served.
    cache_key = (
        q,
        k,
        brand,
        color,
        explain,
        live.index_build_id,
        comps.emb["version"] if comps.emb else None,
        comps.ltr.version if comps.ltr else None,
    )

    def from_cache(timings: dict[str, float]) -> SearchResponse | None:
        cached = state.cache.get(cache_key)
        if cached is None:
            return None
        return cached.model_copy(
            update={
                "request_id": request_id,
                "degraded": True,
                "fallbacks": sorted({*fallbacks, "postgres_unavailable", "served_from_cache"}),
                "timings_ms": timings,
            }
        )

    def degraded_503(timings: dict[str, float]) -> JSONResponse:
        body = SearchResponse(
            request_id=request_id,
            query=q,
            parsed=parsed,
            results=[],
            ranker="none",
            degraded=True,
            fallbacks=sorted({*fallbacks, "postgres_unavailable"}),
            index_build_id=live.index_build_id,
            model_version=None,
            embedding_version=None,
            timings_ms=timings,
        )
        return logged(503, body)

    try:
        with ExitStack() as stack:
            conn = stack.enter_context(connect(state.settings, autocommit=True))
            vec_conn = None
            if comps.emb is not None and comps.bi_encoder is not None:
                try:
                    vec_conn = stack.enter_context(connect(state.settings, autocommit=True))
                except psycopg.Error:
                    log.exception("second connection failed; vector branch disabled")
            result = run_pipeline(conn, vec_conn, comps, q, p, k, brand=brand, colour=color)
            t_fetch = time.perf_counter()
            with span("fetch", n=len(result.ordered)):
                rows = conn.execute(
                    "SELECT product_id, title, brand, color, bullet_point, description "
                    "FROM products WHERE product_id = ANY(%s)",
                    [[pid for pid, _ in result.ordered]],
                ).fetchall()
            result.timings_ms["fetch"] = round((time.perf_counter() - t_fetch) * 1000, 3)
    except psycopg.Error:
        log.exception("search backend failed")
        timings = {"parse": parse_ms, "total": round((time.perf_counter() - t0) * 1000, 3)}
        cached = from_cache(timings)
        return logged(200, cached) if cached is not None else degraded_503(timings)

    fallbacks = sorted({*fallbacks, *result.fallbacks})
    cols = ("product_id", "title", "brand", "color", "bullet_point", "description")
    products = {r[0]: dict(zip(cols, r, strict=True)) for r in rows}
    results = []
    for pid, score in result.ordered:
        prod = products.get(pid, {})
        results.append(
            ResultOut(
                product_id=pid,
                score=score,
                bm25_score=result.bm25_scores.get(pid),
                cosine=result.cosine.get(pid),
                title=prod.get("title", ""),
                brand=prod.get("brand", ""),
                color=prod.get("color", ""),
                matched_terms=bm25.matched_terms(p.search_tokens, prod) if explain else None,
            )
        )
    timings = {"parse": parse_ms, **result.timings_ms}
    timings["total"] = round((time.perf_counter() - t0) * 1000, 3)
    vector_used = comps.emb is not None and not any(f.startswith("vector_") for f in fallbacks)
    response = SearchResponse(
        request_id=request_id,
        query=q,
        parsed=parsed,
        results=results,
        ranker=result.ranker,
        degraded=bool(fallbacks),
        fallbacks=fallbacks,
        index_build_id=live.index_build_id,
        model_version=comps.ltr.version if comps.ltr and "ltr" in result.ranker else None,
        embedding_version=comps.emb["version"] if vector_used else None,
        timings_ms=timings,
    )
    if not result.fallbacks:  # only healthy pipeline results become the "last good" answer
        state.cache.put(cache_key, response)
        state.maybe_shadow(
            live,
            request_id,
            {"query": q, "p": p, "k": k, "brand": brand, "colour": color},
            result.ordered,
        )
    return logged(200, response)
