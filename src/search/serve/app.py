"""Search API. No LLM in the request path (principle 3).

GET /search?q=...&k=20&brand=...&color=...&explain=true

Pipeline (src/search/pipeline.py): parse -> [BM25 || vector] -> RRF -> LTR -> cross-encoder.
Every response carries `degraded` and the fallbacks that fired (principle 7). When Postgres
fails, the last healthy response for the same request is served (`served_from_cache`), else a
clear 503.
"""

import logging
import time
import uuid
from contextlib import ExitStack, asynccontextmanager
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from search.config import Settings, get_settings
from search.db import connect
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


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.comps = Components(settings=settings, parser=QueryParser({}, set(), spelling=False))
        self.load_problems: list[str] = ["parser_resources_unavailable"]
        self.index_build_id: str | None = None
        self.cache = ResponseCache(settings.resilience.cache_entries)
        self.request_log = RequestLog(settings.serve.request_log_path)
        self.vector_index_build_id: str | None = None

    def versions(self) -> dict:
        """Everything a result depends on besides the query and the search settings."""
        c = self.comps
        return {
            "index_build_id": self.index_build_id,
            "embedding_version": c.emb["version"] if c.emb else None,
            "vector_index_build_id": self.vector_index_build_id,
            "ltr_model": c.ltr.version if c.ltr else None,
        }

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

    def load(self) -> None:
        """Load parser resources and models. Anything missing degrades, never crashes."""
        try:
            with connect(self.settings, autocommit=True) as conn:
                self.comps, self.load_problems = load_components(
                    conn, self.settings, with_cross_encoder=self.settings.embed.ce_depth > 0
                )
                row = conn.execute("SELECT value FROM build_meta WHERE key = 'index'").fetchone()
                self.index_build_id = row[0]["build_id"] if row else None
                if self.comps.emb:
                    row = conn.execute(
                        "SELECT index_build_id FROM embedding_versions WHERE version = %s",
                        [self.comps.emb["version"]],
                    ).fetchone()
                    self.vector_index_build_id = row[0] if row else None
        except psycopg.Error:
            log.exception("could not load parser resources; spelling and brands disabled")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = AppState(get_settings())
    state.load()
    app.state.search = state
    yield


app = FastAPI(title="Resilient Product Search", version="0.3.0", lifespan=lifespan)


def get_state(request: Request) -> AppState:
    return request.app.state.search


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/search", response_model=SearchResponse)
def search(
    state: Annotated[AppState, Depends(get_state)],
    q: Annotated[str, Query(min_length=1, max_length=200)],
    k: Annotated[int | None, Query(ge=1, le=100)] = None,
    brand: Annotated[str | None, Query(max_length=100)] = None,
    color: Annotated[str | None, Query(max_length=50)] = None,
    explain: bool = False,
):
    s = state.settings.search
    comps = state.comps
    k = min(k or s.default_k, s.max_k)
    request_id = uuid.uuid4().hex
    received_at = now_iso()
    params = {"q": q, "k": k, "brand": brand, "color": color, "explain": explain}

    def logged(status: int, body: "SearchResponse"):
        state.request_log.write(
            {
                "request_id": request_id,
                "ts": received_at,
                "query": q,
                "params": params,
                "status": status,
                "versions": state.versions(),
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

    fallbacks = list(state.load_problems)
    t0 = time.perf_counter()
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
        state.index_build_id,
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
            index_build_id=state.index_build_id,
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
        index_build_id=state.index_build_id,
        model_version=comps.ltr.version if comps.ltr and "ltr" in result.ranker else None,
        embedding_version=comps.emb["version"] if vector_used else None,
        timings_ms=timings,
    )
    if not result.fallbacks:  # only healthy pipeline results become the "last good" answer
        state.cache.put(cache_key, response)
    return logged(200, response)
