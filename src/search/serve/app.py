"""Search API. Phase 1: BM25 only, no ML, no LLM.

GET /search?q=...&k=20&brand=...&color=...&explain=true
Every response carries `degraded` and the list of fallbacks that fired (principle 7).
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from search.config import Settings, get_settings
from search.db import connect
from search.query.parse import QueryParser
from search.rank.ltr import LtrModel, load_model
from search.retrieve import bm25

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
    score: float  # score of the ranker that produced the order (see `ranker`)
    bm25_score: float
    title: str
    brand: str
    color: str
    matched_terms: dict[str, list[str]] | None = None


class SearchResponse(BaseModel):
    query: str
    parsed: ParsedOut
    results: list[ResultOut]
    ranker: str  # "ltr" or "bm25"
    degraded: bool
    fallbacks: list[str]
    index_build_id: str | None
    model_version: str | None
    timings_ms: dict[str, float]


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.parser = QueryParser({}, set(), spelling=False)
        self.parser_fallback: str | None = "parser_resources_unavailable"
        self.index_build_id: str | None = None
        self.model: LtrModel | None = None
        self.model_fallback: str | None = None

    def load_model(self) -> None:
        """Load the active LTR model. If it is missing or broken, serve BM25 order (degraded)."""
        if not self.settings.rank.enabled:
            return
        try:
            self.model = load_model(self.settings.rank.model_dir)
        except Exception:  # missing file, feature mismatch, or a LightGBM parse error
            log.exception("could not load LTR model; serving BM25 order")
            self.model_fallback = "ltr_model_unavailable"

    def load(self) -> None:
        """Load lexicon and brands. If the DB is unreachable, run without them (degraded)."""
        s = self.settings.search
        try:
            with connect(self.settings, autocommit=True) as conn:
                self.parser = QueryParser.from_db(
                    conn, spelling=s.spelling_enabled, min_token_len=s.spelling_min_token_len
                )
                row = conn.execute("SELECT value FROM build_meta WHERE key = 'index'").fetchone()
                self.index_build_id = row[0]["build_id"] if row else None
            self.parser_fallback = None
        except psycopg.Error:
            log.exception("could not load parser resources; spelling and brands disabled")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = AppState(get_settings())
    state.load()
    state.load_model()
    app.state.search = state
    yield


app = FastAPI(title="Resilient Product Search", version="0.1.0", lifespan=lifespan)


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
    k = min(k or s.default_k, s.max_k)
    fallbacks = [f for f in (state.parser_fallback, state.model_fallback) if f]
    model = state.model
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    p = state.parser.parse(q)
    timings["parse"] = round((time.perf_counter() - t0) * 1000, 3)
    parsed = ParsedOut(
        tokens=p.tokens,
        search_text=p.text,
        corrections=p.corrections,
        brand=p.brand,
        colours=p.colours,
        sizes=p.sizes,
    )

    depth = max(k, state.settings.rank.rerank_depth) if model else k
    ranker = "bm25"
    try:
        t1 = time.perf_counter()
        with connect(state.settings, autocommit=True) as conn:
            hits = bm25.search(conn, p.text, depth, s, brand=brand, colour=color)
            timings["retrieve"] = round((time.perf_counter() - t1) * 1000, 3)
            bm25_scores = {h.product_id: h.score for h in hits}
            ordered = [(h.product_id, h.score) for h in hits]
            if model and hits:
                t_r = time.perf_counter()
                try:
                    ordered = model.rank(conn, p, [h.product_id for h in hits], s)
                    ranker = "ltr"
                except Exception:  # degrade, don't fail: keep BM25 order
                    log.exception("reranker failed; serving BM25 order")
                    fallbacks.append("reranker_failed")
                timings["rerank"] = round((time.perf_counter() - t_r) * 1000, 3)
            ordered = ordered[:k]
            t2 = time.perf_counter()
            rows = conn.execute(
                "SELECT product_id, title, brand, color, bullet_point, description "
                "FROM products WHERE product_id = ANY(%s)",
                [[pid for pid, _ in ordered]],
            ).fetchall()
            timings["fetch"] = round((time.perf_counter() - t2) * 1000, 3)
    except psycopg.Error:
        log.exception("search backend failed")
        body = SearchResponse(
            query=q,
            parsed=parsed,
            results=[],
            ranker=ranker,
            degraded=True,
            fallbacks=[*fallbacks, "postgres_unavailable"],
            index_build_id=state.index_build_id,
            model_version=model.version if model else None,
            timings_ms=timings,
        )
        return JSONResponse(status_code=503, content=body.model_dump())

    cols = ("product_id", "title", "brand", "color", "bullet_point", "description")
    products = {r[0]: dict(zip(cols, r, strict=True)) for r in rows}
    results = []
    for pid, score in ordered:
        prod = products.get(pid, {})
        results.append(
            ResultOut(
                product_id=pid,
                score=score,
                bm25_score=bm25_scores[pid],
                title=prod.get("title", ""),
                brand=prod.get("brand", ""),
                color=prod.get("color", ""),
                matched_terms=bm25.matched_terms(p.search_tokens, prod) if explain else None,
            )
        )
    timings["total"] = round((time.perf_counter() - t0) * 1000, 3)
    return SearchResponse(
        query=q,
        parsed=parsed,
        results=results,
        ranker=ranker,
        degraded=bool(fallbacks),
        fallbacks=fallbacks,
        index_build_id=state.index_build_id,
        model_version=model.version if ranker == "ltr" and model else None,
        timings_ms=timings,
    )
