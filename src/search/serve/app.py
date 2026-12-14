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
    score: float
    title: str
    brand: str
    color: str
    matched_terms: dict[str, list[str]] | None = None


class SearchResponse(BaseModel):
    query: str
    parsed: ParsedOut
    results: list[ResultOut]
    degraded: bool
    fallbacks: list[str]
    index_build_id: str | None
    timings_ms: dict[str, float]


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.parser = QueryParser({}, set(), spelling=False)
        self.parser_fallback: str | None = "parser_resources_unavailable"
        self.index_build_id: str | None = None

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
    fallbacks = [state.parser_fallback] if state.parser_fallback else []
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

    try:
        t1 = time.perf_counter()
        with connect(state.settings, autocommit=True) as conn:
            hits = bm25.search(conn, p.text, k, s, brand=brand, colour=color)
            timings["retrieve"] = round((time.perf_counter() - t1) * 1000, 3)
            t2 = time.perf_counter()
            rows = conn.execute(
                "SELECT product_id, title, brand, color, bullet_point, description "
                "FROM products WHERE product_id = ANY(%s)",
                [[h.product_id for h in hits]],
            ).fetchall()
            timings["fetch"] = round((time.perf_counter() - t2) * 1000, 3)
    except psycopg.Error:
        log.exception("search backend failed")
        body = SearchResponse(
            query=q,
            parsed=parsed,
            results=[],
            degraded=True,
            fallbacks=[*fallbacks, "postgres_unavailable"],
            index_build_id=state.index_build_id,
            timings_ms=timings,
        )
        return JSONResponse(status_code=503, content=body.model_dump())

    cols = ("product_id", "title", "brand", "color", "bullet_point", "description")
    products = {r[0]: dict(zip(cols, r, strict=True)) for r in rows}
    results = []
    for h in hits:
        prod = products.get(h.product_id, {})
        results.append(
            ResultOut(
                product_id=h.product_id,
                score=h.score,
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
        degraded=bool(fallbacks),
        fallbacks=fallbacks,
        index_build_id=state.index_build_id,
        timings_ms=timings,
    )
