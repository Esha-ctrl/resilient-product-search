"""OpenTelemetry tracing for the search pipeline (phase 5).

One span per stage (parse, bm25, encode, vector, ltr, cross_encoder, fetch) under a `search`
root span. Stages that run on worker threads are attached to the request's span explicitly,
because thread pools do not inherit the caller's context. Finished spans are written as JSON
lines (no trace backend is run locally); the request log stores each request's trace_id.
"""

import json
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

_tracer: trace.Tracer = trace.NoOpTracer()
_provider: TracerProvider | None = None


class JsonlSpanExporter(SpanExporter):
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            lines = []
            for s in spans:
                ctx = s.get_span_context()
                lines.append(
                    json.dumps(
                        {
                            "trace_id": format(ctx.trace_id, "032x"),
                            "span_id": format(ctx.span_id, "016x"),
                            "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                            "name": s.name,
                            "start_ns": s.start_time,
                            "duration_ms": round((s.end_time - s.start_time) / 1e6, 3),
                            "status": s.status.status_code.name,
                            "attributes": dict(s.attributes or {}),
                        },
                        sort_keys=True,
                    )
                )
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE


def setup(path: Path | None) -> None:
    """Start exporting spans to `path` (None: tracing off, spans are no-ops)."""
    global _tracer, _provider
    shutdown()
    if path is None:
        return
    _provider = TracerProvider(resource=Resource.create({"service.name": "product-search"}))
    _provider.add_span_processor(BatchSpanProcessor(JsonlSpanExporter(path)))
    _tracer = _provider.get_tracer("search")


def shutdown() -> None:
    global _tracer, _provider
    if _provider is not None:
        _provider.shutdown()  # flushes pending spans
    _provider, _tracer = None, trace.NoOpTracer()


@contextmanager
def span(name: str, **attributes):
    with _tracer.start_as_current_span(name, attributes=attributes) as s:
        yield s


def bind(fn: Callable) -> Callable:
    """Run `fn` in another thread under the caller's current span."""
    ctx = otel_context.get_current()

    def run(*args, **kwargs):
        token = otel_context.attach(ctx)
        try:
            return fn(*args, **kwargs)
        finally:
            otel_context.detach(token)

    return run


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None
