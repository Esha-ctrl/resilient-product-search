"""Request log and replay (phase 5, docs/principles.md §1.6).

Every served request is appended as one JSON line with everything needed to reproduce it:
query and parameters, serving versions (BM25 index build, embedding version, HNSW index
build, LTR model), search settings, fallbacks, timings, and the result IDs with scores.

Replay re-sends logged requests to a running app and compares results exactly (IDs, order,
scores). It only replays what can be reproduced:
- requests that were degraded when served are skipped (their failure was transient);
- requests logged under other versions or settings are reported as `version_mismatch`.
"""

import json
import logging
import threading
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)


class RequestLog:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        """Append one record. Never raises: logging must not fail a search."""
        if self.path is None:
            return
        try:
            line = json.dumps(record, ensure_ascii=False, sort_keys=True)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            log.exception("could not write the request log")


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def replay(
    records: Iterable[dict],
    send: Callable[[dict], dict],
    versions: dict,
    search_params: dict,
) -> list[dict]:
    """Replay records through `send(params) -> response body`; one outcome per record."""
    outcomes = []
    for r in records:
        out = {"request_id": r["request_id"], "query": r["query"]}
        if r["status"] != 200 or r["degraded"]:
            out["outcome"] = "skipped_degraded"
        elif r["versions"] != versions or r["search_params"] != search_params:
            out["outcome"] = "version_mismatch"
            out["detail"] = {
                k: {"logged": r["versions"].get(k), "now": versions.get(k)}
                for k in versions
                if r["versions"].get(k) != versions.get(k)
            } or "search_params differ"
        else:
            got = [[x["product_id"], x["score"]] for x in send(r["params"])["results"]]
            if got == r["results"]:
                out["outcome"] = "match"
            else:
                first = next(
                    (i for i, (a, b) in enumerate(zip(got, r["results"], strict=False)) if a != b),
                    min(len(got), len(r["results"])),
                )
                out["outcome"] = "mismatch"
                out["detail"] = {"first_difference_at_rank": first + 1}
        outcomes.append(out)
    return outcomes
