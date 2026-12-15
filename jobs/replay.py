"""Replay logged search requests against the current system and compare results exactly.

  uv run python jobs/replay.py                       # every request in the log
  uv run python jobs/replay.py --last 50
  uv run python jobs/replay.py --request-id <id>     # one request from a bug report

Runs the API in-process (same code and settings as serving) and does not log the replays.
Exit code 1 if any replayable request returns different results (IDs, order or scores).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient

from search.config import get_settings
from search.serve.app import app
from search.serve.request_log import RequestLog, read, replay

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, default=get_settings().serve.request_log_path)
    ap.add_argument("--last", type=int, default=None)
    ap.add_argument("--request-id", default=None)
    args = ap.parse_args()

    records = read(args.log)
    if args.request_id:
        records = [r for r in records if r["request_id"] == args.request_id]
    elif args.last:
        records = records[-args.last :]
    with TestClient(app) as client:
        state = client.app.state.search
        state.request_log = RequestLog(None)

        def send(params: dict) -> dict:
            query = {k: v for k, v in params.items() if v is not None}
            return client.get("/search", params=query).json()

        outcomes = replay(records, send, state.versions(), state.search_params())
    counts = Counter(o["outcome"] for o in outcomes)
    print(json.dumps({"replayed": len(outcomes), **counts}, indent=1))
    for o in outcomes:
        if o["outcome"] in ("mismatch", "version_mismatch"):
            print(json.dumps(o, ensure_ascii=False))
    raise SystemExit(1 if counts["mismatch"] else 0)
