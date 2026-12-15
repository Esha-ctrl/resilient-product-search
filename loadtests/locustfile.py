"""Locust scenario for the search API (phase 5): users send golden-set queries back to back
(closed loop, no think time), so N users means N requests in flight.

Run through jobs/load_test.py, which starts the API, steps the user count and writes the
report. Standalone: uv run locust -f loadtests/locustfile.py --host http://127.0.0.1:8000
Queries come from the JSON file in SEARCH_LOADTEST_QUERIES, else from the database.
"""

import itertools
import json
import os
import threading

from locust import HttpUser, constant, task


def _queries() -> list[str]:
    path = os.environ.get("SEARCH_LOADTEST_QUERIES")
    if path:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    from search.db import connect
    from search.eval.run import load_eval_set

    with connect(autocommit=True) as conn:
        return [q.query for q in load_eval_set(conn, golden_only=True)]


QUERIES = _queries()
_next = itertools.cycle(range(len(QUERIES)))
_lock = threading.Lock()


class SearchUser(HttpUser):
    wait_time = constant(0)

    @task
    def search(self) -> None:
        with _lock:
            q = QUERIES[next(_next)]
        with self.client.get(
            "/search", params={"q": q, "k": 10}, name="/search", catch_response=True
        ) as r:
            if r.status_code != 200:
                r.failure(f"HTTP {r.status_code}")
            elif r.json().get("degraded"):
                r.success()  # degraded is a valid answer; counted server-side by fallback
