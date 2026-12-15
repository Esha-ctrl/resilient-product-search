"""Request log and replay comparison (phase 5). No database needed."""

from search.serve.request_log import RequestLog, read, replay

VERSIONS = {"index_build_id": "b1", "embedding_version": "e1", "ltr_model": "l1"}
PARAMS = {"ef_search": 100}


def record(rid, results, degraded=False, status=200, versions=VERSIONS):
    return {
        "request_id": rid,
        "query": "red shoe",
        "params": {"q": "red shoe", "k": 2},
        "status": status,
        "degraded": degraded,
        "versions": versions,
        "search_params": PARAMS,
        "results": results,
    }


def test_log_appends_json_lines_and_never_raises(tmp_path):
    path = tmp_path / "logs" / "requests.jsonl"
    log = RequestLog(path)
    log.write({"request_id": "a"})
    log.write({"request_id": "b"})
    assert [r["request_id"] for r in read(path)] == ["a", "b"]
    RequestLog(tmp_path).write({"x": 1})  # a directory, not a file: logged, not raised
    RequestLog(None).write({"x": 1})  # disabled


def test_replay_outcomes():
    served = [["p1", 0.9], ["p2", 0.5]]

    def send(params):
        return {"results": [{"product_id": p, "score": s} for p, s in served]}

    outcomes = replay(
        [
            record("same", served),
            record("changed", [["p1", 0.9], ["p3", 0.4]]),
            record("degraded", served, degraded=True),
            record("old", served, versions={**VERSIONS, "ltr_model": "l0"}),
        ],
        send,
        VERSIONS,
        PARAMS,
    )
    by_id = {o["request_id"]: o for o in outcomes}
    assert by_id["same"]["outcome"] == "match"
    assert by_id["changed"]["outcome"] == "mismatch"
    assert by_id["changed"]["detail"] == {"first_difference_at_rank": 2}
    assert by_id["degraded"]["outcome"] == "skipped_degraded"
    assert by_id["old"]["outcome"] == "version_mismatch"
    assert by_id["old"]["detail"] == {"ltr_model": {"logged": "l0", "now": "l1"}}
