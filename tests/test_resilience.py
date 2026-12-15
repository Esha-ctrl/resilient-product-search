"""Circuit breaker state machine and the last-good response cache (phase 5)."""

from search.resilience import CircuitBreaker, ResponseCache


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_breaker_opens_after_consecutive_failures_only():
    b = CircuitBreaker("x", failures=3, reset_s=10, clock=Clock())
    b.record_failure(), b.record_failure(), b.record_success()  # success resets the count
    b.record_failure(), b.record_failure()
    assert b.state == "closed" and b.allow()
    b.record_failure()
    assert b.state == "open" and not b.allow()


def test_breaker_half_open_allows_one_trial_then_closes_on_success():
    clock = Clock()
    b = CircuitBreaker("x", failures=1, reset_s=10, clock=clock)
    b.record_failure()
    clock.t = 9.9
    assert not b.allow()
    clock.t = 10.0
    assert b.state == "half_open"
    assert b.allow()  # the single trial
    assert not b.allow()  # no second concurrent trial
    b.record_success()
    assert b.state == "closed" and b.allow()


def test_breaker_failed_trial_opens_again_for_a_full_period():
    clock = Clock()
    b = CircuitBreaker("x", failures=1, reset_s=10, clock=clock)
    b.record_failure()
    clock.t = 10.0
    assert b.allow()
    b.record_failure()
    assert b.state == "open"
    clock.t = 19.9
    assert not b.allow()
    clock.t = 20.0
    assert b.allow()


def test_cache_is_bounded_lru():
    c = ResponseCache(max_entries=2)
    c.put("a", 1), c.put("b", 2)
    assert c.get("a") == 1  # "a" is now most recent
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    assert len(c) == 2
    off = ResponseCache(max_entries=0)
    off.put("a", 1)
    assert off.get("a") is None
