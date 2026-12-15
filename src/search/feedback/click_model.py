"""Position-based click model (PBM) and inverse propensity weighting. SIMULATED clicks only.

    P(click at rank r on product d) = P(examine r) * P(attractive | ESCI label of d)
    P(examine r) = (1 / r) ** eta

Attractiveness comes from ESCI labels, so clicks are a noisy, position-biased view of the
labels themselves (the circularity is controlled in phase 4 by also training on labels).
IPW: a click at rank r counts 1 / P(examine r), which makes the expected weighted clicks per
impression equal to the attractiveness, independent of position.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from search.config import FeedbackConfig


@dataclass(frozen=True)
class Event:
    query_id: int
    session: int
    product_id: str
    rank: int  # 1-based
    clicked: bool


def examination(rank: int, eta: float) -> float:
    return (1.0 / rank) ** eta


def simulate(
    ranking: list[str],
    labels: dict[str, str],
    query_id: int,
    cfg: FeedbackConfig,
    rng: np.random.Generator,
    sessions: int | None = None,
) -> list[Event]:
    """Impressions and clicks for `sessions` users who each see the top `cfg.shown`."""
    shown = ranking[: cfg.shown]
    exam = np.array([examination(r, cfg.eta) for r in range(1, len(shown) + 1)])
    attr = np.array([cfg.attractiveness[labels[p]] for p in shown])
    events = []
    for s in range(sessions or cfg.sessions_per_query):
        clicks = rng.random(len(shown)) < exam * attr
        events += [
            Event(query_id, s, p, r, bool(c))
            for r, (p, c) in enumerate(zip(shown, clicks, strict=True), 1)
        ]
    return events


def estimate(events: list[Event], eta: float, ipw: bool = True) -> dict[tuple[int, str], float]:
    """Per (query, product): clicks per impression, IPW-weighted unless ipw=False."""
    num: dict[tuple[int, str], float] = defaultdict(float)
    den: dict[tuple[int, str], int] = defaultdict(int)
    for e in events:
        key = (e.query_id, e.product_id)
        den[key] += 1
        if e.clicked:
            num[key] += 1.0 / examination(e.rank, eta) if ipw else 1.0
    return {k: num[k] / den[k] for k in den}
