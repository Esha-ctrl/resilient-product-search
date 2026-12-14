"""Offline relevance metrics.

NDCG uses linear gains with a log2 discount, like trec_eval's `ndcg` with the official
KDD Cup gains. Ideal DCG is computed from all judged products of the query.
Metrics that are undefined for a query (e.g. no Exact product) return None and are excluded
from averages; the number of included queries is always reported.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np

Judgements = Mapping[str, str]  # product_id -> ESCI label


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(
    ranked: Sequence[str], judged: Judgements, gains: Mapping[str, float], k: int
) -> float | None:
    ideal = dcg(sorted((gains[label] for label in judged.values()), reverse=True)[:k])
    if ideal == 0:
        return None
    actual = dcg([gains[judged[p]] if p in judged else 0.0 for p in ranked[:k]])
    return actual / ideal


def mrr_at_k(ranked: Sequence[str], judged: Judgements, k: int) -> float | None:
    """Reciprocal rank of the first Exact product within the top k."""
    if "E" not in judged.values():
        return None
    for i, p in enumerate(ranked[:k]):
        if judged.get(p) == "E":
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked: Sequence[str], judged: Judgements, k: int) -> float | None:
    """Share of the query's Exact products found in the top k."""
    exact = {p for p, label in judged.items() if label == "E"}
    if not exact:
        return None
    return len(exact.intersection(ranked[:k])) / len(exact)


def unjudged_rate_at_k(ranked: Sequence[str], judged: Judgements, k: int) -> float | None:
    """Share of returned top-k results with no ESCI label."""
    top = ranked[:k]
    if not top:
        return None
    return sum(1 for p in top if p not in judged) / len(top)


def mean(values: Sequence[float | None]) -> tuple[float | None, int]:
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals) if vals else None), len(vals)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        return None
    s = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(s)))
    return s[rank - 1]


def bootstrap_ci(
    deltas: Sequence[float], n_resamples: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI of the mean of paired per-query differences (seeded)."""
    if not deltas:
        return None, None
    d = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_resamples, len(d)))].mean(axis=1)
    alpha = (1 - level) / 2
    return round(float(np.quantile(means, alpha)), 4), round(
        float(np.quantile(means, 1 - alpha)), 4
    )


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa between two raters' labels on the same items."""
    if len(a) != len(b):
        raise ValueError("rater label lists differ in length")
    n = len(a)
    if n == 0:
        return None
    labels = sorted(set(a) | set(b))
    p_o = sum(x == y for x, y in zip(a, b, strict=True)) / n
    p_e = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if p_e == 1 else (p_o - p_e) / (1 - p_e)
