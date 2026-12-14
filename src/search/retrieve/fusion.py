"""Reciprocal rank fusion (Cormack et al., 2009): score(d) = sum over lists of 1 / (k + rank).

Uses ranks only, so BM25 scores and cosine similarities never need to be put on one scale.
Ties are broken by product_id (determinism).
"""

from collections.abc import Sequence


def rrf(ranked_lists: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, pid in enumerate(ranked, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(((p, round(s, 9)) for p, s in scores.items()), key=lambda t: (-t[1], t[0]))
