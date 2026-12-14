"""LightGBM LambdaMART reranker: load a versioned model and rerank candidates.

Models are stored in LightGBM's text format (no pickle) under models/ltr/<version>/,
and models/ltr/ACTIVE names the version in use (an alias switch).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import psycopg

from search.config import SearchConfig
from search.query.parse import ParsedQuery
from search.rank.features import FEATURE_NAMES, compute_features

# ESCI label -> integer relevance grade for LightGBM. The gains per grade are the official
# KDD Cup gains, passed to LightGBM as label_gain so LambdaRank optimises the same NDCG.
LABEL_GRADES = {"I": 0, "C": 1, "S": 2, "E": 3}


def label_gain(gains: dict[str, float]) -> list[float]:
    return [gains[label] for label, _ in sorted(LABEL_GRADES.items(), key=lambda kv: kv[1])]


@dataclass(frozen=True)
class LtrModel:
    version: str
    booster: lgb.Booster
    feature_names: tuple[str, ...]
    embedding_version: str | None = None  # set when the model uses the `cosine` feature

    @property
    def needs_cosine(self) -> bool:
        return "cosine" in self.feature_names

    def rank(
        self,
        conn: psycopg.Connection,
        p: ParsedQuery,
        candidates: list[str],
        cfg: SearchConfig,
        cosine: dict[str, float] | None = None,
    ) -> list[tuple[str, float]]:
        """Return (product_id, score) sorted by score desc, ties broken by product_id."""
        if not candidates:
            return []
        if self.needs_cosine and cosine is None:
            raise ValueError(f"model {self.version} needs cosine similarities")
        x = compute_features(conn, p, candidates, cfg, cosine)
        cols = [FEATURE_NAMES.index(n) for n in self.feature_names]
        scores = self.booster.predict(x[:, cols], num_threads=1)
        pairs = [(pid, round(float(s), 6)) for pid, s in zip(candidates, scores, strict=True)]
        return sorted(pairs, key=lambda t: (-t[1], t[0]))


def active_version(model_dir: Path) -> str | None:
    pointer = model_dir / "ACTIVE"
    return pointer.read_text(encoding="utf-8").strip() if pointer.exists() else None


def load_model(model_dir: Path, version: str | None = None) -> LtrModel:
    version = version or active_version(model_dir)
    if not version:
        raise FileNotFoundError(f"no active LTR model in {model_dir}")
    path = model_dir / version
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    unknown = set(meta["feature_names"]) - set(FEATURE_NAMES)
    if unknown:
        raise ValueError(f"model {version} uses unknown features: {sorted(unknown)}")
    return LtrModel(
        version,
        lgb.Booster(model_file=str(path / "model.txt")),
        tuple(meta["feature_names"]),
        meta.get("embedding_version"),
    )
