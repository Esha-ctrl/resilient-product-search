"""Train the LightGBM LambdaMART reranker on train-split queries only.

- Train fold: `ltr_queries.fold = 'train'`; early stopping on fold 'valid'. Both are from the
  ESCI train split. Test queries are never used for training or tuning.
- Candidates per query: its judged products (as in the official Task 1 setup).
- Objective: LambdaRank with label_gain = official KDD Cup gains, so the model optimises the
  same NDCG@10 that is reported.
"""

import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import psycopg

from search.config import Settings
from search.embed.onnx_models import BiEncoder
from search.query.parse import QueryParser
from search.rank.features import FEATURE_NAMES, compute_features
from search.rank.ltr import LABEL_GRADES, label_gain
from search.retrieve import vector

log = logging.getLogger(__name__)

# (query text, candidate ids) -> {product_id: cosine}; lets callers supply cosines from
# any embedding source (the database table by default, or an in-memory model in phase 4).
CosineFn = Callable[[str, list[str]], dict[str, float]]


@dataclass
class Dataset:
    x: np.ndarray
    y: np.ndarray
    groups: list[int]
    query_ids: list[int]


def load_fold(conn: psycopg.Connection, fold: str) -> dict[int, tuple[str, dict[str, str]]]:
    rows = conn.execute(
        """
        SELECT l.query_id, q.query, j.product_id, j.esci_label
        FROM ltr_queries l
        JOIN queries q USING (query_id)
        JOIN judgements j USING (query_id)
        JOIN products p USING (product_id)
        WHERE l.fold = %s
        ORDER BY l.query_id, j.product_id
        """,
        [fold],
    ).fetchall()
    out: dict[int, tuple[str, dict[str, str]]] = {}
    for qid, query, pid, label in rows:
        out.setdefault(qid, (query, {}))[1][pid] = label
    return out


def build_dataset(
    conn: psycopg.Connection,
    settings: Settings,
    parser: QueryParser,
    fold: str,
    cosine_fn: CosineFn | None = None,
) -> Dataset:
    xs, ys, groups, qids = [], [], [], []
    for qid, (query, judged) in load_fold(conn, fold).items():
        cands = sorted(judged)
        p = parser.parse(query)
        cos = cosine_fn(query, cands) if cosine_fn is not None else None
        xs.append(compute_features(conn, p, cands, settings.search, cos))
        ys.append(np.array([LABEL_GRADES[judged[c]] for c in cands]))
        groups.append(len(cands))
        qids.append(qid)
    return Dataset(np.vstack(xs), np.concatenate(ys), groups, qids)


def params(settings: Settings) -> dict:
    r = settings.rank
    return {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [settings.eval.ndcg_k],
        "label_gain": label_gain(settings.eval.gains),
        "lambdarank_truncation_level": r.lambdarank_truncation_level,
        "learning_rate": r.learning_rate,
        "num_leaves": r.num_leaves,
        "min_data_in_leaf": r.min_data_in_leaf,
        "seed": r.seed,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": r.num_threads,
        "verbosity": -1,
    }


def train(
    conn: psycopg.Connection,
    settings: Settings,
    encoder: BiEncoder | None = None,
    emb: dict | None = None,
    cosine_fn: CosineFn | None = None,
    embedding_version: str | None = None,
) -> dict:
    """Train on train-split queries. With an encoder + active embedding version, the model
    also uses the `cosine` feature (ADR 0005); otherwise it uses the phase 2 features.
    `cosine_fn` + `embedding_version` replace the database cosines with another source."""
    t0 = time.perf_counter()
    s = settings.search
    parser = QueryParser.from_db(
        conn, spelling=s.spelling_enabled, min_token_len=s.spelling_min_token_len
    )
    if cosine_fn is None and emb and encoder:
        table = emb["table"]
        embedding_version = emb["version"]

        def cosine_fn(query: str, cands: list[str]) -> dict[str, float]:
            return vector.cosine_for(conn, table, encoder.encode([query])[0], cands)

    names = list(FEATURE_NAMES) if cosine_fn else [n for n in FEATURE_NAMES if n != "cosine"]
    cols = [FEATURE_NAMES.index(n) for n in names]
    train_ds = build_dataset(conn, settings, parser, "train", cosine_fn)
    valid_ds = build_dataset(conn, settings, parser, "valid", cosine_fn)
    train_ds.x, valid_ds.x = train_ds.x[:, cols], valid_ds.x[:, cols]
    t_features = time.perf_counter() - t0
    log.info(
        "features: train %s (%d queries), valid %s (%d queries) in %.1fs",
        train_ds.x.shape,
        len(train_ds.groups),
        valid_ds.x.shape,
        len(valid_ds.groups),
        t_features,
    )

    p = params(settings)
    dtrain = lgb.Dataset(
        train_ds.x,
        train_ds.y,
        group=train_ds.groups,
        feature_name=names,
        free_raw_data=False,
    )
    dvalid = lgb.Dataset(valid_ds.x, valid_ds.y, group=valid_ds.groups, reference=dtrain)
    evals: dict = {}
    t1 = time.perf_counter()
    booster = lgb.train(
        p,
        dtrain,
        num_boost_round=settings.rank.max_rounds,
        valid_sets=[dvalid],
        valid_names=["valid"],
        callbacks=[
            lgb.early_stopping(settings.rank.early_stopping_rounds, verbose=False),
            lgb.record_evaluation(evals),
        ],
    )
    t_train = time.perf_counter() - t1

    model_text = booster.model_to_string(num_iteration=booster.best_iteration)
    version = "ltr-" + hashlib.sha256(model_text.encode()).hexdigest()[:12]
    key = f"ndcg@{settings.eval.ndcg_k}"
    importance = {
        name: {"gain": round(float(g), 4), "splits": int(sp)}
        for name, g, sp in zip(
            names,
            booster.feature_importance("gain", iteration=booster.best_iteration),
            booster.feature_importance("split", iteration=booster.best_iteration),
            strict=True,
        )
    }
    meta = {
        "version": version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "feature_names": names,
        "embedding_version": embedding_version if cosine_fn else None,
        "params": p,
        "best_iteration": booster.best_iteration,
        f"valid_{key}": round(evals["valid"][key][booster.best_iteration - 1], 4),
        "n_train_queries": len(train_ds.groups),
        "n_train_pairs": int(train_ds.x.shape[0]),
        "n_valid_queries": len(valid_ds.groups),
        "n_valid_pairs": int(valid_ds.x.shape[0]),
        "label_distribution_train": {
            label: int((train_ds.y == g).sum()) for label, g in LABEL_GRADES.items()
        },
        "feature_seconds": round(t_features, 1),
        "train_seconds": round(t_train, 1),
        "feature_importance": importance,
    }

    out = settings.rank.model_dir / version
    out.mkdir(parents=True, exist_ok=True)
    # newline="\n": on Windows, text mode would write CRLF, which LightGBM cannot parse.
    (out / "model.txt").write_text(model_text, encoding="utf-8", newline="\n")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _log_mlflow(settings, meta, out)
    return meta


def _log_mlflow(settings: Settings, meta: dict, model_path) -> None:
    import mlflow

    r = settings.rank
    r.mlflow_artifacts.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(r.mlflow_tracking_uri)
    name = "ltr-lambdamart"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=r.mlflow_artifacts.as_uri())
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name=meta["version"]):
        mlflow.log_params({k: str(v) for k, v in meta["params"].items()})
        mlflow.log_params(
            {k: meta[k] for k in ("n_train_queries", "n_valid_queries", "best_iteration")}
        )
        mlflow.log_metrics(
            {k.replace("@", "_at_"): v for k, v in meta.items() if k.startswith("valid_")}
            | {"feature_seconds": meta["feature_seconds"], "train_seconds": meta["train_seconds"]}
        )
        mlflow.set_tag("model_version", meta["version"])
        mlflow.log_artifacts(str(model_path), artifact_path="model")
