"""Serving bundle: the set of versions that must change together (phase 5).

The LTR model uses the bi-encoder cosine as a feature, so it only fits the embedding version
it was trained on, and query vectors must come from the encoder that produced the document
embeddings. Switching them separately would serve mixed versions for a while. A bundle names
all three, and one row (`build_meta['serving_bundle']`) points at the live bundle:

- `activate` validates the bundle and switches the pointer in one transaction, keeping the
  previous bundle for rollback;
- the API polls the pointer, loads the new bundle off the request path, then swaps it in;
  requests already running finish on the bundle they started with.

Before the first switch the bundle is derived from the older pointers
(`build_meta['active_embedding_version']` and `models/ltr/ACTIVE`).
"""

import json
from dataclasses import asdict, dataclass

import psycopg
from psycopg.types.json import Jsonb

from search.config import Settings

BUNDLE_KEY = "serving_bundle"


@dataclass(frozen=True)
class Bundle:
    embedding_version: str | None
    ltr_model: str | None
    encoder: str  # directory under settings.embed.onnx_dir

    def as_dict(self) -> dict:
        return asdict(self)


def current(conn: psycopg.Connection, settings: Settings) -> Bundle:
    from search.index.vectors import active_version
    from search.rank.ltr import active_version as active_ltr

    row = conn.execute("SELECT value FROM build_meta WHERE key = %s", [BUNDLE_KEY]).fetchone()
    if row:
        v = row[0]
        return Bundle(v["embedding_version"], v["ltr_model"], v["encoder"])
    emb = active_version(conn)
    return Bundle(
        emb["version"] if emb else None,
        active_ltr(settings.rank.model_dir),
        settings.embed.bi_encoder.name,
    )


def validate(conn: psycopg.Connection, settings: Settings, b: Bundle) -> None:
    """Raise ValueError unless every part exists and the parts fit together."""
    from search.embed.onnx_models import verify_manifest

    model = None
    if b.ltr_model is not None:
        meta_path = settings.rank.model_dir / b.ltr_model / "metadata.json"
        if not meta_path.exists():
            raise ValueError(f"LTR model {b.ltr_model} not found")
        model = json.loads(meta_path.read_text(encoding="utf-8"))
        if model.get("embedding_version") not in (None, b.embedding_version):
            raise ValueError(
                f"LTR model {b.ltr_model} was trained on embeddings "
                f"{model['embedding_version']}, bundle has {b.embedding_version}"
            )
    if b.embedding_version is None:
        if model and "cosine" in model["feature_names"]:
            raise ValueError(f"LTR model {b.ltr_model} needs an embedding version")
        return
    row = conn.execute(
        "SELECT status, model_repo, model_revision FROM embedding_versions WHERE version = %s",
        [b.embedding_version],
    ).fetchone()
    if row is None or row[0] != "ready":
        raise ValueError(f"embedding version {b.embedding_version} is not ready")
    manifest = verify_manifest(settings.embed.onnx_dir / b.encoder)  # checks sha256 too
    if (manifest["repo"], manifest["revision"]) != (row[1], row[2]):
        raise ValueError(
            f"encoder {b.encoder} is {manifest['repo']}@{manifest['revision'][:8]}, but "
            f"{b.embedding_version} was embedded with {row[1]}@{row[2][:8]}"
        )


def activate(conn: psycopg.Connection, settings: Settings, b: Bundle) -> Bundle:
    """Validate, then switch the live bundle atomically. Returns the previous bundle."""
    validate(conn, settings, b)
    with conn.transaction():
        # Lock the pointer row so two concurrent switches cannot interleave.
        conn.execute("SELECT 1 FROM build_meta WHERE key = %s FOR UPDATE", [BUNDLE_KEY])
        previous = current(conn, settings)
        conn.execute(
            "INSERT INTO build_meta (key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            [BUNDLE_KEY, Jsonb({**b.as_dict(), "previous": previous.as_dict()})],
        )
        if b.embedding_version is not None:  # keep the older pointer in step for batch jobs
            table = conn.execute(
                "SELECT table_name FROM embedding_versions WHERE version = %s",
                [b.embedding_version],
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO build_meta (key, value) VALUES ('active_embedding_version', %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                [Jsonb({"version": b.embedding_version, "table": table})],
            )
    if b.ltr_model is not None:  # offline jobs read this file; serving reads the bundle
        (settings.rank.model_dir / "ACTIVE").write_text(b.ltr_model + "\n", encoding="utf-8")
    return previous


def rollback(conn: psycopg.Connection, settings: Settings) -> Bundle:
    """Switch back to the bundle that was live before the last switch."""
    row = conn.execute("SELECT value FROM build_meta WHERE key = %s", [BUNDLE_KEY]).fetchone()
    if not row or not row[0].get("previous"):
        raise ValueError("no previous bundle to roll back to")
    p = row[0]["previous"]
    return activate(conn, settings, Bundle(p["embedding_version"], p["ltr_model"], p["encoder"]))


SHADOW_KEY = "shadow_bundle"


def set_shadow(conn: psycopg.Connection, settings: Settings, b: Bundle, sample_rate: float) -> None:
    """Score a share of live requests on bundle `b` too (off the request path, logged only)."""
    if not 0.0 < sample_rate <= 1.0:
        raise ValueError("sample_rate must be in (0, 1]")
    validate(conn, settings, b)
    conn.execute(
        "INSERT INTO build_meta (key, value) VALUES (%s, %s) "
        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
        [SHADOW_KEY, Jsonb({**b.as_dict(), "sample_rate": sample_rate})],
    )


def stop_shadow(conn: psycopg.Connection) -> None:
    conn.execute(
        "INSERT INTO build_meta (key, value) VALUES (%s, %s) "
        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
        [SHADOW_KEY, Jsonb({"sample_rate": 0.0})],
    )


def shadow(conn: psycopg.Connection, settings: Settings) -> tuple[Bundle, float] | None:
    row = conn.execute("SELECT value FROM build_meta WHERE key = %s", [SHADOW_KEY]).fetchone()
    if not row or not row[0].get("sample_rate"):
        return None
    v = row[0]
    return Bundle(v["embedding_version"], v["ltr_model"], v["encoder"]), float(v["sample_rate"])
