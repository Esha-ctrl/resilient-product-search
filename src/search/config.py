"""All configuration in one place (docs/principles.md).

Secrets come from the git-ignored `.env`. Everything that affects results (dataset commit,
subset size, seeds, field boosts, gains) is pinned here so a run can be reproduced.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class DatasetFile(BaseModel):
    name: str
    sha256: str
    size: int


class DatasetConfig(BaseModel):
    """ESCI, pinned to a commit; checksums are the Git LFS oids at that commit."""

    repo: str = "amazon-science/esci-data"
    commit: str = "7916cdf6ab75a462e77f20ab40428a10923998d5"
    raw_dir: Path = ROOT / "data" / "raw"
    examples: DatasetFile = DatasetFile(
        name="shopping_queries_dataset_examples.parquet",
        sha256="4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a",
        size=51286808,
    )
    products: DatasetFile = DatasetFile(
        name="shopping_queries_dataset_products.parquet",
        sha256="25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265",
        size=1108857465,
    )
    locale: str = "us"

    def url(self, f: DatasetFile) -> str:
        return (
            f"https://media.githubusercontent.com/media/{self.repo}/{self.commit}"
            f"/shopping_queries_dataset/{f.name}"
        )


class SubsetConfig(BaseModel):
    """How the product subset is built (ADR 0002)."""

    size: int = 150_000  # raised from 100K in phase 2 to hold LTR training products (ADR 0004)
    n_eval_queries: int = 2_000  # fixed random sample of test queries used for evaluation
    n_golden_queries: int = 200  # subset of the eval queries, used by the CI gate
    n_train_queries: int = 2_500  # train-split queries for LTR training
    n_valid_queries: int = 500  # train-split queries for LTR early stopping (never test)
    seed: int = 42


class SearchConfig(BaseModel):
    # Field boosts: title > brand > bullet points > description (ADR 0003).
    # Chosen a priori, not tuned on test data. Phase 2 learns field weights with LTR.
    boost_title: float = 3.0
    boost_brand: float = 2.0
    boost_bullet_point: float = 1.5
    boost_description: float = 1.0
    default_k: int = 20
    max_k: int = 100
    statement_timeout_ms: int = 2_000
    # Query parsing. spelling_enabled is decided by measurement (reports/phase1_baseline).
    spelling_enabled: bool = True
    spelling_min_token_len: int = 4
    spelling_min_term_freq: int = 3
    brand_min_products: int = 5


class ResilienceConfig(BaseModel):
    """Fallbacks beyond per-stage timeouts (phase 5, src/search/resilience.py)."""

    # LTR time budget. The whole served pipeline measured p95 212 ms at depth 0
    # (reports/phase3_latency/), so 500 ms is only exceeded when something is wrong.
    ltr_timeout_ms: int = 500
    # Circuit breaker per stage (vector, LTR, cross-encoder): open after this many consecutive
    # failures or timeouts, retry one request after reset_s seconds.
    breaker_failures: int = 5
    breaker_reset_s: float = 30.0
    # Last healthy response per query, served only when Postgres fails (0 disables it).
    cache_entries: int = 10_000
    # Postgres connection attempt limit, so a hung database cannot block a request.
    connect_timeout_s: int = 2


class ServeConfig(BaseModel):
    # One JSON line per request, for debugging and exact replay (src/search/serve/request_log.py).
    # None disables the log.
    request_log_path: Path | None = ROOT / "data" / "logs" / "requests.jsonl"
    # How often the API checks the serving-bundle pointer (src/search/bundle.py); 0 disables.
    bundle_poll_s: float = 5.0
    # Shadow scoring of a candidate bundle (src/search/bundle.py): comparisons are logged here.
    shadow_log_path: Path | None = ROOT / "data" / "logs" / "shadow.jsonl"
    shadow_max_in_flight: int = 4  # beyond this, shadow work is dropped, never queued
    # OpenTelemetry spans, one JSON line each (src/search/observability/tracing.py); None: off.
    trace_log_path: Path | None = ROOT / "data" / "logs" / "traces.jsonl"


class ModelSpec(BaseModel):
    repo: str
    revision: str  # Hugging Face commit hash: never a branch or tag
    name: str  # short name used in versions and paths


class EmbedConfig(BaseModel):
    """Bi-encoder retrieval, hybrid fusion and cross-encoder rerank (ADR 0005)."""

    bi_encoder: ModelSpec = ModelSpec(
        repo="sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        name="minilm-l6",
    )
    cross_encoder: ModelSpec = ModelSpec(
        repo="cross-encoder/ms-marco-MiniLM-L6-v2",
        revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
        name="msmarco-minilm-l6",
    )
    hf_dir: Path = ROOT / "models" / "hf"  # pinned safetensors downloads (embed group only)
    onnx_dir: Path = ROOT / "models" / "onnx"  # project-built ONNX exports, used for serving
    doc_text_version: str = "t1"  # bump when doc_text() changes -> new embedding version
    dims: int = 384
    doc_max_tokens: int = 128
    query_max_tokens: int = 32
    ce_max_tokens: int = 128
    batch_size: int = 64
    onnx_threads: int = 4  # per serving session (query encoder, cross-encoder)
    batch_threads: int = 8  # catalog backfill job
    cache_dir: Path = ROOT / "data" / "embeddings"  # exported embeddings (CI restores these)
    # HNSW (pgvector). ef_search is fixed for determinism (docs/principles.md §1.6).
    hnsw_m: int = 16
    hnsw_ef_construction: int = 64
    hnsw_ef_search: int = 100
    vector_k: int = 100  # vector candidates per query
    vector_timeout_ms: int = 1000  # query encoding + ANN; on timeout serve BM25 only
    rrf_k: int = 60  # reciprocal rank fusion constant
    # Cross-encoder rerank depth served online (0 = off). Chosen from the latency/quality curve.
    ce_depth: int = 0
    ce_timeout_ms: int = 300

    def embedding_version(self) -> str:
        b = self.bi_encoder
        return f"{b.name}-{b.revision[:8]}-{self.doc_text_version}"


class RankConfig(BaseModel):
    """LightGBM LambdaMART reranker (ADR 0004)."""

    enabled: bool = True  # serve LTR on top of BM25; falls back to BM25 order if unavailable
    rerank_depth: int = 100  # BM25 candidates reranked per query
    model_dir: Path = ROOT / "models" / "ltr"
    mlflow_tracking_uri: str = f"sqlite:///{(ROOT / 'data' / 'mlflow.db').as_posix()}"
    mlflow_artifacts: Path = ROOT / "data" / "mlflow-artifacts"
    # Training. Deterministic: fixed seed, deterministic=True, fixed thread count, no bagging.
    seed: int = 42
    num_threads: int = 4
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_data_in_leaf: int = 50
    max_rounds: int = 2_000
    early_stopping_rounds: int = 100
    lambdarank_truncation_level: int = 20


class FeedbackConfig(BaseModel):
    """Simulated clicks (phase 4). There are no real users: every click is simulated with a
    position-based click model (PBM) and must be labelled as simulated wherever it is used."""

    # Examination probability at rank r (1-based): (1 / r) ** eta (Joachims et al., WSDM 2017).
    eta: float = 1.0
    # P(click | examined, label). Graded by ESCI label; small non-zero noise for I.
    attractiveness: dict[str, float] = Field(
        default_factory=lambda: {"E": 0.9, "S": 0.5, "C": 0.15, "I": 0.05}
    )
    sessions_per_query: int = 10
    shown: int = 10  # results per impression
    seed: int = 42
    data_dir: Path = ROOT / "data" / "feedback"


class EvalConfig(BaseModel):
    # Official KDD Cup 2022 Task 1 gains (esci-data ranking/prepare_trec_eval_files.py,
    # trec_eval -m 'ndcg.1=0,2=0.01,3=0.1,4=1').
    gains: dict[str, float] = Field(
        default_factory=lambda: {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
    )
    ndcg_k: int = 10
    recall_k: int = 100
    reports_dir: Path = ROOT / "reports"
    # CI gate: fail if golden-set NDCG@10 drops more than this vs the accepted run.
    gate_max_drop: float = 0.01


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    postgres_user: str = "search"
    postgres_password: SecretStr = SecretStr("")
    postgres_db: str = "search"
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    # Offline LLM judge only (never used while serving). Empty: the SDK falls back to the
    # `ant auth login` profile.
    anthropic_api_key: SecretStr | None = None
    # Needed only when the API key is not scoped to a workspace (sent as a request header).
    anthropic_workspace_id: str | None = None

    dataset: DatasetConfig = DatasetConfig()
    subset: SubsetConfig = SubsetConfig()
    search: SearchConfig = SearchConfig()
    embed: EmbedConfig = EmbedConfig()
    rank: RankConfig = RankConfig()
    feedback: FeedbackConfig = FeedbackConfig()
    resilience: ResilienceConfig = ResilienceConfig()
    serve: ServeConfig = ServeConfig()
    eval: EvalConfig = EvalConfig()

    def conninfo(self) -> str:
        from psycopg.conninfo import make_conninfo

        return make_conninfo(
            host=self.postgres_host,
            port=self.postgres_port,
            user=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            dbname=self.postgres_db,
            application_name="resilient-product-search",
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
