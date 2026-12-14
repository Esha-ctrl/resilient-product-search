# ADR 0001: Technology stack and phase 0 pre-flight findings

- Status: accepted
- Date: 2026-12-14
- Phase: 0 (pre-flight)

## Context

The project brief (`CLAUDE.md`, section 4) fixes a deliberately small stack: one
database (PostgreSQL via the ParadeDB image, with `pg_search` for BM25 and
`pgvector` for vectors), Redis only as a cache, and no LLM in the request path.
Some of its assumptions had not been checked. Phase 0 checks them against the
current vendor docs before any code is written.

## Pre-flight findings (checked 2026-12-14)

### 1. Does `pg_search` require `pgvector`? **No.**

| Evidence | Source |
|---|---|
| `pg_search.control` at tag `v0.28.0` has no `requires` line (only `comment`, `default_version`, `module_pathname`, `relocatable`, `superuser`, `schema = paradedb`) | https://github.com/paradedb/paradedb/blob/v0.28.0/pg_search/pg_search.control |
| The Debian/RPM packaging metadata depends only on Postgres and openblas | https://github.com/paradedb/paradedb/blob/main/pg_search/Cargo.toml |
| Release notes for v0.27.2: "add native pdb.vector and make pgvector optional" | https://github.com/paradedb/paradedb/releases |
| Docs: "ParadeDB includes `pdb.vector`; pgvector can be installed separately if needed" | https://www.paradedb.com/docs/start/install.md |

**pgvector is still bundled in the image.** The pg18 and pg19 Dockerfiles install
`pgvector 0.8.7` from the PGDG archive
(https://github.com/paradedb/paradedb/blob/main/docker/Dockerfile.paradedb-18).
So the plan to use `pgvector` (`halfvec` + HNSW) in phase 3 still works.
ParadeDB's native `pdb.vector` is a possible alternative. It is not adopted
without a measured reason (principle 1).

### 2. Which image to pin

- Latest ParadeDB release: **v0.28.0**, published 2026-12-08 (GitHub API `releases/latest`).
- Supported Postgres majors: 15 to 19. `latest` points to PG 19.
- Tag pattern: `X.Y.Z-pgNN` (also `vX.Y.Z-pgNN`, `NN-vX.Y.Z`, `latest-pgNN`).
- Digests below were read from the registry with `docker buildx imagetools inspect`
  on 2026-12-14. They are multi-arch index digests:

| Tag | Digest |
|---|---|
| `paradedb/paradedb:0.28.0-pg18` (**chosen**) | `sha256:1dd713d6ea329e63ff60cff28c910162909aa59b4fc233b074bfeabd850fbf4c` |
| `paradedb/paradedb:0.28.0-pg19` | `sha256:f2be2be490b2d1992c455d2c493c00b760e145f53873cb12f8405a67764266eb` |

**Decision:** pin `paradedb/paradedb:0.28.0-pg18@sha256:1dd713d6ea329e63ff60cff28c910162909aa59b4fc233b074bfeabd850fbf4c`.
PostgreSQL 18 has been generally available for over a year. PostgreSQL 19 is the
newest major and gives this project nothing it needs. The ParadeDB version is the
same either way. Moving to PG 19 later is a reviewed change to one line.

### 3. Image user and configuration

- The ParadeDB Dockerfile has no `USER` directive. It uses the upstream `postgres`
  entrypoint, which starts as root and then drops to the `postgres` user to run the
  server. The database process therefore does not run as root. The entrypoint
  does start as root. This is the standard behaviour of the official Postgres image.
- Configuration uses the standard Postgres variables: `POSTGRES_PASSWORD`,
  `POSTGRES_USER`, `POSTGRES_DB`. The docs examples use weak passwords such as
  `password`. We never do that: passwords are generated into the git-ignored `.env`
  (section 11).
- Source: https://www.paradedb.com/docs/start/install.md

### 4. BM25 syntax has changed in recent releases

- Current form: `CREATE INDEX ... ON t USING paradedb (id, title, ...)`.
  The `key_field` option is deprecated ("Omit the deprecated `key_field` option").
  Many blog posts and older examples still show `USING bm25 ... WITH (key_field=...)`.
  Source: https://www.paradedb.com/docs/reference/indexing/create-index.md
- Per-field boosting at query time: `'shoes'::pdb.boost(2)` (range -2048 to 2048).
  Also `::pdb.const(N)` and `::pdb.fuzzy(N)`. This covers the planned field weights
  (title > brand > bullet points > description).
  Source: https://www.paradedb.com/docs/reference/full-text/relevance-tuning.md

### 5. Licence

`pg_search` / ParadeDB Community is **AGPL-3.0**. ParadeDB Enterprise is commercial.
Source: https://github.com/paradedb/paradedb (README). This is fine for an
open-source portfolio project and will be stated in the README.

### 6. Is `pg_search` available on Neon? **No.**

- The Neon extensions table lists `pg_search` as unavailable on every Postgres
  version (14 to 19): "**Unavailable.** For full text search, see Lakebase Search."
  Also: "The `pg_search` library is **unavailable**. Do not add it."
  Source: https://neon.com/docs/extensions/pg-extensions (page last updated 2026-12-11).
  The page gives no removal date.
- Neon's replacement is its own "Lakebase Search" (`lakebase_text` with a
  `lakebase_bm25` index). We do not adopt it. It would add a second BM25 dialect that
  works only on Neon, and the local stack could not reproduce it.
- `pgvector` 0.8.7 is available on Neon on all plans, Postgres 14 to 19.
- Neon Free plan (https://neon.com/pricing, last updated 2026-12-08): 1 GB storage
  per project (writes blocked above that), 100 CU-hours per project per month,
  scale-to-zero after 5 minutes (always on for Free), 5 GB egress per project,
  no credit card needed.

**Consequence for the optional demo:** the plan in section 9 stands. The demo uses
in-process Python BM25 over the 100K subset, and Neon is used only for catalog and
`pgvector`. There is no longer a "`pg_search` on Neon" bonus.

## Decision: the stack

The stack in `CLAUDE.md` section 4 is confirmed, with the pinned image above.

Explicitly **not** used:

| Tool | Why not |
|---|---|
| LangGraph, LiteLLM | No agents and no LLM calls while serving a search (principle 3). |
| Langfuse, Opik | They are LLM-tracing tools. Search stages are traced with OpenTelemetry. |
| OpenSearch / Elasticsearch | `pg_search` gives BM25 inside Postgres: one database instead of two, with transactional consistency between catalog and index. |
| Kubernetes, Kafka, Dagster | Not needed at this scale (100K to 1M products, one machine). Plain scheduled Python jobs are enough. |
| Neon Lakebase Search | Neon-only BM25 dialect. The local stack could not reproduce it (finding 6). |
| ParadeDB `pdb.vector` (for now) | `pgvector` is bundled, well known and portable to Neon. Revisit only with a measured reason. |

## Consequences

- Phase 1 `docker-compose.yml` uses the pinned tag + digest above and `USING paradedb` index syntax.
- `CREATE EXTENSION vector` is a separate, explicit step when phase 3 starts. It is not implied by `pg_search`.
- Any public demo cannot use `pg_search`. The BM25 implementation in `scratch/bm25.py` (phase 6) or an approved library must reach parity with the local `pg_search` rankings. That agreement will be measured, not assumed.
- Re-check this ADR when upgrading ParadeDB. The BM25 syntax changed within the last few releases.

## Not verified

- The pgvector version pinned in the pg15/16/17 Dockerfiles (pg18 and pg19 were checked; we use pg18).
- When and why Neon removed `pg_search`.

## Update 2026-12-14 (phase 1 start)

- Verified: the pinned image starts (PostgreSQL 18.7), `pg_search` 0.28.0 loads, and
  `shared_preload_libraries = pg_search,pg_cron,pg_stat_statements`.
- The image's init script **already creates the `vector` extension (0.8.7)** in the default
  database. `pg_search` still does not depend on it.
- Verified: `USING paradedb` index syntax, `|||` / `&&&` match operators, `pdb.score()`,
  `::pdb.boost(1.5)` (decimal factors work) and `::pdb.const(0)` all work, including with bind
  parameters.
