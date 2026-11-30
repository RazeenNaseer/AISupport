# Student and Staff RAG Pipelines

Phase 3 implements two independently executable retrieval pipelines while sharing parsing, chunking, indexing, evaluation, and tracking code. Student data never enters a staff release, and staff data never enters a student release.

## Choose the correct execution mode

There are two supported execution modes, and they do not produce the same runtime result:

- The local `uv run` commands are useful for development and tests. They use PostgreSQL only when
  `AI_SUPPORT_DATABASE_URL` is set; otherwise the index exists only in memory for that process.
- The Docker Compose commands are the deployment workflow. They inherit the private PostgreSQL,
  MLflow, and shared artifact-volume configuration from the `api` service, so the running chatbot can
  use the resulting index.

Use the Compose workflow below when updating the database used by the Streamlit chatbot. PostgreSQL
is deliberately not published to the host, so running `uv run ai-support rag build` directly on the
Mac does not automatically update the Compose database.

## Rebuild a deployed RAG release with Docker Compose

RAG indexes are immutable releases. A build inserts a new release into PostgreSQL; it does not modify
or delete the previous release. The release ID is derived from the documents, chunks, and RAG
configuration. Do not rebuild unchanged inputs, because that produces the same release ID and the
repository correctly rejects the duplicate. Select the existing release instead.

When a source document changes:

1. Update its adjacent `<filename>.metadata.json`. At minimum, update `source_version` and set
   `content_hash` to the SHA-256 hash of the exact file bytes. For example:

   ```bash
   shasum -a 256 data/rag/student/documents/it.md
   ```

2. Refresh and verify the DVC pointer:

   ```bash
   uv run dvc add data/rag/student
   uv run dvc status
   ```

3. Rebuild the application image. This is required because the Dockerfile copies `src`, `configs`,
   and `data` into the image; the Compose services do not bind-mount the working tree:

   ```bash
   docker compose build api
   ```

4. With PostgreSQL and MLflow already running, execute the Metaflow pipeline in a one-off API
   container:

   ```bash
   docker compose run --rm --no-deps api \
     ai-support rag build --audience student
   ```

   Replace `student` with `staff` for the staff corpus. `--no-deps` prevents Compose from starting or
   replacing unrelated services; it assumes the required services are already healthy. Omit
   `--no-deps` on a new Compose environment when Compose should start the declared dependencies.

5. A passing promotion gate writes the release manifest and updates
   `/app/artifacts/rag/<audience>/latest.json` in the shared `app-artifacts` volume. The running API
   caches its retriever, so recreate only that container to load the selected release:

   ```bash
   docker compose up -d --no-deps --force-recreate api
   ```

   When the API uses Ollama installed natively on macOS, preserve that override either in `.env` or
   on the command:

   ```bash
   AI_SUPPORT_OLLAMA_HOST=http://host.docker.internal:11434 \
     docker compose up -d --no-deps --force-recreate api
   ```

   Rebuilding or recreating Streamlit is unnecessary when only RAG documents or indexes changed.

Verify the selected release, database rows, and API health:

```bash
docker compose exec -T api \
  cat /app/artifacts/rag/student/latest.json

docker compose exec -T postgres psql -U ai_support -d ai_support -c \
  "SELECT r.release_id, r.audience, r.created_at, count(c.chunk_id) AS chunks
   FROM rag_releases r
   LEFT JOIN rag_chunks c USING (release_id)
   GROUP BY r.release_id, r.audience, r.created_at
   ORDER BY r.created_at DESC;"

curl --fail "http://127.0.0.1:${AI_SUPPORT_API_PORT:-8000}/health"
```

The pipeline output includes the Metaflow run ID, release ID, gate result, and MLflow run ID. Open
MLflow on the configured host port (default `http://127.0.0.1:5050`) to inspect the run's parameters,
metrics, evaluation artifact, configuration, and release manifest.

## Initialize an empty Compose database

On the first start with an empty `postgres-data` volume, PostgreSQL automatically executes
`deployment/postgres/00-databases.sql` and `src/ai_support/rag/sql/001_rag_schema.sql`. The latter
enables pgvector and creates the RAG release, document, chunk, full-text, policy, and HNSW indexes.
Then run the audience build described above to populate those empty tables.

For an existing database, the schema SQL is idempotent and can be applied without deleting releases:

```bash
docker compose exec -T postgres psql -U ai_support -d ai_support \
  < src/ai_support/rag/sql/001_rag_schema.sql
```

Deleting `postgres-data` is not part of a normal RAG rebuild: it also removes MLflow's backend data
and all retained RAG releases. Use a destructive volume reset only for an explicitly planned clean
environment, then rerun both audience pipelines.

## Reproduce a release locally

Prepare the locked environment and restore the DVC data when a configured remote is available:

```bash
uv sync --locked
uv run dvc pull data/rag/student.dvc data/rag/staff.dvc
```

The repository's development DVC remote is intentionally local and ignored. When it is unavailable, recreate the exact synthetic assessment corpus and refresh the pointers:

```bash
uv run ai-support rag generate-sample-data --audience all
uv run dvc add data/rag/student data/rag/staff
uv run dvc status
```

Run one audience or both. Set `AI_SUPPORT_DATABASE_URL` first if the result must persist outside the
process; without it these commands use the in-memory repository:

```bash
uv run ai-support rag build --audience student
uv run ai-support rag build --audience staff
uv run ai-support rags run-all
```

Equivalent direct workflows are `uv run python -m ai_support.pipelines.student_rag_flow run` and `uv run python -m ai_support.pipelines.staff_rag_flow run`. The first real run may download the configured embedding checkpoint. Model identifiers and immutable revisions live in `configs/rag/*.toml`; automated tests use a local deterministic embedder.

## Source and metadata contract

Each PDF, DOCX, Markdown, TXT, or HTML source has an adjacent `<filename>.metadata.json` sidecar containing:

- `document_id`, `audience`, `department`, `source`, and `source_version`
- SHA-256 `content_hash`
- `approval_status`, `review_date`, and `effective_date`
- `access_level`

Ingestion rejects hash mismatches, unapproved/expired/future documents, and any audience/access mismatch before parsing. Dates are evaluated against the version-controlled `as_of_date`, not the wall clock.

## Configurable experiments

The audience TOML files select fixed, recursive, or heading-aware chunking; chunk size and overlap; one of two pinned embedding profiles; lexical, dense, or hybrid retrieval; candidate/top-K sizes; RRF constant; and optional CrossEncoder reranking. Semantic chunking can be added behind the existing chunker interface.

The PostgreSQL migration at `src/ai_support/rag/sql/001_rag_schema.sql` creates:

- immutable audience-specific releases and document/chunk records;
- a generated English `tsvector` with a GIN index;
- a 384-dimension pgvector column with an HNSW cosine index;
- database checks requiring `audience = access_level`.

Set `AI_SUPPORT_DATABASE_URL` to use persistent PostgreSQL. Every lexical and dense query filters by release, audience, access level, and optional department. Without that variable, flow experiments use the isolated in-memory backend.

## Evaluation and promotion

Student and staff benchmark JSONL files are independent. Each run records:

- Recall@K, MRR, and nDCG;
- citation correctness;
- answer groundedness proxy (expected answer terms present in retrieved evidence);
- average retrieval latency;
- unauthorized cross-audience retrieval rate.

The configurable gate currently requires Recall@K >= 0.80, MRR >= 0.75, and zero unauthorized
retrieval. Passing releases are marked `candidate` and automatically become the selected release in
`latest.json`. A running API does not hot-reload that file, so selecting a release takes effect after
the API container or local API process is restarted.

## Provenance and restoration

MLflow records parameters, metrics, configuration, evaluation details, and the final manifest. Each content-addressed manifest also records the Git state, DVC directory hash, evaluation hash, Metaflow run ID, MLflow run ID, UV lock digest, chunking configuration, embedding revision, retrieval settings, and index backend.

`artifacts/rag/<audience>/latest.json` points to the selected passing candidate. To roll back while
the old immutable PostgreSQL rows and manifest are retained, run:

```bash
docker compose run --rm --no-deps api \
  ai-support rag select-release --audience student --release-id <release-id>
docker compose up -d --no-deps --force-recreate api
```

For native macOS Ollama, include the `AI_SUPPORT_OLLAMA_HOST` override shown above on the second
command. Selection changes only `latest.json`; it does not rebuild or copy vectors. If the old rows
or manifest were deleted, restore the recorded DVC corpus and configuration and rebuild the release.

## Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run dvc status
```

The tests cover schema and metadata rejection, deterministic generation, all parsers and chunkers,
embedding/reranking adapters, hybrid retrieval, citations, cross-audience denial, evaluation/gating,
immutable manifests, PostgreSQL SQL/pgvector boundaries, and FastAPI contracts. The deployed Compose
workflow additionally validates the real PostgreSQL/pgvector index using the commands above.
