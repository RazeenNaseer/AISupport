# UOWD AI Support Assistant: Deployment and Operations Report

## 1. Architecture as built

The implemented Assessment 3 vertical slice is a single chatbot containing authorization-isolated
student and staff systems. A signed backend session, never an LLM-generated role, selects the router,
knowledge release, profile record, and allowed tools.

```text
Browser -> Streamlit -> FastAPI authentication and audience policy
                         |-> student/staff TF-IDF router -> MLflow champion
                         |-> PostgreSQL FTS + pgvector -> RRF -> optional reranker
                         |-> Ollama grounded answer -> citations
                         |-> session-bound profile/course tools
                         |-> confirmed synthetic email -> Mailpit
                         `-> privacy-safe gap + human handoff

Offline: seeded synthetic data -> DVC -> four Metaflow flows -> MLflow/MinIO
Runtime: FastAPI metrics -> Prometheus rules/alerts -> provisioned Grafana dashboard
Storage: PostgreSQL/pgvector, MLflow PostgreSQL metadata, MinIO artifacts, named volumes
```

### Assessment 2 design compared with the build

| Assessment 2 decision | Assessment 3 build | Reason for difference |
|---|---|---|
| One assistant for visitors, students, and staff | Authenticated student and staff vertical slice | Visitor content and identity behavior would expand evaluation beyond the assessment schedule. |
| Department router in the application image | Two supervised, independently registered student/staff routers | Historical-ticket routing and audience isolation became explicit requirements. Registry loading also enables rollback without rebuilding the image. |
| Audience-filtered shared retrieval design | Separate student/staff sources, benchmarks, manifests, and database filters | Defence in depth reduces the impact of a metadata or query mistake. |
| RAG with limited agent behavior | Deterministic LangGraph workflow with allow-listed tools | Profile lookup, clarification drafts, confirmation, and handoff required controlled orchestration; the LLM never chooses authorization or side effects. |
| NGINX, simulated roles, and possible SSO | Loopback-bound Compose and signed synthetic sessions | This is a local prepared-for-deployment assessment target; TLS termination and institutional SSO need university infrastructure and approval. |
| ServiceNow handoff integration | Portal link plus privacy-safe gap record | The prototype must not create or modify real tickets. |
| Canary release and automatic infrastructure recovery | Manual model/RAG selection and documented restart | Automatic rollback without approval is outside the vertical slice and creates governance risk. |

## 2. Target environment and setup

The system is **prepared for deployment**, not claimed as externally deployed. The named target is a
single macOS or Linux host with Docker Compose v2, UV 0.11.23, Git, sufficient disk space, and access
to download the explicitly selected Ollama and Sentence Transformers models. Administrative ports
bind only to loopback; PostgreSQL is not published; the backend network is internal.

From a clean clone:

1. Copy `.env.example` to `.env` and replace every password, the synthetic login code, and the
   session secret. Never commit `.env`.
2. Run `./scripts/bootstrap_demo.sh --pull-model`. The flag is explicit authorization for the large
   Ollama download; omit it on later runs when the named volume already contains the model.
3. Open Streamlit at `http://127.0.0.1:8501`, MLflow at `http://127.0.0.1:5050`, Grafana at
   `http://127.0.0.1:3000`, and Mailpit at `http://127.0.0.1:8025`.

### Settings verified on an 8 GB Apple M2 laptop

Rehearsing the stack on a second team member's machine (MacBook Air M2, 8 GB memory, Docker
Desktop limited to about 3.8 GB) exposed four setup requirements that are now documented:

1. **Ollama address.** `.env.example` previously set `AI_SUPPORT_OLLAMA_HOST=http://127.0.0.1:11434`.
   That value overrides the Compose default, so the API container looked for Ollama inside itself and
   every chat fell back to "local answer generation is currently unavailable". The line is now
   commented out; Compose then uses `http://ollama:11434`.
2. **Model size.** `llama3.1` (4.9 GB) was killed for lack of memory (`llama-server process has
   terminated: signal: killed`). The default is now `llama3.2:3b` (2.0 GB). On Apple Silicon, the
   recommended option is native Ollama, which uses the GPU: stop the `ollama` container, run Ollama
   on the host, and recreate the API with
   `AI_SUPPORT_OLLAMA_HOST=http://host.docker.internal:11434 docker compose up -d --no-deps --force-recreate api`.
3. **Chat timeout.** The Streamlit client waited 30 seconds; CPU-only generation sometimes took
   longer, which surfaced as "The support service is unavailable or rejected the request". The
   client timeout is now 120 seconds (`src/ai_support/ui/client.py`).
4. **Git metadata in manual container runs.** The image has no `git` binary. The bootstrap script
   exports `AI_SUPPORT_GIT_COMMIT` and `AI_SUPPORT_GIT_DIRTY`, but individual
   `docker compose run ... ai-support router train` or `rag build` commands fail in their
   registration step unless the operator exports them first:

   ```bash
   export AI_SUPPORT_GIT_COMMIT="$(git rev-parse HEAD)"
   if [ -n "$(git status --short)" ]; then export AI_SUPPORT_GIT_DIRTY=true; else export AI_SUPPORT_GIT_DIRTY=false; fi
   ```

### Updating a knowledge document or ticket dataset

The repository copies `data/` into the image, so content changes need a rebuild. For example, the
student IT guide (`data/rag/student/documents/it.md`) was replaced with real UOWD IT account and
support guidance, and the student and staff ticket files were expanded:

1. Place the file under `data/rag/<audience>/documents/` or `data/router/<audience>/tickets.csv`.
2. For a document, update `content_hash` in its `.metadata.json` sidecar to the file's SHA-256;
   validation rejects a mismatch. Add matching cases to `data/rag/<audience>/benchmark.jsonl`.
3. `uv run dvc add` the changed paths and commit the updated `.dvc` pointers.
4. Export the Git variables above, then `docker compose build api`.
5. `docker compose run --rm --no-deps api ai-support router train --audience <audience>`, review the
   gate, then `... ai-support router approve --audience <audience> --model-reference candidate`.
6. `docker compose run --rm --no-deps api ai-support rag build --audience <audience>`; a passing gate
   updates the selected release automatically.
7. Recreate the API (`docker compose up -d --no-deps --force-recreate api`) and re-test in the chatbot.

Do not rerun `bootstrap_demo.sh`, `rag generate-sample-data` or `routers run-all --generate` after
this, because they regenerate the synthetic files and overwrite the updated content.

Every published loopback port is configurable through the `AI_SUPPORT_*_PORT` entries in
`.env.example`; internal Compose addresses remain fixed. This permits an isolated release rehearsal
without disrupting an existing demonstration stack.

The bootstrap builds the application and pinned MinIO source image, starts infrastructure, generates
both deterministic router datasets, trains and registers both routers, manually promotes the passing
candidates to `champion`, generates both RAG corpora, builds both PostgreSQL indexes and immutable
manifests, starts the remaining services, and runs an authenticated acceptance probe. The probe must
observe a student champion routing the timetable question to Registry, cited student-only retrieval,
and a cited knowledge answer. Any failed gate or request stops the command.

## 3. Release and verification

1. Require a clean reviewed commit and green GitHub Actions checks.
2. Regenerate `docs/evidence` and confirm the DVC, Git, Metaflow, MLflow, and evaluation references.
3. Build the exact commit with `docker compose build api minio`; do not rebuild between verification
   and release.
4. Run the four workflows. Passing router models become candidates; a person explicitly changes the
   champion alias. Passing RAG runs write immutable candidate manifests.
5. Run the acceptance verifier and inspect Prometheus targets, Grafana, MLflow aliases, Mailpit, and
   the active model/knowledge gauges.
6. Record the commit, image ID/digest, model versions, RAG release IDs, approver, and verification
   result in the release record.

GitHub Actions installs the locked UV environment, lints, formats, and tests the project. A separate
job validates Compose, performs a real lockfile-based application image build, asserts UID/GID 10001,
starts the image, and calls `/health` before removing the test container.

## 4. Measured performance and scalability

The deterministic router holdouts measured 1.000 accuracy, macro-F1, and top-3 accuracy; calibration
error was approximately 0.0308 for students and 0.0297 for staff. This meets the 0.90 routing target
on deliberately separable synthetic data but is not evidence of production accuracy.

Each five-question RAG benchmark measured 1.000 Recall@5, MRR, nDCG, citation correctness, and the
evidence-term groundedness proxy, with 0.000 unauthorized cross-audience retrieval. Average local
retrieval latency was about 792.49 ms for students and 366.05 ms for staff. The small benchmark meets
the 95% citation target but does not represent real departmental diversity.

A 100-request sequential container probe of `/health` recorded zero errors, 0.678 ms p50, 1.315 ms
p95, and 16.349 ms maximum latency on the arm64 development host. It proves container responsiveness,
not the Assessment 2 six-second end-to-end chat target. A real Ollama integration test passed once
against the locally installed model, but repeatable end-to-end load and throughput measurements remain
required before production capacity claims.

### Router confidence and the data update

The chat workflow hands a question to a person when router confidence is below 0.55. With the
original synthetic staff tickets (four phrasings per department), questions worded like the staff
knowledge base were handed off even though an answer existed. Re-training the same configuration
offline showed "How are grades corrected after the deadline?" routed to Registry with only 0.36
confidence, and "How can staff request software not in the catalogue?" misrouted to Facilities
(0.37). `scripts/generate_staff_tickets.py` (seed 4686065) adds knowledge-base-aligned phrasings
while keeping the original ones, 120 tickets per department and the 8% initial misassignment rate.
Offline, the five staff benchmark questions then routed correctly with 0.84 to 0.94 confidence, and
off-topic input such as "hi" stayed below the threshold (0.21), so safe handoff still works. The
student dataset received the same treatment for IT topics (Wi-Fi reset, UOW activation, printing,
computer labs, SOLS and Moodle), and the student RAG benchmark grew from 5 to 17 cases with 12 IT
questions. These confidence figures come from an offline re-run and must be confirmed against the
registered champion in MLflow.

### Endpoint latency

`scripts/benchmark_endpoints.py` signs in as a synthetic student and sends sequential requests to
the endpoints users wait on. Results from `docs/performance-endpoints.json`, measured 1 Dec 2026 on a
MacBook Air M2 (8 GB) with Docker Desktop and `llama3.2:3b`:

| Endpoint | Requests | p50 (ms) | p95 (ms) | Errors | Notes |
|---|---:|---:|---:|---:|---|
| `/health` | 100 | 1.233 | 2.302 | 0 | M2 8 GB, Docker Desktop, measured 1 Dec 2026 |
| `/v1/router/student/predict` | 50 | 2.8 | 27.8 | 0 | 23.9 requests/s; max 1,624.6 ms on the first, cold call |
| `/v1/rag/student/search` | 50 | 31.7 | 220.7 | 0 | 12.8 requests/s; embedding plus hybrid PostgreSQL search |
| `/v1/chat` (llama3.2:3b) | 6 | 1,753.9 | 5,743.9 | 0 | 0.37 requests/s after one warm-up call |

Chat is the bottleneck: generation takes about 1.8 s typically and 5.7 s at p95, against 3 ms for
routing and 32 ms for retrieval. The p95 meets the six-second target, but only narrowly and from six
sequential requests on one machine; it does not show behaviour under concurrent load.

The clearest measured packaging bottleneck is the 5.34 GB unified image, caused by combining training,
RAG, and serving dependencies. The first scaling step is to split trainer/indexer and runtime images.
For runtime pressure, cache public navigation answers, bound concurrency, measure Ollama queue time,
and add stateless API replicas before selecting a larger model. PostgreSQL indexes and connections
must be measured before replication. Proposed capacity investigation triggers are p95 above six
seconds, errors above 1%, sustained CPU above 70%, or an Ollama queue that breaches the response
budget.

## 5. Monitoring and alerts

Prometheus collects API request latency/errors, audience/department predictions, confidence,
retrieval latency, LLM latency/outcome, citation coverage, knowledge gaps, agent failures, email
failures, and active model and knowledge versions. Grafana provisions the version-controlled UOWD
overview dashboard. Prometheus evaluates these initial pilot alerts:

| Signal | Threshold | Severity | Initial response |
|---|---:|---|---|
| API unavailable | `up == 0` for 2 minutes | Critical | Deployment owner checks container and dependencies; enable handoff-only communication. |
| API errors | More than 1% for 15 minutes | Warning | Inspect route/status metrics and recent release; roll back if release-related. |
| API p95 | More than 6 seconds for 15 minutes | Warning | Check Ollama and retrieval latency, CPU, memory, and request queue. |
| Citation coverage | Average below 95% for 15 minutes | Warning | Knowledge owner reviews the affected release and prevents promotion. |
| Tool/email failure | Any in 15 minutes | Warning | Application owner checks the privacy-safe audit and Mailpit/service health. |

Prometheus exposes firing alerts locally; a real university notification receiver is deliberately not
configured with assessment credentials. During the pilot, the deployment owner checks Prometheus and
Grafana during demonstrations and release verification. Before shared deployment, UOWD must select an
approved email, Teams, or on-call receiver and test delivery.

### Alert response

Capture the alert labels, active versions, first/last occurrence, and privacy-safe logs. Stabilize the
service using handoff behavior or a previously approved version, preserve evidence, then diagnose.
Never paste prompts, profile records, credentials, or raw personal data into an incident record. Close
the alert only after the acceptance probe and relevant regression tests pass.

## 6. Maintenance and ownership

| Task | Trigger/frequency | Accountable role | Procedure |
|---|---|---|---|
| Router retraining | About 200 reviewed labels, macro-F1 drop of 0.05, drift, or approved schedule | ML owner with department reviewers | Version data, run audience flow, review gate, approve candidate manually. |
| Knowledge release | Approved content change, expiry, or reviewed gap | Department knowledge owner | Update metadata/source, run affected RAG flow only, review leakage/citation gate. |
| Dependency update | Monthly or critical advisory | Application owner | Update with `uv add`, regenerate `uv.lock`, run tests/image build/acceptance, review licences. |
| Backup/restore | Daily in shared deployment; drill quarterly | Deployment owner | Back up PostgreSQL and MinIO together; restore into an isolated stack and run acceptance. |
| Alert review | Weekly pilot review and after every release | Deployment owner | Review latency, errors, confidence, gaps, failures, and active versions. |
| Access and secret review | Quarterly or personnel/incident change | Security owner | Rotate secrets, review exposure and recipients, invalidate old sessions. |

### Rollback

Router rollback reassigns `champion` to an already approved explicit MLflow version. RAG rollback uses
`ai-support rag select-release` only for a gate-passing immutable release and its matching indexed
configuration. Application rollback starts the previous immutable image. Automatic production
rollback is not enabled. After any rollback, restart API workers, confirm the version gauges, and run
the authenticated acceptance probe.

## 7. Security, privacy, and cost

Only synthetic identities and content are included. The backend signs sessions and derives profile
identity and audience itself. Database queries also require the audience/access level. Retrieved text
is untrusted evidence and cannot grant tools. Side effects require an expiring, session-owned draft and
explicit confirmation. Logs and evidence exports exclude prompts, personal profiles, secrets, and
model binaries. Mailpit accepts only synthetic `example.test` recipients.

`.env.example` contains conspicuous placeholders; the real `.env` is ignored. Services run non-root
where controlled, use `no-new-privileges`, publish administrative ports only on loopback, and keep
PostgreSQL private. The assessment environment does not provide TLS, institutional SSO, a secrets
vault, image signing/scanning, durable session revocation, or tested disaster recovery; these are
required before university deployment.

The local software licence cost is zero and no paid API is required. Actual cost is the host, storage,
backups, electricity, model download/storage, and staff time. A university estimate must be based on
measured chats, Ollama hardware utilization, retention, backup size, and availability requirements;
the project does not invent a cloud price without those inputs.

## 8. Known limitations

- Synthetic tickets and tiny RAG benchmarks make the perfect scores optimistic.
- The groundedness metric is an evidence-term proxy, not expert factual review.
- The stack is prepared locally rather than reachable beyond one developer machine.
- Chat latency is measured only for six sequential requests; concurrent load, training duration,
  recovery time, and backup restoration are not yet measured.
- The second embedding profile and CrossEncoder are configurable but lack a recorded comparison run.
- The full image is large, Ollama/model startup is hardware-dependent, and the first bootstrap is slow.
- Alert notification delivery needs an institution-approved receiver.
- Team contribution evidence must match real Git authors before submission.
- Docker Desktop on macOS cannot use the Apple GPU, so container Ollama runs on CPU. On 8 GB machines
  only small models fit (`llama3.2:3b`), trading answer quality for the ability to run at all.
- The router confidence threshold makes handoff depend on training-data coverage: questions phrased
  unlike any ticket are handed off even when the knowledge base can answer them.
- Only the student collection has the detailed IT guide; staff IT content is still a short synthetic
  document, so staff IT questions may be handed off by design.
- Manual `docker compose run` training commands need the Git variables exported first (Section 2).

## 9. Reflection and lessons learned

The build confirmed the central Assessment 2 idea: safe failure and traceability matter more than an
impressive standalone model. We kept the modular monolith, audience-filtered knowledge, simple router,
citations and human handoff, but made isolation more explicit.

| Assessment 2 decision | What we built | Why it differs |
|---|---|---|
| Visitors, students and staff | Authenticated students and staff only | Kept a demonstrable vertical slice |
| One shared, filtered knowledge base | Separate student and staff collections, benchmarks and releases | Leakage became testable (0.0 cross-audience rate) |
| Simple department router | Two registered TF-IDF routers with a promotion gate | Rollback through MLflow aliases without rebuilding |
| Local LLM (llama3.1) | `llama3.2:3b`, optionally native Ollama | 8 GB laptops could not hold the larger model |
| RAG chatbot | LangGraph workflow with allow-listed tools | Policy code, not the LLM, decides tools and side effects |

Performance must be read cautiously. Both router holdouts and every RAG benchmark scored 1.0, beating
the 90% routing and 95% citation targets, but on deliberately separable synthetic data. Chat measured 1.8 s
at p50 and 5.7 s at p95, just inside the six-second target, but only across six sequential requests;
load behaviour is unproven, and on CPU-only Docker a cold first answer exceeded 30 seconds. Testing with realistic questions also showed that perfect holdout
scores hid a coverage gap: the staff router sent a grade-correction question to handoff at 0.36
confidence although the answer existed. Adding knowledge-base-aligned tickets raised confidence to
0.84-0.94, which taught us that the training data, not the model, limited routing.

Three trade-offs shaped the result. First, TF-IDF and logistic regression instead of a transformer
router: fast, explainable CPU training, but weak on unseen phrasing, as the confidence gap showed.
Second, a smaller local model and a 120-second client timeout: the system runs on an ordinary laptop
and keeps data local, at the cost of answer quality and speed. Third, one image for training and
serving: a simple bootstrap and guaranteed compatible libraries, but a 5.34 GB image with no `git`
binary, which broke manual training runs until we exported the commit explicitly. With more time we
would split offline and runtime images, run Ollama on GPU hardware, and collect real labelled tickets.

The system is ready to demonstrate deterministic data generation, four orchestrated pipelines, model
registration, audience-filtered retrieval, controlled tools, rollback and observable API behaviour. It
is not ready for university data. The three things to fix first are institutional SSO with managed
secrets; representative, department-reviewed tickets and knowledge; and measured end-to-end capacity
with tested alert delivery, backup and recovery.

Within six months, dependencies and base images will age, knowledge articles will reach their review
dates, ticket wording will drift and upstream model revisions may disappear. CI and dependency checks
should expose incompatible upgrades, expiry and knowledge-gap records should alert department owners,
falling router confidence and rising handoffs should alert the ML owner, and the deployment owner
should notice failed backups or alerts. Pinned revisions and immutable manifests reduce the risk but
do not replace ownership.

The incremental delivery approach was useful. Building authentication and model provenance before the
agent workflow exposed boundary errors while they were small, and mocked LLM tests kept CI
deterministic. The remaining lesson is that deployment rehearsal must start earlier: image size, model
memory, warm-up time and clean-clone behaviour are system qualities that unit tests cannot reveal.

**Teamwork.** _[Group to complete with a real event: one thing that went wrong and what the group
changed. For example, whether early work concentrated in one member's commits and how the group then
divided pipeline, data, deployment testing and documentation across members, using branches and pull
requests.]_ Rehearsing the stack on a second member's 8 GB laptop was itself valuable: it surfaced
the Ollama address, memory, timeout and Git-metadata problems that a single development machine had
hidden, so we now treat a clean rehearsal on a different machine as part of every release.

## 10. References and disclosure

Primary project references are the supplied Assessment 3 brief and Assessment 2 architecture report.
Implementation choices use official documentation for [UV](https://docs.astral.sh/uv/),
[DVC](https://dvc.org/doc), [Metaflow](https://docs.metaflow.org/),
[MLflow](https://mlflow.org/docs/latest/), [scikit-learn](https://scikit-learn.org/stable/),
[Sentence Transformers](https://sbert.net/), [pgvector](https://github.com/pgvector/pgvector),
[PostgreSQL](https://www.postgresql.org/docs/), [Ollama](https://docs.ollama.com/),
[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview),
[FastAPI](https://fastapi.tiangolo.com/), [Streamlit](https://docs.streamlit.io/),
[Prometheus](https://prometheus.io/docs/), [Grafana](https://grafana.com/docs/),
[Docker](https://docs.docker.com/), and
[GitHub Actions](https://docs.github.com/actions). The final submitted report should format these URLs
in the institution's required citation style and include access dates if required.

OpenAI Codex assisted with implementation, testing, and documentation. Anthropic Claude assisted with
the final-build troubleshooting, the staff ticket generator, the endpoint benchmark script and
documentation updates. The project group remains
responsible for reviewing every change, validating every measurement, following the lecturer's
generative-AI policy, and being able to explain the submitted system.
