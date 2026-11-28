# Artificial Sommelier

Сервис подбирает напиток под описание вкуса. Учебный проект курса «Программная инженерия и
инженерия машинного обучения», команда из трёх человек, один семестр.

Идея и продуктовые решения: [docs/project-description.md](docs/project-description.md) для
краткого обзора, [docs/project-context.md](docs/project-context.md) для подробностей и принятых
решений.

## Status as of 2026-11-28

Homework 2 is complete: FastAPI application, PostgreSQL pool, operational endpoints, tests,
Docker, Compose, pre-commit and a CI/CD pipeline that published version 0.1.0 to GHCR.
Homework 3 is implemented on `feature/hw3-mlflow`: an MLflow tracking server with separate
backend and artifact stores, an annotated training set, EDA, six tracked experiments, a
Model Registry with aliases and `POST /api/v1/process` serving the `champion` model.
Homework 4 is implemented on `feature/hw4-backpressure`: `POST /api/v1/tasks` queues
descriptor tasks in a bounded RabbitMQ quorum queue, a separate FastStream worker scores them
with the `champion` model and stores results in PostgreSQL, and a batch source slows down to
the workers' throughput on broker refusals. Recommendation ranking is not implemented yet.

Homework 5 adds correlated JSON logs, distributed traces and pipeline metrics.
Use the [observability lab guide](#observability-lab) to run the stack and the
[dashboard guide](docs/observability-dashboard.md) to interpret its queries.

Homework 6 (branch `feature/hw6-agent`) makes the service recommend teas for the first time and
adds two agents over the course LLM gateway: a sommelier for users (Russian requests, package
photos, feedback) and an operator for the team (questions over metrics, logs and traces, and
actions that run only after a person approves them). See [AI agents](#ai-agents-homework-6).

For the team: [short homework guide](docs/homework-guide.md).

| Что | Состояние |
| --- | --- |
| Категория напитка | чай, подтверждена данными |
| Каталог | 7597 позиций из 21 магазина, собран |
| Эталон для оценки извлечения признаков | 300 размеченных пар, сверен независимо |
| Обучающий набор дескрипторов | 1200 размеченных пар, слепая сверка F1 0,932 |
| Экстрактор вкусовых признаков | шесть вариантов в MLflow, лучший micro-F1 0,736 на эталоне (0,727 на CV) |
| Подбор и ранжирование | профили каталога из экстрактора v5 и TF-IDF; на свежем тестовом наборе релевантность@3 1,49 против 1,46 у TF-IDF (в пределах погрешности), без нарушений исключений |
| Web application | Operational endpoints, task API, `POST /api/v1/recommendations`, agent chat at `/` |
| Agents | Sommelier and operator over an OpenAI-compatible gateway, approved actions, photo reading; [details](#ai-agents-homework-6) |
| Task pipeline | RabbitMQ 4.3 queue limit 100, prefetch 4, DLQ, FastStream worker, batch source; [experiment](#experiment) |
| Containers | Application, worker, RabbitMQ, PostgreSQL, MLflow server, its PostgreSQL and SeaweedFS in Compose |
| CI/CD | Linux, Windows and Compose checks; the Compose job queues a task, registers a model and waits for the worker's result |

## AI agents (homework 6)

The browser chat at `http://localhost:8000/` has three tabs. **Сомелье** talks to users,
**Подбор по настройкам** ranks the catalogue from explicit settings without the LLM, and
**Оператор** answers the team's questions about the running pipeline.

| Component | Can do | Cannot do |
| --- | --- | --- |
| Sommelier agent | Search and rank the catalogue, find similar teas, find a tea by name, save feedback | Touch queues, the DLQ, logs or metrics |
| Label reader | Turn a package photo into validated JSON (name, brand, category, notes from the vocabulary) | Call any tool |
| Operator agent (needs `X-Operator-Token`) | Query Prometheus, Loki, Tempo, RabbitMQ, PostgreSQL and Grafana alerts; propose DLQ replay, a test task or a sommelier self-check | Run an action before a person approves the stored arguments |

The split follows the permissions, not the topics: the sommelier receives untrusted text and
photos from anyone, so it has no tool that can change the system. Running the same model behind
a router would add calls to a gateway limited to 20 requests per minute without adding a capability.

### Run

Add your own gateway key and an operator token to `.env` (see `.env.example`), start the stack,
index the catalogue once with the extractor version used for ranking, then restart the API.

```bash
docker compose --profile observability up -d --build --wait
docker compose --profile tools run --rm indexer /app/data/processed/tea_catalog.parquet --model-version 5
docker compose restart app
curl -s http://localhost:8000/api/v1/agents/status
```

In Git Bash on Windows prefix the indexer command with `MSYS_NO_PATHCONV=1`. The API keeps the
loaded catalogue in memory, so restart it after re-indexing. `APP_CATALOG_PROFILE_VERSION` pins
the profile version; without it the most recently indexed version is used.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/agents/sommelier/messages` | `{conversation_id?, text, image?}`; the image is a JPEG, PNG or WebP data URL up to 4 MiB |
| `POST /api/v1/agents/operator/messages` | `{conversation_id?, text}` with the `X-Operator-Token` header |
| `POST /api/v1/agents/operator/actions/{action_id}` | `{approve: true or false}`; an action runs at most once |
| `POST /api/v1/recommendations` | Structured preferences: wanted descriptors with weights, avoid, exclude, categories, shops |
| `GET /api/v1/agents/status`, `GET /api/v1/catalog/vocabulary` | Readiness of the catalogue and the LLM, the descriptor vocabulary |

The gateway allows 20 requests per minute and two concurrent requests per key. The API enforces
both limits locally, keeps one concurrent slot and five requests per minute for the operator,
lets a request wait at most 20 seconds for a slot and otherwise answers `503` with `Retry-After`. Agent spans, token and latency
metrics and the **Agents** Grafana dashboard come from the same OpenTelemetry setup as homework 5.

Evaluation, defence scenario and design notes: [homework guide, ДЗ 6](docs/homework-guide.md#дз-6-агенты).

## Быстрый старт

```bash
uv sync
uv run pytest                              # data and web tests
uv run python src/data/quality.py          # 13 проверок каталога
```

Каталог и эталон уже лежат в `data/processed/` и в git, пересобирать не нужно. Если всё же
нужно с нуля:

```bash
uv run python scripts/fetch_tea_vendors.py   # выгрузка 21 магазина, около 10 минут
uv run python src/data/tea_catalog.py        # сборка каталога
uv run python src/data/descriptor_eval.py    # сборка эталона из файлов разметки
uv run python src/data/quality.py            # проверки, падают с кодом 1
```

## Observability lab

Use Python 3.12 and Docker Compose. Copy missing keys from `.env.example` into your local
`.env` and set your own local passwords. Choose a separate Compose project for the lab
so that resetting its volumes does not discard a previous MLflow registry.

```bash
export COMPOSE_PROJECT_NAME=sommelier-demo
docker compose --profile observability up -d --build --wait
uv sync --locked --python 3.12
uv run --locked python -c "from pathlib import Path; from src.training.train import run; from src.training.register import register; print(register(run(Path('configs/experiments/dictionary_negation.yaml')), 'champion').version)"
curl http://localhost:8101/health
```

For a clean-room repeat, run `docker compose --profile observability down -v` **only in the disposable demo project**, then repeat the startup and registration commands. This removes the demo registry, results and telemetry.

Registration is needed once per fresh MLflow volume. The worker reports `starting` until it has
loaded the alias and subscribed to RabbitMQ. Once it reports `ok`, submit an API task and start
with a small batch. Open Grafana at `http://localhost:3000` with user `admin` and the value of
`GRAFANA_PASSWORD`. The **Descriptor pipeline** dashboard, data sources and alert rules are provisioned
from version control.

```bash
curl -sS -H 'Content-Type: application/json' -d '{"text":"Sweet floral oolong"}' http://localhost:8000/api/v1/tasks
docker compose run --rm source --limit 20
docker compose run --rm source --limit 6000
```

### Runnable Grafana demos

With the observability profile running and the worker reporting `ok`, choose one command from
the table. Run it from the repository root. The runner uses Python's standard library and the
Docker CLI. It targets the existing `sommelier-demo` Compose project with `.env.example`;
use `--project NAME --env-file PATH` when your stand uses different settings.
Run one scenario at a time so the measurements describe its workload.

| Command | Workload |
| --- | --- |
| `python3 scripts/grafana_demo.py trace` | Submit one API task and print a link to its worker log in Loki. |
| `python3 scripts/grafana_demo.py traces` | Generate three traces for an idle queue, a queued task and a rejected submission (HTTP 503). Start with one worker and an idle queue. |
| `python3 scripts/grafana_demo.py batch` | Publish 900 catalogue entries through RabbitMQ. |
| `python3 scripts/grafana_demo.py overload` | Submit 5, 45 and 5 requests/s for 25, 35 and 30 seconds respectively. Report accepted and refused requests per phase. |
| `python3 scripts/grafana_demo.py scale` | Process 3,600 entries, add a second worker under load and measure throughput over 30 seconds with each worker count. |

The load scenarios print panel links for watching live and links with the exact time range
for reviewing the run afterwards. Batch jobs use unique IDs so repeated runs have their own
results. The scaling demo stops its temporary worker on completion or Ctrl+C. Existing workers
continue running. The submitted tasks and their telemetry remain subject to the stack's normal
storage and retention settings. Throughput and the fraction of 503 responses depend on the
worker count and inference delay; the default settings use four threads and a 0.2 s delay.

During the large batch, compare the source and worker rates on the same 30-second window.
The ready queue should fill, the broker should refuse new messages and the source should back off.
Add a worker in a second terminal and compare steady rates. The queue alert requires a continuous minute above 90%; normal backoff can let the depth drop below that threshold. To reproduce sustained saturation, stop the consumers while the source is still publishing. If deliveries are already in flight, first suspend the source, let the ready queue drain, stop the consumers, then resume the source. Restart both workers after the alert fires.

```bash
docker compose --profile observability up -d --scale worker=2 worker
docker stats --no-stream
docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "SELECT task_id FROM descriptor_tasks ORDER BY random() LIMIT 1"'
```

Paste that ID into the Loki query in the [dashboard guide](docs/observability-dashboard.md).
Open its trace. For an API task, follow `POST /api/v1/tasks → publish → process → inference → db.save_result`.
The first delivery's `messaging.publish_to_receive_seconds` measures elapsed wall time from the
publish call to receipt by the subscriber. It includes broker and transport time and assumes
synchronized clocks; it is an estimate of the queue wait. The inference span measures model
execution inside its pool thread. Source backoff appears separately under the individual
`source.task` trace. Each retry at the worker carries a delivery attempt number.

Run failure experiments separately from throughput measurements.

- While the queue is full, submit tasks via the API and inspect a 503 request in the dashboard
  and Tempo. While the source is running, stop one worker with `docker stop --time 30 <worker-container>`
  and inspect its stopping, task completion and stopped events.
- Send a task whose origin contains a zero byte. The message is valid on the wire, but PostgreSQL
  rejects its text field. This exercises processing retries and eventual rejection into the DLQ.
  Use a disposable stand. The task can remain in the DLQ for inspection.
- Stop the trace collector with `docker compose stop collector`, submit a task, and poll
  `GET /api/v1/tasks/{task_id}` until it returns `done`. Background exporters have bounded buffers
  and retry limits; spans can be lost during an outage. Restart it with
  `docker compose --profile traces up -d collector`. The same application test can be run with Loki stopped.

To publish the repeatable DLQ example, run the following from the repository with room in the queue.

```bash
docker compose exec -T app python - <<'PYTHON'
import asyncio
from datetime import UTC, datetime
from uuid import uuid4

from src.pipeline.broker import RabbitTaskQueue, TaskMessage
from src.telemetry import telemetry
from src.web.settings import Settings

async def send() -> None:
    settings = Settings()
    telemetry.start("app", settings.version)
    queue = RabbitTaskQueue(settings)
    task = TaskMessage(task_id=uuid4(), origin="demo" + chr(0), text="floral", submitted_at=datetime.now(UTC))
    try:
        await queue.publish(task)
        print(task.task_id)
    finally:
        await queue.stop()
        telemetry.stop()

asyncio.run(send())
PYTHON
```

### Configuration and operating cost

Ordinary `docker compose up -d` starts the base application. Enable individual signals with
`--profile logs`, `--profile traces` or `--profile metrics`; `--profile observability` includes Grafana
and all signals. Start the collectors before recreating already-running application processes
when switching profiles, because each process discovers its exporters at startup.
Set `OTEL_SDK_DISABLED=true` to disable both SDK exporters explicitly.

Alloy discovers Docker containers belonging to this Compose project and forwards their stdout to Loki.
Loki and Tempo support direct links between a log entry and its trace in Grafana.
JSON logs carry task and trace IDs as searchable fields. Only bounded fields become stream labels.
OpenTelemetry sends traces and metrics to separate instances of the Collector so each profile can
run on its own. The trace pipeline limits memory, batches spans and exports them to Tempo.
The short-lived source pushes metrics before it exits. Prometheus scrapes the metrics collector
and RabbitMQ's per-queue endpoint every five seconds. IDs remain outside metric labels. See the
[series estimate and alert rationale](docs/observability-dashboard.md).

The lab samples every new trace so an arbitrary database task can be traced across services.
Use `OTEL_TRACES_SAMPLER` and `OTEL_TRACES_SAMPLER_ARG` to vary this. At production rates a
parent-based ratio sampler bounds routine traffic but can discard errors before their outcome
is known. Tail sampling can retain failed or slow traces if the collector sees all their spans.
Storage retention is 48 hours. The seven observability services have a combined container memory
limit of 1,680 MiB, separate from the model, worker and databases.

In the 6,000-task benchmark with four inference threads per worker, a 0.2 s synthetic delay
and a ready-message limit of 100, a 30 s PromQL window showed 17.56 completions/s with one worker
and 37.48/s with two (18.72 and 18.76 separately). The corresponding source rates were
18.20 and 38.12/s. These are snapshots from steady portions of the run, not whole-file averages.
The source reached the queue limit and backed off. A quorum queue can overshoot the configured
limit by a message while stopping publishers. See [throughput measurements](artifacts/observability/throughput.csv).

Across the recorded samples, the seven observability containers together used **386–552 MiB**
as reported by Docker; the observed two-processing-worker snapshot was **406 MiB**.
[Memory samples](artifacts/observability/memory.csv) count running worker containers, including
ones still loading the model. Repeat with `docker stats --no-stream` during the batch.
A 2 GiB Colima VM without swap killed MLflow during the initial scale-up even though the
observability stack stayed within its own budget. Allow more VM memory (e.g. 4 GiB) for the full
application or provide swap. Check worker readiness before interpreting a scaling result.

The source published 6,000 tasks and retried 1,614 rejected publication attempts. PostgreSQL
contained 6,000 completed rows for that batch. A separate failed task produced four error spans
in one trace before entering the DLQ. Both rules reached Firing, and an API task completed while
the trace Collector was stopped. Stopping a worker under load logged four in-flight tasks on
shutdown entry and a clean exit after processing finished. A separate ordinary Compose startup
with seven application services also processed a task successfully. After a fresh full-profile
startup on empty volumes, Grafana provisioned all 11 panels automatically.


## Task queue and backpressure

```text
batch source, POST /api/v1/tasks
  -> quorum queue descriptor-tasks (x-max-length 100, x-overflow reject-publish, x-delivery-limit 3)
  -> FastStream worker (prefetch 4 = 4 inference threads, champion model from MLflow)
  -> PostgreSQL descriptor_tasks; exhausted or invalid messages -> descriptor-tasks.dlq
```

The full reasoning, rejected alternatives, defence steps and answers to the course questions
are in the [homework guide](docs/homework-guide.md#дз-4-противодавление-в-конвейере-задач)
(Russian).

- **Broker to worker.** `prefetch_count` equals the worker's thread pool, because every delivered
  message starts processing at once: fewer leaves threads idle, more hides messages from the
  queue limit and from other workers. Inference runs in the pool; the worker's `/health` answers
  in 2-3 ms with four tasks in flight.
- **Worker to source.** A full queue answers a publish with `basic.nack`. The batch source
  publishes one task at a time with publisher confirms and retries a refused task after an
  exponential, jittered delay (50 to 500 ms). Only one task is in flight, so tasks
  never accumulate in its memory (input is read one parquet row group at a time; the catalogue
  is a single group), and its rate follows the workers without a configured rate. A publish to
  a deleted queue is returned by the broker and retried instead of being counted as delivered.
- **System boundary.** The API cannot slow an external client down, so it sheds load: 503 with
  `Retry-After = ready messages x inference delay / (consumers x threads)`, read from a passive
  queue declaration. The pending row is inserted in the transaction that waits for the
  confirmation and is rolled back on refusal.
- **Reliability.** `AckPolicy.REJECT_ON_ERROR`, with `RejectMessage(requeue=True)` for retryable
  failures. In RabbitMQ 4.3, `nack(requeue=True)` does not count towards a quorum queue's
  delivery limit (one message was redelivered 931 times in 2 s), while `reject(requeue=True)`
  does. Invalid payloads are rejected straight to the DLQ. Results are written with
  `INSERT ... ON CONFLICT (task_id)`, so redelivery does not duplicate them. On SIGTERM the
  worker finishes the messages it has taken before closing; a 400-task run stopped with SIGTERM
  and another with SIGKILL both ended with 400 distinct results.

### Experiment

3600 catalogue descriptions, 4 threads, 0.2 s inference delay; one worker for 60 s, then
`docker compose up -d --scale worker=2`. Produced by `scripts/backpressure_experiment.py`; raw
series, latencies and summaries are in `artifacts/backpressure/`. Windows 11, Docker Desktop
29.8, each service limited to 1 CPU and 512 MiB, RabbitMQ 4.3.5.

![Queue depth, rates, memory and latency in three modes](artifacts/backpressure/backpressure_comparison.png)

| Measure | Limit 100, prefetch 4 | No limit, prefetch 4 | No limit, unlimited prefetch |
| --- | --- | --- | --- |
| Source rate, tasks/s (1 worker -> 2) | 18.4 -> 37.6 | 352 until the file ended at 10 s | 352 until the file ended at 10 s |
| Worker throughput, tasks/s | 18.5 -> 38.2 | 18.6 -> 38.4 | 19.7 -> 21.7 |
| Peak ready / unacked | 101 / 8 | 3385 / 8 | 1362 / 2038 |
| Task latency p50 / p95, s, 1 worker | 4.9 / 5.6 | 34 / 54 | 35 / 54 |
| Task latency p50 / p95, s, 2 workers | 2.5 / 2.8 | 88 / 103 | 103 / 138 |
| Worker memory, MiB | 175 | 175 | 221 |
| Source memory, MiB | 92 | 93 | 93 |
| API 503 / probes | 39 / 64 | 0 / 65 | 0 / 83 |
| Seconds to the last result | 131 | 134 | 171 |
| Stored results | 3600 | 3600 | 3600 |

Conclusions:

- With both limits, queue depth stays at the limit (a quorum queue accepts one message over it),
  and in steady state the source rate matches the workers' throughput: 18.4 vs 18.5 tasks/s with
  one worker and 37.6 vs 38.2 with two. The second worker doubled the source rate without any
  change to the source.
- The queue limit bounds latency to one pass through the queue (100 tasks at 20/s is 5 s).
  Without it the source empties the file in 10 s, latency grows linearly to two minutes, and the
  API keeps accepting tasks it cannot finish in time.
- Unlimited prefetch moves the backlog into the first worker: unacked settled at exactly 2000,
  which appears to be RabbitMQ's cap for unlimited prefetch on quorum queues. The second worker
  only got the remaining ready messages and then idled (throughput 20 -> 22 instead of 38), the run took 171 s
  instead of 131, the first worker used 46 MiB more memory, and `reject-publish` could never fire
  because no message stayed ready.
- RabbitMQ memory hardly differs between modes at this volume because quorum queues keep message
  bodies on disk; the same saw-tooth appears on an idle broker, so it is not caused by the load.
  Larger runs were not measured.
- The source uses 92-93 MiB in every mode: it holds one task at a time.

Throughput is counted from `finished_at` in PostgreSQL and the source rate from the source's
own progress log, both as 5-second moving averages. The Management API refreshes its rates every
5 s and sometimes skips an update (a zero followed by a doubled value), so it is used only for
queue depth, which therefore moves in 5-second steps. A single second of the source rate is
bursty in the bounded mode: after a few refusals in a row the backoff grows to 0.2-0.4 s, and
the source catches up in the next seconds while the queue stays nearly full.

## Application logs

Application events are JSON lines on stdout: startup/shutdown, database health and HTTP
requests. Request records contain a generated request ID, route template, HTTP status and
elapsed milliseconds. Database events share the request ID and include a sanitized failure
category. The same ID is returned in `X-Request-ID` for normal responses, including handled
503 errors. Unexpected errors are logged with their exception class and re-raised.
Request bodies, headers, query strings, arbitrary unknown paths and database passwords are
not included in these application records. Uvicorn lifecycle/error output is separate;
its default access log is disabled to avoid duplicate request lines.

```text
docker compose logs --tail=30 app
```

Stop the database and call `/api/v1/health` to see a `postgres_health` warning followed by
an `http_request` error with the same ID. `/healthz` continues to produce successful events.

## Checks and releases

After cloning, install the local Git hook once on macOS or Windows:

```text
uv sync --locked
uv run --locked pre-commit install
uv run --locked pre-commit run --all-files
```

The hook runs Ruff lint and format checks, removes trailing whitespace, fixes final
newlines, validates YAML and the lock file, and rejects files larger than 1 MiB. The
existing `data/processed/tea_catalog.parquet` is the sole size-check exception. Hook tools
come from the locked dev dependencies. If a hook fixes files, review and stage the fixes,
then retry the commit. For Ruff formatting, run `uv run --locked ruff format .`.
The hook does not run the full test suite; run pytest before pushing.

`.github/workflows/ci.yml` runs on branch pushes, pull requests, version tags and manual
requests. Its jobs are:

- Linux: pre-commit, mypy, all tests with PostgreSQL 17.11, and a 90% web coverage gate.
  HTML and XML reports are retained as the `coverage-linux` artifact for 14 days.
- Windows: unit tests and the same coverage gate with Python 3.12.
- Containers: build and start Compose, then check all three HTTP endpoints and the API
  version. The temporary CI database is removed afterwards.
- Release: only a pushed `vMAJOR.MINOR.PATCH` tag, after all three jobs pass, publishes
  Linux amd64 and arm64 images to GHCR. Manual runs do not publish.

Release tags must match `[project].version` in `pyproject.toml`. For example, `v0.1.0`
produces `ghcr.io/sharingan000/artificialsommelier:0.1.0` and a `sha-<full-commit>` tag.
The version endpoint uses the same committed project version inside the image. Never
move an existing release tag; change the project version and release a new tag instead.
Registry tags themselves are mutable: use the image digest when an immutable deployment
reference is required. There is no floating `latest` tag.

To release, update the project version, run `uv lock`, commit the reviewed changes and
push the branch. After the branch checks pass, create and push the matching tag:

```text
git tag -a v0.1.1 -m "Release 0.1.1"
git push origin v0.1.1
```

This example assumes the project version has first been updated to 0.1.1. The existing
v0.1.0 tag must not be recreated or moved.
All workflows, source files and the lock file must already be committed. GitHub Actions
must be enabled and allowed to write packages. GHCR login uses the job's automatic
`GITHUB_TOKEN`; no personal registry password is stored in this project. Package access
and visibility are managed on GitHub; private packages require authentication to pull.
Only the release job receives `packages: write`. Actions are pinned to commit SHAs.

The workflow publishes an image; deployment to a server is not configured. The local
Compose setup still builds source with the `artificial-sommelier:local` tag.
The published image is `ghcr.io/sharingan000/artificialsommelier:0.1.0`, available for
Linux amd64 and arm64. [Release workflow](https://github.com/sharingan000/ArtificialSommelier/actions/runs/35989993713).
Authenticate Docker to GHCR with `docker login ghcr.io -u YOUR_GITHUB_USERNAME` and
a personal access token (classic) with `read:packages`, entered at the password prompt.
The account must have access to the package. After authenticating, the
published image can be used with the existing local Compose configuration:

```text
docker pull ghcr.io/sharingan000/artificialsommelier:0.1.0
docker tag ghcr.io/sharingan000/artificialsommelier:0.1.0 artificial-sommelier:local
docker compose up --no-build -d --wait
```

`--no-build` keeps the downloaded image. A later `up --build` replaces the local tag with
a source build. Package download requires access to the package; see
[GHCR authentication](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry).

[The first hosted CI run](https://github.com/sharingan000/ArtificialSommelier/actions/runs/35989843667)
passed: 78 tests on Linux with PostgreSQL, 75 passed and 3 explicitly skipped on Windows,
and the Compose HTTP smoke test. Web coverage is 100% on both test runners. Local
pre-commit, mypy and actionlint checks also pass. Windows Docker Desktop startup has not
been tested; the Windows job verifies Python tests only.

References: [GitHub image publication](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images),
[uv in GitHub Actions](https://docs.astral.sh/uv/guides/integration/github/).

## Run with Docker Compose

Install Docker Desktop on Windows (using Linux containers) or macOS. On this Mac, Docker
runs through Colima: `colima start --cpu 2 --memory 2 --disk 20 --vm-type vz`.
Docker Compose commands below are the same in PowerShell and macOS terminals.
No host Python, uv or PostgreSQL installation is needed for this mode.

Create `.env` from `.env.example` only if it does not already exist, then set a local
development password. From the repository root:

```text
docker compose up --build -d --wait
docker compose ps
docker compose logs --tail=50 app
```

Open [API documentation](http://127.0.0.1:8000/docs). Stop a previously started local
Uvicorn process if port 8000 is occupied, or choose another host port for Compose:
`WEB_PORT=8001 docker compose up --build -d --wait` on macOS;
`$env:WEB_PORT="8001"; docker compose up --build -d --wait` in PowerShell.
Use that environment variable for subsequent Compose commands as well.
The database has no published host port and does not conflict with local PostgreSQL.

```text
docker compose stop db
docker compose start db
docker compose down
```

While the database is stopped, `/api/v1/health` returns 503 and `/healthz` returns 200.
After it starts, database health recovers without restarting the application.
`down` removes containers and the network but preserves the named database volume;
`up -d --wait` recreates them with the same data. **`down --volumes` deletes that data.**
Changing the database credentials in `.env` does not update an existing volume: PostgreSQL
initialization runs only on an empty data directory. Change the existing database role's
password explicitly when retaining data.

The Dockerfile installs only the locked `web` dependency group in a separate build stage.
The runtime contains Python, the environment and web sources, runs as UID 10001, and excludes
uv, development tools and vendor datasets. Rebuild after changing code or dependencies.
Python is pinned to the 3.12 minor release, uv to 0.12.16 and PostgreSQL to 17.11; base-image
tags are not immutable digests, so rebuilding later can include updated OS packages.
The API version comes from the copied `pyproject.toml`.

Compose passes selected `.env` values explicitly and overrides the database address with
`db:5432`. The application and PostgreSQL share the `backend` network. PostgreSQL stores
its data in `postgres_data`, independently of either container's writable layer.
The application has a 1 CPU / 512 MiB limit, PostgreSQL 1 CPU / 512 MiB.
Each service rotates its Docker logs at 10 MB with up to three files.
Docker's `json-file` log driver wraps existing output; structured application events are emitted as JSON on stdout. Health checks report status but do not automatically restart unhealthy
containers. Initial startup waits for PostgreSQL readiness; ongoing database failures are
handled by the application itself.

This Compose setup is for local coursework: `POSTGRES_USER` is the initialization
superuser in the official image. A separately provisioned application role with limited
privileges is needed before using this setup beyond local development. The existing
host PostgreSQL setup already uses a non-superuser application role.

Verified on macOS ARM64 with Colima: clean build, health endpoints, database outage and
recovery, volume persistence after container recreation, non-root runtime and resource
limits. Windows instructions have not yet been executed on Windows.

References: [uv Docker guide](https://docs.astral.sh/uv/guides/integration/docker/),
[Compose services](https://docs.docker.com/reference/compose-file/services/).

## MLflow and model serving

Compose also starts the experiment tracking stack:

| Service | Role | Host address |
| --- | --- | --- |
| `mlflow` | Tracking Server, UI and Model Registry, MLflow 3.17.0 | [127.0.0.1:5000](http://127.0.0.1:5000) |
| `mlflow-db` | Backend Store: PostgreSQL 17.11 for runs, parameters, metrics, datasets and the registry | not published |
| `artifact-store` | Artifact Store: SeaweedFS 4.48 S3 bucket `mlflow-artifacts` | not published: its API accepts unauthenticated writes |

The server runs with `--serve-artifacts`: clients upload and download artifacts through
`mlflow:5000` and never receive object store credentials. Clients therefore disable
presigned multipart downloads (`MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false`), which would
point them at the internal store address. `MLFLOW_DB_PASSWORD`, `ARTIFACT_STORE_ACCESS_KEY`
and `ARTIFACT_STORE_SECRET_KEY` come from `.env`. MinIO is not used because its images are
no longer distributed. The server runs one worker with the job subsystem disabled; with it
enabled, background consumers exhausted the 1 GiB limit and restarted workers. The
backend store URI, which contains the password, is passed as `MLFLOW_BACKEND_STORE_URI`
rather than on the command line; `docker inspect` still shows it, which is acceptable only
for a local stack. To list stored files directly:
`docker compose exec -T artifact-store sh -c "echo 'fs.ls -l /buckets/mlflow-artifacts' | weed shell"`.

Training runs on the host against the server with Python 3.12 (pinned in `.python-version`,
matching the image). Each run logs `cv_micro_f1` from 5-fold cross-validation inside train;
choose the champion by it and keep the test metrics for the final estimate.

```text
uv run --locked python -m src.training.eda --log
uv run --locked python -m src.training.train configs/experiments/dictionary_negation.yaml
uv run --locked python -m src.training.register register <run_id> --alias champion
uv run --locked python -m src.training.register alias champion <version>
uv run --locked python -m src.training.register show
```

The worker reads `APP_MLFLOW_TRACKING_URI`, `APP_MODEL_NAME` and `APP_MODEL_ALIAS`.
At startup it resolves the alias to a version and loads `models:/<name>/<version>` once in a
thread, so the reported version is the one actually loaded. If the registry is unavailable or
the alias does not exist, an attempt fails within seconds (`APP_MODEL_LOAD_TIMEOUT_SECONDS`, two
MLflow HTTP retries), the worker logs `model_load_failed` and retries every
`APP_MODEL_RETRY_SECONDS`. It subscribes to the task queue only after the first success, so
tasks wait in the queue instead of failing. Moving an alias takes effect after
`docker compose restart worker`. The model code (`src/ml`) and the descriptor vocabulary are
copied into the image because the pyfunc model references them.

## Run the web application

Run these commands from the repository root:

```bash
uv sync --locked --group web
cp .env.example .env
uv run --locked --group web uvicorn src.web.main:create_app --factory --reload --no-access-log
```

On Windows, run the commands in PowerShell; `Copy-Item .env.example .env` is the explicit
equivalent of `cp .env.example .env`. Copy the example only when creating your local `.env` for the first time. Replace the
example password when configuring a database. `.env` is ignored by Git; `.env.example`
contains only demonstration values. The application starts even when PostgreSQL is unavailable;
its database health endpoint reports HTTP 503 until it can execute a query. Both `dev` and
`web` dependency groups are installed by default, so the existing `uv run pytest` command
also works for web tests.

Open `http://127.0.0.1:8000/docs` or `http://127.0.0.1:8000/openapi.json`.
The documentation lists `/healthz`, `/api/v1/version` and `/api/v1/health`. `/` still returns 404.
Stop the server with Ctrl+C. `--reload` is for local development only.

Settings are loaded from the repository's `.env`, with environment variables taking priority:

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_VERSION` | `[project].version` in `pyproject.toml` | Version displayed in the API schema |
| `APP_DB_HOST` | `localhost` | PostgreSQL host |
| `APP_DB_PORT` | `5432` | PostgreSQL port, from 1 to 65535 |
| `APP_DB_NAME` | `sommelier` | Database name |
| `APP_DB_USER` | `sommelier` | Database user |
| `APP_DB_PASSWORD` | required | Database password, masked in settings representations |
| `APP_DB_POOL_SIZE` | `5` | Maximum number of connections per application process |
| `APP_DB_TIMEOUT_SECONDS` | `5` | Positive deadline for acquiring a connection and checking the database |
| `APP_RABBITMQ_URL` | `amqp://guest:guest@localhost:5672/` | Broker address with credentials, masked in representations |
| `APP_TASK_QUEUE` | `descriptor-tasks` | Task queue name; its DLQ is `<name>.dlq` |
| `APP_QUEUE_MAX_LENGTH` | `100` | Ready messages accepted before publishes are refused; `0` disables the limit |
| `APP_DELIVERY_LIMIT` | `3` | Failed redeliveries before a message is dead-lettered |
| `APP_WORKER_CONCURRENCY` | `4` | Inference threads per worker |
| `APP_WORKER_PREFETCH` | concurrency | Unacknowledged messages per worker; `0` is unlimited |
| `APP_INFERENCE_DELAY_SECONDS` | `0.2` | Configured inference cost, also used for `Retry-After` |
| `APP_PUBLISH_TIMEOUT_SECONDS` | `2` | Deadline for connecting and for a publisher confirmation |
| `APP_RETRY_DELAY_SECONDS` | `1` | Pause before a failed message is returned to the queue |
| `APP_GRACEFUL_TIMEOUT_SECONDS` | `20` | Time the worker waits for taken messages on shutdown |

Invalid settings fail at startup. Settings are read when `create_app()` runs and stored
on `app.state.settings`. Changing `.env` requires restarting the server. Local and image
runs use `pyproject.toml`; `APP_VERSION` remains an optional explicit override.
The current source-based startup requires that file alongside `src/`.

To inspect this stage, read `src/web/main.py`, then `src/web/settings.py`, then `.env.example`.
Try setting `APP_VERSION=0.1.0-demo` when launching the server and inspect `info.version`
in `/openapi.json`. Then try `APP_DB_PORT=70000` and observe the validation error.

References: [FastAPI settings](https://fastapi.tiangolo.com/advanced/settings/),
[uv dependency groups](https://docs.astral.sh/uv/concepts/projects/dependencies/),
[Uvicorn application factories](https://www.uvicorn.org/settings/).

## Local PostgreSQL on macOS

Install PostgreSQL once with `brew install postgresql@17`. The following commands create
an isolated development cluster in `.local/postgres`, which is ignored by Git. They do not
register a background service. Run from the repository root, only when the cluster does not exist:

```bash
PG_BIN="$(brew --prefix postgresql@17)/bin"
mkdir -p .local
"$PG_BIN/initdb" -D .local/postgres --auth-host=scram-sha-256 --auth-local=trust --encoding=UTF8 --locale=C
"$PG_BIN/pg_ctl" -D .local/postgres -l .local/postgres.log -o "-h 127.0.0.1 -p 5432 -k /tmp" start
"$PG_BIN/createuser" -h /tmp --pwprompt sommelier
"$PG_BIN/createdb" -h /tmp --owner=sommelier sommelier
```

Use the password from your local `.env` at the `createuser` prompt. The `sommelier` role is
not a superuser. Local administrative Unix-socket connections use trust authentication;
the application uses TCP on loopback with a password. The commands assume the example
host, port, database and user settings. If port 5432 is already occupied, choose another
port in both the PostgreSQL startup options and `APP_DB_PORT`.

For later starts, run only the `pg_ctl ... start` command, followed by the application command.
To stop this cluster, run `"$PG_BIN/pg_ctl" -D .local/postgres -m fast stop`.
The Homebrew commands above are specific to macOS. For Windows, use the next section.
For containerized startup, use the Docker Compose section above.

## Local PostgreSQL on Windows

Use PowerShell and install [uv](https://docs.astral.sh/uv/getting-started/installation/).
Download PostgreSQL 17 ZIP binaries using the link on the
[official Windows download page](https://www.postgresql.org/download/windows/) and extract
so that `C:\pgsql\bin\pg_ctl.exe` exists, or adjust `$PgBin` to your actual binary directory.
The ZIP route keeps this project cluster separate from any Windows database service.
Run as your regular user, from the repository root. Create `.env` from `.env.example` once.

Only when `.local/postgres` does not yet exist:

```powershell
$PgBin = "C:\pgsql\bin"
New-Item -ItemType Directory -Force .local | Out-Null
& "$PgBin\initdb.exe" -D .local/postgres -U postgres -A scram-sha-256 -W --encoding=UTF8 --locale=C
& "$PgBin\pg_ctl.exe" -D .local/postgres -l .local/postgres.log -o "-h 127.0.0.1 -p 5432" start
& "$PgBin\createuser.exe" -h 127.0.0.1 -p 5432 -U postgres --pwprompt sommelier
& "$PgBin\createdb.exe" -h 127.0.0.1 -p 5432 -U postgres --owner=sommelier sommelier
```

`initdb` asks for a new administrator password. `createuser` asks for the new `sommelier`
password and may then ask for the administrator password to connect. Set the `sommelier`
password to match `APP_DB_PASSWORD` in `.env`; it is a separate, non-superuser role.
Stop at any command error before continuing. If port 5432 is already occupied, choose
another port consistently in these commands and `APP_DB_PORT`.

For subsequent starts use only the `pg_ctl.exe ... start` command. Stop with:

```powershell
$PgBin = "C:\pgsql\bin"
& "$PgBin\pg_ctl.exe" -D .local/postgres -m fast stop
```

The `uv` application and test commands above work unchanged in PowerShell. Use `curl.exe`
for HTTP checks, as `curl` can refer to a PowerShell alias. If changing environment variables
inline, use `$env:APP_VERSION = "0.1.0-demo"` before launching the application; the POSIX
`APP_VERSION=... command` syntax does not work in PowerShell. Editing `.env` works on both OSes.
These Windows instructions follow the PostgreSQL documentation but have not been executed
on Windows in this project. macOS startup has been verified locally.

## Endpoint behavior

- `GET /healthz` returns HTTP 200 without touching the database.
- `GET /api/v1/version` returns the same application version as the OpenAPI metadata.
- `GET /api/v1/health` executes `SELECT current_setting('server_version')` through the
  application's asyncpg pool. It reports the PostgreSQL version and elapsed milliseconds,
  including connection acquisition. It returns HTTP 503 with `timeout` or `unavailable`
  on failure, without exposing connection details. PostgreSQL is currently the only
  external runtime dependency. This query checks connectivity and SQL execution, not
  catalogue contents, schema completeness or write permissions.

- `POST /api/v1/tasks` takes `{"text": "..."}` (1 to 5000 characters after trimming), records
  a pending task and publishes it with publisher confirms in one database transaction. It
  returns 202 with `task_id` and a `Location` header. When the queue is full it returns 503
  `queue_full` at once with a computed `Retry-After` and rolls the pending row back; it
  returns 503 `queue_unavailable` or `database_unavailable` when a dependency is down and 422
  for invalid input.
- `GET /api/v1/tasks/{task_id}` returns the status (`pending` or `done`), descriptors sorted by
  score, the registry version that produced them and timestamps; 404 for an unknown task.
- `/api/v1/health` also reports a `rabbitmq` component (broker connection) with HTTP 503 when
  the broker is unreachable. The worker answers `GET /health` on its own port with the number
  of tasks in flight and the loaded model version.

The pool opens connections on demand, so a database outage does not prevent application
startup. It closes on application shutdown. Subsequent probes reconnect after PostgreSQL
returns. Each application process has its own pool. Health responses use `Cache-Control: no-store`.

## Tests and coverage

```text
uv run --locked pytest -q
uv run --locked pytest --run-integration -q
```

The first command runs 143 tests without a database or Docker and explicitly skips 7
integration tests. Training tests use a temporary SQLite MLflow store and do not need the
tracking server. The second runs all 150 tests: against the development PostgreSQL configured
through `.env` and `APP_*`, and against RabbitMQ 4.3.5 started by Testcontainers, so Docker must
be running. Start PostgreSQL first; no separate Uvicorn process is required. On Windows with a
non-ASCII user name, set `PYTHONUTF8=1` so that docker-py can read the Docker context files. Integration
checks read the server version, reconnect after closing their own connection, verify failed
password authentication and exhaust their own pool to check timeout and recovery. They do
not restart PostgreSQL. The task storage test creates `descriptor_tasks` if it is missing
and deletes the rows it inserts. Use a local development database.

For only the real database checks, use
`uv run --locked pytest -m integration --run-integration --no-cov`. For one test while
iterating, use `uv run --locked pytest tests/test_web.py -k timeout --no-cov`.

Every full test run measures line and branch coverage for `src/web`, `src/ml` and `src/pipeline`,
with a 90% minimum. The verified result is 92% without and 97% with integration tests; this figure does not describe the data pipeline or scripts.
Existing data tests still run. Coverage reports are ignored by Git and saved to:

- `artifacts/coverage/html/index.html` for inspection in a browser;
- `artifacts/coverage/coverage.xml` for CI tooling.

Tests cover environment precedence, invalid settings, secret masking, response contracts,
connection and query timeouts, independent liveness and pool shutdown. Unit tests isolate
`APP_*` and local `.env` settings. Real-database tests intentionally use local configuration.
The tests use `httpx2`, supported by the installed Starlette test client.

## Что где лежит

```
data/processed/     готовые наборы, лежат в git
  tea_catalog.parquet             каталог, 7597 позиций, 29 полей
  tea_descriptor_eval.parquet     эталон, 300 пар «текст, дескрипторы», тестовая выборка
  tea_descriptor_train.parquet    обучающая выборка, 1200 пар
  tea_descriptors_annotated.json  словарь из разметки, 212 терминов
data/interim/       разметка и её исходники, лежат в git
data/raw/           сырые выгрузки, 91 МБ, вне git, воспроизводятся скриптами

src/data/           сборка каталога, проверки качества, выборки разметки, канонизация терминов
src/ml/             descriptor extractors and the pyfunc wrapper shared with the service
src/training/       EDA, MLflow datasets, experiments, metrics and registry commands
src/web/            FastAPI application, settings, routes and health probes
src/pipeline/       queue topology, task storage, model loading, FastStream worker, batch source
configs/experiments/ one YAML file per tracked experiment
docker/mlflow/      MLflow server image with PostgreSQL and S3 clients
scripts/            выгрузка магазинов, сбор Steepster, загрузка готовых наборов
tests/              тесты данных, экстракторов, обучения и веб-приложения
docs/data/          описание набора, правила разметки, промпт для проверки
docs/research/      обследование источников по чаю, кофе, вину и пиву
```

## Ключевые документы

- [docs/data/tea-catalog.md](docs/data/tea-catalog.md) — **начните отсюда, если работаете с
  данными**. Что в каталоге, схема всех 29 полей, почему принято каждое неочевидное решение,
  известные дефекты и перекосы.
- [docs/data/annotation-guideline.md](docs/data/annotation-guideline.md) — правила разметки
  вкусовых дескрипторов, версия 1.2 после разметки обучающей выборки.
- [docs/data/verification-prompt.md](docs/data/verification-prompt.md) — готовый промпт, чтобы
  независимо перепроверить разметку.
- [docs/research/datasets-survey.md](docs/research/datasets-survey.md) — почему выбран чай,
  что проверено по кофе, вину и пиву, и разбор ошибок первой версии обследования.

## Что можно брать в работу прямо сейчас

**Извлечение признаков.** Шесть вариантов сравнены в MLflow на эталоне. Лучший по micro-F1
словарь с обработкой отрицаний (0,736); гибрид словаря и TF-IDF точнее (precision 0,73) и
вдвое реже выдумывает дескрипторы на текстах без вкуса, но теряет полноту. Следующие шаги и
причины описаны в [памятке](docs/homework-guide.md#дз-3-mlflow).

**Подбор.** Каталог готов, можно строить исходный метод поиска по описаниям.

**Application and release.** Settings, PostgreSQL connectivity and operational endpoints
and coverage reporting are ready, together with Docker and CI/CD configuration. Remaining
work is the team’s defense rehearsal; the first hosted checks and image release are complete.

## Оговорки, которые надо знать

- Описания товаров это авторский текст магазинов. Для учебного некоммерческого проекта это
  приемлемо, **публиковать собранный набор нельзя**. Сырые выгрузки поэтому вне git.
- Цены хранятся в валюте магазина, пять разных валют. Конвертации нет, сравнивать цены между
  магазинами пока нельзя.
- Каталог перекошен в пуэр, три пуэрные категории дают около трети позиций.
- Разметку эталона выполнил ИИ-ассистент по письменным правилам. Это надо указывать в отчётах
  и на защите.

Правила работы над проектом: [AGENTS.md](AGENTS.md).
