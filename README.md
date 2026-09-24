# Artificial Sommelier

Сервис подбирает напиток под описание вкуса. Учебный проект курса «Программная инженерия и
инженерия машинного обучения», команда из трёх человек, один семестр.

Идея и продуктовые решения: [docs/project-description.md](docs/project-description.md) для
краткого обзора, [docs/project-context.md](docs/project-context.md) для подробностей и принятых
решений.

## Status as of 2026-09-24

The data pipeline, FastAPI application, PostgreSQL connection pool, three operational
endpoints and test coverage reporting are implemented. Docker and Compose configuration is available. Pre-commit and GitHub Actions configuration are implemented; Linux, Windows and container checks have passed on GitHub; version 0.1.0 has been published to GHCR. Recommendation models are not implemented yet.

For the team: [short homework guide](docs/homework-guide.md).

| Что | Состояние |
| --- | --- |
| Категория напитка | чай, подтверждена данными |
| Каталог | 7597 позиций из 21 магазина, собран |
| Эталон для оценки извлечения признаков | 300 размеченных пар, сверен независимо |
| Экстрактор вкусовых признаков | не начат |
| Подбор и ранжирование | не начат |
| Web application | Settings, connection pool, liveness, version and database health endpoints |
| Containers | Dockerfile and Compose for the application and PostgreSQL |
| CI/CD | Linux, Windows and Compose checks pass on GitHub; version 0.1.0 published to GHCR |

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
The application has a 1 CPU / 256 MiB limit, PostgreSQL 1 CPU / 512 MiB.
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

The pool opens connections on demand, so a database outage does not prevent application
startup. It closes on application shutdown. Subsequent probes reconnect after PostgreSQL
returns. Each application process has its own pool. Health responses use `Cache-Control: no-store`.

## Tests and coverage

```text
uv run --locked pytest -q
uv run --locked pytest --run-integration -q
```

The first command runs 75 tests without a database and explicitly skips 3 integration tests.
The second runs all 78 tests against the development PostgreSQL configured through `.env`
and `APP_*`. Start PostgreSQL first; no separate Uvicorn process is required. Integration
checks read the server version, reconnect after closing their own connection, verify failed
password authentication and exhaust their own pool to check timeout and recovery. They do
not change application tables or restart PostgreSQL. Use a local development database.

For only the real database checks, use
`uv run --locked pytest -m integration --run-integration --no-cov`. For one test while
iterating, use `uv run --locked pytest tests/test_web.py -k timeout --no-cov`.

Every full test run measures line and branch coverage for `src/web`, with a 90% minimum.
The verified result is 100%; this figure does not describe the data pipeline or scripts.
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
  tea_descriptor_eval.parquet     эталон, 300 пар «текст, дескрипторы»
  tea_descriptors_annotated.json  словарь из разметки, 212 терминов
data/interim/       разметка и её исходники, лежат в git
data/raw/           сырые выгрузки, 91 МБ, вне git, воспроизводятся скриптами

src/data/           сборка каталога, проверки качества, эталон, канонизация терминов
src/web/            FastAPI application, settings, routes and PostgreSQL health probe
scripts/            выгрузка магазинов, сбор Steepster, загрузка готовых наборов
tests/              тесты фильтров и канонизации
docs/data/          описание набора, правила разметки, промпт для проверки
docs/research/      обследование источников по чаю, кофе, вину и пиву
```

## Ключевые документы

- [docs/data/tea-catalog.md](docs/data/tea-catalog.md) — **начните отсюда, если работаете с
  данными**. Что в каталоге, схема всех 29 полей, почему принято каждое неочевидное решение,
  известные дефекты и перекосы.
- [docs/data/annotation-guideline.md](docs/data/annotation-guideline.md) — правила разметки
  вкусовых дескрипторов, версия 1.1 после независимой сверки.
- [docs/data/verification-prompt.md](docs/data/verification-prompt.md) — готовый промпт, чтобы
  независимо перепроверить разметку.
- [docs/research/datasets-survey.md](docs/research/datasets-survey.md) — почему выбран чай,
  что проверено по кофе, вину и пиву, и разбор ошибок первой версии обследования.

## Что можно брать в работу прямо сейчас

**Извлечение признаков.** Есть `tea_descriptor_eval.parquet` с правильными ответами и базовый
замер: наивный словарный экстрактор даёт F1 около 0,74. Всё, что лучше, измеримо.
Известные слабые места базового подхода описаны в
[tea-catalog.md](docs/data/tea-catalog.md): границы слова, отрицания, обобщения.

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
