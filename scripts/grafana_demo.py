"""Run reproducible demonstrations against a local observability stack."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

ROOT: Path = Path(__file__).resolve().parents[1]
PANELS: dict[str, dict[int, str]] = {
    "trace": {2: "Publication and processing"},
    "batch": {1: "Queue and capacity", 2: "Publication and processing", 3: "Inference latency"},
    "overload": {4: "API latency", 6: "HTTP 503 fraction"},
    "scale": {2: "Publication and processing", 1: "Queue and capacity", 3: "Inference latency"},
}


@dataclass(frozen=True)
class Submission:
    status: int
    body: dict[str, object]
    request_id: str

    def accepted_id(self) -> str:
        if self.status != 202:
            raise RuntimeError(f"Expected HTTP 202, got {self.status}: {self.body}")
        return str(self.body["task_id"])


def output(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=45).strip()


def read_json(url: str) -> dict[str, object]:
    with urlopen(url, timeout=5) as response:
        return dict(json.load(response))


def wait_until[T](check: Callable[[], T], seconds: int, message: str) -> T:
    deadline = time.monotonic() + seconds
    while not (result := check()):
        if time.monotonic() >= deadline:
            raise TimeoutError(message)
        time.sleep(1)
    return result


def request_trace_id(loki: str, request_id: str) -> str:
    expr = f'{{service_name=~".+"}} |= "{request_id}" | json | event="http_request"'
    url = loki + "/loki/api/v1/query_range?" + urlencode({"query": expr, "limit": 1})
    with urlopen(url, timeout=5) as response:
        streams = json.load(response)["data"]["result"]
    if not streams:
        return ""
    event = json.loads(streams[0]["values"][0][1])
    return str(event["trace_id"])


def span_names(tempo: str, trace_id: str) -> set[str]:
    request = Request(tempo + "/api/traces/" + trace_id, headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=5) as response:
            batches = json.load(response)["batches"]
    except HTTPError as error:
        if error.code == 404:
            return set()
        raise
    return {
        span["name"]
        for batch in batches
        for scope in batch["scopeSpans"]
        for span in scope["spans"]
    }


def worker_ready(container: str) -> bool:
    probe = (
        "import json; from urllib.request import urlopen; "
        "print(json.load(urlopen('http://127.0.0.1:8001/health', timeout=2))['status'])"
    )
    result = subprocess.run(
        ["docker", "exec", container, "python", "-c", probe],
        capture_output=True,
        text=True,
        timeout=6,
    )
    return result.returncode == 0 and result.stdout.strip() == "ok"


class Demo:
    def __init__(self, project: str, env_file: str) -> None:
        self.compose = ["docker", "compose", "-p", project, "--env-file", env_file]
        self.run_id = f"grafana-{uuid4().hex[:12]}"
        self.api = self.address("app", 8000) + "/api/v1/tasks"
        self.grafana = self.address("grafana", 3000)
        self.started = int(time.time() * 1000)
        read_json(self.grafana + "/api/health")
        if read_json(self.address("worker", 8001) + "/health").get("status") != "ok":
            raise RuntimeError("Wait for the worker to load the champion model.")

    def address(self, service: str, port: int) -> str:
        address = output(*self.compose, "port", service, str(port))
        return f"http://127.0.0.1:{int(address.rsplit(':', 1)[1])}"

    def panels(self, scenario: str, live: bool) -> None:
        base = self.grafana + "/d/sommelier-pipeline"
        period = (
            "from=now-5m&to=now&refresh=5s"
            if live
            else (f"from={self.started - 10000}&to={int(time.time() * 1000) + 15000}")
        )
        for panel, title in PANELS[scenario].items():
            print(f"{title}: {base}?{period}&viewPanel={panel}", flush=True)

    def submit(self) -> Submission:
        request = Request(
            self.api,
            b'{"text":"Floral oolong with a smoky finish"}',
            {"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=5) as response:
                return Submission(
                    response.status, dict(json.load(response)), response.headers["x-request-id"]
                )
        except HTTPError as error:
            if error.code != 503:
                raise
            return Submission(error.code, dict(json.load(error)), error.headers["x-request-id"])

    def wait_for_task(self, task: Submission) -> str:
        task_id = task.accepted_id()
        wait_until(
            lambda: read_json(f"{self.api}/{task_id}").get("status") == "done",
            90,
            f"Task {task_id} did not finish",
        )
        return task_id

    def trace(self) -> None:
        task_id = self.wait_for_task(self.submit())
        expr = f'{{service_name="worker"}} |= "{task_id}" | json | event="task_processed"'
        panes = {
            "demo": {
                "datasource": "loki",
                "queries": [
                    {"refId": "A", "expr": expr, "datasource": {"type": "loki", "uid": "loki"}}
                ],
                "range": {
                    "from": str(self.started - 15000),
                    "to": str(int(time.time() * 1000) + 20000),
                },
            }
        }
        print(f"Completed task {task_id}. Expand its log entry and select Open trace.")
        print(
            self.grafana + "/explore?" + urlencode({"schemaVersion": 1, "panes": json.dumps(panes)})
        )

    def queue_examples(self) -> tuple[Submission, Submission]:
        """Keep an accepted request near saturation and a confirmed queue refusal.

        Return:
            tuple[Submission, Submission]: queued and refused requests
        """
        queued: Submission | None = None
        with ThreadPoolExecutor(max_workers=6) as pool:
            for _ in range(32):
                jobs = [pool.submit(self.submit) for _ in range(12)]
                refused: Submission | None = None
                for job in jobs:
                    result = job.result()
                    if result.status == 202:
                        queued = result
                    elif result.body.get("detail") == "queue_full":
                        refused = result
                    else:
                        raise RuntimeError(f"Unexpected submission response: {result.body}")
                if queued and refused:
                    return queued, refused
        raise RuntimeError("No accepted/refused pair in 384 requests. Use the default demo limits.")

    def compare_traces(self) -> None:
        """Show how queue saturation changes the path of the same API request.

        Return:
            None: prints three Grafana Explore links
        """
        loki = self.address("loki", 3100)
        tempo = self.address("tempo", 3200)
        with urlopen(tempo + "/ready", timeout=5):
            pass
        baseline = self.submit()
        self.wait_for_task(baseline)
        queued, refused = self.queue_examples()
        self.wait_for_task(queued)
        for label, task in (("Baseline", baseline), ("Queued", queued), ("Queue full", refused)):
            url = self.trace_link(task, loki, tempo)
            print(f"{label} (HTTP {task.status}): {url}", flush=True)

    def trace_link(self, task: Submission, loki: str, tempo: str) -> str:
        trace_id = wait_until(
            lambda: request_trace_id(loki, task.request_id),
            45,
            f"No API log in Loki for {task.request_id}",
        )
        required = {"POST /api/v1/tasks", "publish"}
        if task.status == 202:
            required.update(("process", "inference", "db.save_result"))
        wait_until(
            lambda: required <= span_names(tempo, trace_id),
            45,
            f"Tempo did not receive the expected spans for {trace_id}",
        )
        query = {
            "refId": "A",
            "datasource": {"type": "tempo", "uid": "tempo"},
            "queryType": "traceId",
            "query": trace_id,
        }
        panes = {"demo": {"datasource": "tempo", "queries": [query]}}
        return (
            self.grafana + "/explore?" + urlencode({"schemaVersion": 1, "panes": json.dumps(panes)})
        )

    def overload(self) -> None:
        for name, rate, duration in (
            ("Baseline", 5, 25),
            ("Overload", 45, 35),
            ("Recovery", 5, 30),
        ):
            print(f"{name}: {rate} POST/s for {duration}s", flush=True)
            with ThreadPoolExecutor(max_workers=6) as pool:
                start = time.monotonic()
                jobs = []
                for i in range(rate * duration):
                    time.sleep(max(0, start + i / rate - time.monotonic()))
                    jobs.append(pool.submit(self.submit))
                counts = Counter(
                    (result.status, str(result.body.get("detail", "accepted")))
                    for result in (job.result() for job in jobs)
                )
            for (status, detail), count in sorted(counts.items()):
                print(f"  HTTP {status} ({detail}): {count} requests", flush=True)

    @contextmanager
    def temporary_service(self, service: str, *args: str) -> Iterator[str]:
        name = f"{self.run_id}-{service}"
        try:
            output(*self.compose, "run", "--detach", "--no-deps", "--name", name, service, *args)
            yield name
        finally:
            if output("docker", "ps", "-aq", "--filter", f"name=^/{name}$"):
                subprocess.run(
                    ["docker", "stop", "--time", "30", name], check=True, stdout=subprocess.DEVNULL
                )
                output("docker", "rm", name)

    def completed(self) -> int:
        sql = (
            "SELECT count(*) FROM descriptor_tasks "
            f"WHERE origin='batch:{self.run_id}' AND status='done'"
        )
        value = output(
            *self.compose,
            "exec",
            "-T",
            "db",
            "sh",
            "-c",
            'exec psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "$1"',
            "psql",
            sql,
        )
        return int(value)

    def measure(self, label: str) -> None:
        start_count = self.completed()
        start = time.monotonic()
        time.sleep(30)
        end_count = self.completed()
        print(
            f"{label}: {(end_count - start_count) / (time.monotonic() - start):.1f} "
            "stored tasks/s over 30s",
            flush=True,
        )

    def finish_batch(self, source: str, tasks: int) -> None:
        exit_code = subprocess.check_output(["docker", "wait", source], text=True, timeout=360)
        if exit_code.strip() != "0":
            raise RuntimeError(output("docker", "logs", "--tail", "5", source))
        wait_until(lambda: self.completed() == tasks, 90, f"Expected {tasks} completed tasks")
        print(f"{tasks} tasks from {self.run_id} stored in PostgreSQL.", flush=True)

    def batch(self, scale: bool) -> None:
        tasks = 3600 if scale else 900
        if scale and len(output(*self.compose, "ps", "-q", "worker").splitlines()) != 1:
            raise RuntimeError("The scaling comparison requires one running worker at the start.")
        with self.temporary_service(
            "source", "--limit", str(tasks), "--batch-id", self.run_id
        ) as src:
            if scale:
                wait_until(lambda: self.completed() >= 100, 45, "Batch did not start processing")
                self.measure("One worker")
                print("Starting the temporary second worker ...", flush=True)
                with self.temporary_service("worker") as worker:
                    wait_until(
                        lambda: worker_ready(worker), 90, "Second worker did not load the model"
                    )
                    self.measure("Two workers")
                    self.finish_batch(src, tasks)
            else:
                self.finish_batch(src, tasks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=[*PANELS, "traces"])
    parser.add_argument("--project", default=os.getenv("COMPOSE_PROJECT_NAME", "sommelier-demo"))
    parser.add_argument("--env-file", default=".env.example")
    args = parser.parse_args()
    demo = Demo(args.project, args.env_file)
    if args.scenario == "traces":
        demo.compare_traces()
        return
    if args.scenario != "trace":
        demo.panels(args.scenario, live=True)
    if args.scenario == "trace":
        demo.trace()
    elif args.scenario == "overload":
        demo.overload()
    else:
        demo.batch(scale=args.scenario == "scale")
    if args.scenario != "trace":
        print("Grafana interval for this run:")
        demo.panels(args.scenario, live=False)


if __name__ == "__main__":
    main()
