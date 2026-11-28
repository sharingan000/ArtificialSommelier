"""Load experiment for the descriptor task pipeline running in Docker Compose.

`run` reconfigures the app and worker containers for one mode, starts the batch
source on the host, adds a second worker part-way through and samples once per
second: queue depth (Management API, for measurement only), container and source
memory, source publish rate, worker acknowledgement rate and API answers. Task
latencies are read from PostgreSQL afterwards. `plot` draws the saved modes side
by side. Results go to artifacts/backpressure/.

    uv run --locked python scripts/backpressure_experiment.py run bounded
    uv run --locked python scripts/backpressure_experiment.py run prefetch-only --max-length 0
    uv run --locked python scripts/backpressure_experiment.py run unbounded \
        --max-length 0 --prefetch 0
    uv run --locked python scripts/backpressure_experiment.py plot bounded prefetch-only unbounded
"""

import argparse
import base64
import csv
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import psutil

ROOT: Path = Path(__file__).resolve().parents[1]
OUTPUT: Path = ROOT / "artifacts" / "backpressure"
MANAGEMENT_URL: str = "http://127.0.0.1:15672/api/queues/%2F/"
API_URL: str = "http://127.0.0.1:8000/api/v1/tasks"
WORKER_HEALTH_URLS: tuple[str, ...] = tuple(
    f"http://127.0.0.1:{port}/health" for port in range(8101, 8105)
)
MIB: float = 1024 * 1024
SAMPLE_SECONDS: float = 1.0
API_PROBE_EVERY: int = 2
WARMUP_SECONDS: float = 15.0
RATE_AXIS_LIMIT: int = 100
SMOOTHING_SECONDS: int = 5
SERIES_COLORS: tuple[str, str, str] = ("#2a78d6", "#eb6834", "#1baf7a")
LINE_STYLES: tuple[str, str, str] = ("-", "--", ":")


@dataclass
class ModeConfig:
    label: str
    tasks: int
    max_length: int
    prefetch: int
    concurrency: int
    inference_delay: float
    second_worker_at: float


@dataclass
class Sample:
    elapsed: float
    ready: int
    unacked: int
    consumers: int
    ack_rate: float
    source_published: int
    source_rejected: int
    rabbitmq_mib: float
    worker_mib: float
    second_worker_mib: float
    source_mib: float
    api_status: int | None = None
    api_ms: float | None = None
    retry_after: str | None = None


@dataclass
class SharedState:
    source_published: int = 0
    source_rejected: int = 0
    memory: dict[str, float] = field(default_factory=dict)


def management_credentials() -> str:
    password = os.environ.get("RABBITMQ_PASSWORD", "local-rabbitmq-only")
    return base64.b64encode(f"sommelier:{password}".encode()).decode()


def queue_state(name: str) -> dict[str, object]:
    request = urllib.request.Request(
        MANAGEMENT_URL + name, headers={"Authorization": "Basic " + management_credentials()}
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            return dict(json.load(response))
    except urllib.error.HTTPError:
        return {}


def compose(*arguments: str, environment: dict[str, str]) -> None:
    subprocess.run(["docker", "compose", *arguments], cwd=ROOT, env=environment, check=True)


def wait_for_worker(timeout_seconds: float = 120) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        for url in WORKER_HEALTH_URLS:
            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        return
            except (OSError, ValueError):
                continue
        time.sleep(1)
    raise TimeoutError("worker did not become ready")


def follow_docker_stats(state: SharedState, stop: threading.Event) -> None:
    process = subprocess.Popen(
        ["docker", "stats", "--format", "{{json .}}"],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert process.stdout is not None
    for line in process.stdout:
        if stop.is_set():
            break
        start = line.find("{")
        if start < 0:
            continue
        try:
            record, _ = json.JSONDecoder().raw_decode(line[start:])
        except ValueError:
            continue
        used = record["MemUsage"].split("/")[0].strip()
        state.memory[record["Name"]] = parse_memory(used)
    process.kill()


def parse_memory(text: str) -> float:
    units = {"KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0, "B": 1 / MIB}
    for unit, factor in units.items():
        if text.endswith(unit):
            return float(text.removesuffix(unit)) * factor
    return 0.0


def follow_source(process: subprocess.Popen[str], state: SharedState, log_path: Path) -> None:
    assert process.stdout is not None
    with log_path.open("w", encoding="utf-8") as log:
        for line in process.stdout:
            log.write(line)
            if '"source_progress"' in line or '"source_finished"' in line:
                record = json.loads(line)
                state.source_published = record["published"]
                state.source_rejected = record["rejected"]


def process_tree_mib(process: psutil.Process) -> float:
    try:
        members = [process, *process.children(recursive=True)]
        return sum(member.memory_info().rss for member in members) / MIB
    except psutil.Error:
        return 0.0


def probe_api() -> tuple[int, float, str | None]:
    request = urllib.request.Request(
        API_URL,
        data=json.dumps({"text": "Floral oolong probe"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            status, retry_after = response.status, None
    except urllib.error.HTTPError as error:
        status, retry_after = error.code, error.headers.get("Retry-After")
    return status, round((time.perf_counter() - started) * 1000, 2), retry_after


def container_memory(state: SharedState, suffix: str) -> float:
    return next((value for name, value in state.memory.items() if name.endswith(suffix)), 0.0)


def take_sample(
    config: ModeConfig, state: SharedState, started: float, source: psutil.Process, tick: int
) -> Sample:
    queue = queue_state(queue_name(config))
    details = queue.get("message_stats", {})
    ack_rate = details.get("ack_details", {}).get("rate", 0.0) if isinstance(details, dict) else 0.0
    sample = Sample(
        elapsed=round(time.monotonic() - started, 2),
        ready=int(queue.get("messages_ready", 0) or 0),
        unacked=int(queue.get("messages_unacknowledged", 0) or 0),
        consumers=int(queue.get("consumers", 0) or 0),
        ack_rate=float(ack_rate),
        source_published=state.source_published,
        source_rejected=state.source_rejected,
        rabbitmq_mib=round(container_memory(state, "rabbitmq-1"), 1),
        worker_mib=round(container_memory(state, "worker-1"), 1),
        second_worker_mib=round(container_memory(state, "worker-2"), 1),
        source_mib=round(process_tree_mib(source), 1),
    )
    if tick % API_PROBE_EVERY == 0:
        sample.api_status, sample.api_ms, sample.retry_after = probe_api()
    return sample


def queue_name(config: ModeConfig) -> str:
    return f"experiment-{config.label}"


def compose_environment(config: ModeConfig) -> dict[str, str]:
    return {
        **os.environ,
        "APP_TASK_QUEUE": queue_name(config),
        "APP_QUEUE_MAX_LENGTH": str(config.max_length),
        "APP_WORKER_PREFETCH": str(config.prefetch),
        "APP_WORKER_CONCURRENCY": str(config.concurrency),
        "APP_INFERENCE_DELAY_SECONDS": str(config.inference_delay),
        "PYTHONUTF8": "1",
    }


def task_latencies(batch_id: str) -> list[tuple[float, float]]:
    query = (
        "SELECT extract(epoch FROM finished_at), extract(epoch FROM finished_at - submitted_at) "
        f"FROM descriptor_tasks WHERE origin = 'batch:{batch_id}' ORDER BY finished_at"
    )
    output = subprocess.run(
        ["docker", "compose", "exec", "-T", "db", "psql", "-U", "sommelier", "-d", "sommelier"]
        + ["-At", "-F", ",", "-c", query],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [
        (float(finished), float(latency))
        for finished, latency in (line.split(",") for line in output.splitlines() if line)
    ]


def run_mode(config: ModeConfig) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    environment = compose_environment(config)
    compose("up", "-d", "--wait", "--scale", "worker=1", "app", "worker", environment=environment)
    wait_for_worker()
    batch_id = f"{config.label}-{int(time.time())}"
    state = SharedState()
    stop = threading.Event()
    threading.Thread(target=follow_docker_stats, args=(state, stop), daemon=True).start()
    time.sleep(3)
    source_process = subprocess.Popen(
        [sys.executable, "-m", "src.pipeline.source", "--limit", str(config.tasks)]
        + ["--batch-id", batch_id],
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    source_log = OUTPUT / f"{config.label}_source.log"
    threading.Thread(
        target=follow_source, args=(source_process, state, source_log), daemon=True
    ).start()
    source = psutil.Process(source_process.pid)
    started = time.monotonic()
    wall_started = time.time()
    samples: list[Sample] = []
    scaled = False
    tick = 0
    while True:
        sample = take_sample(config, state, started, source, tick)
        samples.append(sample)
        print(json.dumps(asdict(sample)), flush=True)
        if not scaled and sample.elapsed >= config.second_worker_at:
            compose(
                "up",
                "-d",
                "--no-recreate",
                "--scale",
                "worker=2",
                "worker",
                environment=environment,
            )
            scaled = True
        finished = source_process.poll() is not None
        if finished and sample.ready + sample.unacked == 0 and scaled:
            break
        tick += 1
        time.sleep(SAMPLE_SECONDS)
    stop.set()
    time.sleep(2)
    compose("up", "-d", "--scale", "worker=1", "app", "worker", environment=dict(os.environ))
    latencies = [
        (finished - wall_started, latency) for finished, latency in task_latencies(batch_id)
    ]
    save_results(config, samples, latencies, batch_id, wall_started)


def mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 2) if values else 0.0


def percentile(values: list[float], share: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(share * len(ordered)))], 2)


Row = dict[str, float]


def phase_summary(
    rows: list[Row], latencies: list[tuple[float, float]], window: tuple[float, float, float]
) -> dict[str, float | None]:
    """Steady-state figures for one phase; the source rate stops where publishing ended.

    Args:
        rows: list[Row] - per-second samples
        latencies: list[tuple[float, float]] - finish time and latency of every task
        window: tuple[float, float, float] - phase start, phase end, end of publishing

    Return:
        dict[str, float | None]: rates, peak depths and latency percentiles of the phase
    """
    start, end, published_until = window
    phase = [row for row in rows if start <= row["elapsed"] < end]
    publishing = [row for row in phase if row["elapsed"] <= published_until]
    seconds = publishing[-1]["elapsed"] - publishing[0]["elapsed"] if len(publishing) > 1 else 0
    accepted = (
        publishing[-1]["source_published"] - publishing[0]["source_published"] if seconds else 0
    )
    phase_latencies = [latency for finished, latency in latencies if start <= finished < end]
    return {
        "source_rate": round(accepted / seconds, 2) if seconds else None,
        "throughput": round(len(phase_latencies) / (end - start), 2),
        "max_ready": max((row["ready"] for row in phase), default=0),
        "max_unacked": max((row["unacked"] for row in phase), default=0),
        "latency_p50": percentile(phase_latencies, 0.5),
        "latency_p95": percentile(phase_latencies, 0.95),
    }


def save_results(
    config: ModeConfig,
    samples: list[Sample],
    latencies: list[tuple[float, float]],
    batch_id: str,
    wall_started: float,
) -> None:
    with (OUTPUT / f"{config.label}_timeseries.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(samples[0])))
        writer.writeheader()
        writer.writerows(asdict(sample) for sample in samples)
    with (OUTPUT / f"{config.label}_latency.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["finished_elapsed", "latency_seconds"])
        writer.writerows(latencies)
    run = {"config": asdict(config), "batch_id": batch_id, "wall_started": wall_started}
    (OUTPUT / f"{config.label}_summary.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(summarize(config.label), indent=2))


def summarize(label: str) -> dict[str, object]:
    rows, latencies, summary = read_mode(label)
    config = summary["config"]
    end = rows[-1]["elapsed"]
    published_until = next(
        (row["elapsed"] for row in rows if row["source_published"] >= config["tasks"]), end
    )
    second = config["second_worker_at"]
    drain_starts = max(finished for finished, _ in latencies) - WARMUP_SECONDS
    probes = [row for row in rows if row["api_status"] == row["api_status"]]
    shed = [row for row in probes if row["api_status"] == 503]
    summary.update(
        {
            "stored_results": len(latencies),
            "duration_seconds": end,
            "source_finished_seconds": published_until,
            "source_rate_overall": round(config["tasks"] / published_until, 1),
            "one_worker": phase_summary(rows, latencies, (WARMUP_SECONDS, second, published_until)),
            "two_workers": phase_summary(
                rows, latencies, (second + WARMUP_SECONDS, drain_starts, published_until)
            ),
            "max_memory_mib": {
                name: max(row[f"{name}_mib"] for row in rows)
                for name in ("rabbitmq", "worker", "second_worker", "source")
            },
            "api_probes": len(probes),
            "api_503": len(shed),
            "api_503_max_ms": max((row["api_ms"] for row in shed), default=0.0),
            "api_202_max_ms": max(
                (row["api_ms"] for row in probes if row["api_status"] == 202), default=0.0
            ),
            "retry_after_values": sorted({int(row["retry_after"]) for row in shed}),
        }
    )
    (OUTPUT / f"{label}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def read_mode(label: str) -> tuple[list[Row], list[tuple[float, float]], dict]:
    with (OUTPUT / f"{label}_timeseries.csv").open(encoding="utf-8") as file:
        rows = [
            {
                key: float(value) if value not in ("", "None") else float("nan")
                for key, value in row.items()
            }
            for row in csv.DictReader(file)
        ]
    with (OUTPUT / f"{label}_latency.csv").open(encoding="utf-8") as file:
        latencies = [(float(row[0]), float(row[1])) for row in list(csv.reader(file))[1:]]
    summary = json.loads((OUTPUT / f"{label}_summary.json").read_text())
    return rows, latencies, summary


def moving_average(values: list[float]) -> list[float]:
    averaged = []
    for index in range(len(values)):
        window = values[max(0, index - SMOOTHING_SECONDS + 1) : index + 1]
        averaged.append(sum(window) / len(window))
    return averaged


def completion_rate(latencies: list[tuple[float, float]]) -> tuple[list[float], list[float]]:
    """Tasks finished per second from the database timestamps, smoothed over a few seconds.

    The Management API refreshes its rates every 5 s and sometimes skips an update, which
    shows as a zero followed by a doubled value; finish times have no such artefact.

    Args:
        latencies: list[tuple[float, float]] - finish time and latency of every task

    Return:
        tuple[list[float], list[float]]: second marks and smoothed completions per second
    """
    last = int(max(finished for finished, _ in latencies)) + 1
    counts = [0.0] * (last + 1)
    for finished, _ in latencies:
        counts[int(finished)] += 1
    return [float(second) + 1 for second in range(len(counts))], moving_average(counts)


def source_rates(label: str, wall_started: float) -> tuple[list[float], list[float]]:
    """Accepted publishes per second from the source's own progress log, smoothed.

    Differencing the source counter on the sampler's clock aliases two unsynchronised
    one-second clocks into zeros and doubles, so the source's own intervals are used.

    Args:
        label: str - experiment mode
        wall_started: float - Unix time the sampler started, the origin of the time axis

    Return:
        tuple[list[float], list[float]]: seconds since start and smoothed accepted rate
    """
    times, rates = [0.0], [0.0]
    published = 0
    with (OUTPUT / f"{label}_source.log").open(encoding="utf-8") as log:
        for line in log:
            record = json.loads(line)
            if record["event"] not in ("source_progress", "source_finished"):
                continue
            moment = datetime.fromisoformat(record["timestamp"]).timestamp() - wall_started
            rates.append((record["published"] - published) / max(moment - times[-1], 1e-6))
            times.append(moment)
            published = record["published"]
    times.append(times[-1] + 1)
    rates.append(0.0)
    return times, moving_average(rates)


def plot_modes(labels: list[str]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = [read_mode(label) for label in labels]
    metrics = [
        ("Queue depth, messages", "depth"),
        ("Rate, tasks per second", "rate"),
        ("Memory, MiB", "memory"),
        ("Task latency, s", "latency"),
    ]
    figure, axes = plt.subplots(
        len(metrics),
        len(labels),
        figsize=(5.2 * len(labels), 13),
        sharex="col",
        sharey="row",
        squeeze=False,
    )
    for column, (label, (rows, latencies, summary)) in enumerate(zip(labels, modes, strict=True)):
        elapsed = [row["elapsed"] for row in rows]
        config = summary["config"]
        limit = config["max_length"] or "none"
        axes[0][column].set_title(
            f"{label}\nqueue limit {limit}, prefetch {config['prefetch'] or 'unlimited'}",
            fontsize=11,
        )
        series = {
            "depth": [
                ("ready", [row["ready"] for row in rows]),
                ("unacked", [row["unacked"] for row in rows]),
            ],
            "rate": [
                ("source accepted", source_rates(label, summary["wall_started"])),
                ("workers finished", completion_rate(latencies)),
            ],
            "memory": [
                ("rabbitmq", [row["rabbitmq_mib"] for row in rows]),
                ("worker 1", [row["worker_mib"] for row in rows]),
                ("source", [row["source_mib"] or float("nan") for row in rows]),
            ],
        }
        for row_index, (_, key) in enumerate(metrics):
            axis = axes[row_index][column]
            axis.axvline(config["second_worker_at"], color="#888888", linewidth=1, linestyle="--")
            axis.grid(color="#e6e6e6", linewidth=0.6)
            axis.spines[["top", "right"]].set_visible(False)
            if key == "latency":
                axis.scatter(
                    [finished for finished, _ in latencies],
                    [latency for _, latency in latencies],
                    s=6,
                    color=SERIES_COLORS[0],
                    alpha=0.5,
                    label="per task",
                )
                continue
            for index, (name, values) in enumerate(series[key]):
                x, y = values if isinstance(values, tuple) else (elapsed, values)
                axis.plot(
                    x,
                    y,
                    color=SERIES_COLORS[index],
                    linestyle=LINE_STYLES[index],
                    linewidth=2,
                    label=name,
                )
        burst = max(source_rates(label, summary["wall_started"])[1], default=0.0)
        if burst > RATE_AXIS_LIMIT:
            axes[1][column].text(
                0.98,
                0.95,
                f"source burst up to {burst:.0f}/s, axis cut at {RATE_AXIS_LIMIT}",
                transform=axes[1][column].transAxes,
                ha="right",
                va="top",
                fontsize=9,
                color="#555555",
            )
        axes[-1][column].set_xlabel("seconds since source start (dashed: second worker)")
    for row_index, (title, _) in enumerate(metrics):
        if row_index != 1:
            axes[row_index][0].set_ylabel(title)
        axes[row_index][0].legend(frameon=False, fontsize=9, loc="upper left")
    axes[1][0].set_ylim(0, RATE_AXIS_LIMIT)
    axes[1][0].set_ylabel(f"Rate, tasks per second ({SMOOTHING_SECONDS} s average)")
    figure.tight_layout()
    path = OUTPUT / "backpressure_comparison.png"
    figure.savefig(path, dpi=130)
    return path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("label")
    run.add_argument("--tasks", type=int, default=3600)
    run.add_argument("--max-length", type=int, default=100)
    run.add_argument("--prefetch", type=int, default=4)
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument("--inference-delay", type=float, default=0.2)
    run.add_argument("--second-worker-at", type=float, default=60.0)
    plot = commands.add_parser("plot")
    plot.add_argument("labels", nargs="+")
    summary = commands.add_parser("summarize")
    summary.add_argument("labels", nargs="+")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    if arguments.command == "run":
        run_mode(
            ModeConfig(
                label=arguments.label,
                tasks=arguments.tasks,
                max_length=arguments.max_length,
                prefetch=arguments.prefetch,
                concurrency=arguments.concurrency,
                inference_delay=arguments.inference_delay,
                second_worker_at=arguments.second_worker_at,
            )
        )
    elif arguments.command == "summarize":
        for label in arguments.labels:
            print(json.dumps(summarize(label), indent=2))
    else:
        print(plot_modes(arguments.labels))
