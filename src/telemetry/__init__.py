import os
import socket
from urllib.parse import urlsplit

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import NoOpMeter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import OTELResourceDetector, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from src.telemetry.metrics import AgentMetrics, PipelineMetrics


def exporter_enabled(signal: str) -> bool:
    if os.getenv("OTEL_SDK_DISABLED", "").lower() == "true":
        return False
    if os.getenv(f"OTEL_{signal}_EXPORTER") == "none":
        return False
    endpoint = os.getenv(f"OTEL_EXPORTER_OTLP_{signal}_ENDPOINT") or os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    if not endpoint:
        return False
    if os.getenv("OTEL_DISCOVER_COLLECTOR", "").lower() == "true":
        host = urlsplit(endpoint).hostname
        if not host:
            return False
        try:
            socket.getaddrinfo(host, None)
        except socket.gaierror:
            return False
    return True


class Telemetry:
    def __init__(self) -> None:
        self.service = "app"
        self.trace_provider: TracerProvider | None = None
        self.metric_provider: MeterProvider | None = None
        self.tracer: trace.Tracer = trace.NoOpTracer()
        self.metrics = PipelineMetrics(NoOpMeter("sommelier"), 0.2)
        self.agents = AgentMetrics(NoOpMeter("sommelier"))

    def start(self, service: str, version: str, inference_delay: float = 0.2) -> None:
        resource = Resource.create(
            {
                "service.name": service,
                "service.version": version,
                "service.instance.id": os.getenv("OTEL_SERVICE_INSTANCE_ID")
                or socket.gethostname(),
            }
        ).merge(OTELResourceDetector().detect())
        self.service = str(resource.attributes["service.name"])
        if exporter_enabled("TRACES"):
            self.trace_provider = TracerProvider(resource=resource, shutdown_on_exit=False)
            self.trace_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(timeout=1)))
            self.tracer = self.trace_provider.get_tracer("sommelier")
        if exporter_enabled("METRICS"):
            reader = PeriodicExportingMetricReader(
                OTLPMetricExporter(timeout=1),
                export_interval_millis=int(os.getenv("OTEL_METRIC_EXPORT_INTERVAL", "5000")),
            )
            self.metric_provider = MeterProvider(
                resource=resource, metric_readers=[reader], shutdown_on_exit=False
            )
            meter = self.metric_provider.get_meter("sommelier")
            self.metrics = PipelineMetrics(meter, inference_delay)
            self.agents = AgentMetrics(meter)

    def stop(self) -> None:
        if self.trace_provider is not None:
            self.trace_provider.shutdown()
            self.trace_provider = None
        if self.metric_provider is not None:
            self.metric_provider.shutdown(timeout_millis=3000)
            self.metric_provider = None
        self.tracer = trace.NoOpTracer()
        self.metrics = PipelineMetrics(NoOpMeter("sommelier"), 0.2)
        self.agents = AgentMetrics(NoOpMeter("sommelier"))


telemetry: Telemetry = Telemetry()
