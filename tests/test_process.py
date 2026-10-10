import json
import time
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.web import model as model_module
from src.web.main import create_app
from src.web.model import LoadedModel, ModelInfo, load_from_registry
from src.web.settings import Settings

INFO = ModelInfo(name="tea-descriptor-extractor", alias="champion", version="2", run_id="run-2")


class FakePredictor:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls: list[list[str]] = []

    def predict(self, model_input: list[str]) -> list[dict[str, float]]:
        self.calls.append(model_input)
        time.sleep(self.delay)
        return [{"floral": 0.6, "sweet": 0.9, "creamy": 0.6} for _ in model_input]


@pytest.fixture
def settings(clean_app_environment: None) -> Settings:
    return Settings(
        _env_file=None,
        db_password=SecretStr("test-password"),
        mlflow_tracking_uri="http://mlflow.test",
        model_load_timeout_seconds=1.0,
        inference_timeout_seconds=1.0,
    )


@pytest.fixture
def predictor() -> FakePredictor:
    return FakePredictor()


@pytest.fixture
def client(settings: Settings, pool: MagicMock, predictor: FakePredictor) -> Iterator[TestClient]:
    loader = MagicMock(return_value=LoadedModel(info=INFO, predictor=predictor))
    with TestClient(create_app(settings, loader)) as client:
        yield client
    loader.assert_called_once_with(settings)


def test_process_returns_sorted_descriptors_and_model_version(
    client: TestClient, predictor: FakePredictor
) -> None:
    response = client.post("/api/v1/process", json={"text": "  floral and sweet  "})

    assert response.status_code == 200
    assert response.json() == {
        "descriptors": [
            {"name": "sweet", "score": 0.9},
            {"name": "creamy", "score": 0.6},
            {"name": "floral", "score": 0.6},
        ],
        "model": INFO.model_dump(),
    }
    assert predictor.calls == [["floral and sweet"]]


@pytest.mark.parametrize("text", ["", "   ", "x" * 5001])
def test_process_rejects_empty_and_oversized_text(client: TestClient, text: str) -> None:
    assert client.post("/api/v1/process", json={"text": text}).status_code == 422


def test_health_includes_model_probe(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    model = response.json()["components"]["model"]
    assert model["status"] == "ok"
    assert model["version"] == "2"
    assert model["response_time_ms"] >= 0


def test_model_is_optional_when_tracking_is_not_configured(
    settings: Settings, pool: MagicMock
) -> None:
    settings.mlflow_tracking_uri = None
    loader = MagicMock()
    with TestClient(create_app(settings, loader)) as client:
        assert client.post("/api/v1/process", json={"text": "floral"}).status_code == 503
        health = client.get("/api/v1/health")
    loader.assert_not_called()
    assert health.status_code == 200
    assert "model" not in health.json()["components"]


def test_failed_model_load_keeps_service_running(
    settings: Settings, pool: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    loader = MagicMock(side_effect=ConnectionError("private-registry-details"))
    with TestClient(create_app(settings, loader)) as client:
        process = client.post("/api/v1/process", json={"text": "floral"})
        health = client.get("/api/v1/health")
        liveness = client.get("/healthz")
    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines()]

    assert process.status_code == 503
    assert process.json() == {"detail": "model_unavailable"}
    assert health.status_code == 503
    assert health.json()["components"]["model"]["error"] == "not_loaded"
    assert liveness.status_code == 200
    failure = next(record for record in records if record["event"] == "model_load_failed")
    assert failure["error_type"] == "ConnectionError"
    assert "private-registry-details" not in output


def test_slow_model_load_times_out(
    settings: Settings, pool: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    settings.model_load_timeout_seconds = 0.05
    loader = MagicMock(side_effect=lambda _: time.sleep(0.5))
    with TestClient(create_app(settings, loader)) as client:
        assert client.post("/api/v1/process", json={"text": "floral"}).status_code == 503
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    failure = next(record for record in records if record["event"] == "model_load_failed")
    assert failure["error_type"] == "timeout"


def test_slow_inference_returns_503(settings: Settings, pool: MagicMock) -> None:
    settings.inference_timeout_seconds = 0.05
    slow = LoadedModel(info=INFO, predictor=FakePredictor(delay=0.5))
    with TestClient(create_app(settings, MagicMock(return_value=slow))) as client:
        process = client.post("/api/v1/process", json={"text": "floral"})
        health = client.get("/api/v1/health")
    assert process.status_code == 503
    assert process.json() == {"detail": "inference_timeout"}
    assert health.json()["components"]["model"]["error"] == "timeout"


def test_logs_report_model_version_without_request_text(
    settings: Settings, pool: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    loaded = LoadedModel(info=INFO, predictor=FakePredictor())
    with TestClient(create_app(settings, MagicMock(return_value=loaded))) as client:
        response = client.post("/api/v1/process", json={"text": "private tasting note"})
    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines()]

    started = next(record for record in records if record["event"] == "application_started")
    inference = next(record for record in records if record["event"] == "model_inference")
    assert started["model_version"] == "2"
    assert inference["model_version"] == "2"
    assert inference["request_id"] == response.headers["x-request-id"]
    assert inference["descriptors"] == 3
    assert "private tasting note" not in output


def test_registry_loader_resolves_alias_before_loading(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = MagicMock()
    client.get_model_version_by_alias.return_value = SimpleNamespace(version=7, run_id="run-7")
    monkeypatch.setattr(model_module, "MlflowClient", MagicMock(return_value=client))
    load = MagicMock(return_value=FakePredictor())
    monkeypatch.setattr(model_module, "pyfunc", SimpleNamespace(load_model=load))
    monkeypatch.setattr(model_module.mlflow, "set_tracking_uri", MagicMock())

    loaded = load_from_registry(settings)

    client.get_model_version_by_alias.assert_called_once_with(
        "tea-descriptor-extractor", "champion"
    )
    load.assert_called_once_with("models:/tea-descriptor-extractor/7")
    assert loaded.info == ModelInfo(
        name="tea-descriptor-extractor", alias="champion", version="7", run_id="run-7"
    )


def test_registry_loader_requires_tracking_uri(settings: Settings) -> None:
    settings.mlflow_tracking_uri = None
    with pytest.raises(ValueError, match="APP_MLFLOW_TRACKING_URI"):
        load_from_registry(settings)


def test_failed_startup_load_is_retried_in_background(settings: Settings, pool: MagicMock) -> None:
    settings.model_retry_seconds = 0.05
    loaded = LoadedModel(info=INFO, predictor=FakePredictor())
    loader = MagicMock(side_effect=[ConnectionError("registry down"), loaded])
    with TestClient(create_app(settings, loader)) as client:
        assert client.post("/api/v1/process", json={"text": "floral"}).status_code == 503
        deadline = time.monotonic() + 5
        while client.app.state.model is None and time.monotonic() < deadline:
            time.sleep(0.02)
        response = client.post("/api/v1/process", json={"text": "floral"})
    assert response.status_code == 200
    assert response.json()["model"]["version"] == "2"
    assert loader.call_count == 2


def test_retry_stops_on_shutdown(settings: Settings, pool: MagicMock) -> None:
    settings.model_retry_seconds = 0.01
    loader = MagicMock(side_effect=ConnectionError("registry down"))
    with TestClient(create_app(settings, loader)):
        time.sleep(0.1)
    calls = loader.call_count
    time.sleep(0.1)
    assert loader.call_count == calls >= 2
