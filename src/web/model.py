import asyncio
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import mlflow
from mlflow import MlflowClient, pyfunc
from pydantic import BaseModel
from starlette.datastructures import State

from src.web.health import ComponentHealth
from src.web.logging import log_event
from src.web.settings import Settings

PROBE_TEXT: str = "Sweet and floral with a smooth, lingering finish."


class ModelInfo(BaseModel):
    name: str
    alias: str
    version: str
    run_id: str | None


class Predictor(Protocol):
    def predict(self, model_input: list[str]) -> list[dict[str, float]]: ...


@dataclass(frozen=True)
class LoadedModel:
    info: ModelInfo
    predictor: Predictor


ModelLoader = Callable[[Settings], LoadedModel]


def load_from_registry(settings: Settings) -> LoadedModel:
    """Resolve the configured alias to a version and load exactly that version.

    Resolving first means the version reported by the service is the one that
    was loaded, even if the alias moves while the model is downloading.

    Args:
        settings: Settings - tracking URI, registered model name and alias

    Return:
        LoadedModel: the pyfunc model with its registry coordinates
    """
    if settings.mlflow_tracking_uri is None:
        raise ValueError("APP_MLFLOW_TRACKING_URI is not set")
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()
    version = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    model = pyfunc.load_model(f"models:/{settings.model_name}/{version.version}")
    info = ModelInfo(
        name=settings.model_name,
        alias=settings.model_alias,
        version=str(version.version),
        run_id=version.run_id,
    )
    return LoadedModel(info=info, predictor=model)


async def load_model(
    settings: Settings, loader: ModelLoader, attempt: int = 1
) -> LoadedModel | None:
    """Try to load the serving model without letting a failure stop the service.

    Args:
        settings: Settings - model coordinates and load timeout
        loader: ModelLoader - blocking function that fetches the model
        attempt: int - attempt number reported in the logs

    Return:
        LoadedModel | None: the model, or None when it is not configured or failed to load
    """
    if settings.mlflow_tracking_uri is None:
        return None
    started = perf_counter()
    coordinates = {
        "model_name": settings.model_name,
        "model_alias": settings.model_alias,
        "attempt": attempt,
    }
    try:
        async with asyncio.timeout(settings.model_load_timeout_seconds):
            loaded = await asyncio.to_thread(loader, settings)
    except TimeoutError:
        log_event("model_load_failed", level=logging.ERROR, error_type="timeout", **coordinates)
        return None
    except Exception as error:
        log_event(
            "model_load_failed",
            level=logging.ERROR,
            error_type=type(error).__name__,
            **coordinates,
        )
        return None
    log_event(
        "model_loaded",
        duration_ms=round((perf_counter() - started) * 1000, 3),
        attempt=attempt,
        **loaded.info.model_dump(),
    )
    return loaded


async def keep_loading(state: State, settings: Settings, loader: ModelLoader) -> None:
    """Retry a failed startup load until the first success, then stop for good.

    The model is still loaded once per process: after a success nothing reloads it,
    so a moved alias takes effect only after a restart.

    Args:
        state: State - application state whose `model` is filled on success
        settings: Settings - model coordinates and retry interval
        loader: ModelLoader - blocking function that fetches the model
    """
    attempt = 1
    while state.model is None:
        await asyncio.sleep(settings.model_retry_seconds)
        attempt += 1
        state.model = await load_model(settings, loader, attempt)


async def predict(model: LoadedModel, text: str, timeout_seconds: float) -> dict[str, float]:
    async with asyncio.timeout(timeout_seconds):
        predictions = await asyncio.to_thread(model.predictor.predict, [text])
    return predictions[0]


async def check_model(model: LoadedModel | None, timeout_seconds: float) -> ComponentHealth:
    """Run one probe inference so the health check covers the model end to end.

    Args:
        model: LoadedModel | None - the serving model, if loaded
        timeout_seconds: float - deadline for the probe

    Return:
        ComponentHealth: registry version and probe time, or a public failure category
    """
    if model is None:
        return ComponentHealth(status="error", response_time_ms=0.0, error="not_loaded")
    started = perf_counter()
    timed_out = False
    try:
        await predict(model, PROBE_TEXT, timeout_seconds)
    except TimeoutError:
        timed_out = True
    return ComponentHealth(
        status="error" if timed_out else "ok",
        version=None if timed_out else model.info.version,
        response_time_ms=round((perf_counter() - started) * 1000, 3),
        error="timeout" if timed_out else None,
    )
