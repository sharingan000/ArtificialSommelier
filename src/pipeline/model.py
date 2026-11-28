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

from src.web.logging import log_event
from src.web.settings import Settings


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


def load_from_registry(settings: Settings, version_number: str | None = None) -> LoadedModel:
    """Resolve the configured alias to a version and load exactly that version.

    Resolving first means the version reported by the service is the one that
    was loaded, even if the alias moves while the model is downloading.

    Args:
        settings: Settings - tracking URI, registered model name and alias
        version_number: str | None - explicit version that bypasses the alias

    Return:
        LoadedModel: the pyfunc model with its registry coordinates
    """
    if settings.mlflow_tracking_uri is None:
        raise ValueError("APP_MLFLOW_TRACKING_URI is not set")
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()
    version = (
        client.get_model_version(settings.model_name, version_number)
        if version_number is not None
        else client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    )
    model = pyfunc.load_model(f"models:/{settings.model_name}/{version.version}")
    info = ModelInfo(
        name=settings.model_name,
        alias=settings.model_alias if version_number is None else "none",
        version=str(version.version),
        run_id=version.run_id,
    )
    return LoadedModel(info=info, predictor=model)


async def load_model(settings: Settings, loader: ModelLoader, attempt: int) -> LoadedModel | None:
    """Try to load the serving model once, reporting a failure instead of raising it.

    Args:
        settings: Settings - model coordinates and load timeout
        loader: ModelLoader - blocking function that fetches the model
        attempt: int - attempt number reported in the logs

    Return:
        LoadedModel | None: the model, or None when this attempt failed
    """
    started = perf_counter()
    try:
        async with asyncio.timeout(settings.model_load_timeout_seconds):
            loaded = await asyncio.to_thread(loader, settings)
    except Exception as error:
        log_event(
            "model_load_failed",
            level=logging.ERROR,
            error_type="timeout" if isinstance(error, TimeoutError) else type(error).__name__,
            model_name=settings.model_name,
            model_alias=settings.model_alias,
            attempt=attempt,
        )
        return None
    log_event(
        "model_loaded",
        duration_ms=round((perf_counter() - started) * 1000, 3),
        attempt=attempt,
        **loaded.info.model_dump(),
    )
    return loaded


async def load_until_ready(settings: Settings, loader: ModelLoader) -> LoadedModel:
    """Retry the load until the first success; nothing reloads the model afterwards.

    The worker consumes no messages before this returns, so a missing registry or
    alias delays processing instead of failing tasks.

    Args:
        settings: Settings - model coordinates and retry interval
        loader: ModelLoader - blocking function that fetches the model

    Return:
        LoadedModel: the model used for the whole life of the process
    """
    attempt = 1
    while (model := await load_model(settings, loader, attempt)) is None:
        await asyncio.sleep(settings.model_retry_seconds)
        attempt += 1
    return model
