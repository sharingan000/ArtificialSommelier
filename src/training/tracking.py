"""MLflow connection settings shared by every training entry point."""

from __future__ import annotations

import os

import mlflow

EXPERIMENT: str = "tea-descriptors"
MODEL_NAME: str = "tea-descriptor-extractor"
DEFAULT_TRACKING_URI: str = "http://127.0.0.1:5000"


def configure() -> str:
    """Point MLflow at the tracking server and the project experiment.

    Artifacts are proxied by the server, so presigned downloads, which would
    send the client straight to the internal object store address, are off.

    Return:
        str: the experiment id
    """
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    return mlflow.set_experiment(EXPERIMENT).experiment_id
