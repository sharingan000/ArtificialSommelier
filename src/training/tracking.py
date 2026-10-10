"""MLflow connection settings shared by every training entry point."""

from __future__ import annotations

import os
import sys

import mlflow

EXPERIMENT: str = "tea-descriptors"
EDA_EXPERIMENT: str = "tea-descriptors-eda"
MODEL_NAME: str = "tea-descriptor-extractor"
DEFAULT_TRACKING_URI: str = "http://127.0.0.1:5000"


def configure(experiment: str = EXPERIMENT) -> str:
    """Point MLflow at the tracking server and an experiment.

    Artifacts are proxied by the server, so presigned downloads, which would
    send the client straight to the internal object store address, are off.
    Standard output is switched to UTF-8 because MLflow prints an emoji when a
    run ends; on a Windows code page that print fails and leaves the run RUNNING.

    Args:
        experiment: str - experiment name, created when missing

    Return:
        str: the experiment id
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    return mlflow.set_experiment(experiment).experiment_id
