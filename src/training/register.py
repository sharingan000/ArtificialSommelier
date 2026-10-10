"""Register trained runs in the Model Registry and move aliases between versions.

Run:
    python -m src.training.register register <run_id> [--alias champion]
    python -m src.training.register alias <alias> <version>
    python -m src.training.register show
"""

from __future__ import annotations

import argparse

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion

from src.training import tracking

COPIED_METRICS: tuple[str, ...] = ("cv_micro_f1", "micro_f1", "micro_precision", "micro_recall")


def register(run_id: str, alias: str | None = None) -> ModelVersion:
    """Create a registry version from a run's model and record where it came from.

    Args:
        run_id: str - run that logged the model under the artifact path "model"
        alias: str | None - alias to point at the new version

    Return:
        ModelVersion: the created version
    """
    client = MlflowClient()
    run = client.get_run(run_id)
    version = mlflow.register_model(f"runs:/{run_id}/model", tracking.MODEL_NAME)
    tags = {
        "run_name": run.info.run_name or "",
        "model_kind": run.data.params.get("model", ""),
        "train_data_sha256": run.data.tags.get("data.train.sha256", ""),
        "git_commit": run.data.tags.get("mlflow.source.git.commit", ""),
    } | {
        (name if name.startswith("cv_") else f"test_{name}"): f"{run.data.metrics[name]:.4f}"
        for name in COPIED_METRICS
        if name in run.data.metrics
    }
    for key, value in tags.items():
        client.set_model_version_tag(tracking.MODEL_NAME, version.version, key, value)
    client.update_model_version(
        tracking.MODEL_NAME, version.version, description=run.data.tags.get("mlflow.note.content")
    )
    if alias:
        set_alias(alias, version.version)
    return version


def set_alias(alias: str, version: str) -> None:
    MlflowClient().set_registered_model_alias(tracking.MODEL_NAME, alias, version)


def show() -> None:
    client = MlflowClient()
    model = client.get_registered_model(tracking.MODEL_NAME)
    by_version: dict[str, list[str]] = {}
    for alias, version in model.aliases.items():
        by_version.setdefault(version, []).append(alias)
    for version in sorted(
        client.search_model_versions(f"name='{tracking.MODEL_NAME}'"), key=lambda v: int(v.version)
    ):
        aliases = ", ".join(by_version.get(version.version, [])) or "-"
        print(
            f"v{version.version}  {version.tags.get('run_name', ''):<26} "
            f"cv_micro_f1={version.tags.get('cv_micro_f1', '?'):<7} "
            f"test_micro_f1={version.tags.get('test_micro_f1', '?'):<7} aliases: {aliases}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register_command = commands.add_parser("register")
    register_command.add_argument("run_id")
    register_command.add_argument("--alias")
    alias_command = commands.add_parser("alias")
    alias_command.add_argument("alias")
    alias_command.add_argument("version")
    commands.add_parser("show")
    arguments = parser.parse_args()

    tracking.configure()
    if arguments.command == "register":
        version = register(arguments.run_id, arguments.alias)
        print(f"registered {tracking.MODEL_NAME} v{version.version}")
    elif arguments.command == "alias":
        set_alias(arguments.alias, arguments.version)
    show()


if __name__ == "__main__":
    main()
