import tomllib
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def project_version() -> str:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as source:
        return str(tomllib.load(source)["project"]["version"])


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        hide_input_in_errors=True,
        extra="ignore",
    )

    version: str = Field(default_factory=project_version, min_length=1)
    db_host: str = Field(default="localhost", min_length=1)
    db_port: int = Field(default=5432, ge=1, le=65535)
    db_name: str = Field(default="sommelier", min_length=1)
    db_user: str = Field(default="sommelier", min_length=1)
    db_password: SecretStr = Field(min_length=1)
    db_pool_size: int = Field(default=5, ge=1)
    db_timeout_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    mlflow_tracking_uri: str | None = Field(default=None, min_length=1)
    model_name: str = Field(default="tea-descriptor-extractor", min_length=1)
    model_alias: str = Field(default="champion", min_length=1)
    model_load_timeout_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    model_retry_seconds: float = Field(default=15.0, gt=0, allow_inf_nan=False)
    rabbitmq_url: SecretStr = Field(default=SecretStr("amqp://guest:guest@localhost:5672/"))
    task_queue: str = Field(default="descriptor-tasks", min_length=1)
    queue_max_length: int = Field(default=100, ge=0)
    delivery_limit: int = Field(default=3, ge=0)
    worker_concurrency: int = Field(default=4, ge=1)
    worker_prefetch: int | None = Field(default=None, ge=0)
    inference_delay_seconds: float = Field(default=0.2, ge=0, allow_inf_nan=False)
    publish_timeout_seconds: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    retry_delay_seconds: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    graceful_timeout_seconds: float = Field(default=20.0, gt=0, allow_inf_nan=False)

    @property
    def prefetch_count(self) -> int:
        return self.worker_concurrency if self.worker_prefetch is None else self.worker_prefetch
