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
    inference_timeout_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False)
