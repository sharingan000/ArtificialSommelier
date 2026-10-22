from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from src.web.settings import Settings, project_version

pytestmark = pytest.mark.usefixtures("clean_app_environment")


def test_local_defaults_use_project_version() -> None:
    settings = Settings(_env_file=None, db_password=SecretStr("test-password"))
    assert settings.version == project_version()
    assert settings.db_port == 5432
    assert settings.db_pool_size == 5
    assert settings.db_timeout_seconds == 5.0


def test_environment_overrides_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "APP_DB_PASSWORD=file-password\nAPP_VERSION=file-version\nAPP_DB_PORT=6543\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("APP_DB_PASSWORD", "environment-password")
    monkeypatch.setenv("APP_VERSION", "environment-version")
    settings = Settings(_env_file=env_file)
    assert settings.version == "environment-version"
    assert settings.db_password.get_secret_value() == "environment-password"
    assert settings.db_port == 6543


def test_password_is_required() -> None:
    with pytest.raises(ValidationError, match="db_password"):
        Settings(_env_file=None)


def test_secret_is_hidden_in_representations_and_validation_errors() -> None:
    secret = "do-not-print-this-secret"
    settings = Settings(_env_file=None, db_password=SecretStr(secret))
    assert secret not in repr(settings)
    assert secret not in settings.model_dump_json()
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None, db_password=SecretStr(secret), db_port=0)
    assert secret not in str(error.value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("db_port", 0),
        ("db_port", 65536),
        ("db_port", "not-a-port"),
        ("db_pool_size", 0),
        ("db_timeout_seconds", 0),
        ("db_timeout_seconds", -1),
        ("db_timeout_seconds", float("inf")),
        ("db_timeout_seconds", float("nan")),
        ("db_password", ""),
        ("db_host", ""),
        ("db_name", ""),
        ("db_user", ""),
        ("version", ""),
    ],
)
def test_invalid_settings_are_rejected(field: str, value: object) -> None:
    values: dict[str, object] = {"db_password": SecretStr("test-password"), field: value}
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, **values)


def test_dotenv_keys_of_other_services_are_ignored(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "APP_DB_PASSWORD=file-password\nMLFLOW_DB_PASSWORD=other\nRABBITMQ_PASSWORD=broker\n",
        encoding="utf-8",
    )
    assert Settings(_env_file=env_file).db_password.get_secret_value() == "file-password"
