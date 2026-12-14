import os
from dataclasses import dataclass


class ConfigError(ValueError):
    """Raised when environment configuration is invalid."""


@dataclass(frozen=True)
class Settings:
    app_env: str
    max_text_length: int
    model_type: str


def load_settings() -> Settings:
    app_env = os.getenv("APP_ENV", "production").strip().lower()
    model_type = os.getenv("MODEL_TYPE", "svm").strip().lower()
    raw_max_len = os.getenv("MAX_TEXT_LENGTH", "1000").strip()

    try:
        max_text_length = int(raw_max_len)
    except ValueError as exc:
        raise ConfigError("MAX_TEXT_LENGTH must be an integer.") from exc

    if not 10 <= max_text_length <= 10000:
        raise ConfigError("MAX_TEXT_LENGTH must be between 10 and 10000.")

    if model_type not in {"svm", "decision_tree"}:
        raise ConfigError("MODEL_TYPE must be 'svm' or 'decision_tree'.")

    return Settings(
        app_env=app_env,
        max_text_length=max_text_length,
        model_type=model_type,
    )
