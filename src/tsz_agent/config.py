from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TSZ_AGENT_", env_file=".env", extra="ignore")

    database_url: SecretStr
    api_token: SecretStr
    tsz_base_url: AnyHttpUrl
    tsz_service_token: SecretStr
    deepseek_api_key: SecretStr | None = Field(default=None, validation_alias="DEEPSEEK_API_KEY")
    supervisor_enabled: bool = False
    multiselect_review_enabled: bool = False
    supervisor_run_limit: int = Field(default=12, ge=1, le=50)
    supervisor_model_url: str = "https://api.deepseek.com"
    dictionary_search_key: SecretStr | None = None
    merriam_webster_api_key: SecretStr | None = None
    youdao_public_lookup_enabled: bool = False
    deepseek_model: Literal["deepseek-flash"] = "deepseek-flash"
    entry_assistant_model: Literal["deepseek-flash", "deepseek-v4.1-flash-free"] | None = None
    opencode_server_url: AnyHttpUrl | None = None
    opencode_server_password: SecretStr | None = None
    chatgpt_enabled: bool = True
    chatgpt_login_mode: Literal["local", "ssh"] = "local"
    chatgpt_auth_dir: Path = Field(
        default_factory=lambda: Path("~/.config/tsz-agent/chatgpt").expanduser()
    )
    lease_seconds: int = Field(default=180, ge=30, le=1800)
    request_timeout_seconds: int = Field(default=90, ge=5, le=600)
    job_timeout_seconds: int = Field(default=300, ge=30, le=1800)
    max_attempts: int = Field(default=3, ge=1, le=5)
    poll_seconds: float = Field(default=2, ge=0.1, le=60)
    model_request_limit: int = Field(default=6, ge=2, le=6)
    output_token_limit: int = Field(default=6000, ge=500, le=12000)

    @field_validator("database_url")
    @classmethod
    def database_scheme(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().startswith("postgresql+psycopg://"):
            raise ValueError("database_url must use postgresql+psycopg")
        return value

    @field_validator("api_token", "tsz_service_token")
    @classmethod
    def strong_service_token(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < 32:
            raise ValueError("service token must contain at least 32 characters")
        return value
