from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RIZQEN AI API"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    model_base_url: str = ""
    model_api_key: str = ""
    model_name: str = ""
    model_timeout_seconds: float = 60.0

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def provider_configured(self) -> bool:
        return bool(self.model_base_url.strip() and self.model_name.strip())


settings = Settings()
