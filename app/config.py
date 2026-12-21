from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "NLP Text Analytics Pipeline"
    app_version: str = "1.2.0"
    environment: str = "development"

    llm_api_key: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 8.0

    data_dir: Path = Path("data")
    sql_dir: Path = Path("sql")
    max_text_length: int = 10000
    pipeline_max_concurrency: int = 4

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_enriched_dir(self) -> Path:
        return self.data_dir / "silver" / "enriched"

    @property
    def silver_quarantine_dir(self) -> Path:
        return self.data_dir / "silver" / "quarantine"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def warehouse_path(self) -> Path:
        return self.gold_dir / "warehouse.duckdb"

    @property
    def schema_sql_path(self) -> Path:
        return self.sql_dir / "schema.sql"

    @property
    def analytics_sql_path(self) -> Path:
        return self.sql_dir / "analytics.sql"


@lru_cache
def get_settings() -> Settings:
    return Settings()