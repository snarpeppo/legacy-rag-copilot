"""Application settings for the copilot."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from the environment and an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    opencode_api_key: str = ""
    chat_url: str = "https://opencode.ai/zen/go/v1/chat/completions"
    embeddings_url: str = "https://opencode.ai/inference/go/openai/v1/embeddings"
    usage_url: str = "https://opencode.ai/zen/go/v1/usage"
    opencode_model: str = "deepseek-v4.1-flash"
    embedding_model: str = "text-embedding-3-small"
    user_agent: str = "gb-capstone/0.1"
    data_dir: Path = Path("data")
    database_path: Path = Path("data/copilot.sqlite3")
    request_timeout_s: float = 30.0

    def require_api_key(self) -> str:
        """Return the API key or fail with a clear configuration error."""
        api_key = self.opencode_api_key.strip()
        if not api_key:
            raise ValueError(
                "OPENCODE_API_KEY is not set; provide it in the environment or .env"
            )
        return api_key
