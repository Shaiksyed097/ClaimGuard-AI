# backend/config.py
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import model_validator

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = BASE_DIR / "prompts"


class Settings(BaseSettings):
    APP_NAME: str = "ClaimGuard AI"
    ENVIRONMENT: str = "development"
    DATABASE_URL: str = f"sqlite:///{(BASE_DIR / 'claimguard.db').as_posix()}"
    SECRET_KEY: str = "claimguard-dev-secret-key-2026"
    @model_validator(mode="after")
    def validate_production_secret(self):
        if self.ENVIRONMENT.strip().lower() == "production":
            if (
                self.SECRET_KEY == "claimguard-dev-secret-key-2026"
                or len(self.SECRET_KEY) < 32
            ):
                raise ValueError(
                    "Production requires a SECRET_KEY of at least 32 characters."
                )
        return self
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 480

    # AI Provider Keys & Models
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3-flash-preview"

    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-20b"

    OPENAI_COMPAT_API_KEY: str = ""
    OPENAI_COMPAT_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENAI_COMPAT_MODEL: str = "mistralai/mistral-small-3.1-24b-instruct"

    OLLAMA_BASE_URL: str = "http://localhost:11434/v1"
    OLLAMA_MODEL: str = "llama3.2"

    # Guardrails, Token & Budget Caps
    DAILY_BUDGET_USD: float = 5.00
    USER_BUDGET_USD: float = 1.00
    MAX_INPUT_TOKENS: int = 6000
    CHUNK_SIZE_TOKENS: int = 2500
    MAX_SCHEMA_RETRIES: int = 2
    API_TIMEOUT_SECONDS: int = 25

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

# Token pricing per 1,000,000 tokens (USD) for FinOps tracking (Phase 10)
MODEL_PRICING_PER_1M = {
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "openai/gpt-oss-20b": {"input": 0.075, "output": 0.30},
    "qwen/qwen3.8-27b": {"input": 0.80, "output": 4.00},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    "mistralai/mistral-small-3.1-24b-instruct:free": {"input": 0.05, "output": 0.15},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "llama3.2": {"input": 0.00, "output": 0.00},
}