# settings.py
from typing import Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator

class Settings(BaseSettings):
    # ── App/CORS ───────────────────────────────────────────────────────────────
    app_name: str = "Owlearn AI Orchestrator"
    cors_allow_all: bool = True

    # ── Text generation (OpenAI) ──────────────────────────────────────────────
    openai_api_key: str = ""                          # OPENAI_API_KEY
    openai_model_text: str = "gpt-4o-mini"            # OPENAI_MODEL_TEXT

    # ── Image generation (Replicate) ─────────────────────────────────────────
    # 기존 값 유지
    replicate_api_token: Optional[str] = None         # REPLICATE_API_TOKEN
    model: str = "google/nano-banana"                 # 이미지 생성 기본 모델명
    num_outputs: int = 1

    # ── Story constraints (공통 고정값) ──────────────────────────────────────
    page_count: int = 4
    sentences_per_page: int = 2

    # ── Env mapping & load ───────────────────────────────────────────────────
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        env_prefix="",
        env_file_encoding="utf-8"
    )

    # 환경변수 이름 매핑
    @field_validator("openai_api_key", mode="before")
    def _alias_openai_key(cls, v):
        # OPENAI_API_KEY -> openai_api_key 로 매핑
        import os
        return v or os.getenv("OPENAI_API_KEY", "")

    @field_validator("openai_model_text", mode="before")
    def _alias_openai_model(cls, v):
        import os
        return v or os.getenv("OPENAI_MODEL_TEXT", "gpt-4o-mini")

    @field_validator("replicate_api_token", mode="before")
    def _alias_replicate_key(cls, v):
        import os
        return v or os.getenv("REPLICATE_API_TOKEN")

settings = Settings()