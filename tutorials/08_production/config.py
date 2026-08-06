"""
Production Configuration Management

Uses Pydantic Settings for type-safe, environment-aware configuration.
Supports dev/staging/prod environments with validation.
"""

import os
from typing import List, Optional
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # --- Application ---
    APP_NAME: str = "OneStop-AI-Suite"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: str = Field(default="development", pattern="^(development|staging|production)$")
    DEBUG: bool = Field(default=True)
    LOG_LEVEL: str = Field(default="INFO", pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$")
    
    # --- Server ---
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1
    TIMEOUT: int = 300
    
    # --- Security ---
    SECRET_KEY: str = Field(default="", min_length=32)
    API_KEY_HEADER: str = "X-API-Key"
    ALLOWED_ORIGINS: List[str] = Field(default=["*"])
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW: int = 60  # seconds
    
    # --- Database ---
    DATABASE_URL: str = Field(default="postgresql+asyncpg://postgres:postgres@localhost:5432/onestop_ai")
    DATABASE_POOL_SIZE: int = 10
    DATABASE_MAX_OVERFLOW: int = 20
    DATABASE_POOL_TIMEOUT: int = 30
    
    # --- Redis ---
    REDIS_URL: str = Field(default="redis://localhost:6379/0")
    REDIS_MAX_CONNECTIONS: int = 50
    
    # --- Vector Database ---
    VECTOR_DB_TYPE: str = Field(default="chromadb", pattern="^(chromadb|pinecone|weaviate|qdrant)$")
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    CHROMA_HOST: str = "localhost"
    CHROMA_PORT: int = 8000
    PINECONE_API_KEY: str = ""
    PINECONE_ENVIRONMENT: str = ""
    PINECONE_INDEX: str = "onestop-ai-suite"
    WEAVIATE_URL: str = ""
    WEAVIATE_API_KEY: str = ""
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = ""
    
    # --- LLM Providers ---
    DEFAULT_LLM_PROVIDER: str = Field(default="gemini", pattern="^(openai|anthropic|gemini|groq|ollama)$")
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    GOOGLE_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    
    # --- Default Models ---
    DEFAULT_CHAT_MODEL: str = "gemini-2.0-flash-exp"
    DEFAULT_EMBEDDING_MODEL: str = "models/gemini-embedding-001"
    DEFAULT_TEMPERATURE: float = 0.7
    DEFAULT_MAX_TOKENS: int = 4096
    
    # --- RAG Settings ---
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_RETRIEVAL: int = 10
    TOP_K_RERANK: int = 5
    SIMILARITY_THRESHOLD: float = 0.7
    ENABLE_HYDE: bool = True
    ENABLE_QUERY_EXPANSION: bool = True
    ENABLE_RERANKING: bool = True
    ENABLE_HYBRID_SEARCH: bool = True
    
    # --- Agent Settings ---
    MAX_AGENT_ITERATIONS: int = 10
    AGENT_TIMEOUT: int = 300
    ENABLE_MULTI_AGENT: bool = True
    
    # --- Observability ---
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_PROJECT: str = "onestop-ai-suite"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"
    
    PHOENIX_ENDPOINT: str = "http://localhost:6006"
    ENABLE_PHOENIX: bool = False
    
    OTEL_ENDPOINT: str = "http://localhost:4317"
    ENABLE_OTEL: bool = False
    
    PROMETHEUS_PORT: int = 9090
    ENABLE_PROMETHEUS: bool = True
    
    # --- Monitoring ---
    ENABLE_HEALTH_CHECKS: bool = True
    HEALTH_CHECK_INTERVAL: int = 30
    
    # --- File Upload ---
    MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10MB
    ALLOWED_FILE_TYPES: List[str] = Field(default=[".txt", ".pdf", ".md", ".docx", ".json"])
    UPLOAD_DIR: str = "./uploads"
    
    @field_validator("SECRET_KEY", mode="before")
    @classmethod
    def validate_secret_key(cls, v: str) -> str:
        if not v and os.getenv("ENVIRONMENT") == "production":
            raise ValueError("SECRET_KEY is required in production")
        return v or "dev-secret-key-change-in-production-min-32-chars"
    
    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def parse_origins(cls, v: str | List[str]) -> List[str]:
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",")]
        return v
    
    @field_validator("ALLOWED_FILE_TYPES", mode="before")
    @classmethod
    def parse_file_types(cls, v: str | List[str]) -> List[str]:
        if isinstance(v, str):
            return [ext.strip() for ext in v.split(",")]
        return v
    
    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"
    
    @property
    def is_development(self) -> bool:
        return self.ENVIRONMENT == "development"
    
    @property
    def database_url_sync(self) -> str:
        """Convert async URL to sync for Alembic"""
        return self.DATABASE_URL.replace("+asyncpg", "")


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance"""
    return Settings()


# Export for easy importing
settings = get_settings()