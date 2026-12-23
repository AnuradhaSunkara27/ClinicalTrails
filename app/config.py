"""Centralized configuration for Clinical Trials Knowledge Base."""

import os
from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Core Application
    APP_NAME: str = "Clinical Trials Knowledge Base"
    VERSION: str = "1.0.0"
    ENVIRONMENT: str = Field(default="development", description="development | staging | production | test")
    DEBUG: bool = False
    PORT: int = 8000
    STREAMLIT_PORT: int = 8501
    LOG_LEVEL: str = "INFO"

    # Directory Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    SAMPLE_DOCS_DIR: Path = DATA_DIR / "sample_documents"
    LOCAL_VECTOR_STORE_FILE: Path = DATA_DIR / "vector_store.json"
    LOCAL_GRAPH_STORE_FILE: Path = DATA_DIR / "graph_store.json"
    SEMANTIC_CACHE_FILE: Path = DATA_DIR / "semantic_cache.json"
    METRICS_FILE: Path = DATA_DIR / "metrics.json"

    # ClinicalTrials.gov API
    CLINICAL_TRIALS_API_BASE: str = "https://clinicaltrials.gov/api/v2"
    DEFAULT_PAGE_SIZE: int = 50
    MAX_RECORDS_DEFAULT: int = 100

    # AWS Configuration
    AWS_REGION: str = Field(default="us-east-1")
    AWS_ACCESS_KEY_ID: Optional[str] = Field(default=None)
    AWS_SECRET_ACCESS_KEY: Optional[str] = Field(default=None)
    S3_BUCKET_NAME: str = Field(default="clinical-trials-knowledge-base-bucket")
    BEDROCK_MODEL_ID: str = Field(default="anthropic.claude-3-5-sonnet-20241022-v2:0")
    BEDROCK_EMBEDDING_MODEL_ID: str = Field(default="amazon.titan-embed-text-v2:0")

    # Pinecone Vector Store
    PINECONE_API_KEY: Optional[str] = Field(default=None)
    PINECONE_INDEX_NAME: str = Field(default="clinical-trials-index")
    PINECONE_ENVIRONMENT: str = Field(default="us-east-1")

    # Neo4j Knowledge Graph
    NEO4J_URI: str = Field(default="bolt://localhost:7687")
    NEO4J_USERNAME: str = Field(default="neo4j")
    NEO4J_PASSWORD: str = Field(default="password")

    # Observability & Monitoring
    LANGSMITH_API_KEY: Optional[str] = Field(default=None)
    LANGSMITH_TRACING: bool = Field(default=False)
    LANGSMITH_PROJECT: str = Field(default="clinical-trials-knowledge-base")
    MLFLOW_TRACKING_URI: Optional[str] = Field(default=None)

    # RAG & Semantic Cache
    CHUNK_SIZE: int = 600
    CHUNK_OVERLAP: int = 100
    SEMANTIC_CACHE_THRESHOLD: float = 0.88
    MAX_RETRIEVAL_RESULTS: int = 8

    # Safe Guardrails
    RESEARCH_DISCLAIMER: str = (
        "This platform provides clinical trial research information for educational and research "
        "purposes only. It does not provide medical advice, diagnosis, or treatment recommendations. "
        "Please consult a qualified healthcare professional for medical decisions."
    )


settings = Settings()

# Ensure necessary directories exist
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.SAMPLE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
