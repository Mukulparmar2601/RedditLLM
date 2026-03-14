from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # Model
    MODEL_NAME: str = "mistralai/Mistral-7B-Instruct-v0.3"
    MAX_NEW_TOKENS: int = 1024
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    REPETITION_PENALTY: float = 1.15

    # LoRA
    LORA_R: int = 16
    LORA_ALPHA: int = 32
    LORA_DROPOUT: float = 0.05
    LORA_PATH: str = "Mukul2601/redditllm-mistral-lora"

    # Embeddings & Retrieval
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    TOP_K_RETRIEVAL: int = 50
    TOP_K_RERANK: int = 10
    BM25_WEIGHT: float = 0.3
    DENSE_WEIGHT: float = 0.7

    # Vector DB
    QDRANT_URL: str = ":memory:"
    COLLECTION_NAME: str = "reddit_knowledge"
    VECTOR_SIZE: int = 384

    # Server
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    class Config:
        env_file = ".env"

settings = Settings()