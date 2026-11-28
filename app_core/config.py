from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    return default if value is None else value.lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.2:3b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text:latest")
    embedding_dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "768"))
    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017")
    mongodb_database: str = os.getenv("MONGODB_DATABASE", "hybrid_rag")
    chroma_directory: str = os.getenv("CHROMA_DIRECTORY", "./data/chroma")
    data_directory: str = os.getenv("DATA_DIRECTORY", "./data")
    upload_directory: str = os.getenv("UPLOAD_DIRECTORY", "./data/uploads")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "2000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "300"))
    semantic_top_k: int = int(os.getenv("SEMANTIC_TOP_K", "3"))
    bm25_top_k: int = int(os.getenv("BM25_TOP_K", "3"))
    rrf_constant: int = int(os.getenv("RRF_CONSTANT", "60"))
    mmr_lambda: float = float(os.getenv("MMR_LAMBDA", "0.7"))
    final_context_count: int = int(os.getenv("FINAL_CONTEXT_COUNT", "3"))
    reranking_enabled: bool = env_bool("RERANKING_ENABLED", False)
    reranking_model: str = os.getenv("RERANKING_MODEL", "")
    reranking_top_k: int = int(os.getenv("RERANKING_TOP_K", "3"))
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "256"))
    llm_num_ctx: int = int(os.getenv("LLM_NUM_CTX", "2048"))
    llm_timeout: int = int(os.getenv("LLM_TIMEOUT", "600"))
    llm_connect_timeout: int = int(os.getenv("LLM_CONNECT_TIMEOUT", "10"))
    llm_keep_alive: str = os.getenv("LLM_KEEP_ALIVE", "10m")
    semantic_distance_threshold: float = float(os.getenv("SEMANTIC_DISTANCE_THRESHOLD", "0.45"))

    def ensure_directories(self) -> None:
        for value in (self.chroma_directory, self.data_directory, self.upload_directory):
            Path(value).mkdir(parents=True, exist_ok=True)
