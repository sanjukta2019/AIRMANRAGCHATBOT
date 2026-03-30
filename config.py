from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    # Paths
    DATA_DIR: Path = Path("store")
    UPLOAD_DIR: Path = Path("uploads")
    FAISS_INDEX_PATH: Path = DATA_DIR / "index.faiss"
    META_PATH: Path = DATA_DIR / "meta.json"

    # Embeddings model
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Chunking
    CHUNK_SIZE_CHARS: int = 800
    CHUNK_OVERLAP_CHARS: int = 200

    # RAG thresholds
    TOP_K: int = 5
    MIN_SIMILARITY: float = 0.35  # cosine similarity threshold

settings = Settings()
settings.DATA_DIR.mkdir(exist_ok=True, parents=True)
settings.UPLOAD_DIR.mkdir(exist_ok=True, parents=True)
