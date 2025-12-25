"""
📦 Configuration Module
========================
Centralized configuration for the Traffic Law Chatbot.
Loads settings from environment variables.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Application configuration settings."""
    
    # ─────────────────────────────────────
    # PATH SETTINGS
    # ─────────────────────────────────────
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    VECTOR_DB_PATH = PROCESSED_DATA_DIR / "faiss_index"
    
    # ─────────────────────────────────────
    # GROQ API (Chat)
    # ─────────────────────────────────────
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    MODEL_CHAT = os.getenv("MODEL_CHAT", "llama-3.3-70b-versatile")
    
    # ─────────────────────────────────────
    # JINA AI (Embeddings)
    # ─────────────────────────────────────
    JINA_API_KEY = os.getenv("JINA_API_KEY")
    MODEL_EMBEDDING = os.getenv("MODEL_EMBEDDING", "jina-embeddings-v2-base-en")
    
    # ─────────────────────────────────────
    # PROCESSING SETTINGS
    # ─────────────────────────────────────
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
    
    @classmethod
    def validate(cls) -> list[str]:
        """Validate required configuration. Returns list of missing items."""
        missing = []
        if not cls.GROQ_API_KEY:
            missing.append("GROQ_API_KEY")
        if not cls.JINA_API_KEY:
            missing.append("JINA_API_KEY")
        return missing
