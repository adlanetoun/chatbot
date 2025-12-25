"""
🔌 Embeddings Module
=====================
Custom Jina AI embeddings integration for LangChain.
"""

import requests
from langchain.embeddings.base import Embeddings


class JinaEmbeddings(Embeddings):
    """
    Jina AI Embeddings wrapper for LangChain.
    
    Attributes:
        api_key: Jina AI API key
        model: Embedding model name
        endpoint: API endpoint URL
    """
    
    def __init__(
        self, 
        api_key: str, 
        model: str = "jina-embeddings-v2-base-en"
    ):
        self.api_key = api_key
        self.model = model
        self.endpoint = "https://api.jina.ai/v1/embeddings"
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents."""
        response = requests.post(
            self.endpoint,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            json={"input": texts, "model": self.model},
            timeout=30
        )
        response.raise_for_status()
        return [item["embedding"] for item in response.json()["data"]]
    
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text."""
        return self.embed_documents([text])[0]
