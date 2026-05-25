from mem0.vector_stores.base import BaseVectorStore
from mem0.vector_stores.in_memory import InMemoryVectorStore

__all__ = ["BaseVectorStore", "InMemoryVectorStore"]


def get_vector_store(config, embedder):
    """Factory: return the vector store specified in config."""
    if config.provider == "in_memory":
        return InMemoryVectorStore(config, embedder)
    if config.provider == "chroma":
        from mem0.vector_stores.chroma import ChromaVectorStore
        return ChromaVectorStore(config, embedder)
    if config.provider == "qdrant":
        from mem0.vector_stores.qdrant import QdrantVectorStore
        return QdrantVectorStore(config, embedder)
    raise ValueError(f"Unknown vector store provider: {config.provider}")
