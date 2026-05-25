from mem0.embeddings.base import BaseEmbedder
from mem0.embeddings.openai import OpenAIEmbedder
from mem0.embeddings.local import LocalEmbedder

__all__ = ["BaseEmbedder", "OpenAIEmbedder", "LocalEmbedder"]


def get_embedder(config):
    """Factory: return the embedder specified in config."""
    if config.provider == "openai":
        return OpenAIEmbedder(config)
    if config.provider in ("sentence_transformers", "ollama"):
        return LocalEmbedder(config)
    raise ValueError(f"Unknown embedder provider: {config.provider}")
