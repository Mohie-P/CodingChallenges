from mem0.llms.base import BaseLLM
from mem0.llms.noop import NoOpLLM

__all__ = ["BaseLLM", "NoOpLLM"]


def get_llm(config):
    """Factory: return the LLM specified in config."""
    if config.provider == "noop":
        return NoOpLLM()
    if config.provider == "anthropic":
        from mem0.llms.anthropic import AnthropicLLM
        return AnthropicLLM(config)
    if config.provider == "openai":
        from mem0.llms.openai import OpenAILLM
        return OpenAILLM(config)
    if config.provider == "ollama":
        from mem0.llms.ollama import OllamaLLM
        return OllamaLLM(config)
    raise ValueError(f"Unknown LLM provider: {config.provider}")
