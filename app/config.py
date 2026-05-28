"""
Centralized LLM provider factory.

Supports switching between OpenAI and Groq via the LLM_PROVIDER env var.
All modules should use `get_llm()` from here instead of creating their own instances.

Usage:
    from app.config import get_llm
    llm = get_llm()                    # Uses env defaults
    llm = get_llm(temperature=0.0)     # Override temperature
"""

from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from rich.console import Console

console = Console()

# Supported providers
PROVIDERS = ("openai", "groq")

# Default models per provider
DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
}


def get_provider() -> str:
    """Return the active LLM provider name."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower().strip()
    if provider not in PROVIDERS:
        console.log(f"[yellow]⚠[/yellow] Unknown provider '{provider}', falling back to openai")
        provider = "openai"
    return provider


def get_model_name(provider: str | None = None) -> str:
    """Return the configured model name for the given provider."""
    provider = provider or get_provider()

    if provider == "groq":
        return os.getenv("GROQ_MODEL", DEFAULT_MODELS["groq"])
    return os.getenv("OPENAI_MODEL", DEFAULT_MODELS["openai"])


def get_llm(
    temperature: float | None = None,
    max_tokens: int | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> BaseChatModel:
    """
    Create a LangChain chat model for the configured provider.

    Provider priority:
    1. Explicit `provider` argument
    2. LLM_PROVIDER environment variable
    3. Auto-detect based on available API keys

    Args:
        temperature: Override temperature (default from env or 0.1)
        max_tokens: Override max tokens
        provider: Force a specific provider ("openai" or "groq")
        model: Force a specific model name

    Returns:
        A LangChain BaseChatModel instance
    """
    provider = provider or get_provider()
    model_name = model or get_model_name(provider)
    temp = temperature if temperature is not None else float(os.getenv("OPENAI_TEMPERATURE", "0.1"))

    if provider == "groq":
        return _create_groq_llm(model_name, temp, max_tokens)
    return _create_openai_llm(model_name, temp, max_tokens)


def _create_openai_llm(
    model: str, temperature: float, max_tokens: int | None
) -> BaseChatModel:
    """Create an OpenAI chat model."""
    from langchain_openai import ChatOpenAI

    kwargs = {
        "model": model,
        "temperature": temperature,
    }
    if max_tokens:
        kwargs["max_tokens"] = max_tokens

    console.log(f"[blue]🤖[/blue] LLM: OpenAI {model} (temp={temperature})")
    return ChatOpenAI(**kwargs)


def _create_groq_llm(
    model: str, temperature: float, max_tokens: int | None
) -> BaseChatModel:
    """Create a Groq chat model."""
    from langchain_groq import ChatGroq

    kwargs = {
        "model": model,
        "temperature": temperature,
    }
    if max_tokens:
        kwargs["max_tokens"] = max_tokens

    console.log(f"[green]⚡[/green] LLM: Groq {model} (temp={temperature})")
    return ChatGroq(**kwargs)


def get_provider_info() -> dict:
    """Return info about the current LLM configuration (for UI display)."""
    provider = get_provider()
    model = get_model_name(provider)

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "")
        has_key = bool(api_key and not api_key.startswith("gsk_your"))
    else:
        api_key = os.getenv("OPENAI_API_KEY", "")
        has_key = bool(api_key and not api_key.startswith("sk-your"))

    return {
        "provider": provider,
        "model": model,
        "has_api_key": has_key,
        "display_name": f"{provider.capitalize()} — {model}",
    }
