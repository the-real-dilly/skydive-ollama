"""Common vision-model provider interface and factory (Ollama + Devin-Fed CLI)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .config import SkydiveConfig
from .models import AgentDecision


class ProviderError(RuntimeError):
    """Base error raised by any Skydive model provider (Ollama or Devin-Fed CLI)."""


@dataclass
class ProviderModelInfo:
    """Normalized model entry returned by a provider's model listing."""

    name: str
    display_label: str
    is_vision: bool = True
    family: str = ""


class VisionProvider(Protocol):
    """Protocol implemented by both OllamaClient and DevinFedClient."""

    def health_check(self) -> tuple[bool, str]: ...
    def list_models(self) -> list[Any]: ...
    def chat_decision(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
    ) -> AgentDecision: ...
    def reset_session(self) -> None: ...
    def cancel(self) -> None: ...
    def close(self) -> None: ...


def create_provider(config: SkydiveConfig) -> VisionProvider:
    """Instantiate the configured vision provider."""
    if config.provider == "devin-fed":
        from .devin_client import DevinFedClient

        return DevinFedClient(
            binary=config.devin.binary,
            transport=config.devin.transport,
            default_model=config.devin.model,
            config_path=config.devin.config_path,
            permission_mode=config.devin.permission_mode,
            extra_args=config.devin.extra_args,
            timeout_s=config.request_timeout_s,
        )

    from .ollama_client import OllamaClient

    return OllamaClient(
        base_url=config.ollama_url,
        timeout_s=config.request_timeout_s,
    )
