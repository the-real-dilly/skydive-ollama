"""Common vision-model provider interface and factory (Ollama + OpenAI/Devin/Gemini/Anthropic CLIs)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .config import SkydiveConfig
from .models import AgentDecision


class ProviderError(RuntimeError):
    """Base error raised by any STRATOS model provider."""


@dataclass
class ProviderModelInfo:
    """Normalized model entry returned by a provider's model listing."""

    name: str
    display_label: str
    is_vision: bool = True
    family: str = ""


class VisionProvider(Protocol):
    """Protocol implemented by OllamaClient, DevinFedClient, and CodingCliClient."""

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
    if config.provider == "ollama":
        from .ollama_client import OllamaClient

        return OllamaClient(
            base_url=config.ollama_url,
            timeout_s=config.request_timeout_s,
            keep_alive=config.ollama_keep_alive,
            num_predict=config.ollama_num_predict,
            num_ctx=config.ollama_num_ctx,
        )

    if config.provider in ("gemini-api", "openrouter", "openai-api"):
        from .http_provider import DirectHttpProvider

        return DirectHttpProvider(
            provider=config.provider,
            api_key=config.http_api.api_key,
            base_url=config.http_api.base_url,
            timeout_s=config.request_timeout_s,
        )

    if config.provider == "devin-fed":
        from .devin_client import DevinFedClient

        return DevinFedClient(
            binary=config.devin.binary or config.cli.binary or "devin-fed",
            transport=config.devin.transport,
            default_model=config.devin.model or config.cli.model,
            config_path=config.devin.config_path or config.cli.config_path,
            permission_mode=config.devin.permission_mode,
            extra_args=config.devin.extra_args or config.cli.extra_args,
            timeout_s=config.request_timeout_s,
        )

    from .coding_cli_client import CodingCliClient

    return CodingCliClient(
        provider=config.provider,
        binary=config.cli.binary,
        transport=config.cli.transport,
        default_model=config.cli.model,
        config_path=config.cli.config_path,
        acp_args=config.cli.acp_args,
        extra_args=config.cli.extra_args,
        timeout_s=config.request_timeout_s,
    )
