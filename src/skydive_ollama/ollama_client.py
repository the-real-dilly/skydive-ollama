"""Ollama HTTP client for vision-capable model discovery and structured chat."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

from .models import AgentDecision, decision_json_schema, parse_agent_decision
from .providers import ProviderError

logger = logging.getLogger(__name__)

# Known Ollama vision model families as of 2026.
VISION_MODEL_HINTS: tuple[str, ...] = (
    "qwen3-vl",
    "qwen2.5vl",
    "qwen2.5-vl",
    "qwen3.5",
    "qwen3.6",
    "qwen3.8",
    "qwen4",
    "gemma4",
    "gemma3",
    "llava",
    "moondream",
    "minicpm-v",
    "pixtral",
    "internvl",
    "llama3.2-vision",
    "llama4",
    "mistral-small3",
    "bakllava",
    "granite3.2-vision",
    "kimi-vl",
    "glm-4v",
    "glm-ocr",
    "ui-tars",
    "showui",
    "os-atlas",
)


@dataclass
class OllamaModelInfo:
    """Metadata for a locally installed Ollama model."""

    name: str
    size_bytes: int = 0
    parameter_size: str = ""
    family: str = ""
    is_vision: bool = False

    @property
    def size_gb(self) -> float:
        return self.size_bytes / (1024**3) if self.size_bytes else 0.0

    @property
    def display_label(self) -> str:
        badge = "[Vision] " if self.is_vision else ""
        size = f" ({self.size_gb:.1f} GB)" if self.size_gb > 0 else ""
        return f"{badge}{self.name}{size}"


def infer_is_vision_model(name: str, families: list[str] | None = None, capabilities: list[str] | None = None) -> bool:
    """Determine whether an Ollama model supports image inputs."""
    if capabilities and any(c.lower() == "vision" for c in capabilities):
        return True
    if families and any("clip" in f.lower() or "mllama" in f.lower() or "vl" in f.lower() for f in families):
        return True
    lowered = name.lower()
    return any(hint in lowered for hint in VISION_MODEL_HINTS)


class OllamaError(ProviderError):
    """Raised when Ollama is unreachable or returns an error."""


class OllamaClient:
    """Lightweight client for Ollama's `/api/tags`, `/api/show`, and `/api/chat` endpoints."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout_s: float = 90.0,
        transport: httpx.BaseTransport | None = None,
        keep_alive: str = "15m",
        num_predict: int = 1024,
        num_ctx: int = 8192,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.keep_alive = keep_alive
        self.num_predict = num_predict
        self.num_ctx = num_ctx
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=5.0, read=timeout_s, write=30.0, pool=5.0),
            transport=transport,
        )

    def warmup(self, model: str) -> bool:
        """Preload the model into VRAM (best-effort) so the first real step is not slow."""
        try:
            resp = self._client.post(
                "/api/chat",
                json={"model": model, "messages": [], "keep_alive": self.keep_alive},
                timeout=120.0,
            )
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def reset_session(self) -> None:
        """Ollama chat is stateless per request; history is managed by SkydiveAgent."""

    def cancel(self) -> None:
        """No persistent subprocess to cancel for HTTP Ollama requests."""

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def health_check(self) -> tuple[bool, str]:
        """Check whether the Ollama server responds."""
        try:
            resp = self._client.get("/api/version", timeout=4.0)
            if resp.status_code == 200:
                version = resp.json().get("version", "unknown")
                return True, f"Connected to Ollama {version} at {self.base_url}"
            return False, f"Ollama returned HTTP {resp.status_code}"
        except httpx.HTTPError as exc:
            return False, f"Cannot reach Ollama at {self.base_url}: {exc}"

    def list_models(self, inspect_capabilities: bool = False) -> list[OllamaModelInfo]:
        """List installed Ollama models, sorting vision-capable models first."""
        try:
            resp = self._client.get("/api/tags", timeout=8.0)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(f"Failed to list Ollama models from {self.base_url}: {exc}") from exc

        payload = resp.json()
        models: list[OllamaModelInfo] = []
        for entry in payload.get("models", []):
            name = str(entry.get("name", ""))
            details = entry.get("details") or {}
            families = details.get("families") or []
            capabilities: list[str] = []
            if inspect_capabilities:
                capabilities = self.get_model_capabilities(name)
            is_vision = infer_is_vision_model(name, families=families, capabilities=capabilities)
            models.append(
                OllamaModelInfo(
                    name=name,
                    size_bytes=int(entry.get("size") or 0),
                    parameter_size=str(details.get("parameter_size") or ""),
                    family=str(details.get("family") or ""),
                    is_vision=is_vision,
                )
            )

        models.sort(key=lambda m: (not m.is_vision, m.name.lower()))
        return models

    def get_model_capabilities(self, model_name: str) -> list[str]:
        """Query `/api/show` for explicit Ollama capability tags (e.g. `['completion', 'vision']`)."""
        try:
            resp = self._client.post("/api/show", json={"name": model_name}, timeout=5.0)
            if resp.status_code != 200:
                return []
            data = resp.json()
            caps = data.get("capabilities")
            if isinstance(caps, list):
                return [str(c) for c in caps]
            return []
        except httpx.HTTPError:
            return []

    def chat_decision(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
        use_structured_schema: bool = True,
    ) -> AgentDecision:
        """Request the next structured AgentDecision from Ollama `/api/chat`."""
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            # Thinking models (e.g. qwen3-vl) otherwise spend the token budget on hidden
            # reasoning and return empty content.
            "think": False,
            "options": {
                "temperature": temperature,
                "num_predict": self.num_predict if self.num_predict > 0 else -1,
                "num_ctx": self.num_ctx,
            },
        }
        if use_structured_schema:
            body["format"] = decision_json_schema()

        def post(payload: dict[str, Any]) -> dict[str, Any]:
            try:
                r = self._client.post("/api/chat", json=payload)
                r.raise_for_status()
                return r.json()
            except httpx.HTTPError as exc:
                detail = ""
                if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                    try:
                        detail = f" — {exc.response.json().get('error', exc.response.text)}"
                    except Exception:
                        detail = f" — {exc.response.text[:200]}"
                raise OllamaError(
                    f"Ollama request failed for model '{model}'{detail}: {exc}"
                ) from exc

        def extract(data: dict[str, Any]) -> str:
            m = data.get("message")
            if not isinstance(m, dict):
                return ""
            text = str(m.get("content") or "")
            if not text.strip():
                # Some thinking models put everything in `thinking`; use it if it holds JSON.
                think = str(m.get("thinking") or "")
                if "{" in think and "}" in think:
                    text = think
            return text

        # Attempt chain: schema -> plain json -> unconstrained with bigger budget.
        formats: list[Any] = ([decision_json_schema()] if use_structured_schema else []) + [
            "json",
            None,
        ]
        content = ""
        last_info = ""
        for i, fmt in enumerate(formats):
            payload = dict(body)
            payload["options"] = dict(body["options"])
            payload.pop("format", None)
            if fmt is not None:
                payload["format"] = fmt
            if i > 0:
                payload["options"]["num_predict"] = max(self.num_predict, 2048)
            try:
                data = post(payload)
            except OllamaError:
                if i == len(formats) - 1:
                    raise
                continue
            content = extract(data)
            last_info = f"done_reason={data.get('done_reason')!r}"
            if content.strip():
                break
            logger.info("Empty Ollama response (attempt %d, %s)", i + 1, last_info)
        if not content.strip():
            raise OllamaError(
                f"Ollama returned an empty response for model '{model}' ({last_info}). "
                "Try `ollama pull` to refresh the model, restart Ollama, or lower the "
                "capture width in Settings."
            )

        try:
            return parse_agent_decision(content)
        except Exception as exc:
            raise OllamaError(
                f"Model '{model}' returned invalid action JSON ({exc}): {content[:300]}"
            ) from exc
