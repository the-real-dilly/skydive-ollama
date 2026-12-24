"""Direct zero-SDK HTTP vision providers: Gemini REST API, OpenRouter, and OpenAI-compatible (LM Studio/vLLM)."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from .models import AgentDecision, parse_agent_decision
from .providers import ProviderError, ProviderModelInfo

logger = logging.getLogger(__name__)


class HttpApiError(ProviderError):
    """Raised when a direct HTTP vision API request fails."""


_DEFAULTS: dict[str, dict[str, Any]] = {
    "gemini-api": {
        "label": "Google Gemini Direct API",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "env_vars": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "default_model": "gemini-3.5-flash-lite",
        "models": [
            ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite (ultra-fast direct API)"),
            ("gemini-3-pro", "Gemini 3 Pro (high-accuracy long tasks)"),
            ("gemini-2.5-pro", "Gemini 2.5 Pro"),
        ],
    },
    "openrouter": {
        "label": "OpenRouter Direct API",
        "base_url": "https://openrouter.ai/api/v1",
        "env_vars": ("OPENROUTER_API_KEY",),
        "default_model": "google/gemini-2.5-flash",
        "models": [
            ("google/gemini-2.5-flash", "Gemini 2.5 Flash via OpenRouter"),
            ("anthropic/claude-sonnet-4", "Claude Sonnet 4 via OpenRouter"),
            ("openai/gpt-4o", "GPT-4o via OpenRouter"),
            ("qwen/qwen2.5-vl-72b-instruct", "Qwen 2.5 VL 72B via OpenRouter"),
        ],
    },
    "openai-api": {
        "label": "OpenAI / LM Studio / vLLM HTTP API",
        "base_url": "https://api.openai.com/v1",
        "env_vars": ("OPENAI_API_KEY",),
        "default_model": "gpt-4o-mini",
        "models": [
            ("gpt-4o-mini", "OpenAI GPT-4o-mini (fast vision)"),
            ("gpt-4o", "OpenAI GPT-4o"),
            ("local-model", "Local LM Studio / vLLM model"),
        ],
    },
}


class DirectHttpProvider:
    """Thin HTTP vision provider with zero CLI subprocess overhead."""

    def __init__(
        self,
        provider: str,
        api_key: str = "",
        base_url: str = "",
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.provider = provider
        meta = _DEFAULTS.get(provider, _DEFAULTS["openai-api"])
        self.label: str = meta["label"]
        self.base_url = (base_url or meta["base_url"]).rstrip("/")
        self.default_model: str = meta["default_model"]
        self._env_vars: tuple[str, ...] = meta["env_vars"]
        self._explicit_key = api_key.strip()
        self.timeout_s = timeout_s
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=5.0, read=timeout_s, write=30.0, pool=5.0),
            transport=transport,
        )

    def _resolve_api_key(self) -> str:
        if self._explicit_key:
            return self._explicit_key
        for var in self._env_vars:
            val = os.environ.get(var, "").strip()
            if val:
                return val
        return ""

    def _is_local_url(self) -> bool:
        low = self.base_url.lower()
        return "localhost" in low or "127.0.0.1" in low or "::1" in low

    def close(self) -> None:
        self._client.close()

    def reset_session(self) -> None:
        pass

    def cancel(self) -> None:
        pass

    def health_check(self) -> tuple[bool, str]:
        key = self._resolve_api_key()
        if not key and not self._is_local_url():
            vars_str = " or ".join(self._env_vars)
            return False, f"{self.label}: set {vars_str} (or enter API key in Settings)."
        return True, f"{self.label} ready ({self.base_url})."

    def list_models(self) -> list[ProviderModelInfo]:
        meta = _DEFAULTS.get(self.provider, _DEFAULTS["openai-api"])
        return [
            ProviderModelInfo(name=name, display_label=label, is_vision=True)
            for name, label in meta["models"]
        ]

    def chat_decision(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
    ) -> AgentDecision:
        use_model = (model or self.default_model).strip()
        if self.provider == "gemini-api":
            return self._chat_gemini(use_model, messages, temperature)
        return self._chat_openai_compat(use_model, messages, temperature)

    def _chat_gemini(
        self, model: str, messages: list[dict[str, Any]], temperature: float
    ) -> AgentDecision:
        key = self._resolve_api_key()
        if not key:
            raise HttpApiError("Missing GEMINI_API_KEY / GOOGLE_API_KEY for Gemini Direct API.")

        system_parts: list[dict[str, Any]] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            text = str(msg.get("content") or "")
            imgs = msg.get("images") or []
            if role == "system":
                if text:
                    system_parts.append({"text": text})
                continue
            parts: list[dict[str, Any]] = []
            if text:
                parts.append({"text": text})
            for b64 in imgs:
                if b64:
                    parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
            if parts:
                contents.append({"role": "model" if role == "assistant" else "user", "parts": parts})

        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}

        url = f"{self.base_url}/models/{model}:generateContent?key={key}"
        try:
            resp = self._client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            detail = ""
            if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                detail = f" — {exc.response.text[:250]}"
            raise HttpApiError(f"Gemini API error ({model}){detail}: {exc}") from exc

        text_out = ""
        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if part.get("text"):
                    text_out += str(part["text"])
        if not text_out.strip():
            raise HttpApiError(f"Gemini API returned empty content for '{model}'.")
        return parse_agent_decision(text_out)

    def _chat_openai_compat(
        self, model: str, messages: list[dict[str, Any]], temperature: float
    ) -> AgentDecision:
        key = self._resolve_api_key()
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/the-real-dilly/skydive-ollama"
            headers["X-Title"] = "STRATOS"

        oa_msgs: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            text = str(msg.get("content") or "")
            imgs = msg.get("images") or []
            if imgs and role == "user":
                content: list[dict[str, Any]] = []
                if text:
                    content.append({"type": "text", "text": text})
                for b64 in imgs:
                    if b64:
                        content.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            }
                        )
                oa_msgs.append({"role": role, "content": content})
            else:
                oa_msgs.append({"role": role, "content": text})

        body: dict[str, Any] = {
            "model": model,
            "messages": oa_msgs,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        url = f"{self.base_url}/chat/completions"
        try:
            resp = self._client.post(url, headers=headers, json=body)
            if resp.status_code == 400 and "response_format" in resp.text.lower():
                body.pop("response_format", None)
                resp = self._client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            detail = ""
            if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                detail = f" — {exc.response.text[:250]}"
            raise HttpApiError(f"{self.label} error ({model}){detail}: {exc}") from exc

        choices = data.get("choices") or []
        content_out = ""
        if choices:
            content_out = str(choices[0].get("message", {}).get("content") or "")
        if not content_out.strip():
            raise HttpApiError(f"{self.label} returned empty response for '{model}'.")
        return parse_agent_decision(content_out)
