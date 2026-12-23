"""Tests for action schemas, model output parsing, config persistence, and OllamaClient."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from skydive_ollama.config import SkydiveConfig
from skydive_ollama.models import MonitorBounds, decision_json_schema, parse_agent_decision
from skydive_ollama.ollama_client import OllamaClient, OllamaError, infer_is_vision_model


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg = SkydiveConfig(
        ollama_url="http://192.168.1.50:11434",
        model="qwen3-vl:8b",
        mode="guide",
        action_speed="deliberate",
        custom_instructions="Always save files to Desktop/Reports.",
    )
    cfg.save(cfg_file)
    loaded = SkydiveConfig.load(cfg_file)
    assert loaded.ollama_url == "http://192.168.1.50:11434"
    assert loaded.model == "qwen3-vl:8b"
    assert loaded.mode == "guide"
    assert loaded.action_speed == "deliberate"
    assert loaded.custom_instructions == "Always save files to Desktop/Reports."


def test_monitor_coordinate_mapping() -> None:
    mon = MonitorBounds(index=1, left=100, top=50, width=2000, height=1000)
    assert mon.norm_to_screen(0, 0) == (100, 50)
    assert mon.norm_to_screen(500, 500) == (1100, 550)
    assert mon.norm_to_screen(1000, 1000) == (2100, 1050)
    # Out-of-range coordinates clamp safely
    assert mon.norm_to_screen(-50, 1500) == (100, 1050)


def test_parse_agent_decision_handles_think_tags_and_fences() -> None:
    raw = """<think>I see the Export button near the top right at x=820, y=140.</think>
```json
{
  "thought": "Clicking the Export button",
  "status": "Clicking Export",
  "message": null,
  "risk_level": "safe",
  "action": {
    "type": "click",
    "x": 820.4,
    "y": 140.2,
    "button": "left",
    "clicks": 1
  }
}
```"""
    dec = parse_agent_decision(raw)
    assert dec.action.type == "click"
    assert dec.action.x == 820
    assert dec.action.y == 140
    assert dec.status == "Clicking Export"
    assert dec.risk_level == "safe"


def test_decision_schema_has_required_fields() -> None:
    schema = decision_json_schema()
    assert schema["type"] == "object"
    assert "action" in schema["properties"]
    assert "point" in schema["properties"]["action"]["properties"]["type"]["enum"]


def test_infer_is_vision_model() -> None:
    assert infer_is_vision_model("qwen3-vl:8b")
    assert infer_is_vision_model("qwen2.5vl:7b")
    assert infer_is_vision_model("gemma4:e4b")
    assert infer_is_vision_model("custom-model:latest", capabilities=["completion", "vision"])
    assert not infer_is_vision_model("qwen2.5:7b-instruct")
    assert not infer_is_vision_model("nomic-embed-text:latest")


def test_ollama_client_list_models_and_schema_fallback() -> None:
    calls: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        calls.append((request.method, request.url.path, body))

        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.14.0"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "nomic-embed-text:latest", "size": 274_000_000, "details": {}},
                        {"name": "qwen3-vl:8b", "size": 6_200_000_000, "details": {"family": "qwen3vl"}},
                    ]
                },
            )
        if request.url.path == "/api/chat":
            # Simulate an older Ollama rejecting schema dict and accepting "json"
            if isinstance(body.get("format"), dict):
                return httpx.Response(400, json={"error": "invalid format schema"})
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "thought": "Pointing at menu",
                                "status": "Pointing to File menu",
                                "risk_level": "safe",
                                "action": {"type": "point", "x": 45, "y": 12, "label": "File menu"},
                            }
                        ),
                    }
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with OllamaClient("http://localhost:11434", transport=transport) as client:
        ok, msg = client.health_check()
        assert ok and "0.14.0" in msg

        models = client.list_models()
        # Vision models must be sorted first
        assert models[0].name == "qwen3-vl:8b"
        assert models[0].is_vision is True
        assert models[1].is_vision is False

        decision = client.chat_decision("qwen3-vl:8b", [{"role": "user", "content": "hi"}])
        assert decision.action.type == "point"
        assert decision.action.label == "File menu"

    chat_calls = [c for c in calls if c[1] == "/api/chat"]
    assert len(chat_calls) == 2
    assert isinstance(chat_calls[0][2]["format"], dict)
    assert chat_calls[1][2]["format"] == "json"


def test_ollama_client_raises_on_empty_response() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": ""}})

    with OllamaClient("http://localhost:11434", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(OllamaError, match="empty response"):
            client.chat_decision("qwen3-vl:8b", [{"role": "user", "content": "test"}])
