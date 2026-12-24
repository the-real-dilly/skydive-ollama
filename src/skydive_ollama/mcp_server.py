"""Local stdio MCP (Model Context Protocol) server exposing STRATOS to other AI agents."""

from __future__ import annotations

import json
import sys
from typing import Any

from . import __version__
from .capture import ScreenCapturer
from .config import SkydiveConfig
from .executor import DesktopExecutor
from .memory import LongTermMemory
from .models import ActionSpec, AgentDecision
from .safety import evaluate_action_safety
from .tts import SpeechEngine
from .uia import collect_ui_elements

_TOOLS = [
    {
        "name": "stratos_screenshot",
        "description": "Capture the current desktop screen (JPEG) plus active window title and visible UI controls.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "stratos_action",
        "description": "Execute a STRATOS desktop action (click, type_text, press_key, scroll, copy, paste, open_app, open_url, read_file, list_files) through STRATOS's safety gate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "object", "description": "ActionSpec JSON object (must include 'type')."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "stratos_speak",
        "description": "Speak text aloud via STRATOS's neural TTS (routed to Discord voice output if configured).",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "stratos_generate_image",
        "description": "Generate an image from a prompt, copy it to the clipboard, and optionally paste + send.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "press_enter": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "stratos_memory",
        "description": "List STRATOS long-term memories, or pass 'add' to persist a new fact across sessions.",
        "inputSchema": {
            "type": "object",
            "properties": {"add": {"type": "string"}},
        },
    },
]


class StratosMcpServer:
    """Handles MCP JSON-RPC 2.0 requests cleanly over stdio or in unit tests."""

    def __init__(
        self,
        config: SkydiveConfig | None = None,
        capturer: ScreenCapturer | None = None,
        executor: DesktopExecutor | None = None,
        memory: LongTermMemory | None = None,
    ) -> None:
        self.config = config or SkydiveConfig.load()
        self.memory = memory or LongTermMemory()
        self.speech = SpeechEngine(
            rate=self.config.voice.tts_rate,
            voice_name=self.config.voice.tts_voice,
            pitch=self.config.voice.tts_pitch,
            output_device=self.config.voice.tts_output_device,
        )
        self.capturer = capturer or ScreenCapturer()
        self.executor = executor or DesktopExecutor(speech=self.speech, memory=self.memory)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "stratos", "version": __version__},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _TOOLS}}

        if method == "tools/call":
            name = str(params.get("name") or "")
            args = params.get("arguments") or {}
            try:
                content = self._call_tool(name, args)
                return {"jsonrpc": "2.0", "id": req_id, "result": {"content": content}}
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _call_tool(self, name: str, args: dict[str, Any]) -> list[dict[str, Any]]:
        if name == "stratos_screenshot":
            frame = self.capturer.capture(
                monitor_index=self.config.monitor_index,
                max_width=self.config.capture_max_width,
                show_grid=self.config.show_coordinate_grid,
                jpeg_quality=self.config.jpeg_quality,
            )
            els = collect_ui_elements(frame.monitor)
            meta = f"Active window: {frame.active_window or 'Unknown'}"
            if els:
                meta += "\nUI controls:\n" + "\n".join(f"- {e}" for e in els)
            return [
                {"type": "text", "text": meta},
                {"type": "image", "data": frame.base64_jpeg, "mimeType": "image/jpeg"},
            ]

        if name == "stratos_action":
            raw_act = args.get("action")
            if not isinstance(raw_act, dict):
                raise ValueError("'action' must be an object with 'type'.")
            action = ActionSpec.model_validate(raw_act)
            dec = AgentDecision(status="MCP action", action=action)
            verdict = evaluate_action_safety(dec, self.config.mode, self.config.safety)
            if not verdict.allowed:
                return [{"type": "text", "text": f"Blocked by safety gate: {verdict.reason}"}]
            if verdict.requires_confirmation:
                return [
                    {
                        "type": "text",
                        "text": f"Requires confirmation (switch to cyco mode or disable confirm_risky_actions): {verdict.reason}",
                    }
                ]
            monitors = self.capturer.list_monitors()
            mon = monitors[0] if monitors else self.capturer.capture().monitor
            outcome, _ = self.executor.execute(action, mon, self.config.speed_profile())
            return [{"type": "text", "text": outcome}]

        if name == "stratos_speak":
            text = str(args.get("text") or "").strip()
            ok = self.speech.speak(text, blocking=False)
            return [{"type": "text", "text": "Spoke aloud." if ok else "TTS unavailable."}]

        if name == "stratos_generate_image":
            prompt = str(args.get("prompt") or "").strip()
            press_enter = bool(args.get("press_enter", False))
            monitors = self.capturer.list_monitors()
            mon = monitors[0] if monitors else self.capturer.capture().monitor
            outcome, _ = self.executor.execute(
                ActionSpec(type="generate_image", text=prompt, press_enter=press_enter),
                mon,
                self.config.speed_profile(),
            )
            return [{"type": "text", "text": outcome}]

        if name == "stratos_memory":
            add_fact = str(args.get("add") or "").strip()
            if add_fact:
                self.memory.add(add_fact)
                return [{"type": "text", "text": f"Remembered: {add_fact}"}]
            facts = self.memory.all_facts()
            return [{"type": "text", "text": "\n".join(facts) if facts else "(memory is empty)"}]

        raise ValueError(f"Unknown tool: {name}")

    def serve_stdio(self) -> int:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError:
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        return 0
