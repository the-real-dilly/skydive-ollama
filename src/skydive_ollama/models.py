"""Structured action, overlay, and agent decision schemas."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

ActionType = Literal[
    # Desktop computer-use actions
    "click",
    "move",
    "drag",
    "type_text",
    "press_key",
    "scroll",
    "wait",
    "speak",
    "open_url",
    "generate_image",
    "copy",
    "paste",
    "open_app",
    "fetch_url",
    "run_command",
    "remember",
    "watch_screen",
    "read_file",
    "write_file",
    "list_files",
    "web_search",
    "notify",
    "set_timer",
    "save_screenshot",
    "save_skill",
    # On-screen teaching / guidance overlay actions
    "point",
    "highlight",
    "note",
    "clear_overlay",
    # Session / dialogue actions
    "message",
    "ask_user",
    "done",
]

RiskLevel = Literal["safe", "moderate", "risky"]
MouseButton = Literal["left", "right", "middle"]
HighlightShape = Literal["rect", "circle"]

DESKTOP_MUTATING_ACTIONS: frozenset[str] = frozenset(
    {
        "click",
        "move",
        "drag",
        "type_text",
        "press_key",
        "scroll",
        "speak",
        "open_url",
        "generate_image",
        "copy",
        "paste",
        "open_app",
        "fetch_url",
        "run_command",
        "remember",
        "watch_screen",
        "read_file",
        "write_file",
        "list_files",
        "web_search",
        "notify",
        "set_timer",
        "save_screenshot",
        "save_skill",
    }
)
OVERLAY_ACTIONS: frozenset[str] = frozenset({"point", "highlight", "note", "clear_overlay"})


class ActionSpec(BaseModel):
    """Flat, Ollama-grammar-friendly action payload using 0-1000 normalized screen coords."""

    type: ActionType
    x: int | None = Field(default=None, ge=0, le=1000, description="Normalized X (0-1000)")
    y: int | None = Field(default=None, ge=0, le=1000, description="Normalized Y (0-1000)")
    to_x: int | None = Field(default=None, ge=0, le=1000, description="Drag end X (0-1000)")
    to_y: int | None = Field(default=None, ge=0, le=1000, description="Drag end Y (0-1000)")
    width: int | None = Field(default=None, ge=1, le=1000, description="Highlight width (0-1000)")
    height: int | None = Field(default=None, ge=1, le=1000, description="Highlight height (0-1000)")
    button: MouseButton = "left"
    clicks: int = Field(default=1, ge=1, le=3)
    text: str | None = None
    press_enter: bool = False
    keys: list[str] = Field(default_factory=list)
    dx: int = 0
    dy: int = 0
    seconds: float = Field(default=1.0, ge=0.1, le=86400.0)
    label: str | None = None
    shape: HighlightShape = "rect"
    color: str | None = None
    url: str | None = None
    path: str | None = None

    def short_description(self) -> str:
        t = self.type
        if t == "click":
            btn = "" if self.button == "left" else f" {self.button}"
            kind = "Double-click" if self.clicks == 2 else "Triple-click" if self.clicks == 3 else "Click"
            return f"{kind}{btn} at ({self.x}, {self.y})"
        if t == "move":
            return f"Move cursor to ({self.x}, {self.y})"
        if t == "drag":
            return f"Drag ({self.x}, {self.y}) -> ({self.to_x}, {self.to_y})"
        if t == "type_text":
            preview = (self.text or "")[:36]
            suffix = "…" if self.text and len(self.text) > 36 else ""
            enter = " + Enter" if self.press_enter else ""
            return f'Type "{preview}{suffix}"{enter}'
        if t == "press_key":
            return f"Press {'+'.join(self.keys)}"
        if t == "scroll":
            direction = "down" if self.dy < 0 else "up" if self.dy > 0 else "horizontally"
            return f"Scroll {direction} at ({self.x}, {self.y})"
        if t == "wait":
            return f"Wait {self.seconds:.1f}s"
        if t == "speak":
            preview = (self.text or "")[:40]
            suffix = "…" if self.text and len(self.text) > 40 else ""
            return f'Speak "{preview}{suffix}"'
        if t == "open_url":
            return f"Open {self.url or self.text or ''}".strip()
        if t == "generate_image":
            preview = (self.text or "")[:36]
            suffix = "…" if self.text and len(self.text) > 36 else ""
            return f'Generate & paste image "{preview}{suffix}"'
        if t == "copy":
            return "Copy to clipboard"
        if t == "paste":
            return "Paste from clipboard" + (" + Enter" if self.press_enter else "")
        if t == "open_app":
            return f"Open app: {self.text or self.label or ''}".strip()
        if t == "fetch_url":
            return f"Fetch {self.url or self.text or ''}".strip()
        if t == "run_command":
            preview = (self.text or "")[:40]
            return f'Run command: "{preview}"'
        if t == "remember":
            preview = (self.text or "")[:40]
            return f'Remember: "{preview}"'
        if t == "watch_screen":
            return f"Watch screen for changes (up to {self.seconds:.0f}s)"
        if t == "read_file":
            return f"Read file {self.path or self.text or ''}".strip()
        if t == "write_file":
            return f"Write file {self.path or ''}".strip()
        if t == "list_files":
            return f"List files in {self.path or self.text or '~'}".strip()
        if t == "web_search":
            return f'Search web: "{(self.text or "")[:40]}"'
        if t == "notify":
            return f'Notify: "{(self.text or "")[:40]}"'
        if t == "set_timer":
            return f'Set timer ({self.seconds:.0f}s): "{(self.text or "")[:36]}"'
        if t == "save_screenshot":
            return "Save screenshot to Desktop & clipboard"
        if t == "save_skill":
            return f'Save skill playbook: "{self.label or self.path or ""}"'
        if t == "point":
            return f"Point at ({self.x}, {self.y}): {self.label or ''}".strip(": ")
        if t == "highlight":
            return f"Highlight {self.shape} at ({self.x}, {self.y})"
        if t == "note":
            return f"Place note at ({self.x}, {self.y})"
        if t == "clear_overlay":
            return "Clear on-screen marks"
        if t == "ask_user":
            return f"Ask user: {self.text or self.label or ''}"
        if t == "message":
            return "Reply on screen"
        if t == "done":
            return "Task complete"
        return t


class AgentDecision(BaseModel):
    """Single-step structured decision returned by the Ollama vision model."""

    thought: str = Field(default="", description="Brief reasoning about the current screen")
    status: str = Field(
        default="Working...",
        description="Short 2-5 word live status label shown under the Skydive orb",
    )
    message: str | None = Field(
        default=None,
        description="Optional short on-screen reply shown to the user",
    )
    risk_level: RiskLevel = "safe"
    risk_reason: str | None = None
    action: ActionSpec
    extra_actions: list[ActionSpec] = Field(
        default_factory=list,
        description="Optional follow-up desktop actions executed in order without re-capturing the screen",
    )

    def all_actions(self) -> list[ActionSpec]:
        return [self.action, *self.extra_actions]


class OverlayAnnotation(BaseModel):
    """A single visual mark rendered on the transparent desktop overlay."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    kind: Literal["point", "highlight", "note"]
    x: int  # normalized 0-1000
    y: int  # normalized 0-1000
    width: int = 120
    height: int = 60
    shape: HighlightShape = "rect"
    label: str = ""
    text: str = ""
    color: str = "#38bdf8"


class MonitorBounds(BaseModel):
    """Logical screen geometry for a monitor."""

    index: int
    left: int
    top: int
    width: int
    height: int
    scale_x: float = 1.0
    scale_y: float = 1.0

    def norm_to_screen(self, nx: int, ny: int) -> tuple[int, int]:
        """Map 0-1000 normalized coordinates to logical desktop (x, y) pixels."""
        clamped_x = max(0, min(1000, nx))
        clamped_y = max(0, min(1000, ny))
        sx = self.left + int(round((clamped_x / 1000.0) * self.width))
        sy = self.top + int(round((clamped_y / 1000.0) * self.height))
        return sx, sy

    def norm_size_to_screen(self, nw: int, nh: int) -> tuple[int, int]:
        """Map 0-1000 normalized dimensions to logical pixel width/height."""
        sw = max(8, int(round((max(1, min(1000, nw)) / 1000.0) * self.width)))
        sh = max(8, int(round((max(1, min(1000, nh)) / 1000.0) * self.height)))
        return sw, sh


def _action_json_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": [
                    "click",
                    "move",
                    "drag",
                    "type_text",
                    "press_key",
                    "scroll",
                    "wait",
                    "speak",
                    "open_url",
                    "generate_image",
                    "copy",
                    "paste",
                    "open_app",
                    "fetch_url",
                    "run_command",
                    "remember",
                    "watch_screen",
                    "read_file",
                    "write_file",
                    "list_files",
                    "web_search",
                    "notify",
                    "set_timer",
                    "save_screenshot",
                    "save_skill",
                    "point",
                    "highlight",
                    "note",
                    "clear_overlay",
                    "message",
                    "ask_user",
                    "done",
                ],
            },
            "x": {"type": ["integer", "null"]},
            "y": {"type": ["integer", "null"]},
            "to_x": {"type": ["integer", "null"]},
            "to_y": {"type": ["integer", "null"]},
            "width": {"type": ["integer", "null"]},
            "height": {"type": ["integer", "null"]},
            "button": {"type": "string", "enum": ["left", "right", "middle"]},
            "clicks": {"type": "integer"},
            "text": {"type": ["string", "null"]},
            "press_enter": {"type": "boolean"},
            "keys": {"type": "array", "items": {"type": "string"}},
            "dx": {"type": "integer"},
            "dy": {"type": "integer"},
            "seconds": {"type": "number"},
            "label": {"type": ["string", "null"]},
            "shape": {"type": "string", "enum": ["rect", "circle"]},
            "color": {"type": ["string", "null"]},
            "url": {"type": ["string", "null"]},
            "path": {"type": ["string", "null"]},
        },
        "required": ["type"],
    }


def decision_json_schema() -> dict[str, Any]:
    """Return a clean JSON schema suitable for Ollama's structured output `format` field."""
    action_schema = _action_json_schema()
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "status": {"type": "string"},
            "message": {"type": ["string", "null"]},
            "risk_level": {"type": "string", "enum": ["safe", "moderate", "risky"]},
            "risk_reason": {"type": ["string", "null"]},
            "action": action_schema,
            "extra_actions": {"type": "array", "items": action_schema},
        },
        "required": ["thought", "status", "risk_level", "action"],
    }


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


_ACTION_TYPE_ALIASES: dict[str, tuple[str, dict[str, Any]]] = {
    "left_click": ("click", {"button": "left", "clicks": 1}),
    "right_click": ("click", {"button": "right", "clicks": 1}),
    "middle_click": ("click", {"button": "middle", "clicks": 1}),
    "double_click": ("click", {"button": "left", "clicks": 2}),
    "triple_click": ("click", {"button": "left", "clicks": 3}),
    "mouse_move": ("move", {}),
    "move_mouse": ("move", {}),
    "left_click_drag": ("drag", {}),
    "type": ("type_text", {}),
    "key": ("press_key", {}),
    "hotkey": ("press_key", {}),
    "press": ("press_key", {}),
    "say": ("speak", {}),
    "talk": ("speak", {}),
    "open": ("open_url", {}),
    "create_image": ("generate_image", {}),
    "make_image": ("generate_image", {}),
    "draw_image": ("generate_image", {}),
    "send_image": ("generate_image", {}),
    "copy_text": ("copy", {}),
    "paste_text": ("paste", {}),
    "launch_app": ("open_app", {}),
    "start_app": ("open_app", {}),
    "shell": ("run_command", {}),
    "bash": ("run_command", {}),
    "cmd": ("run_command", {}),
    "save_memory": ("remember", {}),
    "watch": ("watch_screen", {}),
    "monitor": ("watch_screen", {}),
    "search": ("web_search", {}),
    "google": ("web_search", {}),
    "remind": ("set_timer", {}),
    "timer": ("set_timer", {}),
    "screenshot": ("save_screenshot", {}),
}

_TOP_LEVEL_ACTION_FIELDS = (
    "coordinate",
    "coordinates",
    "start_coordinate",
    "end_coordinate",
    "to_coordinate",
    "x",
    "y",
    "to_x",
    "to_y",
    "width",
    "height",
    "button",
    "clicks",
    "text",
    "press_enter",
    "keys",
    "key",
    "dx",
    "dy",
    "seconds",
    "label",
    "color",
    "shape",
    "url",
    "path",
)


def _normalize_action_dict(action: Any) -> None:
    if not isinstance(action, dict):
        return

    raw_type = action.get("type")
    if isinstance(raw_type, str):
        key = raw_type.strip().lower()
        if key in _ACTION_TYPE_ALIASES:
            canonical, extra = _ACTION_TYPE_ALIASES[key]
            action["type"] = canonical
            for k, v in extra.items():
                action.setdefault(k, v)

    # Unwrap coordinate arrays like {"coordinate": [450, 915]}.
    for pair_key, xk, yk in (
        ("coordinate", "x", "y"),
        ("coordinates", "x", "y"),
        ("start_coordinate", "x", "y"),
        ("end_coordinate", "to_x", "to_y"),
        ("to_coordinate", "to_x", "to_y"),
    ):
        pair = action.pop(pair_key, None)
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            if action.get(xk) is None:
                action[xk] = pair[0]
            if action.get(yk) is None:
                action[yk] = pair[1]

    # Normalize single key string or "ctrl+l" into keys list.
    single_key = action.pop("key", None)
    if single_key and not action.get("keys"):
        action["keys"] = single_key
    if isinstance(action.get("keys"), str):
        action["keys"] = [k.strip() for k in action["keys"].split("+") if k.strip()]

    for coord_key in ("x", "y", "to_x", "to_y", "width", "height"):
        val = action.get(coord_key)
        if isinstance(val, float):
            action[coord_key] = int(round(val))
        if isinstance(action.get(coord_key), int):
            if coord_key in ("width", "height"):
                action[coord_key] = max(1, min(1000, action[coord_key]))
            else:
                action[coord_key] = max(0, min(1000, action[coord_key]))
    defaults: dict[str, Any] = {
        "clicks": 1,
        "button": "left",
        "keys": [],
        "dx": 0,
        "dy": 0,
        "seconds": 1.0,
        "shape": "rect",
        "press_enter": False,
    }
    for key, default in defaults.items():
        if action.get(key) is None:
            action[key] = default


def parse_agent_decision(raw_text: str) -> AgentDecision:
    """Parse an AgentDecision from raw model output, handling think tags and JSON fences."""
    cleaned = _THINK_TAG_RE.sub("", raw_text).strip()

    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Model response JSON must be an object")

    # Handle flat computer-use shorthand: {"action": "click", "coordinate": [450, 915]}
    # or {"type": "click", "x": 450, "y": 915}.
    raw_action = data.get("action")
    if isinstance(raw_action, str):
        built: dict[str, Any] = {"type": raw_action}
        for field in _TOP_LEVEL_ACTION_FIELDS:
            if field in data:
                built[field] = data.pop(field)
        data["action"] = built
    elif raw_action is None and isinstance(data.get("type"), str):
        built = {"type": data.pop("type")}
        for field in _TOP_LEVEL_ACTION_FIELDS:
            if field in data:
                built[field] = data.pop(field)
        data["action"] = built

    # Normalize mild schema variations models occasionally emit.
    _normalize_action_dict(data.get("action"))
    extras = data.get("extra_actions")
    if isinstance(extras, list):
        cleaned_extras: list[Any] = []
        for item in extras:
            if isinstance(item, dict) and item.get("type"):
                _normalize_action_dict(item)
                cleaned_extras.append(item)
        data["extra_actions"] = cleaned_extras
    else:
        data["extra_actions"] = []

    if data.get("risk_level") not in ("safe", "moderate", "risky"):
        data["risk_level"] = "safe"

    return AgentDecision.model_validate(data)
