"""Zero-latency (~1 ms) local command grammar — executes simple commands without a model call."""

from __future__ import annotations

import platform
import re

from .models import ActionSpec, AgentDecision


def _mod() -> str:
    return "cmd" if platform.system() == "Darwin" else "ctrl"


def _make(status: str, action: ActionSpec, risk: str = "safe") -> AgentDecision:
    return AgentDecision(
        thought="Instant local command",
        status=status,
        risk_level=risk,  # type: ignore[arg-type]
        action=action,
    )


def parse_instant_command(
    raw_text: str,
    last_action: ActionSpec | None = None,
) -> AgentDecision | None:
    """Match common direct desktop commands in ~1 ms with zero LLM call, or return None."""
    text = raw_text.strip()
    if not text or len(text) > 160:
        return None
    low = re.sub(r"[.!?]+$", "", text.lower()).strip()
    mod = _mod()

    # Repeat last instant command ("again", "a little more", "more")
    if low in ("again", "repeat", "one more time", "a little more", "more") and last_action is not None:
        return _make(f"Repeating: {last_action.short_description()}", last_action.model_copy())

    # Scrolling
    if low in ("scroll down", "page down"):
        return _make("Scrolling down", ActionSpec(type="scroll", x=500, y=500, dy=-5))
    if low in ("scroll up", "page up"):
        return _make("Scrolling up", ActionSpec(type="scroll", x=500, y=500, dy=5))
    if low in ("scroll down a lot", "scroll way down"):
        return _make("Scrolling far down", ActionSpec(type="scroll", x=500, y=500, dy=-12))
    if low in ("scroll up a lot", "scroll way up"):
        return _make("Scrolling far up", ActionSpec(type="scroll", x=500, y=500, dy=12))
    if low == "scroll left":
        return _make("Scrolling left", ActionSpec(type="scroll", x=500, y=500, dx=-5))
    if low == "scroll right":
        return _make("Scrolling right", ActionSpec(type="scroll", x=500, y=500, dx=5))

    # Browser & window navigation shortcuts
    simple_keys: dict[str, tuple[str, list[str]]] = {
        "next tab": ("Next tab", [mod, "tab"]),
        "previous tab": ("Previous tab", [mod, "shift", "tab"]),
        "prev tab": ("Previous tab", [mod, "shift", "tab"]),
        "new tab": ("New tab", [mod, "t"]),
        "close tab": ("Close tab", [mod, "w"]),
        "reopen tab": ("Reopen closed tab", [mod, "shift", "t"]),
        "refresh": ("Refreshing page", [mod, "r"]),
        "reload": ("Reloading page", [mod, "r"]),
        "go back": ("Going back", ["alt", "left"] if mod == "ctrl" else ["cmd", "["]),
        "back": ("Going back", ["alt", "left"] if mod == "ctrl" else ["cmd", "["]),
        "go forward": ("Going forward", ["alt", "right"] if mod == "ctrl" else ["cmd", "]"]),
        "forward": ("Going forward", ["alt", "right"] if mod == "ctrl" else ["cmd", "]"]),
        "zoom in": ("Zooming in", [mod, "equal"]),
        "zoom out": ("Zooming out", [mod, "minus"]),
        "reset zoom": ("Resetting zoom", [mod, "0"]),
        "undo": ("Undo", [mod, "z"]),
        "redo": ("Redo", [mod, "y"] if mod == "ctrl" else ["cmd", "shift", "z"]),
        "select all": ("Select all", [mod, "a"]),
        "cut": ("Cut", [mod, "x"]),
        "save": ("Save", [mod, "s"]),
        "hit enter": ("Press Enter", ["enter"]),
        "press enter": ("Press Enter", ["enter"]),
        "escape": ("Press Escape", ["escape"]),
        "mute": ("Toggle mute", ["volumemute"]),
        "volume up": ("Volume up", ["volumeup"]),
        "volume down": ("Volume down", ["volumedown"]),
        "play": ("Play / Pause media", ["playpause"]),
        "pause music": ("Play / Pause media", ["playpause"]),
        "resume music": ("Play / Pause media", ["playpause"]),
        "play pause": ("Play / Pause media", ["playpause"]),
        "next song": ("Next track", ["nexttrack"]),
        "skip song": ("Next track", ["nexttrack"]),
        "next track": ("Next track", ["nexttrack"]),
        "previous song": ("Previous track", ["prevtrack"]),
        "prev track": ("Previous track", ["prevtrack"]),
        "minimize all": ("Show desktop", ["win", "d"] if mod == "ctrl" else ["cmd", "f3"]),
        "show desktop": ("Show desktop", ["win", "d"] if mod == "ctrl" else ["cmd", "f3"]),
    }
    if low in simple_keys:
        label, keys = simple_keys[low]
        return _make(label, ActionSpec(type="press_key", keys=keys))

    if low in ("take screenshot", "take a screenshot", "screenshot"):
        return _make("Saving screenshot", ActionSpec(type="save_screenshot"))

    if low in ("lock pc", "lock screen", "lock computer"):
        if platform.system() == "Windows":
            return _make(
                "Locking PC",
                ActionSpec(type="run_command", text="rundll32.exe user32.dll,LockWorkStation"),
                risk="risky",
            )

    # Instant reminder: "remind me in 10 minutes to check the oven" / "set timer for 30 seconds"
    m_rem = re.match(
        r"^(?:remind me|set (?:a )?timer(?: for)?)\s+(?:in\s+)?(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)(?:\s+(?:to|for)\s+(.+))?$",
        text,
        re.IGNORECASE,
    )
    if m_rem:
        qty = int(m_rem.group(1))
        unit = m_rem.group(2).lower()
        msg = (m_rem.group(3) or "Timer finished!").strip()
        mult = 3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1
        secs = max(1, min(86400, qty * mult))
        return _make(f"Reminder set: {msg}", ActionSpec(type="set_timer", seconds=float(secs), text=msg))

    if low == "copy":
        return _make("Copying selection", ActionSpec(type="copy"))
    if low == "paste":
        return _make("Pasting clipboard", ActionSpec(type="paste"))
    if low in ("paste and send", "paste and enter"):
        return _make("Pasting and sending", ActionSpec(type="paste", press_enter=True))

    # Explicit key combo: "press ctrl+l", "press alt+tab"
    m_press = re.match(r"^press\s+([a-z0-9_+ -]+)$", low)
    if m_press:
        raw_keys = re.split(r"[+\s]+", m_press.group(1).strip())
        keys = [k for k in raw_keys if k]
        if 1 <= len(keys) <= 4:
            return _make(f"Press {'+'.join(keys)}", ActionSpec(type="press_key", keys=keys))

    # Direct typing: "type hello world" or "type and send hello world"
    m_type_send = re.match(r"^type\s+(?:and\s+(?:send|enter)\s+)(.+)$", text, re.IGNORECASE)
    if m_type_send:
        payload = m_type_send.group(1).strip()
        if payload:
            return _make("Typing and sending", ActionSpec(type="type_text", text=payload, press_enter=True))

    m_type = re.match(r"^type\s+(.+)$", text, re.IGNORECASE)
    if m_type:
        payload = m_type.group(1).strip()
        if payload:
            return _make("Typing text", ActionSpec(type="type_text", text=payload, press_enter=False))

    # Direct app launch: "open discord", "open edge", "launch notepad"
    m_app = re.match(r"^(?:open|launch)\s+([a-z0-9 .-]{2,28})$", low)
    if m_app:
        target = m_app.group(1).strip()
        # Don't intercept multi-clause sentences like "open discord and message alek"
        if " and " not in target and " to " not in target and "." not in target:
            return _make(f"Opening {target}", ActionSpec(type="open_app", text=target))

    # Direct URL: "go to meet.new", "open https://youtube.com"
    m_url = re.match(r"^(?:go to|open)\s+((?:https?://)?[a-z0-9.-]+\.[a-z]{2,}(?:/\S*)?)$", text, re.IGNORECASE)
    if m_url:
        url = m_url.group(1).strip()
        return _make(f"Opening {url}", ActionSpec(type="open_url", url=url))

    # Direct speak on Discord voice: "say hi everyone" / "speak hello"
    m_say = re.match(r"^(?:say|speak)\s+(.+)$", text, re.IGNORECASE)
    if m_say:
        phrase = m_say.group(1).strip()
        if phrase:
            return _make("Speaking on voice", ActionSpec(type="speak", text=phrase))

    return None
