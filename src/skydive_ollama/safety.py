"""Safety checks, risky-action gate, double-Esc emergency stop, and human takeover detection."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .config import AgentMode, SafetyConfig
from .models import DESKTOP_MUTATING_ACTIONS, AgentDecision

logger = logging.getLogger(__name__)

_RISKY_STATUS_OR_THOUGHT_KEYWORDS: tuple[str, ...] = (
    "delete permanently",
    "permanently delete",
    "empty trash",
    "send email",
    "send message",
    "submit payment",
    "place order",
    "purchase",
    "checkout",
    "wire transfer",
    "transfer money",
    "publish",
    "uninstall",
    "format disk",
)

_RISKY_KEY_COMBOS: tuple[frozenset[str], ...] = (
    frozenset({"cmd", "q"}),
    frozenset({"command", "q"}),
    frozenset({"alt", "f4"}),
    frozenset({"cmd", "shift", "backspace"}),
    frozenset({"ctrl", "alt", "delete"}),
)


@dataclass
class SafetyVerdict:
    """Outcome of evaluating an AgentDecision before execution."""

    allowed: bool
    requires_confirmation: bool = False
    reason: str = ""


def evaluate_action_safety(
    decision: AgentDecision,
    mode: AgentMode,
    safety: SafetyConfig,
) -> SafetyVerdict:
    """Dual-layer safeguard evaluating Guide-mode restrictions, model risk, and local heuristics."""
    action = decision.action

    # Hard architectural guarantee: Guide mode can NEVER mutate mouse/keyboard.
    if mode == "guide" and action.type in DESKTOP_MUTATING_ACTIONS:
        return SafetyVerdict(
            allowed=False,
            requires_confirmation=False,
            reason=f"Blocked '{action.type}' because Skydive is in Guide (Teach-only) mode.",
        )

    # Cyco mode: auto-accept everything without confirmation prompts.
    if mode == "cyco":
        return SafetyVerdict(allowed=True, requires_confirmation=False)

    if not safety.confirm_risky_actions:
        return SafetyVerdict(allowed=True, requires_confirmation=False)

    # Layer 1: Model self-flagged risky action or direct shell/file writes.
    if action.type == "run_command":
        return SafetyVerdict(
            allowed=True,
            requires_confirmation=True,
            reason=f"Direct shell command: {(action.text or '')[:80]}",
        )
    if action.type == "write_file":
        return SafetyVerdict(
            allowed=True,
            requires_confirmation=True,
            reason=f"Write file: {(action.path or '')[:80]}",
        )

    if decision.risk_level == "risky":
        reason = decision.risk_reason or f"Model flagged '{action.short_description()}' as risky."
        return SafetyVerdict(allowed=True, requires_confirmation=True, reason=reason)

    # Layer 2: Deterministic local heuristics on typed text, hotkeys, and stated intent.
    if action.type == "type_text" and action.text:
        lowered_text = action.text.lower()
        for pattern in safety.risky_text_patterns:
            if pattern.lower() in lowered_text:
                return SafetyVerdict(
                    allowed=True,
                    requires_confirmation=True,
                    reason=f"Typed text matches sensitive command pattern '{pattern}'.",
                )

    if action.type == "press_key" and action.keys:
        combo = frozenset(k.strip().lower() for k in action.keys)
        for risky_combo in _RISKY_KEY_COMBOS:
            if risky_combo.issubset(combo):
                return SafetyVerdict(
                    allowed=True,
                    requires_confirmation=True,
                    reason=f"Key shortcut {'+'.join(action.keys)} can close apps or delete items.",
                )

    if action.type in DESKTOP_MUTATING_ACTIONS:
        combined = f"{decision.status} {decision.thought}".lower()
        for kw in _RISKY_STATUS_OR_THOUGHT_KEYWORDS:
            if kw in combined:
                return SafetyVerdict(
                    allowed=True,
                    requires_confirmation=True,
                    reason=f"Action appears high-impact ('{kw}'). Please review before proceeding.",
                )

    return SafetyVerdict(allowed=True, requires_confirmation=False)


class DoubleEscapeDetector:
    """Detects pressing Escape twice within a short time window (default 1.0s)."""

    def __init__(self, window_s: float = 1.0) -> None:
        self.window_s = window_s
        self._last_esc_ts: float = 0.0

    def record_escape(self, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        if self._last_esc_ts > 0.0 and (ts - self._last_esc_ts) <= self.window_s:
            self._last_esc_ts = 0.0
            return True
        self._last_esc_ts = ts
        return False


class HumanInputTracker:
    """Distinguishes synthetic agent input from real human mouse/keyboard takeover."""

    def __init__(self, tolerance_px: int = 48, grace_s: float = 0.35) -> None:
        self.tolerance_px = tolerance_px
        self.grace_s = grace_s
        self._lock = threading.Lock()
        self._agent_active = False
        self._expected_pos: tuple[int, int] | None = None
        self._synthetic_until: float = 0.0

    def set_agent_active(self, active: bool) -> None:
        with self._lock:
            self._agent_active = active
            if not active:
                self._expected_pos = None

    def register_synthetic_mouse(self, x: int, y: int, duration_s: float = 0.25) -> None:
        with self._lock:
            self._expected_pos = (x, y)
            self._synthetic_until = max(
                self._synthetic_until,
                time.monotonic() + duration_s + self.grace_s,
            )

    def register_synthetic_keyboard(self, duration_s: float = 0.25) -> None:
        with self._lock:
            self._synthetic_until = max(
                self._synthetic_until,
                time.monotonic() + duration_s + self.grace_s,
            )

    def check_mouse_move(self, x: int, y: int, now: float | None = None) -> bool:
        """Return True if this mouse move indicates a human taking over."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if not self._agent_active:
                return False
            if ts <= self._synthetic_until:
                return False
            if self._expected_pos is None:
                self._expected_pos = (x, y)
                return False
            dist = math.hypot(x - self._expected_pos[0], y - self._expected_pos[1])
            return dist > self.tolerance_px

    def check_key_press(self, now: float | None = None) -> bool:
        """Return True if a key press indicates a human taking over."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if not self._agent_active:
                return False
            return ts > self._synthetic_until


class GlobalInputMonitor:
    """Optional background pynput monitor for double-Esc stop, global hotkeys, and human takeover."""

    def __init__(
        self,
        safety: SafetyConfig,
        tracker: HumanInputTracker,
        on_emergency_stop: Callable[[], None],
        on_human_takeover: Callable[[str], None],
        on_toggle_panel: Callable[[], None] | None = None,
        on_toggle_mic: Callable[[], None] | None = None,
    ) -> None:
        self.safety = safety
        self.tracker = tracker
        self.on_emergency_stop = on_emergency_stop
        self.on_human_takeover = on_human_takeover
        self.on_toggle_panel = on_toggle_panel
        self.on_toggle_mic = on_toggle_mic
        self._esc_detector = DoubleEscapeDetector(safety.double_esc_window_s)
        self._kb_listener = None
        self._mouse_listener = None
        self._pressed_modifiers: set[str] = set()
        self._running = False

    def start(self) -> bool:
        if self._running:
            return True
        try:
            from pynput import keyboard, mouse
        except Exception as exc:
            logger.warning("Global input hooks unavailable (%s); UI controls remain active.", exc)
            return False

        def on_key_press(key: object) -> None:
            try:
                if key == keyboard.Key.esc:
                    if self._esc_detector.record_escape():
                        self.on_emergency_stop()
                    return

                if key in (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r):
                    self._pressed_modifiers.add("ctrl")
                    return
                if key in (keyboard.Key.cmd, keyboard.Key.cmd_l, keyboard.Key.cmd_r):
                    self._pressed_modifiers.add("cmd")
                    return

                # Ctrl+Space toggles panel
                if key == keyboard.Key.space and "ctrl" in self._pressed_modifiers:
                    if self.on_toggle_panel:
                        self.on_toggle_panel()
                    return

                # Cmd+D (macOS) or Ctrl+D toggles mic
                char = getattr(key, "char", None)
                if char and char.lower() == "d" and (
                    "cmd" in self._pressed_modifiers or "ctrl" in self._pressed_modifiers
                ):
                    if self.on_toggle_mic:
                        self.on_toggle_mic()
                    return

                if self.safety.pause_on_human_input and self.tracker.check_key_press():
                    self.on_human_takeover("keyboard input")
            except Exception:
                logger.debug("Ignoring key hook error", exc_info=True)

        def on_key_release(key: object) -> None:
            if key in (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r):
                self._pressed_modifiers.discard("ctrl")
            elif key in (keyboard.Key.cmd, keyboard.Key.cmd_l, keyboard.Key.cmd_r):
                self._pressed_modifiers.discard("cmd")

        def on_mouse_move(x: int, y: int) -> None:
            try:
                if (
                    self.safety.pause_on_human_input
                    and self.safety.pause_on_mouse_move
                    and self.tracker.check_mouse_move(x, y)
                ):
                    self.on_human_takeover("mouse movement")
            except Exception:
                pass

        try:
            self._kb_listener = keyboard.Listener(on_press=on_key_press, on_release=on_key_release)
            self._mouse_listener = mouse.Listener(on_move=on_mouse_move)
            self._kb_listener.daemon = True
            self._mouse_listener.daemon = True
            self._kb_listener.start()
            self._mouse_listener.start()
            self._running = True
            return True
        except Exception as exc:
            logger.warning("Failed to start global input listeners: %s", exc)
            self.stop()
            return False

    def stop(self) -> None:
        self._running = False
        for listener in (self._kb_listener, self._mouse_listener):
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
        self._kb_listener = None
        self._mouse_listener = None
