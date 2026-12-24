"""End-to-end tests for SkydiveAgent loop, mid-task steering, approvals, and local VAD voice."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from skydive_ollama.agent import AgentCallbacks, SkydiveAgent
from skydive_ollama.capture import ScreenCapturer
from skydive_ollama.config import SkydiveConfig
from skydive_ollama.executor import DesktopExecutor
from skydive_ollama.models import ActionSpec, AgentDecision, MonitorBounds, OverlayAnnotation
from skydive_ollama.voice import SpeechSegmenter, is_stop_phrase


class FakeCaptureBackend:
    def __init__(self, width: int = 1000, height: int = 500) -> None:
        self.bounds = MonitorBounds(index=1, left=0, top=0, width=width, height=height)
        self.counter = 0

    def list_monitors(self) -> list[MonitorBounds]:
        return [self.bounds]

    def grab_monitor(self, _monitor_index: int) -> tuple[Image.Image, MonitorBounds]:
        self.counter += 1
        tone = (self.counter * 40) % 255
        return Image.new("RGB", (self.bounds.width, self.bounds.height), (tone, 80, 120)), self.bounds


class FakeDesktopBackend:
    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def move_to(self, x: int, y: int, duration: float) -> None:
        self.events.append(("move_to", (x, y)))

    def click(self, x: int, y: int, button: str, clicks: int, interval: float = 0.045) -> None:
        self.events.append(("click", (x, y, button, clicks)))

    def drag_to(self, x: int, y: int, to_x: int, to_y: int, duration: float, button: str) -> None:
        self.events.append(("drag_to", (x, y, to_x, to_y)))

    def type_text(self, text: str, interval: float, press_enter: bool, use_paste: bool = False) -> None:
        self.events.append(("type_text", (text, press_enter)))

    def press_keys(self, keys: list[str]) -> None:
        self.events.append(("press_keys", tuple(keys)))

    def scroll(self, x: int, y: int, dx: int, dy: int, move_duration: float = 0.04) -> None:
        self.events.append(("scroll", (x, y, dx, dy)))


class FakeOllama:
    def __init__(self, decisions: list[AgentDecision]) -> None:
        self.decisions = list(decisions)
        self.received_messages: list[list[dict[str, Any]]] = []

    def chat_decision(self, model: str, messages: list[dict[str, Any]], temperature: float = 0.1) -> AgentDecision:
        self.received_messages.append(messages)
        if not self.decisions:
            return AgentDecision(
                thought="Finished",
                status="Done",
                risk_level="safe",
                action=ActionSpec(type="done", text="Completed"),
            )
        return self.decisions.pop(0)


def _wait_until(predicate, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_agent_act_workflow_executes_and_completes() -> None:
    cfg = SkydiveConfig(mode="act", action_speed="fast")
    ollama = FakeOllama(
        [
            AgentDecision(
                thought="Click search bar",
                status="Clicking search",
                risk_level="safe",
                action=ActionSpec(type="click", x=500, y=200),
            ),
            AgentDecision(
                thought="Type query",
                status="Typing query",
                risk_level="safe",
                action=ActionSpec(type="type_text", text="ollama", press_enter=True),
            ),
            AgentDecision(
                thought="All done",
                status="Done",
                risk_level="safe",
                action=ActionSpec(type="done", text="Searched for ollama."),
            ),
        ]
    )
    desktop = FakeDesktopBackend()
    messages: list[str] = []
    done_event = threading.Event()

    def on_state(state: str, status: str) -> None:
        if state == "idle" and status == "Done":
            done_event.set()

    agent = SkydiveAgent(
        config=cfg,
        ollama=ollama,  # type: ignore[arg-type]
        capturer=ScreenCapturer(backend=FakeCaptureBackend(), window_title_fn=lambda: "Firefox"),
        executor=DesktopExecutor(backend=desktop),
        callbacks=AgentCallbacks(on_state_changed=on_state, on_message=messages.append),
    )
    agent.submit_instruction("Search for ollama")
    assert done_event.wait(timeout=4.0)

    assert ("click", (500, 100, "left", 1)) in desktop.events
    assert ("type_text", ("ollama", True)) in desktop.events
    assert any("Searched for ollama." in m for m in messages)


def test_agent_guide_mode_places_overlay_annotation() -> None:
    cfg = SkydiveConfig(mode="guide", action_speed="fast")
    ollama = FakeOllama(
        [
            AgentDecision(
                thought="Point to File menu",
                status="Pointing to File",
                message="Click File in the top-left corner.",
                risk_level="safe",
                action=ActionSpec(type="point", x=40, y=20, label="File menu"),
            )
        ]
    )
    annotations: list[OverlayAnnotation] = []
    finished = threading.Event()

    agent = SkydiveAgent(
        config=cfg,
        ollama=ollama,  # type: ignore[arg-type]
        capturer=ScreenCapturer(backend=FakeCaptureBackend(), window_title_fn=lambda: "LibreOffice"),
        executor=DesktopExecutor(backend=FakeDesktopBackend()),
        callbacks=AgentCallbacks(
            on_annotation_added=annotations.append,
            on_state_changed=lambda st, _txt: finished.set() if st == "idle" else None,
        ),
    )
    agent.submit_instruction("Show me where File is")
    assert finished.wait(timeout=3.0)
    assert len(annotations) == 1
    assert annotations[0].kind == "point"
    assert annotations[0].label == "File menu"


def test_agent_risky_action_waits_for_approval_and_executes_when_approved() -> None:
    cfg = SkydiveConfig(mode="act", action_speed="fast")
    ollama = FakeOllama(
        [
            AgentDecision(
                thought="Send the email now",
                status="Sending email",
                risk_level="risky",
                risk_reason="About to send an email",
                action=ActionSpec(type="click", x=800, y=900),
            ),
            AgentDecision(
                thought="Email sent",
                status="Done",
                risk_level="safe",
                action=ActionSpec(type="done", text="Email sent."),
            ),
        ]
    )
    desktop = FakeDesktopBackend()
    approval_seen = threading.Event()
    done_event = threading.Event()

    agent = SkydiveAgent(
        config=cfg,
        ollama=ollama,  # type: ignore[arg-type]
        capturer=ScreenCapturer(backend=FakeCaptureBackend(), window_title_fn=lambda: "Mail"),
        executor=DesktopExecutor(backend=desktop),
        callbacks=AgentCallbacks(
            on_approval_requested=lambda _dec, _reason: approval_seen.set(),
            on_state_changed=lambda st, txt: done_event.set() if st == "idle" and txt == "Done" else None,
        ),
    )
    agent.submit_instruction("Send the draft email")
    assert approval_seen.wait(timeout=3.0)
    assert len(desktop.events) == 0  # MUST NOT click before approval!

    agent.approve_pending_action()
    assert done_event.wait(timeout=3.0)
    assert any(ev[0] == "click" for ev in desktop.events)


def test_agent_pauses_on_blocked_privacy_app() -> None:
    cfg = SkydiveConfig(mode="act", action_speed="fast")
    paused_event = threading.Event()
    ollama = FakeOllama([])

    agent = SkydiveAgent(
        config=cfg,
        ollama=ollama,  # type: ignore[arg-type]
        capturer=ScreenCapturer(backend=FakeCaptureBackend(), window_title_fn=lambda: "1Password"),
        executor=DesktopExecutor(backend=FakeDesktopBackend()),
        callbacks=AgentCallbacks(
            on_state_changed=lambda st, _txt: paused_event.set() if st == "paused" else None,
        ),
    )
    agent.submit_instruction("Click login")
    assert paused_event.wait(timeout=3.0)
    assert len(ollama.received_messages) == 0  # Never sent sensitive frame to Ollama!
    agent.stop("cleanup")


def test_speech_segmenter_and_stop_phrases() -> None:
    seg = SpeechSegmenter(
        sample_rate=16000,
        rms_threshold=0.02,
        silence_duration_s=0.3,
        min_speech_duration_s=0.2,
    )
    voiced = np.full(1600, 0.1, dtype=np.float32)  # 100ms voiced
    silent = np.zeros(1600, dtype=np.float32)       # 100ms silence

    # 300ms speech
    for _ in range(3):
        lvl, out = seg.feed(voiced)
        assert lvl > 0.5
        assert out is None

    # 300ms trailing silence triggers completed segment
    completed = None
    for _ in range(3):
        _lvl, out = seg.feed(silent)
        if out is not None:
            completed = out

    assert completed is not None
    assert completed.size == 1600 * 6

    assert is_stop_phrase("Stop!", ["stop", "cancel"]) is True
    assert is_stop_phrase("stop skydive.", ["stop", "stop skydive"]) is True
    assert is_stop_phrase("open the stopwatch app", ["stop", "cancel"]) is False
