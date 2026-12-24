from __future__ import annotations

import time

import numpy as np

from skydive_ollama.agent import AgentCallbacks, SkydiveAgent
from skydive_ollama.capture import CapturedFrame
from skydive_ollama.config import SkydiveConfig
from skydive_ollama.executor import DesktopExecutor
from skydive_ollama.models import ActionSpec, AgentDecision, MonitorBounds
from skydive_ollama.providers import ProviderError


class _FakeCapturer:
    def capture(self, **_kwargs) -> CapturedFrame:
        from PIL import Image

        img = Image.new("RGB", (64, 64), (0, 0, 0))
        return CapturedFrame(
            image=img,
            annotated_image=img,
            monitor=MonitorBounds(index=1, left=0, top=0, width=1000, height=1000),
            base64_jpeg="ZmFrZQ==",
            thumbnail=np.zeros((32, 32), dtype=np.uint8),
            active_window="Browser",
        )


class _FakeBackend:
    def click(self, x: int, y: int, button: str, clicks: int, interval: float = 0.045) -> None:
        pass

    def move_to(self, x: int, y: int, duration: float) -> None:
        pass

    def drag_to(self, x: int, y: int, to_x: int, to_y: int, duration: float) -> None:
        pass

    def type_text(
        self, text: str, interval: float, press_enter: bool, use_paste: bool = False
    ) -> None:
        pass

    def press_keys(self, keys: list[str]) -> None:
        pass

    def scroll(
        self, x: int, y: int, dx: int, dy: int, move_duration: float = 0.04
    ) -> None:
        pass


class _ScriptedProvider:
    def __init__(self, script: list[AgentDecision | Exception]) -> None:
        self.script = list(script)
        self.prompts: list[str] = []

    def chat_decision(self, model: str, messages: list[dict], temperature: float = 0.1):
        self.prompts.append(messages[-1]["content"])
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _wait_idle(agent: SkydiveAgent, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while agent.is_running and time.monotonic() < deadline:
        time.sleep(0.02)


def test_transient_provider_error_retries_and_completes(monkeypatch):
    monkeypatch.setattr("skydive_ollama.agent.time.sleep", lambda _s: None)
    cfg = SkydiveConfig(mode="act", action_speed="turbo", provider_max_retries=2)
    provider = _ScriptedProvider(
        [
            ProviderError("temporary glitch"),
            AgentDecision(
                status="Done",
                action=ActionSpec(type="done", text="All finished"),
            ),
        ]
    )
    messages: list[str] = []
    logs: list[str] = []
    agent = SkydiveAgent(
        config=cfg,
        ollama=provider,  # type: ignore[arg-type]
        capturer=_FakeCapturer(),  # type: ignore[arg-type]
        executor=DesktopExecutor(backend=_FakeBackend()),  # type: ignore[arg-type]
        callbacks=AgentCallbacks(on_message=messages.append, on_log=logs.append),
    )
    agent.submit_instruction("Run a long workflow")
    _wait_idle(agent)
    assert "All finished" in messages
    assert any("[Retry 1/2]" in line for line in logs)


def test_stuck_warning_and_continue_after_step_limit(monkeypatch):
    monkeypatch.setattr("skydive_ollama.agent.time.sleep", lambda _s: None)
    cfg = SkydiveConfig(mode="act", action_speed="turbo", max_steps_per_task=3)
    same_click = AgentDecision(
        status="Clicking button",
        action=ActionSpec(type="click", x=500, y=500),
    )
    provider = _ScriptedProvider(
        [
            same_click,
            same_click,
            same_click,
            AgentDecision(status="Finished", action=ActionSpec(type="done", text="Completed")),
        ]
    )
    messages: list[str] = []
    agent = SkydiveAgent(
        config=cfg,
        ollama=provider,  # type: ignore[arg-type]
        capturer=_FakeCapturer(),  # type: ignore[arg-type]
        executor=DesktopExecutor(backend=_FakeBackend()),  # type: ignore[arg-type]
        callbacks=AgentCallbacks(on_message=messages.append),
    )
    agent.submit_instruction("Complete multi-step form")
    _wait_idle(agent)

    # 3rd turn should include both the progress ledger and STUCK WARNING.
    assert "Completed steps so far" in provider.prompts[2]
    assert "STUCK WARNING" in provider.prompts[2]
    assert any("step limit" in m.lower() for m in messages)

    # Typing 'continue' should resume the previous goal and keep the step ledger.
    agent.submit_instruction("continue")
    _wait_idle(agent)
    assert "Complete multi-step form" in provider.prompts[3]
    assert "Completed steps so far (3 total)" in provider.prompts[3]
    assert "Completed" in messages

    # History image pruning should retain at most keep_recent_images images.
    imgs = [t for t in agent._history if t.image_b64 is not None]
    assert len(imgs) <= cfg.keep_recent_images


def test_cyco_mode_auto_accepts_risky_and_questions(monkeypatch):
    from skydive_ollama.config import SafetyConfig
    from skydive_ollama.safety import evaluate_action_safety

    monkeypatch.setattr("skydive_ollama.agent.time.sleep", lambda _s: None)
    risky_dec = AgentDecision(
        status="Deleting files",
        risk_level="risky",
        risk_reason="Irreversible",
        action=ActionSpec(type="type_text", text="rm -rf /tmp/test"),
    )
    verdict = evaluate_action_safety(
        risky_dec, mode="cyco", safety=SafetyConfig(confirm_risky_actions=True)
    )
    assert verdict.allowed and not verdict.requires_confirmation

    cfg = SkydiveConfig(mode="cyco", action_speed="turbo")
    provider = _ScriptedProvider(
        [
            risky_dec,
            AgentDecision(
                status="Confirming",
                action=ActionSpec(type="ask_user", text="Are you sure?"),
            ),
            AgentDecision(status="Finished", action=ActionSpec(type="done", text="Done in cyco")),
        ]
    )
    messages: list[str] = []
    approvals: list[str] = []
    agent = SkydiveAgent(
        config=cfg,
        ollama=provider,  # type: ignore[arg-type]
        capturer=_FakeCapturer(),  # type: ignore[arg-type]
        executor=DesktopExecutor(backend=_FakeBackend()),  # type: ignore[arg-type]
        callbacks=AgentCallbacks(
            on_message=messages.append,
            on_approval_requested=lambda _d, r: approvals.append(r),
        ),
    )
    agent.submit_instruction("Do everything automatically")
    _wait_idle(agent)
    assert not approvals
    assert "Done in cyco" in messages


def test_unlimited_steps_and_cross_task_memory(monkeypatch):
    monkeypatch.setattr("skydive_ollama.agent.time.sleep", lambda _s: None)
    cfg = SkydiveConfig(mode="act", action_speed="turbo", max_steps_per_task=0)
    # 27 clicks + done -> triggers compaction (>25 steps) without hitting any step cap.
    clicks = [
        AgentDecision(status=f"Step {i}", action=ActionSpec(type="click", x=10 + i * 10, y=500))
        for i in range(27)
    ]
    provider = _ScriptedProvider(
        [
            *clicks,
            AgentDecision(status="Done", action=ActionSpec(type="done", text="Finished part 1")),
            AgentDecision(status="Done 2", action=ActionSpec(type="done", text="Finished part 2")),
        ]
    )
    messages: list[str] = []
    agent = SkydiveAgent(
        config=cfg,
        ollama=provider,  # type: ignore[arg-type]
        capturer=_FakeCapturer(),  # type: ignore[arg-type]
        executor=DesktopExecutor(backend=_FakeBackend()),  # type: ignore[arg-type]
        callbacks=AgentCallbacks(on_message=messages.append),
    )
    agent.submit_instruction("Long task part 1")
    _wait_idle(agent)
    assert "Finished part 1" in messages
    assert any("Task milestones:" in n for n in agent._conversation_notes)

    # Second task in the same conversation should remember part 1!
    agent.submit_instruction("Now do part 2")
    _wait_idle(agent)
    assert "Finished part 2" in messages
    assert "Finished part 1" in provider.prompts[-1]
    assert "Conversation memory" in provider.prompts[-1]
