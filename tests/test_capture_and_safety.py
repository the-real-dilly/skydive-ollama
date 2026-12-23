"""Tests for screen capture grid/diffing, privacy filters, safety rules, and takeover tracking."""

from __future__ import annotations

from PIL import Image

from skydive_ollama.capture import (
    compute_thumbnail,
    draw_coordinate_grid,
    encode_jpeg_base64,
    frame_difference,
    match_blocked_app,
)
from skydive_ollama.config import SafetyConfig
from skydive_ollama.models import ActionSpec, AgentDecision
from skydive_ollama.safety import (
    DoubleEscapeDetector,
    HumanInputTracker,
    evaluate_action_safety,
)


def test_coordinate_grid_and_frame_diff() -> None:
    img_a = Image.new("RGB", (1280, 720), color=(20, 30, 40))
    img_b = Image.new("RGB", (1280, 720), color=(200, 210, 220))

    gridded = draw_coordinate_grid(img_a, last_click=(500, 500))
    assert gridded.size == (1280, 720)
    # Gridded image should differ from solid original
    assert frame_difference(compute_thumbnail(img_a), compute_thumbnail(gridded)) > 0.0

    assert frame_difference(compute_thumbnail(img_a), compute_thumbnail(img_a)) == 0.0
    assert frame_difference(compute_thumbnail(img_a), compute_thumbnail(img_b)) > 0.5

    b64 = encode_jpeg_base64(gridded, max_width=640)
    assert len(b64) > 100


def test_match_blocked_app() -> None:
    blocked = ["1Password", "Bitwarden", "Keychain Access"]
    assert match_blocked_app("1Password — Vault", blocked) == "1Password"
    assert match_blocked_app("bitwarden desktop", blocked) == "Bitwarden"
    assert match_blocked_app("Visual Studio Code", blocked) is None


def test_guide_mode_hard_blocks_mutating_actions() -> None:
    safety = SafetyConfig()
    click_dec = AgentDecision(
        thought="Click save",
        status="Clicking Save",
        risk_level="safe",
        action=ActionSpec(type="click", x=400, y=300),
    )
    verdict = evaluate_action_safety(click_dec, mode="guide", safety=safety)
    assert verdict.allowed is False
    assert "Guide" in verdict.reason

    # Overlay actions ARE allowed in guide mode
    point_dec = AgentDecision(
        thought="Point to save",
        status="Pointing to Save",
        risk_level="safe",
        action=ActionSpec(type="point", x=400, y=300, label="Click here"),
    )
    assert evaluate_action_safety(point_dec, mode="guide", safety=safety).allowed is True


def test_risky_action_heuristics() -> None:
    safety = SafetyConfig(confirm_risky_actions=True)

    # Model-flagged risk
    dec_model = AgentDecision(
        thought="Sending email to team",
        status="Clicking Send",
        risk_level="risky",
        risk_reason="About to send email to 20 recipients",
        action=ActionSpec(type="click", x=200, y=800),
    )
    v1 = evaluate_action_safety(dec_model, mode="act", safety=safety)
    assert v1.allowed and v1.requires_confirmation

    # Destructive typed command caught even if model says safe
    dec_rm = AgentDecision(
        thought="Clean folder",
        status="Typing command",
        risk_level="safe",
        action=ActionSpec(type="type_text", text="rm -rf /tmp/old_data", press_enter=True),
    )
    v2 = evaluate_action_safety(dec_rm, mode="act", safety=safety)
    assert v2.allowed and v2.requires_confirmation
    assert "rm -rf" in v2.reason

    # Dangerous hotkey caught
    dec_quit = AgentDecision(
        thought="Close app",
        status="Quitting app",
        risk_level="safe",
        action=ActionSpec(type="press_key", keys=["cmd", "q"]),
    )
    v3 = evaluate_action_safety(dec_quit, mode="act", safety=safety)
    assert v3.allowed and v3.requires_confirmation

    # Safe click passes cleanly
    dec_safe = AgentDecision(
        thought="Open search",
        status="Clicking search box",
        risk_level="safe",
        action=ActionSpec(type="click", x=500, y=100),
    )
    v4 = evaluate_action_safety(dec_safe, mode="act", safety=safety)
    assert v4.allowed and not v4.requires_confirmation


def test_double_escape_detector() -> None:
    det = DoubleEscapeDetector(window_s=1.0)
    assert det.record_escape(now=10.0) is False
    assert det.record_escape(now=11.5) is False  # too slow
    assert det.record_escape(now=12.2) is True   # within 1.0s!
    assert det.record_escape(now=12.4) is False  # reset after trigger


def test_human_input_tracker_distinguishes_synthetic_vs_human() -> None:
    tracker = HumanInputTracker(tolerance_px=40, grace_s=0.3)
    tracker.set_agent_active(True)

    # Register synthetic move to (500, 500)
    tracker.register_synthetic_mouse(500, 500, duration_s=0.2)
    # Within grace window, even large moves don't trigger takeover
    assert tracker.check_mouse_move(100, 100, now=0.0) is False

    # After synthetic window expires, slight jitter stays ignored
    future = tracker._synthetic_until + 1.0
    assert tracker.check_mouse_move(510, 510, now=future) is False
    # Deliberate human mouse move (>40px away) triggers takeover!
    assert tracker.check_mouse_move(700, 500, now=future) is True
    assert tracker.check_key_press(now=future) is True
